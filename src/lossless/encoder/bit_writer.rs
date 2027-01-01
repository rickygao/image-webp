//! LSB-first bitstream writer for VP8L lossless encoding.

use std::io::{self, Write};

pub(crate) struct BitWriter<W> {
    writer: W,
    buffer: u64,
    nbits: u8,
}

impl<W: Write> BitWriter<W> {
    pub(crate) const fn new(writer: W) -> Self {
        Self {
            writer,
            buffer: 0,
            nbits: 0,
        }
    }

    pub(crate) fn write_bit(&mut self, bit: bool) -> io::Result<()> {
        self.write_bits(u64::from(bit), 1)
    }

    /// Writes the lowest `nbits` bits (`nbits <= 64`). All bits at positions `>= nbits` must be zero.
    pub(crate) fn write_bits(&mut self, bits: u64, nbits: u8) -> io::Result<()> {
        debug_assert!(nbits <= 64);
        debug_assert!(nbits == 64 || (bits >> nbits) == 0);

        self.buffer |= bits << self.nbits;
        self.nbits += nbits;

        if self.nbits >= 64 {
            self.write_bits_cold(bits, nbits)?;
        }
        debug_assert!(self.nbits < 64);
        Ok(())
    }

    #[inline(never)]
    fn write_bits_cold(&mut self, bits: u64, nbits: u8) -> io::Result<()> {
        let bytes = self.buffer.to_le_bytes();
        self.nbits -= 64;
        self.buffer = bits.checked_shr(u32::from(nbits - self.nbits)).unwrap_or(0);
        self.writer.write_all(&bytes)
    }

    pub(crate) fn flush(&mut self) -> io::Result<()> {
        if self.nbits > 0 {
            let num_bytes = usize::from(self.nbits.div_ceil(8));
            let bytes = self.buffer.to_le_bytes();
            self.buffer = 0;
            self.nbits = 0;
            self.writer.write_all(&bytes[..num_bytes])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::BitWriter;
    use crate::lossless::decoder::BitReader;

    #[test]
    fn roundtrip_varied_bit_widths() {
        let cases: &[(u64, u8)] = &[
            (0, 0),
            (1, 1),
            (0, 1),
            (0b101, 3),
            (0x2f, 8),
            (0x3fff, 14),
            (0x1_2345, 17),
            (0x7fff_ffff, 31),
            (0xffff_ffff, 32),
            (0, 0),
            (0b11, 2),
        ];

        let mut bytes = Vec::new();
        {
            let mut w = BitWriter::new(&mut bytes);
            for &(val, nbits) in cases {
                w.write_bits(val, nbits).unwrap();
            }
            w.flush().unwrap();
            // Second flush must be a no-op.
            w.flush().unwrap();
        }
        assert_eq!(bytes.len(), 14);

        let mut r = BitReader::new(Cursor::new(bytes));
        for &(expected, nbits) in cases {
            if nbits == 0 {
                continue;
            }
            let got = r.read_bits::<u32>(nbits).unwrap();
            assert_eq!(u64::from(got), expected, "mismatch at nbits={nbits}");
        }
    }

    #[test]
    fn write_64_bits_aligned_and_unaligned() {
        let mut bytes = Vec::new();
        let mut w = BitWriter::new(&mut bytes);
        w.write_bits(0x0123_4567_89ab_cdef, 64).unwrap();
        w.write_bits(0b101, 3).unwrap();
        w.write_bits(0xfedc_ba98_7654_3210, 64).unwrap();
        w.write_bits(0b1111_1, 5).unwrap();
        w.flush().unwrap();

        assert_eq!(bytes.len(), 17);
        let mut r = BitReader::new(Cursor::new(bytes));
        let lo1 = u64::from(r.read_bits::<u32>(32).unwrap());
        let hi1 = u64::from(r.read_bits::<u32>(32).unwrap());
        assert_eq!(lo1 | (hi1 << 32), 0x0123_4567_89ab_cdef);
        assert_eq!(r.read_bits::<u8>(3).unwrap(), 0b101);
        let lo2 = u64::from(r.read_bits::<u32>(32).unwrap());
        let hi2 = u64::from(r.read_bits::<u32>(32).unwrap());
        assert_eq!(lo2 | (hi2 << 32), 0xfedc_ba98_7654_3210);
        assert_eq!(r.read_bits::<u8>(5).unwrap(), 0b1111_1);
    }

    #[test]
    fn flush_pads_partial_byte_with_zeros() {
        let mut bytes = Vec::new();
        let mut w = BitWriter::new(&mut bytes);
        w.write_bits(0b101, 3).unwrap();
        w.flush().unwrap();
        assert_eq!(bytes, vec![0b0000_0101]);
    }

    #[test]
    fn write_63_bits_then_64_bits() {
        let mut bytes = Vec::new();
        let mut w = BitWriter::new(&mut bytes);
        let v1 = (1u64 << 63) - 1;
        let v2 = 0xa5a5_5a5a_f0f0_0f0fu64;
        w.write_bits(v1, 63).unwrap();
        w.write_bits(v2, 64).unwrap();
        w.flush().unwrap();

        assert_eq!(bytes.len(), 16);
        let mut r = BitReader::new(Cursor::new(bytes));
        let a = u64::from(r.read_bits::<u32>(32).unwrap());
        let b = u64::from(r.read_bits::<u32>(31).unwrap());
        assert_eq!(a | (b << 32), v1);
        let c = u64::from(r.read_bits::<u32>(32).unwrap());
        let d = u64::from(r.read_bits::<u32>(32).unwrap());
        assert_eq!(c | (d << 32), v2);
    }

    #[test]
    fn io_error_preserves_nbits_invariant() {
        struct FailOnce(bool);
        impl std::io::Write for FailOnce {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                if self.0 {
                    self.0 = false;
                    Err(std::io::Error::new(
                        std::io::ErrorKind::Other,
                        "injected failure",
                    ))
                } else {
                    Ok(buf.len())
                }
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let mut w = BitWriter::new(FailOnce(true));
        assert!(w.write_bits(0x1234_5678_9abc_def0, 64).is_err());
        assert!(w.nbits < 64);
        assert!(w.write_bits(0b101, 3).is_ok());
        assert!(w.flush().is_ok());
        assert_eq!(w.nbits, 0);

        let mut w2 = BitWriter::new(FailOnce(true));
        assert!(w2.write_bits(0b101, 3).is_ok());
        assert!(w2.flush().is_err());
        assert_eq!(w2.nbits, 0);
    }
}
