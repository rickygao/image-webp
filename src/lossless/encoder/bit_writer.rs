//! LSB-first bitstream writer for VP8L lossless encoding.

pub(crate) struct BitWriter<'a> {
    out: &'a mut Vec<u8>,
    #[cfg(test)]
    start_len: usize,
    buffer: u64,
    nbits: u8,
}

impl<'a> BitWriter<'a> {
    pub(crate) fn new(out: &'a mut Vec<u8>, additional_bytes: usize) -> Self {
        out.reserve_exact(additional_bytes);
        #[cfg(test)]
        let start_len = out.len();
        Self {
            out,
            #[cfg(test)]
            start_len,
            buffer: 0,
            nbits: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn bits_written(&self) -> u64 {
        ((self.out.len() - self.start_len) as u64) * 8 + u64::from(self.nbits)
    }

    pub(crate) fn write_bit(&mut self, bit: bool) {
        self.write_bits(u64::from(bit), 1);
    }

    /// Writes the lowest `nbits` bits (`nbits <= 64`). All bits at positions `>= nbits` must be zero.
    pub(crate) fn write_bits(&mut self, bits: u64, nbits: u8) {
        debug_assert!(nbits <= 64);
        debug_assert!(nbits == 64 || (bits >> nbits) == 0);

        self.buffer |= bits << self.nbits;
        self.nbits += nbits;

        if self.nbits >= 64 {
            self.out.extend_from_slice(&self.buffer.to_le_bytes());
            self.nbits -= 64;
            self.buffer = bits.checked_shr(u32::from(nbits - self.nbits)).unwrap_or(0);
        }
        debug_assert!(self.nbits < 64);
    }

    pub(crate) fn finish(self) {
        if self.nbits > 0 {
            let num_bytes = usize::from(self.nbits.div_ceil(8));
            let bytes = self.buffer.to_le_bytes();
            self.out.extend_from_slice(&bytes[..num_bytes]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::BitWriter;

    struct TestBitReader<'a> {
        bytes: &'a [u8],
        bit_pos: usize,
    }

    impl<'a> TestBitReader<'a> {
        fn new(bytes: &'a [u8]) -> Self {
            Self { bytes, bit_pos: 0 }
        }

        fn read_bits(&mut self, n: u8) -> u64 {
            let mut val = 0u64;
            for i in 0..usize::from(n) {
                let byte = self.bytes[self.bit_pos >> 3];
                let bit = (byte >> (self.bit_pos & 7)) & 1;
                val |= u64::from(bit) << i;
                self.bit_pos += 1;
            }
            val
        }
    }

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
        let mut w = BitWriter::new(&mut bytes, 14);
        let mut expected_bits = 0u64;
        for &(val, nbits) in cases {
            w.write_bits(val, nbits);
            expected_bits += u64::from(nbits);
            assert_eq!(w.bits_written(), expected_bits);
        }
        w.finish();
        assert_eq!(bytes.len(), 14);

        let mut r = TestBitReader::new(&bytes);
        for &(expected, nbits) in cases {
            if nbits == 0 {
                continue;
            }
            assert_eq!(r.read_bits(nbits), expected, "mismatch at nbits={nbits}");
        }
    }

    #[test]
    fn write_64_bits_aligned_and_unaligned() {
        let mut bytes = Vec::new();
        let mut w = BitWriter::new(&mut bytes, 0);
        w.write_bits(0x0123_4567_89ab_cdef, 64);
        w.write_bits(0b101, 3);
        w.write_bits(0xfedc_ba98_7654_3210, 64);
        w.write_bits(0b1_1111, 5);
        assert_eq!(w.bits_written(), 136);
        w.finish();

        assert_eq!(bytes.len(), 17);
        let mut r = TestBitReader::new(&bytes);
        assert_eq!(r.read_bits(64), 0x0123_4567_89ab_cdef);
        assert_eq!(r.read_bits(3), 0b101);
        assert_eq!(r.read_bits(64), 0xfedc_ba98_7654_3210);
        assert_eq!(r.read_bits(5), 0b1_1111);
    }

    #[test]
    fn finish_pads_partial_byte_with_zeros() {
        let mut bytes = Vec::new();
        let mut w = BitWriter::new(&mut bytes, 0);
        w.write_bits(0b101, 3);
        assert_eq!(w.bits_written(), 3);
        w.finish();
        assert_eq!(bytes, vec![0b0000_0101]);
    }

    #[test]
    fn write_63_bits_then_64_bits() {
        let mut bytes = Vec::new();
        let mut w = BitWriter::new(&mut bytes, 0);
        let v1 = (1u64 << 63) - 1;
        let v2 = 0xa5a5_5a5a_f0f0_0f0fu64;
        w.write_bits(v1, 63);
        w.write_bits(v2, 64);
        assert_eq!(w.bits_written(), 127);
        w.finish();

        assert_eq!(bytes.len(), 16);
        let mut r = TestBitReader::new(&bytes);
        assert_eq!(r.read_bits(63), v1);
        assert_eq!(r.read_bits(64), v2);
    }
}
