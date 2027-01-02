//! VP8L integer prefix-coding and bit-cost helpers.

/// Encodes a positive LZ77 length (`1..=4096`) or distance plane code (`1..=1_048_576`)
/// into `(prefix_code, extra_bits_count, extra_bits_value)` per RFC 9649 Section 3.6.2.2.
pub(crate) const fn prefix_encode(value: u32) -> (u8, u8, u32) {
    debug_assert!(value >= 1);
    if value <= 4 {
        ((value - 1) as u8, 0, 0)
    } else {
        let v = value - 1;
        let highest_bit = v.ilog2();
        let extra_bits = highest_bit - 1;
        let second_bit = (v >> extra_bits) & 1;
        let prefix_code = (2 * highest_bit + second_bit) as u8;
        let extra_value = v & ((1u32 << extra_bits) - 1);
        (prefix_code, extra_bits as u8, extra_value)
    }
}

/// Returns the number of extra bits associated with a VP8L length/distance `prefix_code`.
pub(crate) const fn prefix_extra_bits(prefix_code: u8) -> u8 {
    if prefix_code < 4 {
        0
    } else {
        (prefix_code - 2) >> 1
    }
}

/// Computes the exact Huffman payload bit cost given symbol frequencies and assigned code lengths.
pub(crate) fn literal_bit_cost(freqs: &[u32], lengths: &[u8]) -> u64 {
    debug_assert_eq!(freqs.len(), lengths.len());
    freqs
        .iter()
        .zip(lengths.iter())
        .map(|(&f, &len)| u64::from(f) * u64::from(len))
        .sum()
}

/// Computes the total raw extra-bit cost for length (`prefix_offset = 256`, `num_codes = 24`)
/// or distance (`prefix_offset = 0`, `num_codes = 40`) symbols in `freqs`.
pub(crate) fn extra_bits_cost(freqs: &[u32], prefix_offset: usize, num_codes: usize) -> u64 {
    debug_assert!(prefix_offset + num_codes <= freqs.len());
    let mut bits = 0u64;
    for code in 4..num_codes {
        let count = freqs[prefix_offset + code];
        if count > 0 {
            bits += u64::from(count) * u64::from(prefix_extra_bits(code as u8));
        }
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prefix_decode(code: u8, extra_val: u32) -> u32 {
        if code < 4 {
            u32::from(code) + 1
        } else {
            let extra_bits = prefix_extra_bits(code);
            let offset = (2 + (u32::from(code) & 1)) << extra_bits;
            offset + extra_val + 1
        }
    }

    #[test]
    fn prefix_encode_decode_roundtrip_all_lengths_and_distance_boundaries() {
        for len in 1..=4096u32 {
            let (code, extra_bits, extra_val) = prefix_encode(len);
            assert!(code < 24, "length {len} produced out-of-range code {code}");
            assert_eq!(extra_bits, prefix_extra_bits(code));
            assert!(extra_bits == 0 || extra_val < (1u32 << extra_bits));
            assert_eq!(prefix_decode(code, extra_val), len);
        }

        let boundary_distances = [
            1u32, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 17, 120, 121, 1024, 65535, 65536, 524_288,
            786_432, 786_433, 1_048_575, 1_048_576,
        ];
        for dist in boundary_distances {
            let (code, extra_bits, extra_val) = prefix_encode(dist);
            assert!(
                code < 40,
                "distance {dist} produced out-of-range code {code}"
            );
            assert_eq!(extra_bits, prefix_extra_bits(code));
            assert!(extra_bits == 0 || extra_val < (1u32 << extra_bits));
            assert_eq!(prefix_decode(code, extra_val), dist);
        }
    }

    #[test]
    fn extra_bits_cost_counts_prefix_extra_bits() {
        let mut freqs = [0u32; 280];
        freqs[256] = 10;
        freqs[256 + 3] = 10;
        freqs[256 + 4] = 5;
        freqs[256 + 23] = 2;
        assert_eq!(extra_bits_cost(&freqs, 256, 24), 5 + 20);
    }
}
