//! Bit-cost estimation and VP8L integer prefix-coding helpers.

use std::sync::OnceLock;

pub(crate) const SLOG2_TABLE_SIZE: usize = 4096;

static SLOG2_TABLE: OnceLock<[f64; SLOG2_TABLE_SIZE]> = OnceLock::new();

#[inline]
pub(crate) fn slog2_table() -> &'static [f64; SLOG2_TABLE_SIZE] {
    SLOG2_TABLE.get_or_init(|| {
        let mut table = [0.0f64; SLOG2_TABLE_SIZE];
        let mut i = 1usize;
        while i < SLOG2_TABLE_SIZE {
            let f = i as f64;
            table[i] = f * fast_log2_f64(f);
            i += 1;
        }
        table
    })
}

/// Fast deterministic IEEE-754 `log2(x)` for positive finite `x` (exact at all powers of 2,
/// max error `< 1e-9` across all positive `f64` via range-reduced series in `(m - 1)/(m + 1)`).
#[inline]
fn fast_log2_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut exp = ((bits >> 52) as i64 - 1023) as f64;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m >= std::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1.0;
    }
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    // 2 / ln(2) * z * (1 + z^2/3 + z^4/5 + z^6/7 + z^8/9)
    let frac = 2.885_390_081_777_926_8
        * z
        * (1.0 + z2 * (1.0 / 3.0 + z2 * (1.0 / 5.0 + z2 * (1.0 / 7.0 + z2 * (1.0 / 9.0)))));
    exp + frac
}

#[inline(always)]
pub(crate) fn x_log2_x_u64(x: u64, table: &[f64; SLOG2_TABLE_SIZE]) -> f64 {
    if x < SLOG2_TABLE_SIZE as u64 {
        table[x as usize]
    } else {
        let f = x as f64;
        f * fast_log2_f64(f)
    }
}

/// Encodes a positive LZ77 length (`1..=4096`) or distance plane code (`1..=1_048_576`)
/// into `(prefix_code, extra_bits_count, extra_bits_value)` per RFC 9649 Section 3.4.2.
#[inline(always)]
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
#[inline(always)]
pub(crate) const fn prefix_extra_bits(prefix_code: u8) -> u8 {
    if prefix_code < 4 {
        0
    } else {
        (prefix_code - 2) >> 1
    }
}

/// Computes the exact Huffman payload bit cost given symbol frequencies and assigned code lengths.
#[inline]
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
#[inline]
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

/// Computes the ideal Shannon entropy in bits for a symbol frequency histogram:
/// `S * log2(S) - sum(f_i * log2(f_i))`.
#[allow(dead_code)]
pub(crate) fn shannon_entropy(freqs: &[u32]) -> f64 {
    let table = slog2_table();
    let mut total = 0u64;
    let mut sum_x_log2_x = 0.0f64;

    for &f in freqs {
        if f > 0 {
            let f64_u = u64::from(f);
            total += f64_u;
            sum_x_log2_x += x_log2_x_u64(f64_u, table);
        }
    }

    if total == 0 {
        return 0.0;
    }
    (x_log2_x_u64(total, table) - sum_x_log2_x).max(0.0)
}

/// Computes the Shannon entropy of the element-wise sum of two equal-length histograms
/// without allocating a temporary combined buffer.
#[allow(dead_code)]
pub(crate) fn combined_shannon_entropy(a: &[u32], b: &[u32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let table = slog2_table();
    let mut total = 0u64;
    let mut sum_x_log2_x = 0.0f64;

    for (&fa, &fb) in a.iter().zip(b.iter()) {
        let f = u64::from(fa) + u64::from(fb);
        if f > 0 {
            total += f;
            sum_x_log2_x += x_log2_x_u64(f, table);
        }
    }

    if total == 0 {
        return 0.0;
    }
    (x_log2_x_u64(total, table) - sum_x_log2_x).max(0.0)
}

/// Fast estimate of the total VP8L bit cost (prefix tree header + coded payload) for `freqs`.
///
/// Accounts for exact 0/1/2-symbol prefix code costs (including normal-code scaling for symbols
/// `>= 256`) and RLE-compressed normal tree headers.
pub(crate) fn population_cost(freqs: &[u32]) -> f64 {
    population_cost_iter(freqs.iter().map(|&f| u64::from(f)))
}

/// Zero-allocation `population_cost` of the element-wise sum `a + b` for histogram clustering.
pub(crate) fn combined_population_cost(a: &[u32], b: &[u32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    population_cost_iter(
        a.iter()
            .zip(b.iter())
            .map(|(&fa, &fb)| u64::from(fa) + u64::from(fb)),
    )
}

fn population_cost_iter<I: Iterator<Item = u64>>(iter: I) -> f64 {
    let table = slog2_table();
    let mut total = 0u64;
    let mut sum_x_log2_x = 0.0f64;
    let mut non_zero = 0usize;
    let mut first_sym = 0usize;
    let mut second_sym = 0usize;

    let mut zero_run = 0usize;
    let mut non_zero_run = 0usize;
    let mut header_bits = 0.0f64;
    let mut seen_any = false;

    for (sym, fu) in iter.enumerate() {
        if fu > 0 {
            if non_zero == 0 {
                first_sym = sym;
            } else if non_zero == 1 {
                second_sym = sym;
            }
            non_zero += 1;
            total += fu;
            sum_x_log2_x += x_log2_x_u64(fu, table);

            if zero_run > 0 {
                header_bits += zero_run_header_estimate(zero_run);
                zero_run = 0;
            }
            non_zero_run += 1;
            seen_any = true;
        } else {
            if non_zero_run > 0 {
                header_bits += non_zero_run_header_estimate(non_zero_run);
                non_zero_run = 0;
            }
            zero_run += 1;
        }
    }

    if non_zero_run > 0 {
        header_bits += non_zero_run_header_estimate(non_zero_run);
    }
    if seen_any && zero_run > 0 {
        header_bits += zero_run_header_estimate(zero_run).min(12.0);
    }

    match non_zero {
        0 => 4.0,
        1 => {
            if first_sym <= 1 {
                4.0
            } else if first_sym < 256 {
                11.0
            } else {
                // Single symbol >= 256 requires a normal prefix code:
                // 1 (normal) + 4 (num_cl) + 12 (4x3-bit CL lengths) + ~6 (max_symbol) + 1 (lit 1)
                // + ceil(first_sym / 138) * 8 bits for RLE18 (1-bit code + 7 extra bits).
                24.0 + (first_sym.div_ceil(138) as f64) * 8.0
            }
        }
        2 => {
            let header = if second_sym < 256 {
                if first_sym <= 1 {
                    12.0
                } else {
                    19.0
                }
            } else {
                let gap = second_sym - first_sym - 1;
                26.0 + zero_run_header_estimate(first_sym) + zero_run_header_estimate(gap)
            };
            header + total as f64
        }
        _ => {
            let payload = (x_log2_x_u64(total, table) - sum_x_log2_x).max(0.0);
            38.0 + header_bits + payload
        }
    }
}

#[inline]
fn zero_run_header_estimate(run: usize) -> f64 {
    if run <= 2 {
        (run as f64) * 3.0
    } else if run <= 10 {
        6.5
    } else {
        // Each 138-zero RLE18 token costs ~10.5 bits (3.5 Huffman + 7 extra).
        let chunks = run.div_ceil(138);
        (chunks as f64) * 10.5
    }
}

#[inline]
fn non_zero_run_header_estimate(run: usize) -> f64 {
    // Typical code-length entropy is ~2.8-3.2 bits per non-zero symbol.
    (run as f64) * 3.0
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
        // Exhaustively verify all valid LZ77 copy lengths 1..=4096 (codes 0..=23)
        for len in 1..=4096u32 {
            let (code, extra_bits, extra_val) = prefix_encode(len);
            assert!(code < 24, "length {len} produced out-of-range code {code}");
            assert_eq!(extra_bits, prefix_extra_bits(code));
            assert!(extra_bits == 0 || extra_val < (1u32 << extra_bits));
            assert_eq!(prefix_decode(code, extra_val), len);
        }

        // Verify distance codes up to max plane code 1_048_576 (code 39)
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
    fn shannon_entropy_exact_cases() {
        assert_eq!(shannon_entropy(&[]), 0.0);
        assert_eq!(shannon_entropy(&[0, 0, 0]), 0.0);
        assert_eq!(shannon_entropy(&[0, 500, 0]), 0.0);

        // Uniform 2 symbols -> 1 bit/symbol
        assert!((shannon_entropy(&[50, 50]) - 100.0).abs() < 1e-9);
        // Uniform 256 symbols -> 8 bits/symbol
        let uniform = [10u32; 256];
        assert!((shannon_entropy(&uniform) - 2560.0 * 8.0).abs() < 1e-6);
        // Large counts exceeding SLOG2_TABLE_SIZE
        assert!((shannon_entropy(&[5000, 5000]) - 10_000.0).abs() < 1e-6);
    }

    #[test]
    fn combined_entropy_matches_merged_histogram_and_handles_u32_max() {
        let a = [10, 0, 5, 1200, 3, 0, 42, 7];
        let b = [0, 8, 5, 300, 0, 19, 0, 7];
        let merged: Vec<u32> = a.iter().zip(b.iter()).map(|(x, y)| x + y).collect();
        let diff = (combined_shannon_entropy(&a, &b) - shannon_entropy(&merged)).abs();
        assert!(diff < 1e-9, "diff={diff}");

        // Must not overflow when fa + fb > u32::MAX (uniform 2 symbols => total * 1.0 bits).
        let max_a = [u32::MAX, u32::MAX];
        let max_b = [u32::MAX, u32::MAX];
        let expected = 4.0 * f64::from(u32::MAX);
        let got = combined_shannon_entropy(&max_a, &max_b);
        assert!((got - expected).abs() / expected < 1e-12);
    }

    #[test]
    fn population_cost_handles_0_1_2_symbol_exact_and_large_symbol_cases() {
        assert_eq!(population_cost(&[0; 256]), 4.0);
        let mut one_low = [0u32; 256];
        one_low[1] = 100;
        assert_eq!(population_cost(&one_low), 4.0);

        let mut one_high = [0u32; 256];
        one_high[200] = 100;
        assert_eq!(population_cost(&one_high), 11.0);

        // Single symbol >= 256 must scale with RLE18 chunks and closely track actual header_bits.
        let mut one_2327 = vec![0u32; 2328];
        one_2327[2327] = 100;
        let est_2327 = population_cost(&one_2327);
        let actual_2327 =
            crate::lossless::encoder::huffman::HuffmanCode::build(&one_2327).header_bits() as f64;
        assert!(
            (est_2327 - actual_2327).abs() <= 16.0,
            "est={est_2327}, actual={actual_2327}"
        );

        // Highly skewed 2-symbol distribution still requires 1 bit per occurrence.
        let mut two = [0u32; 256];
        two[0] = 999;
        two[5] = 1;
        assert_eq!(population_cost(&two), 12.0 + 1000.0);
    }

    #[test]
    fn extra_bits_cost_counts_prefix_extra_bits() {
        let mut freqs = [0u32; 280];
        freqs[256] = 10; // code 0 -> 0 extra bits
        freqs[256 + 3] = 10; // code 3 -> 0 extra bits
        freqs[256 + 4] = 5; // code 4 -> 1 extra bit
        freqs[256 + 23] = 2; // code 23 -> 10 extra bits
        assert_eq!(extra_bits_cost(&freqs, 256, 24), 5 + 20);
    }
}
