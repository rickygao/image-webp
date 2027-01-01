//! RFC 9649 VP8L tiled 14-mode Predictor transform (modes 0..=13).

use crate::lossless::encoder::cost::{slog2_table, x_log2_x_u64, SLOG2_TABLE_SIZE};
use crate::lossless::encoder::lz77::{argb_alpha, argb_blue, argb_green, argb_red, pack_argb};

use super::{sub_pixels, subsample_size};

/// Number of valid RFC 9649 predictor modes (`0..=13`; modes 14 and 15 are never emitted).
pub(crate) const NUM_PREDICTOR_MODES: u8 = 14;

/// Mode-coherence bonus (in bits) favoring a tile mode that matches its left or top neighbor,
/// reflecting the reduced entropy of the predictor sub-image.
const NEIGHBOR_MODE_BONUS_BITS: f64 = 2.0;

/// Output of the forward tiled Predictor transform.
pub(crate) struct PredictorOutput {
    pub(crate) size_bits: u8,
    pub(crate) block_width: usize,
    /// Sub-image storing `pack_argb(0, 0, mode, 0)` per tile (`block_width * block_height`).
    pub(crate) modes: Vec<u32>,
    /// Residual ARGB pixels (`width * height`).
    pub(crate) residuals: Vec<u32>,
}

/// Selects a tile `size_bits` (`2..=9`) balancing spatial adaptation, sub-image overhead, and speed.
#[inline]
pub(crate) fn choose_predictor_size_bits(width: usize, height: usize) -> u8 {
    let pixels = width * height;
    if pixels <= 16_384 {
        3 // 8x8 tiles
    } else if pixels <= 4_194_304 {
        4 // 16x16 tiles
    } else {
        5 // 32x32 tiles
    }
}

/// Component-wise floor average `((a_c + b_c) / 2)` on all 4 channels in parallel.
#[inline(always)]
pub(crate) const fn avg2_pixels(a: u32, b: u32) -> u32 {
    (a & b) + (((a ^ b) & 0xfefe_fefe) >> 1)
}

#[inline(always)]
fn select_pixel(l: u32, t: u32, tl: u32) -> u32 {
    // RFC 9649 Section 3.3.1:
    // predict = l + t - tl => |predict - l| = |t - tl|, |predict - t| = |l - tl|.
    let pl = (i16::from(argb_alpha(t)) - i16::from(argb_alpha(tl))).abs()
        + (i16::from(argb_red(t)) - i16::from(argb_red(tl))).abs()
        + (i16::from(argb_green(t)) - i16::from(argb_green(tl))).abs()
        + (i16::from(argb_blue(t)) - i16::from(argb_blue(tl))).abs();
    let pt = (i16::from(argb_alpha(l)) - i16::from(argb_alpha(tl))).abs()
        + (i16::from(argb_red(l)) - i16::from(argb_red(tl))).abs()
        + (i16::from(argb_green(l)) - i16::from(argb_green(tl))).abs()
        + (i16::from(argb_blue(l)) - i16::from(argb_blue(tl))).abs();
    if pl < pt {
        l
    } else {
        t
    }
}

#[inline(always)]
fn clamp_add_subtract_full_byte(a: u8, b: u8, c: u8) -> u8 {
    (i16::from(a) + i16::from(b) - i16::from(c)).clamp(0, 255) as u8
}

#[inline(always)]
fn clamp_add_subtract_full_pixel(l: u32, t: u32, tl: u32) -> u32 {
    pack_argb(
        clamp_add_subtract_full_byte(argb_alpha(l), argb_alpha(t), argb_alpha(tl)),
        clamp_add_subtract_full_byte(argb_red(l), argb_red(t), argb_red(tl)),
        clamp_add_subtract_full_byte(argb_green(l), argb_green(t), argb_green(tl)),
        clamp_add_subtract_full_byte(argb_blue(l), argb_blue(t), argb_blue(tl)),
    )
}

#[inline(always)]
fn clamp_add_subtract_half_byte(a: u8, b: u8) -> u8 {
    // Truncated signed division `(a - b) / 2` matches RFC 9649 Section 3.3.1 & reverse_transform.
    let ai = i16::from(a);
    (ai + (ai - i16::from(b)) / 2).clamp(0, 255) as u8
}

#[inline(always)]
fn clamp_add_subtract_half_pixel(avg_lt: u32, tl: u32) -> u32 {
    pack_argb(
        clamp_add_subtract_half_byte(argb_alpha(avg_lt), argb_alpha(tl)),
        clamp_add_subtract_half_byte(argb_red(avg_lt), argb_red(tl)),
        clamp_add_subtract_half_byte(argb_green(avg_lt), argb_green(tl)),
        clamp_add_subtract_half_byte(argb_blue(avg_lt), argb_blue(tl)),
    )
}

/// Computes the exact RFC 9649 prediction for mode `0..=13`.
#[inline(always)]
pub(crate) fn predict_pixel(mode: u8, l: u32, t: u32, tl: u32, tr: u32) -> u32 {
    match mode {
        0 => 0xff00_0000,
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => avg2_pixels(avg2_pixels(l, tr), t),
        6 => avg2_pixels(l, tl),
        7 => avg2_pixels(l, t),
        8 => avg2_pixels(tl, t),
        9 => avg2_pixels(t, tr),
        10 => avg2_pixels(avg2_pixels(l, tl), avg2_pixels(t, tr)),
        11 => select_pixel(l, t, tl),
        12 => clamp_add_subtract_full_pixel(l, t, tl),
        13 => clamp_add_subtract_half_pixel(avg2_pixels(l, t), tl),
        _ => unreachable!(),
    }
}

/// Stack-allocated sparse histogram tracking only touched byte bins for fast per-tile scoring.
pub(super) struct SparseHist {
    counts: [u32; 256],
    touched: [u8; 256],
    touched_len: usize,
}

impl SparseHist {
    #[inline]
    pub(super) const fn new() -> Self {
        Self {
            counts: [0; 256],
            touched: [0; 256],
            touched_len: 0,
        }
    }

    #[inline(always)]
    pub(super) fn add(&mut self, sym: u8) {
        let slot = &mut self.counts[usize::from(sym)];
        if *slot == 0 {
            self.touched[self.touched_len] = sym;
            self.touched_len += 1;
        }
        *slot += 1;
    }

    /// Computes `sum_{t_i > 0} (xlog2x(accum[i] + t_i) - xlog2x(accum[i]))`.
    ///
    /// Maximizing this gain over candidate transforms on a fixed-size tile is mathematically
    /// identical to minimizing the combined Shannon entropy `H(accum + tile)`.
    #[inline]
    pub(super) fn combined_entropy_gain(
        &self,
        accum: &[u32; 256],
        table: &[f64; SLOG2_TABLE_SIZE],
    ) -> f64 {
        let mut gain = 0.0f64;
        for &sym in &self.touched[..self.touched_len] {
            let idx = usize::from(sym);
            let a = u64::from(accum[idx]);
            let t = u64::from(self.counts[idx]);
            gain += x_log2_x_u64(a + t, table) - x_log2_x_u64(a, table);
        }
        gain
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        for &sym in &self.touched[..self.touched_len] {
            self.counts[usize::from(sym)] = 0;
        }
        self.touched_len = 0;
    }
}

/// Applies the forward tiled Predictor transform, selecting per-tile modes (`0..=13`) to
/// minimize combined accumulated + tile channel entropy.
pub(crate) fn apply_predictor_transform(
    argb: &[u32],
    width: usize,
    height: usize,
    is_color: bool,
    is_alpha: bool,
) -> PredictorOutput {
    debug_assert_eq!(width * height, argb.len());

    let size_bits = choose_predictor_size_bits(width, height);
    let tile_size = 1usize << size_bits;
    let block_width = subsample_size(width, size_bits);
    let block_height = subsample_size(height, size_bits);

    let mut residuals = vec![0u32; argb.len()];
    let mut modes = vec![0u32; block_width * block_height];

    // Accumulated residual histograms across channels [G, R, B, A].
    let mut accum = [[0u32; 256]; 4];

    // Compute fixed border pixels (which ignore tile modes per RFC 9649 Section 3.3.1).
    let r0 = sub_pixels(argb[0], 0xff00_0000);
    residuals[0] = r0;
    record_pixel_into_accum(r0, &mut accum, is_color, is_alpha);

    for x in 1..width {
        let r = sub_pixels(argb[x], argb[x - 1]);
        residuals[x] = r;
        record_pixel_into_accum(r, &mut accum, is_color, is_alpha);
    }
    for y in 1..height {
        let idx = y * width;
        let r = sub_pixels(argb[idx], argb[idx - width]);
        residuals[idx] = r;
        record_pixel_into_accum(r, &mut accum, is_color, is_alpha);
    }

    let table = slog2_table();
    let mut tile_hists = [
        SparseHist::new(),
        SparseHist::new(),
        SparseHist::new(),
        SparseHist::new(),
    ];

    for ty in 0..block_height {
        let y_start = (ty * tile_size).max(1);
        let y_end = ((ty + 1) * tile_size).min(height);

        for tx in 0..block_width {
            let x_start = (tx * tile_size).max(1);
            let x_end = ((tx + 1) * tile_size).min(width);

            let left_mode = (tx > 0).then(|| argb_green(modes[ty * block_width + tx - 1]));
            let top_mode = (ty > 0).then(|| argb_green(modes[(ty - 1) * block_width + tx]));

            // Tile lies solely on the image border -> mode has no effect; match neighbor.
            if y_start >= y_end || x_start >= x_end {
                let fallback = left_mode.or(top_mode).unwrap_or(0);
                modes[ty * block_width + tx] = pack_argb(0, 0, fallback, 0);
                continue;
            }

            let mut best_mode = 0u8;
            let mut best_gain = f64::NEG_INFINITY;

            for mode in 0..NUM_PREDICTOR_MODES {
                dispatch_score_tile_mode(
                    mode,
                    argb,
                    width,
                    x_start..x_end,
                    y_start..y_end,
                    is_color,
                    is_alpha,
                    &mut tile_hists,
                );

                let mut gain = tile_hists[0].combined_entropy_gain(&accum[0], table);
                if is_color {
                    gain += tile_hists[1].combined_entropy_gain(&accum[1], table);
                    gain += tile_hists[2].combined_entropy_gain(&accum[2], table);
                }
                if is_alpha {
                    gain += tile_hists[3].combined_entropy_gain(&accum[3], table);
                }
                if left_mode == Some(mode) || top_mode == Some(mode) {
                    gain += NEIGHBOR_MODE_BONUS_BITS;
                }

                for h in &mut tile_hists {
                    h.clear();
                }

                if gain > best_gain {
                    best_gain = gain;
                    best_mode = mode;
                }
            }

            modes[ty * block_width + tx] = pack_argb(0, 0, best_mode, 0);

            // Emit winning tile residuals and update global accumulated histograms.
            emit_tile_residuals(
                argb,
                &mut residuals,
                width,
                x_start..x_end,
                y_start..y_end,
                best_mode,
                is_color,
                is_alpha,
                &mut accum,
            );
        }
    }

    PredictorOutput {
        size_bits,
        block_width,
        modes,
        residuals,
    }
}

#[inline(always)]
fn record_pixel_into_accum(res: u32, accum: &mut [[u32; 256]; 4], is_color: bool, is_alpha: bool) {
    accum[0][usize::from(argb_green(res))] += 1;
    if is_color {
        accum[1][usize::from(argb_red(res))] += 1;
        accum[2][usize::from(argb_blue(res))] += 1;
    }
    if is_alpha {
        accum[3][usize::from(argb_alpha(res))] += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_score_tile_mode(
    mode: u8,
    argb: &[u32],
    width: usize,
    xs: std::ops::Range<usize>,
    ys: std::ops::Range<usize>,
    is_color: bool,
    is_alpha: bool,
    hists: &mut [SparseHist; 4],
) {
    match mode {
        0 => score_tile_mode::<0>(argb, width, xs, ys, is_color, is_alpha, hists),
        1 => score_tile_mode::<1>(argb, width, xs, ys, is_color, is_alpha, hists),
        2 => score_tile_mode::<2>(argb, width, xs, ys, is_color, is_alpha, hists),
        3 => score_tile_mode::<3>(argb, width, xs, ys, is_color, is_alpha, hists),
        4 => score_tile_mode::<4>(argb, width, xs, ys, is_color, is_alpha, hists),
        5 => score_tile_mode::<5>(argb, width, xs, ys, is_color, is_alpha, hists),
        6 => score_tile_mode::<6>(argb, width, xs, ys, is_color, is_alpha, hists),
        7 => score_tile_mode::<7>(argb, width, xs, ys, is_color, is_alpha, hists),
        8 => score_tile_mode::<8>(argb, width, xs, ys, is_color, is_alpha, hists),
        9 => score_tile_mode::<9>(argb, width, xs, ys, is_color, is_alpha, hists),
        10 => score_tile_mode::<10>(argb, width, xs, ys, is_color, is_alpha, hists),
        11 => score_tile_mode::<11>(argb, width, xs, ys, is_color, is_alpha, hists),
        12 => score_tile_mode::<12>(argb, width, xs, ys, is_color, is_alpha, hists),
        13 => score_tile_mode::<13>(argb, width, xs, ys, is_color, is_alpha, hists),
        _ => unreachable!(),
    }
}

/// Const-generic per-mode inner loop so LLVM eliminates the 14-way branch and skips unused
/// neighbor loads for every mode.
fn score_tile_mode<const MODE: u8>(
    argb: &[u32],
    width: usize,
    xs: std::ops::Range<usize>,
    ys: std::ops::Range<usize>,
    is_color: bool,
    is_alpha: bool,
    hists: &mut [SparseHist; 4],
) {
    for y in ys {
        let row_off = y * width;
        for x in xs.clone() {
            let idx = row_off + x;
            let l = argb[idx - 1];
            let t = argb[idx - width];
            let tl = argb[idx - width - 1];
            // Note: at x == width - 1, `idx - width + 1 == row_off`, matching RFC 9649 & decoder.
            let tr = argb[idx - width + 1];
            let pred = predict_pixel(MODE, l, t, tl, tr);
            let res = sub_pixels(argb[idx], pred);

            hists[0].add(argb_green(res));
            if is_color {
                hists[1].add(argb_red(res));
                hists[2].add(argb_blue(res));
            }
            if is_alpha {
                hists[3].add(argb_alpha(res));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_tile_residuals(
    argb: &[u32],
    residuals: &mut [u32],
    width: usize,
    xs: std::ops::Range<usize>,
    ys: std::ops::Range<usize>,
    mode: u8,
    is_color: bool,
    is_alpha: bool,
    accum: &mut [[u32; 256]; 4],
) {
    for y in ys {
        let row_off = y * width;
        for x in xs.clone() {
            let idx = row_off + x;
            let l = argb[idx - 1];
            let t = argb[idx - width];
            let tl = argb[idx - width - 1];
            let tr = argb[idx - width + 1];
            let pred = predict_pixel(mode, l, t, tl, tr);
            let res = sub_pixels(argb[idx], pred);
            residuals[idx] = res;
            record_pixel_into_accum(res, accum, is_color, is_alpha);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lossless::decoder::reverse_transform::apply_predictor_transform as decode_predictor;

    fn argb_to_rgba(argb: &[u32]) -> Vec<u8> {
        argb.iter()
            .flat_map(|&p| [argb_red(p), argb_green(p), argb_blue(p), argb_alpha(p)])
            .collect()
    }

    #[test]
    fn swar_avg2_and_sub_pixels_match_exact_byte_arithmetic_exhaustively() {
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                let pa = pack_argb(a, b, a.wrapping_add(17), b.wrapping_add(93));
                let pb = pack_argb(b, a, b.wrapping_add(41), a.wrapping_add(7));

                let avg = avg2_pixels(pa, pb);
                assert_eq!(argb_alpha(avg), ((u16::from(a) + u16::from(b)) / 2) as u8);
                assert_eq!(argb_red(avg), ((u16::from(b) + u16::from(a)) / 2) as u8);
                assert_eq!(
                    argb_green(avg),
                    ((u16::from(a.wrapping_add(17)) + u16::from(b.wrapping_add(41))) / 2) as u8
                );
                assert_eq!(
                    argb_blue(avg),
                    ((u16::from(b.wrapping_add(93)) + u16::from(a.wrapping_add(7))) / 2) as u8
                );

                let diff = sub_pixels(pa, pb);
                assert_eq!(argb_alpha(diff), a.wrapping_sub(b));
                assert_eq!(argb_red(diff), b.wrapping_sub(a));
                assert_eq!(
                    argb_green(diff),
                    a.wrapping_add(17).wrapping_sub(b.wrapping_add(41))
                );
                assert_eq!(
                    argb_blue(diff),
                    b.wrapping_add(93).wrapping_sub(a.wrapping_add(7))
                );
            }
        }
    }

    #[test]
    fn all_14_predictor_modes_roundtrip_against_decoder_including_edges_and_wrapping() {
        // Test dimensions covering 1x1, 1xN, Nx1, and multi-block non-power-of-two grids.
        let dims = [(1usize, 1usize), (1, 9), (9, 1), (17, 13)];

        for &(width, height) in &dims {
            // Craft pixels exercising 0x00/0xFF wraparound edges, high contrast, and odd averages.
            let mut argb = Vec::with_capacity(width * height);
            let mut state = 0x517c_c1b7_2722_0a95u64 ^ ((width as u64) << 16) ^ (height as u64);
            for i in 0..width * height {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let p = match i % 7 {
                    0 => 0x0000_0000,
                    1 => 0xffff_ffff,
                    2 => 0x00ff_00ff,
                    3 => 0xff00_ff00,
                    _ => state as u32,
                };
                argb.push(p);
            }
            let expected_rgba = argb_to_rgba(&argb);

            for mode in 0..NUM_PREDICTOR_MODES {
                let mut residuals = vec![0u32; argb.len()];
                residuals[0] = sub_pixels(argb[0], 0xff00_0000);
                for x in 1..width {
                    residuals[x] = sub_pixels(argb[x], argb[x - 1]);
                }
                for y in 1..height {
                    let row_off = y * width;
                    residuals[row_off] = sub_pixels(argb[row_off], argb[row_off - width]);
                    for x in 1..width {
                        let idx = row_off + x;
                        let pred = predict_pixel(
                            mode,
                            argb[idx - 1],
                            argb[idx - width],
                            argb[idx - width - 1],
                            argb[idx - width + 1],
                        );
                        residuals[idx] = sub_pixels(argb[idx], pred);
                    }
                }

                let size_bits = 2u8;
                let bw = subsample_size(width, size_bits);
                let bh = subsample_size(height, size_bits);
                let pred_sub = vec![pack_argb(0, 0, mode, 0); bw * bh];

                let mut decoded = argb_to_rgba(&residuals);
                decode_predictor(
                    &mut decoded,
                    width as u16,
                    height as u16,
                    size_bits,
                    &argb_to_rgba(&pred_sub),
                )
                .unwrap();

                assert_eq!(
                    decoded, expected_rgba,
                    "predictor mode {mode} mismatch on {width}x{height}"
                );
            }
        }
    }

    #[test]
    fn tiled_predictor_never_emits_modes_above_13_and_roundtrips() {
        let width = 37usize;
        let height = 29usize;
        let mut argb = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                argb.push(pack_argb(
                    255,
                    ((x * 7 + y * 3) & 0xff) as u8,
                    ((x * 2 + y * 11) & 0xff) as u8,
                    ((x.wrapping_mul(y) + 5) & 0xff) as u8,
                ));
            }
        }

        let out = apply_predictor_transform(&argb, width, height, true, false);
        for &m in &out.modes {
            assert!(
                argb_green(m) < NUM_PREDICTOR_MODES,
                "emitted invalid predictor mode {}",
                argb_green(m)
            );
        }

        let mut decoded = argb_to_rgba(&out.residuals);
        decode_predictor(
            &mut decoded,
            width as u16,
            height as u16,
            out.size_bits,
            &argb_to_rgba(&out.modes),
        )
        .unwrap();
        assert_eq!(decoded, argb_to_rgba(&argb));
    }
}
