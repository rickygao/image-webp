//! RFC 9649 VP8L tiled 14-mode Predictor transform (modes 0..=13).

use crate::lossless::encoder::cost::{slog2_table, x_log2_x_u64, SLOG2_TABLE_SIZE};
use crate::lossless::encoder::lz77::{argb_alpha, argb_blue, argb_green, argb_red, pack_argb};
use crate::lossless::encoder::ImageView;

use super::{sub_pixels, subsample_size, ChannelFlags, ChannelHistograms, TileRect};

/// Number of valid RFC 9649 predictor modes (`0..=13`; modes 14 and 15 are never emitted).
#[cfg(test)]
pub(crate) const NUM_PREDICTOR_MODES: u8 = 14;

/// Mode-coherence bonus (in bits) favoring a tile mode that matches its left or top neighbor,
/// reflecting the reduced entropy of the predictor sub-image.
const NEIGHBOR_MODE_BONUS_BITS: f64 = 2.0;

/// Analysis plan produced by [`select_predictor_modes`] without allocating a full-resolution
/// residual raster.
pub(crate) struct PredictorPlan {
    pub(crate) size_bits: u8,
    pub(crate) block_width: usize,
    /// Sub-image storing `pack_argb(255, 0, mode, 0)` per tile (`block_width * block_height`).
    pub(crate) modes: Vec<u32>,
    /// Exact residual channel histograms (`[G, R, B, A]`) for profitability gating and Cross-Color.
    pub(crate) residual_hists: ChannelHistograms,
}

/// Selects a tile `size_bits` (`2..=9`) balancing spatial adaptation, sub-image overhead, and speed.
#[inline]
pub(crate) fn choose_predictor_size_bits(width: usize, height: usize) -> u8 {
    let pixels = width * height;
    if pixels <= 16_384 {
        3 // 8x8 tiles
    } else if pixels < 1_048_576 {
        4 // 16x16 tiles
    } else {
        5 // 32x32 tiles
    }
}

/// Component-wise floor average `((a_c + b_c) / 2)` on all 4 channels in parallel.
#[inline]
pub(crate) const fn avg2_pixels(a: u32, b: u32) -> u32 {
    (a & b) + (((a ^ b) & 0xfefe_fefe) >> 1)
}

#[inline]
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

#[inline]
fn clamp_add_subtract_full_byte(a: u8, b: u8, c: u8) -> u8 {
    (i16::from(a) + i16::from(b) - i16::from(c)).clamp(0, 255) as u8
}

#[inline]
fn clamp_add_subtract_full_pixel(l: u32, t: u32, tl: u32) -> u32 {
    pack_argb(
        clamp_add_subtract_full_byte(argb_alpha(l), argb_alpha(t), argb_alpha(tl)),
        clamp_add_subtract_full_byte(argb_red(l), argb_red(t), argb_red(tl)),
        clamp_add_subtract_full_byte(argb_green(l), argb_green(t), argb_green(tl)),
        clamp_add_subtract_full_byte(argb_blue(l), argb_blue(t), argb_blue(tl)),
    )
}

#[inline]
fn clamp_add_subtract_half_byte(a: u8, b: u8) -> u8 {
    // Truncated signed division `(a - b) / 2` matches RFC 9649 Section 3.3.1 & reverse_transform.
    let ai = i16::from(a);
    (ai + (ai - i16::from(b)) / 2).clamp(0, 255) as u8
}

#[inline]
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

    #[inline]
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

    #[inline]
    pub(super) fn commit_into(&mut self, accum: &mut [u32; 256]) {
        for &sym in &self.touched[..self.touched_len] {
            let idx = usize::from(sym);
            accum[idx] += self.counts[idx];
            self.counts[idx] = 0;
        }
        self.touched_len = 0;
    }
}

/// Core 6 predictor modes (`Black`, `Left`, `Top`, `Avg2(L,T)`, `Select`, `ClampFull`)
/// evaluated by [`PredictorStrategy::TiledFast`].
const FAST_PREDICTOR_MODES: [u8; 6] = [0, 1, 2, 7, 11, 12];

/// Analyzes `view` and selects per-tile Predictor modes (`0..=13`) minimizing combined
/// accumulated + tile channel entropy, without allocating a full-resolution residual buffer.
///
/// When `fast_mode` is `true`, searches only the 6 core modes on coarser tiles.
/// When `exact` is `false` and `channels.is_alpha` is `true`, RGB residuals of `alpha == 0` pixels
/// are treated as `0` (matching [`smooth_transparent_for_predictor`]).
pub(crate) fn select_predictor_modes(
    view: ImageView<'_>,
    channels: ChannelFlags,
    fast_mode: bool,
    exact: bool,
) -> PredictorPlan {
    let ImageView {
        argb,
        width,
        height,
    } = view;
    let ChannelFlags { is_color, is_alpha } = channels;

    let base_bits = choose_predictor_size_bits(width, height);
    let size_bits = if fast_mode {
        (base_bits + 1).min(6)
    } else {
        base_bits
    };
    let tile_size = 1usize << size_bits;
    let block_width = subsample_size(width, size_bits);
    let block_height = subsample_size(height, size_bits);

    let mut modes = vec![0u32; block_width * block_height];
    let mut residual_hists = ChannelHistograms::default();
    let zero_transparent_rgb = is_alpha && !exact;

    let mut add_border_residual = |orig: u32, pred: u32| {
        let mut res = sub_pixels(orig, pred);
        if zero_transparent_rgb && argb_alpha(orig) == 0 {
            res &= 0xff00_0000;
        }
        residual_hists.add_pixel(res, is_color, is_alpha);
    };
    add_border_residual(argb[0], 0xff00_0000);
    for x in 1..width {
        add_border_residual(argb[x], argb[x - 1]);
    }
    for y in 1..height {
        let idx = y * width;
        add_border_residual(argb[idx], argb[idx - width]);
    }

    let table = slog2_table();
    let mut hist_pair = [
        [
            SparseHist::new(),
            SparseHist::new(),
            SparseHist::new(),
            SparseHist::new(),
        ],
        [
            SparseHist::new(),
            SparseHist::new(),
            SparseHist::new(),
            SparseHist::new(),
        ],
    ];
    let mut cur_slot = 0usize;
    let mut best_slot = 1usize;

    let all_modes: [u8; 14] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    let candidate_modes: &[u8] = if fast_mode {
        &FAST_PREDICTOR_MODES
    } else {
        &all_modes
    };

    for ty in 0..block_height {
        let y_start = (ty * tile_size).max(1);
        let y_end = ((ty + 1) * tile_size).min(height);

        for tx in 0..block_width {
            let tile = TileRect {
                x_start: (tx * tile_size).max(1),
                x_end: ((tx + 1) * tile_size).min(width),
                y_start,
                y_end,
            };

            let left_mode = (tx > 0).then(|| argb_green(modes[ty * block_width + tx - 1]));
            let top_mode = (ty > 0).then(|| argb_green(modes[(ty - 1) * block_width + tx]));

            if tile.is_empty() {
                let fallback = left_mode.or(top_mode).unwrap_or(0);
                // RFC 9649 Section 3.5.1: opaque carrier alpha A = 255.
                modes[ty * block_width + tx] = pack_argb(255, 0, fallback, 0);
                continue;
            }

            let tile_ctx = TileScoreCtx {
                view,
                tile,
                channels,
                zero_transparent_rgb,
            };
            let mut best_mode = 0u8;
            let mut best_gain = f64::NEG_INFINITY;

            for &mode in candidate_modes {
                let tile_hists = &mut hist_pair[cur_slot];
                dispatch_score_tile_mode(mode, tile_ctx, tile_hists);

                let mut gain =
                    tile_hists[0].combined_entropy_gain(&residual_hists.channels[0], table);
                if is_color {
                    gain += tile_hists[1].combined_entropy_gain(&residual_hists.channels[1], table);
                    gain += tile_hists[2].combined_entropy_gain(&residual_hists.channels[2], table);
                }
                if is_alpha {
                    gain += tile_hists[3].combined_entropy_gain(&residual_hists.channels[3], table);
                }
                if left_mode == Some(mode) || top_mode == Some(mode) {
                    gain += NEIGHBOR_MODE_BONUS_BITS;
                }

                if gain > best_gain {
                    best_gain = gain;
                    best_mode = mode;
                    std::mem::swap(&mut cur_slot, &mut best_slot);
                }
                for h in &mut hist_pair[cur_slot] {
                    h.clear();
                }
            }

            modes[ty * block_width + tx] = pack_argb(255, 0, best_mode, 0);

            let best_hists = &mut hist_pair[best_slot];
            best_hists[0].commit_into(&mut residual_hists.channels[0]);
            if is_color {
                best_hists[1].commit_into(&mut residual_hists.channels[1]);
                best_hists[2].commit_into(&mut residual_hists.channels[2]);
            }
            if is_alpha {
                best_hists[3].commit_into(&mut residual_hists.channels[3]);
            }
        }
    }

    PredictorPlan {
        size_bits,
        block_width,
        modes,
        residual_hists,
    }
}

/// Forward-raster `exact = false` pre-pass replacing RGB of `alpha == 0` pixels with their exact
/// predicted RGB so [`apply_predictor_in_place`] produces `(0, 0, 0)` RGB residuals across
/// transparent cutouts while keeping every `alpha > 0` pixel bit-exact and `alpha == 0` unchanged.
pub(crate) fn smooth_transparent_for_predictor(
    argb: &mut [u32],
    width: usize,
    height: usize,
    size_bits: u8,
    modes: &[u32],
) {
    debug_assert_eq!(width * height, argb.len());
    let block_width = subsample_size(width, size_bits);

    if argb_alpha(argb[0]) == 0 {
        argb[0] = 0;
    }
    for x in 1..width {
        if argb_alpha(argb[x]) == 0 {
            argb[x] = argb[x - 1] & 0x00ff_ffff;
        }
    }
    for y in 1..height {
        let row_off = y * width;
        if argb_alpha(argb[row_off]) == 0 {
            argb[row_off] = argb[row_off - width] & 0x00ff_ffff;
        }
        let mode_row_off = (y >> size_bits) * block_width;
        for x in 1..width {
            let idx = row_off + x;
            if argb_alpha(argb[idx]) == 0 {
                let mode = argb_green(modes[mode_row_off + (x >> size_bits)]);
                let pred = predict_pixel(
                    mode,
                    argb[idx - 1],
                    argb[idx - width],
                    argb[idx - width - 1],
                    argb[idx - width + 1],
                );
                argb[idx] = pred & 0x00ff_ffff;
            }
        }
    }
}

/// Single-pass O(N) fixed Mode 7 (`Avg2(L, T)`) Predictor applied in place (`size_bits = 9`),
/// returning `(size_bits, block_width, uniform_mode_data)`.
pub(crate) fn apply_fixed_avg2_predictor_in_place(
    argb: &mut [u32],
    width: usize,
    height: usize,
) -> (u8, usize, Vec<u32>) {
    debug_assert_eq!(width * height, argb.len());
    const SIZE_BITS: u8 = 9;

    for y in (1..height).rev() {
        let row_off = y * width;
        for x in (1..width).rev() {
            let idx = row_off + x;
            let pred = avg2_pixels(argb[idx - 1], argb[idx - width]);
            argb[idx] = sub_pixels(argb[idx], pred);
        }
        argb[row_off] = sub_pixels(argb[row_off], argb[row_off - width]);
    }
    for x in (1..width).rev() {
        argb[x] = sub_pixels(argb[x], argb[x - 1]);
    }
    argb[0] = sub_pixels(argb[0], 0xff00_0000);

    let block_width = subsample_size(width, SIZE_BITS);
    let block_height = subsample_size(height, SIZE_BITS);
    let modes = vec![pack_argb(255, 0, 7, 0); block_width * block_height];
    (SIZE_BITS, block_width, modes)
}

/// Component-wise wrapping addition `(a_c + b_c) mod 256` on all 4 channels in parallel.
#[inline]
const fn add_pixels(a: u32, b: u32) -> u32 {
    let rb = ((a & 0x00ff_00ff) + (b & 0x00ff_00ff)) & 0x00ff_00ff;
    let ag = (((a >> 8) & 0x00ff_00ff) + ((b >> 8) & 0x00ff_00ff)) & 0x00ff_00ff;
    rb | (ag << 8)
}

/// Exact in-place inverse of [`apply_predictor_in_place`] in forward raster order (`0` extra
/// allocations), used to roll back a speculative palette predictor without retaining a 3rd raster.
pub(crate) fn undo_predictor_in_place(
    argb: &mut [u32],
    width: usize,
    height: usize,
    size_bits: u8,
    modes: &[u32],
) {
    debug_assert_eq!(width * height, argb.len());
    let block_width = subsample_size(width, size_bits);
    debug_assert_eq!(block_width * subsample_size(height, size_bits), modes.len());

    argb[0] = add_pixels(argb[0], 0xff00_0000);
    for x in 1..width {
        argb[x] = add_pixels(argb[x], argb[x - 1]);
    }
    for y in 1..height {
        let row_off = y * width;
        argb[row_off] = add_pixels(argb[row_off], argb[row_off - width]);
        let mode_row_off = (y >> size_bits) * block_width;
        for x in 1..width {
            let idx = row_off + x;
            let mode = argb_green(modes[mode_row_off + (x >> size_bits)]);
            let pred = predict_pixel(
                mode,
                argb[idx - 1],
                argb[idx - width],
                argb[idx - width - 1],
                argb[idx - width + 1],
            );
            argb[idx] = add_pixels(argb[idx], pred);
        }
    }
}

/// Applies the forward tiled Predictor transform in place in reverse raster order (`0` extra
/// full-resolution allocations).
///
/// Order invariant: rows decrease `y = height - 1 ..= 1` so row `y - 1` is untouched; within each
/// row, tile spans decrease `tx = block_width - 1 ..= 0` and pixels decrease `x = x_end - 1 ..= 1`
/// before `x = 0`, so both `L = (x - 1, y)` and right-edge `TR = (0, y)` remain unmodified.
pub(crate) fn apply_predictor_in_place(
    argb: &mut [u32],
    width: usize,
    height: usize,
    size_bits: u8,
    modes: &[u32],
) {
    debug_assert_eq!(width * height, argb.len());
    let tile_size = 1usize << size_bits;
    let block_width = subsample_size(width, size_bits);
    debug_assert_eq!(block_width * subsample_size(height, size_bits), modes.len());

    for y in (1..height).rev() {
        let row_off = y * width;
        let mode_row_off = (y >> size_bits) * block_width;
        for tx in (0..block_width).rev() {
            let x_start = (tx * tile_size).max(1);
            let x_end = ((tx + 1) * tile_size).min(width);
            if x_start >= x_end {
                continue;
            }
            let mode = argb_green(modes[mode_row_off + tx]);
            dispatch_apply_row_span_in_place(mode, argb, width, row_off, x_start..x_end);
        }
        // Left border (`x == 0, y >= 1`) always predicts Top.
        argb[row_off] = sub_pixels(argb[row_off], argb[row_off - width]);
    }

    // Top border (`y == 0, x >= 1`) always predicts Left.
    for x in (1..width).rev() {
        argb[x] = sub_pixels(argb[x], argb[x - 1]);
    }

    // Origin `(0, 0)` always predicts `0xFF00_0000`.
    argb[0] = sub_pixels(argb[0], 0xff00_0000);
}

#[inline]
fn apply_row_span_in_place<const MODE: u8>(
    argb: &mut [u32],
    width: usize,
    row_off: usize,
    xs: std::ops::Range<usize>,
) {
    for x in xs.rev() {
        let idx = row_off + x;
        let l = argb[idx - 1];
        let t = argb[idx - width];
        let tl = argb[idx - width - 1];
        // Safe at x == width - 1 because `idx - width + 1 == row_off` (x = 0) is updated after the span loop.
        let tr = argb[idx - width + 1];
        argb[idx] = sub_pixels(argb[idx], predict_pixel(MODE, l, t, tl, tr));
    }
}

fn dispatch_apply_row_span_in_place(
    mode: u8,
    argb: &mut [u32],
    width: usize,
    row_off: usize,
    xs: std::ops::Range<usize>,
) {
    match mode {
        0 => apply_row_span_in_place::<0>(argb, width, row_off, xs),
        1 => apply_row_span_in_place::<1>(argb, width, row_off, xs),
        2 => apply_row_span_in_place::<2>(argb, width, row_off, xs),
        3 => apply_row_span_in_place::<3>(argb, width, row_off, xs),
        4 => apply_row_span_in_place::<4>(argb, width, row_off, xs),
        5 => apply_row_span_in_place::<5>(argb, width, row_off, xs),
        6 => apply_row_span_in_place::<6>(argb, width, row_off, xs),
        7 => apply_row_span_in_place::<7>(argb, width, row_off, xs),
        8 => apply_row_span_in_place::<8>(argb, width, row_off, xs),
        9 => apply_row_span_in_place::<9>(argb, width, row_off, xs),
        10 => apply_row_span_in_place::<10>(argb, width, row_off, xs),
        11 => apply_row_span_in_place::<11>(argb, width, row_off, xs),
        12 => apply_row_span_in_place::<12>(argb, width, row_off, xs),
        13 => apply_row_span_in_place::<13>(argb, width, row_off, xs),
        _ => unreachable!("invalid predictor mode {mode}"),
    }
}

#[derive(Copy, Clone)]
struct TileScoreCtx<'a> {
    view: ImageView<'a>,
    tile: TileRect,
    channels: ChannelFlags,
    zero_transparent_rgb: bool,
}

fn dispatch_score_tile_mode(mode: u8, ctx: TileScoreCtx<'_>, hists: &mut [SparseHist; 4]) {
    macro_rules! dispatch {
        ($($m:literal),+) => {
            match mode {
                $($m => score_tile_mode::<$m>(ctx, hists),)+
                _ => unreachable!(),
            }
        };
    }
    dispatch!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13);
}

fn score_tile_mode<const MODE: u8>(ctx: TileScoreCtx<'_>, hists: &mut [SparseHist; 4]) {
    let ImageView { argb, width, .. } = ctx.view;
    let TileRect {
        x_start,
        x_end,
        y_start,
        y_end,
    } = ctx.tile;
    let ChannelFlags { is_color, is_alpha } = ctx.channels;

    for y in y_start..y_end {
        let row_off = y * width;
        for x in x_start..x_end {
            let idx = row_off + x;
            let orig = argb[idx];
            let l = argb[idx - 1];
            let t = argb[idx - width];
            let tl = argb[idx - width - 1];
            // At x == width - 1, `idx - width + 1 == row_off`, matching RFC 9649 & decoder.
            let tr = argb[idx - width + 1];
            let pred = predict_pixel(MODE, l, t, tl, tr);
            let mut res = sub_pixels(orig, pred);
            if ctx.zero_transparent_rgb && argb_alpha(orig) == 0 {
                res &= 0xff00_0000;
            }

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
    fn in_place_predictor_matches_out_of_place_reference_across_all_14_modes_and_geometries() {
        let dims = [(1usize, 1usize), (1, 9), (9, 1), (17, 13), (37, 29)];
        for &(width, height) in &dims {
            let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ ((width as u64) << 12) ^ (height as u64);
            // Mix extreme 0x00/0xFF wraparound edges with pseudo-random pixels.
            let orig: Vec<u32> = (0..width * height)
                .map(|i| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    match i % 7 {
                        0 => 0x0000_0000,
                        1 => 0xffff_ffff,
                        2 => 0x00ff_00ff,
                        3 => 0xff00_ff00,
                        _ => state as u32,
                    }
                })
                .collect();
            let expected_rgba = argb_to_rgba(&orig);

            // 1. Test every uniform mode 0..=13 (explicitly covering right-edge TR = (0, y)).
            let size_bits = 2u8;
            let bw = subsample_size(width, size_bits);
            let bh = subsample_size(height, size_bits);
            for mode in 0..NUM_PREDICTOR_MODES {
                let modes = vec![pack_argb(0, 0, mode, 0); bw * bh];
                let mut ref_out = vec![0u32; orig.len()];
                ref_out[0] = sub_pixels(orig[0], 0xff00_0000);
                for x in 1..width {
                    ref_out[x] = sub_pixels(orig[x], orig[x - 1]);
                }
                for y in 1..height {
                    let row_off = y * width;
                    ref_out[row_off] = sub_pixels(orig[row_off], orig[row_off - width]);
                    for x in 1..width {
                        let idx = row_off + x;
                        ref_out[idx] = sub_pixels(
                            orig[idx],
                            predict_pixel(
                                mode,
                                orig[idx - 1],
                                orig[idx - width],
                                orig[idx - width - 1],
                                orig[idx - width + 1],
                            ),
                        );
                    }
                }

                let mut in_place = orig.clone();
                apply_predictor_in_place(&mut in_place, width, height, size_bits, &modes);
                assert_eq!(
                    in_place, ref_out,
                    "in-place mismatch for mode {mode} on {width}x{height}"
                );

                // Also verify against the production decoder for every individual mode 0..=13.
                let mut decoded = argb_to_rgba(&in_place);
                decode_predictor(
                    &mut decoded,
                    width as u16,
                    height as u16,
                    size_bits,
                    &argb_to_rgba(&modes),
                )
                .unwrap();
                assert_eq!(
                    decoded, expected_rgba,
                    "decoder roundtrip mismatch for mode {mode} on {width}x{height}"
                );
            }

            // 2. Test mixed multi-tile selected modes and verify residual_hists + A=255 carrier.
            let plan = select_predictor_modes(
                ImageView::new(&orig, width, height),
                ChannelFlags {
                    is_color: true,
                    is_alpha: true,
                },
                false,
                true,
            );
            for &m in &plan.modes {
                assert!(argb_green(m) < NUM_PREDICTOR_MODES);
                assert_eq!(argb_alpha(m), 255);
            }
            let mut work = orig.clone();
            apply_predictor_in_place(&mut work, width, height, plan.size_bits, &plan.modes);

            let actual_hists = ChannelHistograms::from_argb(&work, true, true);
            assert_eq!(
                plan.residual_hists.channels, actual_hists.channels,
                "retained residual_hists mismatch on {width}x{height}"
            );

            let mut decoded = argb_to_rgba(&work);
            decode_predictor(
                &mut decoded,
                width as u16,
                height as u16,
                plan.size_bits,
                &argb_to_rgba(&plan.modes),
            )
            .unwrap();
            assert_eq!(decoded, expected_rgba);

            // 3. Test O(N) FixedAvg2 predictor roundtrip against production decoder.
            let mut fixed_work = orig.clone();
            let (f_bits, _, f_modes) =
                apply_fixed_avg2_predictor_in_place(&mut fixed_work, width, height);
            assert!(f_modes.iter().all(|&m| m == pack_argb(255, 0, 7, 0)));
            let mut fixed_dec = argb_to_rgba(&fixed_work);
            decode_predictor(
                &mut fixed_dec,
                width as u16,
                height as u16,
                f_bits,
                &argb_to_rgba(&f_modes),
            )
            .unwrap();
            assert_eq!(fixed_dec, expected_rgba);
        }
    }
}
