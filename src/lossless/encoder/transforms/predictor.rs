//! RFC 9649 VP8L tiled 14-mode Predictor transform.

use crate::lossless::encoder::cost::{slog2_table, x_log2_x_u64, SLOG2_TABLE_SIZE};
use crate::lossless::encoder::pixel::{
    add_pixels, argb_alpha, argb_blue, argb_green, argb_red, avg2_pixels, pack_argb, sub_pixels,
};
use crate::lossless::encoder::ImageView;

use super::{subsample_size, ChannelHistograms, TileRect, WorkingChannels};

#[cfg(test)]
pub(crate) const NUM_PREDICTOR_MODES: u8 = 14;

const NEIGHBOR_MODE_BONUS_BITS: f64 = 2.0;
const MAX_PRED_TILE_SIZE: usize = 64;

pub(crate) struct PredictorPlan {
    pub(crate) size_bits: u8,
    pub(crate) block_width: usize,
    /// Packed as `pack_argb(255, 0, mode, 0)` per tile (`block_width * block_height`).
    pub(crate) modes: Vec<u32>,
    pub(crate) residual_hists: ChannelHistograms,
}

pub(crate) fn choose_predictor_size_bits(width: usize, height: usize) -> u8 {
    let pixels = width * height;
    if pixels <= 16_384 {
        3
    } else if pixels < 1_048_576 {
        4
    } else {
        5
    }
}

fn select_pixel(l: u32, t: u32, tl: u32) -> u32 {
    // RFC 9649 Section 3.5.1: predict = l + t - tl => |predict - l| = |t - tl|, |predict - t| = |l - tl|.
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

fn clamp_add_subtract_full_byte(a: u8, b: u8, c: u8) -> u8 {
    (i16::from(a) + i16::from(b) - i16::from(c)).clamp(0, 255) as u8
}

fn clamp_add_subtract_full_pixel(l: u32, t: u32, tl: u32) -> u32 {
    pack_argb(
        clamp_add_subtract_full_byte(argb_alpha(l), argb_alpha(t), argb_alpha(tl)),
        clamp_add_subtract_full_byte(argb_red(l), argb_red(t), argb_red(tl)),
        clamp_add_subtract_full_byte(argb_green(l), argb_green(t), argb_green(tl)),
        clamp_add_subtract_full_byte(argb_blue(l), argb_blue(t), argb_blue(tl)),
    )
}

fn clamp_add_subtract_half_byte(a: u8, b: u8) -> u8 {
    // Truncated signed division `(a - b) / 2` matches RFC 9649 Section 3.5.1.
    let ai = i16::from(a);
    (ai + (ai - i16::from(b)) / 2).clamp(0, 255) as u8
}

fn clamp_add_subtract_half_pixel(avg_lt: u32, tl: u32) -> u32 {
    pack_argb(
        clamp_add_subtract_half_byte(argb_alpha(avg_lt), argb_alpha(tl)),
        clamp_add_subtract_half_byte(argb_red(avg_lt), argb_red(tl)),
        clamp_add_subtract_half_byte(argb_green(avg_lt), argb_green(tl)),
        clamp_add_subtract_half_byte(argb_blue(avg_lt), argb_blue(tl)),
    )
}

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

pub(super) struct SparseHist {
    counts: [u32; 256],
    touched: [u8; 256],
    touched_len: usize,
}

impl SparseHist {
    pub(super) const fn new() -> Self {
        Self {
            counts: [0; 256],
            touched: [0; 256],
            touched_len: 0,
        }
    }

    pub(super) fn add(&mut self, sym: u8) {
        let slot = &mut self.counts[usize::from(sym)];
        if *slot == 0 {
            self.touched[self.touched_len] = sym;
            self.touched_len += 1;
        }
        *slot += 1;
    }

    /// Computes `sum_{t_i > 0} (xlog2x(accum[i] + t_i) - xlog2x(accum[i]))`; maximizing this over
    /// fixed-size tile candidates minimizes the combined Shannon entropy `H(accum + tile)`.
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

    pub(super) fn clear(&mut self) {
        for &sym in &self.touched[..self.touched_len] {
            self.counts[usize::from(sym)] = 0;
        }
        self.touched_len = 0;
    }

    pub(super) fn commit_into(&mut self, accum: &mut [u32; 256]) {
        for &sym in &self.touched[..self.touched_len] {
            let idx = usize::from(sym);
            accum[idx] += self.counts[idx];
            self.counts[idx] = 0;
        }
        self.touched_len = 0;
    }
}

/// Returns `Some(pixel)` when every pixel inside `tile` and every predictor neighbor (`L`, `T`,
/// `TL`, `TR`, including right-edge wraparound `(0, y)`) equals `pixel`, and `smooth_transparent`
/// leaves `pixel` invariant across all modes `0..=13`.
fn uniform_tile_neighborhood(
    view: ImageView<'_>,
    tile: TileRect,
    smooth_boundary: Option<SmoothTileBoundary<'_>>,
) -> Option<u32> {
    let ImageView { argb, width, .. } = view;
    let TileRect {
        x_start,
        x_end,
        y_start,
        y_end,
    } = tile;
    let p = argb[y_start * width + x_start];
    let top_end = (x_end + 1).min(width);

    if let Some(boundary) = smooth_boundary {
        if argb_alpha(p) == 0 && p != 0 {
            return None;
        }
        let band_h = y_end - y_start;
        if boundary.top_row[x_start - 1..top_end]
            .iter()
            .any(|&v| v != p)
        {
            return None;
        }
        if boundary.left_col[..band_h].iter().any(|&v| v != p) {
            return None;
        }
        if x_end == width && boundary.band_col0[..band_h].iter().any(|&v| v != p) {
            return None;
        }
        for y in y_start..y_end {
            let row_off = y * width;
            // For `y > y_start` and `x_end < width`, `TR` reads raw `(x_end, y - 1)`.
            let row_end = if x_end < width && y + 1 < y_end {
                x_end + 1
            } else {
                x_end
            };
            if argb[row_off + x_start..row_off + row_end]
                .iter()
                .any(|&v| v != p)
            {
                return None;
            }
        }
    } else {
        let top_off = (y_start - 1) * width;
        if argb[top_off + x_start - 1..top_off + top_end]
            .iter()
            .any(|&v| v != p)
        {
            return None;
        }
        for y in y_start..y_end {
            let row_off = y * width;
            if x_end == width && argb[row_off] != p {
                return None;
            }
            let row_end = if x_end < width && y + 1 < y_end {
                x_end + 1
            } else {
                x_end
            };
            if argb[row_off + x_start - 1..row_off + row_end]
                .iter()
                .any(|&v| v != p)
            {
                return None;
            }
        }
    }

    Some(p)
}

fn single_pixel_entropy_gain(
    res: u32,
    count: u64,
    accum: &ChannelHistograms,
    channels: WorkingChannels,
    table: &[f64; SLOG2_TABLE_SIZE],
) -> f64 {
    let ch_gain = |ch: usize, sym: u8| {
        let a = u64::from(accum.channels[ch][usize::from(sym)]);
        x_log2_x_u64(a + count, table) - x_log2_x_u64(a, table)
    };
    let mut gain = ch_gain(0, argb_green(res));
    if channels.has_chroma {
        gain += ch_gain(1, argb_red(res));
        gain += ch_gain(2, argb_blue(res));
    }
    if channels.has_alpha {
        gain += ch_gain(3, argb_alpha(res));
    }
    gain
}

const FAST_PREDICTOR_MODES: [u8; 6] = [0, 1, 2, 7, 11, 12];

/// Selects per-tile Predictor modes (`0..=13`) minimizing combined channel entropy.
/// When `smooth_transparent` is `true`, smoothed transparent pixels are propagated causally so
/// mode selection and the returned `residual_hists` match [`smooth_transparent_for_predictor`]
/// followed by [`apply_predictor_in_place`] exactly (including across tile `TR` seams).
pub(crate) fn select_predictor_modes(
    view: ImageView<'_>,
    channels: WorkingChannels,
    fast_mode: bool,
    smooth_transparent: bool,
) -> PredictorPlan {
    let base_bits = choose_predictor_size_bits(view.width, view.height);
    let size_bits = if fast_mode {
        (base_bits + 1).min(6)
    } else {
        base_bits
    };
    select_predictor_modes_with_size_bits(view, channels, size_bits, fast_mode, smooth_transparent)
}

/// Selects per-tile Predictor modes (`0..=13`) for an explicit tile `size_bits` (`2..=6`).
pub(crate) fn select_predictor_modes_with_size_bits(
    view: ImageView<'_>,
    channels: WorkingChannels,
    size_bits: u8,
    fast_mode: bool,
    smooth_transparent: bool,
) -> PredictorPlan {
    let ImageView {
        argb,
        width,
        height,
    } = view;
    let WorkingChannels {
        has_chroma,
        has_alpha,
    } = channels;

    debug_assert!((2..=6).contains(&size_bits));
    let tile_size = 1usize << size_bits;
    debug_assert!(tile_size <= MAX_PRED_TILE_SIZE);
    let block_width = subsample_size(width, size_bits);
    let block_height = subsample_size(height, size_bits);

    let mut modes = vec![0u32; block_width * block_height];
    let mut residual_hists = ChannelHistograms::default();

    // Rolling band rows for causal transparent smoothing (`2 * width` pixels, allocated only when
    // `smooth_transparent` is active).
    let mut prev_band_row = if smooth_transparent {
        let mut row0 = vec![0u32; width];
        row0[0] = if argb_alpha(argb[0]) == 0 { 0 } else { argb[0] };
        residual_hists.add_pixel(sub_pixels(row0[0], 0xff00_0000), has_chroma, has_alpha);
        for x in 1..width {
            let p = if argb_alpha(argb[x]) == 0 {
                row0[x - 1] & 0x00ff_ffff
            } else {
                argb[x]
            };
            row0[x] = p;
            residual_hists.add_pixel(sub_pixels(p, row0[x - 1]), has_chroma, has_alpha);
        }
        row0
    } else {
        residual_hists.add_pixel(sub_pixels(argb[0], 0xff00_0000), has_chroma, has_alpha);
        for x in 1..width {
            residual_hists.add_pixel(sub_pixels(argb[x], argb[x - 1]), has_chroma, has_alpha);
        }
        for y in 1..height {
            let idx = y * width;
            residual_hists.add_pixel(
                sub_pixels(argb[idx], argb[idx - width]),
                has_chroma,
                has_alpha,
            );
        }
        Vec::new()
    };
    let mut next_band_row = if smooth_transparent {
        vec![0u32; width]
    } else {
        Vec::new()
    };
    let mut band_col0 = [0u32; MAX_PRED_TILE_SIZE];
    let mut left_col = [0u32; MAX_PRED_TILE_SIZE];
    let mut right_col_pair = [[0u32; MAX_PRED_TILE_SIZE]; 2];
    let mut bottom_row_pair = [[0u32; MAX_PRED_TILE_SIZE]; 2];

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
        let band_h = y_end.saturating_sub(y_start);

        if smooth_transparent && band_h > 0 {
            let mut top_col0 = prev_band_row[0];
            for (dy, y) in (y_start..y_end).enumerate() {
                let orig = argb[y * width];
                let smoothed = if argb_alpha(orig) == 0 {
                    top_col0 & 0x00ff_ffff
                } else {
                    orig
                };
                band_col0[dy] = smoothed;
                residual_hists.add_pixel(sub_pixels(smoothed, top_col0), has_chroma, has_alpha);
                top_col0 = smoothed;
            }
            next_band_row[0] = top_col0;
            left_col[..band_h].copy_from_slice(&band_col0[..band_h]);
        }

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
                // Set A = 255 by encoder convention so sub-image alpha collapses to 0 payload bits.
                modes[ty * block_width + tx] = pack_argb(255, 0, fallback, 0);
                continue;
            }

            let tile_ctx = TileScoreCtx {
                view,
                tile,
                channels,
            };
            let smooth_boundary = smooth_transparent.then_some(SmoothTileBoundary {
                top_row: &prev_band_row,
                left_col: &left_col,
                band_col0: &band_col0,
            });

            if let Some(p) = uniform_tile_neighborhood(view, tile, smooth_boundary) {
                let tile_pixels = (tile.x_end - tile.x_start) * (tile.y_end - tile.y_start);
                let count = tile_pixels as u64;
                let res0 = sub_pixels(p, 0xff00_0000);
                let mode0_gain =
                    single_pixel_entropy_gain(res0, count, &residual_hists, channels, table);
                let zero_gain =
                    single_pixel_entropy_gain(0, count, &residual_hists, channels, table);

                let mut best_mode = 0u8;
                let mut best_gain = f64::NEG_INFINITY;
                for &mode in candidate_modes {
                    let mut gain = if mode == 0 { mode0_gain } else { zero_gain };
                    if left_mode == Some(mode) || top_mode == Some(mode) {
                        gain += NEIGHBOR_MODE_BONUS_BITS;
                    }
                    if gain > best_gain {
                        best_gain = gain;
                        best_mode = mode;
                    }
                }

                modes[ty * block_width + tx] = pack_argb(255, 0, best_mode, 0);
                if smooth_transparent {
                    left_col[..band_h].fill(p);
                    next_band_row[tile.x_start..tile.x_end].fill(p);
                }

                let win_res = if best_mode == 0 { res0 } else { 0 };
                let n = tile_pixels as u32;
                residual_hists.channels[0][usize::from(argb_green(win_res))] += n;
                if has_chroma {
                    residual_hists.channels[1][usize::from(argb_red(win_res))] += n;
                    residual_hists.channels[2][usize::from(argb_blue(win_res))] += n;
                }
                if has_alpha {
                    residual_hists.channels[3][usize::from(argb_alpha(win_res))] += n;
                }
                continue;
            }

            let mut best_mode = 0u8;
            let mut best_gain = f64::NEG_INFINITY;

            for &mode in candidate_modes {
                let tile_hists = &mut hist_pair[cur_slot];
                if let Some(smooth_ctx) = smooth_boundary {
                    dispatch_score_tile_mode_smoothed(
                        mode,
                        tile_ctx,
                        smooth_ctx,
                        tile_hists,
                        &mut right_col_pair[cur_slot],
                        &mut bottom_row_pair[cur_slot],
                    );
                } else {
                    dispatch_score_tile_mode(mode, tile_ctx, tile_hists);
                }

                let mut gain =
                    tile_hists[0].combined_entropy_gain(&residual_hists.channels[0], table);
                if has_chroma {
                    gain += tile_hists[1].combined_entropy_gain(&residual_hists.channels[1], table);
                    gain += tile_hists[2].combined_entropy_gain(&residual_hists.channels[2], table);
                }
                if has_alpha {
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

            if smooth_transparent {
                let tile_w = tile.x_end - tile.x_start;
                left_col[..band_h].copy_from_slice(&right_col_pair[best_slot][..band_h]);
                next_band_row[tile.x_start..tile.x_end]
                    .copy_from_slice(&bottom_row_pair[best_slot][..tile_w]);
            }

            let best_hists = &mut hist_pair[best_slot];
            best_hists[0].commit_into(&mut residual_hists.channels[0]);
            if has_chroma {
                best_hists[1].commit_into(&mut residual_hists.channels[1]);
                best_hists[2].commit_into(&mut residual_hists.channels[2]);
            }
            if has_alpha {
                best_hists[3].commit_into(&mut residual_hists.channels[3]);
            }
        }

        if smooth_transparent && band_h > 0 {
            std::mem::swap(&mut prev_band_row, &mut next_band_row);
        }
    }

    // Reconcile tile right-boundary `TR` seams across multi-tile rows in exact raster order only
    // when at least one non-rightmost tile selected a TR-dependent mode (`3 | 5 | 9 | 10`), so
    // `residual_hists` matches `smooth_transparent_for_predictor` + `apply_predictor_in_place`
    // bit-for-bit without rescanning when no cross-tile TR dependency exists.
    let has_interior_tr_tile = smooth_transparent
        && block_width > 1
        && (0..block_height).any(|ty| {
            let row_off = ty * block_width;
            (0..block_width - 1).any(|tx| matches!(argb_green(modes[row_off + tx]), 3 | 5 | 9 | 10))
        });
    if has_interior_tr_tile {
        residual_hists = exact_smoothed_residual_hists(view, channels, size_bits, &modes);
    }

    PredictorPlan {
        size_bits,
        block_width,
        modes,
        residual_hists,
    }
}

fn exact_smoothed_residual_hists(
    view: ImageView<'_>,
    channels: WorkingChannels,
    size_bits: u8,
    modes: &[u32],
) -> ChannelHistograms {
    let ImageView {
        argb,
        width,
        height,
    } = view;
    let WorkingChannels {
        has_chroma,
        has_alpha,
    } = channels;
    let block_width = subsample_size(width, size_bits);
    let mut hists = ChannelHistograms::default();
    let mut row = vec![0u32; width];

    row[0] = if argb_alpha(argb[0]) == 0 { 0 } else { argb[0] };
    hists.add_pixel(sub_pixels(row[0], 0xff00_0000), has_chroma, has_alpha);
    for x in 1..width {
        let p = if argb_alpha(argb[x]) == 0 {
            row[x - 1] & 0x00ff_ffff
        } else {
            argb[x]
        };
        hists.add_pixel(sub_pixels(p, row[x - 1]), has_chroma, has_alpha);
        row[x] = p;
    }

    for y in 1..height {
        let row_off = y * width;
        let mode_row_off = (y >> size_bits) * block_width;
        let mut cur_tl = row[0];
        let orig0 = argb[row_off];
        let cur_col0 = if argb_alpha(orig0) == 0 {
            cur_tl & 0x00ff_ffff
        } else {
            orig0
        };
        hists.add_pixel(sub_pixels(cur_col0, cur_tl), has_chroma, has_alpha);
        row[0] = cur_col0;
        let mut cur_left = cur_col0;

        for x in 1..width {
            let t = row[x];
            let tr = if x + 1 < width { row[x + 1] } else { cur_col0 };
            let mode = argb_green(modes[mode_row_off + (x >> size_bits)]);
            let pred = predict_pixel(mode, cur_left, t, cur_tl, tr);
            let orig = argb[row_off + x];
            let smoothed = if argb_alpha(orig) == 0 {
                pred & 0x00ff_ffff
            } else {
                orig
            };
            hists.add_pixel(sub_pixels(smoothed, pred), has_chroma, has_alpha);
            row[x] = smoothed;
            cur_left = smoothed;
            cur_tl = t;
        }
    }

    hists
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

/// Applies the forward tiled Predictor transform in place in reverse raster order.
///
/// Rows decrease `height - 1 ..= 1` so row `y - 1` stays untouched; within each row, pixels
/// decrease `x_end - 1 ..= 1` before `x = 0`, preserving `L = (x - 1, y)` and right-edge `TR = (0, y)`.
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
        argb[row_off] = sub_pixels(argb[row_off], argb[row_off - width]);
    }

    for x in (1..width).rev() {
        argb[x] = sub_pixels(argb[x], argb[x - 1]);
    }

    argb[0] = sub_pixels(argb[0], 0xff00_0000);
}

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
    channels: WorkingChannels,
}

#[derive(Copy, Clone)]
struct SmoothTileBoundary<'a> {
    top_row: &'a [u32],
    left_col: &'a [u32; MAX_PRED_TILE_SIZE],
    band_col0: &'a [u32; MAX_PRED_TILE_SIZE],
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

fn dispatch_score_tile_mode_smoothed(
    mode: u8,
    ctx: TileScoreCtx<'_>,
    boundary: SmoothTileBoundary<'_>,
    hists: &mut [SparseHist; 4],
    out_right_col: &mut [u32; MAX_PRED_TILE_SIZE],
    out_bottom_row: &mut [u32; MAX_PRED_TILE_SIZE],
) {
    macro_rules! dispatch {
        ($($m:literal),+) => {
            match mode {
                $($m => score_tile_mode_smoothed::<$m>(
                    ctx,
                    boundary,
                    hists,
                    out_right_col,
                    out_bottom_row,
                ),)+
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
    let WorkingChannels {
        has_chroma,
        has_alpha,
    } = ctx.channels;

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
            let res = sub_pixels(orig, pred);

            hists[0].add(argb_green(res));
            if has_chroma {
                hists[1].add(argb_red(res));
                hists[2].add(argb_blue(res));
            }
            if has_alpha {
                hists[3].add(argb_alpha(res));
            }
        }
    }
}

fn score_tile_mode_smoothed<const MODE: u8>(
    ctx: TileScoreCtx<'_>,
    boundary: SmoothTileBoundary<'_>,
    hists: &mut [SparseHist; 4],
    out_right_col: &mut [u32; MAX_PRED_TILE_SIZE],
    out_bottom_row: &mut [u32; MAX_PRED_TILE_SIZE],
) {
    let ImageView { argb, width, .. } = ctx.view;
    let TileRect {
        x_start,
        x_end,
        y_start,
        y_end,
    } = ctx.tile;
    let WorkingChannels {
        has_chroma,
        has_alpha,
    } = ctx.channels;
    let tile_w = x_end - x_start;

    let row = &mut out_bottom_row[..tile_w];
    row.copy_from_slice(&boundary.top_row[x_start..x_end]);
    let mut tl_left_boundary = boundary.top_row[x_start - 1];

    for (dy, y) in (y_start..y_end).enumerate() {
        let row_off = y * width;
        let mut cur_left = boundary.left_col[dy];
        let mut cur_tl = tl_left_boundary;

        for dx in 0..tile_w {
            let x = x_start + dx;
            let orig = argb[row_off + x];
            let t = row[dx];
            let tr = if dx + 1 < tile_w {
                row[dx + 1]
            } else if x + 1 == width {
                boundary.band_col0[dy]
            } else if dy == 0 {
                boundary.top_row[x + 1]
            } else {
                argb[(y - 1) * width + x + 1]
            };

            let pred = predict_pixel(MODE, cur_left, t, cur_tl, tr);
            let smoothed = if argb_alpha(orig) == 0 {
                pred & 0x00ff_ffff
            } else {
                orig
            };
            let res = sub_pixels(smoothed, pred);

            hists[0].add(argb_green(res));
            if has_chroma {
                hists[1].add(argb_red(res));
                hists[2].add(argb_blue(res));
            }
            if has_alpha {
                hists[3].add(argb_alpha(res));
            }

            row[dx] = smoothed;
            cur_left = smoothed;
            cur_tl = t;
        }

        out_right_col[dy] = row[tile_w - 1];
        tl_left_boundary = boundary.left_col[dy];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lossless::encoder::config::EncodeConfig;
    use crate::lossless::encoder::transforms::{
        tests::decode_single_transform_dual, AppliedTransform, CompiledSubImage,
    };

    fn argb_to_rgba(argb: &[u32]) -> Vec<u8> {
        argb.iter()
            .flat_map(|&p| [argb_red(p), argb_green(p), argb_blue(p), argb_alpha(p)])
            .collect()
    }

    fn decode_predictor_dual(
        residuals: &[u32],
        width: usize,
        height: usize,
        size_bits: u8,
        modes: &[u32],
    ) -> Vec<u8> {
        let bw = subsample_size(width, size_bits);
        let transform = AppliedTransform::Predictor {
            size_bits,
            subimage: CompiledSubImage::compile(modes.to_vec(), bw, 0, EncodeConfig::fastest()),
        };
        decode_single_transform_dual(transform, residuals, width, width, height)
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
                let modes = vec![pack_argb(255, 0, mode, 0); bw * bh];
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

                // Also verify against both image-webp and libwebp for every individual mode 0..=13.
                let decoded = decode_predictor_dual(&in_place, width, height, size_bits, &modes);
                assert_eq!(
                    decoded, expected_rgba,
                    "decoder roundtrip mismatch for mode {mode} on {width}x{height}"
                );
            }

            // 2. Test mixed multi-tile selected modes and verify residual_hists + A=255 carrier.
            let plan = select_predictor_modes(
                ImageView::new(&orig, width, height),
                WorkingChannels {
                    has_chroma: true,
                    has_alpha: true,
                },
                false,
                false,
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

            let decoded = decode_predictor_dual(&work, width, height, plan.size_bits, &plan.modes);
            assert_eq!(decoded, expected_rgba);

            // 3. Test O(N) FixedAvg2 predictor roundtrip against both decoders.
            let mut fixed_work = orig.clone();
            let (f_bits, _, f_modes) =
                apply_fixed_avg2_predictor_in_place(&mut fixed_work, width, height);
            assert!(f_modes.iter().all(|&m| m == pack_argb(255, 0, 7, 0)));
            let fixed_dec = decode_predictor_dual(&fixed_work, width, height, f_bits, &f_modes);
            assert_eq!(fixed_dec, expected_rgba);
        }
    }

    #[test]
    fn smoothed_predictor_residual_hists_match_actual_across_tile_right_tr_seam() {
        // 16x8 (`size_bits = 3` -> 2x1 tiles, seam at x = 8) with diagonal-constant luminance
        // `(7 * (x + y)^2 + 40) & 0xff` so tile 0 selects a TR-dependent mode (`3 | 5 | 9 | 10`),
        // and a transparent pixel at `(8, 1)` whose smoothed RGB affects `(7, 2)` via TR across
        // the tile seam.
        let width = 16usize;
        let height = 8usize;
        let mut argb = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let p = if x == 8 && y == 1 {
                    0
                } else {
                    let s = x + y;
                    let l = ((7 * s * s + 40) & 0xff) as u8;
                    pack_argb(255, l, l, l)
                };
                argb.push(p);
            }
        }
        let channels = WorkingChannels {
            has_chroma: true,
            has_alpha: true,
        };
        let plan =
            select_predictor_modes(ImageView::new(&argb, width, height), channels, false, true);
        assert_eq!(plan.size_bits, 3);
        assert_eq!(plan.block_width, 2);
        let mode0 = argb_green(plan.modes[0]);
        assert!(
            matches!(mode0, 3 | 5 | 9 | 10),
            "expected tile 0 to select a TR-dependent predictor mode, got mode {mode0}"
        );

        let mut work = argb;
        smooth_transparent_for_predictor(&mut work, width, height, plan.size_bits, &plan.modes);
        apply_predictor_in_place(&mut work, width, height, plan.size_bits, &plan.modes);
        let actual_hists = ChannelHistograms::from_argb(&work, true, true);
        assert_eq!(
            plan.residual_hists.channels, actual_hists.channels,
            "smoothed residual_hists must match actual post-smoothing residuals across tile TR seams"
        );
    }

    #[test]
    fn uniform_tile_fast_path_matches_exhaustive_scoring_bit_for_bit() {
        // 32x24 RGBA image mixing uniform opaque tiles, uniform zero-transparent tiles,
        // textured tiles, and a right-edge uniform tile whose wrapped `TR` at `(0, y)` differs
        // (proving the right-edge halo check rejects false positives and matches exhaustive
        // per-pixel mode scoring bit-for-bit).
        let width = 32usize;
        let height = 24usize;
        let bg = pack_argb(255, 40, 80, 120);
        let mut argb = vec![bg; width * height];
        for y in 0..height {
            for x in 0..width {
                let idx = y * width + x;
                if x < 8 && y < 8 {
                    // Textured top-left tile so left/top neighbor modes are non-trivial.
                    argb[idx] = pack_argb(
                        255,
                        ((x * 19 + y * 7) & 0xff) as u8,
                        ((x * 11 + y * 23) & 0xff) as u8,
                        ((x * 5 + y * 13) & 0xff) as u8,
                    );
                } else if (8..24).contains(&x) && (8..16).contains(&y) {
                    // Uniform fully transparent cutout.
                    argb[idx] = 0;
                } else if x == 0 && (16..24).contains(&y) {
                    // Differs at column 0 so the rightmost tile `(24..32, 16..24)` has non-uniform
                    // wrapped `TR = (0, y)` even though its own pixels and L/T/TL all equal `bg`.
                    argb[idx] = pack_argb(255, 200, 10, 10);
                }
            }
        }

        let channels = WorkingChannels {
            has_chroma: true,
            has_alpha: true,
        };
        let view = ImageView::new(&argb, width, height);

        // Independent exhaustive reference scorer using the exact same mode set and tie-breaking.
        let exhaustive_score = |fast_mode: bool, smooth_transparent: bool| -> PredictorPlan {
            let base_bits = choose_predictor_size_bits(width, height);
            let size_bits = if fast_mode {
                (base_bits + 1).min(6)
            } else {
                base_bits
            };
            let tile_size = 1usize << size_bits;
            let bw = subsample_size(width, size_bits);
            let bh = subsample_size(height, size_bits);
            let mut modes = vec![0u32; bw * bh];
            let mut accum = ChannelHistograms::default();
            let mut prev_band = if smooth_transparent {
                let mut r0 = vec![0u32; width];
                r0[0] = if argb_alpha(argb[0]) == 0 { 0 } else { argb[0] };
                accum.add_pixel(sub_pixels(r0[0], 0xff00_0000), true, true);
                for x in 1..width {
                    let p = if argb_alpha(argb[x]) == 0 {
                        r0[x - 1] & 0x00ff_ffff
                    } else {
                        argb[x]
                    };
                    r0[x] = p;
                    accum.add_pixel(sub_pixels(p, r0[x - 1]), true, true);
                }
                r0
            } else {
                accum.add_pixel(sub_pixels(argb[0], 0xff00_0000), true, true);
                for x in 1..width {
                    accum.add_pixel(sub_pixels(argb[x], argb[x - 1]), true, true);
                }
                for y in 1..height {
                    accum.add_pixel(
                        sub_pixels(argb[y * width], argb[(y - 1) * width]),
                        true,
                        true,
                    );
                }
                Vec::new()
            };
            let mut next_band = if smooth_transparent {
                vec![0u32; width]
            } else {
                Vec::new()
            };
            let mut band_col0 = [0u32; MAX_PRED_TILE_SIZE];
            let mut left_col = [0u32; MAX_PRED_TILE_SIZE];
            let mut rc = [[0u32; MAX_PRED_TILE_SIZE]; 2];
            let mut br = [[0u32; MAX_PRED_TILE_SIZE]; 2];
            let mut hp = [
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
            let mut cur = 0usize;
            let mut best = 1usize;
            let all_modes: [u8; 14] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
            let cands: &[u8] = if fast_mode {
                &FAST_PREDICTOR_MODES
            } else {
                &all_modes
            };
            let table = slog2_table();

            for ty in 0..bh {
                let y_start = (ty * tile_size).max(1);
                let y_end = ((ty + 1) * tile_size).min(height);
                let band_h = y_end.saturating_sub(y_start);
                if smooth_transparent && band_h > 0 {
                    let mut top0 = prev_band[0];
                    for (dy, y) in (y_start..y_end).enumerate() {
                        let o = argb[y * width];
                        let s = if argb_alpha(o) == 0 {
                            top0 & 0x00ff_ffff
                        } else {
                            o
                        };
                        band_col0[dy] = s;
                        accum.add_pixel(sub_pixels(s, top0), true, true);
                        top0 = s;
                    }
                    next_band[0] = top0;
                    left_col[..band_h].copy_from_slice(&band_col0[..band_h]);
                }
                for tx in 0..bw {
                    let tile = TileRect {
                        x_start: (tx * tile_size).max(1),
                        x_end: ((tx + 1) * tile_size).min(width),
                        y_start,
                        y_end,
                    };
                    let lm = (tx > 0).then(|| argb_green(modes[ty * bw + tx - 1]));
                    let tm = (ty > 0).then(|| argb_green(modes[(ty - 1) * bw + tx]));
                    if tile.is_empty() {
                        modes[ty * bw + tx] = pack_argb(255, 0, lm.or(tm).unwrap_or(0), 0);
                        continue;
                    }
                    let ctx = TileScoreCtx {
                        view,
                        tile,
                        channels,
                    };
                    let mut best_m = 0u8;
                    let mut best_g = f64::NEG_INFINITY;
                    for &m in cands {
                        if smooth_transparent {
                            dispatch_score_tile_mode_smoothed(
                                m,
                                ctx,
                                SmoothTileBoundary {
                                    top_row: &prev_band,
                                    left_col: &left_col,
                                    band_col0: &band_col0,
                                },
                                &mut hp[cur],
                                &mut rc[cur],
                                &mut br[cur],
                            );
                        } else {
                            dispatch_score_tile_mode(m, ctx, &mut hp[cur]);
                        }
                        let mut g = hp[cur][0].combined_entropy_gain(&accum.channels[0], table)
                            + hp[cur][1].combined_entropy_gain(&accum.channels[1], table)
                            + hp[cur][2].combined_entropy_gain(&accum.channels[2], table)
                            + hp[cur][3].combined_entropy_gain(&accum.channels[3], table);
                        if lm == Some(m) || tm == Some(m) {
                            g += NEIGHBOR_MODE_BONUS_BITS;
                        }
                        if g > best_g {
                            best_g = g;
                            best_m = m;
                            std::mem::swap(&mut cur, &mut best);
                        }
                        for h in &mut hp[cur] {
                            h.clear();
                        }
                    }
                    modes[ty * bw + tx] = pack_argb(255, 0, best_m, 0);
                    if smooth_transparent {
                        let tw = tile.x_end - tile.x_start;
                        left_col[..band_h].copy_from_slice(&rc[best][..band_h]);
                        next_band[tile.x_start..tile.x_end].copy_from_slice(&br[best][..tw]);
                    }
                    for ch in 0..4 {
                        hp[best][ch].commit_into(&mut accum.channels[ch]);
                    }
                }
                if smooth_transparent && band_h > 0 {
                    std::mem::swap(&mut prev_band, &mut next_band);
                }
            }
            if smooth_transparent
                && bw > 1
                && (0..bh).any(|ty| {
                    (0..bw - 1).any(|tx| matches!(argb_green(modes[ty * bw + tx]), 3 | 5 | 9 | 10))
                })
            {
                accum = exact_smoothed_residual_hists(view, channels, size_bits, &modes);
            }
            PredictorPlan {
                size_bits,
                block_width: bw,
                modes,
                residual_hists: accum,
            }
        };

        // Confirm at least one tile genuinely hits the uniform fast path AND the right-edge
        // wrapped-TR tile is properly rejected.
        let uniform_tile = TileRect {
            x_start: 16,
            x_end: 24,
            y_start: 1,
            y_end: 8,
        };
        assert_eq!(
            uniform_tile_neighborhood(view, uniform_tile, None),
            Some(bg)
        );
        let wrapped_tr_tile = TileRect {
            x_start: 24,
            x_end: 32,
            y_start: 16,
            y_end: 24,
        };
        assert_eq!(uniform_tile_neighborhood(view, wrapped_tr_tile, None), None);

        for fast_mode in [false, true] {
            for smooth_transparent in [false, true] {
                let got = select_predictor_modes(view, channels, fast_mode, smooth_transparent);
                let expected = exhaustive_score(fast_mode, smooth_transparent);
                assert_eq!(
                    got.modes, expected.modes,
                    "mode mismatch for fast={fast_mode}, smooth={smooth_transparent}"
                );
                assert_eq!(
                    got.residual_hists.channels, expected.residual_hists.channels,
                    "residual_hists mismatch for fast={fast_mode}, smooth={smooth_transparent}"
                );
            }
        }
    }
}
