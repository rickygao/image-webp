//! RFC 9649 VP8L tiled Cross-Color transform.

use crate::lossless::encoder::cost::{population_cost, slog2_table, SLOG2_TABLE_SIZE};
use crate::lossless::encoder::huffman::HuffmanCode;
use crate::lossless::encoder::pixel::{argb_alpha, argb_blue, argb_green, argb_red, pack_argb};
use crate::lossless::encoder::ImageView;

use super::predictor::SparseHist;
use super::{subsample_size, ChannelHistograms, TileRect};

const MIN_CROSS_COLOR_PIXELS: usize = 64;
const MULTIPLIER_COHERENCE_BONUS_BITS: f64 = 2.5;
const CROSS_COLOR_HEADER_OVERHEAD_BITS: f64 = 48.0;
const MIN_CROSS_COLOR_BASELINE_RB_BITS: u64 = 64;

pub(crate) struct CrossColorPlan {
    pub(crate) size_bits: u8,
    pub(crate) block_width: usize,
    /// Packed as `pack_argb(255, red_to_blue as u8, green_to_blue as u8, green_to_red as u8)`.
    pub(crate) data: Vec<u32>,
}

pub(crate) fn color_transform_delta(multiplier: i8, channel: i8) -> u8 {
    (((i32::from(multiplier) * i32::from(channel)) as u32) >> 5) as u8
}

/// Applies forward Cross-Color multipliers to one pixel.
///
/// `red_to_blue` multiplies the original red byte before `green_to_red` subtraction, matching
/// RFC 9649 Section 3.5.2 (`temp_red`).
pub(crate) fn transform_pixel_color(
    pixel: u32,
    green_to_red: i8,
    green_to_blue: i8,
    red_to_blue: i8,
) -> u32 {
    let g = argb_green(pixel);
    let r_orig = argb_red(pixel);
    let b_orig = argb_blue(pixel);
    let g_i8 = g as i8;

    let r_new = r_orig.wrapping_sub(color_transform_delta(green_to_red, g_i8));
    let b_new = b_orig
        .wrapping_sub(color_transform_delta(green_to_blue, g_i8))
        .wrapping_sub(color_transform_delta(red_to_blue, r_orig as i8));
    pack_argb(argb_alpha(pixel), r_new, g, b_new)
}

fn choose_color_size_bits(width: usize, height: usize) -> u8 {
    let pixels = width * height;
    if pixels <= 4_096 {
        4 // 16x16 tiles
    } else if pixels <= 65_536 {
        5 // 32x32 tiles
    } else {
        6 // 64x64 tiles
    }
}

#[derive(Copy, Clone)]
struct NeighborMultipliers<T> {
    left: Option<T>,
    top: Option<T>,
}

pub(crate) fn select_cross_color_multipliers(
    view: ImageView<'_>,
    baseline_hists: &ChannelHistograms,
) -> Option<CrossColorPlan> {
    let ImageView {
        argb,
        width,
        height,
    } = view;
    if argb.len() < MIN_CROSS_COLOR_PIXELS {
        return None;
    }

    let baseline_rb_bits = baseline_hists.rb_screening_cost().0;
    if baseline_rb_bits <= MIN_CROSS_COLOR_BASELINE_RB_BITS {
        return None;
    }

    // Zero-only predictor bailout: `color_transform_delta(m, 0) == 0` for all multipliers `m`,
    // whereas a constant non-zero channel can still supply useful per-tile offsets.
    let g_zero = baseline_hists.is_all_zero(0);
    let r_zero = baseline_hists.is_all_zero(1);
    let b_zero = baseline_hists.is_all_zero(2);
    if (g_zero && (r_zero || b_zero)) || (r_zero && b_zero) {
        return None;
    }
    let baseline_bits = baseline_rb_bits as f64;

    let size_bits = choose_color_size_bits(width, height);
    let tile_size = 1usize << size_bits;
    let block_width = subsample_size(width, size_bits);
    let block_height = subsample_size(height, size_bits);

    let table = slog2_table();
    let mut accum_r = [0u32; 256];
    let mut accum_b = [0u32; 256];
    let mut hist_pair = [SparseHist::new(), SparseHist::new()];

    let mut data = vec![0u32; block_width * block_height];
    let mut any_nonzero = false;

    for ty in 0..block_height {
        let y_start = ty * tile_size;
        let y_end = ((ty + 1) * tile_size).min(height);

        for tx in 0..block_width {
            let tile = TileRect {
                x_start: tx * tile_size,
                x_end: ((tx + 1) * tile_size).min(width),
                y_start,
                y_end,
            };

            let left_m = (tx > 0).then(|| data[ty * block_width + tx - 1]);
            let top_m = (ty > 0).then(|| data[(ty - 1) * block_width + tx]);

            let TileOlsEstimate {
                g2r: g2r_ols,
                g2b: g2b_ols,
                r2b: r2b_ols,
                green_all_zero: tile_g_zero,
                red_all_zero: tile_r_zero,
            } = estimate_tile_multipliers_ols(view, tile);

            // When G or R is globally zero, `g2r = 0` is already globally optimal (0 red entropy
            // if `r_zero`, or invariant under any multiplier if `g_zero`).
            let g2r = if g_zero || r_zero {
                0
            } else if tile_g_zero {
                for y in tile.y_start..tile.y_end {
                    let row = &argb[y * width + tile.x_start..y * width + tile.x_end];
                    for &p in row {
                        accum_r[usize::from(argb_red(p))] += 1;
                    }
                }
                0
            } else {
                let red_ctx = RedTileCtx {
                    view,
                    tile,
                    accum_r: &accum_r,
                    neighbors: NeighborMultipliers {
                        left: left_m.map(|p| argb_blue(p) as i8),
                        top: top_m.map(|p| argb_blue(p) as i8),
                    },
                    table,
                };
                let (m, best_slot) = red_ctx.search(g2r_ols, &mut hist_pair);
                hist_pair[best_slot].commit_into(&mut accum_r);
                m
            };

            let (g2b, r2b) = if b_zero {
                (0, 0)
            } else {
                let search_g = !g_zero && !tile_g_zero;
                let search_r = !r_zero && !tile_r_zero;
                if !search_g && !search_r {
                    for y in tile.y_start..tile.y_end {
                        let row = &argb[y * width + tile.x_start..y * width + tile.x_end];
                        for &p in row {
                            accum_b[usize::from(argb_blue(p))] += 1;
                        }
                    }
                    (0, 0)
                } else {
                    let blue_ctx = BlueTileCtx {
                        view,
                        tile,
                        accum_b: &accum_b,
                        neighbors: NeighborMultipliers {
                            left: left_m.map(|p| (argb_green(p) as i8, argb_red(p) as i8)),
                            top: top_m.map(|p| (argb_green(p) as i8, argb_red(p) as i8)),
                        },
                        table,
                    };
                    let (pair, best_slot) = blue_ctx.search(
                        (
                            if search_g { g2b_ols } else { 0 },
                            if search_r { r2b_ols } else { 0 },
                        ),
                        (search_g, search_r),
                        &mut hist_pair,
                    );
                    hist_pair[best_slot].commit_into(&mut accum_b);
                    pair
                }
            };

            if g2r != 0 || g2b != 0 || r2b != 0 {
                any_nonzero = true;
            }
            // RFC 9649 Section 3.5.2: R = red_to_blue, G = green_to_blue, B = green_to_red;
            // A = 255 is an encoder convention so sub-image alpha collapses to 0 payload bits.
            data[ty * block_width + tx] = pack_argb(255, r2b as u8, g2b as u8, g2r as u8);
        }
    }

    if !any_nonzero {
        return None;
    }

    let r_bits = if g_zero || r_zero {
        HuffmanCode::build(&baseline_hists.channels[1]).total_bits(&baseline_hists.channels[1])
    } else {
        HuffmanCode::build(&accum_r).total_bits(&accum_r)
    };
    let b_bits = if b_zero {
        HuffmanCode::build(&baseline_hists.channels[2]).total_bits(&baseline_hists.channels[2])
    } else {
        HuffmanCode::build(&accum_b).total_bits(&accum_b)
    };
    let transformed_bits = (r_bits + b_bits) as f64;
    let subimage_cost = estimate_color_subimage_bits(&data);
    if transformed_bits + subimage_cost >= baseline_bits {
        return None;
    }

    Some(CrossColorPlan {
        size_bits,
        block_width,
        data,
    })
}

#[cfg(test)]
fn undo_pixel_color(pixel: u32, green_to_red: i8, green_to_blue: i8, red_to_blue: i8) -> u32 {
    let g = argb_green(pixel);
    let g_i8 = g as i8;
    // RFC 9649 Section 3.5.2 inverse: restore original red first so `red_to_blue` multiplies it.
    let r = argb_red(pixel).wrapping_add(color_transform_delta(green_to_red, g_i8));
    let b = argb_blue(pixel)
        .wrapping_add(color_transform_delta(green_to_blue, g_i8))
        .wrapping_add(color_transform_delta(red_to_blue, r as i8));
    pack_argb(argb_alpha(pixel), r, g, b)
}

fn transform_cross_color_tiles(
    argb: &mut [u32],
    width: usize,
    height: usize,
    size_bits: u8,
    data: &[u32],
    pixel_fn: fn(u32, i8, i8, i8) -> u32,
) {
    debug_assert_eq!(width * height, argb.len());
    let tile_size = 1usize << size_bits;
    let block_width = subsample_size(width, size_bits);
    let block_height = subsample_size(height, size_bits);
    debug_assert_eq!(block_width * block_height, data.len());

    for ty in 0..block_height {
        let y_start = ty * tile_size;
        let y_end = ((ty + 1) * tile_size).min(height);
        for tx in 0..block_width {
            let x_start = tx * tile_size;
            let x_end = ((tx + 1) * tile_size).min(width);
            let m = data[ty * block_width + tx];
            let r2b = argb_red(m) as i8;
            let g2b = argb_green(m) as i8;
            let g2r = argb_blue(m) as i8;
            if r2b == 0 && g2b == 0 && g2r == 0 {
                continue;
            }
            for y in y_start..y_end {
                let row = &mut argb[y * width + x_start..y * width + x_end];
                for p in row {
                    *p = pixel_fn(*p, g2r, g2b, r2b);
                }
            }
        }
    }
}

pub(crate) fn apply_cross_color_in_place(
    argb: &mut [u32],
    width: usize,
    height: usize,
    size_bits: u8,
    data: &[u32],
) {
    transform_cross_color_tiles(argb, width, height, size_bits, data, transform_pixel_color);
}

#[cfg(test)]
pub(super) fn undo_cross_color_in_place(
    argb: &mut [u32],
    width: usize,
    height: usize,
    size_bits: u8,
    data: &[u32],
) {
    transform_cross_color_tiles(argb, width, height, size_bits, data, undo_pixel_color);
}

fn estimate_color_subimage_bits(data: &[u32]) -> f64 {
    let mut r_hist = [0u32; 256];
    let mut g_hist = [0u32; 256];
    let mut b_hist = [0u32; 256];
    for &p in data {
        r_hist[usize::from(argb_red(p))] += 1;
        g_hist[usize::from(argb_green(p))] += 1;
        b_hist[usize::from(argb_blue(p))] += 1;
    }
    CROSS_COLOR_HEADER_OVERHEAD_BITS
        + population_cost(&r_hist)
        + population_cost(&g_hist)
        + population_cost(&b_hist)
}

struct TileOlsEstimate {
    g2r: i8,
    g2b: i8,
    r2b: i8,
    green_all_zero: bool,
    red_all_zero: bool,
}

fn estimate_tile_multipliers_ols(view: ImageView<'_>, tile: TileRect) -> TileOlsEstimate {
    let mut sum_gg = 0i64;
    let mut sum_rr = 0i64;
    let mut sum_gr = 0i64;
    let mut sum_gb = 0i64;
    let mut sum_rb = 0i64;

    for y in tile.y_start..tile.y_end {
        let row = &view.argb[y * view.width + tile.x_start..y * view.width + tile.x_end];
        for &p in row {
            let g = i64::from(argb_green(p) as i8);
            let r = i64::from(argb_red(p) as i8);
            let b = i64::from(argb_blue(p) as i8);
            sum_gg += g * g;
            sum_rr += r * r;
            sum_gr += g * r;
            sum_gb += g * b;
            sum_rb += r * b;
        }
    }

    let clamp_i8 = |v: f64| -> i8 { v.round().clamp(-128.0, 127.0) as i8 };

    let g2r = if sum_gg > 0 {
        clamp_i8(32.0 * (sum_gr as f64) / (sum_gg as f64))
    } else {
        0
    };

    // Solve 2x2 normal equations for `b ~= (g2b/32)*g + (r2b/32)*r`.
    let det = (sum_gg as f64) * (sum_rr as f64) - (sum_gr as f64) * (sum_gr as f64);
    let (g2b, r2b) = if det.abs() > 1e-3 {
        let g_est =
            32.0 * ((sum_rr as f64) * (sum_gb as f64) - (sum_gr as f64) * (sum_rb as f64)) / det;
        let r_est =
            32.0 * ((sum_gg as f64) * (sum_rb as f64) - (sum_gr as f64) * (sum_gb as f64)) / det;
        (clamp_i8(g_est), clamp_i8(r_est))
    } else if sum_gg > 0 {
        (clamp_i8(32.0 * (sum_gb as f64) / (sum_gg as f64)), 0)
    } else if sum_rr > 0 {
        (0, clamp_i8(32.0 * (sum_rb as f64) / (sum_rr as f64)))
    } else {
        (0, 0)
    };

    TileOlsEstimate {
        g2r,
        g2b,
        r2b,
        green_all_zero: sum_gg == 0,
        red_all_zero: sum_rr == 0,
    }
}

struct RedTileCtx<'a> {
    view: ImageView<'a>,
    tile: TileRect,
    accum_r: &'a [u32; 256],
    neighbors: NeighborMultipliers<i8>,
    table: &'a [f64; SLOG2_TABLE_SIZE],
}

impl RedTileCtx<'_> {
    fn score(&self, g2r: i8, hist: &mut SparseHist) -> f64 {
        hist.clear();
        for y in self.tile.y_start..self.tile.y_end {
            let row = &self.view.argb
                [y * self.view.width + self.tile.x_start..y * self.view.width + self.tile.x_end];
            for &p in row {
                let r_new =
                    argb_red(p).wrapping_sub(color_transform_delta(g2r, argb_green(p) as i8));
                hist.add(r_new);
            }
        }
        let mut gain = hist.combined_entropy_gain(self.accum_r, self.table);
        if g2r == 0 || self.neighbors.left == Some(g2r) || self.neighbors.top == Some(g2r) {
            gain += MULTIPLIER_COHERENCE_BONUS_BITS;
        }
        gain
    }

    /// Searches `green_to_red` for one tile, returning `(best_multiplier, best_slot)` with the
    /// winning residual histogram stored in `hist_pair[best_slot]`.
    fn search(&self, ols_g2r: i8, hist_pair: &mut [SparseHist; 2]) -> (i8, usize) {
        let mut best_slot = 0usize;
        let mut cur_slot = 1usize;
        let mut best_m = 0i8;
        let mut best_gain = self.score(0, &mut hist_pair[best_slot]);

        // At most 1 (zero) + 5 (seeds) + 8 (4 steps x 2 directions) = 14 candidates <= 16.
        let mut seen = [0i8; 16];
        let mut seen_len = 1usize;
        let mut try_cand = |cand: i8| -> bool {
            if seen[..seen_len].contains(&cand) {
                return false;
            }
            seen[seen_len] = cand;
            seen_len += 1;
            let g = self.score(cand, &mut hist_pair[cur_slot]);
            if g > best_gain {
                best_gain = g;
                std::mem::swap(&mut best_slot, &mut cur_slot);
                true
            } else {
                false
            }
        };

        for hint in [
            Some(ols_g2r),
            Some(32),
            Some(-32),
            self.neighbors.left,
            self.neighbors.top,
        ]
        .into_iter()
        .flatten()
        {
            if try_cand(hint) {
                best_m = hint;
            }
        }

        for step in [8i16, 4, 2, 1] {
            let center = i16::from(best_m);
            for delta in [-step, step] {
                let cand = (center + delta).clamp(-128, 127) as i8;
                if try_cand(cand) {
                    best_m = cand;
                }
            }
        }

        (best_m, best_slot)
    }
}

struct BlueTileCtx<'a> {
    view: ImageView<'a>,
    tile: TileRect,
    accum_b: &'a [u32; 256],
    neighbors: NeighborMultipliers<(i8, i8)>,
    table: &'a [f64; SLOG2_TABLE_SIZE],
}

impl BlueTileCtx<'_> {
    fn score(&self, g2b: i8, r2b: i8, hist: &mut SparseHist) -> f64 {
        hist.clear();
        for y in self.tile.y_start..self.tile.y_end {
            let row = &self.view.argb
                [y * self.view.width + self.tile.x_start..y * self.view.width + self.tile.x_end];
            for &p in row {
                let b_new = argb_blue(p)
                    .wrapping_sub(color_transform_delta(g2b, argb_green(p) as i8))
                    .wrapping_sub(color_transform_delta(r2b, argb_red(p) as i8));
                hist.add(b_new);
            }
        }
        let mut gain = hist.combined_entropy_gain(self.accum_b, self.table);
        if g2b == 0
            || self.neighbors.left.map(|v| v.0) == Some(g2b)
            || self.neighbors.top.map(|v| v.0) == Some(g2b)
        {
            gain += MULTIPLIER_COHERENCE_BONUS_BITS;
        }
        if r2b == 0
            || self.neighbors.left.map(|v| v.1) == Some(r2b)
            || self.neighbors.top.map(|v| v.1) == Some(r2b)
        {
            gain += MULTIPLIER_COHERENCE_BONUS_BITS;
        }
        gain
    }

    /// Searches `(green_to_blue, red_to_blue)` for one tile, returning `((g2b, r2b), best_slot)`
    /// with the winning residual histogram stored in `hist_pair[best_slot]`.
    fn search(
        &self,
        ols_pair: (i8, i8),
        (search_g, search_r): (bool, bool),
        hist_pair: &mut [SparseHist; 2],
    ) -> ((i8, i8), usize) {
        let mut best_slot = 0usize;
        let mut cur_slot = 1usize;
        let mut best_g2b = 0i8;
        let mut best_r2b = 0i8;
        let mut best_gain = self.score(0, 0, &mut hist_pair[best_slot]);

        let mask_pair =
            |(g, r): (i8, i8)| (if search_g { g } else { 0 }, if search_r { r } else { 0 });

        // At most 1 (zero) + 9 (seeds) + 16 (4 steps x 2 axes x 2 directions) = 26 <= 32.
        let mut seen = [(0i8, 0i8); 32];
        let mut seen_len = 1usize;
        let mut try_cand = |pair: (i8, i8)| -> bool {
            if seen[..seen_len].contains(&pair) {
                return false;
            }
            seen[seen_len] = pair;
            seen_len += 1;
            let (hg, hr) = pair;
            let g = self.score(hg, hr, &mut hist_pair[cur_slot]);
            if g > best_gain {
                best_gain = g;
                std::mem::swap(&mut best_slot, &mut cur_slot);
                true
            } else {
                false
            }
        };

        let seeds = [
            Some(mask_pair(ols_pair)),
            search_g.then_some((ols_pair.0, 0)),
            search_r.then_some((0, ols_pair.1)),
            search_g.then_some((32, 0)),
            search_g.then_some((-32, 0)),
            search_r.then_some((0, 32)),
            search_r.then_some((0, -32)),
            self.neighbors.left.map(mask_pair),
            self.neighbors.top.map(mask_pair),
        ];
        for pair in seeds.into_iter().flatten() {
            if try_cand(pair) {
                (best_g2b, best_r2b) = pair;
            }
        }

        for step in [8i16, 4, 2, 1] {
            if search_g {
                let c_g = i16::from(best_g2b);
                for delta in [-step, step] {
                    let cand = (c_g + delta).clamp(-128, 127) as i8;
                    if try_cand((cand, best_r2b)) {
                        best_g2b = cand;
                    }
                }
            }
            if search_r {
                let c_r = i16::from(best_r2b);
                for delta in [-step, step] {
                    let cand = (c_r + delta).clamp(-128, 127) as i8;
                    if try_cand((best_g2b, cand)) {
                        best_r2b = cand;
                    }
                }
            }
        }

        ((best_g2b, best_r2b), best_slot)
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

    fn decode_color_dual(
        transformed: &[u32],
        width: usize,
        height: usize,
        size_bits: u8,
        sub: &[u32],
    ) -> Vec<u8> {
        let bw = subsample_size(width, size_bits);
        let transform = AppliedTransform::CrossColor {
            size_bits,
            subimage: CompiledSubImage::compile(sub.to_vec(), bw, 0, EncodeConfig::fastest()),
        };
        decode_single_transform_dual(transform, transformed, width, width, height)
    }

    #[test]
    fn cross_color_forward_and_decoder_inverse_match_for_extreme_multipliers() {
        let width = 16usize;
        let height = 16usize;
        // Full range of signed/unsigned byte values, including -128, -1, 0, 1, 127.
        let orig: Vec<u32> = (0..width * height)
            .map(|i| {
                pack_argb(
                    (i.wrapping_mul(37) & 0xff) as u8,
                    (i as u8).wrapping_mul(13),
                    i as u8,
                    (i as u8).wrapping_mul(29),
                )
            })
            .collect();
        let expected_rgba = argb_to_rgba(&orig);

        let multipliers: &[(i8, i8, i8)] = &[
            (-128, -128, -128),
            (-128, 127, -32),
            (-32, 0, 32),
            (0, 0, 0),
            (32, 32, 32),
            (127, -32, 127),
            (127, 127, -128),
        ];

        for &(g2r, g2b, r2b) in multipliers {
            let mut transformed = orig.clone();
            let sub = [pack_argb(255, r2b as u8, g2b as u8, g2r as u8)];
            apply_cross_color_in_place(&mut transformed, width, height, 4, &sub);
            let decoded = decode_color_dual(&transformed, width, height, 4, &sub);
            assert_eq!(
                decoded, expected_rgba,
                "cross-color mismatch for g2r={g2r}, g2b={g2b}, r2b={r2b}"
            );
            undo_cross_color_in_place(&mut transformed, width, height, 4, &sub);
            assert_eq!(
                transformed, orig,
                "in-place cross-color inverse mismatch for g2r={g2r}, g2b={g2b}, r2b={r2b}"
            );
        }
    }

    #[test]
    fn cross_color_search_finds_correlated_channels_and_roundtrips() {
        let width = 64usize;
        let height = 64usize;
        // Construct residuals where R ~= 0.75 * G and B ~= 0.5 * G - 0.5 * R.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let orig: Vec<u32> = (0..width * height)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let g = ((state & 0x3f) as i8).wrapping_sub(32);
                let r = ((i32::from(g) * 24) >> 5) as i8;
                let b = (((i32::from(g) * 16) >> 5) - ((i32::from(r) * 16) >> 5)) as i8;
                pack_argb(0, r as u8, g as u8, b as u8)
            })
            .collect();

        let hists = ChannelHistograms::from_argb(&orig, true, false);
        let plan = select_cross_color_multipliers(ImageView::new(&orig, width, height), &hists)
            .expect("strongly correlated channels must trigger cross-color transform");
        assert!(
            plan.data.iter().all(|&p| argb_alpha(p) == 255),
            "sub-image alpha convention must be constant 255"
        );
        let mut work = orig.clone();
        apply_cross_color_in_place(&mut work, width, height, plan.size_bits, &plan.data);

        let decoded = decode_color_dual(&work, width, height, plan.size_bits, &plan.data);
        assert_eq!(decoded, argb_to_rgba(&orig));
    }

    #[test]
    fn cross_color_skips_uncorrelated_noise_and_rgb_grayscale() {
        let width = 64usize;
        let height = 64usize;
        let mut state = 0xd1b5_4a32_d192_ed03u64;
        let orig: Vec<u32> = (0..width * height)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u32
            })
            .collect();

        let hists = ChannelHistograms::from_argb(&orig, true, false);
        assert!(
            select_cross_color_multipliers(ImageView::new(&orig, width, height), &hists).is_none()
        );

        // Grayscale stored in Rgb8 after SubtractGreen has R == 0 and B == 0 -> O(1) early bailout.
        let gray_in_rgb: Vec<u32> = (0..width * height)
            .map(|i| pack_argb(0, 0, (i & 0xff) as u8, 0))
            .collect();
        let gray_hists = ChannelHistograms::from_argb(&gray_in_rgb, true, false);
        assert!(gray_hists.rb_screening_cost().0 <= MIN_CROSS_COLOR_BASELINE_RB_BITS);
        assert!(select_cross_color_multipliers(
            ImageView::new(&gray_in_rgb, width, height),
            &gray_hists
        )
        .is_none());
    }

    #[test]
    fn cross_color_triggers_on_nonzero_constant_green_multi_tile_offsets() {
        // Constant non-zero G = 32 across 4 distinct 32x32 tiles with different Blue offsets
        // (and R = 0): `color_transform_delta(m, 32) == m`, so Cross-Color collapses all 4 tiles'
        // Blue values to 0 despite G being constant.
        let width = 64usize;
        let height = 64usize;
        let tile_blue = [0u8, 40, 80, 120];
        let mut orig = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let tile_id = (y / 32) * 2 + (x / 32);
                orig.push(pack_argb(255, 0, 32, tile_blue[tile_id]));
            }
        }
        let hists = ChannelHistograms::from_argb(&orig, true, false);
        assert!(!hists.is_all_zero(0));
        assert!(hists.is_all_zero(1));
        let plan = select_cross_color_multipliers(ImageView::new(&orig, width, height), &hists)
            .expect("nonzero constant G must still enable per-tile Blue offsets");

        let mut work = orig.clone();
        apply_cross_color_in_place(&mut work, width, height, plan.size_bits, &plan.data);
        let decoded = decode_color_dual(&work, width, height, plan.size_bits, &plan.data);
        assert_eq!(decoded, argb_to_rgba(&orig));
    }

    #[test]
    fn cross_color_skips_red_search_when_red_is_all_zero_and_still_decorrelates_blue() {
        let width = 64usize;
        let height = 64usize;
        let mut state = 0x517c_c1b7_2722_0a95u64;
        let orig: Vec<u32> = (0..width * height)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let g = ((state & 0x3f) as i8).wrapping_sub(32);
                // R == 0 globally, while B == 0.75 * G.
                let b = ((i32::from(g) * 24) >> 5) as i8;
                pack_argb(255, 0, g as u8, b as u8)
            })
            .collect();
        let hists = ChannelHistograms::from_argb(&orig, true, false);
        assert!(hists.is_all_zero(1));

        let plan = select_cross_color_multipliers(ImageView::new(&orig, width, height), &hists)
            .expect("all-zero R with G-correlated B must still select Cross-Color for Blue");
        assert!(
            plan.data.iter().all(|&p| argb_blue(p) as i8 == 0),
            "expected g2r == 0 on every tile when R is all zero"
        );
        assert!(
            plan.data.iter().all(|&p| argb_green(p) as i8 == 24),
            "expected g2b == 24 on every tile"
        );

        let mut work = orig.clone();
        apply_cross_color_in_place(&mut work, width, height, plan.size_bits, &plan.data);
        let decoded = decode_color_dual(&work, width, height, plan.size_bits, &plan.data);
        assert_eq!(decoded, argb_to_rgba(&orig));
    }

    #[test]
    fn cross_color_recovers_unit_slope_plus_minus_32_despite_ols_outliers() {
        let width = 64usize;
        let height = 64usize;
        for &target_g2r in &[32i8, -32i8] {
            let mut orig = Vec::with_capacity(width * height);
            for i in 0..width * height {
                let g = (((i * 19 + 5) & 0x3f) as i8).wrapping_sub(32);
                // Inject ~10% extreme opposite-sign outliers so OLS drifts > 15 away from +-32,
                // verifying explicit +-32 seeds still recover the exact unit-slope multiplier.
                let r = if i % 10 == 0 {
                    if g >= 0 {
                        -120i8 as u8
                    } else {
                        120u8
                    }
                } else if target_g2r == 32 {
                    g as u8
                } else {
                    (g as u8).wrapping_neg()
                };
                orig.push(pack_argb(255, r, g as u8, 0));
            }
            let hists = ChannelHistograms::from_argb(&orig, true, false);
            let plan = select_cross_color_multipliers(ImageView::new(&orig, width, height), &hists)
                .expect("unit-slope +-32 relation must trigger cross-color");
            assert!(
                plan.data.iter().all(|&p| argb_blue(p) as i8 == target_g2r),
                "expected g2r={target_g2r} on all tiles, got {:?}",
                plan.data
                    .iter()
                    .map(|&p| argb_blue(p) as i8)
                    .collect::<Vec<_>>()
            );

            let mut work = orig.clone();
            apply_cross_color_in_place(&mut work, width, height, plan.size_bits, &plan.data);
            let decoded = decode_color_dual(&work, width, height, plan.size_bits, &plan.data);
            assert_eq!(decoded, argb_to_rgba(&orig));
        }
    }
}
