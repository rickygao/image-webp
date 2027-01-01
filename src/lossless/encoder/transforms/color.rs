//! RFC 9649 VP8L tiled Cross-Color transform (`green_to_red`, `green_to_blue`, `red_to_blue`).

use crate::lossless::encoder::cost::{population_cost, slog2_table, SLOG2_TABLE_SIZE};
use crate::lossless::encoder::huffman::HuffmanCode;
use crate::lossless::encoder::lz77::{argb_alpha, argb_blue, argb_green, argb_red, pack_argb};

use super::predictor::SparseHist;
use super::{subsample_size, ChannelHistograms};

/// Minimum image pixel count below which Cross-Color transform overhead is rarely worthwhile.
const MIN_CROSS_COLOR_PIXELS: usize = 64;

/// Coherence bonus (in bits) favoring `0` or a neighbor tile's multiplier to keep the
/// Cross-Color sub-image compact.
const MULTIPLIER_COHERENCE_BONUS_BITS: f64 = 2.5;

/// Fixed bitstream overhead estimate (in bits) for transform header + sub-image framing.
const CROSS_COLOR_HEADER_OVERHEAD_BITS: f64 = 48.0;

/// Minimum baseline Red + Blue Huffman bit cost required before searching tiles (since Cross-Color
/// cannot possibly beat its own transform header + sub-image when Red + Blue already cost <= 64 bits).
const MIN_CROSS_COLOR_BASELINE_RB_BITS: u64 = 64;

/// Read-only plan output of a profitable forward Cross-Color multiplier search.
pub(crate) struct CrossColorPlan {
    pub(crate) size_bits: u8,
    pub(crate) block_width: usize,
    /// Sub-image storing `pack_argb(255, red_to_blue as u8, green_to_blue as u8, green_to_red as u8)`.
    pub(crate) data: Vec<u32>,
}

/// Exact RFC 9649 Section 3.3.2 color-transform delta matching `reverse_transform::color_transform_delta`.
#[inline]
pub(crate) fn color_transform_delta(multiplier: i8, channel: i8) -> u8 {
    (((i32::from(multiplier) * i32::from(channel)) as u32) >> 5) as u8
}

/// Applies one tile's forward Cross-Color multipliers to a single packed ARGB pixel.
///
/// Crucially, `red_to_blue` multiplies the *original* red byte before `green_to_red` subtraction,
/// matching the decoder's `temp_red` semantics in RFC 9649 Section 3.3.2.
#[inline]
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

#[inline]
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

/// Searches for profitable per-tile Cross-Color multipliers on `argb` without mutating pixels.
///
/// Reuses `baseline_hists` to bail out in O(1) when Red + Blue are already trivially cheap.
pub(crate) fn select_cross_color_multipliers(
    argb: &[u32],
    width: usize,
    height: usize,
    baseline_hists: &ChannelHistograms,
) -> Option<CrossColorPlan> {
    debug_assert_eq!(width * height, argb.len());
    if argb.len() < MIN_CROSS_COLOR_PIXELS {
        return None;
    }

    let baseline_rb_bits = baseline_hists.rb_bits();
    if baseline_rb_bits <= MIN_CROSS_COLOR_BASELINE_RB_BITS {
        return None;
    }

    // Zero-only predictor bailout: `color_transform_delta(m, 0) == 0` for all multipliers `m`,
    // whereas a constant non-zero channel can still supply useful per-tile offsets.
    let g_zero = baseline_hists.is_all_zero(0);
    let r_zero = baseline_hists.is_all_zero(1);
    if g_zero && r_zero {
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
    let mut best_hist = SparseHist::new();
    let mut cand_hist = SparseHist::new();

    let mut data = vec![0u32; block_width * block_height];
    let mut any_nonzero = false;

    for ty in 0..block_height {
        let y_start = ty * tile_size;
        let y_end = ((ty + 1) * tile_size).min(height);

        for tx in 0..block_width {
            let x_start = tx * tile_size;
            let x_end = ((tx + 1) * tile_size).min(width);

            let left_m = (tx > 0).then(|| data[ty * block_width + tx - 1]);
            let top_m = (ty > 0).then(|| data[(ty - 1) * block_width + tx]);

            let (g2r_ols, g2b_ols, r2b_ols) =
                estimate_tile_multipliers_ols(argb, width, x_start..x_end, y_start..y_end);

            let g2r = if g_zero {
                0
            } else {
                let m = search_green_to_red(
                    argb,
                    width,
                    x_start..x_end,
                    y_start..y_end,
                    &accum_r,
                    g2r_ols,
                    left_m.map(|p| argb_blue(p) as i8),
                    top_m.map(|p| argb_blue(p) as i8),
                    &mut best_hist,
                    &mut cand_hist,
                    table,
                );
                best_hist.commit_into(&mut accum_r);
                m
            };

            let (g2b, r2b) = search_blue_multipliers(
                argb,
                width,
                x_start..x_end,
                y_start..y_end,
                &accum_b,
                (
                    if g_zero { 0 } else { g2b_ols },
                    if r_zero { 0 } else { r2b_ols },
                ),
                left_m.map(|p| (argb_green(p) as i8, argb_red(p) as i8)),
                top_m.map(|p| (argb_green(p) as i8, argb_red(p) as i8)),
                !g_zero,
                !r_zero,
                &mut best_hist,
                &mut cand_hist,
                table,
            );
            best_hist.commit_into(&mut accum_b);

            if g2r != 0 || g2b != 0 || r2b != 0 {
                any_nonzero = true;
            }
            // RFC 9649 Section 3.3.2 / 3.5.2: A = 255, R = red_to_blue, G = green_to_blue, B = green_to_red.
            data[ty * block_width + tx] = pack_argb(255, r2b as u8, g2b as u8, g2r as u8);
        }
    }

    if !any_nonzero {
        return None;
    }

    let r_bits = if g_zero {
        HuffmanCode::build(&baseline_hists.channels[1]).total_bits(&baseline_hists.channels[1])
    } else {
        HuffmanCode::build(&accum_r).total_bits(&accum_r)
    };
    let transformed_bits = (r_bits + HuffmanCode::build(&accum_b).total_bits(&accum_b)) as f64;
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

/// Applies a selected Cross-Color transform plan to `argb` in place (`0` extra allocations).
pub(crate) fn apply_cross_color_in_place(
    argb: &mut [u32],
    width: usize,
    height: usize,
    size_bits: u8,
    data: &[u32],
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
                    *p = transform_pixel_color(*p, g2r, g2b, r2b);
                }
            }
        }
    }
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

#[allow(clippy::too_many_arguments)]
fn score_red_candidate(
    argb: &[u32],
    width: usize,
    xs: std::ops::Range<usize>,
    ys: std::ops::Range<usize>,
    accum_r: &[u32; 256],
    g2r: i8,
    left_g2r: Option<i8>,
    top_g2r: Option<i8>,
    hist: &mut SparseHist,
    table: &[f64; SLOG2_TABLE_SIZE],
) -> f64 {
    hist.clear();
    for y in ys {
        let row = &argb[y * width + xs.start..y * width + xs.end];
        for &p in row {
            let r_new = argb_red(p).wrapping_sub(color_transform_delta(g2r, argb_green(p) as i8));
            hist.add(r_new);
        }
    }
    let mut gain = hist.combined_entropy_gain(accum_r, table);
    if g2r == 0 || left_g2r == Some(g2r) || top_g2r == Some(g2r) {
        gain += MULTIPLIER_COHERENCE_BONUS_BITS;
    }
    gain
}

/// Computes analytical ordinary-least-squares initial multiplier estimates `(g2r, g2b, r2b)`
/// in a single linear pass over the tile's signed residuals.
fn estimate_tile_multipliers_ols(
    argb: &[u32],
    width: usize,
    xs: std::ops::Range<usize>,
    ys: std::ops::Range<usize>,
) -> (i8, i8, i8) {
    let mut sum_gg = 0i64;
    let mut sum_rr = 0i64;
    let mut sum_gr = 0i64;
    let mut sum_gb = 0i64;
    let mut sum_rb = 0i64;

    for y in ys {
        let row = &argb[y * width + xs.start..y * width + xs.end];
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

    (g2r, g2b, r2b)
}

/// Searches `green_to_red` for one tile, leaving the winning residual histogram in `best_hist`
/// so the caller commits directly into `accum_r` without rescanning the tile.
#[allow(clippy::too_many_arguments)]
fn search_green_to_red(
    argb: &[u32],
    width: usize,
    xs: std::ops::Range<usize>,
    ys: std::ops::Range<usize>,
    accum_r: &[u32; 256],
    ols_g2r: i8,
    left_g2r: Option<i8>,
    top_g2r: Option<i8>,
    best_hist: &mut SparseHist,
    cand_hist: &mut SparseHist,
    table: &[f64; SLOG2_TABLE_SIZE],
) -> i8 {
    let mut best_m = 0i8;
    let mut best_gain = score_red_candidate(
        argb,
        width,
        xs.clone(),
        ys.clone(),
        accum_r,
        0,
        left_g2r,
        top_g2r,
        best_hist,
        table,
    );

    // Seed with OLS estimate + neighbor hints.
    for hint in [Some(ols_g2r), left_g2r, top_g2r].into_iter().flatten() {
        if hint != best_m {
            let g = score_red_candidate(
                argb,
                width,
                xs.clone(),
                ys.clone(),
                accum_r,
                hint,
                left_g2r,
                top_g2r,
                cand_hist,
                table,
            );
            if g > best_gain {
                best_gain = g;
                best_m = hint;
                std::mem::swap(best_hist, cand_hist);
            }
        }
    }

    // Local binary-halving entropy refinement around the best seed.
    for step in [8i16, 4, 2, 1] {
        let center = i16::from(best_m);
        for delta in [-step, step] {
            let cand = (center + delta).clamp(-128, 127) as i8;
            if cand == best_m {
                continue;
            }
            let g = score_red_candidate(
                argb,
                width,
                xs.clone(),
                ys.clone(),
                accum_r,
                cand,
                left_g2r,
                top_g2r,
                cand_hist,
                table,
            );
            if g > best_gain {
                best_gain = g;
                best_m = cand;
                std::mem::swap(best_hist, cand_hist);
            }
        }
    }

    best_m
}

#[allow(clippy::too_many_arguments)]
fn score_blue_candidate(
    argb: &[u32],
    width: usize,
    xs: std::ops::Range<usize>,
    ys: std::ops::Range<usize>,
    accum_b: &[u32; 256],
    g2b: i8,
    r2b: i8,
    left_m: Option<(i8, i8)>,
    top_m: Option<(i8, i8)>,
    hist: &mut SparseHist,
    table: &[f64; SLOG2_TABLE_SIZE],
) -> f64 {
    hist.clear();
    for y in ys {
        let row = &argb[y * width + xs.start..y * width + xs.end];
        for &p in row {
            let b_new = argb_blue(p)
                .wrapping_sub(color_transform_delta(g2b, argb_green(p) as i8))
                .wrapping_sub(color_transform_delta(r2b, argb_red(p) as i8));
            hist.add(b_new);
        }
    }
    let mut gain = hist.combined_entropy_gain(accum_b, table);
    if g2b == 0 || left_m.map(|v| v.0) == Some(g2b) || top_m.map(|v| v.0) == Some(g2b) {
        gain += MULTIPLIER_COHERENCE_BONUS_BITS;
    }
    if r2b == 0 || left_m.map(|v| v.1) == Some(r2b) || top_m.map(|v| v.1) == Some(r2b) {
        gain += MULTIPLIER_COHERENCE_BONUS_BITS;
    }
    gain
}

/// Searches `(green_to_blue, red_to_blue)` for one tile, leaving the winning residual histogram
/// in `best_hist` for direct commit into `accum_b` without rescanning the tile.
#[allow(clippy::too_many_arguments)]
fn search_blue_multipliers(
    argb: &[u32],
    width: usize,
    xs: std::ops::Range<usize>,
    ys: std::ops::Range<usize>,
    accum_b: &[u32; 256],
    ols_pair: (i8, i8),
    left_m: Option<(i8, i8)>,
    top_m: Option<(i8, i8)>,
    search_g: bool,
    search_r: bool,
    best_hist: &mut SparseHist,
    cand_hist: &mut SparseHist,
    table: &[f64; SLOG2_TABLE_SIZE],
) -> (i8, i8) {
    let mut best_g2b = 0i8;
    let mut best_r2b = 0i8;
    let mut best_gain = score_blue_candidate(
        argb,
        width,
        xs.clone(),
        ys.clone(),
        accum_b,
        0,
        0,
        left_m,
        top_m,
        best_hist,
        table,
    );

    let mask_pair = |(g, r): (i8, i8)| (if search_g { g } else { 0 }, if search_r { r } else { 0 });

    // Seed with 2x2 OLS estimate, single-axis OLS projections, and neighbor tile pairs.
    let seeds = [
        Some(mask_pair(ols_pair)),
        search_g.then_some((ols_pair.0, 0)),
        search_r.then_some((0, ols_pair.1)),
        left_m.map(mask_pair),
        top_m.map(mask_pair),
    ];
    for (hg, hr) in seeds.into_iter().flatten() {
        if (hg, hr) != (best_g2b, best_r2b) {
            let g = score_blue_candidate(
                argb,
                width,
                xs.clone(),
                ys.clone(),
                accum_b,
                hg,
                hr,
                left_m,
                top_m,
                cand_hist,
                table,
            );
            if g > best_gain {
                best_gain = g;
                best_g2b = hg;
                best_r2b = hr;
                std::mem::swap(best_hist, cand_hist);
            }
        }
    }

    // Joint coordinate refinement around the best seed down to exact 1-step precision.
    for step in [8i16, 4, 2, 1] {
        if search_g {
            let c_g = i16::from(best_g2b);
            for delta in [-step, step] {
                let cand = (c_g + delta).clamp(-128, 127) as i8;
                if cand == best_g2b {
                    continue;
                }
                let g = score_blue_candidate(
                    argb,
                    width,
                    xs.clone(),
                    ys.clone(),
                    accum_b,
                    cand,
                    best_r2b,
                    left_m,
                    top_m,
                    cand_hist,
                    table,
                );
                if g > best_gain {
                    best_gain = g;
                    best_g2b = cand;
                    std::mem::swap(best_hist, cand_hist);
                }
            }
        }
        if search_r {
            let c_r = i16::from(best_r2b);
            for delta in [-step, step] {
                let cand = (c_r + delta).clamp(-128, 127) as i8;
                if cand == best_r2b {
                    continue;
                }
                let g = score_blue_candidate(
                    argb,
                    width,
                    xs.clone(),
                    ys.clone(),
                    accum_b,
                    best_g2b,
                    cand,
                    left_m,
                    top_m,
                    cand_hist,
                    table,
                );
                if g > best_gain {
                    best_gain = g;
                    best_r2b = cand;
                    std::mem::swap(best_hist, cand_hist);
                }
            }
        }
    }

    (best_g2b, best_r2b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lossless::decoder::reverse_transform::apply_color_transform as decode_color_transform;

    fn argb_to_rgba(argb: &[u32]) -> Vec<u8> {
        argb.iter()
            .flat_map(|&p| [argb_red(p), argb_green(p), argb_blue(p), argb_alpha(p)])
            .collect()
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
            let transformed: Vec<u32> = orig
                .iter()
                .map(|&p| transform_pixel_color(p, g2r, g2b, r2b))
                .collect();
            let sub = [pack_argb(255, r2b as u8, g2b as u8, g2r as u8)];
            let mut decoded = argb_to_rgba(&transformed);
            decode_color_transform(&mut decoded, width as u16, 4, &argb_to_rgba(&sub));
            assert_eq!(
                decoded, expected_rgba,
                "cross-color mismatch for g2r={g2r}, g2b={g2b}, r2b={r2b}"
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
        let plan = select_cross_color_multipliers(&orig, width, height, &hists)
            .expect("strongly correlated channels must trigger cross-color transform");
        assert!(
            plan.data.iter().all(|&p| argb_alpha(p) == 255),
            "RFC 9649 carrier alpha must be 255"
        );
        let mut work = orig.clone();
        apply_cross_color_in_place(&mut work, width, height, plan.size_bits, &plan.data);

        let mut decoded = argb_to_rgba(&work);
        decode_color_transform(
            &mut decoded,
            width as u16,
            plan.size_bits,
            &argb_to_rgba(&plan.data),
        );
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
        assert!(select_cross_color_multipliers(&orig, width, height, &hists).is_none());

        // Grayscale stored in Rgb8 after SubtractGreen has R == 0 and B == 0 -> O(1) early bailout.
        let gray_in_rgb: Vec<u32> = (0..width * height)
            .map(|i| pack_argb(0, 0, (i & 0xff) as u8, 0))
            .collect();
        let gray_hists = ChannelHistograms::from_argb(&gray_in_rgb, true, false);
        assert!(gray_hists.rb_bits() <= MIN_CROSS_COLOR_BASELINE_RB_BITS);
        assert!(select_cross_color_multipliers(&gray_in_rgb, width, height, &gray_hists).is_none());
    }

    #[test]
    fn cross_color_triggers_on_nonzero_constant_green_multi_tile_offsets() {
        // Constant non-zero G = 32 across 4 distinct 32x32 tiles with different Blue offsets
        // (and R = 0): `color_transform_delta(m, 32) == m`, so Cross-Color collapses all 4 tiles'
        // Blue values to 0 despite G being constant!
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
        let plan = select_cross_color_multipliers(&orig, width, height, &hists)
            .expect("nonzero constant G must still enable per-tile Blue offsets");

        let mut work = orig.clone();
        apply_cross_color_in_place(&mut work, width, height, plan.size_bits, &plan.data);
        let mut decoded = argb_to_rgba(&work);
        decode_color_transform(
            &mut decoded,
            width as u16,
            plan.size_bits,
            &argb_to_rgba(&plan.data),
        );
        assert_eq!(decoded, argb_to_rgba(&orig));
    }
}
