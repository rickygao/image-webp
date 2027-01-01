//! VP8L transform pipeline: Subtract Green, Predictor, Cross-Color, and Color Indexing.

use std::io::{self, Write};

use crate::ColorType;

use super::bit_writer::BitWriter;
use super::config::{CrunchMode, EncodeConfig};
use super::huffman::HuffmanCode;
use super::lz77::{argb_alpha, argb_blue, argb_green, argb_red, pack_argb};
use super::stream_plan::{
    select_stream_plan_with_config, select_subimage_stream_plan, BestStreamPlan,
};
use super::write_image_stream_plan;

pub(crate) mod color;
pub(crate) mod palette;
pub(crate) mod predictor;

use color::apply_cross_color_transform_if_profitable;
use palette::{try_apply_color_indexing, MAX_PALETTE_SIZE};
use predictor::{apply_predictor_in_place, select_predictor_modes};

const PREDICTOR_SUBIMAGE_CACHE_BITS: u8 = 0;
const CROSS_COLOR_SUBIMAGE_CACHE_BITS: u8 = 6;
const PALETTE_SUBIMAGE_CACHE_BITS: u8 = 4;

/// Maximum unique colors considered for bit-packed Color Indexing on `ColorType::L8` (`pack_bits > 0`).
const L8_BITPACK_MAX_COLORS: usize = 16;

/// Retained per-channel byte histograms (`[G, R, B, A]`) shared across Predictor analysis,
/// profitability gating, and Cross-Color early bailout to avoid redundant full-raster recounts.
#[derive(Clone, Debug)]
pub(crate) struct ChannelHistograms {
    /// Channel order: `0 = G`, `1 = R`, `2 = B`, `3 = A`.
    pub(crate) channels: [[u32; 256]; 4],
}

impl Default for ChannelHistograms {
    fn default() -> Self {
        Self {
            channels: [[0u32; 256]; 4],
        }
    }
}

impl ChannelHistograms {
    #[inline(always)]
    pub(crate) fn add_pixel(&mut self, pixel: u32, is_color: bool, is_alpha: bool) {
        self.channels[0][usize::from(argb_green(pixel))] += 1;
        if is_color {
            self.channels[1][usize::from(argb_red(pixel))] += 1;
            self.channels[2][usize::from(argb_blue(pixel))] += 1;
        }
        if is_alpha {
            self.channels[3][usize::from(argb_alpha(pixel))] += 1;
        }
    }

    pub(crate) fn from_argb(argb: &[u32], is_color: bool, is_alpha: bool) -> Self {
        let mut hists = Self::default();
        for &p in argb {
            hists.add_pixel(p, is_color, is_alpha);
        }
        hists
    }

    /// Exact literal Huffman `total_bits` summed across active channels (eliminates small-sample
    /// Shannon-entropy overfitting on random noise).
    pub(crate) fn exact_bits(&self, is_color: bool, is_alpha: bool) -> u64 {
        let mut total = HuffmanCode::build(&self.channels[0]).total_bits(&self.channels[0]);
        if is_color {
            total += self.rb_bits();
        }
        if is_alpha {
            total += HuffmanCode::build(&self.channels[3]).total_bits(&self.channels[3]);
        }
        total
    }

    /// Exact literal Huffman `total_bits` for Red + Blue channels.
    pub(crate) fn rb_bits(&self) -> u64 {
        HuffmanCode::build(&self.channels[1]).total_bits(&self.channels[1])
            + HuffmanCode::build(&self.channels[2]).total_bits(&self.channels[2])
    }
}

/// Computes `ceil(size / 2^bits)` matching RFC 9649 sub-image dimension rules.
#[inline(always)]
pub(crate) const fn subsample_size(size: usize, bits: u8) -> usize {
    (size + (1usize << bits) - 1) >> bits
}

/// Component-wise wrapping subtraction `(a_c - b_c) mod 256` on all 4 channels in parallel.
#[inline(always)]
pub(crate) const fn sub_pixels(a: u32, b: u32) -> u32 {
    let rb = ((a & 0x00ff_00ff) | 0x0100_0100).wrapping_sub(b & 0x00ff_00ff) & 0x00ff_00ff;
    let ag =
        (((a >> 8) & 0x00ff_00ff) | 0x0100_0100).wrapping_sub((b >> 8) & 0x00ff_00ff) & 0x00ff_00ff;
    rb | (ag << 8)
}

/// Applies the forward Subtract Green transform (`r -= g`, `b -= g`) in place.
#[inline]
pub(crate) fn apply_subtract_green(argb: &mut [u32]) {
    for p in argb {
        let g = argb_green(*p);
        let r = argb_red(*p).wrapping_sub(g);
        let b = argb_blue(*p).wrapping_sub(g);
        *p = pack_argb(argb_alpha(*p), r, g, b);
    }
}

/// A compiled transform sub-image ready for exact bit accounting and recursive emission.
#[derive(Clone)]
pub(crate) struct CompiledSubImage {
    pub(crate) width: usize,
    pub(crate) data: Vec<u32>,
    pub(crate) plan: BestStreamPlan,
}

impl CompiledSubImage {
    fn compile(data: Vec<u32>, width: usize, max_cache_bits: u8) -> Self {
        let plan = select_subimage_stream_plan(&data, width, max_cache_bits);
        Self { width, data, plan }
    }
}

/// Algebraic representation of an applied VP8L forward transform in stream emission order.
#[derive(Clone)]
pub(crate) enum AppliedTransform {
    /// Subtract Green transform (type 2; 3 bits, no sub-image).
    SubtractGreen,
    /// Tiled Predictor transform (type 0; `size_bits in 2..=9`, mode in Green channel).
    Predictor {
        size_bits: u8,
        subimage: CompiledSubImage,
    },
    /// Tiled Cross-Color transform (type 1; `size_bits in 2..=9`, multipliers in R/G/B).
    CrossColor {
        size_bits: u8,
        subimage: CompiledSubImage,
    },
    /// Color Indexing transform (type 3; `1..=256` delta-encoded palette entries).
    ColorIndexing { subimage: CompiledSubImage },
}

impl AppliedTransform {
    /// Exact number of bitstream bits required to serialize this transform (flag + header + sub-image).
    pub(crate) fn exact_bits(&self) -> u64 {
        match self {
            // 1 (present) + 2 (type 2)
            Self::SubtractGreen => 3,
            // 1 (present) + 2 (type 0) + 3 (size_bits - 2) + sub-image stream
            Self::Predictor { subimage, .. } => 6 + subimage.plan.exact_stream_bits,
            // 1 (present) + 2 (type 1) + 3 (size_bits - 2) + sub-image stream
            Self::CrossColor { subimage, .. } => 6 + subimage.plan.exact_stream_bits,
            // 1 (present) + 2 (type 3) + 8 (table_size - 1) + palette sub-image stream
            Self::ColorIndexing { subimage } => 11 + subimage.plan.exact_stream_bits,
        }
    }

    /// Writes this transform's header and recursive sub-image stream (`is_argb_img = false`) to `w`.
    fn write<W: Write>(&self, w: &mut BitWriter<W>) -> io::Result<()> {
        w.write_bit(true)?; // transform present
        match self {
            Self::Predictor {
                size_bits,
                subimage,
            } => {
                w.write_bits(0b00, 2)?;
                w.write_bits(u64::from(*size_bits - 2), 3)?;
                write_image_stream_plan(
                    w,
                    &subimage.data,
                    &subimage.plan,
                    subimage.width,
                    false,
                    false,
                )
            }
            Self::CrossColor {
                size_bits,
                subimage,
            } => {
                w.write_bits(0b01, 2)?;
                w.write_bits(u64::from(*size_bits - 2), 3)?;
                write_image_stream_plan(
                    w,
                    &subimage.data,
                    &subimage.plan,
                    subimage.width,
                    false,
                    false,
                )
            }
            Self::SubtractGreen => w.write_bits(0b10, 2),
            Self::ColorIndexing { subimage } => {
                w.write_bits(0b11, 2)?;
                w.write_bits((subimage.data.len() - 1) as u64, 8)?;
                write_image_stream_plan(
                    w,
                    &subimage.data,
                    &subimage.plan,
                    subimage.width,
                    false,
                    false,
                )
            }
        }
    }
}

/// Writes the complete VP8L transform list followed by the terminating `0` bit.
pub(crate) fn write_transforms<W: Write>(
    w: &mut BitWriter<W>,
    transforms: &[AppliedTransform],
) -> io::Result<()> {
    for transform in transforms {
        transform.write(w)?;
    }
    w.write_bit(false) // transforms done
}

/// Complete compiled VP8L frame plan (transforms + transformed main ARGB pixels + stream plan).
pub(crate) struct TransformedFramePlan {
    pub(crate) transforms: Vec<AppliedTransform>,
    pub(crate) width: usize,
    pub(crate) pixels: Vec<u32>,
    pub(crate) main_plan: BestStreamPlan,
    pub(crate) total_bits: u64,
}

impl TransformedFramePlan {
    fn from_parts(
        transforms: Vec<AppliedTransform>,
        width: usize,
        pixels: Vec<u32>,
        main_plan: BestStreamPlan,
    ) -> Self {
        let transform_bits: u64 = transforms.iter().map(AppliedTransform::exact_bits).sum();
        // +1 for the terminating `0` bit after the transform list.
        let total_bits = transform_bits + 1 + main_plan.exact_stream_bits;
        Self {
            transforms,
            width,
            pixels,
            main_plan,
            total_bits,
        }
    }
}

/// Computes exact total frame bits (`transforms + stop bit + main stream`) for a candidate.
fn exact_frame_bits(transforms: &[AppliedTransform], main_plan: &BestStreamPlan) -> u64 {
    let transform_bits: u64 = transforms.iter().map(AppliedTransform::exact_bits).sum();
    transform_bits + 1 + main_plan.exact_stream_bits
}

/// Updates `best` in place if `(transforms, main_plan)` achieves strictly fewer exact bits,
/// cloning `pixels` only on improvement so peak memory stays bounded (`<= 2` full-res rasters).
fn consider_candidate_cloned(
    best: &mut Option<TransformedFramePlan>,
    transforms: Vec<AppliedTransform>,
    width: usize,
    pixels: &[u32],
    main_plan: BestStreamPlan,
) {
    let bits = exact_frame_bits(&transforms, &main_plan);
    if best.as_ref().map_or(true, |b| bits < b.total_bits) {
        *best = Some(TransformedFramePlan {
            transforms,
            width,
            pixels: pixels.to_vec(),
            main_plan,
            total_bits: bits,
        });
    }
}

/// Fast screening config used in `MultiConfig` crunch to reject non-competitive no-predictor
/// candidates (e.g. natural photos) without paying for Meta-Huffman or Optimal DP.
const fn fast_screen_config(config: EncodeConfig) -> EncodeConfig {
    let mut c = config;
    c.use_meta_huffman = false;
    c.dp_iterations = 0;
    c.lz77_chain_depth = if config.lz77_chain_depth > 16 {
        16
    } else {
        config.lz77_chain_depth
    };
    c
}

/// Evaluates the VP8L transform pipelines according to `config` and returns the exact bit-minimum
/// `TransformedFramePlan`.
pub(crate) fn select_best_transform_plan(
    raw_argb: Vec<u32>,
    width: usize,
    height: usize,
    color: ColorType,
    config: EncodeConfig,
) -> TransformedFramePlan {
    debug_assert_eq!(width * height, raw_argb.len());

    // Fast path: uniform image needs zero transforms -> O(1) 5-singleton plan (no re-scan).
    if let Some(&first) = raw_argb.first() {
        if raw_argb.iter().all(|&p| p == first) {
            let main_plan = BestStreamPlan::uniform(first, raw_argb.len(), true);
            return TransformedFramePlan::from_parts(Vec::new(), width, raw_argb, main_plan);
        }
    }

    let (is_color, is_alpha) = match color {
        ColorType::L8 => (false, false),
        ColorType::La8 => (false, true),
        ColorType::Rgb8 => (true, false),
        ColorType::Rgba8 => (true, true),
    };
    let is_crunch = config.crunch == CrunchMode::MultiConfig;

    // 1. Check Color Indexing candidacy when enabled:
    // - L8: allow <= 16 unique values (`pack_bits > 0` for 1/2/4-bit monochrome/binary masks).
    // - La8/Rgb8/Rgba8: allow <= 256 unique colors.
    let palette_out = if config.use_color_indexing {
        let palette_limit = if color == ColorType::L8 {
            L8_BITPACK_MAX_COLORS
        } else {
            MAX_PALETTE_SIZE
        };
        try_apply_color_indexing(&raw_argb, width, height, palette_limit)
    } else {
        None
    };

    let mut best_plan: Option<TransformedFramePlan> = None;

    if let Some(pal) = palette_out {
        let pal_width = pal.packed_width;
        let pal_len = pal.delta_palette.len();
        let pal_pack_bits = pal.pack_bits;
        let pal_sub =
            CompiledSubImage::compile(pal.delta_palette, pal_len, PALETTE_SUBIMAGE_CACHE_BITS);

        let main_plan =
            select_stream_plan_with_config(&pal.pixels, pal_width, height, true, config);
        let plain_bits = pal_sub.plan.exact_stream_bits + 11 + 1 + main_plan.exact_stream_bits;

        let pred_candidate = if pal_pack_bits == 0
            && config.use_predictor
            && pal.pixels.len() >= 256
        {
            let orig_bits =
                ChannelHistograms::from_argb(&pal.pixels, false, false).exact_bits(false, false);
            let pred = select_predictor_modes(&pal.pixels, pal_width, height, false, false);
            let pred_sub = CompiledSubImage::compile(
                pred.modes,
                pred.block_width,
                PREDICTOR_SUBIMAGE_CACHE_BITS,
            );
            let pred_bits = pred.residual_hists.exact_bits(false, false);
            if pred_bits + pred_sub.plan.exact_stream_bits + 6 < orig_bits {
                let mut pred_pixels = pal.pixels.clone();
                apply_predictor_in_place(
                    &mut pred_pixels,
                    pal_width,
                    height,
                    pred.size_bits,
                    &pred_sub.data,
                );
                let pred_main =
                    select_stream_plan_with_config(&pred_pixels, pal_width, height, true, config);
                let pred_total_bits = pal_sub.plan.exact_stream_bits
                    + 11
                    + pred_sub.plan.exact_stream_bits
                    + 6
                    + 1
                    + pred_main.exact_stream_bits;
                if pred_total_bits < plain_bits {
                    Some((pred.size_bits, pred_sub, pred_pixels, pred_main))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let pal_plan = match pred_candidate {
            Some((size_bits, pred_sub, residuals, pred_main)) => {
                let transforms = vec![
                    AppliedTransform::ColorIndexing { subimage: pal_sub },
                    AppliedTransform::Predictor {
                        size_bits,
                        subimage: pred_sub,
                    },
                ];
                TransformedFramePlan::from_parts(transforms, pal_width, residuals, pred_main)
            }
            None => {
                let transforms = vec![AppliedTransform::ColorIndexing { subimage: pal_sub }];
                TransformedFramePlan::from_parts(transforms, pal_width, pal.pixels, main_plan)
            }
        };

        // In Standard mode, fast-accept bit-packed palettes on large non-degenerate 2D images
        // already achieving < 1.5 bpp. MultiConfig crunch always lets Spatial/SG-only compete.
        if !is_crunch
            && pal_pack_bits > 0
            && width >= 16
            && height >= 16
            && raw_argb.len() >= 4096
            && pal_plan.total_bits * 2 < (raw_argb.len() as u64) * 3
        {
            return pal_plan;
        }
        best_plan = Some(pal_plan);
    }

    // 2. Sequential in-place Spatial / Crunch cascade consuming `raw_argb`.
    let mut spatial_pixels = raw_argb;
    let mut spatial_transforms = Vec::with_capacity(3);

    // Optional Raw (zero-transform) candidate in MultiConfig when RGB is uncorrelated with Green:
    // SubtractGreen is a pixel bijection so LZ77 matches are identical; Raw can win only when
    // raw literal R+B Huffman bits are lower than SubtractGreen's literal R+B bits.
    let raw_rb_bits = if is_crunch && is_color && config.use_subtract_green {
        Some(ChannelHistograms::from_argb(&spatial_pixels, true, false).rb_bits())
    } else {
        None
    };

    if config.use_subtract_green {
        // If Raw's R+B cost is strictly cheaper before SubtractGreen, evaluate Raw first.
        if let Some(raw_rb) = raw_rb_bits {
            let mut sg_rb_r = [0u32; 256];
            let mut sg_rb_b = [0u32; 256];
            for &p in &spatial_pixels {
                let g = argb_green(p);
                sg_rb_r[usize::from(argb_red(p).wrapping_sub(g))] += 1;
                sg_rb_b[usize::from(argb_blue(p).wrapping_sub(g))] += 1;
            }
            let sg_rb = HuffmanCode::build(&sg_rb_r).total_bits(&sg_rb_r)
                + HuffmanCode::build(&sg_rb_b).total_bits(&sg_rb_b);
            if raw_rb + 3 < sg_rb || (config.extra_crunch_candidates && raw_rb <= sg_rb + 128) {
                let raw_plan =
                    select_stream_plan_with_config(&spatial_pixels, width, height, true, config);
                consider_candidate_cloned(
                    &mut best_plan,
                    Vec::new(),
                    width,
                    &spatial_pixels,
                    raw_plan,
                );
            }
        }

        apply_subtract_green(&mut spatial_pixels);
        spatial_transforms.push(AppliedTransform::SubtractGreen);
    }

    let mut current_hists = ChannelHistograms::from_argb(&spatial_pixels, is_color, is_alpha);
    let mut predictor_applied = false;

    if config.use_predictor && ((width > 1 && height > 1) || spatial_pixels.len() >= 4) {
        let orig_bits = current_hists.exact_bits(is_color, is_alpha);
        let pred = select_predictor_modes(&spatial_pixels, width, height, is_color, is_alpha);
        let pred_sub =
            CompiledSubImage::compile(pred.modes, pred.block_width, PREDICTOR_SUBIMAGE_CACHE_BITS);
        let pred_bits = pred.residual_hists.exact_bits(is_color, is_alpha);
        let pred_total_est = pred_bits + pred_sub.plan.exact_stream_bits + 6;

        // In MultiConfig crunch, also evaluate the no-Predictor stream (SubtractGreen-only or Raw)
        // BEFORE mutating `spatial_pixels` whenever greedy LZ77+cache is competitive with Predictor
        // residuals (crucial for sharp UI/screenshots/glyphs where Predictor breaks exact copies).
        if is_crunch && pred_total_est < orig_bits {
            let screen = select_stream_plan_with_config(
                &spatial_pixels,
                width,
                height,
                true,
                fast_screen_config(config),
            );
            let competitive_vs_pred = screen.exact_stream_bits * 100 <= pred_total_est * 125;
            let competitive_vs_best = best_plan.as_ref().map_or(true, |b| {
                screen.exact_stream_bits * 100 <= b.total_bits * 160
            });
            if competitive_vs_pred && competitive_vs_best {
                let no_pred_plan =
                    select_stream_plan_with_config(&spatial_pixels, width, height, true, config);
                consider_candidate_cloned(
                    &mut best_plan,
                    spatial_transforms.clone(),
                    width,
                    &spatial_pixels,
                    no_pred_plan,
                );
            }
        }

        if pred_total_est < orig_bits {
            apply_predictor_in_place(
                &mut spatial_pixels,
                width,
                height,
                pred.size_bits,
                &pred_sub.data,
            );
            current_hists = pred.residual_hists;
            spatial_transforms.push(AppliedTransform::Predictor {
                size_bits: pred.size_bits,
                subimage: pred_sub,
            });
            predictor_applied = true;
        }
    }

    // In Best (`extra_crunch_candidates`), when both Predictor and Cross-Color are active,
    // evaluate `SG + Predictor` (without Cross-Color) only when Cross-Color actually triggers,
    // avoiding duplicate work when Cross-Color declines.
    let mut pre_cc_plan: Option<BestStreamPlan> = None;
    let mut pre_cc_transforms: Option<Vec<AppliedTransform>> = None;
    let mut pre_cc_pixels: Option<Vec<u32>> = None;

    if is_color && config.use_cross_color {
        if config.extra_crunch_candidates && predictor_applied {
            // Snapshot only when Cross-Color is eligible to run (rb_bits > 64).
            if current_hists.rb_bits() > 64 {
                let snapshot = spatial_pixels.clone();
                if let Some(cc) = apply_cross_color_transform_if_profitable(
                    &mut spatial_pixels,
                    width,
                    height,
                    &current_hists,
                ) {
                    // Cross-Color fired -> evaluate the pre-Cross-Color snapshot too.
                    let no_cc_main =
                        select_stream_plan_with_config(&snapshot, width, height, true, config);
                    pre_cc_plan = Some(no_cc_main);
                    pre_cc_transforms = Some(spatial_transforms.clone());
                    pre_cc_pixels = Some(snapshot);

                    let cc_sub = CompiledSubImage::compile(
                        cc.data,
                        cc.block_width,
                        CROSS_COLOR_SUBIMAGE_CACHE_BITS,
                    );
                    spatial_transforms.push(AppliedTransform::CrossColor {
                        size_bits: cc.size_bits,
                        subimage: cc_sub,
                    });
                }
            }
        } else if let Some(cc) = apply_cross_color_transform_if_profitable(
            &mut spatial_pixels,
            width,
            height,
            &current_hists,
        ) {
            let cc_sub =
                CompiledSubImage::compile(cc.data, cc.block_width, CROSS_COLOR_SUBIMAGE_CACHE_BITS);
            spatial_transforms.push(AppliedTransform::CrossColor {
                size_bits: cc.size_bits,
                subimage: cc_sub,
            });
        }
    }

    if let (Some(no_cc_plan), Some(no_cc_transforms), Some(no_cc_pixels)) =
        (pre_cc_plan, pre_cc_transforms, pre_cc_pixels)
    {
        let cand =
            TransformedFramePlan::from_parts(no_cc_transforms, width, no_cc_pixels, no_cc_plan);
        if best_plan
            .as_ref()
            .map_or(true, |b| cand.total_bits < b.total_bits)
        {
            best_plan = Some(cand);
        }
    }

    let spatial_main = select_stream_plan_with_config(&spatial_pixels, width, height, true, config);
    let spatial_plan =
        TransformedFramePlan::from_parts(spatial_transforms, width, spatial_pixels, spatial_main);

    match best_plan {
        Some(prev) if prev.total_bits < spatial_plan.total_bits => prev,
        _ => spatial_plan,
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::{EncoderParams, WebPDecoder, WebPEncoder};

    fn assert_dual_decode(
        encoded: &[u8],
        expected_width: u32,
        expected_height: u32,
        expected: &[u8],
        has_alpha: bool,
    ) {
        let mut dec = WebPDecoder::new(Cursor::new(encoded)).unwrap();
        assert_eq!(dec.dimensions(), (expected_width, expected_height));
        assert_eq!(dec.has_alpha(), has_alpha);
        let mut ours = vec![0u8; expected.len()];
        dec.read_image(&mut ours).unwrap();
        assert_eq!(ours, expected, "image-webp decode mismatch");

        let lw = webp::Decoder::new(encoded)
            .decode()
            .expect("libwebp decode failed");
        assert_eq!((lw.width(), lw.height()), (expected_width, expected_height));
        assert_eq!(&*lw, expected, "libwebp decode mismatch");
    }

    #[test]
    fn pipeline_exercises_subtract_green_predictor_and_cross_color_with_exact_bit_accounting() {
        let width = 64usize;
        let height = 64usize;
        // Correlated smooth color image (> 256 unique colors) so Spatial triggers all 3 transforms:
        // SubtractGreen + Predictor + CrossColor.
        let mut state = 0x517c_c1b7_2722_0a95u64;
        let mut rgb = Vec::with_capacity(width * height * 3);
        let mut argb = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let dg = ((state & 0x1f) as i32) - 16;
                let dr = (((state >> 5) & 0x7) as i32) - 3;
                let db = (((state >> 8) & 0x7) as i32) - 3;
                let g = ((x * 2 + y * 2) as i32 + dg).clamp(20, 235) as u8;
                // Strong non-unit slope plus small independent jitter (> 256 unique colors)
                // so Spatial triggers SubtractGreen + Predictor + CrossColor.
                let r = ((i32::from(g) * 3 / 2 + dr).clamp(0, 255)) as u8;
                let b = ((i32::from(g) / 3 + i32::from(r) / 4 + db).clamp(0, 255)) as u8;
                rgb.extend_from_slice(&[r, g, b]);
                argb.push(pack_argb(255, r, g, b));
            }
        }

        let plan = select_best_transform_plan(
            argb,
            width,
            height,
            ColorType::Rgb8,
            EncodeConfig::balanced(),
        );
        assert!(
            plan.transforms
                .iter()
                .any(|t| matches!(t, AppliedTransform::SubtractGreen)),
            "expected SubtractGreen"
        );
        assert!(
            plan.transforms
                .iter()
                .any(|t| matches!(t, AppliedTransform::Predictor { .. })),
            "expected Predictor"
        );
        assert!(
            plan.transforms
                .iter()
                .any(|t| matches!(t, AppliedTransform::CrossColor { .. })),
            "expected CrossColor"
        );

        // Verify exact bit-accounting matches actual serialized byte count.
        let mut body = Vec::new();
        {
            let mut w = BitWriter::new(&mut body);
            write_transforms(&mut w, &plan.transforms).unwrap();
            write_image_stream_plan(
                &mut w,
                &plan.pixels,
                &plan.main_plan,
                plan.width,
                true,
                true,
            )
            .unwrap();
            w.flush().unwrap();
        }
        assert_eq!(
            body.len(),
            (plan.total_bits as usize).div_ceil(8),
            "plan.total_bits={} does not match serialized {} bytes",
            plan.total_bits,
            body.len()
        );

        // Full WebPEncoder dual-decoder verification (both predictor=true and predictor=false).
        let mut out = Vec::new();
        WebPEncoder::new(&mut out)
            .encode(&rgb, width as u32, height as u32, ColorType::Rgb8)
            .unwrap();
        assert_dual_decode(&out, width as u32, height as u32, &rgb, false);

        let mut no_pred_params = EncoderParams::default();
        no_pred_params.use_predictor_transform = false;
        let mut out_no_pred = Vec::new();
        let mut enc = WebPEncoder::new(&mut out_no_pred);
        enc.set_params(no_pred_params);
        enc.encode(&rgb, width as u32, height as u32, ColorType::Rgb8)
            .unwrap();
        assert_dual_decode(&out_no_pred, width as u32, height as u32, &rgb, false);
    }

    #[test]
    fn pipeline_selects_palette_with_exact_alpha_preservation_and_honors_no_predictor() {
        let width = 64usize;
        let height = 64usize;
        // 8-color RGBA sprite including non-zero RGB under A == 0 (tests exact=true preservation).
        let pal: [[u8; 4]; 8] = [
            [123, 45, 67, 0], // non-zero RGB under fully transparent alpha!
            [200, 10, 20, 0], // second distinct transparent pixel!
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 192],
            [0, 255, 255, 128],
            [255, 255, 255, 255],
        ];
        let mut rgba = Vec::with_capacity(width * height * 4);
        let mut argb = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let c = pal[((x / 4) + (y / 4) * 3) % pal.len()];
                rgba.extend_from_slice(&c);
                argb.push(pack_argb(c[3], c[0], c[1], c[2]));
            }
        }

        let plan = select_best_transform_plan(
            argb.clone(),
            width,
            height,
            ColorType::Rgba8,
            EncodeConfig::balanced(),
        );
        assert!(
            plan.transforms
                .iter()
                .any(|t| matches!(t, AppliedTransform::ColorIndexing { .. })),
            "expected ColorIndexing on 8-color sprite"
        );
        assert!(
            !plan
                .transforms
                .iter()
                .any(|t| matches!(t, AppliedTransform::Predictor { .. })),
            "bit-packed palette must never emit Predictor"
        );

        let mut out = Vec::new();
        WebPEncoder::new(&mut out)
            .encode(&rgba, width as u32, height as u32, ColorType::Rgba8)
            .unwrap();
        assert_dual_decode(&out, width as u32, height as u32, &rgba, true);

        // Also test 64-color unpacked palette with use_predictor = false (must NEVER emit Predictor).
        let mut argb64 = Vec::with_capacity(width * height);
        let mut rgba64 = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let idx = ((x / 2 + y * 3) % 64) as u8;
                let r = idx.wrapping_mul(4);
                let g = idx.wrapping_mul(3).wrapping_add(10);
                let b = 255 - idx.wrapping_mul(4);
                let a = if idx == 0 { 0 } else { 255 };
                rgba64.extend_from_slice(&[r, g, b, a]);
                argb64.push(pack_argb(a, r, g, b));
            }
        }
        let mut cfg_no_pred = EncodeConfig::balanced();
        cfg_no_pred.use_predictor = false;
        let plan_no_pred =
            select_best_transform_plan(argb64, width, height, ColorType::Rgba8, cfg_no_pred);
        assert!(
            !plan_no_pred
                .transforms
                .iter()
                .any(|t| matches!(t, AppliedTransform::Predictor { .. })),
            "use_predictor=false must never emit Predictor"
        );

        let mut params = EncoderParams::default();
        params.use_predictor_transform = false;
        let mut out64 = Vec::new();
        let mut enc = WebPEncoder::new(&mut out64);
        enc.set_params(params);
        enc.encode(&rgba64, width as u32, height as u32, ColorType::Rgba8)
            .unwrap();
        assert_dual_decode(&out64, width as u32, height as u32, &rgba64, true);
    }

    #[test]
    fn l8_binary_pattern_selects_bit_packed_color_indexing() {
        let width = 64usize;
        let height = 64usize;
        // High-entropy pseudo-random 1-bit monochrome L8 mask: Spatial needs ~1 bit/px literal
        // without bit-packing, whereas 1-bit Color Indexing packs 8 pixels per green byte.
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut l8 = Vec::with_capacity(width * height);
        let mut rgb_expected = Vec::with_capacity(width * height * 3);
        let mut argb = Vec::with_capacity(width * height);
        for _ in 0..width * height {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let v = if state & 1 == 0 { 0u8 } else { 255u8 };
            l8.push(v);
            rgb_expected.extend_from_slice(&[v, v, v]);
            argb.push(pack_argb(255, v, v, v));
        }

        let plan = select_best_transform_plan(
            argb,
            width,
            height,
            ColorType::L8,
            EncodeConfig::balanced(),
        );
        assert!(
            plan.transforms
                .iter()
                .any(|t| matches!(t, AppliedTransform::ColorIndexing { .. })),
            "expected bit-packed ColorIndexing on binary L8 mask"
        );
        assert_eq!(plan.width, width / 8);

        let mut out = Vec::new();
        WebPEncoder::new(&mut out)
            .encode(&l8, width as u32, height as u32, ColorType::L8)
            .unwrap();
        assert_dual_decode(&out, width as u32, height as u32, &rgb_expected, false);
    }

    #[test]
    fn narrow_1024x1_alternating_picks_smaller_spatial_plan_over_palette() {
        let width = 1024usize;
        let height = 1usize;
        // Alternating [128, 0] in L8: Left predictor produces constant residual 128 for all x >= 1
        // (1 literal + 1 copy or 5 singleton-like trees), beating Color Indexing's palette header.
        let mut l8 = Vec::with_capacity(width);
        let mut rgb_expected = Vec::with_capacity(width * 3);
        let mut argb = Vec::with_capacity(width);
        for x in 0..width {
            let v = if x & 1 == 0 { 128u8 } else { 0u8 };
            l8.push(v);
            rgb_expected.extend_from_slice(&[v, v, v]);
            argb.push(pack_argb(255, v, v, v));
        }

        let plan = select_best_transform_plan(
            argb,
            width,
            height,
            ColorType::L8,
            EncodeConfig::balanced(),
        );
        assert!(
            !plan
                .transforms
                .iter()
                .any(|t| matches!(t, AppliedTransform::ColorIndexing { .. })),
            "expected Spatial (SubtractGreen + Predictor/LZ77) to beat ColorIndexing on 1024x1 alternating strip"
        );

        let mut out = Vec::new();
        WebPEncoder::new(&mut out)
            .encode(&l8, width as u32, height as u32, ColorType::L8)
            .unwrap();
        assert_dual_decode(&out, width as u32, height as u32, &rgb_expected, false);
    }

    #[test]
    fn large_uniform_image_uses_o1_zero_payload_emission() {
        let width = 1024usize;
        let height = 1024usize;
        let rgb = vec![42u8, 128, 200].repeat(width * height);
        let argb = vec![pack_argb(255, 42, 128, 200); width * height];

        let plan = select_best_transform_plan(
            argb,
            width,
            height,
            ColorType::Rgb8,
            EncodeConfig::balanced(),
        );
        assert!(plan.transforms.is_empty());
        assert_eq!(plan.main_plan.cache_bits, 0);
        assert!(matches!(
            plan.main_plan.coding,
            crate::lossless::encoder::stream_plan::EntropyCoding::Single(ref trees)
                if trees.is_uniform_literal()
        ));

        let mut out = Vec::new();
        WebPEncoder::new(&mut out)
            .encode(&rgb, width as u32, height as u32, ColorType::Rgb8)
            .unwrap();
        assert!(
            out.len() <= 40,
            "1024x1024 uniform WebP should be tiny (0 payload bits), got {} bytes",
            out.len()
        );
        assert_dual_decode(&out, width as u32, height as u32, &rgb, false);
    }
}
