//! VP8L transform pipeline: Subtract Green, Predictor, Cross-Color, and Color Indexing.

use std::io::{self, Write};

use crate::ColorType;

use super::bit_writer::BitWriter;
use super::config::{CrunchMode, EncodeConfig, PredictorStrategy};
use super::huffman::HuffmanCode;
use super::lz77::{argb_alpha, argb_blue, argb_green, argb_red, pack_argb};
use super::stream_plan::{
    apply_meta_huffman, apply_optimal_dp, refine_stream_plan, select_greedy_stream_plan,
    select_stream_plan_with_config, select_subimage_stream_plan, BestStreamPlan,
};
use super::{write_image_stream_plan, ImageView};

pub(crate) mod color;
pub(crate) mod palette;
pub(crate) mod predictor;

use color::{apply_cross_color_in_place, select_cross_color_multipliers};
use palette::{
    extract_unique_colors, materialize_color_indexing, order_palette_color_delta,
    order_palette_cooccurrence, palette_pack_bits, ColorIndexingOutput, MAX_PALETTE_SIZE,
};
use predictor::{
    apply_fixed_avg2_predictor_in_place, apply_predictor_in_place, select_predictor_modes,
    smooth_transparent_for_predictor, undo_predictor_in_place,
};

const PREDICTOR_SUBIMAGE_CACHE_BITS: u8 = 0;
const CROSS_COLOR_SUBIMAGE_CACHE_BITS: u8 = 6;
const PALETTE_SUBIMAGE_CACHE_BITS: u8 = 4;

/// Maximum unique colors considered for bit-packed Color Indexing on `ColorType::L8` (`pack_bits > 0`).
const L8_BITPACK_MAX_COLORS: usize = 16;

/// Active channel flags derived from the input [`ColorType`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct ChannelFlags {
    pub(super) is_color: bool,
    pub(super) is_alpha: bool,
}

impl ChannelFlags {
    #[inline]
    pub(super) const fn from_color_type(color: ColorType) -> Self {
        match color {
            ColorType::L8 => Self {
                is_color: false,
                is_alpha: false,
            },
            ColorType::La8 => Self {
                is_color: false,
                is_alpha: true,
            },
            ColorType::Rgb8 => Self {
                is_color: true,
                is_alpha: false,
            },
            ColorType::Rgba8 => Self {
                is_color: true,
                is_alpha: true,
            },
        }
    }
}

/// Half-open tile bounds `[x_start, x_end) x [y_start, y_end)` within a raster.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct TileRect {
    pub(super) x_start: usize,
    pub(super) x_end: usize,
    pub(super) y_start: usize,
    pub(super) y_end: usize,
}

impl TileRect {
    #[inline]
    pub(super) const fn is_empty(self) -> bool {
        self.x_start >= self.x_end || self.y_start >= self.y_end
    }
}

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
    #[inline]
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

    /// Returns `true` when channel `ch` (`0=G, 1=R, 2=B, 3=A`) is strictly zero at every pixel.
    pub(crate) fn is_all_zero(&self, ch: usize) -> bool {
        self.channels[ch][1..].iter().all(|&c| c == 0)
    }
}

/// Computes `ceil(size / 2^bits)` matching RFC 9649 sub-image dimension rules.
#[inline]
pub(crate) const fn subsample_size(size: usize, bits: u8) -> usize {
    (size + (1usize << bits) - 1) >> bits
}

/// Component-wise wrapping subtraction `(a_c - b_c) mod 256` on all 4 channels in parallel.
#[inline]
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

/// Pixel payload for a compiled VP8L frame, avoiding any heap allocation on uniform frames.
pub(crate) enum FramePixels {
    /// Uniform single-color frame (0-byte pixel buffer; `write_image_stream_plan` emits 0 payload bits).
    Uniform,
    /// Full-resolution or palette-packed `0xAARRGGBB` pixel raster.
    Raster(Vec<u32>),
}

impl FramePixels {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u32] {
        match self {
            Self::Uniform => &[],
            Self::Raster(v) => v.as_slice(),
        }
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
    fn compile(
        data: Vec<u32>,
        width: usize,
        local_cache_cap: u8,
        parent_config: EncodeConfig,
    ) -> Self {
        let plan = select_subimage_stream_plan(&data, width, local_cache_cap, parent_config);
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
                write_image_stream_plan(w, &subimage.data, &subimage.plan, subimage.width, false)
            }
            Self::CrossColor {
                size_bits,
                subimage,
            } => {
                w.write_bits(0b01, 2)?;
                w.write_bits(u64::from(*size_bits - 2), 3)?;
                write_image_stream_plan(w, &subimage.data, &subimage.plan, subimage.width, false)
            }
            Self::SubtractGreen => w.write_bits(0b10, 2),
            Self::ColorIndexing { subimage } => {
                w.write_bits(0b11, 2)?;
                w.write_bits((subimage.data.len() - 1) as u64, 8)?;
                write_image_stream_plan(w, &subimage.data, &subimage.plan, subimage.width, false)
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
    pub(crate) pixels: FramePixels,
    pub(crate) main_plan: BestStreamPlan,
    pub(crate) total_bits: u64,
}

impl TransformedFramePlan {
    fn from_parts(
        transforms: Vec<AppliedTransform>,
        width: usize,
        pixels: FramePixels,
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

/// Fast stratified interior check for exact 2D pixel repetition (`L` or `T` neighbor matches).
///
/// Samples `(row, interior_col)` pairs (`x >= 1`, `y >= 1`) with row-varying interior columns so
/// `idx - 1` never crosses a row boundary and stride can never alias `width` onto column 0.
fn has_spatial_repetition(argb: &[u32], width: usize) -> bool {
    let n = argb.len();
    let height = n.checked_div(width).unwrap_or(0);
    if n < 256 || width < 2 || height < 2 {
        return true;
    }
    let interior_w = width - 1;
    let interior_h = height - 1;
    let rows = interior_h.min(32);
    let cols = interior_w.min(32);
    let mut samples = 0usize;
    let mut matches = 0usize;
    for ry in 0..rows {
        let y = 1 + (ry * interior_h) / rows;
        let row_off = y * width;
        for cx in 0..cols {
            let x = 1 + ((cx * interior_w) / cols + ry * 7) % interior_w;
            let idx = row_off + x;
            let p = argb[idx];
            if p == argb[idx - 1] || p == argb[idx - width] {
                matches += 1;
            }
            samples += 1;
        }
    }
    matches * 20 >= samples
}

/// Computes exact total frame bits (`transforms + stop bit + main stream`) for a candidate.
fn exact_frame_bits(transforms: &[AppliedTransform], main_plan: &BestStreamPlan) -> u64 {
    let transform_bits: u64 = transforms.iter().map(AppliedTransform::exact_bits).sum();
    transform_bits + 1 + main_plan.exact_stream_bits
}

/// Updates `best` in place if `(transforms, main_plan)` achieves strictly fewer exact bits,
/// reusing the incumbent's pixel buffer on updates so peak memory stays strictly `<= 2` full-res
/// rasters across all crunch modes.
fn consider_candidate_reusing_buf(
    best: &mut Option<TransformedFramePlan>,
    transforms: Vec<AppliedTransform>,
    width: usize,
    pixels: &[u32],
    main_plan: BestStreamPlan,
) {
    let bits = exact_frame_bits(&transforms, &main_plan);
    match best {
        Some(incumbent) if bits < incumbent.total_bits => {
            incumbent.transforms = transforms;
            incumbent.width = width;
            match &mut incumbent.pixels {
                FramePixels::Raster(buf) => {
                    buf.clear();
                    buf.extend_from_slice(pixels);
                }
                FramePixels::Uniform => {
                    incumbent.pixels = FramePixels::Raster(pixels.to_vec());
                }
            }
            incumbent.main_plan = main_plan;
            incumbent.total_bits = bits;
        }
        None => {
            *best = Some(TransformedFramePlan {
                transforms,
                width,
                pixels: FramePixels::Raster(pixels.to_vec()),
                main_plan,
                total_bits: bits,
            });
        }
        Some(_) => {}
    }
}

/// Compiles one [`ColorIndexingOutput`] (plain, plus in-place unpacked Predictor when eligible)
/// using at most 1 palette pixel buffer (rolling back in place if Predictor does not beat plain).
fn evaluate_palette_candidate(
    mut pal: ColorIndexingOutput,
    height: usize,
    config: EncodeConfig,
) -> (TransformedFramePlan, u8) {
    let pal_width = pal.packed_width;
    let pal_len = pal.delta_palette.len();
    let pal_pack_bits = pal.pack_bits;
    let pal_sub = CompiledSubImage::compile(
        pal.delta_palette,
        pal_len,
        PALETTE_SUBIMAGE_CACHE_BITS,
        config,
    );

    let main_plan = select_stream_plan_with_config(&pal.pixels, pal_width, height, true, config);
    let plain_bits = pal_sub.plan.exact_stream_bits + 11 + 1 + main_plan.exact_stream_bits;

    let allow_pred = matches!(
        config.predictor,
        PredictorStrategy::TiledFast | PredictorStrategy::TiledFull
    );
    let fast_pred = config.predictor == PredictorStrategy::TiledFast;

    if pal_pack_bits == 0 && allow_pred && pal.pixels.len() >= 256 {
        let channels = ChannelFlags {
            is_color: false,
            is_alpha: false,
        };
        let orig_bits =
            ChannelHistograms::from_argb(&pal.pixels, false, false).exact_bits(false, false);
        let pred = select_predictor_modes(
            ImageView::new(&pal.pixels, pal_width, height),
            channels,
            fast_pred,
            true,
        );
        let pred_sub = CompiledSubImage::compile(
            pred.modes,
            pred.block_width,
            PREDICTOR_SUBIMAGE_CACHE_BITS,
            config,
        );
        let pred_bits = pred.residual_hists.exact_bits(false, false);
        if pred_bits + pred_sub.plan.exact_stream_bits + 6 < orig_bits {
            apply_predictor_in_place(
                &mut pal.pixels,
                pal_width,
                height,
                pred.size_bits,
                &pred_sub.data,
            );
            let pred_main =
                select_stream_plan_with_config(&pal.pixels, pal_width, height, true, config);
            let pred_total_bits = pal_sub.plan.exact_stream_bits
                + 11
                + pred_sub.plan.exact_stream_bits
                + 6
                + 1
                + pred_main.exact_stream_bits;
            if pred_total_bits < plain_bits {
                let transforms = vec![
                    AppliedTransform::ColorIndexing { subimage: pal_sub },
                    AppliedTransform::Predictor {
                        size_bits: pred.size_bits,
                        subimage: pred_sub,
                    },
                ];
                return (
                    TransformedFramePlan::from_parts(
                        transforms,
                        pal_width,
                        FramePixels::Raster(pal.pixels),
                        pred_main,
                    ),
                    pal_pack_bits,
                );
            }
            undo_predictor_in_place(
                &mut pal.pixels,
                pal_width,
                height,
                pred.size_bits,
                &pred_sub.data,
            );
        }
    }

    let transforms = vec![AppliedTransform::ColorIndexing { subimage: pal_sub }];
    (
        TransformedFramePlan::from_parts(
            transforms,
            pal_width,
            FramePixels::Raster(pal.pixels),
            main_plan,
        ),
        pal_pack_bits,
    )
}

enum PaletteSelection {
    None,
    Candidate(TransformedFramePlan),
    EarlyWinner(TransformedFramePlan),
}

fn select_palette_pipeline(
    raw_argb: &[u32],
    width: usize,
    height: usize,
    color: ColorType,
    config: EncodeConfig,
    cand_cfg: EncodeConfig,
) -> PaletteSelection {
    if !config.use_color_indexing {
        return PaletteSelection::None;
    }
    let palette_limit = if color == ColorType::L8 {
        L8_BITPACK_MAX_COLORS
    } else {
        MAX_PALETTE_SIZE
    };
    let Some(entries) = extract_unique_colors(raw_argb, palette_limit) else {
        return PaletteSelection::None;
    };

    let is_crunch = config.crunch == CrunchMode::MultiConfig;
    let delta_palette = order_palette_color_delta(&entries);
    let cooc_palette = if is_crunch && palette_pack_bits(entries.len()) == 0 {
        let p = order_palette_cooccurrence(raw_argb, width, height, &entries);
        (p != delta_palette).then_some(p)
    } else {
        None
    };
    // Retain the <= 1 KiB delta palette order when evaluating a rival co-occurrence palette so
    // rolling back never recomputes the nearest-neighbor chain or holds 3 full-res rasters.
    let delta_palette_backup = cooc_palette.is_some().then(|| delta_palette.clone());

    let delta_out = materialize_color_indexing(raw_argb, width, height, delta_palette);
    let (mut pal_plan, pal_pack_bits) = evaluate_palette_candidate(delta_out, height, cand_cfg);

    if let Some(cooc_pal) = cooc_palette {
        let delta_bits = pal_plan.total_bits;
        let delta_transforms = pal_plan.transforms;
        let delta_width = pal_plan.width;
        let delta_main = pal_plan.main_plan;
        drop(pal_plan.pixels);

        let cooc_out = materialize_color_indexing(raw_argb, width, height, cooc_pal);
        let (cooc_plan, _) = evaluate_palette_candidate(cooc_out, height, cand_cfg);
        if cooc_plan.total_bits < delta_bits {
            pal_plan = cooc_plan;
        } else {
            drop(cooc_plan);
            let mut restored =
                materialize_color_indexing(raw_argb, width, height, delta_palette_backup.unwrap());
            if let Some(AppliedTransform::Predictor {
                size_bits,
                subimage,
            }) = delta_transforms.get(1)
            {
                apply_predictor_in_place(
                    &mut restored.pixels,
                    delta_width,
                    height,
                    *size_bits,
                    &subimage.data,
                );
            }
            pal_plan = TransformedFramePlan {
                transforms: delta_transforms,
                width: delta_width,
                pixels: FramePixels::Raster(restored.pixels),
                main_plan: delta_main,
                total_bits: delta_bits,
            };
        }
    }

    if !is_crunch
        && pal_pack_bits > 0
        && width >= 16
        && height >= 16
        && raw_argb.len() >= 4096
        && pal_plan.total_bits * 2 < (raw_argb.len() as u64) * 3
    {
        return PaletteSelection::EarlyWinner(pal_plan);
    }
    PaletteSelection::Candidate(pal_plan)
}

fn screen_raw_before_subtract_green(
    pixels: &[u32],
    width: usize,
    height: usize,
    config: EncodeConfig,
    cand_cfg: EncodeConfig,
    best_plan: &mut Option<TransformedFramePlan>,
) {
    let raw_rb = ChannelHistograms::from_argb(pixels, true, false).rb_bits();
    let mut sg_rb_r = [0u32; 256];
    let mut sg_rb_b = [0u32; 256];
    for &p in pixels {
        let g = argb_green(p);
        sg_rb_r[usize::from(argb_red(p).wrapping_sub(g))] += 1;
        sg_rb_b[usize::from(argb_blue(p).wrapping_sub(g))] += 1;
    }
    let sg_rb = HuffmanCode::build(&sg_rb_r).total_bits(&sg_rb_r)
        + HuffmanCode::build(&sg_rb_b).total_bits(&sg_rb_b);
    // SubtractGreen costs 3 header bits, so Raw wins whenever raw_rb < sg_rb + 3.
    if raw_rb < sg_rb + 3 || (config.extra_crunch_candidates && raw_rb <= sg_rb + 128) {
        let raw_plan = select_stream_plan_with_config(pixels, width, height, true, cand_cfg);
        consider_candidate_reusing_buf(best_plan, Vec::new(), width, pixels, raw_plan);
    }
}

#[derive(Copy, Clone)]
struct SpatialStageCtx {
    width: usize,
    height: usize,
    channels: ChannelFlags,
    config: EncodeConfig,
    cand_cfg: EncodeConfig,
}

fn apply_spatial_predictor_stage(
    pixels: &mut [u32],
    ctx: SpatialStageCtx,
    transforms: &mut Vec<AppliedTransform>,
    best_plan: &mut Option<TransformedFramePlan>,
) -> (bool, Option<ChannelHistograms>) {
    let SpatialStageCtx {
        width,
        height,
        channels,
        config,
        cand_cfg,
    } = ctx;

    match config.predictor {
        PredictorStrategy::Disabled => (false, None),
        PredictorStrategy::FixedAvg2 => {
            if width <= 1 || height <= 1 {
                return (false, None);
            }
            let (size_bits, block_width, modes) =
                apply_fixed_avg2_predictor_in_place(pixels, width, height);
            let pred_sub = CompiledSubImage {
                width: block_width,
                data: modes,
                plan: BestStreamPlan::uniform(pack_argb(255, 0, 7, 0), false),
            };
            transforms.push(AppliedTransform::Predictor {
                size_bits,
                subimage: pred_sub,
            });
            (true, None)
        }
        PredictorStrategy::TiledFast | PredictorStrategy::TiledFull => {
            let hists = ChannelHistograms::from_argb(pixels, channels.is_color, channels.is_alpha);
            if !((width > 1 && height > 1) || pixels.len() >= 4) {
                return (false, Some(hists));
            }
            let orig_bits = hists.exact_bits(channels.is_color, channels.is_alpha);
            let fast_mode = config.predictor == PredictorStrategy::TiledFast;
            let pred = select_predictor_modes(
                ImageView::new(pixels, width, height),
                channels,
                fast_mode,
                config.exact,
            );
            let pred_sub = CompiledSubImage::compile(
                pred.modes,
                pred.block_width,
                PREDICTOR_SUBIMAGE_CACHE_BITS,
                config,
            );
            let pred_bits = pred
                .residual_hists
                .exact_bits(channels.is_color, channels.is_alpha);
            let pred_total_est = pred_bits + pred_sub.plan.exact_stream_bits + 6;

            let is_crunch = config.crunch == CrunchMode::MultiConfig;
            let try_no_pred = is_crunch
                && pred_total_est < orig_bits
                && (pred_total_est * 100 >= orig_bits * 92
                    || has_spatial_repetition(pixels, width));
            if try_no_pred {
                let (sg_greedy, sg_chain) =
                    select_greedy_stream_plan(pixels, width, true, cand_cfg);
                let competitive_vs_pred = sg_greedy.exact_stream_bits * 100 <= pred_total_est * 125;
                let competitive_vs_best = best_plan.as_ref().map_or(true, |b| {
                    sg_greedy.exact_stream_bits * 100 <= b.total_bits * 160
                });
                if competitive_vs_pred && competitive_vs_best {
                    let no_pred_plan = refine_stream_plan(
                        pixels, width, height, true, cand_cfg, sg_greedy, sg_chain,
                    );
                    consider_candidate_reusing_buf(
                        best_plan,
                        transforms.clone(),
                        width,
                        pixels,
                        no_pred_plan,
                    );
                }
            }

            if pred_total_est >= orig_bits {
                return (false, Some(hists));
            }
            if !config.exact && channels.is_alpha {
                smooth_transparent_for_predictor(
                    pixels,
                    width,
                    height,
                    pred.size_bits,
                    &pred_sub.data,
                );
            }
            apply_predictor_in_place(pixels, width, height, pred.size_bits, &pred_sub.data);
            let next_hists = if !config.exact && channels.is_alpha {
                ChannelHistograms::from_argb(pixels, channels.is_color, channels.is_alpha)
            } else {
                pred.residual_hists
            };
            transforms.push(AppliedTransform::Predictor {
                size_bits: pred.size_bits,
                subimage: pred_sub,
            });
            (true, Some(next_hists))
        }
    }
}

fn apply_spatial_cross_color_stage(
    pixels: &mut [u32],
    ctx: SpatialStageCtx,
    predictor_applied: bool,
    mut current_hists: Option<ChannelHistograms>,
    transforms: &mut Vec<AppliedTransform>,
    best_plan: &mut Option<TransformedFramePlan>,
) {
    let SpatialStageCtx {
        width,
        height,
        channels,
        config,
        cand_cfg,
    } = ctx;
    if !channels.is_color || !config.use_cross_color {
        return;
    }

    let hists = current_hists.get_or_insert_with(|| {
        ChannelHistograms::from_argb(pixels, channels.is_color, channels.is_alpha)
    });
    let Some(cc) = select_cross_color_multipliers(ImageView::new(pixels, width, height), hists)
    else {
        return;
    };

    if config.extra_crunch_candidates && predictor_applied {
        let no_cc_main = select_stream_plan_with_config(pixels, width, height, true, cand_cfg);
        consider_candidate_reusing_buf(best_plan, transforms.clone(), width, pixels, no_cc_main);
    }

    apply_cross_color_in_place(pixels, width, height, cc.size_bits, &cc.data);
    let cc_sub = CompiledSubImage::compile(
        cc.data,
        cc.block_width,
        CROSS_COLOR_SUBIMAGE_CACHE_BITS,
        config,
    );
    transforms.push(AppliedTransform::CrossColor {
        size_bits: cc.size_bits,
        subimage: cc_sub,
    });
}

/// Evaluates the VP8L transform pipelines according to `config` and returns the exact bit-minimum
/// `TransformedFramePlan`.
pub(crate) fn select_best_transform_plan(
    mut raw_argb: Vec<u32>,
    width: usize,
    height: usize,
    color: ColorType,
    config: EncodeConfig,
) -> TransformedFramePlan {
    debug_assert_eq!(width * height, raw_argb.len());
    let channels = ChannelFlags::from_color_type(color);

    // Zero RGB under A == 0 when `exact = false` so Uniform, Palette, Raw, and SubtractGreen-only
    // paths collapse fully transparent pixels; Predictor later smooths A == 0 RGB to predicted values.
    if !config.exact && channels.is_alpha {
        for p in &mut raw_argb {
            if argb_alpha(*p) == 0 {
                *p = 0;
            }
        }
    }

    if let Some(&first) = raw_argb.first() {
        if raw_argb.iter().all(|&p| p == first) {
            return TransformedFramePlan::from_parts(
                Vec::new(),
                width,
                FramePixels::Uniform,
                BestStreamPlan::uniform(first, true),
            );
        }
    }

    let is_crunch = config.crunch == CrunchMode::MultiConfig;
    let defer_dp_to_winner = is_crunch && config.dp_iterations > 0;
    let cand_cfg = if defer_dp_to_winner {
        let mut c = config;
        c.dp_iterations = 0;
        c
    } else {
        config
    };

    let mut best_plan =
        match select_palette_pipeline(&raw_argb, width, height, color, config, cand_cfg) {
            PaletteSelection::EarlyWinner(pal) => return pal,
            PaletteSelection::Candidate(pal) => Some(pal),
            PaletteSelection::None => None,
        };

    // Sequential in-place Spatial / Crunch cascade consuming `raw_argb` (<= 2 rasters peak).
    let mut spatial_pixels = raw_argb;
    let mut spatial_transforms = Vec::with_capacity(3);

    // SubtractGreen is the identity whenever every pixel has G == 0; skip it to save 3 header bits.
    let all_green_zero = spatial_pixels.iter().all(|&p| argb_green(p) == 0);
    if config.use_subtract_green && !all_green_zero {
        if is_crunch && channels.is_color {
            screen_raw_before_subtract_green(
                &spatial_pixels,
                width,
                height,
                config,
                cand_cfg,
                &mut best_plan,
            );
        }
        apply_subtract_green(&mut spatial_pixels);
        spatial_transforms.push(AppliedTransform::SubtractGreen);
    }

    let stage_ctx = SpatialStageCtx {
        width,
        height,
        channels,
        config,
        cand_cfg,
    };
    let (predictor_applied, current_hists) = apply_spatial_predictor_stage(
        &mut spatial_pixels,
        stage_ctx,
        &mut spatial_transforms,
        &mut best_plan,
    );
    apply_spatial_cross_color_stage(
        &mut spatial_pixels,
        stage_ctx,
        predictor_applied,
        current_hists,
        &mut spatial_transforms,
        &mut best_plan,
    );

    let (spatial_greedy, spatial_chain) =
        select_greedy_stream_plan(&spatial_pixels, width, true, cand_cfg);
    let (spatial_main, spatial_chain) = if defer_dp_to_winner {
        (
            apply_meta_huffman(
                &spatial_pixels,
                width,
                height,
                true,
                cand_cfg,
                spatial_greedy,
            ),
            spatial_chain,
        )
    } else {
        (
            refine_stream_plan(
                &spatial_pixels,
                width,
                height,
                true,
                cand_cfg,
                spatial_greedy,
                spatial_chain,
            ),
            None,
        )
    };
    let spatial_plan = TransformedFramePlan::from_parts(
        spatial_transforms,
        width,
        FramePixels::Raster(spatial_pixels),
        spatial_main,
    );

    let (mut winner, winner_chain) = match (best_plan, spatial_plan, spatial_chain) {
        (Some(prev), spatial, _) if prev.total_bits < spatial.total_bits => (prev, None),
        (_, spatial, chain) => (spatial, chain),
    };

    if defer_dp_to_winner {
        let refined = apply_optimal_dp(
            winner.pixels.as_slice(),
            winner.width,
            height,
            true,
            config,
            winner.main_plan,
            winner_chain,
        );
        winner = TransformedFramePlan::from_parts(
            winner.transforms,
            winner.width,
            winner.pixels,
            refined,
        );
    }

    winner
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
                plan.pixels.as_slice(),
                &plan.main_plan,
                plan.width,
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
        cfg_no_pred.predictor = PredictorStrategy::Disabled;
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

    #[test]
    fn switches_enforce_transform_omission_meta_off_and_recursive_cache_cap() {
        use std::num::NonZeroU8;

        use crate::lossless::encoder::stream_plan::EntropyCoding;

        let assert_recursive_cache_cap = |plan: &TransformedFramePlan, cap: u8| {
            assert!(
                plan.main_plan.cache_bits <= cap,
                "main stream cache_bits {} exceeded cap {cap}",
                plan.main_plan.cache_bits
            );
            if let EntropyCoding::Meta(ref meta) = plan.main_plan.coding {
                assert!(
                    meta.entropy_image_plan.cache_bits <= cap,
                    "entropy subimage cache_bits {} exceeded cap {cap}",
                    meta.entropy_image_plan.cache_bits
                );
            }
            for t in &plan.transforms {
                match t {
                    AppliedTransform::SubtractGreen => {}
                    AppliedTransform::Predictor { subimage, .. }
                    | AppliedTransform::CrossColor { subimage, .. }
                    | AppliedTransform::ColorIndexing { subimage } => {
                        assert!(
                            subimage.plan.cache_bits <= cap,
                            "transform subimage cache_bits {} exceeded cap {cap}",
                            subimage.plan.cache_bits
                        );
                    }
                }
            }
        };

        // 1. 57-pixel repeated La8 palette fixture: `max_color_cache_bits = None` must enforce 0
        // cache bits across the main stream AND palette/entropy subimages; `Some(2)` bounds to <= 2.
        let la_argb: Vec<u32> = (0..57usize)
            .map(|i| {
                let l = ((i % 19) * 13) as u8;
                let a = if i % 3 == 0 { 128 } else { 255 };
                pack_argb(a, l, l, l)
            })
            .collect();
        let mut p_no_cache = EncoderParams::default();
        p_no_cache.max_color_cache_bits = None;
        let plan_no_cache = select_best_transform_plan(
            la_argb.clone(),
            57,
            1,
            ColorType::La8,
            EncodeConfig::from_params(p_no_cache),
        );
        assert_recursive_cache_cap(&plan_no_cache, 0);

        let mut p_cap2 = EncoderParams::default();
        p_cap2.max_color_cache_bits = NonZeroU8::new(2);
        let plan_cap2 = select_best_transform_plan(
            la_argb,
            57,
            1,
            ColorType::La8,
            EncodeConfig::from_params(p_cap2),
        );
        assert_recursive_cache_cap(&plan_cap2, 2);

        // 2. Correlated 64x64 RGB fixture: disabling each transform / Meta-Huffman omits it cleanly.
        let mut state = 0x517c_c1b7_2722_0a95u64;
        let mut rgb_argb = Vec::with_capacity(64 * 64);
        for y in 0..64usize {
            for x in 0..64usize {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let dg = ((state & 0x1f) as i32) - 16;
                let g = ((x * 2 + y * 2) as i32 + dg).clamp(20, 235) as u8;
                let r = ((i32::from(g) * 3 / 2).clamp(0, 255)) as u8;
                let b = ((i32::from(g) / 3 + i32::from(r) / 4).clamp(0, 255)) as u8;
                rgb_argb.push(pack_argb(255, r, g, b));
            }
        }

        let mut p_no_sg = EncoderParams::default();
        p_no_sg.use_subtract_green_transform = false;
        let plan_no_sg = select_best_transform_plan(
            rgb_argb.clone(),
            64,
            64,
            ColorType::Rgb8,
            EncodeConfig::from_params(p_no_sg),
        );
        assert!(!plan_no_sg
            .transforms
            .iter()
            .any(|t| matches!(t, AppliedTransform::SubtractGreen)));

        let mut p_no_cc = EncoderParams::default();
        p_no_cc.use_color_transform = false;
        let plan_no_cc = select_best_transform_plan(
            rgb_argb.clone(),
            64,
            64,
            ColorType::Rgb8,
            EncodeConfig::from_params(p_no_cc),
        );
        assert!(!plan_no_cc
            .transforms
            .iter()
            .any(|t| matches!(t, AppliedTransform::CrossColor { .. })));

        let mut p_no_meta = EncoderParams::default();
        p_no_meta.use_meta_huffman = false;
        let plan_no_meta = select_best_transform_plan(
            rgb_argb,
            64,
            64,
            ColorType::Rgb8,
            EncodeConfig::from_params(p_no_meta),
        );
        assert!(matches!(
            plan_no_meta.main_plan.coding,
            EntropyCoding::Single(_)
        ));

        // 3. 8-color sprite: disabling Color Indexing omits ColorIndexing transform.
        let sprite_argb: Vec<u32> = (0..64 * 64)
            .map(|i| pack_argb(255, ((i % 8) * 32) as u8, ((i / 64 % 8) * 32) as u8, 100))
            .collect();
        let mut p_no_pal = EncoderParams::default();
        p_no_pal.use_color_indexing_transform = false;
        let plan_no_pal = select_best_transform_plan(
            sprite_argb,
            64,
            64,
            ColorType::Rgb8,
            EncodeConfig::from_params(p_no_pal),
        );
        assert!(!plan_no_pal
            .transforms
            .iter()
            .any(|t| matches!(t, AppliedTransform::ColorIndexing { .. })));
    }

    #[test]
    fn spatial_repetition_detects_solid_rows_without_width_stride_aliasing() {
        // 64x1025 solid rows where every row `y` has a distinct color: col 0 differs from both
        // top (`idx - 64`) and previous row's last pixel (`idx - 1`), while every interior pixel
        // (`x >= 1`) matches its left neighbor (`idx - 1`).
        let width = 64usize;
        let height = 1025usize;
        let mut argb = Vec::with_capacity(width * height);
        for y in 0..height {
            let color = pack_argb(
                255,
                (y & 0xff) as u8,
                ((y >> 8) & 0xff) as u8,
                ((y * 17) & 0xff) as u8,
            );
            argb.extend(std::iter::repeat(color).take(width));
        }
        assert!(
            has_spatial_repetition(&argb, width),
            "stratified interior sampling must detect horizontal runs on 64x1025 solid rows"
        );
    }
}
