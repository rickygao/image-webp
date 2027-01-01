//! VP8L transform pipeline: Subtract Green, Predictor, Cross-Color, and Color Indexing.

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
const L8_BITPACK_MAX_COLORS: usize = 16;

/// Active non-constant channels in the current working raster.
///
/// For `L8`/`La8`, `R == G == B` before Subtract Green so `has_chroma` starts `true` and only
/// becomes `false` after Subtract Green zeroes `R` and `B` (or on palette-indexed rasters).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct WorkingChannels {
    pub(super) has_chroma: bool,
    pub(super) has_alpha: bool,
}

impl WorkingChannels {
    pub(super) const fn from_ingress(color: ColorType) -> Self {
        Self {
            has_chroma: true,
            has_alpha: matches!(color, ColorType::La8 | ColorType::Rgba8),
        }
    }

    pub(super) const fn after_subtract_green(self, color: ColorType) -> Self {
        Self {
            has_chroma: matches!(color, ColorType::Rgb8 | ColorType::Rgba8),
            has_alpha: self.has_alpha,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct TileRect {
    pub(super) x_start: usize,
    pub(super) x_end: usize,
    pub(super) y_start: usize,
    pub(super) y_end: usize,
}

impl TileRect {
    pub(super) const fn is_empty(self) -> bool {
        self.x_start >= self.x_end || self.y_start >= self.y_end
    }
}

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

    pub(crate) fn rb_bits(&self) -> u64 {
        HuffmanCode::build(&self.channels[1]).total_bits(&self.channels[1])
            + HuffmanCode::build(&self.channels[2]).total_bits(&self.channels[2])
    }

    pub(crate) fn is_all_zero(&self, ch: usize) -> bool {
        self.channels[ch][1..].iter().all(|&c| c == 0)
    }
}

pub(crate) const fn subsample_size(size: usize, bits: u8) -> usize {
    (size + (1usize << bits) - 1) >> bits
}

pub(crate) const fn sub_pixels(a: u32, b: u32) -> u32 {
    let rb = ((a & 0x00ff_00ff) | 0x0100_0100).wrapping_sub(b & 0x00ff_00ff) & 0x00ff_00ff;
    let ag =
        (((a >> 8) & 0x00ff_00ff) | 0x0100_0100).wrapping_sub((b >> 8) & 0x00ff_00ff) & 0x00ff_00ff;
    rb | (ag << 8)
}

pub(crate) fn apply_subtract_green(argb: &mut [u32]) {
    for p in argb {
        let g = argb_green(*p);
        let r = argb_red(*p).wrapping_sub(g);
        let b = argb_blue(*p).wrapping_sub(g);
        *p = pack_argb(argb_alpha(*p), r, g, b);
    }
}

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

#[derive(Clone)]
pub(crate) enum AppliedTransform {
    SubtractGreen,
    Predictor {
        size_bits: u8,
        subimage: CompiledSubImage,
    },
    CrossColor {
        size_bits: u8,
        subimage: CompiledSubImage,
    },
    ColorIndexing {
        subimage: CompiledSubImage,
    },
}

impl AppliedTransform {
    pub(crate) fn exact_bits(&self) -> u64 {
        match self {
            Self::SubtractGreen => 3,
            Self::Predictor { subimage, .. } => 6 + subimage.plan.exact_stream_bits,
            Self::CrossColor { subimage, .. } => 6 + subimage.plan.exact_stream_bits,
            Self::ColorIndexing { subimage } => 11 + subimage.plan.exact_stream_bits,
        }
    }

    fn write(&self, w: &mut BitWriter<'_>) {
        w.write_bit(true);
        match self {
            Self::Predictor {
                size_bits,
                subimage,
            } => {
                w.write_bits(0b00, 2);
                w.write_bits(u64::from(*size_bits - 2), 3);
                write_image_stream_plan(w, &subimage.data, &subimage.plan, subimage.width, false);
            }
            Self::CrossColor {
                size_bits,
                subimage,
            } => {
                w.write_bits(0b01, 2);
                w.write_bits(u64::from(*size_bits - 2), 3);
                write_image_stream_plan(w, &subimage.data, &subimage.plan, subimage.width, false);
            }
            Self::SubtractGreen => w.write_bits(0b10, 2),
            Self::ColorIndexing { subimage } => {
                w.write_bits(0b11, 2);
                w.write_bits((subimage.data.len() - 1) as u64, 8);
                write_image_stream_plan(w, &subimage.data, &subimage.plan, subimage.width, false);
            }
        }
    }
}

/// Writes the complete VP8L transform list followed by the terminating `0` bit.
pub(crate) fn write_transforms(w: &mut BitWriter<'_>, transforms: &[AppliedTransform]) {
    for transform in transforms {
        transform.write(w);
    }
    w.write_bit(false); // transforms done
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

fn exact_frame_bits(transforms: &[AppliedTransform], main_plan: &BestStreamPlan) -> u64 {
    let transform_bits: u64 = transforms.iter().map(AppliedTransform::exact_bits).sum();
    transform_bits + 1 + main_plan.exact_stream_bits
}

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
            incumbent.pixels.clear();
            incumbent.pixels.extend_from_slice(pixels);
            incumbent.main_plan = main_plan;
            incumbent.total_bits = bits;
        }
        None => {
            *best = Some(TransformedFramePlan {
                transforms,
                width,
                pixels: pixels.to_vec(),
                main_plan,
                total_bits: bits,
            });
        }
        Some(_) => {}
    }
}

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
        let channels = WorkingChannels {
            has_chroma: false,
            has_alpha: false,
        };
        let orig_bits =
            ChannelHistograms::from_argb(&pal.pixels, false, false).exact_bits(false, false);
        let pred = select_predictor_modes(
            ImageView::new(&pal.pixels, pal_width, height),
            channels,
            fast_pred,
            false,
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
                    TransformedFramePlan::from_parts(transforms, pal_width, pal.pixels, pred_main),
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
        TransformedFramePlan::from_parts(transforms, pal_width, pal.pixels, main_plan),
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
                pixels: restored.pixels,
                main_plan: delta_main,
                total_bits: delta_bits,
            };
        }
    }

    if config.palette_early_exit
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

struct FusedSpatialHists {
    orig: ChannelHistograms,
    sg_r: [u32; 256],
    sg_b: [u32; 256],
}

/// Computes original and post-SubtractGreen channel histograms in a single raster pass so Raw
/// screening and the Predictor stage reuse them without rescanning.
fn scan_fused_spatial_hists(
    pixels: &[u32],
    has_alpha: bool,
    record_orig_rb: bool,
    record_sg_rb: bool,
) -> FusedSpatialHists {
    let mut orig = ChannelHistograms::default();
    let mut sg_r = [0u32; 256];
    let mut sg_b = [0u32; 256];
    for &p in pixels {
        let g = argb_green(p);
        orig.channels[0][usize::from(g)] += 1;
        if record_orig_rb || record_sg_rb {
            let r = argb_red(p);
            let b = argb_blue(p);
            if record_orig_rb {
                orig.channels[1][usize::from(r)] += 1;
                orig.channels[2][usize::from(b)] += 1;
            }
            if record_sg_rb {
                sg_r[usize::from(r.wrapping_sub(g))] += 1;
                sg_b[usize::from(b.wrapping_sub(g))] += 1;
            }
        }
        if has_alpha {
            orig.channels[3][usize::from(argb_alpha(p))] += 1;
        }
    }
    FusedSpatialHists { orig, sg_r, sg_b }
}

#[derive(Copy, Clone)]
struct SpatialStageCtx {
    width: usize,
    height: usize,
    is_rgb_ingress: bool,
    channels: WorkingChannels,
    config: EncodeConfig,
    cand_cfg: EncodeConfig,
}

fn apply_spatial_predictor_stage(
    pixels: &mut [u32],
    ctx: SpatialStageCtx,
    initial_hists: Option<ChannelHistograms>,
    transforms: &mut Vec<AppliedTransform>,
    best_plan: &mut Option<TransformedFramePlan>,
) -> (bool, Option<ChannelHistograms>) {
    let SpatialStageCtx {
        width,
        height,
        channels,
        config,
        cand_cfg,
        ..
    } = ctx;

    match config.predictor {
        PredictorStrategy::Disabled => (false, initial_hists),
        PredictorStrategy::FixedAvg2 => {
            if width <= 1 || height <= 1 {
                return (false, initial_hists);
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
            let hists = initial_hists.unwrap_or_else(|| {
                ChannelHistograms::from_argb(pixels, channels.has_chroma, channels.has_alpha)
            });
            if !((width > 1 && height > 1) || pixels.len() >= 4) {
                return (false, Some(hists));
            }
            let orig_bits = hists.exact_bits(channels.has_chroma, channels.has_alpha);
            let fast_mode = config.predictor == PredictorStrategy::TiledFast;
            let smooth_transparent =
                !config.exact && channels.has_alpha && hists.channels[3][0] > 0;
            let pred = select_predictor_modes(
                ImageView::new(pixels, width, height),
                channels,
                fast_mode,
                smooth_transparent,
            );
            let pred_sub = CompiledSubImage::compile(
                pred.modes,
                pred.block_width,
                PREDICTOR_SUBIMAGE_CACHE_BITS,
                config,
            );
            let pred_bits = pred
                .residual_hists
                .exact_bits(channels.has_chroma, channels.has_alpha);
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
            if smooth_transparent {
                smooth_transparent_for_predictor(
                    pixels,
                    width,
                    height,
                    pred.size_bits,
                    &pred_sub.data,
                );
            }
            apply_predictor_in_place(pixels, width, height, pred.size_bits, &pred_sub.data);
            transforms.push(AppliedTransform::Predictor {
                size_bits: pred.size_bits,
                subimage: pred_sub,
            });
            (true, Some(pred.residual_hists))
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
        is_rgb_ingress,
        channels,
        config,
        cand_cfg,
    } = ctx;
    if !channels.has_chroma || !config.use_cross_color {
        return;
    }

    // For L8/La8 when SubtractGreen was disabled, `R == G == B` holds identically at every pixel
    // (including after Predictor). Retain the no-Cross-Color candidate so RLE-heavy grayscale
    // frames never regress, and apply the exact analytical `(g2r=32, g2b=32, r2b=0)` transform
    // directly with a single uniform `size_bits = 9` subimage.
    if !is_rgb_ingress {
        let no_cc_main = select_stream_plan_with_config(pixels, width, height, true, cand_cfg);
        consider_candidate_reusing_buf(best_plan, transforms.clone(), width, pixels, no_cc_main);

        const SIZE_BITS: u8 = 9;
        let block_width = subsample_size(width, SIZE_BITS);
        let block_height = subsample_size(height, SIZE_BITS);
        let m_pixel = pack_argb(255, 0, 32, 32);
        let data = vec![m_pixel; block_width * block_height];
        apply_cross_color_in_place(pixels, width, height, SIZE_BITS, &data);
        let cc_sub = CompiledSubImage {
            width: block_width,
            data,
            plan: BestStreamPlan::uniform(m_pixel, false),
        };
        transforms.push(AppliedTransform::CrossColor {
            size_bits: SIZE_BITS,
            subimage: cc_sub,
        });
        return;
    }

    let hists = current_hists.get_or_insert_with(|| {
        ChannelHistograms::from_argb(pixels, channels.has_chroma, channels.has_alpha)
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
    let mut channels = WorkingChannels::from_ingress(color);

    // Zero RGB under A == 0 when `exact = false` so Palette, Raw, and SubtractGreen-only paths
    // collapse fully transparent pixels; Predictor later smooths A == 0 RGB to predicted values.
    if !config.exact && channels.has_alpha {
        for p in &mut raw_argb {
            if argb_alpha(*p) == 0 {
                *p = 0;
            }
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

    let mut spatial_pixels = raw_argb;
    let mut spatial_transforms = Vec::with_capacity(3);

    let is_rgb_ingress = matches!(color, ColorType::Rgb8 | ColorType::Rgba8);
    let screen_raw = config.use_subtract_green && is_crunch && is_rgb_ingress;
    let need_spatial_hists = screen_raw
        || matches!(
            config.predictor,
            PredictorStrategy::TiledFast | PredictorStrategy::TiledFull
        )
        || config.use_cross_color;

    let initial_hists = if need_spatial_hists {
        let record_orig_rb = screen_raw || !config.use_subtract_green;
        let record_sg_rb = config.use_subtract_green && is_rgb_ingress;
        let mut scan = scan_fused_spatial_hists(
            &spatial_pixels,
            channels.has_alpha,
            record_orig_rb,
            record_sg_rb,
        );
        let all_green_zero = scan.orig.is_all_zero(0);

        if config.use_subtract_green && !all_green_zero {
            if screen_raw {
                let raw_rb = scan.orig.rb_bits();
                let sg_rb = HuffmanCode::build(&scan.sg_r).total_bits(&scan.sg_r)
                    + HuffmanCode::build(&scan.sg_b).total_bits(&scan.sg_b);
                // SubtractGreen costs 3 header bits, so Raw wins whenever raw_rb < sg_rb + 3.
                if raw_rb < sg_rb + 3 || (config.extra_crunch_candidates && raw_rb <= sg_rb + 128) {
                    let raw_plan = select_stream_plan_with_config(
                        &spatial_pixels,
                        width,
                        height,
                        true,
                        cand_cfg,
                    );
                    consider_candidate_reusing_buf(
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
            channels = channels.after_subtract_green(color);
            if is_rgb_ingress {
                scan.orig.channels[1] = scan.sg_r;
                scan.orig.channels[2] = scan.sg_b;
            }
        } else if !is_rgb_ingress && all_green_zero {
            // For L8/La8, G == 0 everywhere implies R == B == 0 everywhere as well.
            channels.has_chroma = false;
        } else if !record_orig_rb && record_sg_rb {
            // When G == 0 everywhere, `r - 0 == r` and `b - 0 == b`, so `sg_r`/`sg_b` already
            // hold the exact original R/B histograms.
            scan.orig.channels[1] = scan.sg_r;
            scan.orig.channels[2] = scan.sg_b;
        }
        Some(scan.orig)
    } else {
        // SubtractGreen is the identity whenever every pixel has G == 0; skip it to save 3 bits.
        let all_green_zero = spatial_pixels.iter().all(|&p| argb_green(p) == 0);
        if config.use_subtract_green && !all_green_zero {
            apply_subtract_green(&mut spatial_pixels);
            spatial_transforms.push(AppliedTransform::SubtractGreen);
            channels = channels.after_subtract_green(color);
        } else if !is_rgb_ingress && all_green_zero {
            channels.has_chroma = false;
        }
        None
    };

    let stage_ctx = SpatialStageCtx {
        width,
        height,
        is_rgb_ingress,
        channels,
        config,
        cand_cfg,
    };
    let (predictor_applied, current_hists) = apply_spatial_predictor_stage(
        &mut spatial_pixels,
        stage_ctx,
        initial_hists,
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
    let spatial_plan =
        TransformedFramePlan::from_parts(spatial_transforms, width, spatial_pixels, spatial_main);

    let (mut winner, winner_chain) = match (best_plan, spatial_plan, spatial_chain) {
        (Some(prev), spatial, _) if prev.total_bits < spatial.total_bits => (prev, None),
        (_, spatial, chain) => (spatial, chain),
    };

    if defer_dp_to_winner {
        let refined = apply_optimal_dp(
            &winner.pixels,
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
        let mut w = BitWriter::new(&mut body, 0);
        write_transforms(&mut w, &plan.transforms);
        write_image_stream_plan(&mut w, &plan.pixels, &plan.main_plan, plan.width, true);
        w.finish();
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

        // 1. 256x256 multi-regime RGB image with distinct per-tile Cross-Color slopes and spatial
        // regimes: uncapped encoding must activate both Meta-Huffman and a subimage color cache
        // (`> 2` bits), proving `max_color_cache_bits = None` and `Some(2)` genuinely clamp
        // recursive subimages rather than passing vacuously.
        let slopes: [(i32, i32, i32); 6] = [
            (24, 16, -16),
            (-24, 24, 16),
            (32, -16, 24),
            (-16, -24, 32),
            (16, 32, -24),
            (-32, 16, -16),
        ];
        let mut comp_argb = vec![0u32; 256 * 256];
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for ty in 0..8usize {
            for tx in 0..8usize {
                // Non-periodic permutation across the 8x8 tile grid (64 tiles) so the Cross-Color
                // subimage favors Color Cache over 2D copies while repeating the 6 (r2b,g2b,g2r)
                // triples.
                let slope_idx = ((tx * 5 + ty * 3 + (tx ^ ty) * 7) % slopes.len()) as usize;
                let (g2r, g2b, r2b) = slopes[slope_idx];
                for dy in 0..32usize {
                    for dx in 0..32usize {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        let g = ((rng & 0x3f) as i32) - 32;
                        let r = (g * g2r) >> 5;
                        let b = ((g * g2b) >> 5) + ((r * r2b) >> 5);
                        let x = tx * 32 + dx;
                        let y = ty * 32 + dy;
                        comp_argb[y * 256 + x] =
                            pack_argb(255, (r & 0xff) as u8, (g & 0xff) as u8, (b & 0xff) as u8);
                    }
                }
            }
        }
        let mut p_uncapped = EncoderParams::default();
        p_uncapped.use_predictor_transform = false;
        p_uncapped.use_subtract_green_transform = false;
        p_uncapped.use_color_indexing_transform = false;
        let plan_uncapped = select_best_transform_plan(
            comp_argb.clone(),
            256,
            256,
            ColorType::Rgb8,
            EncodeConfig::from_params(p_uncapped.clone()),
        );
        assert!(
            matches!(plan_uncapped.main_plan.coding, EntropyCoding::Meta(_)),
            "uncapped fixture must trigger Meta-Huffman"
        );
        let uncapped_sub_cache = plan_uncapped
            .transforms
            .iter()
            .filter_map(|t| match t {
                AppliedTransform::CrossColor { subimage, .. } => Some(subimage.plan.cache_bits),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        assert!(
            uncapped_sub_cache > 2,
            "uncapped Cross-Color subimage must choose cache_bits > 2 so Some(2) and None caps are non-vacuous, got {uncapped_sub_cache}"
        );

        let mut p_no_cache = p_uncapped.clone();
        p_no_cache.max_color_cache_bits = None;
        let plan_no_cache = select_best_transform_plan(
            comp_argb.clone(),
            256,
            256,
            ColorType::Rgb8,
            EncodeConfig::from_params(p_no_cache),
        );
        assert_recursive_cache_cap(&plan_no_cache, 0);

        let mut p_cap2 = p_uncapped;
        p_cap2.max_color_cache_bits = NonZeroU8::new(2);
        let plan_cap2 = select_best_transform_plan(
            comp_argb,
            256,
            256,
            ColorType::Rgb8,
            EncodeConfig::from_params(p_cap2),
        );
        assert_recursive_cache_cap(&plan_cap2, 2);

        // 1b. Positive control for Meta-Huffman entropy subimage color cache (`> 256` groups so
        // `R = id >> 8` varies alongside `G = id & 0xff`, with 744 trailing tiles cycling across
        // 12 distinct `(R, G)` IDs so the uncapped entropy subimage itself picks `cache_bits > 2`
        // while Meta-Huffman remains active under `Some(2)` and `None`).
        let ew = 256usize;
        let eh = 256usize;
        let bw = ew / 8; // 32
        let bh = eh / 8; // 32 -> 1024 tiles
        let mut ent_argb = vec![0u32; ew * eh];
        let reused_ids: [usize; 12] = [0, 17, 34, 51, 68, 85, 256, 259, 262, 265, 268, 271];
        let mut ent_rng = 0x517c_c1b7_2722_0a95u64;
        for ty in 0..bh {
            for tx in 0..bw {
                let tile_idx = ty * bw + tx;
                let group_seed = if tile_idx < 280 {
                    tile_idx
                } else {
                    ent_rng ^= ent_rng << 13;
                    ent_rng ^= ent_rng >> 7;
                    ent_rng ^= ent_rng << 17;
                    reused_ids[(ent_rng as usize) % reused_ids.len()]
                };
                let hi = group_seed >> 8;
                let r0 = ((group_seed * 37 + hi * 13 + 11) & 0xff) as u8;
                let g0 = ((group_seed * 73 + hi * 29 + 17) & 0xff) as u8;
                let b0 = ((group_seed * 113 + hi * 53 + 23) & 0xff) as u8;
                let r1 = r0.wrapping_add(127);
                let g1 = g0.wrapping_add(97);
                let b1 = b0.wrapping_add(61);
                let mut lcg = (tile_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55aa_1234;
                for dy in 0..8usize {
                    for dx in 0..8usize {
                        lcg ^= lcg << 13;
                        lcg ^= lcg >> 7;
                        lcg ^= lcg << 17;
                        let (r, g, b) = if lcg & 1 == 0 {
                            (r0, g0, b0)
                        } else {
                            (r1, g1, b1)
                        };
                        ent_argb[(ty * 8 + dy) * ew + (tx * 8 + dx)] = pack_argb(255, r, g, b);
                    }
                }
            }
        }
        let make_ent_cfg = |cap: Option<NonZeroU8>| {
            let mut p = EncoderParams::default();
            p.use_predictor_transform = false;
            p.use_subtract_green_transform = false;
            p.use_color_transform = false;
            p.use_color_indexing_transform = false;
            p.max_color_cache_bits = cap;
            let mut c = EncodeConfig::from_params(p);
            c.meta_huffman_bits = Some(3);
            c.meta_huffman_max_tiles = 1024;
            c.lz77_chain_depth = 0;
            c
        };
        let ent_uncapped = select_best_transform_plan(
            ent_argb.clone(),
            ew,
            eh,
            ColorType::Rgb8,
            make_ent_cfg(NonZeroU8::new(11)),
        );
        match ent_uncapped.main_plan.coding {
            EntropyCoding::Meta(ref meta) => {
                assert!(
                    meta.entropy_image_plan.cache_bits > 2,
                    "uncapped entropy subimage must choose cache_bits > 2, got {}",
                    meta.entropy_image_plan.cache_bits
                );
            }
            EntropyCoding::Single(_) => panic!("uncapped >256-group fixture must use Meta-Huffman"),
        }
        for (cap, limit) in [(NonZeroU8::new(2), 2u8), (None, 0u8)] {
            let capped = select_best_transform_plan(
                ent_argb.clone(),
                ew,
                eh,
                ColorType::Rgb8,
                make_ent_cfg(cap),
            );
            assert!(
                matches!(capped.main_plan.coding, EntropyCoding::Meta(_)),
                "Meta-Huffman must remain active under cache cap {cap:?}"
            );
            assert_recursive_cache_cap(&capped, limit);
        }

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
    fn exact_false_alternating_transparent_ramp_accepts_predictor_and_preserves_visible_pixels() {
        let width = 64usize;
        let height = 64usize;
        // Odd columns are transparent with RGB=0 while even columns follow a smooth non-repeating
        // visible ramp (with slight jitter so > 256 unique colors bypass Color Indexing).
        // Without causal transparent smoothing during Predictor scoring, predicting visible pixels
        // from unsmoothed RGB=0 transparent neighbors makes Predictor look worse than raw residuals.
        let mut rgba = Vec::with_capacity(width * height * 4);
        let mut argb = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let (r, g, b, a) = if x % 2 == 1 {
                    (0u8, 0u8, 0u8, 0u8)
                } else {
                    let r = ((x * 3 + y * 2) & 0xff) as u8;
                    let g = ((x * 2 + y * 3 + 40) & 0xff) as u8;
                    let b = ((255 - x * 2 + y) & 0xff) as u8;
                    (r, g, b, 255u8)
                };
                rgba.extend_from_slice(&[r, g, b, a]);
                argb.push(pack_argb(a, r, g, b));
            }
        }

        let mut cfg_nx = EncodeConfig::balanced();
        cfg_nx.exact = false;
        let plan_nx = select_best_transform_plan(argb, width, height, ColorType::Rgba8, cfg_nx);
        assert!(
            plan_nx
                .transforms
                .iter()
                .any(|t| matches!(t, AppliedTransform::Predictor { .. })),
            "expected causal transparent smoothing to accept Predictor on alternating ramp"
        );

        let mut out_ex = Vec::new();
        WebPEncoder::new(&mut out_ex)
            .encode(&rgba, width as u32, height as u32, ColorType::Rgba8)
            .unwrap();
        let mut out_nx = Vec::new();
        let mut params_nx = EncoderParams::default();
        params_nx.exact = false;
        let mut enc_nx = WebPEncoder::new(&mut out_nx);
        enc_nx.set_params(params_nx);
        enc_nx
            .encode(&rgba, width as u32, height as u32, ColorType::Rgba8)
            .unwrap();
        assert!(
            out_nx.len() < out_ex.len(),
            "expected exact=false ({} B) < exact=true ({} B)",
            out_nx.len(),
            out_ex.len()
        );

        let mut dec = WebPDecoder::new(Cursor::new(&out_nx)).unwrap();
        let mut ours = vec![0u8; rgba.len()];
        dec.read_image(&mut ours).unwrap();
        let lw = webp::Decoder::new(&out_nx).decode().unwrap();
        assert_eq!(ours.as_slice(), &*lw);
        for (got, exp) in ours.chunks_exact(4).zip(rgba.chunks_exact(4)) {
            assert_eq!(got[3], exp[3]);
            if exp[3] > 0 {
                assert_eq!(got, exp);
            }
        }
    }

    #[test]
    fn l8_without_subtract_green_activates_cross_color_and_roundtrips() {
        let width = 64usize;
        let height = 64usize;
        let mut state = 0x517c_c1b7_2722_0a95u64;
        let mut l8 = Vec::with_capacity(width * height);
        let mut argb = Vec::with_capacity(width * height);
        let mut expected_rgb = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let l = (((x * 3 + y * 2) as u64 + (state & 0x1f)) & 0xff) as u8;
                l8.push(l);
                argb.push(pack_argb(255, l, l, l));
                expected_rgb.extend_from_slice(&[l, l, l]);
            }
        }

        let mut params = EncoderParams::default();
        params.use_subtract_green_transform = false;
        params.use_color_indexing_transform = false;
        let plan = select_best_transform_plan(
            argb,
            width,
            height,
            ColorType::L8,
            EncodeConfig::from_params(params.clone()),
        );
        assert!(!plan
            .transforms
            .iter()
            .any(|t| matches!(t, AppliedTransform::SubtractGreen)));
        assert!(
            plan.transforms
                .iter()
                .any(|t| matches!(t, AppliedTransform::CrossColor { .. })),
            "expected L8 without SubtractGreen to activate Cross-Color for R=G=B decorrelation"
        );

        let mut out = Vec::new();
        let mut enc = WebPEncoder::new(&mut out);
        enc.set_params(params);
        enc.encode(&l8, width as u32, height as u32, ColorType::L8)
            .unwrap();
        assert_dual_decode(&out, width as u32, height as u32, &expected_rgb, false);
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
