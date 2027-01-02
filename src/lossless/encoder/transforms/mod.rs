//! VP8L transform pipeline: Color Indexing, Subtract Green, and tiled 14-mode Predictor.

use crate::ColorType;

use super::bit_writer::BitWriter;
use super::config::EncodeConfig;
use super::huffman::HuffmanCode;
use super::pixel::{argb_alpha, argb_blue, argb_green, argb_red, pack_argb};
use super::stream_plan::{
    select_stream_plan_with_config, select_subimage_stream_plan, LeafStreamPlan, MainStreamPlan,
    SerializedBits,
};
use super::{write_leaf_stream_plan, ImageView};

pub(crate) mod color;
pub(crate) mod palette;
pub(crate) mod predictor;

use color::{apply_cross_color_in_place, select_cross_color_multipliers};
use palette::{
    extract_unique_colors, materialize_color_indexing, order_palette_color_delta, MAX_PALETTE_SIZE,
};
use predictor::{
    apply_predictor_in_place, choose_predictor_size_bits, select_predictor_modes,
    select_predictor_modes_with_size_bits, undo_predictor_in_place,
};

const PREDICTOR_SUBIMAGE_CACHE_BITS: u8 = 0;
const CROSS_COLOR_SUBIMAGE_CACHE_BITS: u8 = 6;
const PALETTE_SUBIMAGE_CACHE_BITS: u8 = 4;

/// Maximum unique colors considered for bit-packed Color Indexing on `ColorType::L8` (`pack_bits > 0`).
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

/// Approximate per-channel literal-only histogram cost used strictly for fast transform screening.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct ScreeningCost(pub(crate) u64);

/// Retained per-channel byte histograms (`[G, R, B, A]`) for literal profitability screening.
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
    pub(crate) fn add_pixel(&mut self, pixel: u32, has_chroma: bool, has_alpha: bool) {
        self.channels[0][usize::from(argb_green(pixel))] += 1;
        if has_chroma {
            self.channels[1][usize::from(argb_red(pixel))] += 1;
            self.channels[2][usize::from(argb_blue(pixel))] += 1;
        }
        if has_alpha {
            self.channels[3][usize::from(argb_alpha(pixel))] += 1;
        }
    }

    pub(crate) fn from_argb(argb: &[u32], has_chroma: bool, has_alpha: bool) -> Self {
        let mut hists = Self::default();
        for &p in argb {
            hists.add_pixel(p, has_chroma, has_alpha);
        }
        hists
    }

    pub(crate) fn screening_cost(&self, has_chroma: bool, has_alpha: bool) -> ScreeningCost {
        let mut total = HuffmanCode::build(&self.channels[0]).total_bits(&self.channels[0]);
        if has_chroma {
            total += self.rb_screening_cost().0;
        }
        if has_alpha {
            total += HuffmanCode::build(&self.channels[3]).total_bits(&self.channels[3]);
        }
        ScreeningCost(total)
    }

    pub(crate) fn rb_screening_cost(&self) -> ScreeningCost {
        ScreeningCost(
            HuffmanCode::build(&self.channels[1]).total_bits(&self.channels[1])
                + HuffmanCode::build(&self.channels[2]).total_bits(&self.channels[2]),
        )
    }

    pub(crate) fn is_all_zero(&self, ch: usize) -> bool {
        self.channels[ch][1..].iter().all(|&c| c == 0)
    }
}

/// Computes `ceil(size / 2^bits)` matching RFC 9649 sub-image dimension rules.
pub(crate) const fn subsample_size(size: usize, bits: u8) -> usize {
    (size + (1usize << bits) - 1) >> bits
}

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
    pub(crate) plan: LeafStreamPlan,
}

impl CompiledSubImage {
    pub(super) fn compile(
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
    /// Predictor transform (type 0; `size_bits in 2..=9`, mode in Green channel).
    Predictor {
        size_bits: u8,
        subimage: CompiledSubImage,
    },
    /// Cross-Color transform (type 1; `size_bits in 2..=9`, `(R=r2b, G=g2b, B=g2r)`).
    CrossColor {
        size_bits: u8,
        subimage: CompiledSubImage,
    },
    /// Color Indexing transform (type 3; `1..=256` delta-encoded palette entries).
    ColorIndexing { subimage: CompiledSubImage },
}

impl AppliedTransform {
    pub(crate) fn exact_bits(&self) -> SerializedBits {
        SerializedBits(match self {
            Self::SubtractGreen => 3,
            Self::Predictor { subimage, .. } => 6 + subimage.plan.exact_bits.0,
            Self::CrossColor { subimage, .. } => 6 + subimage.plan.exact_bits.0,
            Self::ColorIndexing { subimage } => 11 + subimage.plan.exact_bits.0,
        })
    }

    fn write(&self, w: &mut BitWriter<'_>) {
        let start = w.bits_written();
        w.write_bit(true);
        match self {
            Self::Predictor {
                size_bits,
                subimage,
            } => {
                w.write_bits(0b00, 2);
                w.write_bits(u64::from(*size_bits - 2), 3);
                write_leaf_stream_plan(w, &subimage.data, &subimage.plan, subimage.width);
            }
            Self::CrossColor {
                size_bits,
                subimage,
            } => {
                w.write_bits(0b01, 2);
                w.write_bits(u64::from(*size_bits - 2), 3);
                write_leaf_stream_plan(w, &subimage.data, &subimage.plan, subimage.width);
            }
            Self::SubtractGreen => w.write_bits(0b10, 2),
            Self::ColorIndexing { subimage } => {
                w.write_bits(0b11, 2);
                w.write_bits((subimage.data.len() - 1) as u64, 8);
                write_leaf_stream_plan(w, &subimage.data, &subimage.plan, subimage.width);
            }
        }
        debug_assert_eq!(w.bits_written() - start, self.exact_bits().0);
    }
}

/// Writes the complete VP8L transform list followed by the terminating `0` bit.
pub(crate) fn write_transforms(w: &mut BitWriter<'_>, transforms: &[AppliedTransform]) {
    for transform in transforms {
        transform.write(w);
    }
    w.write_bit(false);
}

/// Complete compiled VP8L frame plan (transforms + transformed main ARGB pixels + stream plan).
pub(crate) struct TransformedFramePlan {
    pub(crate) transforms: Vec<AppliedTransform>,
    pub(crate) width: usize,
    pub(crate) pixels: Vec<u32>,
    pub(crate) main_plan: MainStreamPlan,
    pub(crate) total_bits: SerializedBits,
}

impl TransformedFramePlan {
    fn from_parts(
        transforms: Vec<AppliedTransform>,
        width: usize,
        pixels: Vec<u32>,
        main_plan: MainStreamPlan,
    ) -> Self {
        let transform_bits: u64 = transforms.iter().map(|t| t.exact_bits().0).sum();
        let total_bits = SerializedBits(transform_bits + 1 + main_plan.exact_bits.0);
        Self {
            transforms,
            width,
            pixels,
            main_plan,
            total_bits,
        }
    }
}

/// Evaluates Color Indexing (plain, plus in-place unpacked 14-mode Predictor when eligible)
/// against the spatial Subtract Green + 14-mode tiled Predictor pipeline.
pub(crate) fn select_best_transform_plan(
    raw_argb: Vec<u32>,
    width: usize,
    height: usize,
    color: ColorType,
    config: EncodeConfig,
) -> TransformedFramePlan {
    let mut channels = WorkingChannels::from_ingress(color);
    let is_rgb_ingress = matches!(color, ColorType::Rgb8 | ColorType::Rgba8);

    let max_palette_colors = if color == ColorType::L8 {
        L8_BITPACK_MAX_COLORS
    } else {
        MAX_PALETTE_SIZE
    };
    let mut palette_plan: Option<TransformedFramePlan> = None;
    if let Some(entries) = extract_unique_colors(&raw_argb, max_palette_colors) {
        let palette = order_palette_color_delta(&entries);
        if let Some(mut pal) = materialize_color_indexing(&raw_argb, width, height, palette) {
            let pal_pack_bits = pal.pack_bits;
            let pal_width = pal.packed_width;
            let pal_len = pal.delta_palette.len();
            let pal_sub = CompiledSubImage::compile(
                pal.delta_palette,
                pal_len,
                PALETTE_SUBIMAGE_CACHE_BITS,
                config,
            );
            let main_plan = select_stream_plan_with_config(&pal.pixels, pal_width, height, config);
            let plain_bits =
                SerializedBits(pal_sub.plan.exact_bits.0 + 11 + 1 + main_plan.exact_bits.0);

            let mut pred_winner: Option<(AppliedTransform, MainStreamPlan)> = None;
            if pal_pack_bits == 0 && config.use_predictor && pal.pixels.len() >= 256 {
                let orig_cost = ChannelHistograms::from_argb(&pal.pixels, false, false)
                    .screening_cost(false, false);
                let pred = select_predictor_modes(
                    ImageView::new(&pal.pixels, pal_width, height),
                    WorkingChannels {
                        has_chroma: false,
                        has_alpha: false,
                    },
                    false,
                    false,
                );
                let pred_sub = CompiledSubImage::compile(
                    pred.modes,
                    pred.block_width,
                    PREDICTOR_SUBIMAGE_CACHE_BITS,
                    config,
                );
                let pred_cost = pred.residual_hists.screening_cost(false, false);
                if ScreeningCost(pred_cost.0 + pred_sub.plan.exact_bits.0 + 6) < orig_cost {
                    apply_predictor_in_place(
                        &mut pal.pixels,
                        pal_width,
                        height,
                        pred.size_bits,
                        &pred_sub.data,
                    );
                    let pred_main_plan =
                        select_stream_plan_with_config(&pal.pixels, pal_width, height, config);
                    let pred_total_bits = SerializedBits(
                        pal_sub.plan.exact_bits.0
                            + 11
                            + pred_sub.plan.exact_bits.0
                            + 6
                            + 1
                            + pred_main_plan.exact_bits.0,
                    );
                    if pred_total_bits < plain_bits {
                        pred_winner = Some((
                            AppliedTransform::Predictor {
                                size_bits: pred.size_bits,
                                subimage: pred_sub,
                            },
                            pred_main_plan,
                        ));
                    } else {
                        undo_predictor_in_place(
                            &mut pal.pixels,
                            pal_width,
                            height,
                            pred.size_bits,
                            &pred_sub.data,
                        );
                    }
                }
            }
            let candidate = match pred_winner {
                Some((pred_t, pred_main_plan)) => TransformedFramePlan::from_parts(
                    vec![
                        AppliedTransform::ColorIndexing { subimage: pal_sub },
                        pred_t,
                    ],
                    pal_width,
                    pal.pixels,
                    pred_main_plan,
                ),
                None => TransformedFramePlan::from_parts(
                    vec![AppliedTransform::ColorIndexing { subimage: pal_sub }],
                    pal_width,
                    pal.pixels,
                    main_plan,
                ),
            };
            palette_plan = Some(candidate);
        }
    }

    let mut work = raw_argb;
    let mut transforms = Vec::with_capacity(3);
    let mut current_hists = ChannelHistograms::default();
    let mut sg_r = [0u32; 256];
    let mut sg_b = [0u32; 256];
    for &p in &work {
        let g = argb_green(p);
        current_hists.channels[0][usize::from(g)] += 1;
        if is_rgb_ingress {
            let r = argb_red(p);
            let b = argb_blue(p);
            current_hists.channels[1][usize::from(r)] += 1;
            current_hists.channels[2][usize::from(b)] += 1;
            sg_r[usize::from(r.wrapping_sub(g))] += 1;
            sg_b[usize::from(b.wrapping_sub(g))] += 1;
        }
        if channels.has_alpha {
            current_hists.channels[3][usize::from(argb_alpha(p))] += 1;
        }
    }

    let all_green_zero = current_hists.is_all_zero(0);
    if !all_green_zero {
        if is_rgb_ingress {
            let sg_rb = HuffmanCode::build(&sg_r).total_bits(&sg_r)
                + HuffmanCode::build(&sg_b).total_bits(&sg_b);
            if sg_rb + 3 < current_hists.rb_screening_cost().0 {
                apply_subtract_green(&mut work);
                transforms.push(AppliedTransform::SubtractGreen);
                channels = channels.after_subtract_green(color);
                current_hists.channels[1] = sg_r;
                current_hists.channels[2] = sg_b;
            }
        } else {
            apply_subtract_green(&mut work);
            transforms.push(AppliedTransform::SubtractGreen);
            channels = channels.after_subtract_green(color);
        }
    } else if !is_rgb_ingress {
        channels.has_chroma = false;
    }

    if config.use_predictor && work.len() >= 16 {
        let orig_cost = current_hists.screening_cost(channels.has_chroma, channels.has_alpha);
        let view = ImageView::new(&work, width, height);
        let eval_size_bits =
            |bits: u8| -> (u8, ChannelHistograms, CompiledSubImage, ScreeningCost) {
                let pred =
                    select_predictor_modes_with_size_bits(view, channels, bits, false, false);
                let pred_sub = CompiledSubImage::compile(
                    pred.modes,
                    pred.block_width,
                    PREDICTOR_SUBIMAGE_CACHE_BITS,
                    config,
                );
                let pred_cost = pred
                    .residual_hists
                    .screening_cost(channels.has_chroma, channels.has_alpha);
                let total = ScreeningCost(pred_cost.0 + pred_sub.plan.exact_bits.0 + 6);
                (pred.size_bits, pred.residual_hists, pred_sub, total)
            };
        let base_bits = choose_predictor_size_bits(width, height);
        let (mut pred_size_bits, mut pred_hists, mut pred_sub, mut pred_total_est) =
            eval_size_bits(base_bits);
        if base_bits >= 4 && work.len() <= 524_288 {
            let (finer_bits, finer_hists, finer_sub, finer_est) = eval_size_bits(base_bits - 1);
            if finer_est < pred_total_est {
                pred_size_bits = finer_bits;
                pred_hists = finer_hists;
                pred_sub = finer_sub;
                pred_total_est = finer_est;
            }
        }
        if pred_total_est < orig_cost {
            apply_predictor_in_place(&mut work, width, height, pred_size_bits, &pred_sub.data);
            transforms.push(AppliedTransform::Predictor {
                size_bits: pred_size_bits,
                subimage: pred_sub,
            });
            current_hists = pred_hists;
        }
    }

    if channels.has_chroma {
        if let Some(cc) =
            select_cross_color_multipliers(ImageView::new(&work, width, height), &current_hists)
        {
            apply_cross_color_in_place(&mut work, width, height, cc.size_bits, &cc.data);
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
    }

    let main_plan = select_stream_plan_with_config(&work, width, height, config);
    let spatial = TransformedFramePlan::from_parts(transforms, width, work, main_plan);

    match palette_plan {
        Some(pal) if pal.total_bits <= spatial.total_bits => pal,
        _ => spatial,
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::WebPDecoder;

    pub(in super::super) fn decode_single_transform_dual(
        transform: AppliedTransform,
        transformed_pixels: &[u32],
        encoded_width: usize,
        orig_width: usize,
        orig_height: usize,
    ) -> Vec<u8> {
        let main_plan = select_stream_plan_with_config(
            transformed_pixels,
            encoded_width,
            orig_height,
            EncodeConfig::fastest(),
        );
        let mut vp8l = Vec::new();
        let mut w = BitWriter::new(&mut vp8l, 0);
        w.write_bits(0x2f, 8);
        w.write_bits((orig_width - 1) as u64, 14);
        w.write_bits((orig_height - 1) as u64, 14);
        w.write_bit(true);
        w.write_bits(0, 3);
        write_transforms(&mut w, &[transform]);
        crate::lossless::encoder::write_main_stream_plan(
            &mut w,
            transformed_pixels,
            &main_plan,
            encoded_width,
        );
        w.finish();

        let padded = vp8l.len() + (vp8l.len() & 1);
        let mut webp = Vec::with_capacity(20 + padded);
        webp.extend_from_slice(b"RIFF");
        webp.extend_from_slice(&((12 + padded) as u32).to_le_bytes());
        webp.extend_from_slice(b"WEBPVP8L");
        webp.extend_from_slice(&(vp8l.len() as u32).to_le_bytes());
        webp.extend_from_slice(&vp8l);
        if vp8l.len() & 1 == 1 {
            webp.push(0);
        }

        let mut dec = WebPDecoder::new(Cursor::new(&webp)).unwrap();
        assert_eq!(dec.dimensions(), (orig_width as u32, orig_height as u32));
        let mut ours = vec![0u8; orig_width * orig_height * 4];
        dec.read_image(&mut ours).unwrap();
        let lw = webp::Decoder::new(&webp)
            .decode()
            .expect("libwebp decode failed on single-transform stream");
        assert_eq!(ours.as_slice(), &*lw, "image-webp vs libwebp mismatch");
        ours
    }
}
