//! VP8L transform pipeline: Color Indexing, Subtract Green, and recursive transform sub-images.

use crate::ColorType;

use super::bit_writer::BitWriter;
use super::color_cache::MAX_COLOR_CACHE_BITS;
use super::huffman::HuffmanCode;
use super::pixel::{argb_alpha, argb_blue, argb_green, argb_red, pack_argb, sub_pixels};
use super::stream_plan::{
    select_best_stream_plan, select_subimage_stream_plan, LeafStreamPlan, MainStreamPlan,
    SerializedBits,
};
use super::{write_leaf_stream_plan, EncoderParams};

pub(crate) mod palette;

use palette::{
    extract_unique_colors, materialize_color_indexing, order_palette_color_delta, MAX_PALETTE_SIZE,
};

const PREDICTOR_SUBIMAGE_CACHE_BITS: u8 = 0;
const PALETTE_SUBIMAGE_CACHE_BITS: u8 = 4;

/// Maximum unique colors considered for bit-packed Color Indexing on `ColorType::L8` (`pack_bits > 0`).
const L8_BITPACK_MAX_COLORS: usize = 16;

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
    pub(crate) fn rb_screening_cost(&self) -> ScreeningCost {
        ScreeningCost(
            HuffmanCode::build(&self.channels[1]).total_bits(&self.channels[1])
                + HuffmanCode::build(&self.channels[2]).total_bits(&self.channels[2]),
        )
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
    pub(super) fn compile(data: Vec<u32>, width: usize, max_cache_bits: u8) -> Self {
        let plan = select_subimage_stream_plan(&data, width, max_cache_bits);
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
    /// Color Indexing transform (type 3; `1..=256` delta-encoded palette entries).
    ColorIndexing { subimage: CompiledSubImage },
}

impl AppliedTransform {
    pub(crate) fn exact_bits(&self) -> SerializedBits {
        SerializedBits(match self {
            Self::SubtractGreen => 3,
            Self::Predictor { subimage, .. } => 6 + subimage.plan.exact_bits.0,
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

fn apply_top_predictor_in_place(argb: &mut [u32], width: usize, height: usize) {
    for y in (1..height).rev() {
        let row = y * width;
        for x in 0..width {
            argb[row + x] = sub_pixels(argb[row + x], argb[row - width + x]);
        }
    }
    for x in (1..width).rev() {
        argb[x] = sub_pixels(argb[x], argb[x - 1]);
    }
    argb[0] = sub_pixels(argb[0], 0xff00_0000);
}

/// Evaluates Color Indexing (when `<= 256` unique colors, or `<= 16` bit-packed for `L8`) against
/// the spatial Subtract Green + Top Predictor pipeline, choosing the strictly smaller exact stream.
pub(crate) fn select_best_transform_plan(
    raw_argb: Vec<u32>,
    width: usize,
    height: usize,
    color: ColorType,
    params: EncoderParams,
) -> TransformedFramePlan {
    let is_color = matches!(color, ColorType::Rgb8 | ColorType::Rgba8);

    let max_palette_colors = if color == ColorType::L8 {
        L8_BITPACK_MAX_COLORS
    } else {
        MAX_PALETTE_SIZE
    };
    let mut palette_plan: Option<TransformedFramePlan> = None;
    if let Some(entries) = extract_unique_colors(&raw_argb, max_palette_colors) {
        let palette = order_palette_color_delta(&entries);
        if let Some(pal) = materialize_color_indexing(&raw_argb, width, height, palette) {
            let pal_width = pal.packed_width;
            let pal_len = pal.delta_palette.len();
            let pal_sub =
                CompiledSubImage::compile(pal.delta_palette, pal_len, PALETTE_SUBIMAGE_CACHE_BITS);
            let main_plan = select_best_stream_plan(&pal.pixels, pal_width, MAX_COLOR_CACHE_BITS);
            let candidate = TransformedFramePlan::from_parts(
                vec![AppliedTransform::ColorIndexing { subimage: pal_sub }],
                pal_width,
                pal.pixels,
                main_plan,
            );
            palette_plan = Some(candidate);
        }
    }

    let mut work = raw_argb;
    let mut transforms = Vec::with_capacity(2);

    if is_color {
        let mut orig_hists = ChannelHistograms::default();
        let mut sg_rb_hists = ChannelHistograms::default();
        for &p in &work {
            let g = argb_green(p);
            let r = argb_red(p);
            let b = argb_blue(p);
            orig_hists.channels[1][usize::from(r)] += 1;
            orig_hists.channels[2][usize::from(b)] += 1;
            sg_rb_hists.channels[1][usize::from(r.wrapping_sub(g))] += 1;
            sg_rb_hists.channels[2][usize::from(b.wrapping_sub(g))] += 1;
        }
        if sg_rb_hists.rb_screening_cost().0 + 3 < orig_hists.rb_screening_cost().0 {
            apply_subtract_green(&mut work);
            transforms.push(AppliedTransform::SubtractGreen);
        }
    } else if work.iter().any(|&p| argb_green(p) != 0) {
        // For L8/La8, `R == G == B`, so Subtract Green collapses both R and B to 0 everywhere.
        apply_subtract_green(&mut work);
        transforms.push(AppliedTransform::SubtractGreen);
    }

    if params.use_predictor_transform {
        apply_top_predictor_in_place(&mut work, width, height);
        let size_bits = 9u8;
        let bw = subsample_size(width, size_bits);
        let bh = subsample_size(height, size_bits);
        let modes = vec![pack_argb(255, 0, 2, 0); bw * bh];
        let pred_sub = CompiledSubImage::compile(modes, bw, PREDICTOR_SUBIMAGE_CACHE_BITS);
        transforms.push(AppliedTransform::Predictor {
            size_bits,
            subimage: pred_sub,
        });
    }

    let main_plan = select_best_stream_plan(&work, width, MAX_COLOR_CACHE_BITS);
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
        let main_plan = select_best_stream_plan(transformed_pixels, encoded_width, 0);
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
