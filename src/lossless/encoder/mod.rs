use std::num::NonZeroU8;

use crate::{ColorType, EncodingError};

mod bit_writer;
mod color_cache;
mod config;
mod cost;
mod huffman;
mod lz77;
mod meta_huffman;
mod optimal_dp;
mod pixel;
mod stream_plan;
mod transforms;

use bit_writer::BitWriter;
use color_cache::ColorCache;
use config::EncodeConfig;
use cost::prefix_encode;
use lz77::{distance_to_plane_code, NUM_GREEN_AND_LENGTH_CODES};
use meta_huffman::RasterCursor;
use pixel::{argb_alpha, argb_blue, argb_green, argb_red, pack_argb};
use stream_plan::{
    stream_tokens_with_cache, EmittedToken, EntropyCoding, HuffmanTreeGroup, LeafStreamPlan,
    MainStreamPlan,
};
use transforms::{select_best_transform_plan, write_transforms};

#[derive(Copy, Clone)]
pub(crate) struct ImageView<'a> {
    pub(crate) argb: &'a [u32],
    pub(crate) width: usize,
    pub(crate) height: usize,
}

impl<'a> ImageView<'a> {
    pub(crate) fn new(argb: &'a [u32], width: usize, height: usize) -> Self {
        debug_assert_eq!(width * height, argb.len());
        Self {
            argb,
            width,
            height,
        }
    }

    pub(crate) fn len(self) -> usize {
        self.argb.len()
    }
}

/// Lossless VP8L compression preset trading encoding speed for smaller file size.
#[non_exhaustive]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum LosslessPreset {
    /// Lowest encoding effort for maximum throughput.
    ///
    /// Uses fixed prediction, palette indexing, and RLE with minimal CPU cost.
    Fastest,
    /// Low encoding effort prioritizing speed over compression ratio.
    ///
    /// Uses fast tiled prediction, palette indexing, and greedy LZ77 with a bounded color cache.
    Fast,
    /// Balanced encoding speed and compression ratio.
    ///
    /// Uses all four VP8L transforms, adaptive color cache, and Meta-Huffman spatial coding.
    #[default]
    Balanced,
    /// Higher compression effort with multi-pipeline search.
    ///
    /// Adds segmented dynamic-programming backward-reference parsing and multi-pipeline transform
    /// evaluation.
    High,
    /// Highest compression effort for smallest output size.
    ///
    /// Uses deeper search budgets, iterative segmented dynamic-programming parsing, and broader
    /// transform-pipeline competition.
    Best,
}

/// Encoder configuration options.
///
/// Pass to [`crate::WebPEncoder::set_params()`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct EncoderParams {
    /// Use a predictor transform in lossless mode.
    ///
    /// Defaults to `true`.
    pub use_predictor_transform: bool,
    /// Use lossy VP8 encoding instead of lossless VP8L.
    ///
    /// Defaults to `false`.
    pub use_lossy: bool,
    /// Quality value for lossy VP8 encoding between `0` and `100`.
    ///
    /// Defaults to `95`.
    pub lossy_quality: u8,
    /// Lossless VP8L compression preset.
    ///
    /// Defaults to [`LosslessPreset::Balanced`].
    pub lossless_preset: LosslessPreset,
    /// Preserve RGB values of fully transparent (`alpha == 0`) pixels in lossless mode.
    ///
    /// Setting this to `false` allows modifying RGB values under fully transparent pixels to
    /// improve compression while preserving all visible pixels and alpha values bit-exactly.
    /// Defaults to `true`.
    pub exact: bool,
    /// Allow the Subtract Green transform in lossless mode.
    ///
    /// Defaults to `true`.
    pub use_subtract_green_transform: bool,
    /// Allow the Cross-Color transform in lossless mode.
    ///
    /// Defaults to `true`.
    pub use_color_transform: bool,
    /// Allow the Color Indexing (palette) transform in lossless mode.
    ///
    /// Defaults to `true`.
    pub use_color_indexing_transform: bool,
    /// Allow Meta-Huffman spatial entropy clustering in lossless mode.
    ///
    /// Defaults to `true`.
    pub use_meta_huffman: bool,
    /// Maximum color cache bit width in lossless mode (`1..=11`; values `> 11` are clamped to `11`).
    ///
    /// Set to `None` to disable the color cache. Defaults to `NonZeroU8::new(11)`.
    pub max_color_cache_bits: Option<NonZeroU8>,
}

impl EncoderParams {
    /// Creates lossless encoder parameters configured with `preset` and default feature flags.
    pub const fn lossless(preset: LosslessPreset) -> Self {
        Self {
            use_predictor_transform: true,
            use_lossy: false,
            lossy_quality: 95,
            lossless_preset: preset,
            exact: true,
            use_subtract_green_transform: true,
            use_color_transform: true,
            use_color_indexing_transform: true,
            use_meta_huffman: true,
            max_color_cache_bits: NonZeroU8::new(11),
        }
    }
}

impl Default for EncoderParams {
    fn default() -> Self {
        Self::lossless(LosslessPreset::Balanced)
    }
}

fn write_emitted_token(
    w: &mut BitWriter<'_>,
    group: &HuffmanTreeGroup,
    width: usize,
    tok: EmittedToken,
) {
    match tok {
        EmittedToken::Literal(pixel) => {
            let (cg, lg) = group.green.encode(usize::from(argb_green(pixel)));
            let (cr, lr) = group.red.encode(usize::from(argb_red(pixel)));
            let (cb, lb) = group.blue.encode(usize::from(argb_blue(pixel)));
            let (ca, la) = group.alpha.encode(usize::from(argb_alpha(pixel)));

            let bits = u64::from(cg)
                | (u64::from(cr) << lg)
                | (u64::from(cb) << (lg + lr))
                | (u64::from(ca) << (lg + lr + lb));
            w.write_bits(bits, lg + lr + lb + la);
        }
        EmittedToken::CacheIdx(idx) => {
            let (c, l) = group
                .green
                .encode(NUM_GREEN_AND_LENGTH_CODES + usize::from(idx));
            w.write_bits(u64::from(c), l);
        }
        EmittedToken::Copy { len, dist } => {
            let (len_sym, len_eb, len_ev) = prefix_encode(u32::from(len));
            let (cg, lg) = group.green.encode(256 + usize::from(len_sym));

            let plane_code = distance_to_plane_code(width, dist as usize);
            let (dist_sym, dist_eb, dist_ev) = prefix_encode(plane_code);
            let (cd, ld) = group.dist.encode(usize::from(dist_sym));

            // Max total bits: 15 (len) + 10 (len extra) + 15 (dist) + 18 (dist extra) = 58 <= 64.
            let bits = u64::from(cg)
                | (u64::from(len_ev) << lg)
                | (u64::from(cd) << (lg + len_eb))
                | (u64::from(dist_ev) << (lg + len_eb + ld));
            w.write_bits(bits, lg + len_eb + ld + dist_eb);
        }
    }
}

fn write_color_cache_header(w: &mut BitWriter<'_>, cache_bits: u8) {
    if cache_bits > 0 {
        w.write_bit(true);
        w.write_bits(u64::from(cache_bits), 4);
    } else {
        w.write_bit(false);
    }
}

fn write_single_tree_body(
    w: &mut BitWriter<'_>,
    argb: &[u32],
    tokens: &lz77::TokenSource,
    cache_bits: u8,
    trees: &HuffmanTreeGroup,
    width: usize,
) {
    trees.write_headers(w);

    if cache_bits == 0 && trees.is_uniform_literal() {
        return;
    }

    let mut cache = (cache_bits > 0).then(|| ColorCache::new(cache_bits));
    stream_tokens_with_cache(argb, tokens, cache_bits, width, cache.as_mut(), |tok| {
        write_emitted_token(w, trees, width, tok);
    });
}

/// Writes a single-tree leaf sub-image stream (transform or Meta-Huffman entropy sub-image) and
/// asserts exact bit-level agreement with `plan.exact_bits`.
pub(crate) fn write_leaf_stream_plan(
    w: &mut BitWriter<'_>,
    argb: &[u32],
    plan: &LeafStreamPlan,
    width: usize,
) {
    let start_bits = w.bits_written();
    write_color_cache_header(w, plan.cache_bits);
    write_single_tree_body(w, argb, &plan.tokens, plan.cache_bits, &plan.trees, width);
    debug_assert_eq!(w.bits_written() - start_bits, plan.exact_bits.0);
}

/// Writes the top-level ARGB image stream (`is_argb_img = true`) and asserts exact bit-level
/// agreement with `plan.exact_bits`.
pub(crate) fn write_main_stream_plan(
    w: &mut BitWriter<'_>,
    argb: &[u32],
    plan: &MainStreamPlan,
    width: usize,
) {
    let start_bits = w.bits_written();
    write_color_cache_header(w, plan.cache_bits);

    match &plan.coding {
        EntropyCoding::Single(trees) => {
            w.write_bit(false);
            write_single_tree_body(w, argb, &plan.tokens, plan.cache_bits, trees, width);
        }
        EntropyCoding::Meta(meta) => {
            w.write_bit(true);
            w.write_bits(u64::from(meta.grid.huffman_bits - 2), 3);
            write_leaf_stream_plan(
                w,
                &meta.entropy_image_data,
                &meta.entropy_image_plan,
                meta.grid.block_width,
            );

            for group in &meta.groups {
                group.write_headers(w);
            }

            let mut cursor = RasterCursor::new(width);
            let mut cache = (plan.cache_bits > 0).then(|| ColorCache::new(plan.cache_bits));

            stream_tokens_with_cache(
                argb,
                &plan.tokens,
                plan.cache_bits,
                width,
                cache.as_mut(),
                |tok| {
                    let (x, y) = cursor.coords();
                    let tile_idx = meta.grid.tile_index(x, y);
                    let group = &meta.groups[usize::from(meta.tile_to_group[tile_idx])];
                    write_emitted_token(w, group, width, tok);
                    cursor.advance_token(tok);
                },
            );
        }
    }
    debug_assert_eq!(w.bits_written() - start_bits, plan.exact_bits.0);
}

fn write_vp8l_header(w: &mut BitWriter<'_>, width: u32, height: u32, is_alpha: bool) {
    w.write_bits(0x2f, 8);
    w.write_bits(u64::from(width) - 1, 14);
    w.write_bits(u64::from(height) - 1, 14);
    w.write_bit(is_alpha);
    w.write_bits(0x0, 3);
}

#[derive(Copy, Clone)]
enum PixelInput<'a> {
    Color {
        data: &'a [u8],
        color: ColorType,
    },
    /// Borrowed alpha plane from interleaved `La8` (`stride = 2`) or `Rgba8` (`stride = 4`),
    /// encoded identically to standalone `ColorType::L8`.
    StridedAlpha {
        data: &'a [u8],
        stride: usize,
    },
}

impl<'a> PixelInput<'a> {
    const fn bytes_per_pixel(self) -> u64 {
        match self {
            Self::Color { color, .. } => match color {
                ColorType::L8 => 1,
                ColorType::La8 => 2,
                ColorType::Rgb8 => 3,
                ColorType::Rgba8 => 4,
            },
            Self::StridedAlpha { stride, .. } => stride as u64,
        }
    }

    const fn data_len(self) -> usize {
        match self {
            Self::Color { data, .. } | Self::StridedAlpha { data, .. } => data.len(),
        }
    }

    const fn color_type(self) -> ColorType {
        match self {
            Self::Color { color, .. } => color,
            Self::StridedAlpha { .. } => ColorType::L8,
        }
    }

    const fn is_alpha(self) -> bool {
        matches!(self.color_type(), ColorType::La8 | ColorType::Rgba8)
    }

    fn detect_uniform(self, exact: bool) -> Option<u32> {
        match self {
            Self::Color {
                data,
                color: ColorType::L8,
            } => {
                let first = *data.first()?;
                data.iter()
                    .all(|&l| l == first)
                    .then_some(pack_argb(255, first, first, first))
            }
            Self::StridedAlpha { data, stride } => {
                let alpha_off = stride - 1;
                let first = data.chunks_exact(stride).next()?[alpha_off];
                data.chunks_exact(stride)
                    .all(|p| p[alpha_off] == first)
                    .then_some(pack_argb(255, first, first, first))
            }
            Self::Color {
                data,
                color: ColorType::La8,
            } => {
                let first = data.chunks_exact(2).next()?;
                if !exact && first[1] == 0 {
                    data.chunks_exact(2)
                        .all(|p| p[1] == 0)
                        .then_some(pack_argb(0, 0, 0, 0))
                } else {
                    data.chunks_exact(2)
                        .all(|p| p == first)
                        .then_some(pack_argb(first[1], first[0], first[0], first[0]))
                }
            }
            Self::Color {
                data,
                color: ColorType::Rgb8,
            } => {
                let first = data.chunks_exact(3).next()?;
                data.chunks_exact(3)
                    .all(|p| p == first)
                    .then_some(pack_argb(255, first[0], first[1], first[2]))
            }
            Self::Color {
                data,
                color: ColorType::Rgba8,
            } => {
                let first = data.chunks_exact(4).next()?;
                if !exact && first[3] == 0 {
                    data.chunks_exact(4)
                        .all(|p| p[3] == 0)
                        .then_some(pack_argb(0, 0, 0, 0))
                } else {
                    data.chunks_exact(4)
                        .all(|p| p == first)
                        .then_some(pack_argb(first[3], first[0], first[1], first[2]))
                }
            }
        }
    }

    fn to_argb_vec(self) -> Vec<u32> {
        match self {
            Self::Color {
                data,
                color: ColorType::L8,
            } => data.iter().map(|&l| pack_argb(255, l, l, l)).collect(),
            Self::StridedAlpha { data, stride } => {
                let alpha_off = stride - 1;
                data.chunks_exact(stride)
                    .map(|p| {
                        let a = p[alpha_off];
                        pack_argb(255, a, a, a)
                    })
                    .collect()
            }
            Self::Color {
                data,
                color: ColorType::La8,
            } => data
                .chunks_exact(2)
                .map(|p| pack_argb(p[1], p[0], p[0], p[0]))
                .collect(),
            Self::Color {
                data,
                color: ColorType::Rgb8,
            } => data
                .chunks_exact(3)
                .map(|p| pack_argb(255, p[0], p[1], p[2]))
                .collect(),
            Self::Color {
                data,
                color: ColorType::Rgba8,
            } => data
                .chunks_exact(4)
                .map(|p| pack_argb(p[3], p[0], p[1], p[2]))
                .collect(),
        }
    }
}

/// Encode image data losslessly with the indicated color type.
///
/// # Panics
///
/// Panics if the image data is not of the indicated dimensions.
pub(crate) fn encode_frame_lossless(
    out: &mut Vec<u8>,
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
    params: EncoderParams,
    implicit_dimensions: bool,
) -> Result<(), EncodingError> {
    encode_pixel_input_with_config(
        out,
        PixelInput::Color { data, color },
        width,
        height,
        EncodeConfig::from_params(params),
        implicit_dimensions,
    )
}

/// Encodes the interleaved alpha channel of `La8` or `Rgba8` directly into a VP8L ALPH payload
/// (`implicit_dimensions = true`) without allocating an intermediate planar alpha buffer.
pub(crate) fn encode_alpha_plane_lossless(
    out: &mut Vec<u8>,
    data: &[u8],
    color: ColorType,
    width: u32,
    height: u32,
    params: EncoderParams,
) -> Result<(), EncodingError> {
    let stride = match color {
        ColorType::La8 => 2,
        ColorType::Rgba8 => 4,
        _ => unreachable!(),
    };
    encode_pixel_input_with_config(
        out,
        PixelInput::StridedAlpha { data, stride },
        width,
        height,
        EncodeConfig::from_params(params),
        true,
    )
}

#[cfg(test)]
pub(crate) fn encode_frame_lossless_with_config(
    out: &mut Vec<u8>,
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
    config: EncodeConfig,
    implicit_dimensions: bool,
) -> Result<(), EncodingError> {
    encode_pixel_input_with_config(
        out,
        PixelInput::Color { data, color },
        width,
        height,
        config,
        implicit_dimensions,
    )
}

fn encode_pixel_input_with_config(
    out: &mut Vec<u8>,
    input: PixelInput<'_>,
    width: u32,
    height: u32,
    config: EncodeConfig,
    implicit_dimensions: bool,
) -> Result<(), EncodingError> {
    assert_eq!(
        (u64::from(width) * u64::from(height)).saturating_mul(input.bytes_per_pixel()),
        input.data_len() as u64
    );

    if width == 0 || width > 16384 || height == 0 || height > 16384 {
        return Err(EncodingError::InvalidDimensions);
    }

    let header_bytes = if implicit_dimensions { 0 } else { 5 };
    let is_alpha = input.is_alpha();

    if let Some(uniform_argb) = input.detect_uniform(config.exact) {
        let uniform_plan = MainStreamPlan::uniform(uniform_argb);
        let body_bits = 1 + uniform_plan.exact_bits.0;
        let total_bytes = header_bytes + body_bits.div_ceil(8) as usize;
        let final_len = out.len() + total_bytes;
        // Reserve one extra byte for RIFF even-length padding when the chunk length is odd.
        out.reserve_exact(total_bytes + (final_len & 1));
        let mut w = BitWriter::new(out, total_bytes);
        if !implicit_dimensions {
            write_vp8l_header(&mut w, width, height, is_alpha);
        }
        let body_start = w.bits_written();
        write_transforms(&mut w, &[]);
        write_main_stream_plan(&mut w, &[], &uniform_plan, width as usize);
        debug_assert_eq!(w.bits_written() - body_start, body_bits);
        w.finish();
        debug_assert_eq!(out.len(), final_len);
        return Ok(());
    }

    let pixels = input.to_argb_vec();
    let plan = select_best_transform_plan(
        pixels,
        width as usize,
        height as usize,
        input.color_type(),
        config,
    );
    let total_bytes = header_bytes + plan.total_bits.0.div_ceil(8) as usize;
    let final_len = out.len() + total_bytes;
    out.reserve_exact(total_bytes + (final_len & 1));
    let mut w = BitWriter::new(out, total_bytes);
    if !implicit_dimensions {
        write_vp8l_header(&mut w, width, height, is_alpha);
    }
    let body_start = w.bits_written();
    write_transforms(&mut w, &plan.transforms);
    write_main_stream_plan(&mut w, &plan.pixels, &plan.main_plan, plan.width);
    debug_assert_eq!(w.bits_written() - body_start, plan.total_bits.0);
    w.finish();
    debug_assert_eq!(out.len(), final_len);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::color_cache::MAX_COLOR_CACHE_BITS;
    use super::lz77::{
        find_box_lz77_refs_into, find_lz77_refs_into, find_rle_refs_into, BackwardRefs, RefToken,
        SlidingHashChain, TokenSource, MAX_SPECULATIVE_TOKENS, STANDARD_MAX_CHAIN,
    };
    use super::stream_plan::{
        select_best_stream_plan, select_subimage_stream_plan, HistogramSet, SerializedBits,
    };
    use super::*;

    fn wrap_vp8l_in_riff(vp8l: &[u8]) -> Vec<u8> {
        let padded_len = vp8l.len() + (vp8l.len() % 2);
        let riff_size = (4 + 8 + padded_len) as u32;
        let mut webp = Vec::with_capacity(12 + 8 + padded_len);
        webp.extend_from_slice(b"RIFF");
        webp.extend_from_slice(&riff_size.to_le_bytes());
        webp.extend_from_slice(b"WEBP");
        webp.extend_from_slice(b"VP8L");
        webp.extend_from_slice(&(vp8l.len() as u32).to_le_bytes());
        webp.extend_from_slice(vp8l);
        if vp8l.len() % 2 == 1 {
            webp.push(0);
        }
        webp
    }

    fn argb_to_rgba_bytes(argb: &[u32]) -> Vec<u8> {
        argb.iter()
            .flat_map(|&p| [argb_red(p), argb_green(p), argb_blue(p), argb_alpha(p)])
            .collect()
    }

    fn assert_dual_decode_rgba(webp: &[u8], width: u32, height: u32, expected_argb: &[u32]) {
        let expected_rgba = argb_to_rgba_bytes(expected_argb);

        let mut dec = crate::WebPDecoder::new(Cursor::new(webp)).unwrap();
        assert_eq!(dec.dimensions(), (width, height));
        assert!(dec.has_alpha());
        let mut ours = vec![0u8; expected_rgba.len()];
        dec.read_image(&mut ours).unwrap();
        assert_eq!(ours, expected_rgba, "image-webp decode mismatch");

        let libwebp_img = webp::Decoder::new(webp)
            .decode()
            .expect("libwebp failed to decode stream");
        assert_eq!((libwebp_img.width(), libwebp_img.height()), (width, height));
        assert_eq!(
            &*libwebp_img,
            expected_rgba.as_slice(),
            "libwebp decode mismatch"
        );
    }

    fn build_plan_from_refs(
        argb: &[u32],
        refs: BackwardRefs,
        cache_bits: u8,
        width: usize,
    ) -> MainStreamPlan {
        let tokens = TokenSource::Explicit(refs);
        let mut hist = HistogramSet::new(cache_bits);
        let mut cache = (cache_bits > 0).then(|| ColorCache::new(cache_bits));
        stream_tokens_with_cache(argb, &tokens, cache_bits, width, cache.as_mut(), |tok| {
            hist.add_emitted(tok, width);
        });
        let (trees, exact_bits) = hist.build_trees_with_exact_cost(cache_bits);
        MainStreamPlan {
            tokens,
            cache_bits,
            coding: EntropyCoding::Single(Box::new(trees)),
            box_preferred: false,
            exact_bits: SerializedBits(exact_bits + 2),
        }
    }

    fn build_raw_vp8l_from_plan(
        argb: &[u32],
        width: u32,
        height: u32,
        plan: &MainStreamPlan,
    ) -> Vec<u8> {
        let mut vp8l = Vec::new();
        let mut w = BitWriter::new(&mut vp8l, 0);
        write_vp8l_header(&mut w, width, height, true);
        w.write_bit(false); // no transforms
        write_main_stream_plan(&mut w, argb, plan, width as usize);
        w.finish();
        wrap_vp8l_in_riff(&vp8l)
    }

    fn make_zero_leading_test_argb(width: usize, height: usize) -> Vec<u32> {
        let palette = [
            0x0000_0000u32,
            0xffff_0000,
            0xff00_ff00,
            0xff00_00ff,
            0x80ff_ff00,
            0x4000_ffff,
            0xc0ff_00ff,
            0xff12_3456,
        ];
        let mut argb = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                if y == 0 && x == 0 {
                    argb.push(0x0000_0000);
                } else if y == 0 && x < 6 {
                    argb.push(palette[x]);
                } else if (x + y * 3) % 7 == 0 {
                    argb.push(0x0000_0000);
                } else {
                    argb.push(palette[(x / 2 + y * 5) % palette.len()]);
                }
            }
        }
        argb
    }

    #[test]
    fn dual_decoder_all_cache_bits_1_through_11_and_uninitialized_zero_slot() {
        let width = 32usize;
        let height = 32usize;
        let argb = make_zero_leading_test_argb(width, height);
        let mut chain = SlidingHashChain::new(argb.len());
        let mut base_refs = BackwardRefs::default();
        assert!(find_lz77_refs_into(
            &argb,
            width,
            &mut chain,
            STANDARD_MAX_CHAIN,
            MAX_SPECULATIVE_TOKENS,
            &mut base_refs,
        ));

        for cache_bits in 1..=MAX_COLOR_CACHE_BITS {
            // Confirm pixel 0 (0x0000_0000) is NEVER emitted as a cache lookup.
            let mut first_token = None;
            let mut cache = ColorCache::new(cache_bits);
            let base_tokens = TokenSource::Explicit(base_refs.clone());
            stream_tokens_with_cache(
                &argb,
                &base_tokens,
                cache_bits,
                width,
                Some(&mut cache),
                |tok| {
                    if first_token.is_none() {
                        first_token = Some(tok);
                    }
                },
            );
            assert_eq!(first_token, Some(EmittedToken::Literal(0x0000_0000)));

            let plan = build_plan_from_refs(&argb, base_refs.clone(), cache_bits, width);
            let webp = build_raw_vp8l_from_plan(&argb, width as u32, height as u32, &plan);
            assert_dual_decode_rgba(&webp, width as u32, height as u32, &argb);
        }
    }

    #[test]
    fn dual_decoder_each_lz77_mode_individually() {
        let width = 48usize;
        let height = 32usize;
        let argb = make_zero_leading_test_argb(width, height);
        let mut chain = SlidingHashChain::new(argb.len());

        let mut rle = BackwardRefs::default();
        find_rle_refs_into(&argb, &mut rle);
        let mut lz77 = BackwardRefs::default();
        assert!(find_lz77_refs_into(
            &argb,
            width,
            &mut chain,
            STANDARD_MAX_CHAIN,
            MAX_SPECULATIVE_TOKENS,
            &mut lz77,
        ));
        let mut box_refs = BackwardRefs::default();
        assert!(find_box_lz77_refs_into(
            &argb,
            width,
            MAX_SPECULATIVE_TOKENS,
            &mut box_refs,
        ));

        for refs in [&rle, &lz77, &box_refs] {
            for cache_bits in [0u8, 6u8] {
                let plan = build_plan_from_refs(&argb, refs.clone(), cache_bits, width);
                let webp = build_raw_vp8l_from_plan(&argb, width as u32, height as u32, &plan);
                assert_dual_decode_rgba(&webp, width as u32, height as u32, &argb);
            }
        }
    }

    #[test]
    fn dual_decoder_uniform_zero_payload_image() {
        let width = 64u32;
        let height = 64u32;
        let argb = vec![pack_argb(200, 17, 42, 99); (width * height) as usize];
        let plan = select_best_stream_plan(&argb, width as usize, MAX_COLOR_CACHE_BITS);
        assert_eq!(plan.cache_bits, 0);
        assert_eq!(plan.tokens, TokenSource::Uniform);
        let webp = build_raw_vp8l_from_plan(&argb, width, height, &plan);
        assert_dual_decode_rgba(&webp, width, height, &argb);
    }

    #[test]
    fn uniform_ingress_fast_path_covers_all_color_types_and_exact_false() {
        // Uniform single-color frames across all 4 ColorTypes + StridedAlpha + exact=false noisy transparent frame.
        assert_eq!(
            PixelInput::Color {
                data: &[42; 16],
                color: ColorType::L8,
            }
            .detect_uniform(true),
            Some(pack_argb(255, 42, 42, 42))
        );
        assert_eq!(
            PixelInput::StridedAlpha {
                data: &[1, 99, 2, 99, 3, 99],
                stride: 2,
            }
            .detect_uniform(true),
            Some(pack_argb(255, 99, 99, 99))
        );
        assert_eq!(
            PixelInput::Color {
                data: &[7, 128].repeat(16),
                color: ColorType::La8,
            }
            .detect_uniform(true),
            Some(pack_argb(128, 7, 7, 7))
        );
        assert_eq!(
            PixelInput::Color {
                data: &[1, 0, 99, 0, 200, 0],
                color: ColorType::La8,
            }
            .detect_uniform(true),
            None
        );
        assert_eq!(
            PixelInput::Color {
                data: &[1, 0, 99, 0, 200, 0],
                color: ColorType::La8,
            }
            .detect_uniform(false),
            Some(pack_argb(0, 0, 0, 0))
        );
        assert_eq!(
            PixelInput::Color {
                data: &[10, 20, 30].repeat(16),
                color: ColorType::Rgb8,
            }
            .detect_uniform(true),
            Some(pack_argb(255, 10, 20, 30))
        );
        let noisy_transparent = [10u8, 20, 30, 0, 99, 88, 77, 0, 255, 1, 2, 0];
        assert_eq!(
            PixelInput::Color {
                data: &noisy_transparent,
                color: ColorType::Rgba8,
            }
            .detect_uniform(true),
            None
        );
        assert_eq!(
            PixelInput::Color {
                data: &noisy_transparent,
                color: ColorType::Rgba8,
            }
            .detect_uniform(false),
            Some(pack_argb(0, 0, 0, 0))
        );

        // Full encode roundtrip on exact=false all-transparent noisy RGBA frame via both decoders.
        let mut cfg = EncodeConfig::balanced();
        cfg.exact = false;
        let mut vp8l = Vec::new();
        encode_frame_lossless_with_config(
            &mut vp8l,
            &noisy_transparent,
            3,
            1,
            ColorType::Rgba8,
            cfg,
            false,
        )
        .unwrap();
        assert_dual_decode_rgba(&wrap_vp8l_in_riff(&vp8l), 3, 1, &[0, 0, 0]);
    }

    #[test]
    fn dual_decoder_nonzero_pixel_at_cache_slot_zero() {
        let width = 16u32;
        let height = 4u32;
        let nonzero_slot0 = 0x0000_0001u32;
        assert_eq!(ColorCache::hash(nonzero_slot0, 1), 0);
        let slot1 = (1u32..100)
            .find(|&p| ColorCache::hash(p, 1) == 1)
            .expect("must find pixel hashing to slot 1");

        let argb: Vec<u32> = (0..(width * height) as usize)
            .map(|i| if i % 2 == 0 { nonzero_slot0 } else { slot1 })
            .collect();
        let refs = BackwardRefs {
            tokens: vec![RefToken::Literals(width * height)],
        };
        let plan = build_plan_from_refs(&argb, refs, 1, width as usize);
        let webp = build_raw_vp8l_from_plan(&argb, width, height, &plan);
        assert_dual_decode_rgba(&webp, width, height, &argb);
    }

    #[test]
    fn dual_decoder_subimage_stream_via_predictor_transform() {
        // Verify `LeafStreamPlan` sub-images emit real 2D distance-mapped backward copies
        // (`plane_code <= 120`, matching both `libwebp` and `image-webp` decoders) on a repeating
        // 8x8 predictor sub-image and decode bit-for-bit identically in both decoders.
        let width = 32usize;
        let height = 32usize;
        let size_bits = 2u8; // 4x4 blocks -> 8x8 predictor sub-image (64 pixels)
        let pred_w = 8usize;
        let pred_h = 8usize;

        // Distinct 8-element row repeated vertically so vertical 2D copies (`dist = pred_w = 8`,
        // `plane_code = 1`) fire on the sub-image stream.
        let row_pattern = [1u8, 2, 1, 1, 2, 2, 1, 2];
        let pred_modes: Vec<u8> = (0..pred_h)
            .flat_map(|_| row_pattern.iter().copied())
            .collect();
        let pred_argb: Vec<u32> = pred_modes
            .iter()
            .map(|&m| pack_argb(255, 0, m, 0))
            .collect();

        // Confirm the sub-image plan emits a real 2D-mapped copy (`plane_code <= 120`).
        let pred_plan =
            select_subimage_stream_plan(&pred_argb, pred_w, 4, EncodeConfig::balanced());
        let mut pred_has_2d_copy = false;
        pred_plan.tokens.for_each_token(&pred_argb, |t| {
            if let RefToken::Copy { dist, .. } = t {
                if distance_to_plane_code(pred_w, dist as usize) <= 120 {
                    pred_has_2d_copy = true;
                }
            }
        });
        assert!(
            pred_has_2d_copy,
            "expected repeating predictor sub-image to emit 2D distance-mapped backward copies"
        );

        // Asymmetric residuals so Left (mode 1) and Top (mode 2) reconstruct completely different pixels.
        let residuals: Vec<u32> = (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| {
                    pack_argb(
                        ((x * 5 + y * 11) & 0xff) as u8,
                        ((x * 7 + y * 3) & 0xff) as u8,
                        ((x * 13 + y * 17) & 0xff) as u8,
                        ((x * 19 + y * 23) & 0xff) as u8,
                    )
                })
            })
            .collect();

        // Independently compute expected decoded ARGB ground truth per RFC 9649 Section 3.5.1.
        let add_pixels = |a: u32, b: u32| -> u32 {
            pack_argb(
                argb_alpha(a).wrapping_add(argb_alpha(b)),
                argb_red(a).wrapping_add(argb_red(b)),
                argb_green(a).wrapping_add(argb_green(b)),
                argb_blue(a).wrapping_add(argb_blue(b)),
            )
        };
        let mut expected_argb = vec![0u32; width * height];
        for y in 0..height {
            for x in 0..width {
                let idx = y * width + x;
                let pred = if y == 0 && x == 0 {
                    pack_argb(255, 0, 0, 0)
                } else if y == 0 {
                    expected_argb[idx - 1]
                } else if x == 0 {
                    expected_argb[idx - width]
                } else {
                    let mode = pred_modes[(y >> size_bits) * pred_w + (x >> size_bits)];
                    match mode {
                        1 => expected_argb[idx - 1],     // Left
                        2 => expected_argb[idx - width], // Top
                        _ => unreachable!(),
                    }
                };
                expected_argb[idx] = add_pixels(residuals[idx], pred);
            }
        }

        let mut vp8l = Vec::new();
        let mut w = BitWriter::new(&mut vp8l, 0);
        write_vp8l_header(&mut w, width as u32, height as u32, true);

        // Transform present (1), type = 0 (predictor, 2 bits), size_bits - 2 = 0 (3 bits)
        w.write_bit(true);
        w.write_bits(0, 2);
        w.write_bits(u64::from(size_bits - 2), 3);
        write_leaf_stream_plan(&mut w, &pred_argb, &pred_plan, pred_w);

        // End of transforms
        w.write_bit(false);
        // Main ARGB image stream
        let main_plan = select_best_stream_plan(&residuals, width, 4);
        write_main_stream_plan(&mut w, &residuals, &main_plan, width);
        w.finish();
        let webp = wrap_vp8l_in_riff(&vp8l);
        assert_dual_decode_rgba(&webp, width as u32, height as u32, &expected_argb);
    }

    #[test]
    fn all_profiles_roundtrip_all_color_types_and_exact_false_alpha_zeroing() {
        let width = 48u32;
        let height = 36u32;
        let mut state = 0x736f_6d65_7073_6575u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let mut l8 = Vec::with_capacity((width * height) as usize);
        let mut la8 = Vec::with_capacity((width * height * 2) as usize);
        let mut rgb8 = Vec::with_capacity((width * height * 3) as usize);
        let mut rgba8 = Vec::with_capacity((width * height * 4) as usize);
        let mut l8_expected_rgb = Vec::with_capacity((width * height * 3) as usize);
        let mut la8_expected_rgba = Vec::with_capacity((width * height * 4) as usize);

        for y in 0..height {
            for x in 0..width {
                let s = next();
                let r = if x % 8 < 4 {
                    (x * 5) as u8
                } else {
                    (s & 0xff) as u8
                };
                let g = ((x * 3 + y * 4) & 0xff) as u8;
                let b = ((s >> 8) & 0xff) as u8;
                // Half transparent with non-zero random RGB underneath to test `exact = false`.
                let a = if (x + y) % 2 == 0 { 0u8 } else { 200u8 };
                let la_l = if a == 0 { (s & 0xff) as u8 } else { g };
                l8.push(g);
                l8_expected_rgb.extend_from_slice(&[g, g, g]);
                la8.extend_from_slice(&[la_l, a]);
                la8_expected_rgba.extend_from_slice(&[la_l, la_l, la_l, a]);
                rgb8.extend_from_slice(&[r, g, b]);
                rgba8.extend_from_slice(&[r, g, b, a]);
            }
        }

        let profiles = [
            EncodeConfig::fastest(),
            EncodeConfig::fast(),
            EncodeConfig::balanced(),
            EncodeConfig::high(),
            EncodeConfig::best(),
        ];

        let mut vp8_frame = Vec::new();
        crate::lossy::encoder::encode_frame_lossy(
            &mut vp8_frame,
            &rgb8,
            width,
            height,
            ColorType::Rgb8,
            75,
        )
        .unwrap();

        let wrap_vp8x_alph = |alph_payload: &[u8]| -> Vec<u8> {
            let mut alph = Vec::with_capacity(1 + alph_payload.len());
            alph.push(0x01); // lossless VP8L alpha, no filtering
            alph.extend_from_slice(alph_payload);

            let mut vp8x = [0u8; 10];
            vp8x[0] = 1 << 4; // alpha flag
            vp8x[4..7].copy_from_slice(&(width - 1).to_le_bytes()[..3]);
            vp8x[7..10].copy_from_slice(&(height - 1).to_le_bytes()[..3]);

            let chunk_total = |n: usize| 8 + n + (n & 1);
            let riff_len = 4
                + chunk_total(vp8x.len())
                + chunk_total(alph.len())
                + chunk_total(vp8_frame.len());
            let mut webp = Vec::with_capacity(8 + riff_len);
            webp.extend_from_slice(b"RIFF");
            webp.extend_from_slice(&(riff_len as u32).to_le_bytes());
            webp.extend_from_slice(b"WEBP");
            for (tag, body) in [
                (b"VP8X", &vp8x[..]),
                (b"ALPH", alph.as_slice()),
                (b"VP8 ", vp8_frame.as_slice()),
            ] {
                webp.extend_from_slice(tag);
                webp.extend_from_slice(&(body.len() as u32).to_le_bytes());
                webp.extend_from_slice(body);
                if body.len() & 1 == 1 {
                    webp.push(0);
                }
            }
            webp
        };

        for cfg in profiles {
            for (color, data, expected, has_alpha) in [
                (ColorType::L8, &l8, &l8_expected_rgb, false),
                (ColorType::La8, &la8, &la8_expected_rgba, true),
                (ColorType::Rgb8, &rgb8, &rgb8, false),
                (ColorType::Rgba8, &rgba8, &rgba8, true),
            ] {
                let mut vp8l = Vec::new();
                encode_frame_lossless_with_config(
                    &mut vp8l, data, width, height, color, cfg, false,
                )
                .unwrap();
                let webp = wrap_vp8l_in_riff(&vp8l);

                let mut dec = crate::WebPDecoder::new(Cursor::new(&webp)).unwrap();
                assert_eq!(dec.dimensions(), (width, height));
                assert_eq!(dec.has_alpha(), has_alpha);
                let mut ours = vec![0u8; expected.len()];
                dec.read_image(&mut ours).unwrap();
                assert_eq!(&ours, expected);

                let lw = webp::Decoder::new(&webp)
                    .decode()
                    .expect("libwebp decode failed");
                assert_eq!(&*lw, expected.as_slice());
            }

            // Verify `implicit_dimensions = true` (VP8 ALPH chunk) roundtrips bit-exact in BOTH
            // image-webp and libwebp across all 5 internal profiles.
            let mut alph = Vec::new();
            encode_frame_lossless_with_config(
                &mut alph,
                &l8,
                width,
                height,
                ColorType::L8,
                cfg,
                true,
            )
            .unwrap();
            let webp_alph = wrap_vp8x_alph(&alph);
            let mut dec = crate::WebPDecoder::new(Cursor::new(&webp_alph)).unwrap();
            assert!(dec.has_alpha());
            let mut ours_rgba = vec![0u8; (width * height * 4) as usize];
            dec.read_image(&mut ours_rgba).unwrap();
            let lw_alph = webp::Decoder::new(&webp_alph)
                .decode()
                .expect("libwebp failed to decode VP8X+ALPH");
            for (i, &expected_a) in l8.iter().enumerate() {
                assert_eq!(ours_rgba[i * 4 + 3], expected_a, "image-webp ALPH mismatch");
                assert_eq!(lw_alph[i * 4 + 3], expected_a, "libwebp ALPH mismatch");
            }
        }

        // Verify `exact = false` on BOTH Rgba8 and La8: zeros RGB/L under A == 0, reduces size,
        // preserves all A > 0 pixels bit-exact, and decodes identically in image-webp and libwebp.
        let mut cfg_exact = EncodeConfig::high();
        cfg_exact.exact = true;
        let mut cfg_non_exact = cfg_exact;
        cfg_non_exact.exact = false;

        for (color, input, expected_rgba) in [
            (ColorType::Rgba8, rgba8.as_slice(), rgba8.as_slice()),
            (ColorType::La8, la8.as_slice(), la8_expected_rgba.as_slice()),
        ] {
            let mut vp8l_ex = Vec::new();
            encode_frame_lossless_with_config(
                &mut vp8l_ex,
                input,
                width,
                height,
                color,
                cfg_exact,
                false,
            )
            .unwrap();
            let mut vp8l_nx = Vec::new();
            encode_frame_lossless_with_config(
                &mut vp8l_nx,
                input,
                width,
                height,
                color,
                cfg_non_exact,
                false,
            )
            .unwrap();

            assert!(
                vp8l_nx.len() < vp8l_ex.len(),
                "exact=false ({} B) must be smaller than exact=true ({} B) for {color:?}",
                vp8l_nx.len(),
                vp8l_ex.len()
            );

            let webp_nx = wrap_vp8l_in_riff(&vp8l_nx);
            let mut dec = crate::WebPDecoder::new(Cursor::new(&webp_nx)).unwrap();
            let mut ours = vec![0u8; expected_rgba.len()];
            dec.read_image(&mut ours).unwrap();
            let lw = webp::Decoder::new(&webp_nx)
                .decode()
                .expect("libwebp failed on exact=false");
            assert_eq!(ours.as_slice(), &*lw, "image-webp and libwebp must agree");
            for (dec_px, orig_px) in ours.chunks_exact(4).zip(expected_rgba.chunks_exact(4)) {
                if orig_px[3] > 0 {
                    assert_eq!(dec_px, orig_px, "visible pixel (A > 0) must be bit-exact");
                } else {
                    assert_eq!(dec_px[3], 0, "transparent pixel must retain alpha == 0");
                }
            }
        }
    }
}
