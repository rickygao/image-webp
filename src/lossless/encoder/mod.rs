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

/// Allows fine-tuning some encoder parameters.
///
/// Pass to [`crate::WebPEncoder::set_params()`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct EncoderParams {
    /// Use a predictor transform. Enabled by default.
    pub use_predictor_transform: bool,
    /// Use the lossy encoding to encode the image using the VP8 compression format.
    pub use_lossy: bool,
    /// A quality value for the lossy encoding that must be between 0 and 100. Defaults to 95.
    pub lossy_quality: u8,
}

impl Default for EncoderParams {
    fn default() -> Self {
        Self {
            use_predictor_transform: true,
            use_lossy: false,
            lossy_quality: 95,
        }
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
    stream_tokens_with_cache(argb, tokens, width, cache.as_mut(), |tok| {
        write_emitted_token(w, trees, width, tok);
    });
}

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

            stream_tokens_with_cache(argb, &plan.tokens, width, cache.as_mut(), |tok| {
                let (x, y) = cursor.coords();
                let tile_idx = meta.grid.tile_index(x, y);
                let group = &meta.groups[usize::from(meta.tile_to_group[tile_idx])];
                write_emitted_token(w, group, width, tok);
                cursor.advance_token(tok);
            });
        }
    }
    debug_assert_eq!(w.bits_written() - start_bits, plan.exact_bits.0);
}

/// Detects uniform single-color frames directly on caller's raw `&[u8]` buffer before allocating.
fn detect_uniform_pixel(data: &[u8], color: ColorType) -> Option<u32> {
    match color {
        ColorType::L8 => {
            let first = *data.first()?;
            data.iter()
                .all(|&l| l == first)
                .then_some(pack_argb(255, first, first, first))
        }
        ColorType::La8 => {
            let first = data.chunks_exact(2).next()?;
            data.chunks_exact(2)
                .all(|p| p == first)
                .then_some(pack_argb(first[1], first[0], first[0], first[0]))
        }
        ColorType::Rgb8 => {
            let first = data.chunks_exact(3).next()?;
            data.chunks_exact(3)
                .all(|p| p == first)
                .then_some(pack_argb(255, first[0], first[1], first[2]))
        }
        ColorType::Rgba8 => {
            let first = data.chunks_exact(4).next()?;
            data.chunks_exact(4)
                .all(|p| p == first)
                .then_some(pack_argb(first[3], first[0], first[1], first[2]))
        }
    }
}

fn write_vp8l_header(w: &mut BitWriter<'_>, width: u32, height: u32, is_alpha: bool) {
    w.write_bits(0x2f, 8);
    w.write_bits(u64::from(width) - 1, 14);
    w.write_bits(u64::from(height) - 1, 14);
    w.write_bit(is_alpha);
    w.write_bits(0x0, 3);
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
    encode_frame_lossless_with_config(
        out,
        data,
        width,
        height,
        color,
        EncodeConfig::from_params(params),
        implicit_dimensions,
    )
}

pub(crate) fn encode_frame_lossless_with_config(
    out: &mut Vec<u8>,
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
    config: EncodeConfig,
    implicit_dimensions: bool,
) -> Result<(), EncodingError> {
    let (is_alpha, bytes_per_pixel) = match color {
        ColorType::L8 => (false, 1u64),
        ColorType::La8 => (true, 2),
        ColorType::Rgb8 => (false, 3),
        ColorType::Rgba8 => (true, 4),
    };

    assert_eq!(
        (u64::from(width) * u64::from(height)).saturating_mul(bytes_per_pixel),
        data.len() as u64
    );

    if width == 0 || width > 16384 || height == 0 || height > 16384 {
        return Err(EncodingError::InvalidDimensions);
    }

    let header_bytes = if implicit_dimensions { 0 } else { 5 };

    if let Some(uniform_argb) = detect_uniform_pixel(data, color) {
        let uniform_plan = MainStreamPlan::uniform(uniform_argb);
        let body_bits = 1 + uniform_plan.exact_bits.0;
        let total_bytes = header_bytes + body_bits.div_ceil(8) as usize;
        let final_len = out.len() + total_bytes;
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

    let width_usize = width as usize;
    let height_usize = height as usize;
    let argb: Vec<u32> = match color {
        ColorType::L8 => data.iter().map(|&l| pack_argb(255, l, l, l)).collect(),
        ColorType::La8 => data
            .chunks_exact(2)
            .map(|p| pack_argb(p[1], p[0], p[0], p[0]))
            .collect(),
        ColorType::Rgb8 => data
            .chunks_exact(3)
            .map(|p| pack_argb(255, p[0], p[1], p[2]))
            .collect(),
        ColorType::Rgba8 => data
            .chunks_exact(4)
            .map(|p| pack_argb(p[3], p[0], p[1], p[2]))
            .collect(),
    };

    let frame_plan = select_best_transform_plan(argb, width_usize, height_usize, color, config);
    let total_bytes = header_bytes + frame_plan.total_bits.0.div_ceil(8) as usize;
    let final_len = out.len() + total_bytes;
    out.reserve_exact(total_bytes + (final_len & 1));
    let mut w = BitWriter::new(out, total_bytes);
    if !implicit_dimensions {
        write_vp8l_header(&mut w, width, height, is_alpha);
    }
    let body_start = w.bits_written();
    write_transforms(&mut w, &frame_plan.transforms);
    write_main_stream_plan(
        &mut w,
        &frame_plan.pixels,
        &frame_plan.main_plan,
        frame_plan.width,
    );
    debug_assert_eq!(w.bits_written() - body_start, frame_plan.total_bits.0);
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
        stream_tokens_with_cache(argb, &tokens, width, cache.as_mut(), |tok| {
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
        w.write_bits(0x2f, 8);
        w.write_bits(u64::from(width) - 1, 14);
        w.write_bits(u64::from(height) - 1, 14);
        w.write_bit(true);
        w.write_bits(0, 3);
        w.write_bit(false);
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
            let mut first_token = None;
            let mut cache = ColorCache::new(cache_bits);
            let base_tokens = TokenSource::Explicit(base_refs.clone());
            stream_tokens_with_cache(&argb, &base_tokens, width, Some(&mut cache), |tok| {
                if first_token.is_none() {
                    first_token = Some(tok);
                }
            });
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
        let width = 32usize;
        let height = 32usize;
        let size_bits = 2u8;
        let pred_w = 8usize;
        let pred_h = 8usize;

        let row_pattern = [1u8, 2, 1, 1, 2, 2, 1, 2];
        let pred_modes: Vec<u8> = (0..pred_h)
            .flat_map(|_| row_pattern.iter().copied())
            .collect();
        let pred_argb: Vec<u32> = pred_modes
            .iter()
            .map(|&m| pack_argb(255, 0, m, 0))
            .collect();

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
                        1 => expected_argb[idx - 1],
                        2 => expected_argb[idx - width],
                        _ => unreachable!(),
                    }
                };
                expected_argb[idx] = add_pixels(residuals[idx], pred);
            }
        }

        let mut vp8l = Vec::new();
        let mut w = BitWriter::new(&mut vp8l, 0);
        w.write_bits(0x2f, 8);
        w.write_bits((width - 1) as u64, 14);
        w.write_bits((height - 1) as u64, 14);
        w.write_bit(true);
        w.write_bits(0, 3);

        w.write_bit(true);
        w.write_bits(0, 2);
        w.write_bits(u64::from(size_bits - 2), 3);
        write_leaf_stream_plan(&mut w, &pred_argb, &pred_plan, pred_w);

        w.write_bit(false);
        let main_plan = select_best_stream_plan(&residuals, width, 6);
        write_main_stream_plan(&mut w, &residuals, &main_plan, width);
        w.finish();
        let webp = wrap_vp8l_in_riff(&vp8l);
        assert_dual_decode_rgba(&webp, width as u32, height as u32, &expected_argb);
    }
}
