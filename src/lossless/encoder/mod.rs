use std::io::{self, Write};

use crate::{ColorType, EncodingError};

mod bit_writer;
mod color_cache;
mod config;
mod cost;
mod huffman;
mod lz77;
mod meta_huffman;
mod optimal_dp;
mod stream_plan;
mod transforms;

use bit_writer::BitWriter;
use color_cache::ColorCache;
use config::EncodeConfig;
use cost::prefix_encode;
use lz77::{
    argb_alpha, argb_blue, argb_green, argb_red, distance_to_plane_code, pack_argb,
    NUM_GREEN_AND_LENGTH_CODES,
};
use stream_plan::{
    stream_refs_with_cache, BestStreamPlan, EmittedToken, EntropyCoding, HuffmanTreeGroup,
};
use transforms::{select_best_transform_plan, write_transforms};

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

/// Encodes a VP8L image stream (either the main ARGB image or a transform/entropy sub-image)
/// using backward references, adaptive color cache, and RFC 9649 prefix codes.
#[cfg(test)]
pub(crate) fn encode_image_stream<W: Write>(
    w: &mut BitWriter<W>,
    argb: &[u32],
    width: usize,
    height: usize,
    is_argb_img: bool,
    max_cache_bits: u8,
) -> io::Result<()> {
    debug_assert_eq!(width * height, argb.len());
    let use_distance_map = is_argb_img;
    let plan = stream_plan::select_best_stream_plan(argb, width, use_distance_map, max_cache_bits);
    write_image_stream_plan(w, argb, &plan, width, is_argb_img, use_distance_map)
}

#[inline]
fn write_emitted_token<W: Write>(
    w: &mut BitWriter<W>,
    group: &HuffmanTreeGroup,
    width: usize,
    use_distance_map: bool,
    tok: EmittedToken,
) -> io::Result<()> {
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
            w.write_bits(bits, lg + lr + lb + la)
        }
        EmittedToken::CacheIdx(idx) => {
            let (c, l) = group
                .green
                .encode(NUM_GREEN_AND_LENGTH_CODES + usize::from(idx));
            w.write_bits(u64::from(c), l)
        }
        EmittedToken::Copy { len, dist } => {
            let (len_sym, len_eb, len_ev) = prefix_encode(u32::from(len));
            let (cg, lg) = group.green.encode(256 + usize::from(len_sym));

            let plane_code = distance_to_plane_code(width, dist as usize, use_distance_map);
            let (dist_sym, dist_eb, dist_ev) = prefix_encode(plane_code);
            let (cd, ld) = group.dist.encode(usize::from(dist_sym));

            // Max total bits: 15 (len) + 10 (len extra) + 15 (dist) + 18 (dist extra) = 58 <= 64.
            let bits = u64::from(cg)
                | (u64::from(len_ev) << lg)
                | (u64::from(cd) << (lg + len_eb))
                | (u64::from(dist_ev) << (lg + len_eb + ld));
            w.write_bits(bits, lg + len_eb + ld + dist_eb)
        }
    }
}

/// Serializes a compiled `BestStreamPlan` (color cache header, optional meta-Huffman header and
/// entropy sub-image, prefix trees, and on-the-fly cached token bitstream) to `w`.
pub(crate) fn write_image_stream_plan<W: Write>(
    w: &mut BitWriter<W>,
    argb: &[u32],
    plan: &BestStreamPlan,
    width: usize,
    is_argb_img: bool,
    use_distance_map: bool,
) -> io::Result<()> {
    // Color cache header
    if plan.cache_bits > 0 {
        w.write_bit(true)?;
        w.write_bits(u64::from(plan.cache_bits), 4)?;
    } else {
        w.write_bit(false)?;
    }

    match &plan.coding {
        EntropyCoding::Single(trees) => {
            if is_argb_img {
                w.write_bit(false)?;
            }
            trees.green.write_header(w)?;
            trees.red.write_header(w)?;
            trees.blue.write_header(w)?;
            trees.alpha.write_header(w)?;
            trees.dist.write_header(w)?;

            if plan.cache_bits == 0 && trees.is_uniform_literal() {
                return Ok(());
            }

            let mut cache = (plan.cache_bits > 0).then(|| ColorCache::new(plan.cache_bits));
            stream_refs_with_cache(
                argb,
                &plan.refs,
                plan.cache_bits,
                width,
                use_distance_map,
                cache.as_mut(),
                |tok| write_emitted_token(w, trees, width, use_distance_map, tok),
            )
        }
        EntropyCoding::Meta(meta) => {
            debug_assert!(is_argb_img);
            w.write_bit(true)?;
            w.write_bits(u64::from(meta.huffman_bits - 2), 3)?;
            write_image_stream_plan(
                w,
                &meta.entropy_image_data,
                &meta.entropy_image_plan,
                meta.block_width,
                false,
                false,
            )?;

            for group in &meta.groups {
                group.green.write_header(w)?;
                group.red.write_header(w)?;
                group.blue.write_header(w)?;
                group.alpha.write_header(w)?;
                group.dist.write_header(w)?;
            }

            let huffman_bits = meta.huffman_bits;
            let block_width = meta.block_width;
            let mut x = 0usize;
            let mut y = 0usize;
            let mut cache = (plan.cache_bits > 0).then(|| ColorCache::new(plan.cache_bits));

            stream_refs_with_cache(
                argb,
                &plan.refs,
                plan.cache_bits,
                width,
                use_distance_map,
                cache.as_mut(),
                |tok| {
                    let tile_idx = (y >> huffman_bits) * block_width + (x >> huffman_bits);
                    let group = &meta.groups[usize::from(meta.tile_to_group[tile_idx])];
                    write_emitted_token(w, group, width, use_distance_map, tok)?;
                    match tok {
                        EmittedToken::Literal(_) | EmittedToken::CacheIdx(_) => {
                            x += 1;
                            if x == width {
                                x = 0;
                                y += 1;
                            }
                        }
                        EmittedToken::Copy { len, .. } => {
                            x += usize::from(len);
                            if x >= width {
                                y += x / width;
                                x %= width;
                            }
                        }
                    }
                    Ok(())
                },
            )
        }
    }
}

/// Encode image data losslessly with the indicated color type.
///
/// # Panics
///
/// Panics if the image data is not of the indicated dimensions.
pub(crate) fn encode_frame_lossless<W: Write>(
    writer: W,
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
    params: EncoderParams,
    implicit_dimensions: bool,
) -> Result<(), EncodingError> {
    encode_frame_lossless_with_config(
        writer,
        data,
        width,
        height,
        color,
        EncodeConfig::from_params(params),
        implicit_dimensions,
    )
}

/// Internal lossless frame entry point parameterized by orthogonal [`EncodeConfig`].
pub(crate) fn encode_frame_lossless_with_config<W: Write>(
    writer: W,
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
    config: EncodeConfig,
    implicit_dimensions: bool,
) -> Result<(), EncodingError> {
    let w = &mut BitWriter::new(writer);

    let (is_alpha, bytes_per_pixel) = match color {
        ColorType::L8 => (false, 1),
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

    if !implicit_dimensions {
        w.write_bits(0x2f, 8)?; // signature
        w.write_bits(u64::from(width) - 1, 14)?;
        w.write_bits(u64::from(height) - 1, 14)?;

        w.write_bit(is_alpha)?; // alpha used
        w.write_bits(0x0, 3)?; // version
    }

    // Pack input pixels into endian-independent 0xAARRGGBB u32s
    let mut pixels: Vec<u32> = match color {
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

    if !config.exact && is_alpha {
        for p in &mut pixels {
            if argb_alpha(*p) == 0 {
                *p = 0;
            }
        }
    }

    let plan = select_best_transform_plan(pixels, width as usize, height as usize, color, config);

    write_transforms(w, &plan.transforms)?;
    write_image_stream_plan(w, &plan.pixels, &plan.main_plan, plan.width, true, true)?;

    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;
    use std::io::Cursor;

    use super::color_cache::MAX_COLOR_CACHE_BITS;
    use super::lz77::{
        find_lz77_refs_into, find_rle_refs_into, BackwardRefs, RefToken, SlidingHashChain,
        BOX_MAX_CHAIN, STANDARD_MAX_CHAIN,
    };
    use super::stream_plan::{select_best_stream_plan, HistogramSet};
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
        use_distance_map: bool,
    ) -> BestStreamPlan {
        let mut hist = HistogramSet::new(cache_bits);
        let mut cache = (cache_bits > 0).then(|| ColorCache::new(cache_bits));
        let Ok(()) = stream_refs_with_cache::<Infallible, _>(
            argb,
            &refs,
            cache_bits,
            width,
            use_distance_map,
            cache.as_mut(),
            |tok| {
                hist.add_emitted(tok, width, use_distance_map);
                Ok(())
            },
        );
        let (trees, exact_bits) = hist.build_trees_with_exact_cost(cache_bits);
        BestStreamPlan {
            refs,
            cache_bits,
            coding: EntropyCoding::Single(Box::new(trees)),
            exact_stream_bits: exact_bits + 1 + u64::from(use_distance_map),
        }
    }

    fn build_raw_vp8l_from_plan(
        argb: &[u32],
        width: u32,
        height: u32,
        plan: &BestStreamPlan,
        use_distance_map: bool,
    ) -> Vec<u8> {
        let mut vp8l = Vec::new();
        {
            let mut w = BitWriter::new(&mut vp8l);
            w.write_bits(0x2f, 8).unwrap();
            w.write_bits(u64::from(width) - 1, 14).unwrap();
            w.write_bits(u64::from(height) - 1, 14).unwrap();
            w.write_bit(true).unwrap(); // alpha used
            w.write_bits(0, 3).unwrap(); // version
            w.write_bit(false).unwrap(); // no transforms
            write_image_stream_plan(&mut w, argb, plan, width as usize, true, use_distance_map)
                .unwrap();
            w.flush().unwrap();
        }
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
        find_lz77_refs_into(
            &argb,
            width,
            &mut chain,
            true,
            STANDARD_MAX_CHAIN,
            false,
            &mut base_refs,
        );

        for cache_bits in 1..=MAX_COLOR_CACHE_BITS {
            // Confirm pixel 0 (0x0000_0000) is NEVER emitted as a cache lookup.
            let mut first_token = None;
            let mut cache = ColorCache::new(cache_bits);
            let Ok(()) = stream_refs_with_cache::<Infallible, _>(
                &argb,
                &base_refs,
                cache_bits,
                width,
                true,
                Some(&mut cache),
                |tok| {
                    if first_token.is_none() {
                        first_token = Some(tok);
                    }
                    Ok(())
                },
            );
            assert_eq!(first_token, Some(EmittedToken::Literal(0x0000_0000)));

            let plan = build_plan_from_refs(&argb, base_refs.clone(), cache_bits, width, true);
            let webp = build_raw_vp8l_from_plan(&argb, width as u32, height as u32, &plan, true);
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
        find_lz77_refs_into(
            &argb,
            width,
            &mut chain,
            true,
            STANDARD_MAX_CHAIN,
            false,
            &mut lz77,
        );
        let mut box_refs = BackwardRefs::default();
        find_lz77_refs_into(
            &argb,
            width,
            &mut chain,
            true,
            BOX_MAX_CHAIN,
            true,
            &mut box_refs,
        );

        for refs in [&rle, &lz77, &box_refs] {
            for cache_bits in [0u8, 6u8] {
                let plan = build_plan_from_refs(&argb, refs.clone(), cache_bits, width, true);
                let webp =
                    build_raw_vp8l_from_plan(&argb, width as u32, height as u32, &plan, true);
                assert_dual_decode_rgba(&webp, width as u32, height as u32, &argb);
            }
        }
    }

    #[test]
    fn dual_decoder_uniform_zero_payload_image() {
        let width = 64u32;
        let height = 64u32;
        let argb = vec![pack_argb(200, 17, 42, 99); (width * height) as usize];
        let plan = select_best_stream_plan(&argb, width as usize, true, MAX_COLOR_CACHE_BITS);
        assert_eq!(plan.cache_bits, 0);
        assert_eq!(plan.refs.tokens, vec![RefToken::Literals(width * height)]);
        let webp = build_raw_vp8l_from_plan(&argb, width, height, &plan, true);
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
        let plan = build_plan_from_refs(&argb, refs, 1, width as usize, true);
        let webp = build_raw_vp8l_from_plan(&argb, width, height, &plan, true);
        assert_dual_decode_rgba(&webp, width, height, &argb);
    }

    #[test]
    fn dual_decoder_subimage_stream_via_predictor_transform() {
        // Verify `encode_image_stream(..., is_argb_img = false, ...)` emits real unmapped
        // backward copies (`use_distance_map = false`) on a repeating 8x8 predictor sub-image
        // and that asymmetric residuals (Left vs Top) decode to the exact independent ground truth
        // in BOTH image-webp and libwebp.
        let width = 32usize;
        let height = 32usize;
        let size_bits = 2u8; // 4x4 blocks -> 8x8 predictor sub-image (64 pixels)
        let pred_w = 8usize;
        let pred_h = 8usize;

        // Repeating 4-block pattern `[1 (Left), 2 (Top), 1, 2]` across all 64 predictor entries.
        let pred_modes: Vec<u8> = (0..pred_w * pred_h)
            .map(|i| if (i % 4) % 2 == 0 { 1 } else { 2 })
            .collect();
        let pred_argb: Vec<u32> = pred_modes
            .iter()
            .map(|&m| pack_argb(255, 0, m, 0))
            .collect();

        // Confirm the sub-image plan actually emits unmapped backward copies (`dist + 120`).
        let pred_plan = select_best_stream_plan(&pred_argb, pred_w, false, 4);
        assert!(
            pred_plan
                .refs
                .tokens
                .iter()
                .any(|t| matches!(t, RefToken::Copy { .. })),
            "expected repeating predictor sub-image to emit unmapped backward copies"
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

        // Independently compute expected decoded ARGB ground truth per RFC 9649 Section 3.3.1.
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
        {
            let mut w = BitWriter::new(&mut vp8l);
            w.write_bits(0x2f, 8).unwrap();
            w.write_bits((width - 1) as u64, 14).unwrap();
            w.write_bits((height - 1) as u64, 14).unwrap();
            w.write_bit(true).unwrap();
            w.write_bits(0, 3).unwrap();

            // Transform present (1), type = 0 (predictor, 2 bits), size_bits - 2 = 0 (3 bits)
            w.write_bit(true).unwrap();
            w.write_bits(0, 2).unwrap();
            w.write_bits(u64::from(size_bits - 2), 3).unwrap();
            write_image_stream_plan(&mut w, &pred_argb, &pred_plan, pred_w, false, false).unwrap();

            // End of transforms
            w.write_bit(false).unwrap();
            // Main ARGB image stream
            encode_image_stream(&mut w, &residuals, width, height, true, 4).unwrap();
            w.flush().unwrap();
        }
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
                l8.push(g);
                l8_expected_rgb.extend_from_slice(&[g, g, g]);
                la8.extend_from_slice(&[g, a]);
                la8_expected_rgba.extend_from_slice(&[g, g, g, a]);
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

            // Verify `implicit_dimensions = true` (VP8 ALPH chunk) roundtrip on L8 alpha plane.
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
            let mut dec = crate::lossless::LosslessDecoder::new(Cursor::new(&alph));
            let mut alph_out = vec![0u8; (width * height * 4) as usize];
            dec.decode_frame(width, height, true, &mut alph_out)
                .unwrap();
            for (chunk, &expected_g) in alph_out.chunks_exact(4).zip(l8.iter()) {
                assert_eq!(chunk[1], expected_g);
            }
        }

        // Verify `exact = false` zeros RGB under A == 0, reduces size, preserves all A > 0 pixels
        // bit-exact, and decodes identically in both image-webp and libwebp.
        let mut cfg_exact = EncodeConfig::high();
        cfg_exact.exact = true;
        let mut cfg_non_exact = cfg_exact;
        cfg_non_exact.exact = false;

        let mut vp8l_ex = Vec::new();
        encode_frame_lossless_with_config(
            &mut vp8l_ex,
            &rgba8,
            width,
            height,
            ColorType::Rgba8,
            cfg_exact,
            false,
        )
        .unwrap();
        let mut vp8l_nx = Vec::new();
        encode_frame_lossless_with_config(
            &mut vp8l_nx,
            &rgba8,
            width,
            height,
            ColorType::Rgba8,
            cfg_non_exact,
            false,
        )
        .unwrap();

        assert!(
            vp8l_nx.len() < vp8l_ex.len(),
            "exact=false ({} B) must be smaller than exact=true ({} B) on noisy transparent RGBA",
            vp8l_nx.len(),
            vp8l_ex.len()
        );

        let webp_nx = wrap_vp8l_in_riff(&vp8l_nx);
        let mut dec = crate::WebPDecoder::new(Cursor::new(&webp_nx)).unwrap();
        let mut ours = vec![0u8; rgba8.len()];
        dec.read_image(&mut ours).unwrap();
        let lw = webp::Decoder::new(&webp_nx)
            .decode()
            .expect("libwebp failed on exact=false");
        assert_eq!(ours.as_slice(), &*lw, "image-webp and libwebp must agree");
        for (dec_px, orig_px) in ours.chunks_exact(4).zip(rgba8.chunks_exact(4)) {
            if orig_px[3] > 0 {
                assert_eq!(dec_px, orig_px, "visible pixel (A > 0) must be bit-exact");
            } else {
                assert_eq!(dec_px, [0, 0, 0, 0], "transparent pixel must be zeroed");
            }
        }
    }

    #[test]
    #[ignore = "run in release mode: cargo test --release --lib benchmark_phase4_profiles_vs_libwebp -- --ignored --nocapture"]
    fn benchmark_phase4_profiles_vs_libwebp() {
        use std::time::Instant;

        let refs = [
            "gallery1/1.png",
            "gallery1/2.png",
            "gallery1/3.png",
            "gallery1/4.png",
            "gallery1/5.png",
            "gallery2/1_webp_ll.png",
            "gallery2/2_webp_ll.png",
            "gallery2/3_webp_ll.png",
            "gallery2/4_webp_ll.png",
            "gallery2/5_webp_ll.png",
            "gallery2/1_webp_a.png",
            "gallery2/2_webp_a.png",
            "gallery2/3_webp_a.png",
            "gallery2/4_webp_a.png",
            "gallery2/5_webp_a.png",
            "regression/color_index.png",
            "regression/dark.png",
            "regression/lossless_indexed_1bit_palette.png",
            "regression/lossless_indexed_2bit_palette.png",
            "regression/lossless_indexed_4bit_palette.png",
            "regression/tiny.png",
            "animated/dispose_background-6.png",
            "animated/random_lossless-1.png",
        ];

        let mut high_nx = EncodeConfig::high();
        high_nx.exact = false;
        let mut best_nx = EncodeConfig::best();
        best_nx.exact = false;
        let profiles = [
            ("Balanced", EncodeConfig::balanced()),
            ("High", EncodeConfig::high()),
            ("Best", EncodeConfig::best()),
            ("High(nx)", high_nx),
            ("Best(nx)", best_nx),
        ];

        let mut totals_b = [0usize; 5];
        let mut totals_ms = [0.0f64; 5];
        let mut lw6_ex = 0usize;
        let mut lw6_nx = 0usize;
        let mut total_mp = 0.0f64;

        for &rel in &refs {
            let contents = std::fs::read(format!("tests/reference/{rel}")).unwrap();
            let mut dec = png::Decoder::new(Cursor::new(contents))
                .read_info()
                .unwrap();
            let mut data = vec![0u8; dec.output_buffer_size()];
            let info = dec.next_frame(&mut data).unwrap();
            data.truncate(info.buffer_size());
            let color = match info.color_type {
                png::ColorType::Rgb => ColorType::Rgb8,
                png::ColorType::Rgba => ColorType::Rgba8,
                png::ColorType::Grayscale => ColorType::L8,
                png::ColorType::GrayscaleAlpha => ColorType::La8,
                other => panic!("unsupported png color {other:?}"),
            };
            total_mp += f64::from(info.width) * f64::from(info.height) / 1e6;

            for (idx, &(_, cfg)) in profiles.iter().enumerate() {
                let mut vp8l = Vec::new();
                let t0 = Instant::now();
                encode_frame_lossless_with_config(
                    &mut vp8l,
                    &data,
                    info.width,
                    info.height,
                    color,
                    cfg,
                    false,
                )
                .unwrap();
                totals_ms[idx] += t0.elapsed().as_secs_f64() * 1000.0;
                let webp = wrap_vp8l_in_riff(&vp8l);
                totals_b[idx] += webp.len();

                let mut d = crate::WebPDecoder::new(Cursor::new(&webp)).unwrap();
                let bpp = if matches!(color, ColorType::La8 | ColorType::Rgba8) {
                    4
                } else {
                    3
                };
                let mut ours = vec![0u8; (info.width as usize) * (info.height as usize) * bpp];
                d.read_image(&mut ours).unwrap();
                let lw = webp::Decoder::new(&webp).decode().unwrap();
                assert_eq!(ours.as_slice(), &*lw, "mismatch on {rel}");
            }

            let has_alpha = matches!(color, ColorType::La8 | ColorType::Rgba8);
            let expanded: Vec<u8> = match color {
                ColorType::L8 => data.iter().flat_map(|&l| [l, l, l]).collect(),
                ColorType::La8 => data
                    .chunks_exact(2)
                    .flat_map(|p| [p[0], p[0], p[0], p[1]])
                    .collect(),
                ColorType::Rgb8 | ColorType::Rgba8 => data,
            };
            for (exact, acc) in [(true, &mut lw6_ex), (false, &mut lw6_nx)] {
                let mut cfg = webp::WebPConfig::new().unwrap();
                cfg.lossless = 1;
                cfg.exact = i32::from(exact);
                cfg.method = 4;
                cfg.quality = 75.0;
                let enc = if has_alpha {
                    webp::Encoder::from_rgba(&expanded, info.width, info.height)
                } else {
                    webp::Encoder::from_rgb(&expanded, info.width, info.height)
                };
                *acc += enc.encode_advanced(&cfg).unwrap().len();
            }
        }

        println!("23-PNG Reference Corpus ({total_mp:.2} MP):");
        for (i, &(name, _)) in profiles.iter().enumerate() {
            let base = if name.ends_with("(nx)") {
                lw6_nx
            } else {
                lw6_ex
            };
            println!(
                "- {name:<10}: {:>9} B ({:.4}x vs libwebp z6) | {:>7.1} ms ({:.2} MP/s)",
                totals_b[i],
                totals_b[i] as f64 / base as f64,
                totals_ms[i],
                total_mp / (totals_ms[i] / 1000.0)
            );
        }
    }
}
