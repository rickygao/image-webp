use std::io::{self, Write};

use crate::{ColorType, EncodingError};

mod backward_refs;
mod bit_writer;
mod color_cache;
mod cost;
mod huffman;

use backward_refs::{
    argb_alpha, argb_blue, argb_green, argb_red, distance_to_plane_code, pack_argb,
    select_best_stream_plan, BestStreamPlan, Token, NUM_GREEN_AND_LENGTH_CODES,
};
use bit_writer::BitWriter;
use color_cache::MAX_COLOR_CACHE_BITS;
use cost::prefix_encode;
use huffman::write_single_symbol_tree;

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

#[inline(always)]
const fn sub_pixels(a: u32, b: u32) -> u32 {
    pack_argb(
        argb_alpha(a).wrapping_sub(argb_alpha(b)),
        argb_red(a).wrapping_sub(argb_red(b)),
        argb_green(a).wrapping_sub(argb_green(b)),
        argb_blue(a).wrapping_sub(argb_blue(b)),
    )
}

/// Encodes a VP8L image stream (either the main ARGB image or a transform/entropy sub-image)
/// using backward references, adaptive color cache, and RFC 9649 prefix codes.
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
    let plan = select_best_stream_plan(argb, width, use_distance_map, max_cache_bits);
    write_image_stream_plan(w, &plan, width, is_argb_img, use_distance_map)
}

/// Serializes a compiled `BestStreamPlan` (color cache header, optional meta-Huffman flag,
/// 5 prefix trees, and token bitstream) to `w`.
pub(crate) fn write_image_stream_plan<W: Write>(
    w: &mut BitWriter<W>,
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

    // Meta-Huffman flag (present only on the main ARGB image stream per RFC 9649 Section 3.5)
    if is_argb_img {
        w.write_bit(false)?;
    }

    // Write the 5 prefix code headers: Green+Len+Cache, Red, Blue, Alpha, Distance
    plan.trees.green.write_header(w)?;
    plan.trees.red.write_header(w)?;
    plan.trees.blue.write_header(w)?;
    plan.trees.alpha.write_header(w)?;
    plan.trees.dist.write_header(w)?;

    let green = &plan.trees.green;
    let red = &plan.trees.red;
    let blue = &plan.trees.blue;
    let alpha = &plan.trees.alpha;
    let dist_tree = &plan.trees.dist;

    for &tok in &plan.refs.tokens {
        match tok {
            Token::Literal(argb) => {
                let (cg, lg) = green.encode(usize::from(argb_green(argb)));
                let (cr, lr) = red.encode(usize::from(argb_red(argb)));
                let (cb, lb) = blue.encode(usize::from(argb_blue(argb)));
                let (ca, la) = alpha.encode(usize::from(argb_alpha(argb)));

                let bits = u64::from(cg)
                    | (u64::from(cr) << lg)
                    | (u64::from(cb) << (lg + lr))
                    | (u64::from(ca) << (lg + lr + lb));
                w.write_bits(bits, lg + lr + lb + la)?;
            }
            Token::CacheIdx(idx) => {
                let (c, l) = green.encode(NUM_GREEN_AND_LENGTH_CODES + usize::from(idx));
                w.write_bits(u64::from(c), l)?;
            }
            Token::Copy { len, dist } => {
                let (len_sym, len_eb, len_ev) = prefix_encode(u32::from(len));
                let (cg, lg) = green.encode(256 + usize::from(len_sym));

                let plane_code = distance_to_plane_code(width, dist as usize, use_distance_map);
                let (dist_sym, dist_eb, dist_ev) = prefix_encode(plane_code);
                let (cd, ld) = dist_tree.encode(usize::from(dist_sym));

                // Max total bits: 15 (len) + 10 (len extra) + 15 (dist) + 18 (dist extra) = 58 <= 64.
                let bits = u64::from(cg)
                    | (u64::from(len_ev) << lg)
                    | (u64::from(cd) << (lg + len_eb))
                    | (u64::from(dist_ev) << (lg + len_eb + ld));
                w.write_bits(bits, lg + len_eb + ld + dist_eb)?;
            }
        }
    }

    Ok(())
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

    // Subtract green transform
    w.write_bits(0b101, 3)?;

    // Predictor transform (single global Top predictor mode 2 in Phase 2)
    if params.use_predictor_transform {
        w.write_bits(0b111001, 6)?;
        w.write_bit(false)?; // no color cache
        write_single_symbol_tree(w, 2)?;
        for _ in 0..4 {
            write_single_symbol_tree(w, 0)?;
        }
    }

    // Transforms done
    w.write_bit(false)?;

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

    // Apply subtract green transform
    for p in &mut pixels {
        let g = argb_green(*p);
        let r = argb_red(*p).wrapping_sub(g);
        let b = argb_blue(*p).wrapping_sub(g);
        *p = pack_argb(argb_alpha(*p), r, g, b);
    }

    // Apply predictor transform (mode 2 = Top; row 0 = Left; (0,0) = 0xff00_0000)
    if params.use_predictor_transform {
        let w_usize = width as usize;
        let h_usize = height as usize;
        for y in (1..h_usize).rev() {
            let (prev_rows, curr_rows) = pixels.split_at_mut(y * w_usize);
            let prev_row = &prev_rows[(y - 1) * w_usize..];
            let curr_row = &mut curr_rows[..w_usize];
            for (c, &p) in curr_row.iter_mut().zip(prev_row.iter()) {
                *c = sub_pixels(*c, p);
            }
        }
        for x in (1..w_usize).rev() {
            pixels[x] = sub_pixels(pixels[x], pixels[x - 1]);
        }
        pixels[0] = sub_pixels(pixels[0], pack_argb(255, 0, 0, 0));
    }

    encode_image_stream(
        w,
        &pixels,
        width as usize,
        height as usize,
        true,
        MAX_COLOR_CACHE_BITS,
    )?;

    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::backward_refs::{
        apply_color_cache, find_lz77_refs, find_rle_refs, HashChain, HistogramSet, Token,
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

    fn build_raw_vp8l_from_plan(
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
            write_image_stream_plan(&mut w, plan, width as usize, true, use_distance_map).unwrap();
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
        let chain = HashChain::build(&argb);
        let base_refs = find_lz77_refs(&argb, width, &chain, true, 64, false);

        for cache_bits in 1..=MAX_COLOR_CACHE_BITS {
            let cached_refs = apply_color_cache(&argb, &base_refs, cache_bits, width, true);
            // Pixel 0 is 0x0000_0000 and must NEVER be emitted as a cache lookup.
            assert_eq!(cached_refs.tokens[0], Token::Literal(0x0000_0000));

            let hist = HistogramSet::from_refs(&cached_refs, cache_bits, width, true);
            let (trees, _) = hist.build_trees_with_exact_cost(cache_bits);
            let plan = BestStreamPlan {
                refs: cached_refs,
                cache_bits,
                trees,
            };

            let webp = build_raw_vp8l_from_plan(width as u32, height as u32, &plan, true);
            assert_dual_decode_rgba(&webp, width as u32, height as u32, &argb);
        }
    }

    #[test]
    fn dual_decoder_each_lz77_mode_individually() {
        let width = 48usize;
        let height = 32usize;
        let argb = make_zero_leading_test_argb(width, height);
        let chain = HashChain::build(&argb);

        let mode_refs = [
            find_rle_refs(&argb),
            find_lz77_refs(&argb, width, &chain, true, 32, false),
            find_lz77_refs(&argb, width, &chain, true, 16, true),
        ];

        for refs in &mode_refs {
            for cache_bits in [0u8, 6u8] {
                let final_refs = if cache_bits > 0 {
                    apply_color_cache(&argb, refs, cache_bits, width, true)
                } else {
                    refs.clone()
                };
                let hist = HistogramSet::from_refs(&final_refs, cache_bits, width, true);
                let (trees, _) = hist.build_trees_with_exact_cost(cache_bits);
                let plan = BestStreamPlan {
                    refs: final_refs,
                    cache_bits,
                    trees,
                };
                let webp = build_raw_vp8l_from_plan(width as u32, height as u32, &plan, true);
                assert_dual_decode_rgba(&webp, width as u32, height as u32, &argb);
            }
        }
    }

    #[test]
    fn dual_decoder_subimage_stream_via_predictor_transform() {
        // Verify `encode_image_stream(..., is_argb_img = false, ...)` encodes a multi-block
        // predictor transform sub-image cleanly for BOTH image-webp and libwebp.
        let width = 16u32;
        let height = 16u32;
        let size_bits = 2u8; // 4x4 blocks -> 4x4 predictor sub-image (16 pixels)
        let pred_w = 4usize;
        let pred_h = 4usize;
        // All predictor modes = 0 (black predictor) or 2 (top) encoded as green channel in sub-image.
        // Using mode 0 everywhere means residuals equal raw pixels for y > 0, x > 0!
        // Use mode 2 (Top) across all 16 blocks so we can compute exact residuals simply.
        let pred_argb: Vec<u32> = (0..pred_w * pred_h)
            .map(|i| pack_argb(255, 0, if i % 2 == 0 { 2 } else { 1 }, 0))
            .collect();

        // Build simple constant-0 residual image and verify both decoders agree on reconstructed pixels!
        let residuals = vec![pack_argb(0, 1, 2, 3); (width * height) as usize];

        let mut vp8l = Vec::new();
        {
            let mut w = BitWriter::new(&mut vp8l);
            w.write_bits(0x2f, 8).unwrap();
            w.write_bits(u64::from(width) - 1, 14).unwrap();
            w.write_bits(u64::from(height) - 1, 14).unwrap();
            w.write_bit(true).unwrap();
            w.write_bits(0, 3).unwrap();

            // Transform present (1), type = 0 (predictor, 2 bits), size_bits - 2 = 0 (3 bits)
            w.write_bit(true).unwrap();
            w.write_bits(0, 2).unwrap();
            w.write_bits(u64::from(size_bits - 2), 3).unwrap();
            // Encode predictor sub-image using `encode_image_stream(..., is_argb_img = false, ...)`
            encode_image_stream(&mut w, &pred_argb, pred_w, pred_h, false, 4).unwrap();

            // End of transforms
            w.write_bit(false).unwrap();
            // Main ARGB image stream
            encode_image_stream(&mut w, &residuals, width as usize, height as usize, true, 4)
                .unwrap();
            w.flush().unwrap();
        }
        let webp = wrap_vp8l_in_riff(&vp8l);

        // Both decoders must succeed and produce bit-identical decoded pixels.
        let mut dec = crate::WebPDecoder::new(Cursor::new(&webp)).unwrap();
        let mut ours = vec![0u8; (width * height * 4) as usize];
        dec.read_image(&mut ours).unwrap();

        let libwebp_img = webp::Decoder::new(&webp)
            .decode()
            .expect("libwebp failed to decode sub-image stream");
        assert_eq!(ours.as_slice(), &*libwebp_img);
    }
}
