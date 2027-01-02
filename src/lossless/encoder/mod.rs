use crate::{ColorType, EncodingError};

mod bit_writer;
mod cost;
mod huffman;
mod lz77;
mod pixel;
mod stream_plan;

use bit_writer::BitWriter;
use cost::prefix_encode;
use huffman::write_single_symbol_tree;
use lz77::distance_to_plane_code;
use pixel::{argb_alpha, argb_blue, argb_green, argb_red, pack_argb, sub_pixels};
use stream_plan::{
    select_best_stream_plan, stream_tokens, EmittedToken, HuffmanTreeGroup, MainStreamPlan,
};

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

pub(crate) fn write_main_stream_plan(
    w: &mut BitWriter<'_>,
    argb: &[u32],
    plan: &MainStreamPlan,
    width: usize,
) {
    let start_bits = w.bits_written();
    w.write_bit(false); // color cache disabled
    w.write_bit(false); // single Huffman tree group
    plan.trees.write_headers(w);

    if !plan.trees.is_uniform_literal() {
        stream_tokens(argb, &plan.tokens, |tok| {
            write_emitted_token(w, &plan.trees, width, tok);
        });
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
        let total_bytes = header_bytes + (1 + uniform_plan.exact_bits.0).div_ceil(8) as usize;
        let final_len = out.len() + total_bytes;
        out.reserve_exact(total_bytes + (final_len & 1));
        let mut w = BitWriter::new(out, total_bytes);
        if !implicit_dimensions {
            w.write_bits(0x2f, 8);
            w.write_bits(u64::from(width) - 1, 14);
            w.write_bits(u64::from(height) - 1, 14);
            w.write_bit(is_alpha);
            w.write_bits(0x0, 3);
        }
        w.write_bit(false); // transforms done
        write_main_stream_plan(&mut w, &[], &uniform_plan, width as usize);
        w.finish();
        debug_assert_eq!(out.len(), final_len);
        return Ok(());
    }

    let width_usize = width as usize;
    let height_usize = height as usize;
    let mut argb: Vec<u32> = match color {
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

    for p in &mut argb {
        let g = argb_green(*p);
        let r = argb_red(*p).wrapping_sub(g);
        let b = argb_blue(*p).wrapping_sub(g);
        *p = pack_argb(argb_alpha(*p), r, g, b);
    }

    if params.use_predictor_transform {
        for y in (1..height_usize).rev() {
            let row = y * width_usize;
            for x in 0..width_usize {
                argb[row + x] = sub_pixels(argb[row + x], argb[row - width_usize + x]);
            }
        }
        for x in (1..width_usize).rev() {
            argb[x] = sub_pixels(argb[x], argb[x - 1]);
        }
        argb[0] = sub_pixels(argb[0], 0xff00_0000);
    }

    let plan = select_best_stream_plan(&argb, width_usize);
    let transform_bits: u64 =
        3 + if params.use_predictor_transform {
            6 + 1 + 11 + 16
        } else {
            0
        } + 1;
    let total_bytes = header_bytes + (transform_bits + plan.exact_bits.0).div_ceil(8) as usize;
    let final_len = out.len() + total_bytes;
    out.reserve_exact(total_bytes + (final_len & 1));
    let mut w = BitWriter::new(out, total_bytes);

    if !implicit_dimensions {
        w.write_bits(0x2f, 8); // signature
        w.write_bits(u64::from(width) - 1, 14);
        w.write_bits(u64::from(height) - 1, 14);

        w.write_bit(is_alpha); // alpha used
        w.write_bits(0x0, 3); // version
    }

    // subtract green transform
    w.write_bits(0b101, 3);

    // predictor transform
    if params.use_predictor_transform {
        w.write_bits(0b111001, 6);
        w.write_bit(false); // no color cache
        write_single_symbol_tree(&mut w, 2);
        for _ in 0..4 {
            write_single_symbol_tree(&mut w, 0);
        }
    }

    // transforms done
    w.write_bit(false);

    write_main_stream_plan(&mut w, &argb, &plan, width_usize);
    w.finish();
    debug_assert_eq!(out.len(), final_len);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::lz77::{
        find_box_lz77_refs_into, find_lz77_refs_into, find_rle_refs_into, BackwardRefs,
        SlidingHashChain, TokenSource, MAX_SPECULATIVE_TOKENS, STANDARD_MAX_CHAIN,
    };
    use super::stream_plan::{select_best_stream_plan, HistogramSet, SerializedBits};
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

    fn build_plan_from_refs(argb: &[u32], refs: BackwardRefs, width: usize) -> MainStreamPlan {
        let tokens = TokenSource::Explicit(refs);
        let mut hist = HistogramSet::new();
        stream_tokens(argb, &tokens, |tok| hist.add_emitted(tok, width));
        let (trees, exact_bits) = hist.build_trees_with_exact_cost();
        MainStreamPlan {
            tokens,
            trees,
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
            let plan = build_plan_from_refs(&argb, refs.clone(), width);
            let webp = build_raw_vp8l_from_plan(&argb, width as u32, height as u32, &plan);
            assert_dual_decode_rgba(&webp, width as u32, height as u32, &argb);
        }
    }

    #[test]
    fn dual_decoder_uniform_zero_payload_image() {
        let width = 64u32;
        let height = 64u32;
        let argb = vec![pack_argb(200, 17, 42, 99); (width * height) as usize];
        let plan = select_best_stream_plan(&argb, width as usize);
        assert_eq!(plan.tokens, TokenSource::Uniform);
        let webp = build_raw_vp8l_from_plan(&argb, width, height, &plan);
        assert_dual_decode_rgba(&webp, width, height, &argb);
    }
}
