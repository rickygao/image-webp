use std::io::{self, Write};
use std::slice::ChunksExact;

use crate::{ColorType, EncodingError};

mod bit_writer;
mod cost;
mod huffman;

use bit_writer::BitWriter;
use cost::prefix_encode;
use huffman::{write_single_symbol_tree, HuffmanCode};

#[inline(always)]
fn count_run(
    pixel: &[u8],
    it: &mut std::iter::Peekable<ChunksExact<u8>>,
    frequencies1: &mut [u32; 280],
) {
    let mut run_length = 0u32;
    while run_length < 4096 && it.peek() == Some(&pixel) {
        run_length += 1;
        it.next();
    }
    if run_length > 0 {
        let (prefix_code, _, _) = prefix_encode(run_length);
        frequencies1[256 + usize::from(prefix_code)] += 1;
    }
}

#[inline(always)]
fn write_run<W: Write>(
    w: &mut BitWriter<W>,
    pixel: &[u8],
    it: &mut std::iter::Peekable<ChunksExact<u8>>,
    codes1: &[u16; 280],
    lengths1: &[u8; 280],
) -> io::Result<()> {
    let mut run_length = 0u32;
    while run_length < 4096 && it.peek() == Some(&pixel) {
        run_length += 1;
        it.next();
    }
    if run_length > 0 {
        let (prefix_code, extra_bits, extra_value) = prefix_encode(run_length);
        let symbol = 256 + usize::from(prefix_code);
        w.write_bits(u64::from(codes1[symbol]), lengths1[symbol])?;
        if extra_bits > 0 {
            w.write_bits(u64::from(extra_value), extra_bits)?;
        }
    }
    Ok(())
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

    let (is_color, is_alpha, bytes_per_pixel) = match color {
        ColorType::L8 => (false, false, 1),
        ColorType::La8 => (false, true, 2),
        ColorType::Rgb8 => (true, false, 3),
        ColorType::Rgba8 => (true, true, 4),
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
    // subtract green transform
    w.write_bits(0b101, 3)?;

    // predictor transform
    if params.use_predictor_transform {
        w.write_bits(0b111001, 6)?;
        w.write_bit(false)?; // no color cache
        write_single_symbol_tree(w, 2)?;
        for _ in 0..4 {
            write_single_symbol_tree(w, 0)?;
        }
    }

    // transforms done
    w.write_bit(false)?;

    // color cache
    w.write_bit(false)?;

    // meta-huffman codes
    w.write_bit(false)?;

    // expand to RGBA
    let mut pixels = match color {
        ColorType::L8 => data.iter().flat_map(|&p| [p, p, p, 255]).collect(),
        ColorType::La8 => data
            .chunks_exact(2)
            .flat_map(|p| [p[0], p[0], p[0], p[1]])
            .collect(),
        ColorType::Rgb8 => data
            .chunks_exact(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect(),
        ColorType::Rgba8 => data.to_vec(),
    };

    // compute subtract green transform
    for pixel in pixels.chunks_exact_mut(4) {
        pixel[0] = pixel[0].wrapping_sub(pixel[1]);
        pixel[2] = pixel[2].wrapping_sub(pixel[1]);
    }

    // compute predictor transform
    if params.use_predictor_transform {
        let row_bytes = width as usize * 4;
        for y in (1..height as usize).rev() {
            let (prev, current) =
                pixels[(y - 1) * row_bytes..][..row_bytes * 2].split_at_mut(row_bytes);
            for (c, p) in current.iter_mut().zip(prev) {
                *c = c.wrapping_sub(*p);
            }
        }
        for i in (4..row_bytes).rev() {
            pixels[i] = pixels[i].wrapping_sub(pixels[i - 4]);
        }
        pixels[3] = pixels[3].wrapping_sub(255);
    }

    // compute frequencies
    let mut frequencies0 = [0u32; 256];
    let mut frequencies1 = [0u32; 280];
    let mut frequencies2 = [0u32; 256];
    let mut frequencies3 = [0u32; 256];
    let mut it = pixels.chunks_exact(4).peekable();
    match color {
        ColorType::L8 => {
            while let Some(pixel) = it.next() {
                frequencies1[pixel[1] as usize] += 1;
                count_run(pixel, &mut it, &mut frequencies1);
            }
        }
        ColorType::La8 => {
            while let Some(pixel) = it.next() {
                frequencies1[pixel[1] as usize] += 1;
                frequencies3[pixel[3] as usize] += 1;
                count_run(pixel, &mut it, &mut frequencies1);
            }
        }
        ColorType::Rgb8 => {
            while let Some(pixel) = it.next() {
                frequencies0[pixel[0] as usize] += 1;
                frequencies1[pixel[1] as usize] += 1;
                frequencies2[pixel[2] as usize] += 1;
                count_run(pixel, &mut it, &mut frequencies1);
            }
        }
        ColorType::Rgba8 => {
            while let Some(pixel) = it.next() {
                frequencies0[pixel[0] as usize] += 1;
                frequencies1[pixel[1] as usize] += 1;
                frequencies2[pixel[2] as usize] += 1;
                frequencies3[pixel[3] as usize] += 1;
                count_run(pixel, &mut it, &mut frequencies1);
            }
        }
    }

    // compute and write huffman codes
    let green_tree = HuffmanCode::build(&frequencies1);
    green_tree.write_header(w)?;

    let (red_tree, blue_tree) = if is_color {
        let r = HuffmanCode::build(&frequencies0);
        let b = HuffmanCode::build(&frequencies2);
        r.write_header(w)?;
        b.write_header(w)?;
        (Some(r), Some(b))
    } else {
        write_single_symbol_tree(w, 0)?;
        write_single_symbol_tree(w, 0)?;
        (None, None)
    };

    let alpha_tree = if is_alpha {
        let a = HuffmanCode::build(&frequencies3);
        a.write_header(w)?;
        Some(a)
    } else {
        write_single_symbol_tree(
            w,
            if params.use_predictor_transform {
                0
            } else {
                255
            },
        )?;
        None
    };

    write_single_symbol_tree(w, 1)?;

    // Fixed-length array refs eliminate bounds checks in the per-pixel encoding loop.
    let lengths1: &[u8; 280] = green_tree.lengths().try_into().unwrap();
    let codes1: &[u16; 280] = green_tree.codes().try_into().unwrap();

    // Write image data
    let mut it = pixels.chunks_exact(4).peekable();
    match color {
        ColorType::L8 => {
            while let Some(pixel) = it.next() {
                w.write_bits(
                    u64::from(codes1[pixel[1] as usize]),
                    lengths1[pixel[1] as usize],
                )?;
                write_run(w, pixel, &mut it, codes1, lengths1)?;
            }
        }
        ColorType::La8 => {
            let alpha_tree = alpha_tree.as_ref().unwrap();
            let lengths3: &[u8; 256] = alpha_tree.lengths().try_into().unwrap();
            let codes3: &[u16; 256] = alpha_tree.codes().try_into().unwrap();

            while let Some(pixel) = it.next() {
                let len1 = lengths1[pixel[1] as usize];
                let len3 = lengths3[pixel[3] as usize];

                let code = u64::from(codes1[pixel[1] as usize])
                    | (u64::from(codes3[pixel[3] as usize]) << len1);

                w.write_bits(code, len1 + len3)?;
                write_run(w, pixel, &mut it, codes1, lengths1)?;
            }
        }
        ColorType::Rgb8 => {
            let red_tree = red_tree.as_ref().unwrap();
            let blue_tree = blue_tree.as_ref().unwrap();
            let lengths0: &[u8; 256] = red_tree.lengths().try_into().unwrap();
            let codes0: &[u16; 256] = red_tree.codes().try_into().unwrap();
            let lengths2: &[u8; 256] = blue_tree.lengths().try_into().unwrap();
            let codes2: &[u16; 256] = blue_tree.codes().try_into().unwrap();

            while let Some(pixel) = it.next() {
                let len1 = lengths1[pixel[1] as usize];
                let len0 = lengths0[pixel[0] as usize];
                let len2 = lengths2[pixel[2] as usize];

                let code = u64::from(codes1[pixel[1] as usize])
                    | (u64::from(codes0[pixel[0] as usize]) << len1)
                    | (u64::from(codes2[pixel[2] as usize]) << (len1 + len0));

                w.write_bits(code, len1 + len0 + len2)?;
                write_run(w, pixel, &mut it, codes1, lengths1)?;
            }
        }
        ColorType::Rgba8 => {
            let red_tree = red_tree.as_ref().unwrap();
            let blue_tree = blue_tree.as_ref().unwrap();
            let alpha_tree = alpha_tree.as_ref().unwrap();
            let lengths0: &[u8; 256] = red_tree.lengths().try_into().unwrap();
            let codes0: &[u16; 256] = red_tree.codes().try_into().unwrap();
            let lengths2: &[u8; 256] = blue_tree.lengths().try_into().unwrap();
            let codes2: &[u16; 256] = blue_tree.codes().try_into().unwrap();
            let lengths3: &[u8; 256] = alpha_tree.lengths().try_into().unwrap();
            let codes3: &[u16; 256] = alpha_tree.codes().try_into().unwrap();

            while let Some(pixel) = it.next() {
                let len1 = lengths1[pixel[1] as usize];
                let len0 = lengths0[pixel[0] as usize];
                let len2 = lengths2[pixel[2] as usize];
                let len3 = lengths3[pixel[3] as usize];

                let code = u64::from(codes1[pixel[1] as usize])
                    | (u64::from(codes0[pixel[0] as usize]) << len1)
                    | (u64::from(codes2[pixel[2] as usize]) << (len1 + len0))
                    | (u64::from(codes3[pixel[3] as usize]) << (len1 + len0 + len2));

                w.write_bits(code, len1 + len0 + len2 + len3)?;
                write_run(w, pixel, &mut it, codes1, lengths1)?;
            }
        }
    }

    w.flush()?;
    Ok(())
}
