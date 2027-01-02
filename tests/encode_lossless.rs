use std::fs::File;
use std::io::{BufReader, Cursor};
use std::num::NonZeroU8;

use image_webp::{ColorType, EncoderParams, LosslessPreset, WebPDecoder, WebPEncoder};

struct Fixture {
    name: &'static str,
    width: u32,
    height: u32,
    color: ColorType,
    data: Vec<u8>,
}

fn load_png(rel_path: &'static str) -> Fixture {
    let path = format!("{}/tests/reference/{rel_path}", env!("CARGO_MANIFEST_DIR"));
    let mut decoder = png::Decoder::new(BufReader::new(File::open(&path).unwrap()));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().unwrap();
    let mut data = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut data).unwrap();
    data.truncate(info.buffer_size());
    let color = match info.color_type {
        png::ColorType::Grayscale => ColorType::L8,
        png::ColorType::GrayscaleAlpha => ColorType::La8,
        png::ColorType::Rgb => ColorType::Rgb8,
        png::ColorType::Rgba => ColorType::Rgba8,
        other => panic!("unexpected PNG color type {other:?}"),
    };
    Fixture {
        name: rel_path,
        width: info.width,
        height: info.height,
        color,
        data,
    }
}

fn encode(fixture: &Fixture, params: &EncoderParams) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = WebPEncoder::new(&mut out);
    enc.set_params(params.clone());
    enc.encode(&fixture.data, fixture.width, fixture.height, fixture.color)
        .unwrap();
    out
}

fn expected_pixels(fixture: &Fixture) -> (bool, Vec<u8>) {
    match fixture.color {
        ColorType::L8 => (
            false,
            fixture.data.iter().flat_map(|&l| [l, l, l]).collect(),
        ),
        ColorType::La8 => (
            true,
            fixture
                .data
                .chunks_exact(2)
                .flat_map(|p| [p[0], p[0], p[0], p[1]])
                .collect(),
        ),
        ColorType::Rgb8 => (false, fixture.data.clone()),
        ColorType::Rgba8 => (true, fixture.data.clone()),
    }
}

fn assert_dual_decode_exact(fixture: &Fixture, webp: &[u8]) {
    let (has_alpha, expected) = expected_pixels(fixture);

    let mut dec = WebPDecoder::new(Cursor::new(webp)).unwrap();
    assert_eq!(dec.dimensions(), (fixture.width, fixture.height));
    assert_eq!(dec.has_alpha(), has_alpha);
    let mut ours = vec![0u8; expected.len()];
    dec.read_image(&mut ours).unwrap();
    assert_eq!(ours, expected, "image-webp mismatch on {}", fixture.name);

    let lw = webp::Decoder::new(webp)
        .decode()
        .unwrap_or_else(|| panic!("libwebp failed on {}", fixture.name));
    assert_eq!((lw.width(), lw.height()), (fixture.width, fixture.height));
    assert_eq!(lw.is_alpha(), has_alpha);
    assert_eq!(
        &*lw,
        expected.as_slice(),
        "libwebp mismatch on {}",
        fixture.name
    );
}

struct HeaderBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> HeaderBitReader<'a> {
    fn new(vp8l: &'a [u8]) -> Self {
        Self {
            data: vp8l,
            bit_pos: 0,
        }
    }

    fn skip_bits(&mut self, n: usize) {
        self.bit_pos += n;
    }

    fn read_bits(&mut self, n: usize) -> u32 {
        let mut val = 0u32;
        for i in 0..n {
            let byte = self.data[self.bit_pos >> 3];
            let bit = (byte >> (self.bit_pos & 7)) & 1;
            val |= u32::from(bit) << i;
            self.bit_pos += 1;
        }
        val
    }
}

fn extract_riff_chunk<'a>(webp: &'a [u8], fourcc: &[u8; 4]) -> &'a [u8] {
    assert_eq!(&webp[0..4], b"RIFF");
    assert_eq!(&webp[8..12], b"WEBP");
    let mut off = 12usize;
    while off + 8 <= webp.len() {
        let tag = &webp[off..off + 4];
        let len = u32::from_le_bytes(webp[off + 4..off + 8].try_into().unwrap()) as usize;
        let payload = &webp[off + 8..off + 8 + len];
        if tag == fourcc {
            return payload;
        }
        off += 8 + len + (len & 1);
    }
    panic!("chunk {fourcc:?} not found");
}

fn extract_vp8l_payload(webp: &[u8]) -> &[u8] {
    extract_riff_chunk(webp, b"VP8L")
}

fn parse_vp8l_transform_types(webp: &[u8]) -> Vec<u32> {
    let vp8l = extract_vp8l_payload(webp);
    let mut br = HeaderBitReader::new(vp8l);
    assert_eq!(br.read_bits(8), 0x2f);
    let _w = br.read_bits(14);
    let _h = br.read_bits(14);
    let _alpha = br.read_bits(1);
    assert_eq!(br.read_bits(3), 0);

    // Only parse transforms that carry no variable-length sub-image before inspecting; for tests
    // disabling all transforms, we verify the transform-present bit directly.
    let mut types = Vec::new();
    while br.read_bits(1) == 1 {
        let ty = br.read_bits(2);
        types.push(ty);
        if ty != 2 {
            break;
        }
    }
    types
}

fn make_correlated_rgb(width: u32, height: u32) -> Fixture {
    let mut s = 0x517c_c1b7_2722_0a95u64;
    let mut data = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let dg = ((s & 0x1f) as i32) - 16;
            let g = ((x as i32 * 2 + y as i32 * 2 + dg).clamp(20, 235)) as u8;
            let r = ((i32::from(g) * 3 / 2).clamp(0, 255)) as u8;
            let b = ((i32::from(g) / 3 + i32::from(r) / 4).clamp(0, 255)) as u8;
            data.extend_from_slice(&[r, g, b]);
        }
    }
    Fixture {
        name: "correlated-rgb",
        width,
        height,
        color: ColorType::Rgb8,
        data,
    }
}

#[test]
fn roundtrip_color_types_edge_dims_and_reference_pngs() {
    let mut fixtures = vec![
        Fixture {
            name: "1x1-l8",
            width: 1,
            height: 1,
            color: ColorType::L8,
            data: vec![77],
        },
        Fixture {
            name: "1x17-la8",
            width: 1,
            height: 17,
            color: ColorType::La8,
            data: (0..17u8)
                .flat_map(|i| [i.wrapping_mul(15), i * 14])
                .collect(),
        },
        Fixture {
            name: "17x1-rgb8",
            width: 17,
            height: 1,
            color: ColorType::Rgb8,
            data: (0..17u8)
                .flat_map(|i| [i * 10, 255 - i * 12, i * 7])
                .collect(),
        },
        Fixture {
            name: "13x19-rgba8",
            width: 13,
            height: 19,
            color: ColorType::Rgba8,
            data: (0..(13 * 19))
                .flat_map(|i| {
                    [
                        ((i * 13) & 0xff) as u8,
                        ((i * 29) & 0xff) as u8,
                        ((i * 47) & 0xff) as u8,
                        if i % 5 == 0 { 0 } else { 200 },
                    ]
                })
                .collect(),
        },
        load_png("gallery1/1.png"),
        load_png("gallery2/1_webp_ll.png"),
        load_png("regression/color_index.png"),
    ];

    let default_params = EncoderParams::default();
    for f in fixtures.drain(..) {
        let out = encode(&f, &default_params);
        assert_dual_decode_exact(&f, &out);
    }
}

#[test]
fn all_lossless_presets_roundtrip_and_are_deterministic() {
    let presets = [
        LosslessPreset::Fastest,
        LosslessPreset::Fast,
        LosslessPreset::Balanced,
        LosslessPreset::High,
        LosslessPreset::Best,
    ];
    let fixtures = [
        make_correlated_rgb(64, 64),
        load_png("regression/color_index.png"),
    ];

    for fixture in &fixtures {
        for preset in presets {
            let params = EncoderParams::lossless(preset);
            let a = encode(fixture, &params);
            let b = encode(fixture, &params);
            assert_eq!(a, b, "non-deterministic output for {preset:?}");
            assert_dual_decode_exact(fixture, &a);
        }
    }
}

#[test]
fn orthogonal_switches_control_vp8l_bitstream_headers() {
    let rgb = make_correlated_rgb(64, 64);

    // Disabling all transforms must emit transform-present bit = 0, cache flag = 0, meta flag = 0.
    let mut bare = EncoderParams::lossless(LosslessPreset::Balanced);
    bare.use_predictor_transform = false;
    bare.use_subtract_green_transform = false;
    bare.use_color_transform = false;
    bare.use_color_indexing_transform = false;
    bare.use_meta_huffman = false;
    bare.max_color_cache_bits = None;
    let bare_webp = encode(&rgb, &bare);
    assert_dual_decode_exact(&rgb, &bare_webp);

    let vp8l = extract_vp8l_payload(&bare_webp);
    let mut br = HeaderBitReader::new(vp8l);
    assert_eq!(br.read_bits(8), 0x2f);
    assert_eq!(br.read_bits(14), 63);
    assert_eq!(br.read_bits(14), 63);
    assert_eq!(br.read_bits(1), 0); // alpha_used = 0
    assert_eq!(br.read_bits(3), 0); // version = 0
    assert_eq!(br.read_bits(1), 0); // transforms_present = 0
    assert_eq!(br.read_bits(1), 0); // use_color_cache = 0
    assert_eq!(br.read_bits(1), 0); // use_meta_huffman = 0

    // Capping color cache to Some(2) must clamp emitted cache_bits to <= 2.
    let mut cap2 = bare.clone();
    cap2.max_color_cache_bits = NonZeroU8::new(2);
    let cap2_webp = encode(&rgb, &cap2);
    assert_dual_decode_exact(&rgb, &cap2_webp);
    let mut br2 = HeaderBitReader::new(extract_vp8l_payload(&cap2_webp));
    br2.skip_bits(8 + 14 + 14 + 1 + 3 + 1); // header + transforms_present(0)
    if br2.read_bits(1) == 1 {
        let bits = br2.read_bits(4);
        assert!(
            (1..=2).contains(&bits),
            "expected cache_bits <= 2, got {bits}"
        );
    }

    // Enabling only SubtractGreen must emit type 2 and nothing else.
    let mut sg_only = bare.clone();
    sg_only.use_subtract_green_transform = true;
    let sg_webp = encode(&rgb, &sg_only);
    assert_dual_decode_exact(&rgb, &sg_webp);
    assert_eq!(parse_vp8l_transform_types(&sg_webp), vec![2]);

    // Palette fixture with Color Indexing disabled must not emit type 3.
    let sprite = Fixture {
        name: "8-color-sprite",
        width: 32,
        height: 32,
        color: ColorType::Rgb8,
        data: (0..32 * 32)
            .flat_map(|i| [((i % 8) * 32) as u8, (((i / 32) % 8) * 32) as u8, 120])
            .collect(),
    };
    let mut no_pal = EncoderParams::default();
    no_pal.use_color_indexing_transform = false;
    let no_pal_webp = encode(&sprite, &no_pal);
    assert_dual_decode_exact(&sprite, &no_pal_webp);
    assert!(!parse_vp8l_transform_types(&no_pal_webp).contains(&3));
}

#[test]
fn exact_false_preserves_visible_pixels_and_reduces_transparent_noise() {
    let w = 64u32;
    let h = 64u32;
    let mut s = 0xdead_beef_cafe_1234u64;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    let mut la = Vec::with_capacity((w * h * 2) as usize);
    for y in 0..h {
        for x in 0..w {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let visible = (16..48).contains(&x) && (16..48).contains(&y);
            if visible {
                let l = ((x * 4 + y * 3) & 0xff) as u8;
                rgba.extend_from_slice(&[l, l.wrapping_add(40), 255 - l, 255]);
                la.extend_from_slice(&[l, 255]);
            } else {
                rgba.extend_from_slice(&[
                    (s & 0xff) as u8,
                    ((s >> 8) & 0xff) as u8,
                    ((s >> 16) & 0xff) as u8,
                    0,
                ]);
                la.extend_from_slice(&[(s & 0xff) as u8, 0]);
            }
        }
    }

    for (name, color, data) in [
        ("rgba-cutout", ColorType::Rgba8, rgba),
        ("la-cutout", ColorType::La8, la),
    ] {
        let fixture = Fixture {
            name,
            width: w,
            height: h,
            color,
            data,
        };
        let exact_webp = encode(&fixture, &EncoderParams::lossless(LosslessPreset::High));
        let mut nx_params = EncoderParams::lossless(LosslessPreset::High);
        nx_params.exact = false;
        let nx_webp = encode(&fixture, &nx_params);

        assert!(
            nx_webp.len() < exact_webp.len(),
            "{name}: expected exact=false ({}) < exact=true ({})",
            nx_webp.len(),
            exact_webp.len()
        );

        let (_, expected) = expected_pixels(&fixture);
        let mut dec = WebPDecoder::new(Cursor::new(&nx_webp)).unwrap();
        let mut ours = vec![0u8; expected.len()];
        dec.read_image(&mut ours).unwrap();
        let lw = webp::Decoder::new(&nx_webp).decode().unwrap();
        assert_eq!(ours.as_slice(), &*lw, "decoder divergence on {name}");

        for (got, exp) in ours.chunks_exact(4).zip(expected.chunks_exact(4)) {
            assert_eq!(got[3], exp[3], "alpha mismatch on {name}");
            if exp[3] > 0 {
                assert_eq!(got, exp, "visible pixel mismatch on {name}");
            }
        }
    }
}

#[test]
fn lossy_alph_chunk_honors_lossless_preset_and_exact_alpha() {
    let w = 48u32;
    let h = 48u32;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    let mut expected_alpha = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let a = if (x / 8 + y / 8) % 2 == 0 {
                255
            } else {
                ((x * 5 + y * 3) & 0xff) as u8
            };
            expected_alpha.push(a);
            rgba.extend_from_slice(&[(x * 4) as u8, (y * 4) as u8, 128, a]);
        }
    }
    let fixture = Fixture {
        name: "lossy-alph",
        width: w,
        height: h,
        color: ColorType::Rgba8,
        data: rgba.clone(),
    };
    let alpha_l8 = Fixture {
        name: "lossy-alph-l8",
        width: w,
        height: h,
        color: ColorType::L8,
        data: expected_alpha,
    };

    let mut alph_sizes = Vec::new();
    for preset in [
        LosslessPreset::Fastest,
        LosslessPreset::Balanced,
        LosslessPreset::High,
        LosslessPreset::Best,
    ] {
        let mut params = EncoderParams::lossless(preset);
        params.use_lossy = true;
        params.lossy_quality = 80;
        params.exact = false; // ALPH must still force exact = true
        let out = encode(&fixture, &params);

        let alph_chunk = extract_riff_chunk(&out, b"ALPH");
        assert_eq!(alph_chunk[0], 0x01, "expected lossless ALPH header byte");
        let alph_vp8l_body = &alph_chunk[1..];
        alph_sizes.push(alph_vp8l_body.len());

        let standalone_l8 = encode(&alpha_l8, &EncoderParams::lossless(preset));
        let standalone_vp8l = extract_vp8l_payload(&standalone_l8);
        assert_eq!(
            alph_vp8l_body,
            &standalone_vp8l[5..],
            "ALPH payload must match standalone L8 VP8L stream (minus 5-byte header) for {preset:?}"
        );

        let mut dec = WebPDecoder::new(Cursor::new(&out)).unwrap();
        assert!(dec.has_alpha());
        let mut ours = vec![0u8; rgba.len()];
        dec.read_image(&mut ours).unwrap();
        let lw = webp::Decoder::new(&out).decode().unwrap();
        assert!(lw.is_alpha());
        for ((o, l), exp) in ours
            .chunks_exact(4)
            .zip(lw.chunks_exact(4))
            .zip(rgba.chunks_exact(4))
        {
            assert_eq!(o[3], exp[3], "image-webp ALPH mismatch for {preset:?}");
            assert_eq!(l[3], exp[3], "libwebp ALPH mismatch for {preset:?}");
        }
    }
    assert!(
        alph_sizes[3] <= alph_sizes[0],
        "Best ALPH ({} B) must not be larger than Fastest ALPH ({} B)",
        alph_sizes[3],
        alph_sizes[0]
    );
}
