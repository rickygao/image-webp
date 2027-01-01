use std::io::Cursor;
use std::num::NonZeroU8;
use std::time::Instant;

use image_webp::{ColorType, EncoderParams, LosslessPreset, WebPDecoder, WebPEncoder};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum ImageClass {
    Photo,
    Graphics,
    Alpha,
    Grayscale,
    SyntheticEdge,
    SyntheticHiRes,
}

impl ImageClass {
    const ALL: [ImageClass; 6] = [
        ImageClass::Photo,
        ImageClass::Graphics,
        ImageClass::Alpha,
        ImageClass::Grayscale,
        ImageClass::SyntheticEdge,
        ImageClass::SyntheticHiRes,
    ];

    const fn label(self) -> &'static str {
        match self {
            ImageClass::Photo => "Photo",
            ImageClass::Graphics => "Graphics/UI",
            ImageClass::Alpha => "Alpha",
            ImageClass::Grayscale => "Grayscale",
            ImageClass::SyntheticEdge => "Synthetic/Edge",
            ImageClass::SyntheticHiRes => "Synthetic/HiRes",
        }
    }
}

struct TestImage {
    name: String,
    class: ImageClass,
    in_phase1_corpus: bool,
    width: u32,
    height: u32,
    color: ColorType,
    data: Vec<u8>,
}

impl TestImage {
    fn pixels(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }
}

fn load_reference_png(rel_path: &str, class: ImageClass) -> TestImage {
    let full_path = format!("tests/reference/{rel_path}");
    let contents =
        std::fs::read(&full_path).unwrap_or_else(|e| panic!("failed to read {full_path}: {e}"));
    let mut decoder = png::Decoder::new(Cursor::new(contents))
        .read_info()
        .unwrap_or_else(|e| panic!("failed to decode png header {full_path}: {e}"));
    assert_eq!(
        decoder.info().bit_depth,
        png::BitDepth::Eight,
        "{full_path} is not 8-bit"
    );
    let mut data = vec![0u8; decoder.output_buffer_size()];
    let info = decoder.next_frame(&mut data).unwrap();
    data.truncate(info.buffer_size());

    let color = match info.color_type {
        png::ColorType::Rgb => ColorType::Rgb8,
        png::ColorType::Rgba => ColorType::Rgba8,
        png::ColorType::Grayscale => ColorType::L8,
        png::ColorType::GrayscaleAlpha => ColorType::La8,
        other => panic!("unsupported PNG color type {other:?} in {full_path}"),
    };

    TestImage {
        name: rel_path.to_string(),
        class,
        in_phase1_corpus: true,
        width: info.width,
        height: info.height,
        color,
        data,
    }
}

fn next_xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn synthetic_images() -> Vec<TestImage> {
    let mut images = Vec::new();

    // 1x1 edge cases
    images.push(TestImage {
        name: "synth/1x1_rgb".to_string(),
        class: ImageClass::SyntheticEdge,
        in_phase1_corpus: true,
        width: 1,
        height: 1,
        color: ColorType::Rgb8,
        data: vec![42, 128, 251],
    });
    images.push(TestImage {
        name: "synth/1x1_rgba".to_string(),
        class: ImageClass::SyntheticEdge,
        in_phase1_corpus: true,
        width: 1,
        height: 1,
        color: ColorType::Rgba8,
        data: vec![17, 99, 200, 0],
    });

    // 1x17 and 17x1 strips
    let strip_rgb: Vec<u8> = (0..17u8)
        .flat_map(|i| [i.wrapping_mul(15), i.wrapping_mul(7), 255 - i * 10])
        .collect();
    images.push(TestImage {
        name: "synth/1x17_rgb".to_string(),
        class: ImageClass::SyntheticEdge,
        in_phase1_corpus: true,
        width: 1,
        height: 17,
        color: ColorType::Rgb8,
        data: strip_rgb.clone(),
    });
    images.push(TestImage {
        name: "synth/17x1_rgb".to_string(),
        class: ImageClass::SyntheticEdge,
        in_phase1_corpus: true,
        width: 17,
        height: 1,
        color: ColorType::Rgb8,
        data: strip_rgb,
    });
    let strip_rgba: Vec<u8> = (0..17u8)
        .flat_map(|i| {
            [
                i * 11,
                255 - i * 13,
                i * 5,
                if i % 3 == 0 { 0 } else { 200 },
            ]
        })
        .collect();
    images.push(TestImage {
        name: "synth/1x17_rgba".to_string(),
        class: ImageClass::SyntheticEdge,
        in_phase1_corpus: true,
        width: 1,
        height: 17,
        color: ColorType::Rgba8,
        data: strip_rgba.clone(),
    });
    images.push(TestImage {
        name: "synth/17x1_rgba".to_string(),
        class: ImageClass::SyntheticEdge,
        in_phase1_corpus: true,
        width: 17,
        height: 1,
        color: ColorType::Rgba8,
        data: strip_rgba,
    });

    // Solid flat 128x128
    images.push(TestImage {
        name: "synth/solid_128_rgb".to_string(),
        class: ImageClass::SyntheticEdge,
        in_phase1_corpus: true,
        width: 128,
        height: 128,
        color: ColorType::Rgb8,
        data: [73u8, 149, 211].repeat(128 * 128),
    });

    // Smooth gradient 128x128
    let mut grad = Vec::with_capacity(128 * 128 * 3);
    for y in 0..128u32 {
        for x in 0..128u32 {
            grad.push((x * 2) as u8);
            grad.push((y * 2) as u8);
            grad.push(((x + y) & 0xff) as u8);
        }
    }
    images.push(TestImage {
        name: "synth/gradient_128_rgb".to_string(),
        class: ImageClass::SyntheticEdge,
        in_phase1_corpus: true,
        width: 128,
        height: 128,
        color: ColorType::Rgb8,
        data: grad,
    });

    // Checkerboard 128x128 (2 colors)
    let mut checker = Vec::with_capacity(128 * 128 * 3);
    for y in 0..128u32 {
        for x in 0..128u32 {
            if ((x >> 2) ^ (y >> 2)) & 1 == 0 {
                checker.extend_from_slice(&[20, 40, 60]);
            } else {
                checker.extend_from_slice(&[240, 220, 180]);
            }
        }
    }
    images.push(TestImage {
        name: "synth/checker_128_rgb".to_string(),
        class: ImageClass::Graphics,
        in_phase1_corpus: true,
        width: 128,
        height: 128,
        color: ColorType::Rgb8,
        data: checker,
    });

    // Low-color sprite 128x128 RGBA (8 palette colors with transparency)
    let palette: [[u8; 4]; 8] = [
        [0, 0, 0, 0],
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [255, 0, 255, 192],
        [0, 255, 255, 128],
        [255, 255, 255, 255],
    ];
    let mut sprite = Vec::with_capacity(128 * 128 * 4);
    for y in 0..128usize {
        for x in 0..128usize {
            let idx = if (!(16..112).contains(&x) || !(16..112).contains(&y)) && (x + y) % 5 != 0 {
                0
            } else {
                ((x / 8) + (y / 8) * 3) % palette.len()
            };
            sprite.extend_from_slice(&palette[idx]);
        }
    }
    images.push(TestImage {
        name: "synth/sprite_128_rgba".to_string(),
        class: ImageClass::Graphics,
        in_phase1_corpus: true,
        width: 128,
        height: 128,
        color: ColorType::Rgba8,
        data: sprite,
    });

    // Sparse transparent RGBA with non-zero RGB under A == 0 (tests exact=true preservation)
    let mut sparse = Vec::with_capacity(128 * 128 * 4);
    let mut rng = 0x517cc1b727220a95u64;
    for y in 0..128u32 {
        for x in 0..128u32 {
            let r = (next_xorshift64(&mut rng) & 0xff) as u8;
            let g = (next_xorshift64(&mut rng) & 0xff) as u8;
            let b = (next_xorshift64(&mut rng) & 0xff) as u8;
            let is_opaque = (48..80).contains(&x) && (48..80).contains(&y);
            let a = if is_opaque { 255 } else { 0 };
            sparse.extend_from_slice(&[r, g, b, a]);
        }
    }
    images.push(TestImage {
        name: "synth/sparse_alpha_128_rgba".to_string(),
        class: ImageClass::Alpha,
        in_phase1_corpus: true,
        width: 128,
        height: 128,
        color: ColorType::Rgba8,
        data: sparse,
    });

    // Random noise 128x128 RGB and RGBA
    let mut noise_rgb = vec![0u8; 128 * 128 * 3];
    let mut rng_rgb = 0x9e3779b97f4a7c15u64;
    for byte in &mut noise_rgb {
        *byte = (next_xorshift64(&mut rng_rgb) >> 56) as u8;
    }
    images.push(TestImage {
        name: "synth/noise_128_rgb".to_string(),
        class: ImageClass::SyntheticEdge,
        in_phase1_corpus: true,
        width: 128,
        height: 128,
        color: ColorType::Rgb8,
        data: noise_rgb,
    });

    let mut noise_rgba = vec![0u8; 128 * 128 * 4];
    let mut rng_rgba = 0xd1b54a32d192ed03u64;
    for byte in &mut noise_rgba {
        *byte = (next_xorshift64(&mut rng_rgba) >> 56) as u8;
    }
    images.push(TestImage {
        name: "synth/noise_128_rgba".to_string(),
        class: ImageClass::SyntheticEdge,
        in_phase1_corpus: true,
        width: 128,
        height: 128,
        color: ColorType::Rgba8,
        data: noise_rgba,
    });

    images
}

/// Additional grayscale and high-resolution images for stratified scaling benchmarks.
fn extended_benchmark_images() -> Vec<TestImage> {
    let mut images = Vec::new();

    // Grayscale L8 512x512 (smooth waves + fine texture)
    let mut l8 = Vec::with_capacity(512 * 512);
    let mut rng = 0x243f6a8885a308d3u64;
    for y in 0..512u32 {
        for x in 0..512u32 {
            let base = ((x / 2 + y / 3 + ((x * y) >> 10)) & 0xff) as i32;
            let jitter = ((next_xorshift64(&mut rng) >> 60) as i32) - 8;
            l8.push((base + jitter).clamp(0, 255) as u8);
        }
    }
    images.push(TestImage {
        name: "synth/gray_512_l8".to_string(),
        class: ImageClass::Grayscale,
        in_phase1_corpus: false,
        width: 512,
        height: 512,
        color: ColorType::L8,
        data: l8,
    });

    // Grayscale+Alpha La8 512x512 (UI-style badges with soft/transparent mask)
    let mut la8 = Vec::with_capacity(512 * 512 * 2);
    for y in 0..512u32 {
        for x in 0..512u32 {
            let bx = x % 64;
            let by = y % 64;
            let dx = bx.abs_diff(32);
            let dy = by.abs_diff(32);
            let r2 = dx * dx + dy * dy;
            let (l, a) = if r2 < 400 {
                (((x / 4 + y / 4) & 0xff) as u8, 255)
            } else if r2 < 529 {
                (200, ((529 - r2) * 2).min(255) as u8)
            } else {
                (0, 0)
            };
            la8.push(l);
            la8.push(a);
        }
    }
    images.push(TestImage {
        name: "synth/gray_alpha_512_la8".to_string(),
        class: ImageClass::Grayscale,
        in_phase1_corpus: false,
        width: 512,
        height: 512,
        color: ColorType::La8,
        data: la8,
    });

    // High-res 1024x1024 RGBA UI/tilemap sprite sheet (1.05 MP, long-distance repeats + color cache)
    let ui_palette: [[u8; 4]; 16] = [
        [0, 0, 0, 0],
        [24, 28, 36, 255],
        [36, 42, 54, 255],
        [52, 60, 76, 255],
        [88, 102, 128, 255],
        [235, 240, 248, 255],
        [64, 156, 255, 255],
        [46, 204, 113, 255],
        [241, 196, 15, 255],
        [231, 76, 60, 255],
        [155, 89, 182, 255],
        [26, 188, 156, 255],
        [255, 255, 255, 192],
        [0, 0, 0, 128],
        [64, 156, 255, 96],
        [200, 210, 224, 255],
    ];
    let mut ui = Vec::with_capacity(1024 * 1024 * 4);
    for y in 0..1024usize {
        for x in 0..1024usize {
            let tx = x % 64;
            let ty = y % 64;
            let tile_id = (x / 64 + (y / 64) * 5) % 8;
            let idx = if tx < 2 || ty < 2 || tx >= 62 || ty >= 62 {
                1
            } else if ty < 12 {
                2 + (tile_id % 3)
            } else if (8..56).contains(&tx) && (20..48).contains(&ty) {
                if ((tx - 8) / 8 + (ty - 20) / 7 + tile_id) % 5 == 0 {
                    6 + (tile_id % 6)
                } else {
                    5
                }
            } else if (tx + ty) % 11 == 0 {
                12 + (tile_id % 4)
            } else {
                0
            };
            ui.extend_from_slice(&ui_palette[idx]);
        }
    }
    images.push(TestImage {
        name: "synth/hires_ui_1024x1024_rgba".to_string(),
        class: ImageClass::Graphics,
        in_phase1_corpus: false,
        width: 1024,
        height: 1024,
        color: ColorType::Rgba8,
        data: ui,
    });

    // High-res 1920x1080 RGB natural-style textured gradient (2.07 MP > MAX_WINDOW_SIZE)
    let mut photo = Vec::with_capacity(1920 * 1080 * 3);
    let mut prng = 0x13198a2e03707344u64;
    for y in 0..1080u32 {
        let yf = y as i32;
        for x in 0..1920u32 {
            let xf = x as i32;
            let n = next_xorshift64(&mut prng);
            let nr = ((n & 7) as i32) - 3;
            let ng = (((n >> 3) & 7) as i32) - 3;
            let nb = (((n >> 6) & 7) as i32) - 3;
            let r = ((xf * 200 / 1920) + (yf * 50 / 1080) + nr).clamp(0, 255) as u8;
            let g = ((xf * 120 / 1920) + (yf * 130 / 1080) + ng).clamp(0, 255) as u8;
            let b = (220 - (yf * 180 / 1080) + (xf * 40 / 1920) + nb).clamp(0, 255) as u8;
            photo.extend_from_slice(&[r, g, b]);
        }
    }
    images.push(TestImage {
        name: "synth/hires_photo_1920x1080_rgb".to_string(),
        class: ImageClass::SyntheticHiRes,
        in_phase1_corpus: false,
        width: 1920,
        height: 1080,
        color: ColorType::Rgb8,
        data: photo,
    });

    images
}

fn expected_decoded_pixels(img: &TestImage) -> (bool, Vec<u8>) {
    match img.color {
        ColorType::L8 => (false, img.data.iter().flat_map(|&l| [l, l, l]).collect()),
        ColorType::La8 => (
            true,
            img.data
                .chunks_exact(2)
                .flat_map(|p| [p[0], p[0], p[0], p[1]])
                .collect(),
        ),
        ColorType::Rgb8 => (false, img.data.clone()),
        ColorType::Rgba8 => (true, img.data.clone()),
    }
}

fn encode_image_webp(img: &TestImage, params: &EncoderParams) -> Vec<u8> {
    let mut output = Vec::new();
    let mut encoder = WebPEncoder::new(&mut output);
    encoder.set_params(params.clone());
    encoder
        .encode(&img.data, img.width, img.height, img.color)
        .unwrap_or_else(|e| panic!("image-webp encode failed on {}: {e}", img.name));
    output
}

fn verify_dual_decoder_roundtrip(img: &TestImage, encoded: &[u8]) {
    let (expected_alpha, expected_pixels) = expected_decoded_pixels(img);

    // 1. Decode with image-webp
    let mut decoder = WebPDecoder::new(Cursor::new(encoded))
        .unwrap_or_else(|e| panic!("image-webp decoder header failed on {}: {e}", img.name));
    assert_eq!(
        decoder.dimensions(),
        (img.width, img.height),
        "dimension mismatch in image-webp on {}",
        img.name
    );
    assert_eq!(
        decoder.has_alpha(),
        expected_alpha,
        "alpha flag mismatch in image-webp on {}",
        img.name
    );
    let mut decoded_ours = vec![0u8; expected_pixels.len()];
    decoder
        .read_image(&mut decoded_ours)
        .unwrap_or_else(|e| panic!("image-webp decode failed on {}: {e}", img.name));
    assert_eq!(
        decoded_ours, expected_pixels,
        "image-webp pixel mismatch on {}",
        img.name
    );

    // 2. Decode with libwebp (via webp crate)
    let decoded_libwebp = webp::Decoder::new(encoded)
        .decode()
        .unwrap_or_else(|| panic!("libwebp decode failed on {}", img.name));
    assert_eq!(
        (decoded_libwebp.width(), decoded_libwebp.height()),
        (img.width, img.height),
        "dimension mismatch in libwebp on {}",
        img.name
    );
    assert_eq!(
        decoded_libwebp.is_alpha(),
        expected_alpha,
        "alpha flag mismatch in libwebp on {}",
        img.name
    );
    assert_eq!(
        &*decoded_libwebp,
        expected_pixels.as_slice(),
        "libwebp pixel mismatch on {}",
        img.name
    );
}

#[test]
fn roundtrip_synthetic_and_reference_dual_decoder() {
    let mut corpus = synthetic_images();

    // Also include L8 and La8 synthetic images
    corpus.push(TestImage {
        name: "synth/l8_64".to_string(),
        class: ImageClass::Grayscale,
        in_phase1_corpus: false,
        width: 64,
        height: 64,
        color: ColorType::L8,
        data: (0..64 * 64).map(|i| ((i * 37) & 0xff) as u8).collect(),
    });
    corpus.push(TestImage {
        name: "synth/la8_64".to_string(),
        class: ImageClass::Grayscale,
        in_phase1_corpus: false,
        width: 64,
        height: 64,
        color: ColorType::La8,
        data: (0..64 * 64)
            .flat_map(|i| [((i * 19) & 0xff) as u8, if i % 7 == 0 { 0 } else { 255 }])
            .collect(),
    });

    // Fast representative subset of reference images for regular `cargo test`
    let ref_paths = [
        ("regression/tiny.png", ImageClass::SyntheticEdge),
        ("regression/dark.png", ImageClass::SyntheticEdge),
        ("regression/color_index.png", ImageClass::Graphics),
        (
            "regression/lossless_indexed_1bit_palette.png",
            ImageClass::Graphics,
        ),
        (
            "regression/lossless_indexed_2bit_palette.png",
            ImageClass::Graphics,
        ),
        (
            "regression/lossless_indexed_4bit_palette.png",
            ImageClass::Graphics,
        ),
        ("animated/dispose_background-6.png", ImageClass::Graphics),
        ("animated/random_lossless-1.png", ImageClass::SyntheticEdge),
        ("gallery2/2_webp_ll.png", ImageClass::Graphics),
        ("gallery2/4_webp_a.png", ImageClass::Alpha),
    ];
    for (path, class) in ref_paths {
        corpus.push(load_reference_png(path, class));
    }

    let mut no_predictor = EncoderParams::default();
    no_predictor.use_predictor_transform = false;
    let param_sets = [EncoderParams::default(), no_predictor];

    for img in &corpus {
        for params in &param_sets {
            let encoded = encode_image_webp(img, params);
            verify_dual_decoder_roundtrip(img, &encoded);

            // Verify determinism: second encode must be byte-identical
            let encoded_again = encode_image_webp(img, params);
            assert_eq!(
                encoded, encoded_again,
                "non-deterministic output on {} with {params:?}",
                img.name
            );
        }
    }
}

/// Verifies all 5 public `LosslessPreset` tiers and every orthogonal `EncoderParams` switch
/// against both `image-webp` and `libwebp` decoders.
#[test]
fn roundtrip_all_presets_and_orthogonal_switches_dual_decoder() {
    let color_index = load_reference_png("regression/color_index.png", ImageClass::Graphics);
    let indexed_1bit = load_reference_png(
        "regression/lossless_indexed_1bit_palette.png",
        ImageClass::Graphics,
    );

    // Compact 64x48 photo-like RGB (> 256 colors, correlated channels, smooth + textured regions)
    // so all 5 presets (including 2-pass DP + Meta-Huffman + Crunch) finish in < 2s in debug CI.
    let mut rng = 0x517c_c1b7_2722_0a95u64;
    let mut rgb_data = Vec::with_capacity(64 * 48 * 3);
    for y in 0..48usize {
        for x in 0..64usize {
            let n = (next_xorshift64(&mut rng) & 0x0f) as i32 - 8;
            let g = ((x * 3 + y * 4) as i32 + n).clamp(16, 239) as u8;
            let r = ((i32::from(g) * 5 / 4 + n / 2).clamp(0, 255)) as u8;
            let b = ((i32::from(g) / 2 + i32::from(r) / 3).clamp(0, 255)) as u8;
            rgb_data.extend_from_slice(&[r, g, b]);
        }
    }
    let photo_64 = TestImage {
        name: "synth/photo_64x48_rgb".to_string(),
        class: ImageClass::Photo,
        in_phase1_corpus: false,
        width: 64,
        height: 48,
        color: ColorType::Rgb8,
        data: rgb_data,
    };

    let mut rgba_data = Vec::with_capacity(48 * 48 * 4);
    for y in 0..48usize {
        for x in 0..48usize {
            let v = next_xorshift64(&mut rng);
            let a = if (x + y) % 2 == 0 { 0u8 } else { 220u8 };
            let r = if a == 0 {
                (v & 0xff) as u8
            } else {
                (x * 5) as u8
            };
            let g = if a == 0 {
                ((v >> 8) & 0xff) as u8
            } else {
                (y * 5) as u8
            };
            let b = if a == 0 {
                ((v >> 16) & 0xff) as u8
            } else {
                ((x + y) * 2) as u8
            };
            rgba_data.extend_from_slice(&[r, g, b, a]);
        }
    }
    let rgba_alpha = TestImage {
        name: "synth/rgba_noisy_transparent".to_string(),
        class: ImageClass::Alpha,
        in_phase1_corpus: false,
        width: 48,
        height: 48,
        color: ColorType::Rgba8,
        data: rgba_data,
    };

    let la_alpha = TestImage {
        name: "synth/la8_noisy_transparent".to_string(),
        class: ImageClass::Grayscale,
        in_phase1_corpus: false,
        width: 48,
        height: 48,
        color: ColorType::La8,
        data: (0..48 * 48)
            .flat_map(|i| {
                let a = if i % 2 == 0 { 0u8 } else { 220u8 };
                let l = if a == 0 {
                    ((i * 73 + 19) & 0xff) as u8
                } else {
                    ((i % 48) * 5) as u8
                };
                [l, a]
            })
            .collect(),
    };

    // 1. All 5 public presets across Photo, Indexed, 1-bit Palette, Rgba8, and La8.
    let presets = [
        LosslessPreset::Fastest,
        LosslessPreset::Fast,
        LosslessPreset::Balanced,
        LosslessPreset::High,
        LosslessPreset::Best,
    ];
    for preset in presets {
        let params = EncoderParams::lossless(preset);
        for img in [
            &photo_64,
            &color_index,
            &indexed_1bit,
            &rgba_alpha,
            &la_alpha,
        ] {
            let encoded = encode_image_webp(img, &params);
            verify_dual_decoder_roundtrip(img, &encoded);
            assert_eq!(
                encoded,
                encode_image_webp(img, &params),
                "non-deterministic output for {preset:?} on {}",
                img.name
            );
        }
    }

    // 2. Orthogonal feature switches (including max_color_cache_bits clamping > 11).
    let with_params = |f: fn(&mut EncoderParams)| {
        let mut p = EncoderParams::default();
        f(&mut p);
        p
    };
    let switch_variants = [
        with_params(|p| p.use_predictor_transform = false),
        with_params(|p| p.use_subtract_green_transform = false),
        with_params(|p| p.use_color_transform = false),
        with_params(|p| p.use_color_indexing_transform = false),
        with_params(|p| p.use_meta_huffman = false),
        with_params(|p| p.max_color_cache_bits = None),
        with_params(|p| p.max_color_cache_bits = NonZeroU8::new(4)),
        with_params(|p| p.max_color_cache_bits = NonZeroU8::new(99)),
    ];
    for params in &switch_variants {
        for img in [&photo_64, &rgba_alpha, &color_index] {
            let encoded = encode_image_webp(img, params);
            verify_dual_decoder_roundtrip(img, &encoded);
        }
    }

    // 3. `exact = false` on Rgba8 and La8: smaller size, visible pixels (A > 0) bit-exact,
    // transparent pixels (A == 0) retain A == 0, and both decoders match bit-for-bit.
    for img in [&rgba_alpha, &la_alpha] {
        let params_ex = EncoderParams::lossless(LosslessPreset::High);
        let mut params_nx = params_ex.clone();
        params_nx.exact = false;

        let encoded_ex = encode_image_webp(img, &params_ex);
        let encoded_nx = encode_image_webp(img, &params_nx);
        assert!(
            encoded_nx.len() < encoded_ex.len(),
            "exact=false ({} B) must beat exact=true ({} B) on {}",
            encoded_nx.len(),
            encoded_ex.len(),
            img.name
        );

        let expected_rgba: Vec<u8> = match img.color {
            ColorType::Rgba8 => img.data.clone(),
            ColorType::La8 => img
                .data
                .chunks_exact(2)
                .flat_map(|p| [p[0], p[0], p[0], p[1]])
                .collect(),
            _ => unreachable!(),
        };

        let mut dec = WebPDecoder::new(Cursor::new(&encoded_nx)).unwrap();
        let mut ours = vec![0u8; expected_rgba.len()];
        dec.read_image(&mut ours).unwrap();
        let lw = webp::Decoder::new(&encoded_nx)
            .decode()
            .expect("libwebp decode failed on exact=false");
        assert_eq!(ours.as_slice(), &*lw, "decoder mismatch on {}", img.name);
        for (dec_px, orig_px) in ours.chunks_exact(4).zip(expected_rgba.chunks_exact(4)) {
            if orig_px[3] > 0 {
                assert_eq!(dec_px, orig_px, "visible pixel mismatch on {}", img.name);
            } else {
                assert_eq!(dec_px[3], 0, "transparent pixel alpha != 0 on {}", img.name);
            }
        }
    }
}

/// Verifies that lossless VP8L alpha encoding inside lossy WebP (`ALPH` chunk,
/// `implicit_dimensions = true`) roundtrips bit-exactly for the alpha channel in both
/// `image-webp` and `libwebp` across `Rgba8` and `La8`.
#[test]
fn roundtrip_lossy_alpha_chunk_dual_decoder() {
    let width = 64u32;
    let height = 48u32;
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    let mut la = Vec::with_capacity((width * height * 2) as usize);
    let mut expected_alpha = Vec::with_capacity((width * height) as usize);

    for y in 0..height {
        for x in 0..width {
            let a = if y == 0 && x < 4 {
                0 // Leading zeros exercise uninitialized cache slot safety inside ALPH
            } else if (x / 4 + y / 4) % 3 == 0 {
                255
            } else {
                ((x * 7 + y * 13) & 0xff) as u8
            };
            expected_alpha.push(a);
            rgba.extend_from_slice(&[((x * 3) & 0xff) as u8, ((y * 5) & 0xff) as u8, 128, a]);
            la.extend_from_slice(&[((x + y * 2) & 0xff) as u8, a]);
        }
    }

    let mut params = EncoderParams::default();
    params.use_lossy = true;

    for (label, color, data) in [
        ("rgba_alph", ColorType::Rgba8, rgba.as_slice()),
        ("la_alph", ColorType::La8, la.as_slice()),
    ] {
        let mut encoded = Vec::new();
        let mut encoder = WebPEncoder::new(&mut encoded);
        encoder.set_params(params.clone());
        encoder.encode(data, width, height, color).unwrap();

        // 1. Decode with image-webp and verify bit-exact alpha channel
        let mut dec = WebPDecoder::new(Cursor::new(&encoded)).unwrap();
        assert!(dec.has_alpha());
        let mut ours = vec![0u8; (width * height * 4) as usize];
        dec.read_image(&mut ours).unwrap();
        let ours_alpha: Vec<u8> = ours.chunks_exact(4).map(|p| p[3]).collect();
        assert_eq!(
            ours_alpha, expected_alpha,
            "image-webp ALPH mismatch on {label}"
        );

        // 2. Decode with libwebp and verify bit-exact alpha channel
        let libwebp_img = webp::Decoder::new(&encoded)
            .decode()
            .unwrap_or_else(|| panic!("libwebp failed to decode ALPH on {label}"));
        assert!(libwebp_img.is_alpha());
        let lw_alpha: Vec<u8> = libwebp_img.chunks_exact(4).map(|p| p[3]).collect();
        assert_eq!(lw_alpha, expected_alpha, "libwebp ALPH mismatch on {label}");
    }

    // Verify ALPH chunk payload matches a standalone L8 lossless encode (minus 5-byte VP8L header)
    // across Fastest, Balanced, and Best while keeping exact alpha roundtrips in both decoders.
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

    let mut alph_sizes = Vec::new();
    for preset in [
        LosslessPreset::Fastest,
        LosslessPreset::Balanced,
        LosslessPreset::Best,
    ] {
        let mut lossy_params = EncoderParams::lossless(preset);
        lossy_params.use_lossy = true;
        lossy_params.exact = false; // ALPH must still force exact = true

        let mut lossy_out = Vec::new();
        let mut enc_lossy = WebPEncoder::new(&mut lossy_out);
        enc_lossy.set_params(lossy_params);
        enc_lossy
            .encode(&rgba, width, height, ColorType::Rgba8)
            .unwrap();

        let alph_chunk = extract_riff_chunk(&lossy_out, b"ALPH");
        assert_eq!(alph_chunk[0], 0x01, "expected lossless ALPH header byte");
        let alph_vp8l_body = &alph_chunk[1..];
        alph_sizes.push(alph_vp8l_body.len());

        let mut standalone_out = Vec::new();
        let mut enc_l8 = WebPEncoder::new(&mut standalone_out);
        enc_l8.set_params(EncoderParams::lossless(preset));
        enc_l8
            .encode(&expected_alpha, width, height, ColorType::L8)
            .unwrap();
        let standalone_vp8l = extract_riff_chunk(&standalone_out, b"VP8L");
        assert_eq!(
            alph_vp8l_body,
            &standalone_vp8l[5..],
            "ALPH payload must match standalone L8 VP8L stream (minus 5-byte header) for {preset:?}"
        );

        let lw = webp::Decoder::new(&lossy_out)
            .decode()
            .expect("libwebp decode failed on ALPH preset");
        let lw_alpha: Vec<u8> = lw.chunks_exact(4).map(|p| p[3]).collect();
        assert_eq!(lw_alpha, expected_alpha);
    }
    assert!(
        alph_sizes[2] <= alph_sizes[0],
        "Best ALPH ({} B) must not be larger than Fastest ALPH ({} B)",
        alph_sizes[2],
        alph_sizes[0]
    );
}

fn libwebp_lossless_config(z_level: u8, exact: bool) -> webp::WebPConfig {
    // Documented WebPConfigLosslessPreset mapping: (method, quality)
    let (method, quality) = match z_level {
        0 => (0, 0.0),
        1 => (1, 20.0),
        2 => (2, 25.0),
        3 => (3, 30.0),
        4 => (3, 50.0),
        5 => (4, 50.0),
        6 => (4, 75.0),
        7 => (4, 90.0),
        8 => (5, 90.0),
        9 => (6, 100.0),
        _ => panic!("invalid -z level {z_level}"),
    };
    let mut cfg = webp::WebPConfig::new().expect("WebPConfig::new failed");
    cfg.lossless = 1;
    cfg.alpha_compression = 0;
    cfg.method = method;
    cfg.quality = quality;
    cfg.exact = i32::from(exact);
    cfg
}

/// Pre-expanded RGB/RGBA buffer for `libwebp` so pixel layout conversion for `L8`/`La8`
/// happens strictly outside the timed encode loop.
enum LibWebPInput<'a> {
    Rgb(std::borrow::Cow<'a, [u8]>),
    Rgba(std::borrow::Cow<'a, [u8]>),
}

impl<'a> LibWebPInput<'a> {
    fn from_image(img: &'a TestImage) -> Self {
        match img.color {
            ColorType::Rgb8 => Self::Rgb(std::borrow::Cow::Borrowed(&img.data)),
            ColorType::Rgba8 => Self::Rgba(std::borrow::Cow::Borrowed(&img.data)),
            ColorType::L8 => Self::Rgb(std::borrow::Cow::Owned(
                img.data.iter().flat_map(|&l| [l, l, l]).collect(),
            )),
            ColorType::La8 => Self::Rgba(std::borrow::Cow::Owned(
                img.data
                    .chunks_exact(2)
                    .flat_map(|p| [p[0], p[0], p[0], p[1]])
                    .collect(),
            )),
        }
    }

    fn encode(&self, width: u32, height: u32, config: &webp::WebPConfig) -> webp::WebPMemory {
        let encoder = match self {
            Self::Rgb(buf) => webp::Encoder::from_rgb(buf, width, height),
            Self::Rgba(buf) => webp::Encoder::from_rgba(buf, width, height),
        };
        encoder
            .encode_advanced(config)
            .unwrap_or_else(|e| panic!("libwebp encode failed: {e:?}"))
    }
}

/// Runs 1 warmup + `iters` timed executions (identically for both `image-webp` and `libwebp`)
/// and returns `(first_output, median_ms)`. Validation happens strictly outside the timed span.
fn measure_median_ms<T, F, L>(mut f: F, iters: usize, len_fn: L) -> (T, f64)
where
    F: FnMut() -> T,
    L: Fn(&T) -> usize,
{
    assert!(iters >= 1);
    // Warmup
    let first = f();
    let expected_len = len_fn(&first);

    let mut times_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        let out = f();
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(len_fn(&out), expected_len);
        times_ms.push(elapsed);
    }
    times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = times_ms[times_ms.len() / 2];
    (first, median)
}

#[derive(Default)]
struct ClassStats {
    count: usize,
    pixels: u64,
    raw_bytes: u64,
    ours_bytes: u64,
    ours_ms: f64,
    lw_bytes: Vec<u64>,
    lw_ms: Vec<f64>,
}

impl ClassStats {
    fn new(num_lw: usize) -> Self {
        Self {
            lw_bytes: vec![0; num_lw],
            lw_ms: vec![0.0; num_lw],
            ..Default::default()
        }
    }

    fn add(
        &mut self,
        pixels: u64,
        raw_bytes: u64,
        ours_bytes: u64,
        ours_ms: f64,
        lw_sizes: &[u64],
        lw_times: &[f64],
    ) {
        self.count += 1;
        self.pixels += pixels;
        self.raw_bytes += raw_bytes;
        self.ours_bytes += ours_bytes;
        self.ours_ms += ours_ms;
        for i in 0..lw_sizes.len() {
            self.lw_bytes[i] += lw_sizes[i];
            self.lw_ms[i] += lw_times[i];
        }
    }

    fn mp_per_sec(pixels: u64, ms: f64) -> f64 {
        if ms <= 0.0 {
            0.0
        } else {
            (pixels as f64 / 1_000_000.0) / (ms / 1000.0)
        }
    }
}

fn benchmark_corpus() -> Vec<TestImage> {
    let ref_entries = [
        ("gallery1/1.png", ImageClass::Photo),
        ("gallery1/2.png", ImageClass::Photo),
        ("gallery1/3.png", ImageClass::Photo),
        ("gallery1/4.png", ImageClass::Photo),
        ("gallery1/5.png", ImageClass::Photo),
        ("gallery2/1_webp_ll.png", ImageClass::Graphics),
        ("gallery2/2_webp_ll.png", ImageClass::Graphics),
        ("gallery2/3_webp_ll.png", ImageClass::Graphics),
        ("gallery2/4_webp_ll.png", ImageClass::Graphics),
        ("gallery2/5_webp_ll.png", ImageClass::Graphics),
        ("gallery2/1_webp_a.png", ImageClass::Alpha),
        ("gallery2/2_webp_a.png", ImageClass::Alpha),
        ("gallery2/3_webp_a.png", ImageClass::Alpha),
        ("gallery2/4_webp_a.png", ImageClass::Alpha),
        ("gallery2/5_webp_a.png", ImageClass::Alpha),
        ("regression/color_index.png", ImageClass::Graphics),
        ("regression/dark.png", ImageClass::SyntheticEdge),
        (
            "regression/lossless_indexed_1bit_palette.png",
            ImageClass::Graphics,
        ),
        (
            "regression/lossless_indexed_2bit_palette.png",
            ImageClass::Graphics,
        ),
        (
            "regression/lossless_indexed_4bit_palette.png",
            ImageClass::Graphics,
        ),
        ("regression/tiny.png", ImageClass::SyntheticEdge),
        ("animated/dispose_background-6.png", ImageClass::Graphics),
        ("animated/random_lossless-1.png", ImageClass::SyntheticEdge),
    ];

    let mut corpus: Vec<TestImage> = ref_entries
        .iter()
        .map(|&(p, class)| load_reference_png(p, class))
        .collect();
    corpus.extend(synthetic_images());
    corpus.extend(extended_benchmark_images());
    corpus
}

#[test]
#[ignore = "run in release mode: cargo test --release --test encode_lossless benchmark_lossless_vs_libwebp -- --ignored --nocapture"]
fn benchmark_lossless_vs_libwebp() {
    let corpus = benchmark_corpus();

    let skip_z9 = std::env::var("WEBP_BENCH_FAST").is_ok();
    let libwebp_configs = [
        ("z0(ex)", 0u8, true, libwebp_lossless_config(0, true)),
        ("z2(ex)", 2u8, true, libwebp_lossless_config(2, true)),
        ("z4(ex)", 4u8, true, libwebp_lossless_config(4, true)),
        ("z6(ex)", 6u8, true, libwebp_lossless_config(6, true)),
        ("z9(ex)", 9u8, true, libwebp_lossless_config(9, true)),
        ("z6(nx)", 6u8, false, libwebp_lossless_config(6, false)),
        ("z9(nx)", 9u8, false, libwebp_lossless_config(9, false)),
    ];
    let num_lw = libwebp_configs.len();

    println!(
        "Benchmark sampling: 1 warmup + median of 3 runs (> 500 KB raw) or 5 runs (<= 500 KB raw), symmetric for image-webp and libwebp."
    );
    println!(
        "| {:<42} | {:<14} | {:>10} | {:>10} | {:>7} | {:>7} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} |",
        "Image",
        "Class",
        "Raw B",
        "Ours B",
        "Ours ms",
        "MP/s",
        "z0(ex) B",
        "z2(ex) B",
        "z4(ex) B",
        "z6(ex) B",
        "z9(ex) B",
        "z6(nx) B",
        "z9(nx) B"
    );
    println!(
        "|{:-<44}|{:-<16}|{:-<12}|{:-<12}|{:-<9}|{:-<9}|{:-<11}|{:-<11}|{:-<11}|{:-<11}|{:-<11}|{:-<11}|{:-<11}|",
        "", "", "", "", "", "", "", "", "", "", "", "", ""
    );

    let mut per_class: Vec<ClassStats> = (0..ImageClass::ALL.len())
        .map(|_| ClassStats::new(num_lw))
        .collect();
    let mut phase1_subset = ClassStats::new(num_lw);
    let mut grand_total = ClassStats::new(num_lw);

    let params = EncoderParams::default();

    for img in &corpus {
        let raw_bytes = img.data.len() as u64;
        let pixels = img.pixels();
        // Symmetric warmup (1) + timed sample count applied identically to image-webp and libwebp.
        let iters = if raw_bytes > 500_000 { 3 } else { 5 };

        let (ours_encoded, ours_ms) =
            measure_median_ms(|| encode_image_webp(img, &params), iters, Vec::len);
        verify_dual_decoder_roundtrip(img, &ours_encoded);

        let lw_input = LibWebPInput::from_image(img);
        let mut lw_sizes = vec![0u64; num_lw];
        let mut lw_times = vec![0.0f64; num_lw];

        for (idx, &(_, z_level, _, ref cfg)) in libwebp_configs.iter().enumerate() {
            if skip_z9 && z_level >= 9 {
                continue;
            }
            // Measure every preset (including exact=false on opaque RGB) directly with identical
            // warmup and sample counts, returning WebPMemory without an extra .to_vec() copy.
            let (lw_out, lw_ms) = measure_median_ms(
                || lw_input.encode(img.width, img.height, cfg),
                iters,
                |m| m.len(),
            );
            lw_sizes[idx] = lw_out.len() as u64;
            lw_times[idx] = lw_ms;
        }

        let class_idx = ImageClass::ALL
            .iter()
            .position(|&c| c == img.class)
            .unwrap();
        per_class[class_idx].add(
            pixels,
            raw_bytes,
            ours_encoded.len() as u64,
            ours_ms,
            &lw_sizes,
            &lw_times,
        );
        if img.in_phase1_corpus {
            phase1_subset.add(
                pixels,
                raw_bytes,
                ours_encoded.len() as u64,
                ours_ms,
                &lw_sizes,
                &lw_times,
            );
        }
        grand_total.add(
            pixels,
            raw_bytes,
            ours_encoded.len() as u64,
            ours_ms,
            &lw_sizes,
            &lw_times,
        );

        let mp_s = ClassStats::mp_per_sec(pixels, ours_ms);
        println!(
            "| {:<42} | {:<14} | {:>10} | {:>10} | {:>7.2} | {:>7.1} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} |",
            img.name,
            img.class.label(),
            raw_bytes,
            ours_encoded.len(),
            ours_ms,
            mp_s,
            lw_sizes[0],
            lw_sizes[1],
            lw_sizes[2],
            lw_sizes[3],
            lw_sizes[4],
            lw_sizes[5],
            lw_sizes[6],
        );
    }

    println!();
    println!("Stratified Summary by Image Class (our / libwebp byte ratio, latency ms, throughput MP/s):");
    println!(
        "| {:<16} | {:>3} | {:>6} | {:>10} | {:>8} | {:>6} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} |",
        "Class",
        "N",
        "MP",
        "Ours B",
        "Ours ms",
        "MP/s",
        "vs z0",
        "vs z2",
        "vs z4",
        "vs z6",
        "vs z9"
    );
    println!(
        "|{:-<18}|{:-<5}|{:-<8}|{:-<12}|{:-<10}|{:-<8}|{:-<10}|{:-<10}|{:-<10}|{:-<10}|{:-<10}|",
        "", "", "", "", "", "", "", "", "", "", ""
    );

    let print_summary_row = |label: &str, s: &ClassStats| {
        let ratio = |i: usize| -> String {
            if s.lw_bytes[i] == 0 {
                "-".to_string()
            } else {
                format!("{:.4}x", s.ours_bytes as f64 / s.lw_bytes[i] as f64)
            }
        };
        println!(
            "| {:<16} | {:>3} | {:>6.2} | {:>10} | {:>8.2} | {:>6.1} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} |",
            label,
            s.count,
            s.pixels as f64 / 1_000_000.0,
            s.ours_bytes,
            s.ours_ms,
            ClassStats::mp_per_sec(s.pixels, s.ours_ms),
            ratio(0),
            ratio(1),
            ratio(2),
            ratio(3),
            ratio(4),
        );
    };

    for (idx, class) in ImageClass::ALL.iter().enumerate() {
        print_summary_row(class.label(), &per_class[idx]);
    }
    println!(
        "|{:-<18}|{:-<5}|{:-<8}|{:-<12}|{:-<10}|{:-<8}|{:-<10}|{:-<10}|{:-<10}|{:-<10}|{:-<10}|",
        "", "", "", "", "", "", "", "", "", "", ""
    );
    print_summary_row("Phase1-36 subset", &phase1_subset);
    print_summary_row("ALL-40 TOTAL", &grand_total);

    println!();
    println!("Stratified Throughput & Latency Parity by Image Class (ms | MP/s):");
    println!(
        "| {:<16} | {:>14} | {:>14} | {:>14} | {:>14} | {:>14} |",
        "Class", "Ours", "z0(ex)", "z2(ex)", "z4(ex)", "z6(ex)"
    );
    println!(
        "|{:-<18}|{:-<16}|{:-<16}|{:-<16}|{:-<16}|{:-<16}|",
        "", "", "", "", "", ""
    );

    let print_speed_row = |label: &str, s: &ClassStats| {
        let fmt_cell = |ms: f64| -> String {
            if ms <= 0.0 {
                "-".to_string()
            } else {
                format!(
                    "{:>6.1}ms {:>4.1}",
                    ms,
                    ClassStats::mp_per_sec(s.pixels, ms)
                )
            }
        };
        println!(
            "| {:<16} | {:>14} | {:>14} | {:>14} | {:>14} | {:>14} |",
            label,
            fmt_cell(s.ours_ms),
            fmt_cell(s.lw_ms[0]),
            fmt_cell(s.lw_ms[1]),
            fmt_cell(s.lw_ms[2]),
            fmt_cell(s.lw_ms[3]),
        );
    };

    for (idx, class) in ImageClass::ALL.iter().enumerate() {
        print_speed_row(class.label(), &per_class[idx]);
    }
    println!(
        "|{:-<18}|{:-<16}|{:-<16}|{:-<16}|{:-<16}|{:-<16}|",
        "", "", "", "", "", ""
    );
    print_speed_row("Phase1-36 subset", &phase1_subset);
    print_speed_row("ALL-40 TOTAL", &grand_total);

    println!();
    println!(
        "Grand Total ({} images, {:.2} MP, raw = {} B):",
        grand_total.count,
        grand_total.pixels as f64 / 1_000_000.0,
        grand_total.raw_bytes
    );
    println!(
        "- image-webp      : {:>10} B ({:.2}% of raw, {:>8.2} ms, {:>6.1} MP/s)",
        grand_total.ours_bytes,
        100.0 * grand_total.ours_bytes as f64 / grand_total.raw_bytes as f64,
        grand_total.ours_ms,
        ClassStats::mp_per_sec(grand_total.pixels, grand_total.ours_ms)
    );
    for (idx, &(label, _, _, _)) in libwebp_configs.iter().enumerate() {
        if grand_total.lw_bytes[idx] == 0 {
            continue;
        }
        let ratio = grand_total.ours_bytes as f64 / grand_total.lw_bytes[idx] as f64;
        println!(
            "- libwebp {:<8}: {:>10} B ({:.2}% of raw, {:>8.2} ms, {:>6.1} MP/s) | ours/lw = {:.4}x",
            label,
            grand_total.lw_bytes[idx],
            100.0 * grand_total.lw_bytes[idx] as f64 / grand_total.raw_bytes as f64,
            grand_total.lw_ms[idx],
            ClassStats::mp_per_sec(grand_total.pixels, grand_total.lw_ms[idx]),
            ratio
        );
    }

    println!();
    println!(
        "Phase1-36 Apples-to-Apples Subtotal (raw = {} B):",
        phase1_subset.raw_bytes
    );
    println!(
        "- image-webp      : {:>10} B ({:.2}% of raw, {:>8.2} ms, {:>6.1} MP/s)",
        phase1_subset.ours_bytes,
        100.0 * phase1_subset.ours_bytes as f64 / phase1_subset.raw_bytes as f64,
        phase1_subset.ours_ms,
        ClassStats::mp_per_sec(phase1_subset.pixels, phase1_subset.ours_ms)
    );
    for (idx, &(label, _, _, _)) in libwebp_configs.iter().enumerate() {
        if phase1_subset.lw_bytes[idx] == 0 {
            continue;
        }
        let ratio = phase1_subset.ours_bytes as f64 / phase1_subset.lw_bytes[idx] as f64;
        println!(
            "- libwebp {:<8}: {:>10} B ({:.2}% of raw, {:>8.2} ms, {:>6.1} MP/s) | ours/lw = {:.4}x",
            label,
            phase1_subset.lw_bytes[idx],
            100.0 * phase1_subset.lw_bytes[idx] as f64 / phase1_subset.raw_bytes as f64,
            phase1_subset.lw_ms[idx],
            ClassStats::mp_per_sec(phase1_subset.pixels, phase1_subset.lw_ms[idx]),
            ratio
        );
    }
}

#[test]
#[ignore = "run in release mode: cargo test --release --test encode_lossless benchmark_5tier_presets_vs_libwebp -- --ignored --nocapture"]
fn benchmark_5tier_presets_vs_libwebp() {
    let corpus = benchmark_corpus();

    let mut high_nx = EncoderParams::lossless(LosslessPreset::High);
    high_nx.exact = false;
    let mut best_nx = EncoderParams::lossless(LosslessPreset::Best);
    best_nx.exact = false;

    let our_tiers: [(&str, EncoderParams); 7] = [
        ("Fastest", EncoderParams::lossless(LosslessPreset::Fastest)),
        ("Fast", EncoderParams::lossless(LosslessPreset::Fast)),
        (
            "Balanced",
            EncoderParams::lossless(LosslessPreset::Balanced),
        ),
        ("High", EncoderParams::lossless(LosslessPreset::High)),
        ("Best", EncoderParams::lossless(LosslessPreset::Best)),
        ("High(nx)", high_nx),
        ("Best(nx)", best_nx),
    ];

    let include_z9 = std::env::var("WEBP_BENCH_Z9").is_ok();
    let lw_tiers: [(&str, u8, webp::WebPConfig); 7] = [
        ("z0(ex)", 0, libwebp_lossless_config(0, true)),
        ("z2(ex)", 2, libwebp_lossless_config(2, true)),
        ("z4(ex)", 4, libwebp_lossless_config(4, true)),
        ("z6(ex)", 6, libwebp_lossless_config(6, true)),
        ("z9(ex)", 9, libwebp_lossless_config(9, true)),
        ("z6(nx)", 6, libwebp_lossless_config(6, false)),
        ("z9(nx)", 9, libwebp_lossless_config(9, false)),
    ];

    let mut our_bytes = vec![[0u64; 7]; corpus.len()];
    let mut our_ms = vec![[0.0f64; 7]; corpus.len()];
    let mut lw_bytes = vec![[0u64; 7]; corpus.len()];
    let mut lw_ms = vec![[0.0f64; 7]; corpus.len()];

    for (i, img) in corpus.iter().enumerate() {
        let iters = if img.data.len() > 500_000 { 1 } else { 3 };
        let lw_input = LibWebPInput::from_image(img);

        for (p, (_, params)) in our_tiers.iter().enumerate() {
            let (out, ms) = measure_median_ms(|| encode_image_webp(img, params), iters, Vec::len);
            if params.exact {
                verify_dual_decoder_roundtrip(img, &out);
            } else {
                let mut dec = WebPDecoder::new(Cursor::new(&out)).unwrap();
                let bpp = if matches!(img.color, ColorType::La8 | ColorType::Rgba8) {
                    4
                } else {
                    3
                };
                let mut ours_px = vec![0u8; (img.width as usize) * (img.height as usize) * bpp];
                dec.read_image(&mut ours_px).unwrap();
                let lw = webp::Decoder::new(&out)
                    .decode()
                    .expect("libwebp decode failed on exact=false");
                assert_eq!(ours_px.as_slice(), &*lw, "mismatch on {}", img.name);
            }
            our_bytes[i][p] = out.len() as u64;
            our_ms[i][p] = ms;
        }

        for (j, &(_, z_level, ref cfg)) in lw_tiers.iter().enumerate() {
            if !include_z9 && z_level >= 9 {
                continue;
            }
            let (out, ms) = measure_median_ms(
                || lw_input.encode(img.width, img.height, cfg),
                iters,
                |m| m.len(),
            );
            lw_bytes[i][j] = out.len() as u64;
            lw_ms[i][j] = ms;
        }
    }

    let total_pixels: u64 = corpus.iter().map(TestImage::pixels).sum();
    let total_mp = total_pixels as f64 / 1_000_000.0;
    let sum_our = |idxs: &[usize], p: usize| -> (u64, f64) {
        (
            idxs.iter().map(|&i| our_bytes[i][p]).sum(),
            idxs.iter().map(|&i| our_ms[i][p]).sum(),
        )
    };
    let sum_lw = |idxs: &[usize], j: usize| -> (u64, f64) {
        (
            idxs.iter().map(|&i| lw_bytes[i][j]).sum(),
            idxs.iter().map(|&i| lw_ms[i][j]).sum(),
        )
    };

    println!("\nStratified 5-Tier Preset Summary (vs libwebp z6(ex) bytes, plus latency ms):");
    println!(
        "| {:<16} | {:>5} | {:>15} | {:>15} | {:>15} | {:>15} | {:>15} | {:>15} |",
        "Class", "MP", "Fastest", "Fast", "Balanced", "High", "Best", "lw z6(ex)"
    );
    println!(
        "|{:-<18}|{:-<7}|{:-<17}|{:-<17}|{:-<17}|{:-<17}|{:-<17}|{:-<17}|",
        "", "", "", "", "", "", "", ""
    );

    let print_strat_row = |label: &str, idxs: &[usize]| {
        let mp: f64 = idxs.iter().map(|&i| corpus[i].pixels() as f64 / 1e6).sum();
        let (lw6_b, lw6_t) = sum_lw(idxs, 3);
        let cell = |p: usize| {
            let (b, ms) = sum_our(idxs, p);
            format!("{:.4}x {:>5.0}ms", b as f64 / lw6_b as f64, ms)
        };
        println!(
            "| {:<16} | {:>5.2} | {:>15} | {:>15} | {:>15} | {:>15} | {:>15} | {:>15} |",
            label,
            mp,
            cell(0),
            cell(1),
            cell(2),
            cell(3),
            cell(4),
            format!("1.0000x {:>5.0}ms", lw6_t),
        );
    };

    for class in ImageClass::ALL {
        let idxs: Vec<usize> = corpus
            .iter()
            .enumerate()
            .filter(|(_, im)| im.class == class)
            .map(|(i, _)| i)
            .collect();
        print_strat_row(class.label(), &idxs);
    }
    let p1: Vec<usize> = corpus
        .iter()
        .enumerate()
        .filter(|(_, im)| im.in_phase1_corpus)
        .map(|(i, _)| i)
        .collect();
    let all: Vec<usize> = (0..corpus.len()).collect();
    println!(
        "|{:-<18}|{:-<7}|{:-<17}|{:-<17}|{:-<17}|{:-<17}|{:-<17}|{:-<17}|",
        "", "", "", "", "", "", "", ""
    );
    print_strat_row("Phase1-36", &p1);
    print_strat_row("ALL-40", &all);

    let (lw0_b, _) = sum_lw(&all, 0);
    let (lw2_b, _) = sum_lw(&all, 1);
    let (lw4_b, _) = sum_lw(&all, 2);
    let (lw6_b, _) = sum_lw(&all, 3);
    let (lw9_b, _) = sum_lw(&all, 4);
    let (lw6nx_b, _) = sum_lw(&all, 5);
    let (lw9nx_b, _) = sum_lw(&all, 6);

    println!("\nALL-40 5-Tier Pareto Ladder ({total_mp:.2} MP):");
    for (p, &(name, _)) in our_tiers.iter().enumerate() {
        let (b, ms) = sum_our(&all, p);
        let is_nx = name.ends_with("(nx)");
        let ref_z6 = if is_nx { lw6nx_b } else { lw6_b };
        let ref_z9 = if is_nx { lw9nx_b } else { lw9_b };
        let z9_col = if ref_z9 > 0 {
            format!(" z9={:.4}x", b as f64 / ref_z9 as f64)
        } else {
            String::new()
        };
        println!(
            "- {:<10}: {:>9} B | {:>7.1} ms ({:>5.1} MP/s) | vs z0={:.4}x z2={:.4}x z4={:.4}x z6={:.4}x{z9_col}",
            name,
            b,
            ms,
            ClassStats::mp_per_sec(total_pixels, ms),
            b as f64 / lw0_b as f64,
            b as f64 / lw2_b as f64,
            b as f64 / lw4_b as f64,
            b as f64 / ref_z6 as f64,
        );
    }
    for (j, &(label, _, _)) in lw_tiers.iter().enumerate() {
        let (b, ms) = sum_lw(&all, j);
        if b == 0 {
            continue;
        }
        println!(
            "- lw {:<7}: {:>9} B | {:>7.1} ms ({:>5.1} MP/s)",
            label,
            b,
            ms,
            ClassStats::mp_per_sec(total_pixels, ms),
        );
    }
}
