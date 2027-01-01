use std::io::Cursor;
use std::time::Instant;

use image_webp::{ColorType, EncoderParams, WebPDecoder, WebPEncoder};

struct TestImage {
    name: String,
    width: u32,
    height: u32,
    color: ColorType,
    data: Vec<u8>,
}

fn load_reference_png(rel_path: &str) -> TestImage {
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
        width: 1,
        height: 1,
        color: ColorType::Rgb8,
        data: vec![42, 128, 251],
    });
    images.push(TestImage {
        name: "synth/1x1_rgba".to_string(),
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
        width: 1,
        height: 17,
        color: ColorType::Rgb8,
        data: strip_rgb.clone(),
    });
    images.push(TestImage {
        name: "synth/17x1_rgb".to_string(),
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
        width: 1,
        height: 17,
        color: ColorType::Rgba8,
        data: strip_rgba.clone(),
    });
    images.push(TestImage {
        name: "synth/17x1_rgba".to_string(),
        width: 17,
        height: 1,
        color: ColorType::Rgba8,
        data: strip_rgba,
    });

    // Solid flat 128x128
    images.push(TestImage {
        name: "synth/solid_128_rgb".to_string(),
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
        width: 128,
        height: 128,
        color: ColorType::Rgba8,
        data: noise_rgba,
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
        width: 64,
        height: 64,
        color: ColorType::L8,
        data: (0..64 * 64).map(|i| ((i * 37) & 0xff) as u8).collect(),
    });
    corpus.push(TestImage {
        name: "synth/la8_64".to_string(),
        width: 64,
        height: 64,
        color: ColorType::La8,
        data: (0..64 * 64)
            .flat_map(|i| [((i * 19) & 0xff) as u8, if i % 7 == 0 { 0 } else { 255 }])
            .collect(),
    });

    // Fast representative subset of reference images for regular `cargo test`
    let ref_paths = [
        "regression/tiny.png",
        "regression/dark.png",
        "regression/color_index.png",
        "regression/lossless_indexed_1bit_palette.png",
        "regression/lossless_indexed_2bit_palette.png",
        "regression/lossless_indexed_4bit_palette.png",
        "animated/dispose_background-6.png",
        "animated/random_lossless-1.png",
        "gallery2/2_webp_ll.png",
        "gallery2/4_webp_a.png",
    ];
    for path in ref_paths {
        corpus.push(load_reference_png(path));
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

fn encode_libwebp(img: &TestImage, config: &webp::WebPConfig) -> Vec<u8> {
    let encoder = match img.color {
        ColorType::Rgb8 => webp::Encoder::from_rgb(&img.data, img.width, img.height),
        ColorType::Rgba8 => webp::Encoder::from_rgba(&img.data, img.width, img.height),
        _ => panic!("benchmark corpus only uses Rgb8/Rgba8"),
    };
    encoder
        .encode_advanced(config)
        .unwrap_or_else(|e| panic!("libwebp encode failed on {}: {e:?}", img.name))
        .to_vec()
}

fn measure_median_ms<F: FnMut() -> Vec<u8>>(mut f: F, iters: usize) -> (Vec<u8>, f64) {
    // Warmup
    let first = f();
    let mut times_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        let out = f();
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(out.len(), first.len());
        times_ms.push(elapsed);
    }
    times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = times_ms[times_ms.len() / 2];
    (first, median)
}

#[test]
#[ignore = "run in release mode: cargo test --release --test encode_lossless benchmark_lossless_vs_libwebp -- --ignored --nocapture"]
fn benchmark_lossless_vs_libwebp() {
    let ref_paths = [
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

    let mut corpus: Vec<TestImage> = ref_paths.iter().map(|p| load_reference_png(p)).collect();
    corpus.extend(synthetic_images());

    let libwebp_configs = [
        ("z0(ex)", 0u8, true, libwebp_lossless_config(0, true)),
        ("z2(ex)", 2u8, true, libwebp_lossless_config(2, true)),
        ("z4(ex)", 4u8, true, libwebp_lossless_config(4, true)),
        ("z6(ex)", 6u8, true, libwebp_lossless_config(6, true)),
        ("z9(ex)", 9u8, true, libwebp_lossless_config(9, true)),
        ("z6(nx)", 6u8, false, libwebp_lossless_config(6, false)),
        ("z9(nx)", 9u8, false, libwebp_lossless_config(9, false)),
    ];

    let params = EncoderParams::default();

    println!(
        "| {:<42} | {:>10} | {:>10} | {:>8} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} |",
        "Image",
        "Raw B",
        "Ours B",
        "Ours ms",
        "z0(ex) B",
        "z2(ex) B",
        "z4(ex) B",
        "z6(ex) B",
        "z9(ex) B",
        "z6(nx) B",
        "z9(nx) B"
    );
    println!(
        "|{:-<44}|{:-<12}|{:-<12}|{:-<10}|{:-<11}|{:-<11}|{:-<11}|{:-<11}|{:-<11}|{:-<11}|{:-<11}|",
        "", "", "", "", "", "", "", "", "", "", ""
    );

    let mut total_raw: u64 = 0;
    let mut total_ours_bytes: u64 = 0;
    let mut total_ours_ms: f64 = 0.0;
    let mut total_lw_bytes = vec![0u64; libwebp_configs.len()];
    let mut total_lw_ms = vec![0.0f64; libwebp_configs.len()];

    for img in &corpus {
        let raw_bytes = img.data.len() as u64;
        let ours_iters = if raw_bytes > 500_000 { 3 } else { 5 };

        let (ours_encoded, ours_ms) =
            measure_median_ms(|| encode_image_webp(img, &params), ours_iters);
        verify_dual_decoder_roundtrip(img, &ours_encoded);

        let mut lw_sizes = vec![0u64; libwebp_configs.len()];
        let mut lw_times = vec![0.0f64; libwebp_configs.len()];
        let has_alpha = matches!(img.color, ColorType::Rgba8 | ColorType::La8);

        for (idx, &(_, z_level, exact, ref cfg)) in libwebp_configs.iter().enumerate() {
            // For opaque images, exact=false produces identical output to exact=true.
            if !exact && !has_alpha {
                let exact_idx = if z_level == 6 { 3 } else { 4 };
                lw_sizes[idx] = lw_sizes[exact_idx];
                lw_times[idx] = lw_times[exact_idx];
                total_lw_bytes[idx] += lw_sizes[idx];
                total_lw_ms[idx] += lw_times[idx];
                continue;
            }
            let lw_iters = if z_level >= 9 && raw_bytes > 200_000 {
                1
            } else if raw_bytes > 500_000 {
                2
            } else {
                3
            };
            let (lw_out, lw_ms) = if lw_iters == 1 {
                let start = Instant::now();
                let out = encode_libwebp(img, cfg);
                (out, start.elapsed().as_secs_f64() * 1000.0)
            } else {
                measure_median_ms(|| encode_libwebp(img, cfg), lw_iters)
            };
            lw_sizes[idx] = lw_out.len() as u64;
            lw_times[idx] = lw_ms;
            total_lw_bytes[idx] += lw_sizes[idx];
            total_lw_ms[idx] += lw_ms;
        }

        total_raw += raw_bytes;
        total_ours_bytes += ours_encoded.len() as u64;
        total_ours_ms += ours_ms;

        println!(
            "| {:<42} | {:>10} | {:>10} | {:>8.2} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} |",
            img.name,
            raw_bytes,
            ours_encoded.len(),
            ours_ms,
            lw_sizes[0],
            lw_sizes[1],
            lw_sizes[2],
            lw_sizes[3],
            lw_sizes[4],
            lw_sizes[5],
            lw_sizes[6],
        );
    }

    println!(
        "|{:-<44}|{:-<12}|{:-<12}|{:-<10}|{:-<11}|{:-<11}|{:-<11}|{:-<11}|{:-<11}|{:-<11}|{:-<11}|",
        "", "", "", "", "", "", "", "", "", "", ""
    );
    println!(
        "| {:<42} | {:>10} | {:>10} | {:>8.2} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} |",
        "TOTAL (bytes)",
        total_raw,
        total_ours_bytes,
        total_ours_ms,
        total_lw_bytes[0],
        total_lw_bytes[1],
        total_lw_bytes[2],
        total_lw_bytes[3],
        total_lw_bytes[4],
        total_lw_bytes[5],
        total_lw_bytes[6],
    );
    println!();
    println!("Aggregate Summary (vs raw = {total_raw} B):");
    println!(
        "- image-webp: {} B ({:.2}% of raw, {:.2} ms total)",
        total_ours_bytes,
        100.0 * total_ours_bytes as f64 / total_raw as f64,
        total_ours_ms
    );
    for (idx, &(label, _, _, _)) in libwebp_configs.iter().enumerate() {
        let ratio_vs_lw = total_ours_bytes as f64 / total_lw_bytes[idx] as f64;
        println!(
            "- libwebp {:<8}: {} B ({:.2}% of raw, {:.2} ms total) | ours / libwebp = {:.4}x",
            label,
            total_lw_bytes[idx],
            100.0 * total_lw_bytes[idx] as f64 / total_raw as f64,
            total_lw_ms[idx],
            ratio_vs_lw
        );
    }
}
