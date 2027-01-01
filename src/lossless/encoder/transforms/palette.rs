//! RFC 9649 VP8L Color Indexing transform with ordered delta palette and 1/2/4/8-bit packing.

use crate::lossless::encoder::lz77::{argb_alpha, argb_blue, argb_green, argb_red, pack_argb};

use super::{sub_pixels, subsample_size};

/// Maximum palette size supported by RFC 9649 Section 3.3.4 (`1..=256`).
pub(crate) const MAX_PALETTE_SIZE: usize = 256;

const PALETTE_HASH_SIZE: usize = 512;
const PALETTE_HASH_MASK: usize = PALETTE_HASH_SIZE - 1;

/// Output of the forward Color Indexing transform.
pub(crate) struct ColorIndexingOutput {
    /// Number of horizontal pixels packed per byte as a shift (`3` -> 1-bit, `2` -> 2-bit,
    /// `1` -> 4-bit, `0` -> 8-bit).
    pub(crate) pack_bits: u8,
    /// Width of the transformed image (`subsample_size(width, pack_bits)`).
    pub(crate) packed_width: usize,
    /// Delta-encoded palette sub-image (`table_size x 1`, `1..=256`).
    pub(crate) delta_palette: Vec<u32>,
    /// Transformed pixels (`packed_width * height`), packed index byte stored in Green (`A=R=B=0`).
    pub(crate) pixels: Vec<u32>,
}

/// Returns the RFC 9649 horizontal subsampling shift (`0..=3`) for `table_size` (`1..=256`).
#[inline]
pub(crate) const fn palette_pack_bits(table_size: usize) -> u8 {
    debug_assert!(table_size >= 1 && table_size <= MAX_PALETTE_SIZE);
    if table_size <= 2 {
        3 // 1 bit per pixel, 8 pixels per byte
    } else if table_size <= 4 {
        2 // 2 bits per pixel, 4 pixels per byte
    } else if table_size <= 16 {
        1 // 4 bits per pixel, 2 pixels per byte
    } else {
        0 // 8 bits per pixel, 1 pixel per byte
    }
}

#[inline]
const fn palette_hash(argb: u32) -> usize {
    (argb.wrapping_mul(0x9e37_79b1) >> 23) as usize & PALETTE_HASH_MASK
}

/// Scans `argb` for unique colors, returning `None` immediately upon seeing more than
/// `max_colors` unique colors (`max_colors <= 256`).
///
/// Uses a 4 KiB stack hash table so non-palette photos exit within ~`max_colors` pixels with zero
/// heap allocations.
fn collect_palette_counts(argb: &[u32], max_colors: usize) -> Option<Vec<(u32, u32)>> {
    debug_assert!((1..=MAX_PALETTE_SIZE).contains(&max_colors));
    if argb.is_empty() {
        return None;
    }
    let mut table: [Option<(u32, u8)>; PALETTE_HASH_SIZE] = [None; PALETTE_HASH_SIZE];
    let mut entries: Vec<(u32, u32)> = Vec::new();

    for &pixel in argb {
        let mut slot = palette_hash(pixel);
        loop {
            match table[slot] {
                Some((color, idx)) if color == pixel => {
                    entries[usize::from(idx)].1 += 1;
                    break;
                }
                None => {
                    if entries.len() == max_colors {
                        return None;
                    }
                    let idx = entries.len() as u8;
                    table[slot] = Some((pixel, idx));
                    entries.push((pixel, 1));
                    break;
                }
                Some(_) => {
                    slot = (slot + 1) & PALETTE_HASH_MASK;
                }
            }
        }
    }

    Some(entries)
}

#[inline]
fn argb_l1_distance(a: u32, b: u32) -> u32 {
    u32::from(argb_alpha(a).abs_diff(argb_alpha(b)))
        + u32::from(argb_red(a).abs_diff(argb_red(b)))
        + u32::from(argb_green(a).abs_diff(argb_green(b)))
        + u32::from(argb_blue(a).abs_diff(argb_blue(b)))
}

/// Orders the palette starting at the most frequent color (so index 0 aligns with background &
/// trailing zero-padding bits in bit-packed rows) followed by a deterministic greedy nearest-
/// neighbor L1 ARGB chain that minimizes delta-palette residuals and index jumps.
fn order_palette(entries: &[(u32, u32)]) -> Vec<u32> {
    let n = entries.len();
    debug_assert!((1..=MAX_PALETTE_SIZE).contains(&n));

    let mut remaining: Vec<(u32, u32)> = entries.to_vec();
    // Pick highest-frequency color first (tie-break deterministically by smallest ARGB).
    let start_pos = remaining
        .iter()
        .enumerate()
        .max_by(|(_, &(ca, fa)), (_, &(cb, fb))| fa.cmp(&fb).then_with(|| cb.cmp(&ca)))
        .map(|(i, _)| i)
        .unwrap();

    let mut ordered = Vec::with_capacity(n);
    let mut current = remaining.swap_remove(start_pos).0;
    ordered.push(current);

    while !remaining.is_empty() {
        let mut best_i = 0usize;
        let mut best_dist = argb_l1_distance(current, remaining[0].0);
        let mut best_color = remaining[0].0;

        for (i, &(color, _)) in remaining.iter().enumerate().skip(1) {
            let d = argb_l1_distance(current, color);
            if d < best_dist || (d == best_dist && color < best_color) {
                best_dist = d;
                best_color = color;
                best_i = i;
            }
        }
        current = remaining.swap_remove(best_i).0;
        ordered.push(current);
    }

    ordered
}

/// Palette index ordering strategy for Color Indexing.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum PaletteOrder {
    /// Greedy L1 ARGB nearest-neighbor chain (minimizes delta-palette header bits).
    ColorDelta,
    /// Greedy spatial co-occurrence chain placing frequently adjacent colors at nearby indices
    /// (improves `ColorIndexing + Predictor` on 17..=256-color palettes).
    SpatialCoOccurrence,
}

fn order_palette_cooccurrence(
    argb: &[u32],
    width: usize,
    height: usize,
    entries: &[(u32, u32)],
) -> Vec<u32> {
    let n = entries.len();
    debug_assert!((1..=MAX_PALETTE_SIZE).contains(&n));

    let mut lookup: [Option<(u32, u8)>; PALETTE_HASH_SIZE] = [None; PALETTE_HASH_SIZE];
    for (idx, &(color, _)) in entries.iter().enumerate() {
        let mut slot = palette_hash(color);
        while lookup[slot].is_some() {
            slot = (slot + 1) & PALETTE_HASH_MASK;
        }
        lookup[slot] = Some((color, idx as u8));
    }
    let raw_idx = |color: u32| -> usize {
        let mut slot = palette_hash(color);
        loop {
            match lookup[slot] {
                Some((c, idx)) if c == color => return usize::from(idx),
                Some(_) => slot = (slot + 1) & PALETTE_HASH_MASK,
                None => unreachable!(),
            }
        }
    };

    // Symmetric n x n adjacency count matrix (<= 256 KiB).
    let mut cooc = vec![0u32; n * n];
    let mut prev_row: Vec<u8> = Vec::with_capacity(width);
    for y in 0..height {
        let row = &argb[y * width..(y + 1) * width];
        let mut left = raw_idx(row[0]);
        if y > 0 {
            let top = usize::from(prev_row[0]);
            if top != left {
                cooc[top * n + left] += 1;
                cooc[left * n + top] += 1;
            }
            prev_row[0] = left as u8;
        } else {
            prev_row.push(left as u8);
        }
        for (x, &pixel) in row.iter().enumerate().skip(1) {
            let cur = raw_idx(pixel);
            if cur != left {
                cooc[left * n + cur] += 1;
                cooc[cur * n + left] += 1;
            }
            if y > 0 {
                let top = usize::from(prev_row[x]);
                if cur != top {
                    cooc[top * n + cur] += 1;
                    cooc[cur * n + top] += 1;
                }
                prev_row[x] = cur as u8;
            } else {
                prev_row.push(cur as u8);
            }
            left = cur;
        }
    }

    let start = entries
        .iter()
        .enumerate()
        .max_by(|(_, &(ca, fa)), (_, &(cb, fb))| fa.cmp(&fb).then_with(|| cb.cmp(&ca)))
        .map(|(i, _)| i)
        .unwrap();

    let mut used = vec![false; n];
    used[start] = true;
    let mut ordered = Vec::with_capacity(n);
    ordered.push(entries[start].0);
    let mut current = start;

    for _ in 1..n {
        let row_off = current * n;
        let mut best_next = None;
        let mut best_weight = 0u32;
        let mut best_l1 = u32::MAX;
        let mut best_color = u32::MAX;

        for (i, &(color, _)) in entries.iter().enumerate() {
            if used[i] {
                continue;
            }
            let w = cooc[row_off + i];
            let l1 = argb_l1_distance(entries[current].0, color);
            let better = match best_next {
                None => true,
                Some(_) => {
                    w > best_weight
                        || (w == best_weight
                            && (l1 < best_l1 || (l1 == best_l1 && color < best_color)))
                }
            };
            if better {
                best_next = Some(i);
                best_weight = w;
                best_l1 = l1;
                best_color = color;
            }
        }
        let next = best_next.unwrap();
        used[next] = true;
        ordered.push(entries[next].0);
        current = next;
    }

    ordered
}

/// Attempts the forward Color Indexing transform using [`PaletteOrder::ColorDelta`].
pub(crate) fn try_apply_color_indexing(
    argb: &[u32],
    width: usize,
    height: usize,
    max_colors: usize,
) -> Option<ColorIndexingOutput> {
    try_apply_color_indexing_with_order(argb, width, height, max_colors, PaletteOrder::ColorDelta)
}

/// Attempts the forward Color Indexing transform with an explicit [`PaletteOrder`],
/// bailing out early if more than `max_colors` (`<= 256`) unique colors are encountered.
pub(crate) fn try_apply_color_indexing_with_order(
    argb: &[u32],
    width: usize,
    height: usize,
    max_colors: usize,
    order: PaletteOrder,
) -> Option<ColorIndexingOutput> {
    debug_assert_eq!(width * height, argb.len());
    let entries = collect_palette_counts(argb, max_colors)?;
    let palette = match order {
        PaletteOrder::ColorDelta => order_palette(&entries),
        PaletteOrder::SpatialCoOccurrence => {
            order_palette_cooccurrence(argb, width, height, &entries)
        }
    };
    let table_size = palette.len();
    let pack_bits = palette_pack_bits(table_size);
    let packed_width = subsample_size(width, pack_bits);

    // Build fast stack lookup table `color -> index`.
    let mut lookup: [Option<(u32, u8)>; PALETTE_HASH_SIZE] = [None; PALETTE_HASH_SIZE];
    for (idx, &color) in palette.iter().enumerate() {
        let mut slot = palette_hash(color);
        while lookup[slot].is_some() {
            slot = (slot + 1) & PALETTE_HASH_MASK;
        }
        lookup[slot] = Some((color, idx as u8));
    }

    let find_index = |color: u32| -> u8 {
        let mut slot = palette_hash(color);
        loop {
            match lookup[slot] {
                Some((c, idx)) if c == color => return idx,
                Some(_) => slot = (slot + 1) & PALETTE_HASH_MASK,
                None => unreachable!("every image pixel must exist in its palette"),
            }
        }
    };

    // RFC 9649 Section 3.5.4: pack indices into Green with opaque carrier Alpha = 255, R = 0, B = 0.
    let mut pixels = Vec::with_capacity(packed_width * height);
    if pack_bits == 0 {
        for &p in argb {
            pixels.push(pack_argb(255, 0, find_index(p), 0));
        }
    } else {
        let pixels_per_byte = 1usize << pack_bits;
        let bits_per_pixel = 8u8 >> pack_bits;
        for row in argb.chunks_exact(width) {
            for bx in 0..packed_width {
                let x_base = bx * pixels_per_byte;
                let mut byte = 0u8;
                for sub in 0..pixels_per_byte {
                    let x = x_base + sub;
                    if x < width {
                        byte |= find_index(row[x]) << ((sub as u8) * bits_per_pixel);
                    }
                }
                pixels.push(pack_argb(255, 0, byte, 0));
            }
        }
    }

    // RFC 9649 Section 3.3.4: delta-encode consecutive palette entries per channel.
    let mut delta_palette = Vec::with_capacity(table_size);
    delta_palette.push(palette[0]);
    for i in 1..table_size {
        delta_palette.push(sub_pixels(palette[i], palette[i - 1]));
    }

    Some(ColorIndexingOutput {
        pack_bits,
        packed_width,
        delta_palette,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lossless::decoder::reverse_transform::apply_color_indexing_transform as decode_palette;

    fn argb_to_rgba(argb: &[u32]) -> Vec<u8> {
        argb.iter()
            .flat_map(|&p| [argb_red(p), argb_green(p), argb_blue(p), argb_alpha(p)])
            .collect()
    }

    fn undo_delta_palette_rgba(delta_palette: &[u32]) -> Vec<u8> {
        let mut rgba = argb_to_rgba(delta_palette);
        for i in 4..rgba.len() {
            rgba[i] = rgba[i].wrapping_add(rgba[i - 4]);
        }
        rgba
    }

    #[test]
    fn color_indexing_roundtrips_all_packing_bands_and_odd_widths() {
        let color_counts = [1usize, 2, 3, 4, 5, 16, 17, 256];
        let widths = [1usize, 3, 5, 7, 9, 17];

        for &num_colors in &color_counts {
            let palette: Vec<u32> = (0..num_colors)
                .map(|i| {
                    pack_argb(
                        if i == 0 { 0 } else { 255 },
                        ((i * 37) & 0xff) as u8,
                        ((i * 73 + 11) & 0xff) as u8,
                        ((i * 19 + 5) & 0xff) as u8,
                    )
                })
                .collect();

            for &width in &widths {
                let height = (num_colors / width + 2).max(3);
                let mut argb = Vec::with_capacity(width * height);
                for idx in 0..width * height {
                    // Ensure all `num_colors` appear at least once when image has enough pixels.
                    let c = palette[idx % num_colors];
                    argb.push(c);
                }

                let out = try_apply_color_indexing(&argb, width, height, MAX_PALETTE_SIZE)
                    .expect("<= 256 colors must succeed");
                let actual_colors = out.delta_palette.len();
                assert_eq!(out.pack_bits, palette_pack_bits(actual_colors));
                assert_eq!(out.packed_width, subsample_size(width, out.pack_bits));
                assert!(
                    out.pixels.iter().all(|&p| argb_alpha(p) == 255),
                    "RFC 9649 index carrier alpha must be 255"
                );

                // Decode via production reverse_transform::apply_color_indexing_transform.
                let table_rgba = undo_delta_palette_rgba(&out.delta_palette);
                let mut buf = vec![0u8; width * height * 4];
                let packed_rgba = argb_to_rgba(&out.pixels);
                buf[..packed_rgba.len()].copy_from_slice(&packed_rgba);

                decode_palette(
                    &mut buf,
                    width as u16,
                    height as u16,
                    actual_colors as u16,
                    &table_rgba,
                );
                assert_eq!(
                    buf,
                    argb_to_rgba(&argb),
                    "palette mismatch for num_colors={num_colors}, width={width}, height={height}"
                );
            }
        }
    }

    #[test]
    fn color_indexing_returns_none_when_exceeding_max_colors() {
        let argb: Vec<u32> = (0..257u32).map(|i| 0xff00_0000 | i).collect();
        assert!(try_apply_color_indexing(&argb, 257, 1, MAX_PALETTE_SIZE).is_none());
        assert!(try_apply_color_indexing(&argb[..17], 17, 1, 16).is_none());
        assert!(try_apply_color_indexing(&argb[..16], 16, 1, 16).is_some());
    }
}
