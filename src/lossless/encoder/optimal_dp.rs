//! TraceBack Optimal Backward Reference Parsing (bounded-memory segmented forward shortest-path DP).

use super::color_cache::ColorCache;
use super::cost::{prefix_encode, prefix_extra_bits};
use super::huffman::HuffmanCode;
use super::lz77::{
    argb_alpha, argb_blue, argb_green, argb_red, common_match_len, distance_to_plane_code,
    BackwardRefs, BoxNeighborDists, DistExtentCache, RefToken, SlidingHashChain,
    BOX_MAX_PLANE_CODE, BOX_SINGLE_PIXEL_NEIGHBORS, MAX_MATCH_LENGTH, NUM_DISTANCE_CODES,
    NUM_GREEN_AND_LENGTH_CODES,
};
use super::stream_plan::{EntropyCoding, HuffmanTreeGroup};

/// Maximum pixels per DP segment (`256 Ki` -> ~2.5 MiB fixed scratch even on `16384x16384` images).
pub(crate) const DP_SEGMENT_SIZE: usize = 262_144;

/// Bit-cost penalty for symbols absent from the current iteration's Huffman tree.
const UNSEEN_SYMBOL_PENALTY: f32 = 16.0;

/// Exact sub-length relaxation ceiling; lengths `> 24` sample VP8L prefix-code boundaries plus tail.
const EXACT_SUBLEN_LIMIT: usize = 24;

/// Constant-run length threshold triggering the O(1) RLE fast path inside DP.
const CONSTANT_RUN_FAST_THRESHOLD: usize = 64;

/// VP8L length prefix boundaries strictly above `EXACT_SUBLEN_LIMIT`, covering all 24 length
/// prefix classes (`0..=23`, including symbol 22 upper bound `3072`).
const LONG_LEN_BOUNDARIES: [usize; 18] = [
    25, 32, 33, 48, 49, 64, 65, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072,
];

/// Compact cache-friendly bit-cost tables for one VP8L Huffman tree group.
struct GroupCost {
    green: Vec<f32>,
    red: [f32; 256],
    blue: [f32; 256],
    alpha: [f32; 256],
    length_sym: [f32; 24],
    short_len: [f32; 65],
    dist_sym: [f32; NUM_DISTANCE_CODES],
    min_dist_cost_from_sym: [f32; NUM_DISTANCE_CODES],
    plane_code_2d: [f32; 121],
    min_box1_cost: f32,
}

impl GroupCost {
    fn from_trees(trees: &HuffmanTreeGroup, cache_bits: u8) -> Self {
        let cache_size = if cache_bits > 0 {
            1usize << cache_bits
        } else {
            0
        };
        let green_len = NUM_GREEN_AND_LENGTH_CODES + cache_size;
        let mut green = vec![UNSEEN_SYMBOL_PENALTY; green_len];
        for (sym, slot) in green.iter_mut().enumerate() {
            *slot = tree_sym_cost(&trees.green, sym);
        }

        let mut red = [UNSEEN_SYMBOL_PENALTY; 256];
        let mut blue = [UNSEEN_SYMBOL_PENALTY; 256];
        let mut alpha = [UNSEEN_SYMBOL_PENALTY; 256];
        for sym in 0..256 {
            red[sym] = tree_sym_cost(&trees.red, sym);
            blue[sym] = tree_sym_cost(&trees.blue, sym);
            alpha[sym] = tree_sym_cost(&trees.alpha, sym);
        }

        let mut length_sym = [UNSEEN_SYMBOL_PENALTY; 24];
        for (sym, slot) in length_sym.iter_mut().enumerate() {
            *slot = green[256 + sym] + f32::from(prefix_extra_bits(sym as u8));
        }

        let mut short_len = [0.0f32; 65];
        for (len, slot) in short_len.iter_mut().enumerate().skip(1) {
            let (sym, _, _) = prefix_encode(len as u32);
            *slot = length_sym[usize::from(sym)];
        }

        let mut dist_sym = [UNSEEN_SYMBOL_PENALTY; NUM_DISTANCE_CODES];
        for (sym, slot) in dist_sym.iter_mut().enumerate() {
            *slot = tree_sym_cost(&trees.dist, sym) + f32::from(prefix_extra_bits(sym as u8));
        }

        let mut min_dist_cost_from_sym = [f32::INFINITY; NUM_DISTANCE_CODES];
        let mut running = f32::INFINITY;
        for sym in (0..NUM_DISTANCE_CODES).rev() {
            if dist_sym[sym] < running {
                running = dist_sym[sym];
            }
            min_dist_cost_from_sym[sym] = running;
        }

        let mut plane_code_2d = [0.0f32; 121];
        for (pc, slot) in plane_code_2d.iter_mut().enumerate().skip(1) {
            let (sym, _, _) = prefix_encode(pc as u32);
            *slot = dist_sym[usize::from(sym)];
        }
        let mut min_box1_cost = f32::INFINITY;
        for &dc in &plane_code_2d[1..=BOX_SINGLE_PIXEL_NEIGHBORS] {
            let c = dc + short_len[1];
            if c < min_box1_cost {
                min_box1_cost = c;
            }
        }

        Self {
            green,
            red,
            blue,
            alpha,
            length_sym,
            short_len,
            dist_sym,
            min_dist_cost_from_sym,
            plane_code_2d,
            min_box1_cost,
        }
    }

    #[inline]
    fn literal_cost(&self, argb: u32) -> f32 {
        self.green[usize::from(argb_green(argb))]
            + self.red[usize::from(argb_red(argb))]
            + self.blue[usize::from(argb_blue(argb))]
            + self.alpha[usize::from(argb_alpha(argb))]
    }

    #[inline]
    fn cache_cost(&self, idx: u16) -> f32 {
        self.green[NUM_GREEN_AND_LENGTH_CODES + usize::from(idx)]
    }

    #[inline]
    fn length_cost(&self, len: usize) -> f32 {
        if len < self.short_len.len() {
            self.short_len[len]
        } else {
            let (sym, _, _) = prefix_encode(len as u32);
            self.length_sym[usize::from(sym)]
        }
    }

    #[inline]
    fn dist_cost(&self, plane_code: u32) -> f32 {
        if plane_code <= 120 {
            self.plane_code_2d[plane_code as usize]
        } else {
            let (sym, _, _) = prefix_encode(plane_code);
            self.dist_sym[usize::from(sym)]
        }
    }
}

#[inline]
fn tree_sym_cost(tree: &HuffmanCode, sym: usize) -> f32 {
    tree.symbol_bit_length(sym)
        .map_or(UNSEEN_SYMBOL_PENALTY, f32::from)
}

/// Spatial or global bit-cost model derived from compiled VP8L Huffman trees.
pub(crate) struct CostModel(CostModelInner);

enum CostModelInner {
    Single(Box<GroupCost>),
    Meta {
        huffman_bits: u8,
        block_width: usize,
        tile_to_group: Vec<u16>,
        groups: Vec<GroupCost>,
    },
}

impl CostModel {
    pub(crate) fn from_coding(coding: &EntropyCoding, cache_bits: u8) -> Self {
        let inner = match coding {
            EntropyCoding::Single(trees) => {
                CostModelInner::Single(Box::new(GroupCost::from_trees(trees, cache_bits)))
            }
            EntropyCoding::Meta(meta) => CostModelInner::Meta {
                huffman_bits: meta.huffman_bits,
                block_width: meta.block_width,
                tile_to_group: meta.tile_to_group.clone(),
                groups: meta
                    .groups
                    .iter()
                    .map(|g| GroupCost::from_trees(g, cache_bits))
                    .collect(),
            },
        };
        Self(inner)
    }

    #[inline]
    fn group_at(&self, x: usize, y: usize) -> &GroupCost {
        match &self.0 {
            CostModelInner::Single(g) => g,
            CostModelInner::Meta {
                huffman_bits,
                block_width,
                tile_to_group,
                groups,
            } => {
                let tile_idx = (y >> *huffman_bits) * *block_width + (x >> *huffman_bits);
                &groups[usize::from(tile_to_group[tile_idx])]
            }
        }
    }
}

#[derive(Copy, Clone, Default)]
struct MatchCand {
    len: u16,
    dist: u32,
    dist_cost: f32,
}

/// Inserts `(len, dist, dist_cost)` into a small Pareto-optimal list ordered by ascending `len`
/// and strictly ascending `dist_cost`.
#[inline]
fn insert_pareto(cands: &mut [MatchCand; 24], count: &mut usize, len: u16, dist: u32, dc: f32) {
    // Drop if an existing candidate is already >= len with <= dc.
    let mut i = 0usize;
    while i < *count {
        let c = cands[i];
        if c.len >= len && c.dist_cost <= dc {
            return;
        }
        i += 1;
    }

    // Remove any existing candidate dominated by the new one (c.len <= len && c.dist_cost >= dc).
    let mut write = 0usize;
    for read in 0..*count {
        let c = cands[read];
        if !(c.len <= len && c.dist_cost >= dc) {
            cands[write] = c;
            write += 1;
        }
    }
    *count = write;

    if *count >= cands.len() {
        return;
    }

    // Keep sorted by ascending `len`.
    let mut pos = *count;
    while pos > 0 && cands[pos - 1].len > len {
        cands[pos] = cands[pos - 1];
        pos -= 1;
    }
    cands[pos] = MatchCand {
        len,
        dist,
        dist_cost: dc,
    };
    *count += 1;
}

/// Computes the minimum-cost backward-reference parse for `argb` under `cost_model` using
/// bounded-memory segmented TraceBack DP, writing coalesced tokens into `out`.
///
/// Returns `false` (clearing `out`) if the emitted token count would exceed `max_tokens`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimal_dp_parse_into(
    argb: &[u32],
    width: usize,
    box_only: bool,
    cache_bits: u8,
    cost_model: &CostModel,
    max_chain: usize,
    max_tokens: usize,
    chain: Option<&mut SlidingHashChain>,
    out: &mut BackwardRefs,
) -> bool {
    optimal_dp_parse_segmented(
        argb,
        width,
        box_only,
        cache_bits,
        cost_model,
        max_chain,
        DP_SEGMENT_SIZE,
        max_tokens,
        chain,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn optimal_dp_parse_segmented(
    argb: &[u32],
    width: usize,
    box_only: bool,
    cache_bits: u8,
    cost_model: &CostModel,
    max_chain: usize,
    segment_size: usize,
    max_tokens: usize,
    mut chain: Option<&mut SlidingHashChain>,
    out: &mut BackwardRefs,
) -> bool {
    out.clear();
    let n = argb.len();
    if n == 0 {
        return true;
    }
    let seg_cap = segment_size.max(1).min(n);

    if let Some(c) = chain.as_deref_mut() {
        c.reset();
    }
    let mut cache = (cache_bits > 0).then(|| ColorCache::new(cache_bits));

    // Shared disjoint `(direct, box_only)` 2D neighborhood distances for `width`.
    let dists = BoxNeighborDists::for_width(width);
    let active_direct = dists.direct_slice();
    let box_only_dists = dists.box_only_slice();
    let box_single_dists = dists.box_single_slice();
    let mut direct_end = [0usize; 4];
    let mut box_end = [0usize; BOX_MAX_PLANE_CODE as usize];
    let mut extent_cache = DistExtentCache::default();

    // Bounded reusable segment DP scratch (<= 2.5 MiB for default 262_144 segment).
    let mut dp_cost = vec![f32::INFINITY; seg_cap + 1];
    let mut dp_len = vec![0u16; seg_cap + 1];
    let mut dp_dist = vec![0u32; seg_cap + 1];
    let mut seg_tokens: Vec<RefToken> = Vec::with_capacity(seg_cap.min(4096));

    let mut x = 0usize;
    let mut y = 0usize;
    let mut run_end = 0usize;

    let mut seg_start = 0usize;
    while seg_start < n {
        let seg_end = (seg_start + seg_cap).min(n);
        let seg_len = seg_end - seg_start;

        dp_cost[..=seg_len].fill(f32::INFINITY);
        dp_cost[0] = 0.0;
        dp_len[0] = 0;

        for rel in 0..seg_len {
            let pos = seg_start + rel;
            let base = dp_cost[rel];
            let pixel = argb[pos];

            if let Some(c) = chain.as_deref_mut() {
                c.advance_to(argb, pos);
            }
            let cache_hit = cache.as_mut().and_then(|c| c.lookup_or_insert(pixel));

            if !base.is_finite() {
                x += 1;
                if x == width {
                    x = 0;
                    y += 1;
                }
                continue;
            }

            let group = cost_model.group_at(x, y);

            // 1. Single-pixel Literal or Color Cache hit transition (`rel -> rel + 1`).
            let single_cost = match cache_hit {
                Some(idx) => group.cache_cost(idx),
                None => group.literal_cost(pixel),
            };
            let next_single = base + single_cost;
            if next_single < dp_cost[rel + 1] {
                dp_cost[rel + 1] = next_single;
                dp_len[rel + 1] = 0;
            }

            let seg_max_len = (seg_end - pos).min(MAX_MATCH_LENGTH);

            // 2. O(1) fast path inside long constant runs (`argb[pos - 1] == argb[pos] == ...`).
            if pos >= 1 && pixel == argb[pos - 1] {
                if pos >= run_end {
                    let mut r = pos + 1;
                    while r < n && argb[r] == pixel {
                        r += 1;
                    }
                    run_end = r;
                }
                let rem = (run_end - pos).min(seg_max_len);
                if rem >= CONSTANT_RUN_FAST_THRESHOLD {
                    let pc1 = distance_to_plane_code(width, 1);
                    let dc1 = group.dist_cost(pc1);
                    let c = base + dc1 + group.length_cost(rem);
                    let dst = rel + rem;
                    if c < dp_cost[dst] {
                        dp_cost[dst] = c;
                        dp_len[dst] = rem as u16;
                        dp_dist[dst] = 1;
                    }
                    x += 1;
                    if x == width {
                        x = 0;
                        y += 1;
                    }
                    continue;
                }
            }

            // 3. Collect Pareto-optimal length >= 2 matches + cheap 1-pixel 2D neighbor copies.
            let mut cands = [MatchCand::default(); 24];
            let mut cand_count = 0usize;
            let mut best_len1: Option<(u32, f32)> = None;
            let mut best_overall_len = 0usize;
            let mut best_far_len = 1usize;
            let mut best_far_dc = f32::INFINITY;
            let max_2d_dist = (7 * width + 8).min(pos);

            let mut consider_len1 = |dist: usize, pc: u32, dc: f32| {
                if pc <= 4 || cache_hit.is_none() {
                    let c1 = dc + group.length_cost(1);
                    if best_len1.map_or(true, |(_, prev)| c1 < prev) {
                        best_len1 = Some((dist as u32, c1));
                    }
                }
            };

            for (slot, &d) in active_direct.iter().enumerate() {
                if pos < d {
                    continue;
                }
                let limit_end = (pos + MAX_MATCH_LENGTH).min(n);
                let end = if direct_end[slot] > pos {
                    let cur = direct_end[slot];
                    if cur < limit_end {
                        cur + common_match_len(argb, cur - d, cur, limit_end - cur)
                    } else {
                        cur
                    }
                } else if argb[pos - d] == pixel {
                    pos + common_match_len(argb, pos - d, pos, limit_end - pos)
                } else {
                    pos
                };
                direct_end[slot] = end;
                let mlen = (end - pos).min(seg_max_len);
                if mlen > 0 {
                    if mlen > best_overall_len {
                        best_overall_len = mlen;
                    }
                    let pc = dists.direct_pc[slot];
                    let dc = group.dist_cost(pc);
                    if !box_only && d > max_2d_dist && mlen > best_far_len {
                        best_far_len = mlen;
                        best_far_dc = dc;
                    }
                    // Always score the 1-pixel prefix alongside multi-pixel direct matches.
                    consider_len1(d, pc, dc);
                    if mlen >= 2 {
                        insert_pareto(&mut cands, &mut cand_count, mlen as u16, d as u32, dc);
                    }
                }
            }

            if box_only {
                // Direct zero-hash-chain scan over all remaining `<= 28` offsets with plane_code <= 32,
                // reusing O(N) amortized `box_end[i]` extents just like `direct_end`.
                for (i, &dist) in box_only_dists.iter().enumerate() {
                    if dist > pos {
                        continue;
                    }
                    let limit_end = (pos + MAX_MATCH_LENGTH).min(n);
                    let end = if box_end[i] > pos {
                        let cur = box_end[i];
                        if cur < limit_end {
                            cur + common_match_len(argb, cur - dist, cur, limit_end - cur)
                        } else {
                            cur
                        }
                    } else if argb[pos - dist] == pixel {
                        pos + common_match_len(argb, pos - dist, pos, limit_end - pos)
                    } else {
                        pos
                    };
                    box_end[i] = end;
                    let mlen = (end - pos).min(seg_max_len);
                    if mlen == 0 {
                        continue;
                    }
                    let pc = dists.box_only_pc[i];
                    let dc = group.dist_cost(pc);
                    if i < dists.box_single_len {
                        consider_len1(dist, pc, dc);
                    }
                    if mlen >= 2 {
                        insert_pareto(&mut cands, &mut cand_count, mlen as u16, dist as u32, dc);
                    }
                }
            } else {
                if let Some(c) = chain.as_deref() {
                    c.for_each_dp_chain_match(
                        argb,
                        pos,
                        seg_max_len,
                        width,
                        max_chain,
                        best_overall_len,
                        best_far_len,
                        best_far_dc,
                        &group.dist_sym,
                        &group.min_dist_cost_from_sym,
                        &mut extent_cache,
                        |mlen, dist| {
                            let pc = distance_to_plane_code(width, dist);
                            let dc = group.dist_cost(pc);
                            if mlen == 1 {
                                consider_len1(dist, pc, dc);
                            } else {
                                insert_pareto(
                                    &mut cands,
                                    &mut cand_count,
                                    mlen as u16,
                                    dist as u32,
                                    dc,
                                );
                            }
                        },
                    );
                }

                // Inspect remaining 1-pixel 2D neighbors only when a box copy can beat `single_cost`
                // and `best_len1`.
                let len1_floor = best_len1.map_or(single_cost, |(_, c)| c.min(single_cost));
                if !box_single_dists.is_empty() && group.min_box1_cost < len1_floor {
                    for (i, &dist) in box_single_dists.iter().enumerate() {
                        if dist > pos || argb[pos - dist] != pixel {
                            continue;
                        }
                        let pc = dists.box_only_pc[i];
                        if pc > 4 && cache_hit.is_some() {
                            continue;
                        }
                        let c1 = group.dist_cost(pc) + group.length_cost(1);
                        if best_len1.map_or(true, |(_, prev)| c1 < prev) {
                            best_len1 = Some((dist as u32, c1));
                        }
                    }
                }
            }

            if let Some((dist1, c1)) = best_len1 {
                let total = base + c1;
                if total < dp_cost[rel + 1] {
                    dp_cost[rel + 1] = total;
                    dp_len[rel + 1] = 1;
                    dp_dist[rel + 1] = dist1;
                }
            }

            // 4. Relax Pareto-optimal matches across sub-lengths.
            let mut prev_max_len = 1usize;
            for cand in &cands[..cand_count] {
                let max_m = usize::from(cand.len);
                let dist = cand.dist;
                let base_dc = base + cand.dist_cost;

                let lo = prev_max_len + 1;
                let exact_hi = max_m.min(EXACT_SUBLEN_LIMIT);
                for len in lo..=exact_hi {
                    let c = base_dc + group.length_cost(len);
                    let dst = rel + len;
                    if c < dp_cost[dst] {
                        dp_cost[dst] = c;
                        dp_len[dst] = len as u16;
                        dp_dist[dst] = dist;
                    }
                }

                if max_m > EXACT_SUBLEN_LIMIT {
                    for &b in &LONG_LEN_BOUNDARIES {
                        if b >= lo && b < max_m {
                            let c = base_dc + group.length_cost(b);
                            let dst = rel + b;
                            if c < dp_cost[dst] {
                                dp_cost[dst] = c;
                                dp_len[dst] = b as u16;
                                dp_dist[dst] = dist;
                            }
                        }
                    }
                    if max_m > lo && max_m - 1 > EXACT_SUBLEN_LIMIT {
                        let lm1 = max_m - 1;
                        let c = base_dc + group.length_cost(lm1);
                        let dst = rel + lm1;
                        if c < dp_cost[dst] {
                            dp_cost[dst] = c;
                            dp_len[dst] = lm1 as u16;
                            dp_dist[dst] = dist;
                        }
                    }
                    let c = base_dc + group.length_cost(max_m);
                    let dst = rel + max_m;
                    if c < dp_cost[dst] {
                        dp_cost[dst] = c;
                        dp_len[dst] = max_m as u16;
                        dp_dist[dst] = dist;
                    }
                }

                prev_max_len = max_m;
            }

            x += 1;
            if x == width {
                x = 0;
                y += 1;
            }
        }

        // Backward trace for this segment and append coalesced tokens into `out`.
        seg_tokens.clear();
        let mut cur = seg_len;
        while cur > 0 {
            let len = dp_len[cur];
            if len == 0 {
                seg_tokens.push(RefToken::Literals(1));
                cur -= 1;
            } else {
                seg_tokens.push(RefToken::Copy {
                    len,
                    dist: dp_dist[cur],
                });
                cur -= usize::from(len);
            }
        }
        for &tok in seg_tokens.iter().rev() {
            let ok = match tok {
                RefToken::Literals(_) => out.try_push_literal(max_tokens),
                RefToken::Copy { len, dist } => out.try_push_copy(len, dist, max_tokens),
            };
            if !ok {
                return false;
            }
        }

        seg_start = seg_end;
    }

    true
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::lossless::encoder::bit_writer::BitWriter;
    use crate::lossless::encoder::config::EncodeConfig;
    use crate::lossless::encoder::encode_frame_lossless_with_config;
    use crate::lossless::encoder::lz77::{pack_argb, TokenSource};
    use crate::lossless::encoder::stream_plan::{
        evaluate_tokens_with_entropy, select_stream_plan_with_config, BestStreamPlan,
    };
    use crate::lossless::encoder::write_image_stream_plan;
    use crate::{ColorType, WebPDecoder};

    fn wrap_vp8l_in_riff(vp8l: &[u8]) -> Vec<u8> {
        let padded = vp8l.len() + (vp8l.len() & 1);
        let mut webp = Vec::with_capacity(20 + padded);
        webp.extend_from_slice(b"RIFF");
        webp.extend_from_slice(&((12 + padded) as u32).to_le_bytes());
        webp.extend_from_slice(b"WEBPVP8L");
        webp.extend_from_slice(&(vp8l.len() as u32).to_le_bytes());
        webp.extend_from_slice(vp8l);
        if vp8l.len() & 1 == 1 {
            webp.push(0);
        }
        webp
    }

    fn assert_dual_decode_rgba(webp: &[u8], w: u32, h: u32, expected_argb: &[u32]) {
        let expected_rgba: Vec<u8> = expected_argb
            .iter()
            .flat_map(|&p| [argb_red(p), argb_green(p), argb_blue(p), argb_alpha(p)])
            .collect();

        let mut dec = WebPDecoder::new(Cursor::new(webp)).unwrap();
        assert_eq!(dec.dimensions(), (w, h));
        let mut ours = vec![0u8; expected_rgba.len()];
        dec.read_image(&mut ours).unwrap();
        assert_eq!(ours, expected_rgba, "image-webp decode mismatch");

        let lw = webp::Decoder::new(webp)
            .decode()
            .expect("libwebp decode failed");
        assert_eq!((lw.width(), lw.height()), (w, h));
        assert_eq!(&*lw, expected_rgba.as_slice(), "libwebp decode mismatch");
    }

    #[test]
    fn segmented_dp_handles_cross_segment_copies_and_color_cache_hits() {
        let width = 16usize;
        let height = 16usize;
        // 4 segments of 64 pixels each: repeat segment 0's rich pattern verbatim in segments 1..3
        // with interspersed single cached colors to force cross-segment copies AND cross-segment
        // color-cache hits.
        let mut state = 0x517c_c1b7_2722_0a95u64;
        let base_seg: Vec<u32> = (0..64)
            .map(|i| {
                if i % 9 == 0 {
                    pack_argb(255, 250, 10, 20)
                } else {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    pack_argb(
                        255,
                        (state & 0xff) as u8,
                        ((state >> 8) & 0xff) as u8,
                        ((state >> 16) & 0xff) as u8,
                    )
                }
            })
            .collect();
        let mut argb = Vec::with_capacity(width * height);
        for seg in 0..4usize {
            if seg == 2 {
                // Alternate cached colors from seg 0 with a copy from seg 0.
                for i in 0..16 {
                    argb.push(base_seg[(i * 3) % 64]);
                }
                argb.extend_from_slice(&base_seg[16..64]);
            } else {
                argb.extend_from_slice(&base_seg);
            }
        }

        let mut cfg = EncodeConfig::balanced();
        cfg.use_meta_huffman = false;
        cfg.max_cache_bits = 6;
        let initial = select_stream_plan_with_config(&argb, width, height, true, cfg);
        let cost_model = CostModel::from_coding(&initial.coding, 6);

        let mut chain = SlidingHashChain::new(argb.len());
        let mut refs = BackwardRefs::default();
        assert!(optimal_dp_parse_segmented(
            &argb,
            width,
            false,
            6,
            &cost_model,
            32,
            64,
            crate::lossless::encoder::lz77::MAX_SPECULATIVE_TOKENS,
            Some(&mut chain),
            &mut refs,
        ));

        // Verify at least one copy reaches across a 64-pixel segment boundary (`dist >= 64`).
        assert!(
            refs.tokens
                .iter()
                .any(|t| matches!(t, RefToken::Copy { dist, .. } if *dist >= 64)),
            "expected cross-segment backward copy with dist >= 64"
        );

        // Verify DP token-budget abort returns `false` and leaves `out` empty cleanly.
        let mut aborted = BackwardRefs::default();
        assert!(!optimal_dp_parse_segmented(
            &argb,
            width,
            false,
            6,
            &cost_model,
            32,
            64,
            2,
            Some(&mut chain),
            &mut aborted,
        ));
        assert!(aborted.tokens.is_empty());

        let tokens = TokenSource::Explicit(refs);
        let (cb, coding, exact_bits) =
            evaluate_tokens_with_entropy(&argb, &tokens, width, height, true, cfg);
        let plan = BestStreamPlan {
            tokens,
            cache_bits: cb,
            coding,
            box_preferred: false,
            exact_stream_bits: exact_bits,
        };

        let mut vp8l = Vec::new();
        {
            let mut bw = BitWriter::new(&mut vp8l);
            bw.write_bits(0x2f, 8).unwrap();
            bw.write_bits((width - 1) as u64, 14).unwrap();
            bw.write_bits((height - 1) as u64, 14).unwrap();
            bw.write_bit(true).unwrap();
            bw.write_bits(0, 3).unwrap();
            bw.write_bit(false).unwrap();
            write_image_stream_plan(&mut bw, &argb, &plan, width, true).unwrap();
            bw.flush().unwrap();
        }
        assert_dual_decode_rgba(
            &wrap_vp8l_in_riff(&vp8l),
            width as u32,
            height as u32,
            &argb,
        );
    }

    #[test]
    fn optimal_dp_improves_over_greedy_and_is_deterministic() {
        // Composite structured sprite/UI pattern where greedy lazy matching makes suboptimal
        // copy-boundary splits relative to real Huffman + Color Cache bit costs.
        let width = 64usize;
        let height = 64usize;
        let palette = [
            [12u8, 24, 36, 255],
            [240, 235, 220, 255],
            [50, 120, 210, 255],
            [210, 60, 40, 255],
            [30, 170, 90, 255],
            [180, 180, 190, 255],
            [90, 40, 140, 255],
            [250, 190, 20, 255],
            [0, 0, 0, 0],
            [80, 90, 100, 180],
        ];
        let mut rgba = Vec::with_capacity(width * height * 4);
        let mut argb = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let idx = if (x % 13 < 4) && (y % 11 < 3) {
                    (x + y * 3) % palette.len()
                } else if y % 7 == 0 {
                    (x / 3 + y) % 5
                } else {
                    ((x ^ y) + (x / 8) * 3) % palette.len()
                };
                let c = palette[idx];
                rgba.extend_from_slice(&c);
                argb.push(pack_argb(c[3], c[0], c[1], c[2]));
            }
        }

        let mut cfg_greedy = EncodeConfig::balanced();
        cfg_greedy.dp_iterations = 0;
        let mut out_greedy = Vec::new();
        encode_frame_lossless_with_config(
            &mut out_greedy,
            &rgba,
            width as u32,
            height as u32,
            ColorType::Rgba8,
            cfg_greedy,
            false,
        )
        .unwrap();

        let mut cfg_dp = cfg_greedy;
        cfg_dp.dp_iterations = 2;
        cfg_dp.dp_chain_depth = 64;
        let mut out_dp1 = Vec::new();
        encode_frame_lossless_with_config(
            &mut out_dp1,
            &rgba,
            width as u32,
            height as u32,
            ColorType::Rgba8,
            cfg_dp,
            false,
        )
        .unwrap();
        let mut out_dp2 = Vec::new();
        encode_frame_lossless_with_config(
            &mut out_dp2,
            &rgba,
            width as u32,
            height as u32,
            ColorType::Rgba8,
            cfg_dp,
            false,
        )
        .unwrap();

        assert_eq!(
            out_dp1, out_dp2,
            "Optimal DP must be strictly deterministic"
        );
        assert!(
            out_dp1.len() < out_greedy.len(),
            "expected Optimal DP ({} B) to strictly beat greedy ({} B)",
            out_dp1.len(),
            out_greedy.len()
        );
        assert_dual_decode_rgba(
            &wrap_vp8l_in_riff(&out_dp1),
            width as u32,
            height as u32,
            &argb,
        );
    }

    #[test]
    fn dp_handles_periodic_1024_row_pattern_with_amortized_direct_extents() {
        // 64x1024 repeating alternating-column stripes: without O(N) amortized `direct_end`,
        // every pixel would re-scan 4096 pixels against `dist = width` (`268M` compares).
        let width = 64usize;
        let height = 1024usize;
        let argb: Vec<u32> = (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| {
                    let stripe = ((x + (y & 1) * 0) & 3) as u8;
                    pack_argb(255, stripe * 60, 255 - stripe * 50, stripe * 40)
                })
            })
            .collect();

        let mut cfg = EncodeConfig::high();
        cfg.use_meta_huffman = false;
        let plan = select_stream_plan_with_config(&argb, width, height, true, cfg);

        let mut vp8l = Vec::new();
        {
            let mut bw = BitWriter::new(&mut vp8l);
            bw.write_bits(0x2f, 8).unwrap();
            bw.write_bits((width - 1) as u64, 14).unwrap();
            bw.write_bits((height - 1) as u64, 14).unwrap();
            bw.write_bit(true).unwrap();
            bw.write_bits(0, 3).unwrap();
            bw.write_bit(false).unwrap();
            write_image_stream_plan(&mut bw, &argb, &plan, width, true).unwrap();
            bw.flush().unwrap();
        }
        assert!(
            vp8l.len() < 1024,
            "periodic 64x1024 pattern should compress to < 1 KiB, got {} B",
            vp8l.len()
        );
        assert_dual_decode_rgba(
            &wrap_vp8l_in_riff(&vp8l),
            width as u32,
            height as u32,
            &argb,
        );

        // Non-direct period-4 repeating pattern on 128x1024 (dist = 4, not in direct_dists):
        // verifies `DistExtentCache` prevents O(N * 4096) rescanning on non-direct periodic matches.
        let p4_w = 128usize;
        let p4_h = 1024usize;
        let p4_colors = [
            pack_argb(255, 10, 20, 30),
            pack_argb(255, 200, 50, 80),
            pack_argb(255, 40, 220, 90),
            pack_argb(255, 90, 110, 240),
        ];
        let p4_argb: Vec<u32> = (0..p4_w * p4_h)
            .map(|i| p4_colors[(i + (i / p4_w) * 2) & 3])
            .collect();
        let p4_plan = select_stream_plan_with_config(&p4_argb, p4_w, p4_h, true, cfg);
        let mut p4_vp8l = Vec::new();
        {
            let mut bw = BitWriter::new(&mut p4_vp8l);
            bw.write_bits(0x2f, 8).unwrap();
            bw.write_bits((p4_w - 1) as u64, 14).unwrap();
            bw.write_bits((p4_h - 1) as u64, 14).unwrap();
            bw.write_bit(true).unwrap();
            bw.write_bits(0, 3).unwrap();
            bw.write_bit(false).unwrap();
            write_image_stream_plan(&mut bw, &p4_argb, &p4_plan, p4_w, true).unwrap();
            bw.flush().unwrap();
        }
        assert!(
            p4_vp8l.len() < 2048,
            "periodic 128x1024 period-4 pattern should compress to < 2 KiB, got {} B",
            p4_vp8l.len()
        );
        assert_dual_decode_rgba(
            &wrap_vp8l_in_riff(&p4_vp8l),
            p4_w as u32,
            p4_h as u32,
            &p4_argb,
        );
    }

    #[test]
    fn box_dp_handles_alternating_two_color_periodic_pattern_in_amortized_linear_time() {
        // 64x1024 alternating 2-color prefix + repeating pair (`dist = 2` is a non-direct Box offset
        // with plane_code <= 32): without `box_end` extent tracking, every pixel would rescan up to
        // 4096 pixels at `dist = 2`.
        let width = 64usize;
        let height = 1024usize;
        let c0 = pack_argb(255, 20, 40, 60);
        let c1 = pack_argb(255, 220, 180, 90);
        let mut argb = Vec::with_capacity(width * height);
        for i in 0..width * height {
            if i < 16 {
                argb.push(pack_argb(255, (i * 15) as u8, 80, (255 - i * 11) as u8));
            } else {
                argb.push(if i & 1 == 0 { c0 } else { c1 });
            }
        }

        let mut cfg = EncodeConfig::balanced();
        cfg.use_meta_huffman = false;
        let initial = select_stream_plan_with_config(&argb, width, height, true, cfg);
        let cost_model = CostModel::from_coding(&initial.coding, initial.cache_bits);

        let mut refs = BackwardRefs::default();
        assert!(optimal_dp_parse_into(
            &argb,
            width,
            true,
            initial.cache_bits,
            &cost_model,
            16,
            crate::lossless::encoder::lz77::MAX_SPECULATIVE_TOKENS,
            None,
            &mut refs,
        ));
        let tokens = TokenSource::Explicit(refs);
        let (cb, coding, exact_bits) =
            evaluate_tokens_with_entropy(&argb, &tokens, width, height, true, cfg);
        let plan = BestStreamPlan {
            tokens,
            cache_bits: cb,
            coding,
            box_preferred: true,
            exact_stream_bits: exact_bits,
        };

        let mut vp8l = Vec::new();
        {
            let mut bw = BitWriter::new(&mut vp8l);
            bw.write_bits(0x2f, 8).unwrap();
            bw.write_bits((width - 1) as u64, 14).unwrap();
            bw.write_bits((height - 1) as u64, 14).unwrap();
            bw.write_bit(true).unwrap();
            bw.write_bits(0, 3).unwrap();
            bw.write_bit(false).unwrap();
            write_image_stream_plan(&mut bw, &argb, &plan, width, true).unwrap();
            bw.flush().unwrap();
        }
        assert!(
            vp8l.len() < 512,
            "alternating 2-color 64x1024 pattern should compress to < 512 B, got {} B",
            vp8l.len()
        );
        assert_dual_decode_rgba(
            &wrap_vp8l_in_riff(&vp8l),
            width as u32,
            height as u32,
            &argb,
        );
    }
}
