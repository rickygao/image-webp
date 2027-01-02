//! Segmented TraceBack Optimal Backward Reference Parsing.

use super::color_cache::ColorCache;
use super::cost::{prefix_encode, prefix_extra_bits};
use super::huffman::HuffmanCode;
use super::lz77::{
    distance_to_plane_code, extend_match_end, is_cacheable_single_copy, BackwardRefs,
    BoxNeighborDists, DistExtentCache, DpChainQuery, RefToken, SlidingHashChain,
    BOX_MAX_PLANE_CODE, BOX_SINGLE_PIXEL_NEIGHBORS, MAX_MATCH_LENGTH, NUM_DISTANCE_CODES,
    NUM_GREEN_AND_LENGTH_CODES,
};
use super::meta_huffman::{MetaTileGrid, RasterCursor};
use super::pixel::{argb_alpha, argb_blue, argb_green, argb_red};
use super::stream_plan::{EntropyCoding, HuffmanTreeGroup};
use super::ImageView;

pub(crate) const DP_SEGMENT_SIZE: usize = 262_144;
const MAX_PARETO_CANDS: usize = 24;
const UNSEEN_SYMBOL_PENALTY: f32 = 16.0;
const EXACT_SUBLEN_LIMIT: usize = 24;
const CONSTANT_RUN_FAST_THRESHOLD: usize = 64;

// VP8L length prefix boundaries strictly above `EXACT_SUBLEN_LIMIT` across all 24 length classes.
const LONG_LEN_BOUNDARIES: [usize; 18] = [
    25, 32, 33, 48, 49, 64, 65, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072,
];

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

    fn literal_cost(&self, argb: u32) -> f32 {
        self.green[usize::from(argb_green(argb))]
            + self.red[usize::from(argb_red(argb))]
            + self.blue[usize::from(argb_blue(argb))]
            + self.alpha[usize::from(argb_alpha(argb))]
    }

    fn cache_cost(&self, idx: u16) -> f32 {
        self.green[NUM_GREEN_AND_LENGTH_CODES + usize::from(idx)]
    }

    fn length_cost(&self, len: usize) -> f32 {
        if len < self.short_len.len() {
            self.short_len[len]
        } else {
            let (sym, _, _) = prefix_encode(len as u32);
            self.length_sym[usize::from(sym)]
        }
    }

    fn dist_cost(&self, plane_code: u32) -> f32 {
        if plane_code <= 120 {
            self.plane_code_2d[plane_code as usize]
        } else {
            let (sym, _, _) = prefix_encode(plane_code);
            self.dist_sym[usize::from(sym)]
        }
    }
}

fn tree_sym_cost(tree: &HuffmanCode, sym: usize) -> f32 {
    tree.symbol_bit_length(sym)
        .map_or(UNSEEN_SYMBOL_PENALTY, f32::from)
}

pub(crate) struct CostModel(CostModelInner);

enum CostModelInner {
    Single(Box<GroupCost>),
    Meta {
        grid: MetaTileGrid,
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
                grid: meta.grid,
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

    fn group_at(&self, x: usize, y: usize) -> &GroupCost {
        match &self.0 {
            CostModelInner::Single(g) => g,
            CostModelInner::Meta {
                grid,
                tile_to_group,
                groups,
            } => {
                let tile_idx = grid.tile_index(x, y);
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

fn insert_pareto(
    cands: &mut [MatchCand; MAX_PARETO_CANDS],
    count: &mut usize,
    len: u16,
    dist: u32,
    dc: f32,
) {
    let mut i = 0usize;
    while i < *count {
        let c = cands[i];
        if c.len >= len && c.dist_cost <= dc {
            return;
        }
        i += 1;
    }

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

#[derive(Copy, Clone)]
pub(crate) struct DpConfig<'a> {
    pub(crate) box_only: bool,
    pub(crate) cache_bits: u8,
    pub(crate) cost_model: &'a CostModel,
    pub(crate) max_chain: usize,
    pub(crate) max_tokens: usize,
}

struct SegmentDpScratch {
    cost: Vec<f32>,
    len: Vec<u16>,
    dist: Vec<u32>,
    tokens: Vec<RefToken>,
}

impl SegmentDpScratch {
    fn new(seg_cap: usize) -> Self {
        Self {
            cost: vec![f32::INFINITY; seg_cap + 1],
            len: vec![0u16; seg_cap + 1],
            dist: vec![0u32; seg_cap + 1],
            tokens: Vec::with_capacity(seg_cap.min(4096)),
        }
    }

    fn reset(&mut self, seg_len: usize) {
        self.cost[..=seg_len].fill(f32::INFINITY);
        self.cost[0] = 0.0;
        self.len[0] = 0;
    }

    fn relax(&mut self, dst: usize, cost: f32, len: u16, dist: u32) {
        if cost < self.cost[dst] {
            self.cost[dst] = cost;
            self.len[dst] = len;
            self.dist[dst] = dist;
        }
    }

    fn traceback_into(
        &mut self,
        seg_len: usize,
        max_tokens: usize,
        out: &mut BackwardRefs,
    ) -> bool {
        self.tokens.clear();
        let mut cur = seg_len;
        while cur > 0 {
            let len = self.len[cur];
            if len == 0 {
                let mut lit_run = 1u32;
                cur -= 1;
                while cur > 0 && self.len[cur] == 0 {
                    lit_run += 1;
                    cur -= 1;
                }
                self.tokens.push(RefToken::Literals(lit_run));
            } else {
                self.tokens.push(RefToken::Copy {
                    len,
                    dist: self.dist[cur],
                });
                cur -= usize::from(len);
            }
        }
        for &tok in self.tokens.iter().rev() {
            let ok = match tok {
                RefToken::Literals(count) => out.try_push_literals(count, max_tokens),
                RefToken::Copy { len, dist } => out.try_push_copy(len, dist, max_tokens),
            };
            if !ok {
                return false;
            }
        }
        true
    }
}

struct MatchTrackers {
    dists: BoxNeighborDists,
    direct_end: [usize; 4],
    box_end: [usize; BOX_MAX_PLANE_CODE as usize],
    extent_cache: DistExtentCache,
    run_end: usize,
}

impl MatchTrackers {
    fn new(width: usize) -> Self {
        Self {
            dists: BoxNeighborDists::for_width(width),
            direct_end: [0; 4],
            box_end: [0; BOX_MAX_PLANE_CODE as usize],
            extent_cache: DistExtentCache::default(),
            run_end: 0,
        }
    }

    fn collect_matches_at(
        &mut self,
        view: ImageView<'_>,
        step: &PosStep,
        cfg: DpConfig<'_>,
        group: &GroupCost,
        chain: Option<&SlidingHashChain>,
        cands: &mut [MatchCand; MAX_PARETO_CANDS],
    ) -> (usize, Option<(u32, f32)>) {
        let argb = view.argb;
        let width = view.width;
        let pos = step.pos;
        let seg_max_len = step.seg_max_len;
        let pixel = argb[pos];

        let mut cand_count = 0usize;
        let mut best_len1: Option<(u32, f32)> = None;
        let mut best_overall_len = 0usize;
        let mut min_dc_len = 0usize;
        let mut min_dc = f32::INFINITY;

        let mut consider_len1 = |dist: usize, pc: u32, dc: f32| {
            if !is_cacheable_single_copy(pc) || step.cache_hit.is_none() {
                let c1 = dc + group.length_cost(1);
                if best_len1.map_or(true, |(_, prev)| c1 < prev) {
                    best_len1 = Some((dist as u32, c1));
                }
            }
        };

        for (slot, &d) in self.dists.direct_slice().iter().enumerate() {
            if pos < d {
                continue;
            }
            let mlen = extend_match_end(argb, pos, d, &mut self.direct_end[slot]).min(seg_max_len);
            if mlen > 0 {
                if mlen > best_overall_len {
                    best_overall_len = mlen;
                }
                let pc = self.dists.direct_pc[slot];
                let dc = group.dist_cost(pc);
                consider_len1(d, pc, dc);
                if mlen >= 2 {
                    if dc < min_dc || (dc == min_dc && mlen > min_dc_len) {
                        min_dc = dc;
                        min_dc_len = mlen;
                    }
                    insert_pareto(cands, &mut cand_count, mlen as u16, d as u32, dc);
                }
            }
        }

        if cfg.box_only {
            for (i, &dist) in self.dists.box_only_slice().iter().enumerate() {
                if dist > pos {
                    continue;
                }
                let mlen = extend_match_end(argb, pos, dist, &mut self.box_end[i]).min(seg_max_len);
                if mlen == 0 {
                    continue;
                }
                let pc = self.dists.box_only_pc[i];
                let dc = group.dist_cost(pc);
                if i < self.dists.box_single_len {
                    consider_len1(dist, pc, dc);
                }
                if mlen >= 2 {
                    insert_pareto(cands, &mut cand_count, mlen as u16, dist as u32, dc);
                }
            }
        } else {
            if let Some(c) = chain {
                c.for_each_dp_chain_match(
                    argb,
                    DpChainQuery {
                        pos,
                        max_len: seg_max_len,
                        width,
                        max_chain: cfg.max_chain,
                        direct_dists: self.dists.direct_slice(),
                        best_len: best_overall_len,
                        min_dc_len,
                        min_dc,
                        plane_code_2d_cost: &group.plane_code_2d,
                        dist_sym_cost: &group.dist_sym,
                        min_dist_cost_from_sym: &group.min_dist_cost_from_sym,
                    },
                    &mut self.extent_cache,
                    |mlen, dist, dc| {
                        insert_pareto(cands, &mut cand_count, mlen as u16, dist as u32, dc);
                    },
                );
            }

            let box_single_dists = self.dists.box_single_slice();
            let len1_floor = best_len1.map_or(step.single_cost, |(_, c)| c.min(step.single_cost));
            if !box_single_dists.is_empty() && group.min_box1_cost < len1_floor {
                for (i, &dist) in box_single_dists.iter().enumerate() {
                    if dist > pos || argb[pos - dist] != pixel {
                        continue;
                    }
                    let pc = self.dists.box_only_pc[i];
                    if is_cacheable_single_copy(pc) && step.cache_hit.is_some() {
                        continue;
                    }
                    let c1 = group.dist_cost(pc) + group.length_cost(1);
                    if best_len1.map_or(true, |(_, prev)| c1 < prev) {
                        best_len1 = Some((dist as u32, c1));
                    }
                }
            }
        }

        (cand_count, best_len1)
    }
}

struct PosStep {
    pos: usize,
    rel: usize,
    seg_max_len: usize,
    base: f32,
    single_cost: f32,
    cache_hit: Option<u16>,
}

fn try_relax_constant_run(
    dp: &mut SegmentDpScratch,
    view: ImageView<'_>,
    step: &PosStep,
    group: &GroupCost,
    run_end: &mut usize,
) -> bool {
    let pixel = view.argb[step.pos];
    if step.pos == 0 || pixel != view.argb[step.pos - 1] {
        return false;
    }
    if step.pos >= *run_end {
        let mut r = step.pos + 1;
        while r < view.argb.len() && view.argb[r] == pixel {
            r += 1;
        }
        *run_end = r;
    }
    let rem = (*run_end - step.pos).min(step.seg_max_len);
    if rem < CONSTANT_RUN_FAST_THRESHOLD {
        return false;
    }
    let base_dc = step.base + group.dist_cost(distance_to_plane_code(view.width, 1));
    dp.relax(
        step.rel + rem,
        base_dc + group.length_cost(rem),
        rem as u16,
        1,
    );
    let lm1 = rem - 1;
    dp.relax(
        step.rel + lm1,
        base_dc + group.length_cost(lm1),
        lm1 as u16,
        1,
    );
    true
}

fn relax_pareto_candidates(
    dp: &mut SegmentDpScratch,
    rel: usize,
    base: f32,
    cands: &[MatchCand],
    group: &GroupCost,
) {
    let mut prev_max_len = 1usize;
    for cand in cands {
        let max_m = usize::from(cand.len);
        let dist = cand.dist;
        let base_dc = base + cand.dist_cost;

        let lo = prev_max_len + 1;
        let exact_hi = max_m.min(EXACT_SUBLEN_LIMIT);
        for len in lo..=exact_hi {
            dp.relax(
                rel + len,
                base_dc + group.length_cost(len),
                len as u16,
                dist,
            );
        }

        if max_m > EXACT_SUBLEN_LIMIT {
            for &b in &LONG_LEN_BOUNDARIES {
                if b >= lo && b < max_m {
                    dp.relax(rel + b, base_dc + group.length_cost(b), b as u16, dist);
                }
            }
            if max_m > lo && max_m - 1 > EXACT_SUBLEN_LIMIT {
                let lm1 = max_m - 1;
                dp.relax(
                    rel + lm1,
                    base_dc + group.length_cost(lm1),
                    lm1 as u16,
                    dist,
                );
            }
            dp.relax(
                rel + max_m,
                base_dc + group.length_cost(max_m),
                max_m as u16,
                dist,
            );
        }

        prev_max_len = max_m;
    }
}

/// Returns `false` (clearing `out`) if emitted tokens would exceed `cfg.max_tokens`.
pub(crate) fn optimal_dp_parse_into(
    view: ImageView<'_>,
    cfg: DpConfig<'_>,
    chain: Option<&mut SlidingHashChain>,
    out: &mut BackwardRefs,
) -> bool {
    optimal_dp_parse_segmented(view, cfg, DP_SEGMENT_SIZE, chain, out)
}

pub(crate) fn optimal_dp_parse_segmented(
    view: ImageView<'_>,
    cfg: DpConfig<'_>,
    segment_size: usize,
    mut chain: Option<&mut SlidingHashChain>,
    out: &mut BackwardRefs,
) -> bool {
    out.clear();
    let n = view.len();
    if n == 0 {
        return true;
    }
    let seg_cap = segment_size.max(1).min(n);

    if let Some(c) = chain.as_deref_mut() {
        c.reset();
    }
    let mut cache = (cfg.cache_bits > 0).then(|| ColorCache::new(cfg.cache_bits));
    let mut trackers = MatchTrackers::new(view.width);
    let mut dp = SegmentDpScratch::new(seg_cap);
    let mut cands = [MatchCand::default(); MAX_PARETO_CANDS];

    let mut cursor = RasterCursor::new(view.width);
    let mut seg_start = 0usize;

    while seg_start < n {
        let seg_end = (seg_start + seg_cap).min(n);
        let seg_len = seg_end - seg_start;
        dp.reset(seg_len);

        for rel in 0..seg_len {
            let pos = seg_start + rel;
            let base = dp.cost[rel];
            let pixel = view.argb[pos];

            if let Some(c) = chain.as_deref_mut() {
                c.advance_to(view.argb, pos);
            }
            let cache_hit = cache.as_mut().and_then(|c| c.lookup_or_insert(pixel));

            if !base.is_finite() {
                cursor.advance_one();
                continue;
            }

            let (x, y) = cursor.coords();
            let group = cfg.cost_model.group_at(x, y);
            let single_cost = match cache_hit {
                Some(idx) => group.cache_cost(idx),
                None => group.literal_cost(pixel),
            };
            dp.relax(rel + 1, base + single_cost, 0, 0);

            let step = PosStep {
                pos,
                rel,
                seg_max_len: (seg_end - pos).min(MAX_MATCH_LENGTH),
                base,
                single_cost,
                cache_hit,
            };

            if try_relax_constant_run(&mut dp, view, &step, group, &mut trackers.run_end) {
                cursor.advance_one();
                continue;
            }

            let (cand_count, best_len1) =
                trackers.collect_matches_at(view, &step, cfg, group, chain.as_deref(), &mut cands);

            if let Some((dist1, c1)) = best_len1 {
                dp.relax(rel + 1, base + c1, 1, dist1);
            }
            relax_pareto_candidates(&mut dp, rel, base, &cands[..cand_count], group);
            cursor.advance_one();
        }

        if !dp.traceback_into(seg_len, cfg.max_tokens, out) {
            return false;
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
    use crate::lossless::encoder::lz77::TokenSource;
    use crate::lossless::encoder::pixel::pack_argb;
    use crate::lossless::encoder::stream_plan::{
        evaluate_tokens_with_entropy, select_stream_plan_with_config, stream_tokens_with_cache,
        EmittedToken, HistogramSet, MainStreamPlan,
    };
    use crate::lossless::encoder::write_main_stream_plan;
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
        let height = 8usize;
        let seg_len = 64usize;
        let cache_bits = 6u8;
        let target = pack_argb(255, 250, 10, 20);
        let target_slot = ColorCache::hash(target, cache_bits);

        // Segment 0 (`0..64`): 64 distinct colors where `target` appears ONLY at `pos = 48`
        // (`64 - width`, directly above `pos = 64`), and no pixel in `49..64` collides with
        // `target_slot` so `target` remains live in the color cache at `pos = 64`.
        // Segment 1 (`64..128`): `pos = 64` repeats `target` with `argb[65] != argb[49]` (so only
        // a 1-px vertical copy at `dist = 16, plane_code = 1` exists at `pos = 64`), while
        // `66..128` copies `2..64` verbatim (`dist = 64`) to force a cross-segment backward copy.
        let mut argb = Vec::with_capacity(width * height);
        let mut next_id = 1u32;
        for pos in 0..seg_len {
            if pos == 48 {
                argb.push(target);
            } else {
                loop {
                    let p = pack_argb(
                        255,
                        ((next_id * 37) & 0xff) as u8,
                        ((next_id * 73 + 11) & 0xff) as u8,
                        ((next_id * 113 + 29) & 0xff) as u8,
                    );
                    next_id += 1;
                    if p != target
                        && !argb.contains(&p)
                        && (pos < 48 || ColorCache::hash(p, cache_bits) != target_slot)
                    {
                        argb.push(p);
                        break;
                    }
                }
            }
        }
        assert_eq!(argb.iter().filter(|&&p| p == target).count(), 1);
        assert_eq!(argb[48], target);

        argb.push(target); // pos = 64 (start of segment 1)
        let alt65 = pack_argb(255, 7, 13, 19);
        assert_ne!(alt65, argb[49]);
        argb.push(alt65); // pos = 65 breaks any length >= 2 match at pos = 64
        argb.extend_from_within(2..64); // pos = 66..128 repeats 2..64 at dist = 64

        // Craft a real HuffmanTreeGroup where at `pos = 64`:
        //   cache_cost(target_slot) [1 bit] < copy(len=1, pc=1) [3 bits] < literal_cost(target) [>= 20 bits].
        // Therefore retaining the color cache across the segment boundary (`pos = 48 -> 64`)
        // strictly flips DP's optimal traceback at `pos = 64` from `Copy { len: 1, dist: 16 }`
        // to `Literals` (emitting `CacheIdx(target_slot)`).
        let mut hist = HistogramSet::new(cache_bits);
        for c in 0..256usize {
            hist.green[c] = 1;
            hist.red[c] = 1;
            hist.blue[c] = 1;
            hist.alpha[c] = 1;
        }
        hist.green[256] = 200; // len = 1
        hist.green[NUM_GREEN_AND_LENGTH_CODES + target_slot] = 1000;
        hist.dist[0] = 200; // plane_code = 1 (dist = width = 16)
        hist.dist[1] = 100;
        let (trees, _) = hist.build_trees_with_exact_cost(cache_bits);
        let coding = EntropyCoding::Single(Box::new(trees));
        let cost_model = CostModel::from_coding(&coding, cache_bits);

        let token_at_pos = |refs: &BackwardRefs, query_pos: usize| -> RefToken {
            let mut p = 0usize;
            for &tok in &refs.tokens {
                let step = match tok {
                    RefToken::Literals(c) => c as usize,
                    RefToken::Copy { len, .. } => usize::from(len),
                };
                if query_pos >= p && query_pos < p + step {
                    return tok;
                }
                p += step;
            }
            panic!("position {query_pos} out of bounds");
        };

        // 1. With cache_bits = 6 retained across `seg_len = 64`, DP must choose the cross-segment
        // cache hit (`Literals`) at `pos = 64` over the 1-px vertical copy (`dist = 16`).
        let mut chain = SlidingHashChain::new(argb.len());
        let mut refs_cached = BackwardRefs::default();
        let dp_cfg = DpConfig {
            box_only: false,
            cache_bits,
            cost_model: &cost_model,
            max_chain: 32,
            max_tokens: crate::lossless::encoder::lz77::MAX_SPECULATIVE_TOKENS,
        };
        assert!(optimal_dp_parse_segmented(
            ImageView::new(&argb, width, height),
            dp_cfg,
            seg_len,
            Some(&mut chain),
            &mut refs_cached,
        ));
        assert!(
            matches!(token_at_pos(&refs_cached, seg_len), RefToken::Literals(_)),
            "expected DP with retained cross-segment cache to pick cache-hit literal at pos={seg_len}, got {:?}",
            token_at_pos(&refs_cached, seg_len)
        );

        // 2. Negative control (`cache_bits = 0`, same CostModel): without the cross-segment cache
        // hit, DP must choose `Copy { len: 1, dist: 16 }` at `pos = 64` (proving cache continuity
        // strictly changed the DP traceback decision).
        let mut refs_uncached = BackwardRefs::default();
        let dp_cfg_no_cache = DpConfig {
            cache_bits: 0,
            ..dp_cfg
        };
        assert!(optimal_dp_parse_segmented(
            ImageView::new(&argb, width, height),
            dp_cfg_no_cache,
            seg_len,
            Some(&mut chain),
            &mut refs_uncached,
        ));
        assert_eq!(
            token_at_pos(&refs_uncached, seg_len),
            RefToken::Copy {
                len: 1,
                dist: width as u32,
            },
            "negative control without color cache must choose 1-px vertical copy at pos={seg_len}"
        );

        // 3. Verify cross-segment backward copy (`dist >= 64`) and verify streamed token at
        // `pos == 64` is `CacheIdx(target_slot)` whose unique prior insertion was `pos = 48 < 64`.
        assert!(
            refs_cached
                .tokens
                .iter()
                .any(|t| matches!(t, RefToken::Copy { dist, .. } if *dist >= seg_len as u32)),
            "expected cross-segment backward copy with dist >= {seg_len}"
        );
        let tokens = TokenSource::Explicit(refs_cached);
        let mut emitted_pos = 0usize;
        let mut tok_at_boundary = None;
        let mut enc_cache = ColorCache::new(cache_bits);
        stream_tokens_with_cache(&argb, &tokens, width, Some(&mut enc_cache), |tok| {
            if emitted_pos == seg_len {
                tok_at_boundary = Some(tok);
            }
            emitted_pos += match tok {
                EmittedToken::Literal(_) | EmittedToken::CacheIdx(_) => 1,
                EmittedToken::Copy { len, .. } => usize::from(len),
            };
        });
        assert_eq!(
            tok_at_boundary,
            Some(EmittedToken::CacheIdx(target_slot as u16)),
            "pos={seg_len} must emit cross-segment CacheIdx from pos=48 < {seg_len}"
        );

        // 4. Verify DP token-budget abort returns `false` and leaves `out` empty cleanly.
        let mut aborted = BackwardRefs::default();
        let tight_cfg = DpConfig {
            max_tokens: 1,
            ..dp_cfg
        };
        assert!(!optimal_dp_parse_segmented(
            ImageView::new(&argb, width, height),
            tight_cfg,
            seg_len,
            Some(&mut chain),
            &mut aborted,
        ));
        assert!(aborted.tokens.is_empty());

        let mut cfg = EncodeConfig::balanced();
        cfg.use_meta_huffman = false;
        cfg.max_cache_bits = cache_bits;
        let (cb, coding, exact_bits) =
            evaluate_tokens_with_entropy(&argb, &tokens, width, height, cfg);
        let plan = MainStreamPlan {
            tokens,
            cache_bits: cb,
            coding,
            box_preferred: false,
            exact_bits,
        };

        let mut vp8l = Vec::new();
        let mut bw = BitWriter::new(&mut vp8l, 0);
        bw.write_bits(0x2f, 8);
        bw.write_bits((width - 1) as u64, 14);
        bw.write_bits((height - 1) as u64, 14);
        bw.write_bit(true);
        bw.write_bits(0, 3);
        bw.write_bit(false);
        write_main_stream_plan(&mut bw, &argb, &plan, width);
        bw.finish();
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
            .flat_map(|_| {
                (0..width).map(|x| {
                    let stripe = (x & 3) as u8;
                    pack_argb(255, stripe * 60, 255 - stripe * 50, stripe * 40)
                })
            })
            .collect();

        let mut cfg = EncodeConfig::high();
        cfg.use_meta_huffman = false;
        let plan = select_stream_plan_with_config(&argb, width, height, cfg);

        let mut vp8l = Vec::new();
        let mut bw = BitWriter::new(&mut vp8l, 0);
        bw.write_bits(0x2f, 8);
        bw.write_bits((width - 1) as u64, 14);
        bw.write_bits((height - 1) as u64, 14);
        bw.write_bit(true);
        bw.write_bits(0, 3);
        bw.write_bit(false);
        write_main_stream_plan(&mut bw, &argb, &plan, width);
        bw.finish();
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
        // disable Box LZ77 so DP takes the hash-chain path (`box_only = false`) and genuinely
        // exercises `DistExtentCache::match_len_from_2` on non-direct periodic matches.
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
        let mut p4_cfg = cfg;
        p4_cfg.use_box_lz77 = false;
        let p4_initial = select_stream_plan_with_config(&p4_argb, p4_w, p4_h, p4_cfg);
        assert!(!p4_initial.box_preferred);

        let p4_model = CostModel::from_coding(&p4_initial.coding, p4_initial.cache_bits);
        let mut p4_chain = SlidingHashChain::new(p4_argb.len());
        let mut p4_refs = BackwardRefs::default();
        let p4_dp_cfg = DpConfig {
            box_only: false,
            cache_bits: p4_initial.cache_bits,
            cost_model: &p4_model,
            max_chain: 16,
            max_tokens: crate::lossless::encoder::lz77::MAX_SPECULATIVE_TOKENS,
        };
        assert!(optimal_dp_parse_into(
            ImageView::new(&p4_argb, p4_w, p4_h),
            p4_dp_cfg,
            Some(&mut p4_chain),
            &mut p4_refs,
        ));
        assert!(
            p4_refs
                .tokens
                .iter()
                .any(|t| matches!(t, RefToken::Copy { len, dist } if *dist == 4 && *len >= 64)),
            "expected non-Box DP to emit long period-4 copies via DistExtentCache"
        );
        let p4_tokens = TokenSource::Explicit(p4_refs);
        let (p4_cb, p4_coding, p4_bits) =
            evaluate_tokens_with_entropy(&p4_argb, &p4_tokens, p4_w, p4_h, p4_cfg);
        let p4_plan = MainStreamPlan {
            tokens: p4_tokens,
            cache_bits: p4_cb,
            coding: p4_coding,
            box_preferred: false,
            exact_bits: p4_bits,
        };

        let mut p4_vp8l = Vec::new();
        let mut bw = BitWriter::new(&mut p4_vp8l, 0);
        bw.write_bits(0x2f, 8);
        bw.write_bits((p4_w - 1) as u64, 14);
        bw.write_bits((p4_h - 1) as u64, 14);
        bw.write_bit(true);
        bw.write_bits(0, 3);
        bw.write_bit(false);
        write_main_stream_plan(&mut bw, &p4_argb, &p4_plan, p4_w);
        bw.finish();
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
    fn dist_extent_cache_reuses_and_extends_verified_end_without_rescanning() {
        let colors = [
            pack_argb(255, 10, 20, 30),
            pack_argb(255, 200, 50, 80),
            pack_argb(255, 40, 220, 90),
            pack_argb(255, 90, 110, 240),
        ];
        // Period-4 run covering `0..150` followed by a mismatch at `150`.
        let mut argb: Vec<u32> = (0..180).map(|i| colors[i & 3]).collect();
        argb[150] = pack_argb(255, 1, 2, 3);

        let mut cache = DistExtentCache::default();
        // 1. Initial capped scan (`max_len = 64`) caches `verified_end = 4 + 64 = 68`.
        assert_eq!(cache.match_len_from_2(&argb, 0, 4, 64), 64);
        assert_eq!(cache.verified_end_for(4), Some(68));

        // 2. Subsequent query inside `[pos, verified_end)` reuses `verified_end` in O(1) without
        // rescanning interior elements (verified by mutating an interior pixel `argb[20]` that
        // any rescanning path would stop at).
        let saved = argb[20];
        argb[20] = pack_argb(255, 99, 99, 99);
        assert_eq!(cache.match_len_from_2(&argb, 1, 5, 50), 50);
        assert_eq!(cache.verified_end_for(4), Some(68));
        argb[20] = saved;

        // 3. Query extending past cached `verified_end = 68` scans only the suffix `68..150` and
        // updates `verified_end` to `150`.
        assert_eq!(cache.match_len_from_2(&argb, 6, 10, 160), 140);
        assert_eq!(cache.verified_end_for(4), Some(150));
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
        let initial = select_stream_plan_with_config(&argb, width, height, cfg);
        let cost_model = CostModel::from_coding(&initial.coding, initial.cache_bits);

        let mut refs = BackwardRefs::default();
        let dp_cfg = DpConfig {
            box_only: true,
            cache_bits: initial.cache_bits,
            cost_model: &cost_model,
            max_chain: 16,
            max_tokens: crate::lossless::encoder::lz77::MAX_SPECULATIVE_TOKENS,
        };
        assert!(optimal_dp_parse_into(
            ImageView::new(&argb, width, height),
            dp_cfg,
            None,
            &mut refs,
        ));
        let tokens = TokenSource::Explicit(refs);
        let (cb, coding, exact_bits) =
            evaluate_tokens_with_entropy(&argb, &tokens, width, height, cfg);
        let plan = MainStreamPlan {
            tokens,
            cache_bits: cb,
            coding,
            box_preferred: true,
            exact_bits,
        };

        let mut vp8l = Vec::new();
        let mut bw = BitWriter::new(&mut vp8l, 0);
        bw.write_bits(0x2f, 8);
        bw.write_bits((width - 1) as u64, 14);
        bw.write_bits((height - 1) as u64, 14);
        bw.write_bit(true);
        bw.write_bits(0, 3);
        bw.write_bit(false);
        write_main_stream_plan(&mut bw, &argb, &plan, width);
        bw.finish();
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
