//! RFC 9649 Meta-Huffman spatial histogram clustering and recursive entropy sub-image encoding.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::color_cache::ColorCache;
use super::config::EncodeConfig;
use super::cost::{combined_population_cost, population_cost};
use super::huffman::ProvisionalHuffmanLengths;
use super::lz77::TokenSource;
use super::pixel::pack_argb;
use super::stream_plan::{
    select_subimage_stream_plan, stream_tokens_with_cache, EmittedToken, HistogramSet,
    HuffmanTreeGroup, LeafStreamPlan, SerializedBits,
};
use super::transforms::subsample_size;
use super::ImageView;

const MIN_HUFFMAN_BITS: u8 = 2;
const MAX_HUFFMAN_BITS: u8 = 9;
const MAX_TILE_BUDGET: usize = 1024;
const ENTROPY_SUBIMAGE_CACHE_BITS: u8 = 6;
const MIN_META_HUFFMAN_PIXELS: usize = 256;
const MERGE_PROFIT_MARGIN_BITS: f64 = 8.0;
const BINNING_TILE_THRESHOLD: usize = 48;
const EXACT_ALL_PAIRS_LIMIT: usize = 32;

/// Single-authority raster-order `(x, y)` cursor for token-start Meta-Huffman tile lookup.
#[derive(Copy, Clone, Debug)]
pub(crate) struct RasterCursor {
    width: usize,
    x: usize,
    y: usize,
}

impl RasterCursor {
    pub(crate) const fn new(width: usize) -> Self {
        Self { width, x: 0, y: 0 }
    }

    pub(crate) const fn coords(self) -> (usize, usize) {
        (self.x, self.y)
    }

    pub(crate) fn advance_one(&mut self) {
        self.x += 1;
        if self.x == self.width {
            self.x = 0;
            self.y += 1;
        }
    }

    pub(crate) fn advance_token(&mut self, tok: EmittedToken) {
        match tok {
            EmittedToken::Literal(_) | EmittedToken::CacheIdx(_) => self.advance_one(),
            EmittedToken::Copy { len, .. } => {
                self.x += usize::from(len);
                if self.x >= self.width {
                    self.y += self.x / self.width;
                    self.x %= self.width;
                }
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct MetaHuffmanPlan {
    pub(crate) grid: MetaTileGrid,
    pub(crate) tile_to_group: Vec<u16>,
    /// Entropy sub-image pixels packed as `pack_argb(255, (id >> 8) as u8, (id & 0xff) as u8, 0)`.
    pub(crate) entropy_image_data: Vec<u32>,
    pub(crate) entropy_image_plan: LeafStreamPlan,
    pub(crate) groups: Vec<HuffmanTreeGroup>,
}

/// Meta-Huffman tile grid targeting `<= target_max_tiles` within RFC 9649's legal
/// `huffman_bits in 2..=9` (clamped at `huffman_bits = 9`, hard ceiling 1,024 tiles at 16Kx16K).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct MetaTileGrid {
    pub(crate) huffman_bits: u8,
    pub(crate) block_width: usize,
    pub(crate) block_height: usize,
}

impl MetaTileGrid {
    pub(crate) fn new(
        width: usize,
        height: usize,
        explicit_bits: Option<u8>,
        target_max_tiles: usize,
    ) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let budget = target_max_tiles.clamp(16, MAX_TILE_BUDGET);
        let start_bits = match explicit_bits {
            Some(b) => b.clamp(MIN_HUFFMAN_BITS, MAX_HUFFMAN_BITS),
            None => {
                if budget >= 512 {
                    3
                } else {
                    4
                }
            }
        };

        let mut chosen = MAX_HUFFMAN_BITS;
        for bits in start_bits..=MAX_HUFFMAN_BITS {
            let bw = subsample_size(width, bits);
            let bh = subsample_size(height, bits);
            if bw.saturating_mul(bh) <= budget {
                chosen = bits;
                break;
            }
        }

        let block_width = subsample_size(width, chosen);
        let block_height = subsample_size(height, chosen);
        if block_width.saturating_mul(block_height) <= 1 {
            return None;
        }

        Some(Self {
            huffman_bits: chosen,
            block_width,
            block_height,
        })
    }

    pub(crate) const fn tile_index(self, x: usize, y: usize) -> usize {
        (y >> self.huffman_bits) * self.block_width + (x >> self.huffman_bits)
    }

    fn num_tiles(self) -> usize {
        self.block_width * self.block_height
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum ChannelShape {
    Empty,
    Single(u16),
    Multi,
}

struct Cluster {
    hist: HistogramSet,
    ch_costs: [f64; 5],
    ch_shapes: [ChannelShape; 5],
    green_used: usize,
    token_count: u32,
    alive: bool,
    generation: u32,
}

impl Cluster {
    fn from_histogram(hist: HistogramSet) -> Self {
        let mut c = Self {
            hist,
            ch_costs: [0.0; 5],
            ch_shapes: [ChannelShape::Empty; 5],
            green_used: 0,
            token_count: 0,
            alive: true,
            generation: 0,
        };
        c.refresh_stats();
        c
    }

    fn refresh_stats(&mut self) {
        let (g_shape, g_used, g_total) = scan_channel_shape(&self.hist.green);
        self.green_used = g_used;
        self.token_count = g_total;
        self.ch_shapes = [
            g_shape,
            scan_channel_shape(&self.hist.red).0,
            scan_channel_shape(&self.hist.blue).0,
            scan_channel_shape(&self.hist.alpha).0,
            scan_channel_shape(&self.hist.dist).0,
        ];
        self.ch_costs = [
            population_cost(&self.hist.green[..g_used]),
            population_cost(&self.hist.red),
            population_cost(&self.hist.blue),
            population_cost(&self.hist.alpha),
            population_cost(&self.hist.dist),
        ];
    }

    fn merge_from(&mut self, other: &mut Cluster) {
        self.hist.add_from(&other.hist, other.green_used);
        // Release dead cluster's dynamic green buffer immediately.
        other.hist.green = Vec::new();
        other.alive = false;
        self.generation += 1;
        self.refresh_stats();
    }
}

fn scan_channel_shape(freqs: &[u32]) -> (ChannelShape, usize, u32) {
    let mut non_zero = 0usize;
    let mut first_sym = 0u16;
    let mut used = 0usize;
    let mut total = 0u32;
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            if non_zero == 0 {
                first_sym = sym as u16;
            }
            non_zero += 1;
            used = sym + 1;
            total = total.saturating_add(f);
        }
    }
    let shape = match non_zero {
        0 => ChannelShape::Empty,
        1 => ChannelShape::Single(first_sym),
        _ => ChannelShape::Multi,
    };
    (shape, used, total)
}

fn channel_merge_delta(
    sa: ChannelShape,
    sb: ChannelShape,
    ca: f64,
    cb: f64,
    fa: &[u32],
    fb: &[u32],
) -> f64 {
    match (sa, sb) {
        (ChannelShape::Empty, _) => -ca,
        (_, ChannelShape::Empty) => -cb,
        (ChannelShape::Single(x), ChannelShape::Single(y)) if x == y => -ca.min(cb),
        _ => combined_population_cost(fa, fb) - (ca + cb),
    }
}

fn cluster_merge_delta(a: &Cluster, b: &Cluster) -> f64 {
    let max_g = a.green_used.max(b.green_used);
    let mut delta = 0.0;
    delta += channel_merge_delta(
        a.ch_shapes[1],
        b.ch_shapes[1],
        a.ch_costs[1],
        b.ch_costs[1],
        &a.hist.red,
        &b.hist.red,
    );
    delta += channel_merge_delta(
        a.ch_shapes[2],
        b.ch_shapes[2],
        a.ch_costs[2],
        b.ch_costs[2],
        &a.hist.blue,
        &b.hist.blue,
    );
    delta += channel_merge_delta(
        a.ch_shapes[3],
        b.ch_shapes[3],
        a.ch_costs[3],
        b.ch_costs[3],
        &a.hist.alpha,
        &b.hist.alpha,
    );
    delta += channel_merge_delta(
        a.ch_shapes[4],
        b.ch_shapes[4],
        a.ch_costs[4],
        b.ch_costs[4],
        &a.hist.dist,
        &b.hist.dist,
    );
    delta += channel_merge_delta(
        a.ch_shapes[0],
        b.ch_shapes[0],
        a.ch_costs[0],
        b.ch_costs[0],
        &a.hist.green[..max_g],
        &b.hist.green[..max_g],
    );
    delta
}

/// Priority queue entry ordering strictly by ascending `(delta, a, b)` for determinism.
#[derive(Copy, Clone, Debug)]
struct MergeCandidate {
    delta: f64,
    a: u32,
    b: u32,
    gen_a: u32,
    gen_b: u32,
}

impl PartialEq for MergeCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.delta.to_bits() == other.delta.to_bits() && self.a == other.a && self.b == other.b
    }
}

impl Eq for MergeCandidate {}

impl PartialOrd for MergeCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MergeCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for min-heap behavior in Rust's max-`BinaryHeap`.
        other
            .delta
            .total_cmp(&self.delta)
            .then_with(|| other.a.cmp(&self.a))
            .then_with(|| other.b.cmp(&self.b))
    }
}

/// Assigns each token to the tile of its starting pixel `(x, y)` per RFC 9649 Section 3.7.2.3.
fn build_tile_histograms(
    argb: &[u32],
    tokens: &TokenSource,
    width: usize,
    cache_bits: u8,
    grid: MetaTileGrid,
) -> Vec<HistogramSet> {
    let mut tile_hists = vec![HistogramSet::new(cache_bits); grid.num_tiles()];

    let mut cache = (cache_bits > 0).then(|| ColorCache::new(cache_bits));
    let mut cursor = RasterCursor::new(width);

    stream_tokens_with_cache(argb, tokens, width, cache.as_mut(), |tok| {
        let (x, y) = cursor.coords();
        tile_hists[grid.tile_index(x, y)].add_emitted(tok, width);
        cursor.advance_token(tok);
    });

    tile_hists
}

struct ProvisionalGroup {
    green: ProvisionalHuffmanLengths,
    red: ProvisionalHuffmanLengths,
    blue: ProvisionalHuffmanLengths,
    alpha: ProvisionalHuffmanLengths,
    dist: ProvisionalHuffmanLengths,
}

impl ProvisionalGroup {
    fn from_histogram(hist: &HistogramSet) -> Self {
        Self {
            green: ProvisionalHuffmanLengths::build(&hist.green),
            red: ProvisionalHuffmanLengths::build(&hist.red),
            blue: ProvisionalHuffmanLengths::build(&hist.blue),
            alpha: ProvisionalHuffmanLengths::build(&hist.alpha),
            dist: ProvisionalHuffmanLengths::build(&hist.dist),
        }
    }
}

struct SparseTileBins {
    green: Vec<(u16, u32)>,
    red: Vec<(u8, u32)>,
    blue: Vec<(u8, u32)>,
    alpha: Vec<(u8, u32)>,
    dist: Vec<(u8, u32)>,
}

impl SparseTileBins {
    fn from_histogram(hist: &HistogramSet, green_used: usize) -> Self {
        let green = hist.green[..green_used]
            .iter()
            .enumerate()
            .filter_map(|(s, &f)| (f > 0).then_some((s as u16, f)))
            .collect();
        let collect_u8 = |slice: &[u32]| -> Vec<(u8, u32)> {
            slice
                .iter()
                .enumerate()
                .filter_map(|(s, &f)| (f > 0).then_some((s as u8, f)))
                .collect()
        };
        Self {
            green,
            red: collect_u8(&hist.red),
            blue: collect_u8(&hist.blue),
            alpha: collect_u8(&hist.alpha),
            dist: collect_u8(&hist.dist),
        }
    }

    /// Scores this tile under `group`, returning `None` as soon as the partial bit total reaches
    /// `limit`. Checks sparse channels (`alpha`, `dist`, `red`, `blue`) before dense `green`.
    fn score_under_group(&self, group: &ProvisionalGroup, limit: u64) -> Option<u64> {
        const ABSENT_PENALTY: u64 = 16;
        let mut bits = 0u64;
        for &(sym, f) in &self.alpha {
            let len = group
                .alpha
                .symbol_bit_length(usize::from(sym))
                .map_or(ABSENT_PENALTY, u64::from);
            bits += u64::from(f) * len;
        }
        if bits >= limit {
            return None;
        }
        for &(sym, f) in &self.dist {
            let len = group
                .dist
                .symbol_bit_length(usize::from(sym))
                .map_or(ABSENT_PENALTY, u64::from);
            bits += u64::from(f) * len;
        }
        if bits >= limit {
            return None;
        }
        for &(sym, f) in &self.red {
            let len = group
                .red
                .symbol_bit_length(usize::from(sym))
                .map_or(ABSENT_PENALTY, u64::from);
            bits += u64::from(f) * len;
        }
        if bits >= limit {
            return None;
        }
        for &(sym, f) in &self.blue {
            let len = group
                .blue
                .symbol_bit_length(usize::from(sym))
                .map_or(ABSENT_PENALTY, u64::from);
            bits += u64::from(f) * len;
        }
        if bits >= limit {
            return None;
        }
        for &(sym, f) in &self.green {
            let len = group
                .green
                .symbol_bit_length(usize::from(sym))
                .map_or(ABSENT_PENALTY, u64::from);
            bits += u64::from(f) * len;
            if bits >= limit {
                return None;
            }
        }
        Some(bits)
    }
}

fn resolve_cluster_root(merged_into: &[usize], mut c: usize) -> usize {
    while merged_into[c] != c {
        c = merged_into[c];
    }
    c
}

/// Assigns each non-empty tile to the provisional group minimizing its coded symbol cost, seeding
/// from the tile's own surviving cluster group while preserving lowest-group-ID tie-breaking.
fn assign_tiles_to_groups(
    tile_hists: &[HistogramSet],
    tile_origin_group: &[Option<usize>],
    tile_green_used: &[usize],
    initial_groups: &[ProvisionalGroup],
) -> Vec<Option<usize>> {
    let mut raw_tile_group = vec![None; tile_hists.len()];
    for (tile_idx, tile_hist) in tile_hists.iter().enumerate() {
        let Some(own_g) = tile_origin_group[tile_idx] else {
            continue;
        };
        let sparse = SparseTileBins::from_histogram(tile_hist, tile_green_used[tile_idx]);
        let mut best_g = own_g;
        let mut best_bits = sparse
            .score_under_group(&initial_groups[own_g], u64::MAX)
            .unwrap_or(u64::MAX);
        for (g, group) in initial_groups.iter().enumerate() {
            if g == own_g {
                continue;
            }
            // Allow exact ties to coalesce deterministically onto strictly lower group IDs.
            let limit = if g < best_g {
                best_bits.saturating_add(1)
            } else {
                best_bits
            };
            if let Some(bits) = sparse.score_under_group(group, limit) {
                best_bits = bits;
                best_g = g;
            }
        }
        raw_tile_group[tile_idx] = Some(best_g);
    }
    raw_tile_group
}

/// Assigns empty tiles (jumped across by multi-tile copies) to their left/top neighbor for smooth
/// entropy-image compression.
fn fill_empty_tile_neighbors(raw_tile_group: &mut [Option<usize>], grid: MetaTileGrid) {
    let block_width = grid.block_width;
    for ty in 0..grid.block_height {
        for tx in 0..block_width {
            let idx = ty * block_width + tx;
            if raw_tile_group[idx].is_none() {
                raw_tile_group[idx] = if tx > 0 && raw_tile_group[idx - 1].is_some() {
                    raw_tile_group[idx - 1]
                } else if ty > 0 && raw_tile_group[idx - block_width].is_some() {
                    raw_tile_group[idx - block_width]
                } else {
                    Some(0)
                };
            }
        }
    }
}

/// Compacts active group IDs contiguously to `0..num_groups` in first-seen raster order.
fn compact_group_ids(
    raw_tile_group: &[Option<usize>],
    num_initial: usize,
) -> Option<(Vec<u16>, usize)> {
    let mut remap = vec![None; num_initial];
    let mut compacted = Vec::with_capacity(raw_tile_group.len());
    let mut num_groups = 0usize;
    for &entry in raw_tile_group {
        let old = entry.expect("empty tiles must be filled before compaction");
        let mapped = match remap[old] {
            Some(id) => id,
            None => {
                let id = num_groups;
                remap[old] = Some(id);
                num_groups += 1;
                id
            }
        };
        compacted.push(mapped);
    }
    if num_groups <= 1 || num_groups > usize::from(u16::MAX) {
        return None;
    }
    let tile_to_group = compacted.into_iter().map(|id| id as u16).collect();
    Some((tile_to_group, num_groups))
}

/// Rebuilds exact per-group histograms and compiles the final Huffman tree groups.
fn compile_final_groups(
    tile_hists: &[HistogramSet],
    tile_non_empty: &[bool],
    tile_green_used: &[usize],
    tile_to_group: &[u16],
    num_groups: usize,
    cache_bits: u8,
) -> (Vec<HuffmanTreeGroup>, u64) {
    let mut final_hists = vec![HistogramSet::new(cache_bits); num_groups];
    for (tile_idx, tile_hist) in tile_hists.iter().enumerate() {
        if !tile_non_empty[tile_idx] {
            continue;
        }
        final_hists[usize::from(tile_to_group[tile_idx])]
            .add_from(tile_hist, tile_green_used[tile_idx]);
    }

    let mut groups = Vec::with_capacity(num_groups);
    let mut groups_exact_bits = 0u64;
    for hist in &final_hists {
        let (trees, group_bits) = hist.build_trees_with_group_cost();
        groups_exact_bits += group_bits;
        groups.push(trees);
    }
    (groups, groups_exact_bits)
}

/// Attempts Meta-Huffman spatial histogram clustering for `(view, tokens, cache_bits)`.
///
/// Returns `Some((MetaHuffmanPlan, exact_bits))` strictly when the exact serialized
/// Meta-Huffman stream beats `single_exact_bits`.
pub(crate) fn build_meta_huffman_plan(
    view: ImageView<'_>,
    tokens: &TokenSource,
    cache_bits: u8,
    single_exact_bits: SerializedBits,
    parent_config: EncodeConfig,
) -> Option<(MetaHuffmanPlan, SerializedBits)> {
    let explicit_bits = parent_config.meta_huffman_bits;
    let target_max_tiles = parent_config.meta_huffman_target_max_tiles;
    if explicit_bits.is_none() && view.len() < MIN_META_HUFFMAN_PIXELS {
        return None;
    }

    let grid = MetaTileGrid::new(view.width, view.height, explicit_bits, target_max_tiles)?;
    let num_tiles = grid.num_tiles();
    let mut tile_hists = build_tile_histograms(view.argb, tokens, view.width, cache_bits, grid);

    let mut tile_origin_cluster = vec![None; num_tiles];
    let mut tile_non_empty = vec![false; num_tiles];
    let mut tile_green_used = vec![0usize; num_tiles];
    let mut clusters: Vec<Cluster> = Vec::with_capacity(num_tiles);
    for (tile_idx, hist) in tile_hists.iter_mut().enumerate() {
        let cluster = Cluster::from_histogram(hist.clone());
        if cluster.token_count > 0 {
            tile_non_empty[tile_idx] = true;
            tile_green_used[tile_idx] = cluster.green_used;
            tile_origin_cluster[tile_idx] = Some(clusters.len());
            clusters.push(cluster);
        } else {
            hist.green = Vec::new();
        }
    }

    let initial_clusters = clusters.len();
    if initial_clusters <= 1 {
        return None;
    }

    let mut merged_into: Vec<usize> = (0..initial_clusters).collect();
    if initial_clusters > BINNING_TILE_THRESHOLD {
        bin_similar_clusters(&mut clusters, &mut merged_into);
    }
    agglomerative_merge(&mut clusters, &mut merged_into);

    let alive_indices: Vec<usize> = clusters
        .iter()
        .enumerate()
        .filter_map(|(idx, c)| c.alive.then_some(idx))
        .collect();
    if alive_indices.len() <= 1 {
        return None;
    }

    let mut cluster_to_group = vec![0usize; initial_clusters];
    for (g, &cluster_idx) in alive_indices.iter().enumerate() {
        cluster_to_group[cluster_idx] = g;
    }

    let tile_origin_group: Vec<Option<usize>> = tile_origin_cluster
        .iter()
        .map(|origin| origin.map(|c| cluster_to_group[resolve_cluster_root(&merged_into, c)]))
        .collect();

    let initial_groups: Vec<ProvisionalGroup> = alive_indices
        .iter()
        .map(|&idx| ProvisionalGroup::from_histogram(&clusters[idx].hist))
        .collect();

    // Free all cluster histograms before reassignment and final compilation.
    drop(clusters);

    let mut raw_tile_group = assign_tiles_to_groups(
        &tile_hists,
        &tile_origin_group,
        &tile_green_used,
        &initial_groups,
    );
    drop(initial_groups);
    fill_empty_tile_neighbors(&mut raw_tile_group, grid);
    let (tile_to_group, num_groups) = compact_group_ids(&raw_tile_group, alive_indices.len())?;
    let (groups, groups_exact_bits) = compile_final_groups(
        &tile_hists,
        &tile_non_empty,
        &tile_green_used,
        &tile_to_group,
        num_groups,
        cache_bits,
    );

    // Pack group IDs in R = id >> 8, G = id & 0xff per RFC 9649 Section 3.7.2.2;
    // set A = 255, B = 0 by encoder convention so those sub-image channels collapse to 0 payload bits.
    let entropy_image_data: Vec<u32> = tile_to_group
        .iter()
        .map(|&id| pack_argb(255, (id >> 8) as u8, (id & 0xff) as u8, 0))
        .collect();
    let entropy_image_plan = select_subimage_stream_plan(
        &entropy_image_data,
        grid.block_width,
        ENTROPY_SUBIMAGE_CACHE_BITS,
        parent_config,
    );

    let cache_header_bits = 1 + if cache_bits > 0 { 4 } else { 0 };
    let meta_exact_bits = SerializedBits(
        cache_header_bits + 1 + 3 + entropy_image_plan.exact_bits.0 + groups_exact_bits,
    );

    if meta_exact_bits >= single_exact_bits {
        return None;
    }

    Some((
        MetaHuffmanPlan {
            grid,
            tile_to_group,
            entropy_image_data,
            entropy_image_plan,
            groups,
        },
        meta_exact_bits,
    ))
}

fn bin_similar_clusters(clusters: &mut [Cluster], merged_into: &mut [usize]) {
    let mut min_bpp = [f64::INFINITY; 4];
    let mut max_bpp = [f64::NEG_INFINITY; 4];

    for c in clusters.iter() {
        let denom = f64::from(c.token_count.max(1));
        for ch in 0..4 {
            let bpp = c.ch_costs[ch] / denom;
            if bpp < min_bpp[ch] {
                min_bpp[ch] = bpp;
            }
            if bpp > max_bpp[ch] {
                max_bpp[ch] = bpp;
            }
        }
    }

    let mut bin_rep = [usize::MAX; 256];
    for idx in 0..clusters.len() {
        let denom = f64::from(clusters[idx].token_count.max(1));
        let mut bin = 0usize;
        for ch in 0..4 {
            let bpp = clusters[idx].ch_costs[ch] / denom;
            let span = max_bpp[ch] - min_bpp[ch];
            let q = if span > 1e-6 {
                (((bpp - min_bpp[ch]) / span) * 3.999).clamp(0.0, 3.0) as usize
            } else {
                0
            };
            bin = (bin << 2) | q;
        }

        let rep = bin_rep[bin];
        if rep == usize::MAX {
            bin_rep[bin] = idx;
        } else {
            let delta = cluster_merge_delta(&clusters[rep], &clusters[idx]);
            if delta < MERGE_PROFIT_MARGIN_BITS {
                let (lo, hi) = clusters.split_at_mut(idx);
                lo[rep].merge_from(&mut hi[0]);
                merged_into[idx] = rep;
            }
        }
    }
}

fn push_merge_candidate(
    clusters: &[Cluster],
    heap: &mut BinaryHeap<MergeCandidate>,
    u: usize,
    v: usize,
) {
    let (a, b) = if u < v { (u, v) } else { (v, u) };
    let delta = cluster_merge_delta(&clusters[a], &clusters[b]);
    if delta < MERGE_PROFIT_MARGIN_BITS {
        heap.push(MergeCandidate {
            delta,
            a: a as u32,
            b: b as u32,
            gen_a: clusters[a].generation,
            gen_b: clusters[b].generation,
        });
    }
}

fn reduce_by_neighbor_strides(
    clusters: &mut [Cluster],
    merged_into: &mut [usize],
    alive: &mut Vec<usize>,
) {
    for &stride in &[1usize, 2, 5, 13] {
        let mut pos = 0usize;
        while pos + stride < alive.len() {
            let a = alive[pos];
            let b = alive[pos + stride];
            if clusters[a].alive && clusters[b].alive {
                let delta = cluster_merge_delta(&clusters[a], &clusters[b]);
                if delta < MERGE_PROFIT_MARGIN_BITS {
                    let (lo, hi) = clusters.split_at_mut(b);
                    lo[a].merge_from(&mut hi[0]);
                    merged_into[b] = a;
                }
            }
            pos += 1;
        }
        alive.retain(|&i| clusters[i].alive);
        if alive.len() <= EXACT_ALL_PAIRS_LIMIT {
            break;
        }
    }
}

fn seed_merge_heap(clusters: &[Cluster], alive: &[usize]) -> BinaryHeap<MergeCandidate> {
    let mut heap = BinaryHeap::new();
    if alive.len() <= EXACT_ALL_PAIRS_LIMIT {
        for (ii, &a) in alive.iter().enumerate() {
            for &b in &alive[ii + 1..] {
                push_merge_candidate(clusters, &mut heap, a, b);
            }
        }
    } else {
        let mut by_cost = alive.to_vec();
        by_cost.sort_by(|&i, &j| {
            let ci: f64 = clusters[i].ch_costs.iter().sum();
            let cj: f64 = clusters[j].ch_costs.iter().sum();
            ci.total_cmp(&cj).then_with(|| i.cmp(&j))
        });
        const WINDOW: usize = 16;
        for (ii, &u) in by_cost.iter().enumerate() {
            let end = (ii + 1 + WINDOW).min(by_cost.len());
            for &v in &by_cost[ii + 1..end] {
                push_merge_candidate(clusters, &mut heap, u, v);
            }
        }
    }
    heap
}

fn agglomerative_merge(clusters: &mut [Cluster], merged_into: &mut [usize]) {
    let mut alive: Vec<usize> = clusters
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.alive.then_some(i))
        .collect();
    if alive.len() <= 1 {
        return;
    }

    if alive.len() > EXACT_ALL_PAIRS_LIMIT {
        reduce_by_neighbor_strides(clusters, merged_into, &mut alive);
    }

    let mut heap = seed_merge_heap(clusters, &alive);
    let mut active_count = alive.len();

    while active_count > 1 {
        let Some(cand) = heap.pop() else {
            break;
        };
        let a = cand.a as usize;
        let b = cand.b as usize;
        if !clusters[a].alive
            || !clusters[b].alive
            || clusters[a].generation != cand.gen_a
            || clusters[b].generation != cand.gen_b
        {
            continue;
        }
        if cand.delta >= MERGE_PROFIT_MARGIN_BITS {
            break;
        }

        let (lo, hi) = clusters.split_at_mut(b);
        lo[a].merge_from(&mut hi[0]);
        merged_into[b] = a;
        active_count -= 1;

        if active_count <= 1 {
            break;
        }

        if active_count <= EXACT_ALL_PAIRS_LIMIT {
            for &c in &alive {
                if c != a && clusters[c].alive {
                    push_merge_candidate(clusters, &mut heap, a, c);
                }
            }
        } else if let Ok(pos) = alive.binary_search(&a) {
            for &c in alive[..pos]
                .iter()
                .rev()
                .filter(|&&c| clusters[c].alive)
                .take(12)
            {
                push_merge_candidate(clusters, &mut heap, c, a);
            }
            for &c in alive[pos + 1..]
                .iter()
                .filter(|&&c| clusters[c].alive)
                .take(12)
            {
                push_merge_candidate(clusters, &mut heap, a, c);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::lossless::encoder::bit_writer::BitWriter;
    use crate::lossless::encoder::config::EncodeConfig;
    use crate::lossless::encoder::encode_frame_lossless_with_config;
    use crate::lossless::encoder::stream_plan::{select_stream_plan_with_config, EntropyCoding};
    use crate::{ColorType, WebPDecoder};

    fn assert_dual_decode_rgb(encoded: &[u8], w: u32, h: u32, expected_rgb: &[u8]) {
        let mut dec = WebPDecoder::new(Cursor::new(encoded)).unwrap();
        assert_eq!(dec.dimensions(), (w, h));
        let mut ours = vec![0u8; expected_rgb.len()];
        dec.read_image(&mut ours).unwrap();
        assert_eq!(ours, expected_rgb, "image-webp decode mismatch");

        let lw = webp::Decoder::new(encoded)
            .decode()
            .expect("libwebp decode failed");
        assert_eq!((lw.width(), lw.height()), (w, h));
        assert_eq!(&*lw, expected_rgb, "libwebp decode mismatch");
    }

    #[test]
    fn meta_huffman_beats_single_tree_on_composite_image_and_roundtrips_dual_decoder() {
        // 128x128 composite image with 4 spatially distinct regions:
        // top-left: red/black checkerboard; top-right: high-entropy green/blue texture;
        // bottom-left: smooth diagonal gradient; bottom-right: repeated 2D motif.
        let w = 128usize;
        let h = 128usize;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut rgb = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let (r, g, b) = match (x >= 64, y >= 64) {
                    (false, false) => {
                        if (x ^ y) & 1 == 0 {
                            (220, 10, 15)
                        } else {
                            (15, 5, 10)
                        }
                    }
                    (true, false) => {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        (10, (state & 0xff) as u8, ((state >> 8) & 0xff) as u8)
                    }
                    (false, true) => {
                        let v = ((x * 3 + y * 2) & 0xff) as u8;
                        (v, v.wrapping_add(80), 255 - v)
                    }
                    (true, true) => {
                        let px = (x % 8) as u8;
                        let py = (y % 8) as u8;
                        (px * 30, py * 30, (px ^ py) * 32)
                    }
                };
                rgb.extend_from_slice(&[r, g, b]);
            }
        }

        let mut cfg_single = EncodeConfig::balanced();
        cfg_single.use_meta_huffman = false;
        let mut out_single = Vec::new();
        encode_frame_lossless_with_config(
            &mut out_single,
            &rgb,
            w as u32,
            h as u32,
            ColorType::Rgb8,
            cfg_single,
            false,
        )
        .unwrap();

        let mut cfg_meta = EncodeConfig::balanced();
        cfg_meta.use_meta_huffman = true;
        cfg_meta.meta_huffman_bits = Some(4);
        let mut out_meta = Vec::new();
        encode_frame_lossless_with_config(
            &mut out_meta,
            &rgb,
            w as u32,
            h as u32,
            ColorType::Rgb8,
            cfg_meta,
            false,
        )
        .unwrap();

        assert!(
            out_meta.len() < out_single.len(),
            "expected Meta-Huffman ({} B) to strictly beat single-tree ({} B)",
            out_meta.len(),
            out_single.len()
        );
        // Verify dual decoding (wrapped in RIFF VP8L container).
        let wrap_vp8l = |vp8l: &[u8]| {
            let mut webp = Vec::with_capacity(20 + vp8l.len() + 1);
            let padded = vp8l.len() + (vp8l.len() & 1);
            webp.extend_from_slice(b"RIFF");
            webp.extend_from_slice(&((12 + padded) as u32).to_le_bytes());
            webp.extend_from_slice(b"WEBPVP8L");
            webp.extend_from_slice(&(vp8l.len() as u32).to_le_bytes());
            webp.extend_from_slice(vp8l);
            if vp8l.len() & 1 == 1 {
                webp.push(0);
            }
            webp
        };
        assert_dual_decode_rgb(&wrap_vp8l(&out_meta), w as u32, h as u32, &rgb);
    }

    #[test]
    fn meta_huffman_handles_cross_tile_copies_and_non_aligned_dimensions() {
        for &(w, h) in &[(17usize, 19usize), (100, 73)] {
            let mut rgb = Vec::with_capacity(w * h * 3);
            let mut argb = Vec::with_capacity(w * h);
            let mut state = 0x1234_5678_9abc_def0u64 ^ ((w as u64) << 8) ^ (h as u64);
            for y in 0..h {
                for x in 0..w {
                    let (r, g, b) = if y < h / 2 {
                        // Repeating 7-pixel horizontal pattern spanning multiple 4x4 tiles so
                        // backward copies cross tile boundaries cleanly.
                        let k = (x % 7) as u8;
                        (
                            k.wrapping_mul(31),
                            255 - k.wrapping_mul(29),
                            k.wrapping_mul(17) ^ 0x55,
                        )
                    } else {
                        // Disjoint 2-symbol-per-channel random bottom half so a dedicated
                        // SimpleTwo Meta-Huffman group strictly beats single-tree coding even at
                        // 17x19.
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        let r = if state & 1 == 0 { 11 } else { 244 };
                        let g = if state & 2 == 0 { 13 } else { 241 };
                        let b = if state & 4 == 0 { 17 } else { 239 };
                        (r, g, b)
                    };
                    rgb.extend_from_slice(&[r, g, b]);
                    argb.push(pack_argb(255, r, g, b));
                }
            }
            let mut cfg = EncodeConfig::balanced();
            cfg.use_meta_huffman = true;
            cfg.meta_huffman_bits = Some(2); // 4x4 tiles, non-aligned with 17, 19, 100, 73
            cfg.meta_huffman_target_max_tiles = 1024;
            cfg.max_cache_bits = 0;

            let plan = select_stream_plan_with_config(&argb, w, h, cfg);
            let EntropyCoding::Meta(ref meta) = plan.coding else {
                panic!("expected Meta-Huffman to be selected for {w}x{h} non-aligned fixture");
            };
            assert_eq!(meta.grid.huffman_bits, 2);
            assert_eq!(meta.grid.block_width, subsample_size(w, 2));
            assert_eq!(meta.grid.block_height, subsample_size(h, 2));

            // Walk tokens with RasterCursor to prove at least one backward copy crosses tiles.
            let mut cursor = RasterCursor::new(w);
            let mut saw_cross_tile_copy = false;
            stream_tokens_with_cache(&argb, &plan.tokens, w, None, |tok| {
                let (sx, sy) = cursor.coords();
                let start_tile = meta.grid.tile_index(sx, sy);
                cursor.advance_token(tok);
                if let EmittedToken::Copy { len, .. } = tok {
                    let end_px = sy * w + sx + usize::from(len) - 1;
                    let end_tile = meta.grid.tile_index(end_px % w, end_px / w);
                    if start_tile != end_tile {
                        saw_cross_tile_copy = true;
                    }
                }
            });
            assert!(
                saw_cross_tile_copy,
                "expected at least one backward copy crossing a 4x4 Meta-Huffman tile on {w}x{h}"
            );

            let mut vp8l = Vec::new();
            let mut bw = BitWriter::new(&mut vp8l, 0);
            bw.write_bits(0x2f, 8);
            bw.write_bits((w - 1) as u64, 14);
            bw.write_bits((h - 1) as u64, 14);
            bw.write_bit(false);
            bw.write_bits(0, 3);
            bw.write_bit(false); // no transforms
            crate::lossless::encoder::write_main_stream_plan(&mut bw, &argb, &plan, w);
            bw.finish();

            let mut webp = Vec::new();
            let padded = vp8l.len() + (vp8l.len() & 1);
            webp.extend_from_slice(b"RIFF");
            webp.extend_from_slice(&((12 + padded) as u32).to_le_bytes());
            webp.extend_from_slice(b"WEBPVP8L");
            webp.extend_from_slice(&(vp8l.len() as u32).to_le_bytes());
            webp.extend_from_slice(&vp8l);
            if vp8l.len() & 1 == 1 {
                webp.push(0);
            }
            assert_dual_decode_rgb(&webp, w as u32, h as u32, &rgb);
        }
    }

    #[test]
    fn meta_huffman_supports_more_than_256_groups_with_high_byte_r_packing() {
        // 136x136 with huffman_bits = 3 (8x8 tiles -> 17x17 = 289 tiles).
        // Give each tile `k` a distinct pair of colors so merging any two tiles increases bit cost,
        // forcing > 256 Huffman groups and exercising R = (id >> 8), G = (id & 0xff) packing.
        let w = 136usize;
        let h = 136usize;
        let mut argb = vec![0u32; w * h];
        let mut rgb = vec![0u8; w * h * 3];
        for ty in 0..17usize {
            for tx in 0..17usize {
                let id = ty * 17 + tx;
                // Distinct (r, g, b) pair per tile with non-repeating checkerboard so LZ77 stays
                // literal and each tile wants its own 2-symbol SimpleTwo trees.
                let r0 = ((id * 37 + 11) & 0xff) as u8;
                let g0 = ((id * 73 + 29) & 0xff) as u8;
                let b0 = ((id * 113 + 53) & 0xff) as u8;
                let r1 = r0.wrapping_add(127);
                let g1 = g0.wrapping_add(97);
                let b1 = b0.wrapping_add(61);
                let mut lcg = (id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55aa_1234;
                for dy in 0..8usize {
                    for dx in 0..8usize {
                        lcg ^= lcg << 13;
                        lcg ^= lcg >> 7;
                        lcg ^= lcg << 17;
                        let (r, g, b) = if lcg & 1 == 0 {
                            (r0, g0, b0)
                        } else {
                            (r1, g1, b1)
                        };
                        let x = tx * 8 + dx;
                        let y = ty * 8 + dy;
                        let idx = y * w + x;
                        argb[idx] = pack_argb(255, r, g, b);
                        rgb[idx * 3] = r;
                        rgb[idx * 3 + 1] = g;
                        rgb[idx * 3 + 2] = b;
                    }
                }
            }
        }

        let mut cfg = EncodeConfig::balanced();
        cfg.use_meta_huffman = true;
        cfg.meta_huffman_bits = Some(3);
        cfg.meta_huffman_target_max_tiles = 512;
        cfg.max_cache_bits = 0;
        cfg.lz77_chain_depth = 0;

        let plan = select_stream_plan_with_config(&argb, w, h, cfg);
        let EntropyCoding::Meta(ref meta) = plan.coding else {
            panic!("expected Meta-Huffman to be selected");
        };
        assert!(
            meta.groups.len() > 256,
            "expected > 256 Huffman groups to exercise high-byte R packing, got {}",
            meta.groups.len()
        );
        assert!(
            meta.entropy_image_data
                .iter()
                .any(|&p| ((p >> 16) & 0xff) > 0),
            "expected at least one entropy-image pixel with non-zero high byte in R"
        );

        // Serialize full VP8L frame directly and verify both decoders match bit-for-bit!
        let mut vp8l = Vec::new();
        let mut bw = BitWriter::new(&mut vp8l, 0);
        bw.write_bits(0x2f, 8);
        bw.write_bits((w - 1) as u64, 14);
        bw.write_bits((h - 1) as u64, 14);
        bw.write_bit(false);
        bw.write_bits(0, 3);
        bw.write_bit(false); // no transforms
        crate::lossless::encoder::write_main_stream_plan(&mut bw, &argb, &plan, w);
        bw.finish();
        let mut webp = Vec::new();
        let padded = vp8l.len() + (vp8l.len() & 1);
        webp.extend_from_slice(b"RIFF");
        webp.extend_from_slice(&((12 + padded) as u32).to_le_bytes());
        webp.extend_from_slice(b"WEBPVP8L");
        webp.extend_from_slice(&(vp8l.len() as u32).to_le_bytes());
        webp.extend_from_slice(&vp8l);
        if vp8l.len() & 1 == 1 {
            webp.push(0);
        }
        assert_dual_decode_rgb(&webp, w as u32, h as u32, &rgb);
    }

    #[test]
    fn meta_tile_grid_coarsens_explicit_bits_on_huge_dimensions() {
        let grid_max = MetaTileGrid::new(16384, 16384, Some(2), 256).unwrap();
        assert_eq!(grid_max.huffman_bits, MAX_HUFFMAN_BITS);
        assert_eq!(grid_max.block_width, 32);
        assert_eq!(grid_max.block_height, 32);
        assert!(grid_max.num_tiles() <= MAX_TILE_BUDGET);

        let grid_4k = MetaTileGrid::new(4096, 4096, Some(2), 256).unwrap();
        assert_eq!(grid_4k.huffman_bits, 8);
        assert_eq!(grid_4k.num_tiles(), 256);

        assert!(MetaTileGrid::new(4, 4, Some(2), 256).is_none());
    }

    #[test]
    fn bin_similar_clusters_separates_tiles_with_different_alpha_entropy() {
        let make_cluster = |alpha_vals: &[u8]| {
            let mut h = HistogramSet::new(0);
            for i in 0..64usize {
                let sym = i % 4;
                h.green[sym] += 1;
                h.red[sym] += 1;
                h.blue[sym] += 1;
                h.alpha[usize::from(alpha_vals[i % alpha_vals.len()])] += 1;
            }
            Cluster::from_histogram(h)
        };

        // Identical RGB histograms across all 4 clusters; clusters 0 & 2 have constant alpha while
        // clusters 1 & 3 have 4-value alpha. Merging 1 into 0 would still look profitable on RGB
        // headers alone, so alpha-aware binning is required to keep the two regimes separate.
        let mut clusters = vec![
            make_cluster(&[255]),
            make_cluster(&[0, 64, 128, 255]),
            make_cluster(&[255]),
            make_cluster(&[0, 64, 128, 255]),
        ];
        let mut merged_into: Vec<usize> = (0..clusters.len()).collect();
        bin_similar_clusters(&mut clusters, &mut merged_into);

        assert!(clusters[0].alive && clusters[1].alive);
        assert_eq!(merged_into[0], 0);
        assert_eq!(merged_into[1], 1);
        assert_eq!(merged_into[2], 0);
        assert_eq!(merged_into[3], 1);
    }
}
