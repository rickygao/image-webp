//! VP8L 5-channel histograms, adaptive Color Cache selection, and stream-plan evaluation.

use super::bit_writer::BitWriter;
use super::color_cache::{ColorCache, MAX_COLOR_CACHE_BITS};
use super::config::EncodeConfig;
use super::cost::{extra_bits_cost, population_cost, prefix_encode};
use super::huffman::HuffmanCode;
use super::lz77::{
    distance_to_plane_code, find_box_lz77_refs_into, find_lz77_refs_into, is_cacheable_single_copy,
    BackwardRefs, RefToken, SlidingHashChain, TokenSource, MAX_SPECULATIVE_TOKENS,
    NUM_DISTANCE_CODES, NUM_GREEN_AND_LENGTH_CODES,
};
use super::meta_huffman::{build_meta_huffman_plan, MetaHuffmanPlan};
use super::optimal_dp::{optimal_dp_parse_into, CostModel, DpConfig};
use super::pixel::{argb_alpha, argb_blue, argb_green, argb_red};
use super::ImageView;

/// Exact serialized bit length of a compiled stream, transform, or frame.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct SerializedBits(pub(crate) u64);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum EmittedToken {
    Literal(u32),
    CacheIdx(u16),
    Copy { len: u16, dist: u32 },
}

#[derive(Clone, Debug)]
pub(crate) struct HistogramSet {
    pub(crate) green: Vec<u32>,
    pub(crate) red: [u32; 256],
    pub(crate) blue: [u32; 256],
    pub(crate) alpha: [u32; 256],
    pub(crate) dist: [u32; NUM_DISTANCE_CODES],
}

#[derive(Clone, Debug)]
pub(crate) struct HuffmanTreeGroup {
    pub(crate) green: HuffmanCode,
    pub(crate) red: HuffmanCode,
    pub(crate) blue: HuffmanCode,
    pub(crate) alpha: HuffmanCode,
    pub(crate) dist: HuffmanCode,
}

impl HuffmanTreeGroup {
    pub(crate) const fn is_uniform_literal(&self) -> bool {
        self.green.is_single_literal()
            && self.red.is_single_literal()
            && self.blue.is_single_literal()
            && self.alpha.is_single_literal()
    }

    pub(crate) fn write_headers(&self, w: &mut BitWriter<'_>) {
        self.green.write_header(w);
        self.red.write_header(w);
        self.blue.write_header(w);
        self.alpha.write_header(w);
        self.dist.write_header(w);
    }
}

impl HistogramSet {
    pub(crate) fn new(cache_bits: u8) -> Self {
        let cache_size = if cache_bits > 0 {
            1usize << cache_bits
        } else {
            0
        };
        Self {
            green: vec![0u32; NUM_GREEN_AND_LENGTH_CODES + cache_size],
            red: [0u32; 256],
            blue: [0u32; 256],
            alpha: [0u32; 256],
            dist: [0u32; NUM_DISTANCE_CODES],
        }
    }

    fn copy_base_with_cache_bits(&mut self, src: &HistogramSet, cache_bits: u8) {
        let cache_size = if cache_bits > 0 {
            1usize << cache_bits
        } else {
            0
        };
        let green_len = NUM_GREEN_AND_LENGTH_CODES + cache_size;
        self.green.resize(green_len, 0);
        self.green[..NUM_GREEN_AND_LENGTH_CODES]
            .copy_from_slice(&src.green[..NUM_GREEN_AND_LENGTH_CODES]);
        self.green[NUM_GREEN_AND_LENGTH_CODES..].fill(0);
        self.red = src.red;
        self.blue = src.blue;
        self.alpha = src.alpha;
        self.dist = src.dist;
    }

    pub(crate) fn add_from(&mut self, other: &HistogramSet, green_used: usize) {
        for i in 0..green_used {
            self.green[i] += other.green[i];
        }
        for i in 0..256 {
            self.red[i] += other.red[i];
            self.blue[i] += other.blue[i];
            self.alpha[i] += other.alpha[i];
        }
        for i in 0..NUM_DISTANCE_CODES {
            self.dist[i] += other.dist[i];
        }
    }

    pub(crate) fn add_literal(&mut self, argb: u32) {
        self.green[usize::from(argb_green(argb))] += 1;
        self.red[usize::from(argb_red(argb))] += 1;
        self.blue[usize::from(argb_blue(argb))] += 1;
        self.alpha[usize::from(argb_alpha(argb))] += 1;
    }

    pub(crate) fn add_emitted(&mut self, token: EmittedToken, width: usize) {
        match token {
            EmittedToken::Literal(argb) => self.add_literal(argb),
            EmittedToken::CacheIdx(idx) => {
                self.green[NUM_GREEN_AND_LENGTH_CODES + usize::from(idx)] += 1;
            }
            EmittedToken::Copy { len, dist } => {
                let (len_code, _, _) = prefix_encode(u32::from(len));
                self.green[256 + usize::from(len_code)] += 1;
                let plane_code = distance_to_plane_code(width, dist as usize);
                let (dist_code, _, _) = prefix_encode(plane_code);
                self.dist[usize::from(dist_code)] += 1;
            }
        }
    }

    pub(crate) fn estimated_bit_cost(&self, cache_bits: u8) -> f64 {
        let cache_header_bits = if cache_bits > 0 { 4.0 } else { 0.0 };
        cache_header_bits
            + population_cost(&self.green)
            + population_cost(&self.red)
            + population_cost(&self.blue)
            + population_cost(&self.alpha)
            + population_cost(&self.dist)
            + extra_bits_cost(&self.green, 256, 24) as f64
            + extra_bits_cost(&self.dist, 0, NUM_DISTANCE_CODES) as f64
    }

    pub(crate) fn build_trees_with_group_cost(&self) -> (HuffmanTreeGroup, u64) {
        let green = HuffmanCode::build(&self.green);
        let red = HuffmanCode::build(&self.red);
        let blue = HuffmanCode::build(&self.blue);
        let alpha = HuffmanCode::build(&self.alpha);
        let dist = HuffmanCode::build(&self.dist);

        let group_bits = green.total_bits(&self.green)
            + red.total_bits(&self.red)
            + blue.total_bits(&self.blue)
            + alpha.total_bits(&self.alpha)
            + dist.total_bits(&self.dist)
            + extra_bits_cost(&self.green, 256, 24)
            + extra_bits_cost(&self.dist, 0, NUM_DISTANCE_CODES);

        (
            HuffmanTreeGroup {
                green,
                red,
                blue,
                alpha,
                dist,
            },
            group_bits,
        )
    }

    pub(crate) fn build_trees_with_exact_cost(&self, cache_bits: u8) -> (HuffmanTreeGroup, u64) {
        let (trees, group_bits) = self.build_trees_with_group_cost();
        let cache_header_bits = if cache_bits > 0 { 4u64 } else { 0u64 };
        (trees, cache_header_bits + group_bits)
    }
}

pub(crate) fn stream_tokens_with_cache(
    argb: &[u32],
    tokens: &TokenSource,
    cache_bits: u8,
    width: usize,
    cache: Option<&mut ColorCache>,
    mut emit: impl FnMut(EmittedToken),
) {
    let mut pos = 0usize;

    if cache_bits == 0 {
        tokens.for_each_token(argb, |tok| match tok {
            RefToken::Literals(count) => {
                let end = pos + count as usize;
                for &pixel in &argb[pos..end] {
                    emit(EmittedToken::Literal(pixel));
                }
                pos = end;
            }
            RefToken::Copy { len, dist } => {
                emit(EmittedToken::Copy { len, dist });
                pos += usize::from(len);
            }
        });
        debug_assert_eq!(pos, argb.len());
        return;
    }

    let cache = cache.expect("ColorCache must be provided when cache_bits > 0");
    cache.reset(cache_bits);

    tokens.for_each_token(argb, |tok| match tok {
        RefToken::Literals(count) => {
            let end = pos + count as usize;
            for &pixel in &argb[pos..end] {
                if let Some(idx) = cache.lookup_or_insert(pixel) {
                    emit(EmittedToken::CacheIdx(idx));
                } else {
                    emit(EmittedToken::Literal(pixel));
                }
            }
            pos = end;
        }
        RefToken::Copy { len: 1, dist } => {
            let pixel = argb[pos];
            let pc = distance_to_plane_code(width, dist as usize);
            if is_cacheable_single_copy(pc) {
                if let Some(idx) = cache.lookup_or_insert(pixel) {
                    emit(EmittedToken::CacheIdx(idx));
                    pos += 1;
                    return;
                }
            } else {
                cache.insert(pixel);
            }
            emit(EmittedToken::Copy { len: 1, dist });
            pos += 1;
        }
        RefToken::Copy { len, dist } => {
            let len_usize = usize::from(len);
            let dist_usize = dist as usize;
            emit(EmittedToken::Copy { len, dist });
            cache.insert_copy(argb, pos, len_usize, dist_usize);
            pos += len_usize;
        }
    });
    debug_assert_eq!(pos, argb.len());
}

struct ShortlistSlot {
    bits: u8,
    est: f64,
    hist: HistogramSet,
}

struct CacheProbeState<'a> {
    argb: &'a [u32],
    tokens: &'a TokenSource,
    width: usize,
    effective_max_bits: u8,
    base_est: f64,
    long_copy_hist: &'a HistogramSet,
    cache: ColorCache,
    hist: HistogramSet,
    shortlist: [ShortlistSlot; 2],
    probed: [bool; (MAX_COLOR_CACHE_BITS as usize) + 1],
}

impl<'a> CacheProbeState<'a> {
    /// Probes `bits`, returning `(estimated_bits, total_cache_hits, distinct_used_cache_slots)`.
    fn probe(&mut self, bits: u8) -> (f64, u32, usize) {
        if bits == 0 || bits > self.effective_max_bits || self.probed[usize::from(bits)] {
            return (f64::INFINITY, 0, 0);
        }
        self.probed[usize::from(bits)] = true;
        self.hist
            .copy_base_with_cache_bits(self.long_copy_hist, bits);

        let width = self.width;
        let hist = &mut self.hist;
        let mut hits = 0u32;
        stream_tokens_with_cache(
            self.argb,
            self.tokens,
            bits,
            width,
            Some(&mut self.cache),
            |tok| match tok {
                EmittedToken::Copy { len, .. } if len >= 2 => {}
                EmittedToken::Copy { len: 1, dist }
                    if !is_cacheable_single_copy(distance_to_plane_code(width, dist as usize)) => {}
                EmittedToken::CacheIdx(idx) => {
                    hits += 1;
                    hist.green[NUM_GREEN_AND_LENGTH_CODES + usize::from(idx)] += 1;
                }
                other => hist.add_emitted(other, width),
            },
        );

        let used_slots = if hits > 0 {
            self.hist.green[NUM_GREEN_AND_LENGTH_CODES..]
                .iter()
                .filter(|&&c| c > 0)
                .count()
        } else {
            0
        };
        let est = self.hist.estimated_bit_cost(bits);
        if est < self.base_est + 64.0 {
            if est < self.shortlist[0].est {
                self.shortlist.swap(0, 1);
                self.shortlist[0].bits = bits;
                self.shortlist[0].est = est;
                std::mem::swap(&mut self.shortlist[0].hist, &mut self.hist);
            } else if est < self.shortlist[1].est {
                self.shortlist[1].bits = bits;
                self.shortlist[1].est = est;
                std::mem::swap(&mut self.shortlist[1].hist, &mut self.hist);
            }
        }
        (est, hits, used_slots)
    }
}

/// Evaluates `cache_bits` in `0..=max_cache_bits` for `tokens`, probing `effective_max_bits`
/// first (by hash-prefix monotonicity, 0 hits at `k_max` proves 0 hits for every `k <= k_max`)
/// and guiding refinement directly from the observed `used_slots` count.
pub(crate) fn choose_best_color_cache(
    argb: &[u32],
    tokens: &TokenSource,
    width: usize,
    max_cache_bits: u8,
) -> (u8, HuffmanTreeGroup, u64) {
    let max_bits = max_cache_bits.min(MAX_COLOR_CACHE_BITS);
    if max_bits == 0 {
        let mut base_hist = HistogramSet::new(0);
        stream_tokens_with_cache(argb, tokens, 0, width, None, |tok| {
            base_hist.add_emitted(tok, width);
        });
        let (trees, exact_bits) = base_hist.build_trees_with_exact_cost(0);
        return (0, trees, exact_bits);
    }

    let mut base_hist = HistogramSet::new(0);
    let mut long_copy_hist = HistogramSet::new(0);
    let mut single_pixel_tokens = 0usize;
    let mut pos = 0usize;

    tokens.for_each_token(argb, |tok| match tok {
        RefToken::Literals(count) => {
            let count_usize = count as usize;
            for &pixel in &argb[pos..pos + count_usize] {
                base_hist.add_literal(pixel);
            }
            single_pixel_tokens += count_usize;
            pos += count_usize;
        }
        RefToken::Copy { len: 1, dist } => {
            let emitted = EmittedToken::Copy { len: 1, dist };
            base_hist.add_emitted(emitted, width);
            if is_cacheable_single_copy(distance_to_plane_code(width, dist as usize)) {
                single_pixel_tokens += 1;
            } else {
                long_copy_hist.add_emitted(emitted, width);
            }
            pos += 1;
        }
        RefToken::Copy { len, dist } => {
            let emitted = EmittedToken::Copy { len, dist };
            base_hist.add_emitted(emitted, width);
            long_copy_hist.add_emitted(emitted, width);
            pos += usize::from(len);
        }
    });
    debug_assert_eq!(pos, argb.len());

    let (mut best_trees, mut best_exact_bits) = base_hist.build_trees_with_exact_cost(0);
    let mut best_bits = 0u8;

    if single_pixel_tokens < 4 {
        return (0, best_trees, best_exact_bits);
    }

    let effective_max_bits = (1..=max_bits)
        .take_while(|&b| b <= 4 || (1usize << b) <= single_pixel_tokens * 4)
        .last()
        .unwrap_or(0);
    if effective_max_bits == 0 {
        return (0, best_trees, best_exact_bits);
    }

    let base_est = base_hist.estimated_bit_cost(0);
    let mut state = CacheProbeState {
        argb,
        tokens,
        width,
        effective_max_bits,
        base_est,
        long_copy_hist: &long_copy_hist,
        cache: ColorCache::new(1),
        hist: HistogramSet::new(effective_max_bits),
        shortlist: [
            ShortlistSlot {
                bits: 0,
                est: f64::INFINITY,
                hist: HistogramSet::new(0),
            },
            ShortlistSlot {
                bits: 0,
                est: f64::INFINITY,
                hist: HistogramSet::new(0),
            },
        ],
        probed: [false; (MAX_COLOR_CACHE_BITS as usize) + 1],
    };

    // Widest-first monotonic probe: VP8L's color-cache hash for width `k` is a top-bit prefix of
    // `k_max`, so `hits(k) <= hits(k_max)` for all `1 <= k <= k_max`.
    let (max_est, max_hits, used_slots) = state.probe(effective_max_bits);
    if max_hits == 0 || (max_hits <= 2 && single_pixel_tokens > 32) {
        return (0, best_trees, best_exact_bits);
    }

    let hint =
        (used_slots.max(2).next_power_of_two().trailing_zeros() as u8).clamp(1, effective_max_bits);
    let (hint_est, _, _) = state.probe(hint);
    let best_anchor = if hint_est <= max_est {
        hint
    } else {
        effective_max_bits
    };
    let best_anchor_est = hint_est.min(max_est);

    if best_anchor_est < base_est + 512.0 {
        let lo = best_anchor.saturating_sub(1).max(1);
        let hi = (best_anchor + 1).min(effective_max_bits);
        let (lo_est, _, _) = state.probe(lo);
        let (hi_est, _, _) = state.probe(hi);
        if lo_est < best_anchor_est && lo > 1 {
            state.probe(lo - 1);
        } else if hi_est < best_anchor_est && hi < effective_max_bits {
            state.probe(hi + 1);
        }
        if effective_max_bits > best_anchor + 2 {
            state.probe((best_anchor + effective_max_bits) / 2);
        }
    }

    for slot in &state.shortlist {
        if slot.bits == 0 {
            continue;
        }
        let (trees, exact_bits) = slot.hist.build_trees_with_exact_cost(slot.bits);
        if exact_bits < best_exact_bits {
            best_exact_bits = exact_bits;
            best_trees = trees;
            best_bits = slot.bits;
        }
    }

    (best_bits, best_trees, best_exact_bits)
}

fn build_uniform_tree_group(first: u32) -> (HuffmanTreeGroup, u64) {
    let mut green_f = [0u32; NUM_GREEN_AND_LENGTH_CODES];
    let mut red_f = [0u32; 256];
    let mut blue_f = [0u32; 256];
    let mut alpha_f = [0u32; 256];
    let dist_f = [0u32; NUM_DISTANCE_CODES];

    green_f[usize::from(argb_green(first))] = 1;
    red_f[usize::from(argb_red(first))] = 1;
    blue_f[usize::from(argb_blue(first))] = 1;
    alpha_f[usize::from(argb_alpha(first))] = 1;

    let green = HuffmanCode::build(&green_f);
    let red = HuffmanCode::build(&red_f);
    let blue = HuffmanCode::build(&blue_f);
    let alpha = HuffmanCode::build(&alpha_f);
    let dist = HuffmanCode::build(&dist_f);

    let header_bits = green.header_bits()
        + red.header_bits()
        + blue.header_bits()
        + alpha.header_bits()
        + dist.header_bits();

    (
        HuffmanTreeGroup {
            green,
            red,
            blue,
            alpha,
            dist,
        },
        header_bits,
    )
}

/// Single-tree leaf stream plan for transform and Meta-Huffman entropy sub-images.
///
/// Nested Meta-Huffman coding is unrepresentable by construction.
#[derive(Clone)]
pub(crate) struct LeafStreamPlan {
    pub(crate) tokens: TokenSource,
    pub(crate) cache_bits: u8,
    pub(crate) trees: Box<HuffmanTreeGroup>,
    pub(crate) exact_bits: SerializedBits,
}

impl LeafStreamPlan {
    pub(crate) fn uniform(first: u32) -> Self {
        let (trees, header_bits) = build_uniform_tree_group(first);
        // +1 for the `use_color_cache = 0` flag (sub-images omit the meta-Huffman bit).
        Self {
            tokens: TokenSource::Uniform,
            cache_bits: 0,
            trees: Box::new(trees),
            exact_bits: SerializedBits(1 + header_bits),
        }
    }
}

#[derive(Clone)]
pub(crate) enum EntropyCoding {
    Single(Box<HuffmanTreeGroup>),
    Meta(Box<MetaHuffmanPlan>),
}

/// Top-level ARGB image stream plan (`is_argb_img = true` by type; may use Meta-Huffman).
#[derive(Clone)]
pub(crate) struct MainStreamPlan {
    pub(crate) tokens: TokenSource,
    pub(crate) cache_bits: u8,
    pub(crate) coding: EntropyCoding,
    pub(crate) box_preferred: bool,
    pub(crate) exact_bits: SerializedBits,
}

impl MainStreamPlan {
    pub(crate) fn uniform(first: u32) -> Self {
        let (trees, header_bits) = build_uniform_tree_group(first);
        // +2 for `use_color_cache = 0` and `use_meta_huffman = 0`.
        Self {
            tokens: TokenSource::Uniform,
            cache_bits: 0,
            coding: EntropyCoding::Single(Box::new(trees)),
            box_preferred: false,
            exact_bits: SerializedBits(2 + header_bits),
        }
    }
}

/// Probes compact cache widths (`0` / `5`) when the single-tree winner used `> 7` cache bits so
/// per-group cache alphabets do not bloat Meta-Huffman headers.
fn try_meta_huffman(
    view: ImageView<'_>,
    tokens: &TokenSource,
    single_cb: u8,
    single_trees: Box<HuffmanTreeGroup>,
    single_exact_bits: SerializedBits,
    config: EncodeConfig,
) -> (u8, EntropyCoding, SerializedBits) {
    let mut win_cb = single_cb;
    let mut win_coding = EntropyCoding::Single(single_trees);
    let mut win_bits = single_exact_bits;

    if !config.use_meta_huffman {
        return (win_cb, win_coding, win_bits);
    }

    if let Some((meta_plan, meta_exact_bits)) =
        build_meta_huffman_plan(view, tokens, single_cb, win_bits, config)
    {
        win_cb = single_cb;
        win_coding = EntropyCoding::Meta(Box::new(meta_plan));
        win_bits = meta_exact_bits;
    }

    if single_cb > 7 {
        let probe_caches: &[u8] = if config.extra_crunch_candidates {
            &[0, 5]
        } else {
            &[0]
        };
        for &cb in probe_caches {
            if cb > config.max_cache_bits {
                continue;
            }
            if let Some((meta_plan, meta_exact_bits)) =
                build_meta_huffman_plan(view, tokens, cb, win_bits, config)
            {
                win_cb = cb;
                win_coding = EntropyCoding::Meta(Box::new(meta_plan));
                win_bits = meta_exact_bits;
            }
        }
    }

    (win_cb, win_coding, win_bits)
}

fn evaluate_tokens_at_fixed_cache(
    view: ImageView<'_>,
    tokens: &TokenSource,
    cache_bits: u8,
    config: EncodeConfig,
) -> (u8, EntropyCoding, SerializedBits) {
    let mut hist = HistogramSet::new(cache_bits);
    let mut cache = (cache_bits > 0).then(|| ColorCache::new(cache_bits));
    stream_tokens_with_cache(
        view.argb,
        tokens,
        cache_bits,
        view.width,
        cache.as_mut(),
        |tok| hist.add_emitted(tok, view.width),
    );
    let (single_trees, base_bits) = hist.build_trees_with_exact_cost(cache_bits);
    let single_exact_bits = SerializedBits(base_bits + 2);

    if config.use_meta_huffman {
        if let Some((meta_plan, meta_exact_bits)) =
            build_meta_huffman_plan(view, tokens, cache_bits, single_exact_bits, config)
        {
            return (
                cache_bits,
                EntropyCoding::Meta(Box::new(meta_plan)),
                meta_exact_bits,
            );
        }
    }

    (
        cache_bits,
        EntropyCoding::Single(Box::new(single_trees)),
        single_exact_bits,
    )
}

pub(crate) fn evaluate_tokens_with_entropy(
    argb: &[u32],
    tokens: &TokenSource,
    width: usize,
    height: usize,
    config: EncodeConfig,
) -> (u8, EntropyCoding, SerializedBits) {
    let (best_cb, single_trees, base_bits) =
        choose_best_color_cache(argb, tokens, width, config.max_cache_bits);
    let single_exact_bits = SerializedBits(base_bits + 2);

    try_meta_huffman(
        ImageView::new(argb, width, height),
        tokens,
        best_cb,
        Box::new(single_trees),
        single_exact_bits,
        config,
    )
}

fn select_greedy_leaf_plan(
    argb: &[u32],
    width: usize,
    config: EncodeConfig,
    allow_box: bool,
) -> (LeafStreamPlan, Option<SlidingHashChain>, bool) {
    if let Some(&first) = argb.first() {
        if argb.iter().all(|&p| p == first) {
            return (LeafStreamPlan::uniform(first), None, false);
        }
    }

    let mut best_tokens = TokenSource::Rle;
    let (mut best_cache_bits, mut best_trees, mut best_exact_bits) =
        choose_best_color_cache(argb, &best_tokens, width, config.max_cache_bits);

    let mut box_preferred = false;
    let hard_token_cap = argb.len().min(MAX_SPECULATIVE_TOKENS);
    let mut scratch_refs = BackwardRefs::default();

    let mut chain = (argb.len() >= 4 && (config.lz77_chain_depth > 0 || config.dp_iterations > 0))
        .then(|| SlidingHashChain::new(argb.len()));

    if let Some(chain_ref) = chain.as_mut() {
        if config.lz77_chain_depth > 0
            && find_lz77_refs_into(
                argb,
                width,
                chain_ref,
                config.lz77_chain_depth,
                hard_token_cap,
                &mut scratch_refs,
            )
            && !best_tokens.eq_refs(argb, &scratch_refs)
        {
            let cand_tokens = TokenSource::Explicit(std::mem::take(&mut scratch_refs));
            let (cb, trees, bits) =
                choose_best_color_cache(argb, &cand_tokens, width, config.max_cache_bits);
            if bits < best_exact_bits {
                best_exact_bits = bits;
                best_cache_bits = cb;
                best_trees = trees;
                let prev = std::mem::replace(&mut best_tokens, cand_tokens);
                if let TokenSource::Explicit(refs) = prev {
                    scratch_refs = refs;
                }
            } else if let TokenSource::Explicit(refs) = cand_tokens {
                scratch_refs = refs;
            }
        }
    }

    if allow_box
        && config.use_box_lz77
        && config.lz77_chain_depth > 0
        && argb.len() >= 4
        && find_box_lz77_refs_into(argb, width, hard_token_cap, &mut scratch_refs)
        && !best_tokens.eq_refs(argb, &scratch_refs)
        && (matches!(best_tokens, TokenSource::Rle)
            || !TokenSource::Rle.eq_refs(argb, &scratch_refs))
    {
        let cand_tokens = TokenSource::Explicit(std::mem::take(&mut scratch_refs));
        let (cb, trees, bits) =
            choose_best_color_cache(argb, &cand_tokens, width, config.max_cache_bits);
        if bits < best_exact_bits {
            best_exact_bits = bits;
            best_cache_bits = cb;
            best_trees = trees;
            best_tokens = cand_tokens;
            box_preferred = true;
        }
    }

    let leaf = LeafStreamPlan {
        tokens: best_tokens,
        cache_bits: best_cache_bits,
        trees: Box::new(best_trees),
        exact_bits: SerializedBits(best_exact_bits + 1),
    };
    (leaf, chain, box_preferred)
}

pub(crate) fn select_subimage_stream_plan(
    argb: &[u32],
    width: usize,
    local_cache_cap: u8,
    parent_config: EncodeConfig,
) -> LeafStreamPlan {
    let mut cfg = parent_config;
    cfg.max_cache_bits = local_cache_cap.min(parent_config.max_cache_bits);
    cfg.use_meta_huffman = false;
    cfg.use_box_lz77 = false;
    cfg.dp_iterations = 0;
    cfg.dp_chain_depth = 0;
    select_greedy_leaf_plan(argb, width, cfg, false).0
}

pub(crate) fn select_greedy_stream_plan(
    argb: &[u32],
    width: usize,
    config: EncodeConfig,
) -> (MainStreamPlan, Option<SlidingHashChain>) {
    let (leaf, chain, box_preferred) = select_greedy_leaf_plan(argb, width, config, true);
    let plan = MainStreamPlan {
        tokens: leaf.tokens,
        cache_bits: leaf.cache_bits,
        coding: EntropyCoding::Single(leaf.trees),
        box_preferred,
        // +1 for the top-level `use_meta_huffman = 0` flag.
        exact_bits: SerializedBits(leaf.exact_bits.0 + 1),
    };
    (plan, chain)
}

pub(crate) fn apply_meta_huffman(
    argb: &[u32],
    width: usize,
    height: usize,
    config: EncodeConfig,
    mut plan: MainStreamPlan,
) -> MainStreamPlan {
    if matches!(plan.tokens, TokenSource::Uniform) || !config.use_meta_huffman {
        return plan;
    }
    if let EntropyCoding::Single(trees) = plan.coding {
        let (cb, coding, bits) = try_meta_huffman(
            ImageView::new(argb, width, height),
            &plan.tokens,
            plan.cache_bits,
            trees,
            plan.exact_bits,
            config,
        );
        plan.cache_bits = cb;
        plan.coding = coding;
        plan.exact_bits = bits;
    }
    plan
}

pub(crate) fn apply_optimal_dp(
    argb: &[u32],
    width: usize,
    height: usize,
    config: EncodeConfig,
    mut plan: MainStreamPlan,
    mut chain: Option<SlidingHashChain>,
) -> MainStreamPlan {
    if matches!(plan.tokens, TokenSource::Uniform)
        || config.dp_iterations == 0
        || config.dp_chain_depth == 0
        || argb.len() < 4
    {
        return plan;
    }

    let view = ImageView::new(argb, width, height);
    let use_box_dp = plan.box_preferred;
    let mut chain_opt = if use_box_dp {
        None
    } else {
        Some(
            chain
                .take()
                .unwrap_or_else(|| SlidingHashChain::new(argb.len())),
        )
    };
    let hard_token_cap = argb.len().min(MAX_SPECULATIVE_TOKENS);
    let mut scratch_refs = BackwardRefs::default();
    let recheck_cache = config.dp_iterations > 1;

    for iter in 0..config.dp_iterations {
        let cost_model = CostModel::from_coding(&plan.coding, plan.cache_bits);
        let dp_cfg = DpConfig {
            box_only: use_box_dp,
            cache_bits: plan.cache_bits,
            cost_model: &cost_model,
            max_chain: config.dp_chain_depth,
            max_tokens: hard_token_cap,
        };
        if !optimal_dp_parse_into(view, dp_cfg, chain_opt.as_mut(), &mut scratch_refs) {
            break;
        }
        if plan.tokens.eq_refs(argb, &scratch_refs) {
            break;
        }
        let cand_tokens = TokenSource::Explicit(std::mem::take(&mut scratch_refs));
        let (new_cb, new_coding, new_bits) = if recheck_cache && iter == 0 {
            evaluate_tokens_with_entropy(argb, &cand_tokens, width, height, config)
        } else {
            evaluate_tokens_at_fixed_cache(view, &cand_tokens, plan.cache_bits, config)
        };
        if new_bits < plan.exact_bits {
            plan.exact_bits = new_bits;
            plan.cache_bits = new_cb;
            plan.coding = new_coding;
            let prev = std::mem::replace(&mut plan.tokens, cand_tokens);
            if let TokenSource::Explicit(refs) = prev {
                scratch_refs = refs;
            }
        } else {
            break;
        }
    }

    plan
}

pub(crate) fn refine_stream_plan(
    argb: &[u32],
    width: usize,
    height: usize,
    config: EncodeConfig,
    initial: MainStreamPlan,
    chain: Option<SlidingHashChain>,
) -> MainStreamPlan {
    // Release the greedy hash chain before Meta-Huffman whenever DP will not reuse it.
    let chain = chain.filter(|_| {
        config.dp_iterations > 0
            && config.dp_chain_depth > 0
            && argb.len() >= 4
            && !matches!(initial.tokens, TokenSource::Uniform)
            && !initial.box_preferred
    });
    let with_meta = apply_meta_huffman(argb, width, height, config, initial);
    apply_optimal_dp(argb, width, height, config, with_meta, chain)
}

pub(crate) fn select_stream_plan_with_config(
    argb: &[u32],
    width: usize,
    height: usize,
    config: EncodeConfig,
) -> MainStreamPlan {
    debug_assert_eq!(width * height, argb.len());
    let (greedy, chain) = select_greedy_stream_plan(argb, width, config);
    refine_stream_plan(argb, width, height, config, greedy, chain)
}

#[cfg(test)]
pub(crate) fn select_best_stream_plan(
    argb: &[u32],
    width: usize,
    max_cache_bits: u8,
) -> MainStreamPlan {
    let height = argb.len().checked_div(width).unwrap_or(0);
    let mut cfg = EncodeConfig::balanced();
    cfg.max_cache_bits = max_cache_bits;
    cfg.use_meta_huffman = false;
    cfg.dp_iterations = 0;
    cfg.lz77_chain_depth = super::lz77::STANDARD_MAX_CHAIN;
    select_stream_plan_with_config(argb, width, height, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lossless::encoder::lz77::STANDARD_MAX_CHAIN;
    use crate::lossless::encoder::pixel::pack_argb;

    /// Reference decoder for `stream_tokens_with_cache` checking every initialized cache slot
    /// directly via `ColorCache::slot` (validating slot 0 identically to every other slot).
    fn decode_stream_with_cache(
        argb: &[u32],
        tokens: &TokenSource,
        cache_bits: u8,
        width: usize,
    ) -> (Vec<u32>, Vec<EmittedToken>) {
        let mut emitted = Vec::new();
        let mut enc_cache = (cache_bits > 0).then(|| ColorCache::new(cache_bits));
        stream_tokens_with_cache(argb, tokens, cache_bits, width, enc_cache.as_mut(), |tok| {
            emitted.push(tok)
        });

        let mut out = Vec::with_capacity(argb.len());
        let mut dec_cache = (cache_bits > 0).then(|| ColorCache::new(cache_bits));
        for &tok in &emitted {
            match tok {
                EmittedToken::Literal(p) => {
                    out.push(p);
                    if let Some(c) = dec_cache.as_mut() {
                        c.insert(p);
                    }
                }
                EmittedToken::CacheIdx(idx) => {
                    let c = dec_cache.as_ref().expect("cache hit with cache disabled");
                    let pixel = c
                        .slot(idx)
                        .unwrap_or_else(|| panic!("lookup against uninitialized cache slot {idx}"));
                    out.push(pixel);
                }
                EmittedToken::Copy { len, dist } => {
                    let dist = dist as usize;
                    assert!(dist >= 1 && dist <= out.len());
                    let start = out.len();
                    for _ in 0..len {
                        let p = out[out.len() - dist];
                        out.push(p);
                    }
                    if let Some(c) = dec_cache.as_mut() {
                        c.insert_slice(&out[start..]);
                    }
                }
            }
        }
        (out, emitted)
    }

    #[test]
    fn all_three_modes_and_color_cache_reconstruct_pixels_exactly() {
        let width = 32usize;
        let height = 32usize;
        let mut argb = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let p = if y == 0 && x < 4 {
                    0x0000_0000 // Leading zeros test uninitialized slot-0 safety
                } else if (x / 4 + y / 4) % 3 == 0 {
                    pack_argb(255, 10, 20, 30)
                } else if (x + y) % 5 == 0 {
                    pack_argb(128, (x * 7) as u8, (y * 11) as u8, 200)
                } else {
                    pack_argb(255, ((x & 3) * 60) as u8, ((y & 3) * 50) as u8, 100)
                };
                argb.push(p);
            }
        }

        assert_eq!(
            decode_stream_with_cache(&argb, &TokenSource::Rle, 0, width).0,
            argb
        );

        let mut chain = SlidingHashChain::new(argb.len());
        let mut lz77 = BackwardRefs::default();
        assert!(find_lz77_refs_into(
            &argb,
            width,
            &mut chain,
            STANDARD_MAX_CHAIN,
            MAX_SPECULATIVE_TOKENS,
            &mut lz77,
        ));
        let lz77_src = TokenSource::Explicit(lz77);
        assert_eq!(decode_stream_with_cache(&argb, &lz77_src, 0, width).0, argb);

        let mut box_refs = BackwardRefs::default();
        assert!(find_box_lz77_refs_into(
            &argb,
            width,
            MAX_SPECULATIVE_TOKENS,
            &mut box_refs,
        ));
        assert_eq!(
            decode_stream_with_cache(&argb, &TokenSource::Explicit(box_refs), 0, width).0,
            argb
        );

        for bits in 1..=MAX_COLOR_CACHE_BITS {
            assert_eq!(
                decode_stream_with_cache(&argb, &lz77_src, bits, width).0,
                argb
            );
        }

        let plan = select_best_stream_plan(&argb, width, MAX_COLOR_CACHE_BITS);
        assert_eq!(
            decode_stream_with_cache(&argb, &plan.tokens, plan.cache_bits, width).0,
            argb
        );
    }

    #[test]
    fn overlapping_copy_cache_insertion_matches_naive_under_hash_collisions() {
        // Use a tiny 2-bit cache (4 slots) with deliberate hash collisions across every period
        // `dist in 1..=13` and overlapping copy lengths `len in 1..=60`, verifying slot-by-slot
        // equality between `len % dist` fast insertion and naive full-slice insertion.
        let cache_bits = 2u8;
        let num_slots = 1u16 << cache_bits;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;

        for dist in 1..=13usize {
            let mut period = Vec::with_capacity(dist);
            for _ in 0..dist {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                period.push((state as u32) | 0xff00_0000);
            }
            for len in 1..=60usize {
                let mut argb = Vec::with_capacity(dist + len + dist);
                argb.extend_from_slice(&period);
                for i in 0..len {
                    argb.push(period[i % dist]);
                }
                // Trailing literals query every color in `period` after the copy.
                argb.extend_from_slice(&period);

                let prefix_len = dist + len;
                let copy_only_tokens = TokenSource::Explicit(BackwardRefs {
                    tokens: vec![
                        RefToken::Literals(dist as u32),
                        RefToken::Copy {
                            len: len as u16,
                            dist: dist as u32,
                        },
                    ],
                });

                // 1. Assert exact slot-by-slot cache equality immediately after the overlapping
                // copy (before any trailing literals overwrite slots).
                let mut fast_cache = ColorCache::new(cache_bits);
                stream_tokens_with_cache(
                    &argb[..prefix_len],
                    &copy_only_tokens,
                    cache_bits,
                    16,
                    Some(&mut fast_cache),
                    |_| {},
                );
                let mut naive_cache = ColorCache::new(cache_bits);
                naive_cache.insert_slice(&argb[..prefix_len]);
                for slot in 0..num_slots {
                    assert_eq!(
                        fast_cache.slot(slot),
                        naive_cache.slot(slot),
                        "immediate post-copy cache slot {slot} diverged for dist={dist}, len={len}"
                    );
                }

                // 2. Also verify exact end-to-end decode with trailing literals querying every slot.
                let tokens = TokenSource::Explicit(BackwardRefs {
                    tokens: vec![
                        RefToken::Literals(dist as u32),
                        RefToken::Copy {
                            len: len as u16,
                            dist: dist as u32,
                        },
                        RefToken::Literals(dist as u32),
                    ],
                });
                assert_eq!(
                    decode_stream_with_cache(&argb, &tokens, cache_bits, 16).0,
                    argb
                );
            }
        }
    }

    #[test]
    fn nonzero_pixel_hashing_to_slot_zero_emits_legitimate_cache_idx_zero() {
        let nonzero_slot0 = 0x0000_0001u32;
        assert_eq!(ColorCache::hash(nonzero_slot0, 1), 0);
        let slot1_pixel = (1u32..100)
            .find(|&p| ColorCache::hash(p, 1) == 1)
            .expect("must find pixel hashing to slot 1");

        let argb = [nonzero_slot0, slot1_pixel, nonzero_slot0, slot1_pixel];
        let tokens = TokenSource::Explicit(BackwardRefs {
            tokens: vec![RefToken::Literals(argb.len() as u32)],
        });

        let (decoded, emitted) = decode_stream_with_cache(&argb, &tokens, 1, 4);
        assert_eq!(decoded, argb);
        assert_eq!(
            emitted,
            vec![
                EmittedToken::Literal(nonzero_slot0),
                EmittedToken::Literal(slot1_pixel),
                EmittedToken::CacheIdx(0),
                EmittedToken::CacheIdx(1),
            ]
        );
    }

    #[test]
    fn uniform_transformed_image_uses_zero_payload_fast_path() {
        let argb = vec![pack_argb(255, 12, 34, 56); 4096];
        let plan = select_best_stream_plan(&argb, 64, MAX_COLOR_CACHE_BITS);
        assert_eq!(plan.cache_bits, 0);
        assert_eq!(plan.tokens, TokenSource::Uniform);
        let EntropyCoding::Single(ref trees) = plan.coding else {
            panic!("uniform image must use Single entropy coding");
        };
        assert_eq!(trees.green.encode(34), (0, 0));
        assert_eq!(trees.red.encode(12), (0, 0));
        assert_eq!(trees.blue.encode(56), (0, 0));
        assert_eq!(trees.alpha.encode(255), (0, 0));
    }
}
