//! VP8L 5-channel histograms, adaptive Color Cache selection, and stream-plan evaluation.

use std::convert::Infallible;

use super::color_cache::{ColorCache, MAX_COLOR_CACHE_BITS};
use super::config::EncodeConfig;
use super::cost::{extra_bits_cost, population_cost, prefix_encode};
use super::huffman::HuffmanCode;
use super::lz77::{
    argb_alpha, argb_blue, argb_green, argb_red, distance_to_plane_code, find_box_lz77_refs_into,
    find_lz77_refs_into, BackwardRefs, RefToken, SlidingHashChain, TokenSource,
    MAX_SPECULATIVE_TOKENS, NUM_DISTANCE_CODES, NUM_GREEN_AND_LENGTH_CODES,
};
use super::meta_huffman::{build_meta_huffman_plan, MetaHuffmanPlan};
use super::optimal_dp::{optimal_dp_parse_into, CostModel};

/// A concrete stream token yielded during histogram accumulation or bitstream emission.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum EmittedToken {
    /// Unmatched packed `0xAARRGGBB` literal pixel.
    Literal(u32),
    /// Color cache hit index in `0..(1 << cache_bits)`.
    CacheIdx(u16),
    /// Backward copy of `len` pixels from `dist` pixels back.
    Copy { len: u16, dist: u32 },
}

/// The 5 channel frequency histograms for one VP8L Huffman code group.
#[derive(Clone, Debug)]
pub(crate) struct HistogramSet {
    pub(crate) green: Vec<u32>,
    pub(crate) red: [u32; 256],
    pub(crate) blue: [u32; 256],
    pub(crate) alpha: [u32; 256],
    pub(crate) dist: [u32; NUM_DISTANCE_CODES],
}

/// The 5 compiled Huffman trees for one VP8L Huffman code group.
#[derive(Clone, Debug)]
pub(crate) struct HuffmanTreeGroup {
    pub(crate) green: HuffmanCode,
    pub(crate) red: HuffmanCode,
    pub(crate) blue: HuffmanCode,
    pub(crate) alpha: HuffmanCode,
    pub(crate) dist: HuffmanCode,
}

impl HuffmanTreeGroup {
    /// Returns `true` when all 4 literal color channels are 0-bit single-literal trees
    /// (meaning every pixel in a `cache_bits == 0` stream emits 0 payload bits).
    #[inline]
    pub(crate) const fn is_uniform_literal(&self) -> bool {
        self.green.is_single_literal()
            && self.red.is_single_literal()
            && self.blue.is_single_literal()
            && self.alpha.is_single_literal()
    }
}

impl HistogramSet {
    /// Allocates an empty histogram set sized for `cache_bits` (`0..=11`).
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

    /// Copies `src` into `self`, resizing `green` to `280 + (1 << cache_bits)` with cache slots zeroed.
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

    /// Accumulates one literal pixel into the 4 color histograms.
    #[inline]
    pub(crate) fn add_literal(&mut self, argb: u32) {
        self.green[usize::from(argb_green(argb))] += 1;
        self.red[usize::from(argb_red(argb))] += 1;
        self.blue[usize::from(argb_blue(argb))] += 1;
        self.alpha[usize::from(argb_alpha(argb))] += 1;
    }

    /// Accumulates one emitted token into the 5 histograms.
    #[inline]
    pub(crate) fn add_emitted(&mut self, token: EmittedToken, xsize: usize) {
        match token {
            EmittedToken::Literal(argb) => self.add_literal(argb),
            EmittedToken::CacheIdx(idx) => {
                self.green[NUM_GREEN_AND_LENGTH_CODES + usize::from(idx)] += 1;
            }
            EmittedToken::Copy { len, dist } => {
                let (len_code, _, _) = prefix_encode(u32::from(len));
                self.green[256 + usize::from(len_code)] += 1;
                let plane_code = distance_to_plane_code(xsize, dist as usize);
                let (dist_code, _, _) = prefix_encode(plane_code);
                self.dist[usize::from(dist_code)] += 1;
            }
        }
    }

    /// Fast estimated total bits (5 tree headers + Shannon payload + length/distance extra bits).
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

    /// Builds the 5 exact RFC 9649 Huffman trees and returns `(trees, group_exact_bits)`
    /// (5 tree headers + 5 coded payloads + length/distance extra bits, excluding cache framing).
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

    /// Builds the 5 exact RFC 9649 Huffman trees and returns `(trees, exact_bits_with_cache_header)`
    /// for a single-group stream.
    pub(crate) fn build_trees_with_exact_cost(&self, cache_bits: u8) -> (HuffmanTreeGroup, u64) {
        let (trees, group_bits) = self.build_trees_with_group_cost();
        let cache_header_bits = if cache_bits > 0 { 4u64 } else { 0u64 };
        (trees, cache_header_bits + group_bits)
    }
}

/// Single source of truth for streaming `tokens` with an optional `cache_bits`-bit color cache.
pub(crate) fn stream_tokens_with_cache<E, F>(
    argb: &[u32],
    tokens: &TokenSource,
    cache_bits: u8,
    xsize: usize,
    cache: Option<&mut ColorCache>,
    mut emit: F,
) -> Result<(), E>
where
    F: FnMut(EmittedToken) -> Result<(), E>,
{
    let mut pos = 0usize;

    if cache_bits == 0 {
        tokens.for_each_token(argb, |tok| match tok {
            RefToken::Literals(count) => {
                let end = pos + count as usize;
                for &pixel in &argb[pos..end] {
                    emit(EmittedToken::Literal(pixel))?;
                }
                pos = end;
                Ok(())
            }
            RefToken::Copy { len, dist } => {
                emit(EmittedToken::Copy { len, dist })?;
                pos += usize::from(len);
                Ok(())
            }
        })?;
        debug_assert_eq!(pos, argb.len());
        return Ok(());
    }

    let cache = cache.expect("ColorCache must be provided when cache_bits > 0");
    cache.reset(cache_bits);

    tokens.for_each_token(argb, |tok| match tok {
        RefToken::Literals(count) => {
            let end = pos + count as usize;
            for &pixel in &argb[pos..end] {
                if let Some(idx) = cache.lookup_or_insert(pixel) {
                    emit(EmittedToken::CacheIdx(idx))?;
                } else {
                    emit(EmittedToken::Literal(pixel))?;
                }
            }
            pos = end;
            Ok(())
        }
        RefToken::Copy { len: 1, dist } => {
            let pixel = argb[pos];
            let pc = distance_to_plane_code(xsize, dist as usize);
            if pc > 4 {
                if let Some(idx) = cache.lookup_or_insert(pixel) {
                    emit(EmittedToken::CacheIdx(idx))?;
                    pos += 1;
                    return Ok(());
                }
            } else {
                cache.insert(pixel);
            }
            emit(EmittedToken::Copy { len: 1, dist })?;
            pos += 1;
            Ok(())
        }
        RefToken::Copy { len, dist } => {
            let len_usize = usize::from(len);
            let dist_usize = dist as usize;
            emit(EmittedToken::Copy { len, dist })?;
            // Overlapping copies (`len >= dist`) repeat `argb[pos - dist .. pos]`, which was
            // already inserted in raster order immediately prior to `pos`. Full periods are
            // idempotent on the cache state; only the trailing `rem = len % dist` pixels can
            // update any slot.
            if len_usize >= dist_usize {
                let rem = len_usize % dist_usize;
                if rem > 0 {
                    cache.insert_slice(&argb[pos + len_usize - rem..pos + len_usize]);
                }
            } else {
                cache.insert_slice(&argb[pos..pos + len_usize]);
            }
            pos += len_usize;
            Ok(())
        }
    })?;
    debug_assert_eq!(pos, argb.len());
    Ok(())
}

struct ShortlistSlot {
    bits: u8,
    est: f64,
    hist: HistogramSet,
}

struct CacheProbeState<'a> {
    argb: &'a [u32],
    tokens: &'a TokenSource,
    xsize: usize,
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

        let xsize = self.xsize;
        let hist = &mut self.hist;
        let mut hits = 0u32;
        let Ok(()) = stream_tokens_with_cache::<Infallible, _>(
            self.argb,
            self.tokens,
            bits,
            xsize,
            Some(&mut self.cache),
            |tok| {
                match tok {
                    EmittedToken::Copy { len, .. } if len >= 2 => {}
                    EmittedToken::Copy { len: 1, dist }
                        if distance_to_plane_code(xsize, dist as usize) <= 4 => {}
                    EmittedToken::CacheIdx(idx) => {
                        hits += 1;
                        hist.green[NUM_GREEN_AND_LENGTH_CODES + usize::from(idx)] += 1;
                    }
                    other => hist.add_emitted(other, xsize),
                }
                Ok(())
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
    xsize: usize,
    max_cache_bits: u8,
) -> (u8, HuffmanTreeGroup, u64) {
    let max_bits = max_cache_bits.min(MAX_COLOR_CACHE_BITS);

    let mut base_hist = HistogramSet::new(0);
    let mut long_copy_hist = HistogramSet::new(0);
    let mut single_pixel_tokens = 0usize;
    let mut pos = 0usize;

    let Ok(()) = tokens.for_each_token::<Infallible, _>(argb, |tok| {
        match tok {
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
                base_hist.add_emitted(emitted, xsize);
                if distance_to_plane_code(xsize, dist as usize) <= 4 {
                    long_copy_hist.add_emitted(emitted, xsize);
                } else {
                    single_pixel_tokens += 1;
                }
                pos += 1;
            }
            RefToken::Copy { len, dist } => {
                let emitted = EmittedToken::Copy { len, dist };
                base_hist.add_emitted(emitted, xsize);
                long_copy_hist.add_emitted(emitted, xsize);
                pos += usize::from(len);
            }
        }
        Ok(())
    });
    debug_assert_eq!(pos, argb.len());

    let (mut best_trees, mut best_exact_bits) = base_hist.build_trees_with_exact_cost(0);
    let mut best_bits = 0u8;

    if max_bits == 0 || single_pixel_tokens < 4 {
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
        xsize,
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

    // Stage 1: widest-first monotonic probe. Because VP8L's color-cache hash for width `k` is a
    // top-bit prefix of `k_max`, `hits(k) <= hits(k_max)` for all `1 <= k <= k_max`.
    let (max_est, max_hits, used_slots) = state.probe(effective_max_bits);
    if max_hits == 0 || (max_hits <= 2 && single_pixel_tokens > 32) {
        return (0, best_trees, best_exact_bits);
    }

    // Stage 2: refine around the slot-density sweet spot `ceil(log2(used_slots))` plus local
    // neighbors so typical streams finish in 2-4 passes instead of scanning all 11 widths.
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
        // Step one further in the improving direction only.
        if lo_est < best_anchor_est && lo > 1 {
            state.probe(lo - 1);
        } else if hi_est < best_anchor_est && hi < effective_max_bits {
            state.probe(hi + 1);
        }
        if effective_max_bits > best_anchor + 2 {
            state.probe((best_anchor + effective_max_bits) / 2);
        }
    }

    // Stage 3: verify retained top-2 shortlisted HistogramSets directly (zero re-traversal).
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

/// Entropy coding mode for a compiled VP8L image stream.
#[derive(Clone)]
pub(crate) enum EntropyCoding {
    /// One shared 5-tree Huffman group across the entire image stream.
    Single(Box<HuffmanTreeGroup>),
    /// Spatially varying Meta-Huffman groups indexed by a recursive entropy sub-image.
    Meta(MetaHuffmanPlan),
}

/// Output of backward-reference, color-cache, and entropy-coding search, ready for on-the-fly
/// bitstream writing.
#[derive(Clone)]
pub(crate) struct BestStreamPlan {
    pub(crate) tokens: TokenSource,
    pub(crate) cache_bits: u8,
    pub(crate) coding: EntropyCoding,
    /// Whether greedy Box local-2D (`plane_code <= 32`) won the greedy stage (guides Box-aware DP).
    pub(crate) box_preferred: bool,
    /// Exact total bitstream bits written by `write_image_stream_plan` (including cache/meta flags).
    pub(crate) exact_stream_bits: u64,
}

impl BestStreamPlan {
    /// Builds a zero-allocation singleton plan when every pixel in the stream equals `first`.
    pub(crate) fn uniform(first: u32, is_argb_img: bool) -> Self {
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

        let exact_stream_bits = 1
            + u64::from(is_argb_img)
            + green.header_bits()
            + red.header_bits()
            + blue.header_bits()
            + alpha.header_bits()
            + dist.header_bits();

        Self {
            tokens: TokenSource::Uniform,
            cache_bits: 0,
            coding: EntropyCoding::Single(Box::new(HuffmanTreeGroup {
                green,
                red,
                blue,
                alpha,
                dist,
            })),
            box_preferred: false,
            exact_stream_bits,
        }
    }
}

/// Attempts Meta-Huffman spatial clustering on `(argb, tokens)`, probing compact cache widths
/// (`0` / `5`) when the single-tree winner used a large color cache (`> 7` bits) so per-group
/// cache alphabets do not bloat Meta-Huffman headers.
#[allow(clippy::too_many_arguments)]
fn try_meta_huffman(
    argb: &[u32],
    tokens: &TokenSource,
    width: usize,
    height: usize,
    single_cb: u8,
    single_trees: Box<HuffmanTreeGroup>,
    single_exact_bits: u64,
    config: EncodeConfig,
) -> (u8, EntropyCoding, u64) {
    let mut win_cb = single_cb;
    let mut win_coding = EntropyCoding::Single(single_trees);
    let mut win_bits = single_exact_bits;

    if !config.use_meta_huffman {
        return (win_cb, win_coding, win_bits);
    }

    if let Some((meta_plan, meta_exact_bits)) =
        build_meta_huffman_plan(argb, tokens, width, height, single_cb, win_bits, config)
    {
        win_cb = single_cb;
        win_coding = EntropyCoding::Meta(meta_plan);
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
                build_meta_huffman_plan(argb, tokens, width, height, cb, win_bits, config)
            {
                win_cb = cb;
                win_coding = EntropyCoding::Meta(meta_plan);
                win_bits = meta_exact_bits;
            }
        }
    }

    (win_cb, win_coding, win_bits)
}

/// Evaluates `tokens` at a fixed `cache_bits` (1 histogram pass + optional Meta-Huffman), avoiding
/// redundant multi-width cache probing after a 1-pass DP optimized specifically for `cache_bits`.
fn evaluate_tokens_at_fixed_cache(
    argb: &[u32],
    tokens: &TokenSource,
    width: usize,
    height: usize,
    is_argb_img: bool,
    cache_bits: u8,
    config: EncodeConfig,
) -> (u8, EntropyCoding, u64) {
    let mut hist = HistogramSet::new(cache_bits);
    let mut cache = (cache_bits > 0).then(|| ColorCache::new(cache_bits));
    let Ok(()) = stream_tokens_with_cache::<Infallible, _>(
        argb,
        tokens,
        cache_bits,
        width,
        cache.as_mut(),
        |tok| {
            hist.add_emitted(tok, width);
            Ok(())
        },
    );
    let (single_trees, base_bits) = hist.build_trees_with_exact_cost(cache_bits);
    let single_exact_bits = base_bits + 1 + u64::from(is_argb_img);

    if is_argb_img && config.use_meta_huffman {
        if let Some((meta_plan, meta_exact_bits)) = build_meta_huffman_plan(
            argb,
            tokens,
            width,
            height,
            cache_bits,
            single_exact_bits,
            config,
        ) {
            return (cache_bits, EntropyCoding::Meta(meta_plan), meta_exact_bits);
        }
    }

    (
        cache_bits,
        EntropyCoding::Single(Box::new(single_trees)),
        single_exact_bits,
    )
}

/// Evaluates `tokens` with adaptive Color Cache + optional Meta-Huffman clustering, returning
/// `(cache_bits, EntropyCoding, exact_stream_bits)`.
pub(crate) fn evaluate_tokens_with_entropy(
    argb: &[u32],
    tokens: &TokenSource,
    width: usize,
    height: usize,
    is_argb_img: bool,
    config: EncodeConfig,
) -> (u8, EntropyCoding, u64) {
    let (best_cb, single_trees, base_bits) =
        choose_best_color_cache(argb, tokens, width, config.max_cache_bits);
    let single_exact_bits = base_bits + 1 + u64::from(is_argb_img);

    if is_argb_img {
        try_meta_huffman(
            argb,
            tokens,
            width,
            height,
            best_cb,
            Box::new(single_trees),
            single_exact_bits,
            config,
        )
    } else {
        (
            best_cb,
            EntropyCoding::Single(Box::new(single_trees)),
            single_exact_bits,
        )
    }
}

/// Evaluates a transform or entropy sub-image stream (`is_argb_img = false`, no Meta-Huffman),
/// deriving its cache cap and LZ77 budget strictly from `parent_config`.
pub(crate) fn select_subimage_stream_plan(
    argb: &[u32],
    xsize: usize,
    local_cache_cap: u8,
    parent_config: EncodeConfig,
) -> BestStreamPlan {
    let height = argb.len().checked_div(xsize).unwrap_or(0);
    let mut cfg = parent_config;
    cfg.max_cache_bits = local_cache_cap.min(parent_config.max_cache_bits);
    cfg.use_meta_huffman = false;
    cfg.use_box_lz77 = false;
    cfg.dp_iterations = 0;
    cfg.dp_chain_depth = 0;
    select_stream_plan_with_config(argb, xsize, height, false, cfg)
}

/// Stage 1: evaluates zero-allocation RLE, Standard lazy LZ77, and zero-hash-chain 32-offset Box
/// local-2D modes paired with single-group adaptive Color Cache, returning the winning greedy plan
/// and reusable hash chain.
pub(crate) fn select_greedy_stream_plan(
    argb: &[u32],
    width: usize,
    is_argb_img: bool,
    config: EncodeConfig,
) -> (BestStreamPlan, Option<SlidingHashChain>) {
    if let Some(&first) = argb.first() {
        if argb.iter().all(|&p| p == first) {
            return (BestStreamPlan::uniform(first, is_argb_img), None);
        }
    }

    // Candidate 1: zero-allocation horizontal RLE.
    let mut best_tokens = TokenSource::Rle;
    let (mut best_cache_bits, mut best_trees, mut best_exact_bits) =
        choose_best_color_cache(argb, &best_tokens, width, config.max_cache_bits);

    let mut box_preferred = false;
    let hard_token_cap = argb.len().min(MAX_SPECULATIVE_TOKENS);
    let mut scratch_refs = BackwardRefs::default();

    // Skip allocating the 256 KiB SlidingHashChain when `< 4` pixels (no 2-pixel copy possible).
    let mut chain = (argb.len() >= 4 && (config.lz77_chain_depth > 0 || config.dp_iterations > 0))
        .then(|| SlidingHashChain::new(argb.len()));

    if let Some(chain_ref) = chain.as_mut() {
        if config.lz77_chain_depth > 0 {
            // Candidate 2: Standard lazy LZ77.
            if find_lz77_refs_into(
                argb,
                width,
                chain_ref,
                config.lz77_chain_depth,
                hard_token_cap,
                &mut scratch_refs,
            ) && !best_tokens.eq_refs(argb, &scratch_refs)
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
    }

    // Candidate 3: zero-hash-chain Box local-2D neighborhood mode (`plane_code <= 32`).
    if is_argb_img
        && config.use_box_lz77
        && config.lz77_chain_depth > 0
        && argb.len() >= 4
        && find_box_lz77_refs_into(argb, width, hard_token_cap, &mut scratch_refs)
        && !best_tokens.eq_refs(argb, &scratch_refs)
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

    let exact_stream_bits = best_exact_bits + 1 + u64::from(is_argb_img);
    let plan = BestStreamPlan {
        tokens: best_tokens,
        cache_bits: best_cache_bits,
        coding: EntropyCoding::Single(Box::new(best_trees)),
        box_preferred,
        exact_stream_bits,
    };
    (plan, chain)
}

/// Stage 2a: upgrades a single-group [`BestStreamPlan`] to Meta-Huffman spatial coding when
/// profitable.
pub(crate) fn apply_meta_huffman(
    argb: &[u32],
    width: usize,
    height: usize,
    is_argb_img: bool,
    config: EncodeConfig,
    mut plan: BestStreamPlan,
) -> BestStreamPlan {
    if matches!(plan.tokens, TokenSource::Uniform) || !is_argb_img || !config.use_meta_huffman {
        return plan;
    }
    if let EntropyCoding::Single(trees) = plan.coding {
        let (cb, coding, bits) = try_meta_huffman(
            argb,
            &plan.tokens,
            width,
            height,
            plan.cache_bits,
            trees,
            plan.exact_stream_bits,
            config,
        );
        plan.cache_bits = cb;
        plan.coding = coding;
        plan.exact_stream_bits = bits;
    }
    plan
}

/// Stage 2b: runs iterative TraceBack Optimal DP on an existing (already Meta-Huffman-evaluated)
/// [`BestStreamPlan`], reusing `chain` without repeating an earlier Meta-Huffman pass.
pub(crate) fn apply_optimal_dp(
    argb: &[u32],
    width: usize,
    height: usize,
    is_argb_img: bool,
    config: EncodeConfig,
    mut plan: BestStreamPlan,
    mut chain: Option<SlidingHashChain>,
) -> BestStreamPlan {
    if matches!(plan.tokens, TokenSource::Uniform)
        || config.dp_iterations == 0
        || config.dp_chain_depth == 0
        || argb.len() < 4
    {
        return plan;
    }

    let use_box_dp = is_argb_img && plan.box_preferred;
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
        if !optimal_dp_parse_into(
            argb,
            width,
            use_box_dp,
            plan.cache_bits,
            &cost_model,
            config.dp_chain_depth,
            hard_token_cap,
            chain_opt.as_mut(),
            &mut scratch_refs,
        ) {
            break;
        }
        if plan.tokens.eq_refs(argb, &scratch_refs) {
            break;
        }
        let cand_tokens = TokenSource::Explicit(std::mem::take(&mut scratch_refs));
        let (new_cb, new_coding, new_bits) = if recheck_cache && iter == 0 {
            evaluate_tokens_with_entropy(argb, &cand_tokens, width, height, is_argb_img, config)
        } else {
            evaluate_tokens_at_fixed_cache(
                argb,
                &cand_tokens,
                width,
                height,
                is_argb_img,
                plan.cache_bits,
                config,
            )
        };
        if new_bits < plan.exact_stream_bits {
            plan.exact_stream_bits = new_bits;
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

/// Stage 2: refines a greedy [`BestStreamPlan`] with Meta-Huffman spatial clustering followed by
/// iterative TraceBack Optimal DP.
pub(crate) fn refine_stream_plan(
    argb: &[u32],
    width: usize,
    height: usize,
    is_argb_img: bool,
    config: EncodeConfig,
    initial: BestStreamPlan,
    chain: Option<SlidingHashChain>,
) -> BestStreamPlan {
    let with_meta = apply_meta_huffman(argb, width, height, is_argb_img, config, initial);
    apply_optimal_dp(argb, width, height, is_argb_img, config, with_meta, chain)
}

/// Evaluates greedy RLE/LZ77/Box + Color Cache followed by Meta-Huffman and Optimal DP refinement.
pub(crate) fn select_stream_plan_with_config(
    argb: &[u32],
    width: usize,
    height: usize,
    is_argb_img: bool,
    config: EncodeConfig,
) -> BestStreamPlan {
    debug_assert_eq!(width * height, argb.len());
    let (greedy, chain) = select_greedy_stream_plan(argb, width, is_argb_img, config);
    refine_stream_plan(argb, width, height, is_argb_img, config, greedy, chain)
}

#[cfg(test)]
pub(crate) fn select_best_stream_plan(
    argb: &[u32],
    xsize: usize,
    is_argb_img: bool,
    max_cache_bits: u8,
) -> BestStreamPlan {
    let height = argb.len().checked_div(xsize).unwrap_or(0);
    let mut cfg = EncodeConfig::balanced();
    cfg.max_cache_bits = max_cache_bits;
    cfg.use_meta_huffman = false;
    cfg.dp_iterations = 0;
    cfg.lz77_chain_depth = super::lz77::STANDARD_MAX_CHAIN;
    select_stream_plan_with_config(argb, xsize, height, is_argb_img, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lossless::encoder::lz77::{pack_argb, STANDARD_MAX_CHAIN};

    /// Reference decoder for `stream_tokens_with_cache` checking every initialized cache slot
    /// directly via `ColorCache::slot` (validating slot 0 identically to every other slot).
    fn decode_stream_with_cache(
        argb: &[u32],
        tokens: &TokenSource,
        cache_bits: u8,
        xsize: usize,
    ) -> (Vec<u32>, Vec<EmittedToken>) {
        let mut emitted = Vec::new();
        let mut enc_cache = (cache_bits > 0).then(|| ColorCache::new(cache_bits));
        let Ok(()) = stream_tokens_with_cache::<Infallible, _>(
            argb,
            tokens,
            cache_bits,
            xsize,
            enc_cache.as_mut(),
            |tok| {
                emitted.push(tok);
                Ok(())
            },
        );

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

        let plan = select_best_stream_plan(&argb, width, true, MAX_COLOR_CACHE_BITS);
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
                let Ok(()) = stream_tokens_with_cache::<Infallible, _>(
                    &argb[..prefix_len],
                    &copy_only_tokens,
                    cache_bits,
                    16,
                    Some(&mut fast_cache),
                    |_| Ok(()),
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
        let plan = select_best_stream_plan(&argb, 64, true, MAX_COLOR_CACHE_BITS);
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
