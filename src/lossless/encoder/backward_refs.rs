//! VP8L LZ77 backward-reference search, 2D distance mapping, and adaptive cache selection.

use super::color_cache::{ColorCache, MAX_COLOR_CACHE_BITS};
use super::cost::{extra_bits_cost, population_cost, prefix_encode};
use super::huffman::HuffmanCode;
use crate::lossless::DISTANCE_MAP;

/// Maximum linear pixel distance representable by VP8L's 40-symbol distance alphabet
/// (`plane_code = dist + 120 <= 2^20`).
pub(crate) const MAX_WINDOW_SIZE: usize = (1 << 20) - 120;

/// Maximum copy length representable by VP8L's 24-symbol length alphabet.
pub(crate) const MAX_MATCH_LENGTH: usize = 4096;

/// Number of distance prefix codes in RFC 9649.
pub(crate) const NUM_DISTANCE_CODES: usize = 40;

/// Number of green + length symbols before color cache indices (`256 + 24`).
pub(crate) const NUM_GREEN_AND_LENGTH_CODES: usize = 256 + 24;

const HASH_BITS: u32 = 16;
const HASH_SIZE: usize = 1 << HASH_BITS;
const HASH_SENTINEL: u32 = u32::MAX;

/// Maximum hash-chain steps per position for Standard LZ77 and Box local-2D modes.
const STANDARD_MAX_CHAIN: usize = 32;
const BOX_MAX_CHAIN: usize = 16;

/// Early-stop match length once a very long match is already found.
const GOOD_ENOUGH_MATCH_LEN: usize = 128;

/// Maximum match length for which lazy lookahead at `pos + 1` is attempted.
const LAZY_MAX_LEN: usize = 32;

/// Number of closest 2D neighborhood entries checked for 1-pixel copies in Box mode.
const BOX_SINGLE_PIXEL_NEIGHBORS: usize = 16;

/// Lazy match score margin: deferring a match at `pos` to `pos + 1` must gain more than
/// roughly one literal's worth of score (`len * 8 - dist_bits`).
const LAZY_SCORE_MARGIN: i32 = 8;

/// Packs `(a, r, g, b)` bytes into endian-independent `0xAARRGGBB`.
#[inline(always)]
pub(crate) const fn pack_argb(a: u8, r: u8, g: u8, b: u8) -> u32 {
    ((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

/// Extracts the alpha byte from packed `0xAARRGGBB`.
#[inline(always)]
pub(crate) const fn argb_alpha(argb: u32) -> u8 {
    (argb >> 24) as u8
}

/// Extracts the red byte from packed `0xAARRGGBB`.
#[inline(always)]
pub(crate) const fn argb_red(argb: u32) -> u8 {
    (argb >> 16) as u8
}

/// Extracts the green byte from packed `0xAARRGGBB`.
#[inline(always)]
pub(crate) const fn argb_green(argb: u32) -> u8 {
    (argb >> 8) as u8
}

/// Extracts the blue byte from packed `0xAARRGGBB`.
#[inline(always)]
pub(crate) const fn argb_blue(argb: u32) -> u8 {
    argb as u8
}

/// Compile-time inverse table for RFC 9649 `DISTANCE_MAP` (`yi in 0..=7`, `xi in -7..=8`).
///
/// Stores the 1-based `plane_code` in `1..=120`, or `0` for `(yi == 0, xi <= 0)`.
const INV_DISTANCE_MAP: [[u8; 16]; 8] = {
    let mut table = [[0u8; 16]; 8];
    let mut i = 0usize;
    while i < DISTANCE_MAP.len() {
        let (xi, yi) = DISTANCE_MAP[i];
        let x_idx = (xi + 7) as usize;
        let y_idx = yi as usize;
        table[y_idx][x_idx] = (i + 1) as u8;
        i += 1;
    }
    table
};

/// Maps a linear pixel backward distance `dist` (`1..=MAX_WINDOW_SIZE`) to its VP8L plane code.
///
/// When `use_distance_map` is `true`, uses RFC 9649's 120-entry 2D neighborhood map and returns
/// the smallest `plane_code` mapping back to `dist` (including aliasing on narrow `xsize < 16`).
/// When `use_distance_map` is `false`, returns `dist + 120`.
#[inline]
pub(crate) fn distance_to_plane_code(xsize: usize, dist: usize, use_distance_map: bool) -> u32 {
    debug_assert!((1..=MAX_WINDOW_SIZE).contains(&dist));
    debug_assert!(xsize >= 1);

    if !use_distance_map || dist > 7 * xsize + 8 {
        return (dist as u32) + 120;
    }

    // For `xsize >= 16`, positive `xi in 0..=8` and negative `xi in -7..=-1` cannot alias.
    if xsize >= 16 {
        let yoffset = dist / xsize;
        let xoffset = dist - yoffset * xsize;
        if xoffset <= 8 {
            let code = INV_DISTANCE_MAP[yoffset][xoffset + 7];
            debug_assert!(code != 0);
            return u32::from(code);
        }
        if yoffset < 7 && xsize - xoffset <= 7 {
            let x_idx = 7 - (xsize - xoffset);
            let code = INV_DISTANCE_MAP[yoffset + 1][x_idx];
            debug_assert!(code != 0);
            return u32::from(code);
        }
        return (dist as u32) + 120;
    }

    // Narrow images (`xsize <= 15`) can have multiple `(xi, yi)` entries aliasing to the same
    // linear distance; scan in ascending order so we always pick the smallest `plane_code`.
    let xsize_i = xsize as i32;
    let dist_i = dist as i32;
    for (i, &(xi, yi)) in DISTANCE_MAP.iter().enumerate() {
        let mapped = (i32::from(xi) + i32::from(yi) * xsize_i).max(1);
        if mapped == dist_i {
            return (i + 1) as u32;
        }
    }

    (dist as u32) + 120
}

/// A single VP8L image-stream token.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum Token {
    /// Unmatched packed `0xAARRGGBB` pixel.
    Literal(u32),
    /// Color cache hit index in `0..(1 << cache_bits)`.
    CacheIdx(u16),
    /// Backward reference copying `len` (`1..=4096`) pixels from `dist` (`1..=MAX_WINDOW_SIZE`).
    Copy { len: u16, dist: u32 },
}

/// Sequence of VP8L tokens encoding an image stream.
#[derive(Clone, Debug, Default)]
pub(crate) struct BackwardRefs {
    pub(crate) tokens: Vec<Token>,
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

    /// Accumulates one token into the 5 histograms.
    #[inline(always)]
    pub(crate) fn add_token(&mut self, token: Token, xsize: usize, use_distance_map: bool) {
        match token {
            Token::Literal(argb) => {
                self.green[usize::from(argb_green(argb))] += 1;
                self.red[usize::from(argb_red(argb))] += 1;
                self.blue[usize::from(argb_blue(argb))] += 1;
                self.alpha[usize::from(argb_alpha(argb))] += 1;
            }
            Token::CacheIdx(idx) => {
                self.green[NUM_GREEN_AND_LENGTH_CODES + usize::from(idx)] += 1;
            }
            Token::Copy { len, dist } => {
                let (len_code, _, _) = prefix_encode(u32::from(len));
                self.green[256 + usize::from(len_code)] += 1;
                let plane_code = distance_to_plane_code(xsize, dist as usize, use_distance_map);
                let (dist_code, _, _) = prefix_encode(plane_code);
                self.dist[usize::from(dist_code)] += 1;
            }
        }
    }

    /// Populates a fresh `HistogramSet` from `refs`.
    #[cfg(test)]
    pub(crate) fn from_refs(
        refs: &BackwardRefs,
        cache_bits: u8,
        xsize: usize,
        use_distance_map: bool,
    ) -> Self {
        let mut hist = Self::new(cache_bits);
        for &tok in &refs.tokens {
            hist.add_token(tok, xsize, use_distance_map);
        }
        hist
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

    /// Builds the 5 exact RFC 9649 Huffman trees and returns `(trees, exact_total_bits)`.
    pub(crate) fn build_trees_with_exact_cost(&self, cache_bits: u8) -> (HuffmanTreeGroup, u64) {
        let green = HuffmanCode::build(&self.green);
        let red = HuffmanCode::build(&self.red);
        let blue = HuffmanCode::build(&self.blue);
        let alpha = HuffmanCode::build(&self.alpha);
        let dist = HuffmanCode::build(&self.dist);

        let cache_header_bits = if cache_bits > 0 { 4u64 } else { 0u64 };
        let exact_bits = cache_header_bits
            + green.total_bits(&self.green)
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
            exact_bits,
        )
    }
}

/// 2-pixel multiplicative hash chain for fast LZ77 backward-reference queries.
///
/// Designed to be built once per image and reused across Standard LZ77, Box mode,
/// and Phase 4 Optimal DP queries.
pub(crate) struct HashChain {
    prev: Vec<u32>,
}

impl HashChain {
    /// Builds a hash chain over `argb`, skipping interior links of constant runs to prevent
    /// chain pollution while preserving run start/end anchors.
    pub(crate) fn build(argb: &[u32]) -> Self {
        let n = argb.len();
        if n < 2 {
            return Self { prev: Vec::new() };
        }

        let mut head = vec![HASH_SENTINEL; HASH_SIZE];
        let mut prev = vec![HASH_SENTINEL; n];

        for i in 0..n - 1 {
            let p0 = argb[i];
            let p1 = argb[i + 1];
            let h = hash_pair(p0, p1);
            prev[i] = head[h];

            // Skip updating `head[h]` strictly inside a constant run (`p[-1] == p[0] == p[1] == p[2]`)
            // so huge flat regions do not crowd out earlier non-flat matches in the same bucket.
            let is_interior_run =
                i >= 1 && p0 == p1 && p0 == argb[i - 1] && i + 2 < n && p0 == argb[i + 2];
            if !is_interior_run {
                head[h] = i as u32;
            }
        }

        Self { prev }
    }

    /// Finds the highest-scoring backward match at `pos` using `self`.
    ///
    /// When `box_only` is `true`, restricts candidates to RFC 9649's 120-entry 2D neighborhood
    /// (`plane_code <= 120`), additionally checking the nearest 2D neighbors for 1-pixel copies.
    pub(crate) fn find_best_match(
        &self,
        argb: &[u32],
        pos: usize,
        xsize: usize,
        use_distance_map: bool,
        max_chain: usize,
        box_only: bool,
    ) -> Option<(u16, u32)> {
        let n = argb.len();
        if pos == 0 || pos >= n {
            return None;
        }
        let max_len = (n - pos).min(MAX_MATCH_LENGTH);
        let max_2d_dist = if use_distance_map {
            (7 * xsize + 8).min(MAX_WINDOW_SIZE)
        } else {
            0
        };
        let window_limit = if box_only {
            max_2d_dist.min(pos)
        } else {
            MAX_WINDOW_SIZE.min(pos)
        };
        if window_limit == 0 {
            return None;
        }

        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let mut best_score = i32::MIN;

        // 1. Direct check of immediate horizontal/vertical/diagonal 2D neighbors.
        let mut consider_direct = |dist: usize| {
            if dist == 0 || dist > window_limit {
                return;
            }
            let cand = pos - dist;
            if argb[cand] != argb[pos] {
                return;
            }
            let len = match_len(argb, cand, pos, max_len);
            let pc = distance_to_plane_code(xsize, dist, use_distance_map);
            if box_only && pc > 120 {
                return;
            }
            if !is_match_worthwhile(len, pc, box_only) {
                return;
            }
            let score = match_score(len, pc);
            if score > best_score {
                best_score = score;
                best_len = len;
                best_dist = dist;
            }
        };

        consider_direct(1);
        if use_distance_map && xsize > 1 {
            consider_direct(xsize);
            if xsize > 2 {
                consider_direct(xsize - 1);
            }
            consider_direct(xsize + 1);
        }

        // Fast exit on long immediate run/vertical copy.
        if best_len >= GOOD_ENOUGH_MATCH_LEN || best_len == max_len {
            return Some((best_len as u16, best_dist as u32));
        }

        // 2. Walk the 2-pixel hash chain for matches of length >= 2.
        if max_len >= 2 && pos < self.prev.len() {
            let p0 = argb[pos];
            let p1 = argb[pos + 1];
            let mut cur = self.prev[pos];
            let mut steps = 0usize;
            let mut chain_budget = max_chain;

            while cur != HASH_SENTINEL && steps < chain_budget {
                let cand = cur as usize;
                let dist = pos - cand;
                if dist > window_limit {
                    break;
                }
                steps += 1;
                cur = self.prev[cand];

                if argb[cand] != p0 || argb[cand + 1] != p1 {
                    continue;
                }

                let pc = distance_to_plane_code(xsize, dist, use_distance_map);
                if box_only && pc > 120 {
                    continue;
                }

                // Exact quick-reject: compute minimum length required to beat `best_score`
                // and probe its tail pixel before scanning from offset 2.
                if best_len >= 2 {
                    let db = plane_code_dist_bits(pc);
                    let needed_raw = best_score + db;
                    if needed_raw >= 0 {
                        let min_needed = (needed_raw / 8) as usize + 1;
                        if min_needed > max_len {
                            // Outside the 2D zone, `dist` (and therefore `db`) only increases.
                            if dist > max_2d_dist {
                                break;
                            }
                            continue;
                        }
                        if min_needed > 2
                            && argb[cand + min_needed - 1] != argb[pos + min_needed - 1]
                        {
                            continue;
                        }
                    }
                }

                let len = 2 + match_len(argb, cand + 2, pos + 2, max_len - 2);
                if !is_match_worthwhile(len, pc, box_only) {
                    continue;
                }
                let score = match_score(len, pc);
                if score > best_score {
                    best_score = score;
                    best_len = len;
                    best_dist = dist;
                    if best_len >= GOOD_ENOUGH_MATCH_LEN || best_len == max_len {
                        break;
                    }
                    if best_len >= 16 {
                        chain_budget = chain_budget.min(max_chain / 2);
                    }
                }
            }
        }

        // 3. In Box mode, if no length >= 2 match was found, scan the closest 2D neighbors for
        // a 1-pixel local-palette copy (0..=2 extra bits).
        if box_only && best_len == 0 {
            let xsize_i = xsize as i32;
            for &(xi, yi) in DISTANCE_MAP.iter().take(BOX_SINGLE_PIXEL_NEIGHBORS) {
                let dist_i = i32::from(xi) + i32::from(yi) * xsize_i;
                if dist_i >= 1 {
                    let dist = dist_i as usize;
                    if dist <= pos && argb[pos - dist] == argb[pos] {
                        return Some((1, dist as u32));
                    }
                }
            }
        }

        if best_len > 0 {
            Some((best_len as u16, best_dist as u32))
        } else {
            None
        }
    }
}

#[inline(always)]
const fn hash_pair(p0: u32, p1: u32) -> usize {
    let h = p0
        .wrapping_mul(0x9e37_79b1)
        .wrapping_add(p1.wrapping_mul(0x85eb_ca77));
    ((h ^ (h >> 16)) >> (32 - HASH_BITS)) as usize
}

#[inline(always)]
fn match_len(argb: &[u32], a: usize, b: usize, max_len: usize) -> usize {
    let s1 = &argb[a..a + max_len];
    let s2 = &argb[b..b + max_len];
    let mut len = 0usize;
    while len + 4 <= max_len
        && s1[len] == s2[len]
        && s1[len + 1] == s2[len + 1]
        && s1[len + 2] == s2[len + 2]
        && s1[len + 3] == s2[len + 3]
    {
        len += 4;
    }
    while len < max_len && s1[len] == s2[len] {
        len += 1;
    }
    len
}

#[inline(always)]
const fn plane_code_dist_bits(plane_code: u32) -> i32 {
    if plane_code <= 4 {
        0
    } else {
        (plane_code - 1).ilog2() as i32
    }
}

#[inline(always)]
const fn match_score(len: usize, plane_code: u32) -> i32 {
    (len as i32) * 8 - plane_code_dist_bits(plane_code)
}

#[inline(always)]
const fn is_match_worthwhile(len: usize, plane_code: u32, box_only: bool) -> bool {
    match len {
        0 => false,
        1 => box_only && plane_code <= 16,
        2 => plane_code <= 256,
        3 => plane_code <= 16_384,
        _ => true,
    }
}

/// Pure horizontal RLE backward-reference matcher (`dist = 1` only).
///
/// Guarantees a 1-symbol 0-bit distance tree (4-bit header), excelling on flat UI, masks,
/// 1-bit palettes, and low-color graphics when paired with Color Cache.
pub(crate) fn find_rle_refs(argb: &[u32]) -> BackwardRefs {
    let n = argb.len();
    let mut tokens = Vec::with_capacity(n / 2 + 1);
    let mut pos = 0usize;

    while pos < n {
        if pos >= 1 && argb[pos] == argb[pos - 1] {
            let max_len = (n - pos).min(MAX_MATCH_LENGTH);
            let len = match_len(argb, pos - 1, pos, max_len);
            tokens.push(Token::Copy {
                len: len as u16,
                dist: 1,
            });
            pos += len;
        } else {
            tokens.push(Token::Literal(argb[pos]));
            pos += 1;
        }
    }

    BackwardRefs { tokens }
}

/// Hash-chain LZ77 matcher with distance-aware lazy matching.
///
/// When `box_only` is `true`, restricts matches to RFC 9649's local 2D neighborhood (`plane_code <= 120`).
pub(crate) fn find_lz77_refs(
    argb: &[u32],
    xsize: usize,
    chain: &HashChain,
    use_distance_map: bool,
    max_chain: usize,
    box_only: bool,
) -> BackwardRefs {
    let n = argb.len();
    let mut tokens = Vec::with_capacity(n / 2 + 1);
    let mut pos = 0usize;
    let mut pending: Option<(u16, u32)> = None;

    while pos < n {
        let current = match pending.take() {
            Some(m) => Some(m),
            None => chain.find_best_match(argb, pos, xsize, use_distance_map, max_chain, box_only),
        };

        if let Some((len0, dist0)) = current {
            let len0_usize = usize::from(len0);
            // Lazy matching for moderate length >= 2 matches (never churn on 1-pixel Box hits).
            if (2..LAZY_MAX_LEN).contains(&len0_usize) && pos + 1 < n {
                if let Some((len1, dist1)) = chain.find_best_match(
                    argb,
                    pos + 1,
                    xsize,
                    use_distance_map,
                    max_chain,
                    box_only,
                ) {
                    let pc0 = distance_to_plane_code(xsize, dist0 as usize, use_distance_map);
                    let pc1 = distance_to_plane_code(xsize, dist1 as usize, use_distance_map);
                    if match_score(usize::from(len1), pc1)
                        > match_score(len0_usize, pc0) + LAZY_SCORE_MARGIN
                    {
                        tokens.push(Token::Literal(argb[pos]));
                        pos += 1;
                        pending = Some((len1, dist1));
                        continue;
                    }
                }
            }

            tokens.push(Token::Copy {
                len: len0,
                dist: dist0,
            });
            pos += len0_usize;
        } else {
            tokens.push(Token::Literal(argb[pos]));
            pos += 1;
        }
    }

    BackwardRefs { tokens }
}

/// Single source of truth for streaming `refs` through a `cache_bits`-bit color cache.
///
/// Replaces eligible `Literal`s and non-immediate `Copy { len: 1, .. }` tokens (`plane_code > 4`)
/// with initialized `CacheIdx` hits, invoking `emit` for every output token.
fn map_with_color_cache<F: FnMut(Token)>(
    argb: &[u32],
    refs: &BackwardRefs,
    cache_bits: u8,
    xsize: usize,
    use_distance_map: bool,
    cache: &mut ColorCache,
    mut emit: F,
) {
    cache.reset(cache_bits);
    let mut pos = 0usize;

    for &tok in &refs.tokens {
        match tok {
            Token::Literal(pixel) => {
                if let Some(idx) = cache.lookup(pixel) {
                    emit(Token::CacheIdx(idx));
                } else {
                    emit(Token::Literal(pixel));
                    cache.insert(pixel);
                }
                pos += 1;
            }
            Token::Copy { len: 1, dist } => {
                let pixel = argb[pos];
                let pc = distance_to_plane_code(xsize, dist as usize, use_distance_map);
                if pc > 4 {
                    if let Some(idx) = cache.lookup(pixel) {
                        emit(Token::CacheIdx(idx));
                        pos += 1;
                        continue;
                    }
                }
                emit(Token::Copy { len: 1, dist });
                cache.insert(pixel);
                pos += 1;
            }
            Token::Copy { len, dist } => {
                let len_usize = usize::from(len);
                emit(Token::Copy { len, dist });
                if dist == 1 {
                    cache.insert(argb[pos]);
                } else {
                    cache.insert_slice(&argb[pos..pos + len_usize]);
                }
                pos += len_usize;
            }
            Token::CacheIdx(idx) => {
                emit(Token::CacheIdx(idx));
                pos += 1;
            }
        }
    }
    debug_assert_eq!(pos, argb.len());
}

/// Applies a `cache_bits`-bit (`1..=11`) color cache to `refs`, replacing eligible literals
/// (and non-immediate 1-pixel copies) with initialized `Token::CacheIdx` entries.
pub(crate) fn apply_color_cache(
    argb: &[u32],
    refs: &BackwardRefs,
    cache_bits: u8,
    xsize: usize,
    use_distance_map: bool,
) -> BackwardRefs {
    assert!((1..=MAX_COLOR_CACHE_BITS).contains(&cache_bits));
    let mut cache = ColorCache::new(cache_bits);
    let mut tokens = Vec::with_capacity(refs.tokens.len());
    map_with_color_cache(
        argb,
        refs,
        cache_bits,
        xsize,
        use_distance_map,
        &mut cache,
        |tok| tokens.push(tok),
    );
    BackwardRefs { tokens }
}

struct CacheProbeState<'a> {
    argb: &'a [u32],
    refs: &'a BackwardRefs,
    xsize: usize,
    use_distance_map: bool,
    effective_max_bits: u8,
    base_est: f64,
    long_copy_hist: &'a HistogramSet,
    cache: ColorCache,
    hist: HistogramSet,
    shortlist: [(u8, f64); 2],
    probed: [bool; (MAX_COLOR_CACHE_BITS as usize) + 1],
}

impl<'a> CacheProbeState<'a> {
    fn populate_hist(&mut self, bits: u8) {
        self.hist
            .copy_base_with_cache_bits(self.long_copy_hist, bits);
        let xsize = self.xsize;
        let use_distance_map = self.use_distance_map;
        let hist = &mut self.hist;
        map_with_color_cache(
            self.argb,
            self.refs,
            bits,
            xsize,
            use_distance_map,
            &mut self.cache,
            |tok| {
                if !matches!(tok, Token::Copy { len, .. } if len >= 2) {
                    hist.add_token(tok, xsize, use_distance_map);
                }
            },
        );
    }

    fn probe(&mut self, bits: u8) -> f64 {
        if bits == 0 || bits > self.effective_max_bits || self.probed[usize::from(bits)] {
            return f64::INFINITY;
        }
        self.probed[usize::from(bits)] = true;
        self.populate_hist(bits);
        let est = self.hist.estimated_bit_cost(bits);
        if est < self.base_est + 64.0 {
            if est < self.shortlist[0].1 {
                self.shortlist[1] = self.shortlist[0];
                self.shortlist[0] = (bits, est);
            } else if est < self.shortlist[1].1 {
                self.shortlist[1] = (bits, est);
            }
        }
        est
    }
}

/// Evaluates `cache_bits` in `0..=max_cache_bits` for `refs`, using pre-accumulated copy
/// histograms and coarse-to-fine population-cost probing followed by exact Huffman verification.
pub(crate) fn choose_best_color_cache(
    argb: &[u32],
    refs: &BackwardRefs,
    xsize: usize,
    use_distance_map: bool,
    max_cache_bits: u8,
) -> (u8, HuffmanTreeGroup, u64) {
    let max_bits = max_cache_bits.min(MAX_COLOR_CACHE_BITS);

    // Pre-accumulate baseline (`cache_bits = 0`) and invariant `Copy { len >= 2 }` histograms
    // in a single pass so cache probes never recompute distance mapping for multi-pixel copies.
    let mut base_hist = HistogramSet::new(0);
    let mut long_copy_hist = HistogramSet::new(0);
    let mut single_pixel_tokens = 0usize;

    for &tok in &refs.tokens {
        base_hist.add_token(tok, xsize, use_distance_map);
        match tok {
            Token::Literal(_) | Token::Copy { len: 1, .. } => {
                single_pixel_tokens += 1;
            }
            Token::Copy { .. } => {
                long_copy_hist.add_token(tok, xsize, use_distance_map);
            }
            Token::CacheIdx(_) => {}
        }
    }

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
        refs,
        xsize,
        use_distance_map,
        effective_max_bits,
        base_est,
        long_copy_hist: &long_copy_hist,
        cache: ColorCache::new(1),
        hist: HistogramSet::new(effective_max_bits),
        shortlist: [(0, f64::INFINITY), (0, f64::INFINITY)],
        probed: [false; (MAX_COLOR_CACHE_BITS as usize) + 1],
    };

    // Stage 1: coarse anchor probe across the valid cache-bit range.
    let anchors = [2u8, 5, 8, 10];
    let mut best_anchor = 0u8;
    let mut best_anchor_est = f64::INFINITY;
    for &b in &anchors {
        if b <= effective_max_bits {
            let est = state.probe(b);
            if est < best_anchor_est {
                best_anchor_est = est;
                best_anchor = b;
            }
        }
    }
    if best_anchor == 0 {
        best_anchor_est = state.probe(1);
        best_anchor = 1;
    }

    // Stage 2: refine around the best anchor whenever color cache is competitive.
    if best_anchor_est < base_est + 512.0 {
        let lo = best_anchor.saturating_sub(2).max(1);
        let hi = (best_anchor + 2).min(effective_max_bits);
        for b in lo..=hi {
            state.probe(b);
        }
        if best_anchor <= 3 {
            state.probe(1);
        }
        if best_anchor >= 9 && effective_max_bits == MAX_COLOR_CACHE_BITS {
            state.probe(MAX_COLOR_CACHE_BITS);
        }
    }

    // Stage 3: verify top-2 shortlisted cache sizes with exact Huffman + RLE header bits.
    let candidates = state.shortlist;
    for &(candidate, _) in &candidates {
        if candidate == 0 {
            continue;
        }
        state.populate_hist(candidate);
        let (trees, exact_bits) = state.hist.build_trees_with_exact_cost(candidate);
        if exact_bits < best_exact_bits {
            best_exact_bits = exact_bits;
            best_trees = trees;
            best_bits = candidate;
        }
    }

    (best_bits, best_trees, best_exact_bits)
}

/// Output of backward-reference and color-cache search, ready for bitstream serialization.
pub(crate) struct BestStreamPlan {
    pub(crate) refs: BackwardRefs,
    pub(crate) cache_bits: u8,
    pub(crate) trees: HuffmanTreeGroup,
}

/// Evaluates RLE, Standard lazy LZ77, and Box local-2D modes paired with adaptive Color Cache
/// selection, returning the exact minimum-bit stream plan.
pub(crate) fn select_best_stream_plan(
    argb: &[u32],
    xsize: usize,
    use_distance_map: bool,
    max_cache_bits: u8,
) -> BestStreamPlan {
    let mut candidates = Vec::with_capacity(3);

    // 1. Pure horizontal RLE mode (0-bit distance tree).
    candidates.push(find_rle_refs(argb));

    // 2. Hash-chain modes (Standard lazy LZ77 + Box local-2D window).
    if argb.len() >= 2 {
        let chain = HashChain::build(argb);
        candidates.push(find_lz77_refs(
            argb,
            xsize,
            &chain,
            use_distance_map,
            STANDARD_MAX_CHAIN,
            false,
        ));
        if use_distance_map && argb.len() >= 4 {
            candidates.push(find_lz77_refs(
                argb,
                xsize,
                &chain,
                true,
                BOX_MAX_CHAIN,
                true,
            ));
        }
    }

    let mut best_idx = 0usize;
    let mut best_cache_bits = 0u8;
    let mut best_trees: Option<HuffmanTreeGroup> = None;
    let mut best_exact_bits = u64::MAX;

    for (idx, refs) in candidates.iter().enumerate() {
        let (cache_bits, trees, exact_bits) =
            choose_best_color_cache(argb, refs, xsize, use_distance_map, max_cache_bits);
        if exact_bits < best_exact_bits {
            best_exact_bits = exact_bits;
            best_cache_bits = cache_bits;
            best_trees = Some(trees);
            best_idx = idx;
        }
    }

    let winning_raw_refs = candidates.swap_remove(best_idx);
    let final_refs = if best_cache_bits > 0 {
        apply_color_cache(
            argb,
            &winning_raw_refs,
            best_cache_bits,
            xsize,
            use_distance_map,
        )
    } else {
        winning_raw_refs
    };

    BestStreamPlan {
        refs: final_refs,
        cache_bits: best_cache_bits,
        trees: best_trees.expect("at least one candidate must exist"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane_code_to_distance_ref(xsize: usize, plane_code: u32) -> usize {
        if plane_code > 120 {
            (plane_code - 120) as usize
        } else {
            let (xi, yi) = DISTANCE_MAP[(plane_code - 1) as usize];
            (i32::from(xi) + i32::from(yi) * (xsize as i32)).max(1) as usize
        }
    }

    fn brute_force_min_plane_code(xsize: usize, dist: usize) -> u32 {
        for pc in 1..=120u32 {
            if plane_code_to_distance_ref(xsize, pc) == dist {
                return pc;
            }
        }
        (dist as u32) + 120
    }

    #[test]
    fn distance_to_plane_code_matches_brute_force_and_inverts_exactly() {
        // Exhaustively check narrow (aliasing) and normal widths.
        for xsize in 1..=32usize {
            for dist in 1..=512usize {
                let pc = distance_to_plane_code(xsize, dist, true);
                assert_eq!(
                    plane_code_to_distance_ref(xsize, pc),
                    dist,
                    "roundtrip mismatch for xsize={xsize}, dist={dist}, pc={pc}"
                );
                assert_eq!(
                    pc,
                    brute_force_min_plane_code(xsize, dist),
                    "non-minimal plane_code for xsize={xsize}, dist={dist}"
                );

                let pc_nomap = distance_to_plane_code(xsize, dist, false);
                assert_eq!(pc_nomap, (dist as u32) + 120);
                assert_eq!(plane_code_to_distance_ref(xsize, pc_nomap), dist);
            }
        }

        // Large widths and boundary distances up to MAX_WINDOW_SIZE.
        for &xsize in &[64usize, 256, 1024, 16384] {
            let boundary_dists = [
                1,
                2,
                7,
                8,
                9,
                xsize - 8,
                xsize - 7,
                xsize - 1,
                xsize,
                xsize + 1,
                xsize + 8,
                xsize + 9,
                7 * xsize - 7,
                7 * xsize,
                7 * xsize + 8,
                7 * xsize + 9,
                8 * xsize,
                65_536,
                MAX_WINDOW_SIZE - 1,
                MAX_WINDOW_SIZE,
            ];
            for dist in boundary_dists {
                if dist < 1 || dist > MAX_WINDOW_SIZE {
                    continue;
                }
                let pc = distance_to_plane_code(xsize, dist, true);
                assert_eq!(
                    plane_code_to_distance_ref(xsize, pc),
                    dist,
                    "large-width roundtrip mismatch for xsize={xsize}, dist={dist}"
                );
                let (dist_sym, _, _) = prefix_encode(pc);
                assert!(
                    usize::from(dist_sym) < NUM_DISTANCE_CODES,
                    "distance symbol {dist_sym} out of range for dist={dist}, pc={pc}"
                );
            }
        }
    }

    #[test]
    fn max_window_distance_produces_valid_distance_symbol_39() {
        let pc = distance_to_plane_code(1024, MAX_WINDOW_SIZE, true);
        assert_eq!(pc, 1 << 20);
        let (sym, extra_bits, extra_val) = prefix_encode(pc);
        assert_eq!(sym, 39);
        assert_eq!(extra_bits, 18);
        assert_eq!(extra_val, (1 << 18) - 1);
    }

    fn decode_refs_reference(refs: &BackwardRefs, cache_bits: u8) -> Vec<u32> {
        let mut out = Vec::new();
        let mut cache = (cache_bits > 0).then(|| ColorCache::new(cache_bits));

        for &tok in &refs.tokens {
            match tok {
                Token::Literal(p) => {
                    out.push(p);
                    if let Some(c) = cache.as_mut() {
                        c.insert(p);
                    }
                }
                Token::CacheIdx(idx) => {
                    let c = cache.as_ref().expect("cache hit with cache disabled");
                    // Reference check: slot MUST be initialized (no uninitialized zero lookup).
                    let slot = usize::from(idx);
                    assert!(
                        c.lookup(0).is_some() || slot != 0 || out.contains(&0),
                        "unexpected lookup of uninitialized slot"
                    );
                    // Read via public-free check: find pixel from out matching this slot.
                    let pixel = out
                        .iter()
                        .rev()
                        .copied()
                        .find(|&p| ColorCache::hash(p, cache_bits) == slot)
                        .expect("cache slot must hold a previously emitted pixel");
                    assert_eq!(c.lookup(pixel), Some(idx));
                    out.push(pixel);
                }
                Token::Copy { len, dist } => {
                    let dist = dist as usize;
                    assert!(dist >= 1 && dist <= out.len());
                    let start = out.len();
                    for _ in 0..len {
                        let p = out[out.len() - dist];
                        out.push(p);
                    }
                    if let Some(c) = cache.as_mut() {
                        c.insert_slice(&out[start..]);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn all_three_modes_and_color_cache_reconstruct_pixels_exactly() {
        let width = 32usize;
        let height = 32usize;
        // Structured repeating pattern with runs, 2D repeats, and leading zeros (0x0000_0000).
        let mut argb = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let p = if y == 0 && x < 4 {
                    0x0000_0000 // Leading zeros test uninitialized cache slot safety!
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

        let rle = find_rle_refs(&argb);
        assert_eq!(decode_refs_reference(&rle, 0), argb);

        let chain = HashChain::build(&argb);
        let lz77 = find_lz77_refs(&argb, width, &chain, true, STANDARD_MAX_CHAIN, false);
        assert_eq!(decode_refs_reference(&lz77, 0), argb);

        let box_refs = find_lz77_refs(&argb, width, &chain, true, BOX_MAX_CHAIN, true);
        assert_eq!(decode_refs_reference(&box_refs, 0), argb);

        // Verify color cache application across all valid cache_bits 1..=11.
        for bits in 1..=MAX_COLOR_CACHE_BITS {
            let cached = apply_color_cache(&argb, &lz77, bits, width, true);
            assert_eq!(decode_refs_reference(&cached, bits), argb);
        }

        // Verify select_best_stream_plan reconstructs identically.
        let plan = select_best_stream_plan(&argb, width, true, MAX_COLOR_CACHE_BITS);
        assert_eq!(decode_refs_reference(&plan.refs, plan.cache_bits), argb);
    }

    #[test]
    fn hash_chain_handles_long_constant_runs_and_still_finds_anchor() {
        // 5000 identical pixels followed by a distinct suffix, repeated later.
        let mut argb = vec![0xffaa_bbcc; 5000];
        argb.extend_from_slice(&[0xff11_2233, 0xff44_5566, 0xff77_8899]);
        argb.extend_from_slice(&[0xff00_0001; 10]);
        argb.extend_from_slice(&[
            0xffaa_bbcc,
            0xffaa_bbcc,
            0xff11_2233,
            0xff44_5566,
            0xff77_8899,
        ]);

        let chain = HashChain::build(&argb);
        let query_pos = 5000 + 3 + 10;
        let m = chain.find_best_match(&argb, query_pos, 64, true, STANDARD_MAX_CHAIN, false);
        assert_eq!(m, Some((5, (query_pos - 4998) as u32)));
    }
}
