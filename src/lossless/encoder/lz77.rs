//! VP8L LZ77 backward-reference matchers, 2D distance mapping, and bounded-memory sliding hash chain.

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

/// Default ring-buffer window bits (`1 << 20` entries = 4 MiB max regardless of image size).
pub(crate) const DEFAULT_WINDOW_BITS: u32 = 20;

const HASH_BITS: u32 = 16;
const HASH_SIZE: usize = 1 << HASH_BITS;
const HASH_SENTINEL: u32 = u32::MAX;

#[cfg(test)]
pub(crate) const STANDARD_MAX_CHAIN: usize = 32;

/// Early-stop match length once a very long match is already found.
const GOOD_ENOUGH_MATCH_LEN: usize = 128;

/// Maximum match length for which lazy lookahead at `pos + 1` is attempted.
const LAZY_MAX_LEN: usize = 32;

/// Number of closest 2D neighborhood entries checked for 1-pixel copies in Box/DP modes.
pub(crate) const BOX_SINGLE_PIXEL_NEIGHBORS: usize = 16;

/// Maximum 2D plane code allowed in Box mode (`1..=32`, collapsing the distance alphabet to
/// 10 prefix symbols with at most 3 extra bits).
pub(crate) const BOX_MAX_PLANE_CODE: u32 = 32;

/// Hard upper bound on speculative LZ77/Box/DP token vectors (`<= 256 MiB` even on `16384x16384`).
pub(crate) const MAX_SPECULATIVE_TOKENS: usize = 33_554_432;

/// Precomputed disjoint 2D neighborhood distances for a stream width `xsize`:
/// - `direct[..direct_len]`: the exact distinct subset of `[1, xsize, xsize - 1, xsize + 1]` valid
///   for `xsize` (tracked with O(N) amortized match extents in Box and DP).
/// - `box_only[..box_only_len]`: all remaining distinct positive distances from `DISTANCE_MAP[..32]`
///   in ascending `plane_code` order, strictly disjoint from `direct`.
/// - `box_single_len`: prefix of `box_only` belonging to `DISTANCE_MAP[..16]` for 1-pixel copies.
pub(crate) struct BoxNeighborDists {
    pub(crate) direct: [usize; 4],
    pub(crate) direct_pc: [u32; 4],
    pub(crate) direct_len: usize,
    pub(crate) box_only: [usize; BOX_MAX_PLANE_CODE as usize],
    pub(crate) box_only_pc: [u32; BOX_MAX_PLANE_CODE as usize],
    pub(crate) box_only_len: usize,
    pub(crate) box_single_len: usize,
}

impl BoxNeighborDists {
    pub(crate) fn for_width(xsize: usize) -> Self {
        let mut direct = [0usize; 4];
        let mut direct_pc = [0u32; 4];
        let mut direct_len = 0usize;

        let mut push_direct = |d: usize| {
            if d >= 1 && !direct[..direct_len].contains(&d) {
                direct[direct_len] = d;
                direct_pc[direct_len] = distance_to_plane_code(xsize, d);
                direct_len += 1;
            }
        };
        push_direct(1);
        if xsize > 1 {
            push_direct(xsize);
            if xsize > 2 {
                push_direct(xsize - 1);
            }
            push_direct(xsize + 1);
        }

        let mut box_only = [0usize; BOX_MAX_PLANE_CODE as usize];
        let mut box_only_pc = [0u32; BOX_MAX_PLANE_CODE as usize];
        let mut box_only_len = 0usize;
        let mut box_single_len = 0usize;
        let xsize_i = xsize as i32;

        for (i, &(xi, yi)) in DISTANCE_MAP
            .iter()
            .take(BOX_MAX_PLANE_CODE as usize)
            .enumerate()
        {
            let d_i = i32::from(xi) + i32::from(yi) * xsize_i;
            if d_i < 1 {
                continue;
            }
            let d = d_i as usize;
            if direct[..direct_len].contains(&d) || box_only[..box_only_len].contains(&d) {
                continue;
            }
            box_only[box_only_len] = d;
            box_only_pc[box_only_len] = distance_to_plane_code(xsize, d);
            box_only_len += 1;
            if i < BOX_SINGLE_PIXEL_NEIGHBORS {
                box_single_len = box_only_len;
            }
        }

        Self {
            direct,
            direct_pc,
            direct_len,
            box_only,
            box_only_pc,
            box_only_len,
            box_single_len,
        }
    }

    #[inline]
    pub(crate) fn direct_slice(&self) -> &[usize] {
        &self.direct[..self.direct_len]
    }

    #[inline]
    pub(crate) fn box_only_slice(&self) -> &[usize] {
        &self.box_only[..self.box_only_len]
    }

    #[inline]
    pub(crate) fn box_single_slice(&self) -> &[usize] {
        &self.box_only[..self.box_single_len]
    }
}

/// Lazy match score margin: deferring a match at `pos` to `pos + 1` must gain more than
/// roughly one literal's worth of score (`len * 8 - dist_bits`).
const LAZY_SCORE_MARGIN: i32 = 8;

/// Packs `(a, r, g, b)` bytes into endian-independent `0xAARRGGBB`.
#[inline]
pub(crate) const fn pack_argb(a: u8, r: u8, g: u8, b: u8) -> u32 {
    ((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

/// Extracts the alpha byte from packed `0xAARRGGBB`.
#[inline]
pub(crate) const fn argb_alpha(argb: u32) -> u8 {
    (argb >> 24) as u8
}

/// Extracts the red byte from packed `0xAARRGGBB`.
#[inline]
pub(crate) const fn argb_red(argb: u32) -> u8 {
    (argb >> 16) as u8
}

/// Extracts the green byte from packed `0xAARRGGBB`.
#[inline]
pub(crate) const fn argb_green(argb: u32) -> u8 {
    (argb >> 8) as u8
}

/// Extracts the blue byte from packed `0xAARRGGBB`.
#[inline]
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

/// Maps a linear pixel backward distance `dist` (`1..=MAX_WINDOW_SIZE`) to its minimal RFC 9649
/// 2D VP8L plane code (`1..=120` when present in `DISTANCE_MAP`, otherwise `dist + 120`).
///
/// Both `libwebp` and `image-webp` decoders apply `plane_code_to_distance(width, code)` on every
/// VP8L image stream (main ARGB and transform/entropy sub-images alike).
#[inline]
pub(crate) fn distance_to_plane_code(xsize: usize, dist: usize) -> u32 {
    debug_assert!((1..=MAX_WINDOW_SIZE).contains(&dist));
    debug_assert!(xsize >= 1);

    if dist > 7 * xsize + 8 {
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

/// Coalesced backward-reference stream token.
///
/// Consecutive literal pixels are coalesced into `Literals(count)` with pixel values read from
/// the source `argb` buffer at the implicit stream position, keeping pure-literal or uniform
/// images to a single 8-byte token regardless of resolution.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum RefToken {
    /// `count` consecutive literal pixels from `argb[pos..pos + count]`.
    Literals(u32),
    /// Backward copy of `len` (`1..=4096`) pixels from `dist` (`1..=MAX_WINDOW_SIZE`).
    Copy { len: u16, dist: u32 },
}

/// Compact sequence of coalesced LZ77 tokens representing an image stream.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct BackwardRefs {
    pub(crate) tokens: Vec<RefToken>,
}

impl BackwardRefs {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.tokens.clear();
    }

    /// Appends or coalesces a literal pixel, returning `false` (clearing `self`) if appending a
    /// new token would exceed `max_tokens`.
    #[inline]
    pub(crate) fn try_push_literal(&mut self, max_tokens: usize) -> bool {
        if let Some(RefToken::Literals(count)) = self.tokens.last_mut() {
            *count += 1;
            true
        } else if self.tokens.len() < max_tokens {
            self.tokens.push(RefToken::Literals(1));
            true
        } else {
            self.tokens.clear();
            false
        }
    }

    /// Appends a backward copy token, returning `false` (clearing `self`) if `max_tokens` would
    /// be exceeded.
    #[inline]
    pub(crate) fn try_push_copy(&mut self, len: u16, dist: u32, max_tokens: usize) -> bool {
        if self.tokens.len() < max_tokens {
            self.tokens.push(RefToken::Copy { len, dist });
            true
        } else {
            self.tokens.clear();
            false
        }
    }
}

/// Token stream source avoiding heap allocations for uniform and horizontal-RLE candidates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum TokenSource {
    /// Uniform stream (`argb.len()` identical literals, 0-byte allocation).
    Uniform,
    /// Horizontal RLE (`dist = 1` runs replayed directly from `argb`, 0-byte allocation).
    Rle,
    /// Explicit coalesced LZ77 or Optimal DP token sequence.
    Explicit(BackwardRefs),
}

impl TokenSource {
    /// Streams coalesced `RefToken`s for `argb` without allocating on `Uniform` or `Rle`.
    pub(crate) fn for_each_token<E, F>(&self, argb: &[u32], mut f: F) -> Result<(), E>
    where
        F: FnMut(RefToken) -> Result<(), E>,
    {
        match self {
            Self::Uniform => {
                if !argb.is_empty() {
                    f(RefToken::Literals(argb.len() as u32))?;
                }
                Ok(())
            }
            Self::Rle => {
                let n = argb.len();
                let mut pos = 0usize;
                while pos < n {
                    if pos >= 1 && argb[pos] == argb[pos - 1] {
                        let max_len = (n - pos).min(MAX_MATCH_LENGTH);
                        let len = match_len(argb, pos - 1, pos, max_len);
                        f(RefToken::Copy {
                            len: len as u16,
                            dist: 1,
                        })?;
                        pos += len;
                    } else {
                        let lit_start = pos;
                        pos += 1;
                        while pos < n && argb[pos] != argb[pos - 1] {
                            pos += 1;
                        }
                        f(RefToken::Literals((pos - lit_start) as u32))?;
                    }
                }
                Ok(())
            }
            Self::Explicit(refs) => {
                for &tok in &refs.tokens {
                    f(tok)?;
                }
                Ok(())
            }
        }
    }

    /// Returns `true` if `self` emits the exact same `RefToken` sequence as `other` for `argb`.
    pub(crate) fn eq_refs(&self, argb: &[u32], other: &BackwardRefs) -> bool {
        match self {
            Self::Explicit(refs) => refs == other,
            Self::Uniform => {
                if argb.is_empty() {
                    other.tokens.is_empty()
                } else {
                    other.tokens.len() == 1
                        && other.tokens[0] == RefToken::Literals(argb.len() as u32)
                }
            }
            Self::Rle => {
                let mut idx = 0usize;
                let res = self.for_each_token(argb, |tok| {
                    if other.tokens.get(idx) == Some(&tok) {
                        idx += 1;
                        Ok(())
                    } else {
                        Err(())
                    }
                });
                res.is_ok() && idx == other.tokens.len()
            }
        }
    }
}

/// Online, window-bounded 2-pixel multiplicative hash chain.
///
/// Caps `prev` to a power-of-two ring buffer of at most `1 << 20` entries (4 MiB fixed even on
/// 16384x16384 images), safely retaining `>= 120` slack slots past `MAX_WINDOW_SIZE` for lazy
/// lookahead.
pub(crate) struct SlidingHashChain {
    head: Vec<u32>,
    prev: Vec<u32>,
    ring_mask: usize,
    max_window: usize,
    inserted_up_to: usize,
}

impl SlidingHashChain {
    /// Allocates a `SlidingHashChain` sized for `argb_len` pixels with default `1 << 20` ring cap.
    pub(crate) fn new(argb_len: usize) -> Self {
        Self::with_window_bits(argb_len, DEFAULT_WINDOW_BITS)
    }

    /// Allocates a `SlidingHashChain` with an explicit power-of-two `window_bits` cap.
    pub(crate) fn with_window_bits(argb_len: usize, window_bits: u32) -> Self {
        assert!((4..=DEFAULT_WINDOW_BITS).contains(&window_bits));
        let cap = 1usize << window_bits;
        let ring_len = argb_len.max(2).next_power_of_two().min(cap);
        let max_window = if ring_len >= argb_len {
            MAX_WINDOW_SIZE
        } else {
            // Leave slack slots beyond `max_window` so 1-pixel lazy lookahead can never
            // overwrite a live in-window `prev` entry.
            MAX_WINDOW_SIZE.min(ring_len - 4)
        };
        Self {
            head: vec![HASH_SENTINEL; HASH_SIZE],
            prev: vec![HASH_SENTINEL; ring_len],
            ring_mask: ring_len - 1,
            max_window,
            inserted_up_to: 0,
        }
    }

    /// Resets the hash chain for reuse without reallocating buffers.
    pub(crate) fn reset(&mut self) {
        self.head.fill(HASH_SENTINEL);
        self.inserted_up_to = 0;
    }

    /// Inserts all positions `< limit` not yet inserted into the sliding hash chain,
    /// skipping interior links of constant runs to prevent bucket pollution.
    #[inline]
    pub(crate) fn advance_to(&mut self, argb: &[u32], limit: usize) {
        let n = argb.len();
        let target = limit.min(n.saturating_sub(1));
        let ring_mask = self.ring_mask;

        while self.inserted_up_to < target {
            let i = self.inserted_up_to;
            self.inserted_up_to = i + 1;

            let p0 = argb[i];
            let p1 = argb[i + 1];
            // Skip strictly interior positions of constant runs (`p[-1] == p[0] == p[1] == p[2]`)
            // while preserving run start and end anchors.
            if i >= 1 && p0 == p1 && p0 == argb[i - 1] && i + 2 < n && p0 == argb[i + 2] {
                continue;
            }
            let h = hash_pair(p0, p1);
            self.prev[i & ring_mask] = self.head[h];
            self.head[h] = i as u32;
        }
    }

    /// Finds the highest-scoring backward match at `pos` (`self.inserted_up_to` must be `== pos`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find_best_match(
        &self,
        argb: &[u32],
        pos: usize,
        xsize: usize,
        max_chain: usize,
    ) -> Option<(u16, u32)> {
        let n = argb.len();
        if pos == 0 || pos >= n {
            return None;
        }
        debug_assert!(self.inserted_up_to <= pos);

        let max_len = (n - pos).min(MAX_MATCH_LENGTH);
        let max_2d_dist = (7 * xsize + 8).min(self.max_window);
        let window_limit = self.max_window.min(pos);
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
            let pc = distance_to_plane_code(xsize, dist);
            if !is_match_worthwhile(len, pc, false) {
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
        if xsize > 1 {
            consider_direct(xsize);
            if xsize > 2 {
                consider_direct(xsize - 1);
            }
            consider_direct(xsize + 1);
        }

        if best_len >= GOOD_ENOUGH_MATCH_LEN || best_len == max_len {
            return Some((best_len as u16, best_dist as u32));
        }

        // 2. Walk the 2-pixel hash chain for matches of length >= 2.
        if max_len >= 2 {
            let p0 = argb[pos];
            let p1 = argb[pos + 1];
            let h = hash_pair(p0, p1);
            let mut cur = self.head[h];
            let mut steps = 0usize;
            let mut chain_budget = max_chain;
            let ring_mask = self.ring_mask;

            while cur != HASH_SENTINEL && steps < chain_budget {
                let cand = cur as usize;
                if cand >= pos {
                    break;
                }
                let dist = pos - cand;
                if dist > window_limit {
                    break;
                }
                // Scale chain budget down once probes leave the warm L2/L3 cache window so
                // unmatched high-entropy photo pixels do not thrash cold DRAM.
                if dist > 131_072 && steps >= 8 {
                    break;
                }
                if dist > 32_768 && steps >= 16 {
                    break;
                }
                steps += 1;
                cur = self.prev[cand & ring_mask];

                if argb[cand] != p0 || argb[cand + 1] != p1 {
                    continue;
                }

                let pc = distance_to_plane_code(xsize, dist);

                // Minimum length required by BOTH `is_match_worthwhile` and beating `best_score`.
                let min_worth = min_worthwhile_len(pc);
                let mut min_needed = min_worth;
                if best_len >= 2 {
                    let db = plane_code_dist_bits(pc);
                    let needed_raw = best_score + db;
                    if needed_raw >= 0 {
                        min_needed = min_needed.max((needed_raw / 8) as usize + 1);
                    }
                }
                if min_needed > max_len {
                    if dist > max_2d_dist {
                        break;
                    }
                    continue;
                }
                if min_needed > 2 && argb[cand + min_needed - 1] != argb[pos + min_needed - 1] {
                    continue;
                }

                let len = 2 + match_len(argb, cand + 2, pos + 2, max_len - 2);
                if len < min_worth {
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

        if best_len > 0 {
            Some((best_len as u16, best_dist as u32))
        } else {
            None
        }
    }

    /// Enumerates hash-chain `(match_len, dist)` candidates at `pos` for TraceBack Optimal DP
    /// (`self.inserted_up_to <= pos`), using real group distance costs (`dist_sym` and suffix-min
    /// `min_dist_cost_from_sym`) so pruning never drops a farther distance with a cheaper Huffman code.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_each_dp_chain_match<F: FnMut(usize, usize)>(
        &self,
        argb: &[u32],
        pos: usize,
        max_len: usize,
        xsize: usize,
        max_chain: usize,
        initial_best_len: usize,
        initial_far_len: usize,
        initial_far_dc: f32,
        dist_sym_cost: &[f32; NUM_DISTANCE_CODES],
        min_dist_cost_from_sym: &[f32; NUM_DISTANCE_CODES],
        extent_cache: &mut DistExtentCache,
        mut emit: F,
    ) {
        if pos == 0
            || max_len < 2
            || initial_best_len >= GOOD_ENOUGH_MATCH_LEN
            || initial_best_len == max_len
        {
            return;
        }
        debug_assert!(self.inserted_up_to <= pos);

        let max_2d_dist = (7 * xsize + 8).min(self.max_window);
        let window_limit = self.max_window.min(pos);
        if window_limit == 0 {
            return;
        }

        let mut best_far_len = initial_far_len.max(1);
        let mut best_far_dc = initial_far_dc;
        let mut best_overall_len = initial_best_len;

        let p0 = argb[pos];
        let p1 = argb[pos + 1];
        let h = hash_pair(p0, p1);
        let mut cur = self.head[h];
        let mut steps = 0usize;
        let mut chain_budget = max_chain;
        let ring_mask = self.ring_mask;

        while cur != HASH_SENTINEL && steps < chain_budget {
            let cand = cur as usize;
            if cand >= pos {
                break;
            }
            let dist = pos - cand;
            if dist > window_limit {
                break;
            }
            if dist > 131_072 && steps >= 8 {
                break;
            }
            if dist > 32_768 && steps >= 16 {
                break;
            }
            steps += 1;
            cur = self.prev[cand & ring_mask];

            if argb[cand] != p0 || argb[cand + 1] != p1 {
                continue;
            }

            if dist > max_2d_dist {
                let pc = (dist as u32) + 120;
                let (sym, _, _) = super::cost::prefix_encode(pc);
                let sym_idx = usize::from(sym);
                let dc = dist_sym_cost[sym_idx];

                if dc >= best_far_dc {
                    if best_far_len >= max_len {
                        if min_dist_cost_from_sym[sym_idx] >= best_far_dc {
                            break;
                        }
                        continue;
                    }
                    if argb[cand + best_far_len] != argb[pos + best_far_len] {
                        continue;
                    }
                    let len = extent_cache.match_len_from_2(argb, cand, pos, max_len);
                    if len > best_far_len {
                        best_far_len = len;
                        best_far_dc = dc;
                        if len > best_overall_len {
                            best_overall_len = len;
                        }
                        emit(len, dist);
                        if (len >= GOOD_ENOUGH_MATCH_LEN || len == max_len)
                            && min_dist_cost_from_sym[sym_idx] >= best_far_dc
                        {
                            break;
                        }
                        if best_overall_len >= 24 {
                            chain_budget = chain_budget.min((max_chain / 2).max(8));
                        }
                    }
                } else {
                    let len = extent_cache.match_len_from_2(argb, cand, pos, max_len);
                    if len >= best_far_len {
                        best_far_len = len;
                        best_far_dc = dc;
                    }
                    if len > best_overall_len {
                        best_overall_len = len;
                    }
                    emit(len, dist);
                    if (len >= GOOD_ENOUGH_MATCH_LEN || len == max_len)
                        && min_dist_cost_from_sym[sym_idx] >= best_far_dc
                    {
                        break;
                    }
                }
            } else {
                let len = extent_cache.match_len_from_2(argb, cand, pos, max_len);
                if len > best_overall_len {
                    best_overall_len = len;
                }
                emit(len, dist);
                if len >= GOOD_ENOUGH_MATCH_LEN || len == max_len {
                    break;
                }
                if best_overall_len >= 24 {
                    chain_budget = chain_budget.min((max_chain / 2).max(8));
                }
            }
        }
    }
}

/// Small 4-entry ring cache of `(dist, verified_end)` extents for recurring non-direct DP matches
/// so periodic offsets (e.g. period 4) run in O(N) amortized time instead of rescanning 4096 pixels.
#[derive(Default)]
pub(crate) struct DistExtentCache {
    slots: [(usize, usize); 4],
    next_evict: usize,
}

impl DistExtentCache {
    #[inline]
    fn match_len_from_2(&mut self, argb: &[u32], cand: usize, pos: usize, max_len: usize) -> usize {
        let dist = pos - cand;
        for (slot_dist, verified_end) in &mut self.slots {
            if *slot_dist == dist {
                if *verified_end > pos {
                    let known = (*verified_end - pos).min(max_len);
                    if known < max_len && *verified_end == pos + known {
                        let extra =
                            match_len(argb, *verified_end - dist, *verified_end, max_len - known);
                        let len = known + extra;
                        *verified_end = pos + len;
                        return len;
                    }
                    return known;
                }
                let len = 2 + match_len(argb, cand + 2, pos + 2, max_len - 2);
                *verified_end = pos + len;
                return len;
            }
        }
        let len = 2 + match_len(argb, cand + 2, pos + 2, max_len - 2);
        if len >= 16 {
            self.slots[self.next_evict] = (dist, pos + len);
            self.next_evict = (self.next_evict + 1) & 3;
        }
        len
    }
}

/// Computes common prefix length between `argb[a..]` and `argb[b..]`, capped at `max_len`.
#[inline]
pub(crate) fn common_match_len(argb: &[u32], a: usize, b: usize, max_len: usize) -> usize {
    match_len(argb, a, b, max_len)
}

#[inline]
const fn hash_pair(p0: u32, p1: u32) -> usize {
    let h = p0
        .wrapping_mul(0x9e37_79b1)
        .wrapping_add(p1.wrapping_mul(0x85eb_ca77));
    ((h ^ (h >> 16)) >> (32 - HASH_BITS)) as usize
}

#[inline]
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

#[inline]
const fn plane_code_dist_bits(plane_code: u32) -> i32 {
    if plane_code <= 4 {
        0
    } else {
        (plane_code - 1).ilog2() as i32
    }
}

#[inline]
const fn match_score(len: usize, plane_code: u32) -> i32 {
    (len as i32) * 8 - plane_code_dist_bits(plane_code)
}

#[inline]
const fn min_worthwhile_len(plane_code: u32) -> usize {
    if plane_code <= 256 {
        2
    } else if plane_code <= 16_384 {
        3
    } else {
        4
    }
}

#[inline]
const fn is_match_worthwhile(len: usize, plane_code: u32, box_only: bool) -> bool {
    match len {
        0 => false,
        1 => box_only && plane_code <= 16,
        _ => len >= min_worthwhile_len(plane_code),
    }
}

/// Pure horizontal RLE backward-reference matcher (`dist = 1` only), writing into `out`.
#[cfg(test)]
pub(crate) fn find_rle_refs_into(argb: &[u32], out: &mut BackwardRefs) {
    out.clear();
    let Ok(()) = TokenSource::Rle.for_each_token::<std::convert::Infallible, _>(argb, |tok| {
        out.tokens.push(tok);
        Ok(())
    });
}

/// Streaming hash-chain LZ77 matcher with distance-aware lazy matching, writing into `out`.
///
/// Reuses `chain` by resetting it at entry. Aborts early and returns `false` (clearing `out`) if
/// token count would exceed `max_tokens`, bounding peak memory on pathological inputs.
pub(crate) fn find_lz77_refs_into(
    argb: &[u32],
    xsize: usize,
    chain: &mut SlidingHashChain,
    max_chain: usize,
    max_tokens: usize,
    out: &mut BackwardRefs,
) -> bool {
    out.clear();
    chain.reset();

    let n = argb.len();
    let mut pos = 0usize;
    let mut pending: Option<(u16, u32)> = None;

    while pos < n {
        let current = match pending.take() {
            Some(m) => Some(m),
            None => {
                chain.advance_to(argb, pos);
                chain.find_best_match(argb, pos, xsize, max_chain)
            }
        };

        if let Some((len0, dist0)) = current {
            let len0_usize = usize::from(len0);
            if (2..LAZY_MAX_LEN).contains(&len0_usize) && pos + 1 < n {
                chain.advance_to(argb, pos + 1);
                if let Some((len1, dist1)) = chain.find_best_match(argb, pos + 1, xsize, max_chain)
                {
                    let pc0 = distance_to_plane_code(xsize, dist0 as usize);
                    let pc1 = distance_to_plane_code(xsize, dist1 as usize);
                    if match_score(usize::from(len1), pc1)
                        > match_score(len0_usize, pc0) + LAZY_SCORE_MARGIN
                    {
                        if !out.try_push_literal(max_tokens) {
                            return false;
                        }
                        pos += 1;
                        pending = Some((len1, dist1));
                        continue;
                    }
                }
            }

            if !out.try_push_copy(len0, dist0, max_tokens) {
                return false;
            }
            pos += len0_usize;
        } else {
            if !out.try_push_literal(max_tokens) {
                return false;
            }
            pos += 1;
        }
    }

    true
}

/// Evaluates the highest-scoring Box local-2D match (`plane_code <= 32`) at `pos` without a hash
/// chain, using O(N) amortized `direct_end` tracking on immediate neighbors and a direct scan of
/// the disjoint `<= 28` remaining 2D offsets.
#[inline]
fn find_best_box_match(
    argb: &[u32],
    pos: usize,
    dists: &BoxNeighborDists,
    direct_end: &mut [usize; 4],
) -> Option<(u16, u32)> {
    let n = argb.len();
    if pos == 0 || pos >= n {
        return None;
    }
    let max_len = (n - pos).min(MAX_MATCH_LENGTH);
    let p0 = argb[pos];

    let mut best_len = 0usize;
    let mut best_dist = 0usize;
    let mut best_score = i32::MIN;

    // 1. Direct neighbors with O(N) amortized match extents.
    for slot in 0..dists.direct_len {
        let d = dists.direct[slot];
        if d > pos {
            continue;
        }
        let limit_end = (pos + MAX_MATCH_LENGTH).min(n);
        let end = if direct_end[slot] > pos {
            let cur = direct_end[slot];
            if cur < limit_end {
                cur + match_len(argb, cur - d, cur, limit_end - cur)
            } else {
                cur
            }
        } else if argb[pos - d] == p0 {
            pos + match_len(argb, pos - d, pos, limit_end - pos)
        } else {
            pos
        };
        direct_end[slot] = end;

        let len = (end - pos).min(max_len);
        if len == 0 {
            continue;
        }
        let pc = dists.direct_pc[slot];
        if !is_match_worthwhile(len, pc, true) {
            continue;
        }
        let score = match_score(len, pc);
        if score > best_score {
            best_score = score;
            best_len = len;
            best_dist = d;
        }
    }

    if best_len >= GOOD_ENOUGH_MATCH_LEN || best_len == max_len {
        return Some((best_len as u16, best_dist as u32));
    }

    // 2. Remaining disjoint 2D offsets in `DISTANCE_MAP[..32]`.
    let has_p1 = max_len >= 2;
    let p1 = if has_p1 { argb[pos + 1] } else { 0 };
    let mut best_single: Option<(usize, i32)> = None;

    for i in 0..dists.box_only_len {
        let d = dists.box_only[i];
        if d > pos {
            continue;
        }
        let cand = pos - d;
        if argb[cand] != p0 {
            continue;
        }
        let pc = dists.box_only_pc[i];
        if has_p1 && argb[cand + 1] == p1 {
            let len = 2 + match_len(argb, cand + 2, pos + 2, max_len - 2);
            let score = match_score(len, pc);
            if score > best_score {
                best_score = score;
                best_len = len;
                best_dist = d;
                if best_len >= GOOD_ENOUGH_MATCH_LEN || best_len == max_len {
                    return Some((best_len as u16, best_dist as u32));
                }
            }
        } else if best_len == 0 && i < dists.box_single_len && best_single.is_none() {
            best_single = Some((d, match_score(1, pc)));
        }
    }

    if best_len > 0 {
        Some((best_len as u16, best_dist as u32))
    } else {
        best_single.map(|(d, _)| (1, d as u32))
    }
}

/// Zero-hash-chain Box local-2D backward-reference matcher (`plane_code <= 32`) with lazy lookahead.
///
/// Scans all `<= 32` local 2D offsets directly without allocating or rebuilding `SlidingHashChain`,
/// collapsing the distance alphabet to `<= 10` prefix codes for UI/graphics/sprite streams.
pub(crate) fn find_box_lz77_refs_into(
    argb: &[u32],
    xsize: usize,
    max_tokens: usize,
    out: &mut BackwardRefs,
) -> bool {
    out.clear();
    let dists = BoxNeighborDists::for_width(xsize);
    let mut direct_end = [0usize; 4];

    let n = argb.len();
    let mut pos = 0usize;
    let mut pending: Option<(u16, u32)> = None;

    while pos < n {
        let current = match pending.take() {
            Some(m) => Some(m),
            None => find_best_box_match(argb, pos, &dists, &mut direct_end),
        };

        if let Some((len0, dist0)) = current {
            let len0_usize = usize::from(len0);
            if (2..LAZY_MAX_LEN).contains(&len0_usize) && pos + 1 < n {
                if let Some((len1, dist1)) =
                    find_best_box_match(argb, pos + 1, &dists, &mut direct_end)
                {
                    let pc0 = distance_to_plane_code(xsize, dist0 as usize);
                    let pc1 = distance_to_plane_code(xsize, dist1 as usize);
                    if match_score(usize::from(len1), pc1)
                        > match_score(len0_usize, pc0) + LAZY_SCORE_MARGIN
                    {
                        if !out.try_push_literal(max_tokens) {
                            return false;
                        }
                        pos += 1;
                        pending = Some((len1, dist1));
                        continue;
                    }
                }
            }

            if !out.try_push_copy(len0, dist0, max_tokens) {
                return false;
            }
            pos += len0_usize;
        } else {
            if !out.try_push_literal(max_tokens) {
                return false;
            }
            pos += 1;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lossless::encoder::cost::prefix_encode;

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

    pub(crate) fn decode_refs_raw(argb: &[u32], refs: &BackwardRefs) -> Vec<u32> {
        let mut out = Vec::with_capacity(argb.len());
        for &tok in &refs.tokens {
            match tok {
                RefToken::Literals(count) => {
                    let start = out.len();
                    out.extend_from_slice(&argb[start..start + count as usize]);
                }
                RefToken::Copy { len, dist } => {
                    let dist = dist as usize;
                    assert!(dist >= 1 && dist <= out.len());
                    for _ in 0..len {
                        let p = out[out.len() - dist];
                        out.push(p);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn distance_to_plane_code_matches_brute_force_and_inverts_exactly() {
        for xsize in 1..=32usize {
            for dist in 1..=512usize {
                let pc = distance_to_plane_code(xsize, dist);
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
            }
        }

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
                let pc = distance_to_plane_code(xsize, dist);
                assert_eq!(plane_code_to_distance_ref(xsize, pc), dist);
                let (dist_sym, _, _) = prefix_encode(pc);
                assert!(usize::from(dist_sym) < NUM_DISTANCE_CODES);
            }
        }
    }

    #[test]
    fn max_window_distance_produces_valid_distance_symbol_39() {
        let pc = distance_to_plane_code(1024, MAX_WINDOW_SIZE);
        assert_eq!(pc, 1 << 20);
        let (sym, extra_bits, extra_val) = prefix_encode(pc);
        assert_eq!(sym, 39);
        assert_eq!(extra_bits, 18);
        assert_eq!(extra_val, (1 << 18) - 1);
    }

    #[test]
    fn sliding_hash_chain_handles_ring_wraparound_and_constant_runs() {
        // Test ring-buffer wrap-around with a small 256-entry window on a 2500-pixel stream
        // containing repeated motifs both inside and outside the sliding window.
        let mut argb = Vec::with_capacity(2500);
        let mut state = 0x1234_5678_9abc_def0u64;
        for i in 0..2500usize {
            if (i % 100) < 12 {
                argb.push(pack_argb(255, (i % 12) as u8 * 20, 40, 80));
            } else {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                argb.push(state as u32 | 0xff00_0000);
            }
        }

        let mut chain = SlidingHashChain::with_window_bits(argb.len(), 8);
        assert_eq!(chain.prev.len(), 256);
        let mut refs = BackwardRefs::default();
        assert!(find_lz77_refs_into(
            &argb,
            32,
            &mut chain,
            STANDARD_MAX_CHAIN,
            MAX_SPECULATIVE_TOKENS,
            &mut refs,
        ));
        assert_eq!(decode_refs_raw(&argb, &refs), argb);

        // Validate every copy strictly obeys the wrapped window AND >= 1 post-wrap copy fired.
        let mut pos = 0usize;
        let mut post_wrap_copies = 0usize;
        for &tok in &refs.tokens {
            match tok {
                RefToken::Literals(c) => pos += c as usize,
                RefToken::Copy { len, dist } => {
                    assert!(dist as usize <= chain.max_window);
                    if pos >= 256 {
                        post_wrap_copies += 1;
                    }
                    pos += usize::from(len);
                }
            }
        }
        assert!(
            post_wrap_copies >= 1,
            "expected post-wrap copies across 2500-pixel ring buffer"
        );

        // Verify zero-hash-chain Box matcher reconstructs identically and obeys plane_code <= 32.
        let mut box_refs = BackwardRefs::default();
        assert!(find_box_lz77_refs_into(
            &argb,
            32,
            MAX_SPECULATIVE_TOKENS,
            &mut box_refs
        ));
        assert_eq!(decode_refs_raw(&argb, &box_refs), argb);
        for &tok in &box_refs.tokens {
            if let RefToken::Copy { dist, .. } = tok {
                assert!(distance_to_plane_code(32, dist as usize) <= BOX_MAX_PLANE_CODE);
            }
        }

        // Verify early budget abort returns `false` and clears `out` cleanly.
        assert!(!find_lz77_refs_into(
            &argb,
            32,
            &mut chain,
            STANDARD_MAX_CHAIN,
            4,
            &mut refs,
        ));
        assert!(refs.tokens.is_empty());
        assert!(!find_box_lz77_refs_into(&argb, 32, 4, &mut box_refs));
        assert!(box_refs.tokens.is_empty());

        // Also test constant-run anchor preservation on > 5000 identical pixels.
        let mut run_argb = vec![0xffaa_bbcc; 5000];
        run_argb.extend_from_slice(&[0xff11_2233, 0xff44_5566, 0xff77_8899]);
        run_argb.extend_from_slice(&[0xff00_0001; 10]);
        run_argb.extend_from_slice(&[
            0xffaa_bbcc,
            0xffaa_bbcc,
            0xff11_2233,
            0xff44_5566,
            0xff77_8899,
        ]);

        let mut run_chain = SlidingHashChain::new(run_argb.len());
        let query_pos = 5000 + 3 + 10;
        run_chain.advance_to(&run_argb, query_pos);
        let m = run_chain.find_best_match(&run_argb, query_pos, 64, STANDARD_MAX_CHAIN);
        assert_eq!(m, Some((5, (query_pos - 4998) as u32)));
    }
}
