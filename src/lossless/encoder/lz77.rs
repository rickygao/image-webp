//! VP8L LZ77 backward-reference matchers, 2D distance mapping, and sliding hash chain.

use crate::lossless::DISTANCE_MAP;

/// Maximum linear pixel distance representable by VP8L's 40-symbol distance alphabet
/// (`plane_code = dist + 120 <= 2^20`).
pub(crate) const MAX_WINDOW_SIZE: usize = (1 << 20) - 120;

pub(crate) const MAX_MATCH_LENGTH: usize = 4096;
pub(crate) const NUM_DISTANCE_CODES: usize = 40;
pub(crate) const NUM_GREEN_AND_LENGTH_CODES: usize = 256 + 24;
pub(crate) const DEFAULT_WINDOW_BITS: u32 = 20;

const MIN_HASH_BITS: u32 = 8;
const MAX_HASH_BITS: u32 = 16;
const HASH_SENTINEL: u32 = u32::MAX;

#[cfg(test)]
pub(crate) const STANDARD_MAX_CHAIN: usize = 32;

const GOOD_ENOUGH_MATCH_LEN: usize = 128;
const LAZY_MAX_LEN: usize = 32;
const LAZY_SCORE_MARGIN: i32 = 8;

pub(crate) const BOX_SINGLE_PIXEL_NEIGHBORS: usize = 16;
pub(crate) const BOX_MAX_PLANE_CODE: u32 = 32;
pub(crate) const MAX_SPECULATIVE_TOKENS: usize = 33_554_432;

/// Disjoint 2D neighborhood distances for a stream `width`:
/// `direct` holds distinct entries from `[1, width, width - 1, width + 1]`; `box_only` holds the
/// remaining distinct positive offsets from `DISTANCE_MAP[..32]` in ascending `plane_code` order.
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
    pub(crate) fn for_width(width: usize) -> Self {
        let mut direct = [0usize; 4];
        let mut direct_pc = [0u32; 4];
        let mut direct_len = 0usize;

        let mut push_direct = |d: usize| {
            if d >= 1 && !direct[..direct_len].contains(&d) {
                direct[direct_len] = d;
                direct_pc[direct_len] = distance_to_plane_code(width, d);
                direct_len += 1;
            }
        };
        push_direct(1);
        if width > 1 {
            push_direct(width);
            if width > 2 {
                push_direct(width - 1);
            }
            push_direct(width + 1);
        }

        let mut box_only = [0usize; BOX_MAX_PLANE_CODE as usize];
        let mut box_only_pc = [0u32; BOX_MAX_PLANE_CODE as usize];
        let mut box_only_len = 0usize;
        let mut box_single_len = 0usize;
        let width_i = width as i32;

        for (i, &(xi, yi)) in DISTANCE_MAP
            .iter()
            .take(BOX_MAX_PLANE_CODE as usize)
            .enumerate()
        {
            let d_i = i32::from(xi) + i32::from(yi) * width_i;
            if d_i < 1 {
                continue;
            }
            let d = d_i as usize;
            if direct[..direct_len].contains(&d) || box_only[..box_only_len].contains(&d) {
                continue;
            }
            box_only[box_only_len] = d;
            box_only_pc[box_only_len] = distance_to_plane_code(width, d);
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

    pub(crate) fn direct_slice(&self) -> &[usize] {
        &self.direct[..self.direct_len]
    }

    pub(crate) fn box_only_slice(&self) -> &[usize] {
        &self.box_only[..self.box_only_len]
    }

    pub(crate) fn box_single_slice(&self) -> &[usize] {
        &self.box_only[..self.box_single_len]
    }
}

pub(crate) const fn pack_argb(a: u8, r: u8, g: u8, b: u8) -> u32 {
    ((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

pub(crate) const fn argb_alpha(argb: u32) -> u8 {
    (argb >> 24) as u8
}

pub(crate) const fn argb_red(argb: u32) -> u8 {
    (argb >> 16) as u8
}

pub(crate) const fn argb_green(argb: u32) -> u8 {
    (argb >> 8) as u8
}

pub(crate) const fn argb_blue(argb: u32) -> u8 {
    argb as u8
}

// Inverse table for RFC 9649 `DISTANCE_MAP` (`yi in 0..=7`, `xi in -7..=8`).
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

/// Maps a linear backward distance `dist` (`1..=MAX_WINDOW_SIZE`) to its minimal RFC 9649
/// 2D plane code (`1..=120` when present in `DISTANCE_MAP`, otherwise `dist + 120`).
pub(crate) fn distance_to_plane_code(width: usize, dist: usize) -> u32 {
    debug_assert!((1..=MAX_WINDOW_SIZE).contains(&dist));
    debug_assert!(width >= 1);

    if dist > 7 * width + 8 {
        return (dist as u32) + 120;
    }

    // For `width >= 16`, positive `xi in 0..=8` and negative `xi in -7..=-1` cannot alias.
    if width >= 16 {
        let yoffset = dist / width;
        let xoffset = dist - yoffset * width;
        if xoffset <= 8 {
            let code = INV_DISTANCE_MAP[yoffset][xoffset + 7];
            debug_assert!(code != 0);
            return u32::from(code);
        }
        if yoffset < 7 && width - xoffset <= 7 {
            let x_idx = 7 - (width - xoffset);
            let code = INV_DISTANCE_MAP[yoffset + 1][x_idx];
            debug_assert!(code != 0);
            return u32::from(code);
        }
        return (dist as u32) + 120;
    }

    // Narrow images (`width <= 15`) can alias multiple `(xi, yi)` entries to the same distance;
    // scanning in ascending order selects the minimal `plane_code`.
    let width_i = width as i32;
    let dist_i = dist as i32;
    for (i, &(xi, yi)) in DISTANCE_MAP.iter().enumerate() {
        let mapped = (i32::from(xi) + i32::from(yi) * width_i).max(1);
        if mapped == dist_i {
            return (i + 1) as u32;
        }
    }

    (dist as u32) + 120
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum RefToken {
    Literals(u32),
    Copy { len: u16, dist: u32 },
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct BackwardRefs {
    pub(crate) tokens: Vec<RefToken>,
}

impl BackwardRefs {
    pub(crate) fn clear(&mut self) {
        self.tokens.clear();
    }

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

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum TokenSource {
    Uniform,
    Rle,
    Explicit(BackwardRefs),
}

struct RleIter<'a> {
    argb: &'a [u32],
    pos: usize,
}

impl<'a> RleIter<'a> {
    fn new(argb: &'a [u32]) -> Self {
        Self { argb, pos: 0 }
    }
}

impl Iterator for RleIter<'_> {
    type Item = RefToken;

    fn next(&mut self) -> Option<RefToken> {
        let n = self.argb.len();
        if self.pos >= n {
            return None;
        }
        if self.pos >= 1 && self.argb[self.pos] == self.argb[self.pos - 1] {
            let max_len = (n - self.pos).min(MAX_MATCH_LENGTH);
            let len = match_len(self.argb, self.pos - 1, self.pos, max_len);
            self.pos += len;
            Some(RefToken::Copy {
                len: len as u16,
                dist: 1,
            })
        } else {
            let lit_start = self.pos;
            self.pos += 1;
            while self.pos < n && self.argb[self.pos] != self.argb[self.pos - 1] {
                self.pos += 1;
            }
            Some(RefToken::Literals((self.pos - lit_start) as u32))
        }
    }
}

impl TokenSource {
    pub(crate) fn for_each_token(&self, argb: &[u32], mut f: impl FnMut(RefToken)) {
        match self {
            Self::Uniform => {
                if !argb.is_empty() {
                    f(RefToken::Literals(argb.len() as u32));
                }
            }
            Self::Rle => {
                for tok in RleIter::new(argb) {
                    f(tok);
                }
            }
            Self::Explicit(refs) => {
                for &tok in &refs.tokens {
                    f(tok);
                }
            }
        }
    }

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
            Self::Rle => RleIter::new(argb).eq(other.tokens.iter().copied()),
        }
    }
}

/// RFC 9649 1-pixel copies with `plane_code <= 4` carry 0 extra distance bits and stay copies
/// even when the pixel is in the color cache; wider 1-pixel copies yield to color-cache hits.
pub(crate) const fn is_cacheable_single_copy(plane_code: u32) -> bool {
    plane_code > 4
}

/// Window-bounded 2-pixel multiplicative hash chain (`prev` capped at `1 << 20` entries).
pub(crate) struct SlidingHashChain {
    head: Vec<u32>,
    prev: Vec<u32>,
    hash_shift: u32,
    ring_mask: usize,
    max_window: usize,
    inserted_up_to: usize,
}

#[derive(Copy, Clone)]
pub(crate) struct DpChainQuery<'a> {
    pub(crate) pos: usize,
    pub(crate) max_len: usize,
    pub(crate) width: usize,
    pub(crate) max_chain: usize,
    pub(crate) direct_dists: &'a [usize],
    pub(crate) best_len: usize,
    pub(crate) min_dc_len: usize,
    pub(crate) min_dc: f32,
    pub(crate) far_len: usize,
    pub(crate) far_dist_cost: f32,
    pub(crate) plane_code_2d_cost: &'a [f32; 121],
    pub(crate) dist_sym_cost: &'a [f32; NUM_DISTANCE_CODES],
    pub(crate) min_dist_cost_from_sym: &'a [f32; NUM_DISTANCE_CODES],
}

impl SlidingHashChain {
    pub(crate) fn new(argb_len: usize) -> Self {
        Self::with_window_bits(argb_len, DEFAULT_WINDOW_BITS)
    }

    pub(crate) fn with_window_bits(argb_len: usize, window_bits: u32) -> Self {
        assert!((4..=DEFAULT_WINDOW_BITS).contains(&window_bits));
        let cap = 1usize << window_bits;
        let ring_len = argb_len.max(2).next_power_of_two().min(cap);
        let max_window = if ring_len >= argb_len {
            MAX_WINDOW_SIZE
        } else {
            // Leave slack slots beyond `max_window` so 1-pixel lazy lookahead cannot overwrite a
            // live in-window `prev` entry.
            MAX_WINDOW_SIZE.min(ring_len - 4)
        };
        let hash_bits = if argb_len <= 1 {
            MIN_HASH_BITS
        } else {
            (argb_len.next_power_of_two().ilog2() + 1).clamp(MIN_HASH_BITS, MAX_HASH_BITS)
        };
        Self {
            head: vec![HASH_SENTINEL; 1usize << hash_bits],
            prev: vec![HASH_SENTINEL; ring_len],
            hash_shift: 32 - hash_bits,
            ring_mask: ring_len - 1,
            max_window,
            inserted_up_to: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        if self.inserted_up_to > 0 {
            self.head.fill(HASH_SENTINEL);
            self.inserted_up_to = 0;
        }
    }

    pub(crate) fn advance_to(&mut self, argb: &[u32], limit: usize) {
        let n = argb.len();
        let target = limit.min(n.saturating_sub(1));
        let ring_mask = self.ring_mask;
        let hash_shift = self.hash_shift;

        while self.inserted_up_to < target {
            let i = self.inserted_up_to;
            self.inserted_up_to = i + 1;

            let p0 = argb[i];
            let p1 = argb[i + 1];
            // Skip strictly interior positions of constant runs while keeping run start/end anchors.
            if i >= 1 && p0 == p1 && p0 == argb[i - 1] && i + 2 < n && p0 == argb[i + 2] {
                continue;
            }
            let h = hash_pair(p0, p1, hash_shift);
            self.prev[i & ring_mask] = self.head[h];
            self.head[h] = i as u32;
        }
    }

    /// Finds the highest-scoring backward match at `pos` (`self.inserted_up_to` must be `== pos`).
    pub(crate) fn find_best_match(
        &self,
        argb: &[u32],
        pos: usize,
        width: usize,
        max_chain: usize,
    ) -> Option<(u16, u32)> {
        let n = argb.len();
        if pos == 0 || pos >= n {
            return None;
        }
        debug_assert!(self.inserted_up_to <= pos);

        let max_len = (n - pos).min(MAX_MATCH_LENGTH);
        let max_2d_dist = (7 * width + 8).min(self.max_window);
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
            let pc = distance_to_plane_code(width, dist);
            if len < min_worthwhile_len(pc) {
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
        if width > 1 {
            consider_direct(width);
            if width > 2 {
                consider_direct(width - 1);
            }
            consider_direct(width + 1);
        }

        if best_len >= GOOD_ENOUGH_MATCH_LEN || best_len == max_len {
            return Some((best_len as u16, best_dist as u32));
        }

        // 2. Walk the 2-pixel hash chain for matches of length >= 2.
        if max_len >= 2 {
            let p0 = argb[pos];
            let p1 = argb[pos + 1];
            let h = hash_pair(p0, p1, self.hash_shift);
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

                let pc = distance_to_plane_code(width, dist);

                // Minimum length required both to be worthwhile and to beat `best_score`.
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

    /// Enumerates hash-chain `(match_len, dist, dist_cost)` candidates at `query.pos` for
    /// TraceBack Optimal DP (`self.inserted_up_to <= query.pos`), skipping `direct_dists` and
    /// applying Pareto-exact endpoint rejection for both near and far matches.
    pub(crate) fn for_each_dp_chain_match<F: FnMut(usize, usize, f32)>(
        &self,
        argb: &[u32],
        query: DpChainQuery<'_>,
        extent_cache: &mut DistExtentCache,
        mut emit: F,
    ) {
        let DpChainQuery {
            pos,
            max_len,
            width,
            max_chain,
            direct_dists,
            best_len,
            mut min_dc_len,
            mut min_dc,
            far_len,
            far_dist_cost,
            plane_code_2d_cost,
            dist_sym_cost,
            min_dist_cost_from_sym,
        } = query;

        if pos == 0
            || max_len < 2
            || best_len >= GOOD_ENOUGH_MATCH_LEN
            || (min_dc_len == max_len && min_dc <= min_dist_cost_from_sym[0])
        {
            return;
        }
        debug_assert!(self.inserted_up_to <= pos);

        let max_2d_dist = (7 * width + 8).min(self.max_window);
        let window_limit = self.max_window.min(pos);
        if window_limit == 0 {
            return;
        }

        let mut best_far_len = far_len.max(1);
        let mut best_far_dc = far_dist_cost;
        let mut best_near_len = min_dc_len;
        let mut best_near_dc = min_dc;
        let mut best_overall_len = best_len;

        let p0 = argb[pos];
        let p1 = argb[pos + 1];
        let h = hash_pair(p0, p1, self.hash_shift);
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

            if direct_dists.contains(&dist) || argb[cand] != p0 || argb[cand + 1] != p1 {
                continue;
            }

            if dist > max_2d_dist {
                let pc = (dist as u32) + 120;
                let (sym, _, _) = super::cost::prefix_encode(pc);
                let sym_idx = usize::from(sym);
                let dc = dist_sym_cost[sym_idx];
                let dominated_by_far = dc >= best_far_dc;

                let mut dom_len = 0usize;
                if dominated_by_far {
                    dom_len = dom_len.max(best_far_len);
                }
                if dc >= min_dc {
                    dom_len = dom_len.max(min_dc_len);
                }
                if dom_len >= max_len {
                    if dominated_by_far && min_dist_cost_from_sym[sym_idx] >= best_far_dc {
                        break;
                    }
                    continue;
                }
                if dom_len >= 2 && argb[cand + dom_len] != argb[pos + dom_len] {
                    continue;
                }

                let len = extent_cache.match_len_from_2(argb, cand, pos, max_len);
                if len <= dom_len {
                    continue;
                }
                if len > best_far_len || (len == best_far_len && dc < best_far_dc) {
                    best_far_len = len;
                    best_far_dc = dc;
                }
                if dc < min_dc || (dc == min_dc && len > min_dc_len) {
                    min_dc = dc;
                    min_dc_len = len;
                }
                if len > best_overall_len {
                    best_overall_len = len;
                }
                emit(len, dist, dc);
                if (len >= GOOD_ENOUGH_MATCH_LEN || len == max_len)
                    && min_dist_cost_from_sym[sym_idx] >= best_far_dc
                {
                    break;
                }
                if dominated_by_far && best_overall_len >= 24 {
                    chain_budget = chain_budget.min((max_chain / 2).max(8));
                }
            } else {
                // Fast pre-division reject using the sound global minimum distance cost: when an
                // already-seen match achieves `min_dist_cost_from_sym[0]`, no candidate (2D or
                // linear gap inside `max_2d_dist`) can beat its distance cost.
                if min_dc <= min_dist_cost_from_sym[0] {
                    if min_dc_len >= max_len {
                        continue;
                    }
                    if min_dc_len >= 2 && argb[cand + min_dc_len] != argb[pos + min_dc_len] {
                        continue;
                    }
                }
                let pc = distance_to_plane_code(width, dist);
                let dc = if pc <= 120 {
                    plane_code_2d_cost[pc as usize]
                } else {
                    let (sym, _, _) = super::cost::prefix_encode(pc);
                    dist_sym_cost[usize::from(sym)]
                };

                let mut dom_len = 0usize;
                if dc >= min_dc {
                    dom_len = dom_len.max(min_dc_len);
                }
                if dc >= best_near_dc {
                    dom_len = dom_len.max(best_near_len);
                }
                if dom_len >= max_len {
                    continue;
                }
                if dom_len >= 2 && argb[cand + dom_len] != argb[pos + dom_len] {
                    continue;
                }

                let len = extent_cache.match_len_from_2(argb, cand, pos, max_len);
                if len <= dom_len {
                    continue;
                }
                if dc < min_dc || (dc == min_dc && len > min_dc_len) {
                    min_dc = dc;
                    min_dc_len = len;
                }
                if len > best_near_len || (len == best_near_len && dc < best_near_dc) {
                    best_near_len = len;
                    best_near_dc = dc;
                }
                if len > best_overall_len {
                    best_overall_len = len;
                }
                emit(len, dist, dc);
                if len >= GOOD_ENOUGH_MATCH_LEN
                    || (len == max_len && dc <= min_dist_cost_from_sym[0])
                {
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

pub(crate) fn extend_match_end(
    argb: &[u32],
    pos: usize,
    dist: usize,
    verified_end: &mut usize,
) -> usize {
    let limit_end = (pos + MAX_MATCH_LENGTH).min(argb.len());
    let end = if *verified_end > pos {
        let cur = *verified_end;
        if cur < limit_end {
            cur + match_len(argb, cur - dist, cur, limit_end - cur)
        } else {
            cur
        }
    } else if argb[pos - dist] == argb[pos] {
        pos + match_len(argb, pos - dist, pos, limit_end - pos)
    } else {
        pos
    };
    *verified_end = end;
    end - pos
}

/// Mixes two packed ARGB pixels so variation in any single channel (including high-byte alpha)
/// avalanches cleanly across all `32 - hash_shift` output bits.
const fn hash_pair(p0: u32, p1: u32, hash_shift: u32) -> usize {
    let mut h = p0.wrapping_mul(0x9e37_79b1) ^ p1.rotate_left(16).wrapping_mul(0x85eb_ca77);
    h ^= h >> 16;
    h = h.wrapping_mul(0x27d4_eb2d);
    (h >> hash_shift) as usize
}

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

const fn plane_code_dist_bits(plane_code: u32) -> i32 {
    if plane_code <= 4 {
        0
    } else {
        (plane_code - 1).ilog2() as i32
    }
}

const fn match_score(len: usize, plane_code: u32) -> i32 {
    (len as i32) * 8 - plane_code_dist_bits(plane_code)
}

const fn min_worthwhile_len(plane_code: u32) -> usize {
    if plane_code <= 256 {
        2
    } else if plane_code <= 16_384 {
        3
    } else {
        4
    }
}

#[cfg(test)]
pub(crate) fn find_rle_refs_into(argb: &[u32], out: &mut BackwardRefs) {
    out.clear();
    out.tokens.extend(RleIter::new(argb));
}

/// Lazy lookahead only probes `pos + 1` when `len0 >= 2`, so stateful matchers advancing their
/// tracking cursor to `pos + 1` stay valid because `pos` always advances to `>= pos + 1` next.
fn collect_lazy_refs<F>(
    argb: &[u32],
    width: usize,
    max_tokens: usize,
    out: &mut BackwardRefs,
    mut find_match: F,
) -> bool
where
    F: FnMut(usize) -> Option<(u16, u32)>,
{
    out.clear();
    let n = argb.len();
    let mut pos = 0usize;
    let mut pending: Option<(u16, u32)> = None;

    while pos < n {
        let current = match pending.take() {
            Some(m) => Some(m),
            None => find_match(pos),
        };

        if let Some((len0, dist0)) = current {
            let len0_usize = usize::from(len0);
            if (2..LAZY_MAX_LEN).contains(&len0_usize) && pos + 1 < n {
                if let Some((len1, dist1)) = find_match(pos + 1) {
                    let pc0 = distance_to_plane_code(width, dist0 as usize);
                    let pc1 = distance_to_plane_code(width, dist1 as usize);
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

pub(crate) fn find_lz77_refs_into(
    argb: &[u32],
    width: usize,
    chain: &mut SlidingHashChain,
    max_chain: usize,
    max_tokens: usize,
    out: &mut BackwardRefs,
) -> bool {
    chain.reset();
    collect_lazy_refs(argb, width, max_tokens, out, |pos| {
        chain.advance_to(argb, pos);
        chain.find_best_match(argb, pos, width, max_chain)
    })
}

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

    for slot in 0..dists.direct_len {
        let d = dists.direct[slot];
        if d > pos {
            continue;
        }
        let len = extend_match_end(argb, pos, d, &mut direct_end[slot]).min(max_len);
        if len == 0 {
            continue;
        }
        let pc = dists.direct_pc[slot];
        if len == 1 && pc > 16 {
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

    let has_p1 = max_len >= 2;
    let p1 = if has_p1 { argb[pos + 1] } else { 0 };
    let mut best_single: Option<usize> = None;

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
            best_single = Some(d);
        }
    }

    if best_len > 0 {
        Some((best_len as u16, best_dist as u32))
    } else {
        best_single.map(|d| (1, d as u32))
    }
}

pub(crate) fn find_box_lz77_refs_into(
    argb: &[u32],
    width: usize,
    max_tokens: usize,
    out: &mut BackwardRefs,
) -> bool {
    let dists = BoxNeighborDists::for_width(width);
    let mut direct_end = [0usize; 4];
    collect_lazy_refs(argb, width, max_tokens, out, |pos| {
        find_best_box_match(argb, pos, &dists, &mut direct_end)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lossless::encoder::cost::prefix_encode;

    fn plane_code_to_distance_ref(width: usize, plane_code: u32) -> usize {
        if plane_code > 120 {
            (plane_code - 120) as usize
        } else {
            let (xi, yi) = DISTANCE_MAP[(plane_code - 1) as usize];
            (i32::from(xi) + i32::from(yi) * (width as i32)).max(1) as usize
        }
    }

    fn brute_force_min_plane_code(width: usize, dist: usize) -> u32 {
        for pc in 1..=120u32 {
            if plane_code_to_distance_ref(width, pc) == dist {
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
        for width in 1..=32usize {
            for dist in 1..=512usize {
                let pc = distance_to_plane_code(width, dist);
                assert_eq!(
                    plane_code_to_distance_ref(width, pc),
                    dist,
                    "roundtrip mismatch for width={width}, dist={dist}, pc={pc}"
                );
                assert_eq!(
                    pc,
                    brute_force_min_plane_code(width, dist),
                    "non-minimal plane_code for width={width}, dist={dist}"
                );
            }
        }

        for &width in &[64usize, 256, 1024, 16384] {
            let boundary_dists = [
                1,
                2,
                7,
                8,
                9,
                width - 8,
                width - 7,
                width - 1,
                width,
                width + 1,
                width + 8,
                width + 9,
                7 * width - 7,
                7 * width,
                7 * width + 8,
                7 * width + 9,
                8 * width,
                65_536,
                MAX_WINDOW_SIZE - 1,
                MAX_WINDOW_SIZE,
            ];
            for dist in boundary_dists {
                if dist < 1 || dist > MAX_WINDOW_SIZE {
                    continue;
                }
                let pc = distance_to_plane_code(width, dist);
                assert_eq!(plane_code_to_distance_ref(width, pc), dist);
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

    #[test]
    fn hash_pair_disperses_single_channels_and_finds_periodic_alpha_only_matches() {
        // Every single-channel 2-pixel space (A-only, R-only, G-only, B-only) must disperse across
        // well over half of the 65,536 16-bit buckets (ideal 1 - 1/e ~= 41,426).
        for shift in [0u32, 8, 16, 24] {
            let mut seen = vec![false; 1 << 16];
            let mut distinct = 0usize;
            for a in 0..=255u32 {
                for b in 0..=255u32 {
                    let p0 = 0x0012_3456 & !(0xffu32 << shift) | (a << shift);
                    let p1 = 0x0012_3456 & !(0xffu32 << shift) | (b << shift);
                    let bucket = hash_pair(p0, p1, 16);
                    if !seen[bucket] {
                        seen[bucket] = true;
                        distinct += 1;
                    }
                }
            }
            assert!(
                distinct > 35_000,
                "single-channel shift={shift} collapsed to only {distinct}/65536 buckets"
            );
        }

        // Small streams allocate compact head tables; large streams scale up to 65,536 buckets.
        assert_eq!(SlidingHashChain::new(64).head.len(), 1 << MIN_HASH_BITS);
        assert_eq!(SlidingHashChain::new(65_536).head.len(), 1 << MAX_HASH_BITS);

        // Periodic constant-RGB, varying-alpha stream with period 64 (beyond direct 2D offsets).
        let period = 64usize;
        let width = 128usize;
        let argb: Vec<u32> = (0..1024usize)
            .map(|i| {
                let a = ((i % period).wrapping_mul(37).wrapping_add(11) & 0xff) as u8;
                pack_argb(a, 120, 120, 120)
            })
            .collect();
        let mut chain = SlidingHashChain::new(argb.len());
        let mut refs = BackwardRefs::default();
        assert!(find_lz77_refs_into(
            &argb,
            width,
            &mut chain,
            STANDARD_MAX_CHAIN,
            MAX_SPECULATIVE_TOKENS,
            &mut refs,
        ));
        assert_eq!(decode_refs_raw(&argb, &refs), argb);
        let copied_pixels: usize = refs
            .tokens
            .iter()
            .filter_map(|t| match *t {
                RefToken::Copy { len, dist } if dist == period as u32 => Some(usize::from(len)),
                _ => None,
            })
            .sum();
        assert!(
            copied_pixels >= 800,
            "expected periodic alpha-only LZ77 copies at dist={period}, got only {copied_pixels} px"
        );
    }
}
