//! RFC 9649 VP8L prefix-code construction, RLE serialization, and exact header sizing.

use std::io::{self, Write};

use super::bit_writer::BitWriter;
use super::cost::literal_bit_cost;
use crate::lossless::{CODE_LENGTH_CODES, CODE_LENGTH_CODE_ORDER};

/// Maximum prefix code length allowed for primary VP8L alphabets (RFC 9649 Section 3.5.2.2).
pub(crate) const MAX_HUFFMAN_BITS: u8 = 15;

/// Maximum prefix code length allowed for the 19-symbol code-length alphabet.
const MAX_CODE_LENGTH_BITS: u8 = 7;

/// Initial value of `prev_code_len` when decoding code-length RLE code 16 (RFC 9649 Section 3.5.2.2).
const DEFAULT_PREV_CODE_LEN: u8 = 8;

/// Writes a 1-symbol simple prefix code directly (`symbol < 256`) without allocating.
#[inline]
pub(crate) fn write_single_symbol_tree<W: Write>(
    w: &mut BitWriter<W>,
    symbol: u8,
) -> io::Result<()> {
    // Bit 0: simple = 1, Bit 1: num_symbols - 1 = 0
    w.write_bits(0b01, 2)?;
    if symbol <= 1 {
        w.write_bit(false)?;
        w.write_bits(u64::from(symbol), 1)?;
    } else {
        w.write_bit(true)?;
        w.write_bits(u64::from(symbol), 8)?;
    }
    Ok(())
}

/// A compiled VP8L prefix code ready for symbol encoding, exact sizing, and bitstream writing.
#[derive(Clone, Debug)]
pub(crate) struct HuffmanCode {
    table: CodeTable,
    encoding: TreeEncoding,
}

/// Lean symbol lookup representation avoiding heap allocations for trivial 0/1/2-symbol trees.
#[derive(Clone, Debug)]
enum CodeTable {
    /// No active symbols.
    Empty,
    /// Single active symbol: every coded occurrence consumes 0 bits.
    Single(u16),
    /// 2 active symbols (`zero < one`): `zero` -> `(0, 1)`, `one` -> `(1, 1)`.
    Two { zero: u16, one: u16 },
    /// 3 or more active symbols: canonical LSB-first lookup tables.
    Full { lengths: Vec<u8>, codes: Vec<u16> },
}

#[derive(Clone, Debug)]
enum TreeEncoding {
    /// Simple 1-symbol prefix code (`symbol < 256`).
    SimpleOne { symbol: u8 },
    /// Simple 2-symbol prefix code (`zero < one`, both `< 256`).
    SimpleTwo { zero: u8, one: u8 },
    /// Normal prefix code with precomputed minimum-bit RLE plan.
    Normal(NormalTreePlan),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct RleConfig {
    rle17: bool,
    rle18: bool,
    rle16: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct ClToken {
    symbol: u8,
    extra_bits: u8,
    extra_value: u8,
}

impl ClToken {
    #[inline]
    const fn literal(len: u8) -> Self {
        Self {
            symbol: len,
            extra_bits: 0,
            extra_value: 0,
        }
    }

    #[inline]
    const fn repeat_prev(count: usize) -> Self {
        debug_assert!(count >= 3 && count <= 6);
        Self {
            symbol: 16,
            extra_bits: 2,
            extra_value: (count - 3) as u8,
        }
    }

    #[inline]
    const fn repeat_zero_short(count: usize) -> Self {
        debug_assert!(count >= 3 && count <= 10);
        Self {
            symbol: 17,
            extra_bits: 3,
            extra_value: (count - 3) as u8,
        }
    }

    #[inline]
    const fn repeat_zero_long(count: usize) -> Self {
        debug_assert!(count >= 11 && count <= 138);
        Self {
            symbol: 18,
            extra_bits: 7,
            extra_value: (count - 11) as u8,
        }
    }
}

#[derive(Clone, Debug)]
struct NormalTreePlan {
    num_code_lengths: usize,
    wire_cl_lengths: [u8; CODE_LENGTH_CODES],
    cl_lengths: [u8; CODE_LENGTH_CODES],
    cl_codes: [u16; CODE_LENGTH_CODES],
    use_length: bool,
    length_bits_code: u8,
    tokens: Vec<ClToken>,
    header_bits: u64,
}

/// Length-only VP8L prefix-code representation for fast provisional tile scoring in Meta-Huffman
/// (computes Package-Merge code lengths only, skipping canonical codes and RLE header planning).
#[derive(Clone, Debug)]
pub(crate) struct ProvisionalHuffmanLengths {
    table: ProvisionalTable,
}

#[derive(Clone, Debug)]
enum ProvisionalTable {
    Empty,
    Single(u16),
    Two { zero: u16, one: u16 },
    Full(Vec<u8>),
}

impl ProvisionalHuffmanLengths {
    /// Builds optimal length-limited Huffman bit lengths (`<= 15`) without canonical codes or
    /// serialized header planning.
    pub(crate) fn build(frequencies: &[u32]) -> Self {
        assert!(!frequencies.is_empty());
        assert!(frequencies.len() <= usize::from(u16::MAX));

        let (active_count, first_sym, second_sym) = scan_active_symbols(frequencies);
        let table = match active_count {
            0 => ProvisionalTable::Empty,
            1 => ProvisionalTable::Single(first_sym as u16),
            2 => ProvisionalTable::Two {
                zero: first_sym as u16,
                one: second_sym as u16,
            },
            _ => {
                let mut lengths = vec![0u8; frequencies.len()];
                build_huffman_lengths(frequencies, MAX_HUFFMAN_BITS, &mut lengths);
                ProvisionalTable::Full(lengths)
            }
        };
        Self { table }
    }

    /// Returns `Some(bit_length)` if `symbol` is active (including `Some(0)` for a single-symbol
    /// alphabet), or `None` if absent.
    #[inline]
    pub(crate) fn symbol_bit_length(&self, symbol: usize) -> Option<u8> {
        match &self.table {
            ProvisionalTable::Empty => None,
            ProvisionalTable::Single(s) => (symbol == usize::from(*s)).then_some(0),
            ProvisionalTable::Two { zero, one } => {
                (symbol == usize::from(*zero) || symbol == usize::from(*one)).then_some(1)
            }
            ProvisionalTable::Full(lengths) => {
                let len = *lengths.get(symbol)?;
                (len > 0).then_some(len)
            }
        }
    }
}

#[inline]
fn scan_active_symbols(frequencies: &[u32]) -> (usize, usize, usize) {
    let mut active_count = 0usize;
    let mut first_sym = 0usize;
    let mut second_sym = 0usize;

    for (sym, &freq) in frequencies.iter().enumerate() {
        if freq > 0 {
            if active_count == 0 {
                first_sym = sym;
            } else if active_count == 1 {
                second_sym = sym;
            }
            active_count += 1;
        }
    }
    (active_count, first_sym, second_sym)
}

impl HuffmanCode {
    /// Builds an optimal RFC 9649 prefix code for `frequencies` (alphabet size up to `u16::MAX`).
    pub(crate) fn build(frequencies: &[u32]) -> Self {
        assert!(!frequencies.is_empty());
        assert!(frequencies.len() <= usize::from(u16::MAX));

        let alphabet_size = frequencies.len();
        let (active_count, first_sym, second_sym) = scan_active_symbols(frequencies);

        match active_count {
            0 => Self {
                table: CodeTable::Empty,
                encoding: TreeEncoding::SimpleOne { symbol: 0 },
            },
            1 => {
                let encoding = if first_sym < 256 {
                    TreeEncoding::SimpleOne {
                        symbol: first_sym as u8,
                    }
                } else {
                    // RFC 9649 Section 3.5.2.2: single leaf node >= 256 must use a normal prefix
                    // code with code length 1 in the header, while consuming 0 bits per symbol.
                    let mut header_lengths = vec![0u8; alphabet_size];
                    header_lengths[first_sym] = 1;
                    TreeEncoding::Normal(build_normal_tree_plan(&header_lengths))
                };
                Self {
                    table: CodeTable::Single(first_sym as u16),
                    encoding,
                }
            }
            2 => {
                let encoding = if second_sym < 256 {
                    TreeEncoding::SimpleTwo {
                        zero: first_sym as u8,
                        one: second_sym as u8,
                    }
                } else {
                    let mut header_lengths = vec![0u8; alphabet_size];
                    header_lengths[first_sym] = 1;
                    header_lengths[second_sym] = 1;
                    TreeEncoding::Normal(build_normal_tree_plan(&header_lengths))
                };
                Self {
                    table: CodeTable::Two {
                        zero: first_sym as u16,
                        one: second_sym as u16,
                    },
                    encoding,
                }
            }
            _ => {
                let mut lengths = vec![0u8; alphabet_size];
                let mut codes = vec![0u16; alphabet_size];
                build_huffman_lengths(frequencies, MAX_HUFFMAN_BITS, &mut lengths);
                assign_canonical_codes(&lengths, MAX_HUFFMAN_BITS, &mut codes);
                let encoding = TreeEncoding::Normal(build_normal_tree_plan(&lengths));
                Self {
                    table: CodeTable::Full { lengths, codes },
                    encoding,
                }
            }
        }
    }

    /// Returns `(reversed_codeword, bit_length)` for `symbol`.
    #[inline]
    pub(crate) fn encode(&self, symbol: usize) -> (u16, u8) {
        match &self.table {
            CodeTable::Empty | CodeTable::Single(_) => (0, 0),
            CodeTable::Two { zero, one } => {
                debug_assert!(symbol == usize::from(*zero) || symbol == usize::from(*one));
                (u16::from(symbol == usize::from(*one)), 1)
            }
            CodeTable::Full { lengths, codes } => (codes[symbol], lengths[symbol]),
        }
    }

    /// Returns `Some(bit_length)` if `symbol` is present in this prefix code (including `Some(0)`
    /// for a single-symbol tree), or `None` if `symbol` is absent.
    #[inline]
    pub(crate) fn symbol_bit_length(&self, symbol: usize) -> Option<u8> {
        match &self.table {
            CodeTable::Empty => None,
            CodeTable::Single(s) => (symbol == usize::from(*s)).then_some(0),
            CodeTable::Two { zero, one } => {
                (symbol == usize::from(*zero) || symbol == usize::from(*one)).then_some(1)
            }
            CodeTable::Full { lengths, .. } => {
                let len = *lengths.get(symbol)?;
                (len > 0).then_some(len)
            }
        }
    }

    /// Returns the assigned codeword bit length for `symbol` (0 for unused or single-symbol trees).
    #[cfg(test)]
    #[inline]
    pub(crate) fn length(&self, symbol: usize) -> u8 {
        self.symbol_bit_length(symbol).unwrap_or(0)
    }

    /// Returns `true` when this tree encodes a single literal symbol `< 256` (0 payload bits).
    #[inline]
    pub(crate) const fn is_single_literal(&self) -> bool {
        matches!(self.encoding, TreeEncoding::SimpleOne { .. })
    }

    /// Returns the exact number of bits required to serialize this prefix code's header.
    #[inline]
    pub(crate) fn header_bits(&self) -> u64 {
        match &self.encoding {
            TreeEncoding::SimpleOne { symbol } => {
                if *symbol <= 1 {
                    4
                } else {
                    11
                }
            }
            TreeEncoding::SimpleTwo { zero, .. } => {
                if *zero <= 1 {
                    12
                } else {
                    19
                }
            }
            TreeEncoding::Normal(plan) => plan.header_bits,
        }
    }

    /// Returns the exact total bits (header + coded symbol payload) for `frequencies`.
    #[inline]
    pub(crate) fn total_bits(&self, frequencies: &[u32]) -> u64 {
        let payload = match &self.table {
            CodeTable::Empty | CodeTable::Single(_) => 0,
            CodeTable::Two { zero, one } => {
                u64::from(frequencies[usize::from(*zero)])
                    + u64::from(frequencies[usize::from(*one)])
            }
            CodeTable::Full { lengths, .. } => literal_bit_cost(frequencies, lengths),
        };
        self.header_bits() + payload
    }

    /// Writes the serialized prefix-code header to `w`.
    pub(crate) fn write_header<W: Write>(&self, w: &mut BitWriter<W>) -> io::Result<()> {
        match &self.encoding {
            TreeEncoding::SimpleOne { symbol } => write_single_symbol_tree(w, *symbol),
            TreeEncoding::SimpleTwo { zero, one } => {
                // Bit 0: simple = 1, Bit 1: num_symbols - 1 = 1
                w.write_bits(0b11, 2)?;
                if *zero <= 1 {
                    w.write_bit(false)?;
                    w.write_bits(u64::from(*zero), 1)?;
                } else {
                    w.write_bit(true)?;
                    w.write_bits(u64::from(*zero), 8)?;
                }
                w.write_bits(u64::from(*one), 8)
            }
            TreeEncoding::Normal(plan) => write_normal_tree_plan(w, plan),
        }
    }
}

/// Computes optimal length-limited Huffman code lengths (`<= max_bits`) for `frequencies`.
///
/// Uses a zero-allocation stack path for small alphabets (`<= 19` symbols, e.g. code-length trees).
/// Returns the number of active symbols (`frequency > 0`). For `<= 1` active symbols, `lengths`
/// is left all zeros.
pub(crate) fn build_huffman_lengths(
    frequencies: &[u32],
    max_bits: u8,
    lengths: &mut [u8],
) -> usize {
    assert_eq!(frequencies.len(), lengths.len());
    assert!((1..=MAX_HUFFMAN_BITS).contains(&max_bits));
    lengths.fill(0);

    if frequencies.len() <= CODE_LENGTH_CODES {
        let mut leaves = [(0u64, 0u16); CODE_LENGTH_CODES];
        let mut n = 0usize;
        for (sym, &freq) in frequencies.iter().enumerate() {
            if freq > 0 {
                leaves[n] = (u64::from(freq), sym as u16);
                n += 1;
            }
        }
        if n <= 1 {
            return n;
        }
        if n == 2 {
            lengths[usize::from(leaves[0].1)] = 1;
            lengths[usize::from(leaves[1].1)] = 1;
            return 2;
        }
        assert!(
            n <= (1usize << max_bits),
            "alphabet has {n} active symbols, exceeding 2^{max_bits}"
        );
        let active = &mut leaves[..n];
        active.sort_unstable();

        let mut internals = [(0u64, 0usize, 0usize); CODE_LENGTH_CODES - 1];
        let mut depths = [0u16; 2 * CODE_LENGTH_CODES - 1];
        let max_depth = build_unconstrained_depths_into(
            active,
            &mut internals[..n - 1],
            &mut depths[..2 * n - 1],
        );
        if max_depth <= u16::from(max_bits) {
            for (idx, &(_, sym)) in active.iter().enumerate() {
                lengths[usize::from(sym)] = depths[idx] as u8;
            }
        } else if max_bits <= MAX_CODE_LENGTH_BITS {
            package_merge_small(active, max_bits, lengths);
        } else {
            package_merge(active, max_bits, lengths);
        }

        debug_assert_kraft_valid(frequencies, lengths, max_bits);
        return n;
    }

    let mut leaves: Vec<(u64, u16)> = frequencies
        .iter()
        .enumerate()
        .filter_map(|(sym, &freq)| (freq > 0).then_some((u64::from(freq), sym as u16)))
        .collect();

    let n = leaves.len();
    if n <= 1 {
        return n;
    }
    if n == 2 {
        lengths[usize::from(leaves[0].1)] = 1;
        lengths[usize::from(leaves[1].1)] = 1;
        return 2;
    }

    assert!(
        n <= (1usize << max_bits),
        "alphabet has {n} active symbols, exceeding 2^{max_bits}"
    );

    // Deterministic ascending order by (weight, symbol).
    leaves.sort_unstable();

    // Fast path: linear-time two-queue unconstrained Huffman. If its maximum depth is within
    // `max_bits`, it is already globally optimal.
    let mut internals = vec![(0u64, 0usize, 0usize); n - 1];
    let mut depths = vec![0u16; 2 * n - 1];
    let max_depth = build_unconstrained_depths_into(&leaves, &mut internals, &mut depths);
    if max_depth <= u16::from(max_bits) {
        for (idx, &(_, sym)) in leaves.iter().enumerate() {
            lengths[usize::from(sym)] = depths[idx] as u8;
        }
    } else {
        package_merge(&leaves, max_bits, lengths);
    }

    debug_assert_kraft_valid(frequencies, lengths, max_bits);
    n
}

fn build_unconstrained_depths_into(
    leaves: &[(u64, u16)],
    internals: &mut [(u64, usize, usize)],
    depths: &mut [u16],
) -> u16 {
    let n = leaves.len();
    debug_assert_eq!(internals.len(), n - 1);
    debug_assert_eq!(depths.len(), 2 * n - 1);

    let mut leaf_idx = 0usize;
    let mut int_idx = 0usize;

    let mut pop_min = |internals: &[(u64, usize, usize)], int_len: usize| -> (u64, usize) {
        if leaf_idx < n && (int_idx >= int_len || leaves[leaf_idx].0 <= internals[int_idx].0) {
            let res = (leaves[leaf_idx].0, leaf_idx);
            leaf_idx += 1;
            res
        } else {
            let res = (internals[int_idx].0, n + int_idx);
            int_idx += 1;
            res
        }
    };

    for slot in 0..n - 1 {
        let (w1, c1) = pop_min(internals, slot);
        let (w2, c2) = pop_min(internals, slot);
        internals[slot] = (w1 + w2, c1, c2);
    }

    depths.fill(0);
    let mut max_depth = 0u16;
    for k in (0..n - 1).rev() {
        let d = depths[n + k] + 1;
        let (_, left, right) = internals[k];
        depths[left] = d;
        depths[right] = d;
        if left < n || right < n {
            max_depth = max_depth.max(d);
        }
    }

    max_depth
}

/// Zero-allocation stack Package-Merge for small alphabets (`<= 19` symbols, `max_bits <= 7`).
fn package_merge_small(leaves: &[(u64, u16)], max_bits: u8, lengths: &mut [u8]) {
    const MAX_LIST: usize = 2 * CODE_LENGTH_CODES;
    let n = leaves.len();
    let max_bits = usize::from(max_bits);
    debug_assert!(
        (2..=CODE_LENGTH_CODES).contains(&n) && max_bits <= usize::from(MAX_CODE_LENGTH_BITS)
    );

    let mut is_leaf_levels = [[false; MAX_LIST]; MAX_CODE_LENGTH_BITS as usize];
    let mut prev_weights = [0u64; MAX_LIST];
    let mut curr_weights = [0u64; MAX_LIST];
    let mut pkg_weights = [0u64; CODE_LENGTH_CODES];

    for (i, &(w, _)) in leaves.iter().enumerate() {
        prev_weights[i] = w;
        is_leaf_levels[max_bits - 1][i] = true;
    }
    let mut prev_len = n;

    for level in (0..max_bits - 1).rev() {
        let num_pkgs = prev_len / 2;
        for p in 0..num_pkgs {
            pkg_weights[p] = prev_weights[2 * p] + prev_weights[2 * p + 1];
        }

        let mut li = 0usize;
        let mut pi = 0usize;
        let mut out_len = 0usize;
        while li < n && pi < num_pkgs {
            if leaves[li].0 <= pkg_weights[pi] {
                curr_weights[out_len] = leaves[li].0;
                is_leaf_levels[level][out_len] = true;
                li += 1;
            } else {
                curr_weights[out_len] = pkg_weights[pi];
                is_leaf_levels[level][out_len] = false;
                pi += 1;
            }
            out_len += 1;
        }
        while li < n {
            curr_weights[out_len] = leaves[li].0;
            is_leaf_levels[level][out_len] = true;
            li += 1;
            out_len += 1;
        }
        while pi < num_pkgs {
            curr_weights[out_len] = pkg_weights[pi];
            is_leaf_levels[level][out_len] = false;
            pi += 1;
            out_len += 1;
        }

        prev_weights[..out_len].copy_from_slice(&curr_weights[..out_len]);
        prev_len = out_len;
    }

    lengths.fill(0);
    let mut take = 2 * n - 2;
    for level_flags in &is_leaf_levels[..max_bits] {
        let num_leaves = level_flags[..take].iter().filter(|&&b| b).count();
        for &(_, sym) in &leaves[..num_leaves] {
            lengths[usize::from(sym)] += 1;
        }
        let num_packages = take - num_leaves;
        take = num_packages * 2;
        if take == 0 {
            break;
        }
    }
}

/// Optimal length-limited prefix code assignment via the Package-Merge algorithm
/// (Larmore & Hirschberg, 1990).
fn package_merge(leaves: &[(u64, u16)], max_bits: u8, lengths: &mut [u8]) {
    let n = leaves.len();
    let max_bits = usize::from(max_bits);
    debug_assert!(n >= 2 && n <= (1usize << max_bits));

    // Level `max_bits - 1` is deepest (denomination 2^-L); level `0` is shallowest (2^-1).
    let mut is_leaf_levels: Vec<Vec<bool>> = vec![Vec::new(); max_bits];
    let mut prev_weights: Vec<u64> = leaves.iter().map(|&(w, _)| w).collect();
    is_leaf_levels[max_bits - 1] = vec![true; n];

    let mut curr_weights: Vec<u64> = Vec::with_capacity(2 * n);
    let mut pkg_weights: Vec<u64> = Vec::with_capacity(n);

    for level in (0..max_bits - 1).rev() {
        pkg_weights.clear();
        for pair in prev_weights.chunks_exact(2) {
            pkg_weights.push(pair[0] + pair[1]);
        }

        curr_weights.clear();
        let mut is_leaf = Vec::with_capacity(n + pkg_weights.len());

        let mut li = 0usize;
        let mut pi = 0usize;
        while li < n && pi < pkg_weights.len() {
            if leaves[li].0 <= pkg_weights[pi] {
                curr_weights.push(leaves[li].0);
                is_leaf.push(true);
                li += 1;
            } else {
                curr_weights.push(pkg_weights[pi]);
                is_leaf.push(false);
                pi += 1;
            }
        }
        while li < n {
            curr_weights.push(leaves[li].0);
            is_leaf.push(true);
            li += 1;
        }
        while pi < pkg_weights.len() {
            curr_weights.push(pkg_weights[pi]);
            is_leaf.push(false);
            pi += 1;
        }

        is_leaf_levels[level] = is_leaf;
        std::mem::swap(&mut prev_weights, &mut curr_weights);
    }

    // Unwind top-down from level 0: because leaves and packages are merged in ascending order,
    // any prefix containing `k` leaves and `p` packages selects `leaves[0..k]` and the first
    // `2 * p` items of the next deeper level.
    lengths.fill(0);
    let mut take = 2 * n - 2;
    for level_flags in &is_leaf_levels {
        let num_leaves = level_flags[..take].iter().filter(|&&b| b).count();
        for &(_, sym) in &leaves[..num_leaves] {
            lengths[usize::from(sym)] += 1;
        }
        let num_packages = take - num_leaves;
        take = num_packages * 2;
        if take == 0 {
            break;
        }
    }
}

/// Assigns canonical LSB-first bit-reversed VP8L codewords from `lengths`.
pub(crate) fn assign_canonical_codes(lengths: &[u8], max_bits: u8, codes: &mut [u16]) {
    assert_eq!(lengths.len(), codes.len());
    codes.fill(0);

    let max_bits = usize::from(max_bits);
    let mut bl_count = [0u32; 16];
    for &len in lengths {
        if len > 0 {
            bl_count[usize::from(len)] += 1;
        }
    }

    let mut next_code = [0u32; 16];
    let mut code = 0u32;
    for len in 1..=max_bits {
        code = (code + bl_count[len - 1]) << 1;
        next_code[len] = code;
    }

    for (sym, &len) in lengths.iter().enumerate() {
        if len > 0 {
            let len_usize = usize::from(len);
            let canonical = next_code[len_usize];
            next_code[len_usize] = canonical + 1;
            codes[sym] = (canonical as u16).reverse_bits() >> (16 - len);
        }
    }
}

fn debug_assert_kraft_valid(frequencies: &[u32], lengths: &[u8], max_bits: u8) {
    if !cfg!(debug_assertions) {
        return;
    }
    let mut kraft = 0u32;
    for (&freq, &len) in frequencies.iter().zip(lengths.iter()) {
        if freq > 0 {
            assert!(
                len >= 1 && len <= max_bits,
                "invalid code length {len} for active symbol (max {max_bits})"
            );
            kraft += 1u32 << (max_bits - len);
        } else {
            assert_eq!(len, 0, "inactive symbol received non-zero length {len}");
        }
    }
    assert_eq!(
        kraft,
        1u32 << max_bits,
        "Kraft sum mismatch: got {kraft}, expected {}",
        1u32 << max_bits
    );
}

const RLE_CANDIDATE_MODES: [RleConfig; 5] = [
    RleConfig {
        rle17: true,
        rle18: true,
        rle16: true,
    },
    RleConfig {
        rle17: false,
        rle18: true,
        rle16: true,
    },
    RleConfig {
        rle17: true,
        rle18: true,
        rle16: false,
    },
    RleConfig {
        rle17: false,
        rle18: true,
        rle16: false,
    },
    RleConfig {
        rle17: false,
        rle18: false,
        rle16: false,
    },
];

fn build_normal_tree_plan(header_lengths: &[u8]) -> NormalTreePlan {
    let alphabet_size = header_lengths.len();
    let last_nz = header_lengths
        .iter()
        .rposition(|&len| len > 0)
        .expect("normal prefix code requires at least one non-zero code length");
    let has_trailing_zeros = last_nz + 1 < alphabet_size;

    let mut scratch = Vec::with_capacity(alphabet_size);
    let mut best: Option<(ClMetrics, RleConfig, bool)> = None;

    for &cfg in &RLE_CANDIDATE_MODES {
        // Candidate 1: Full (use_length = 0)
        tokenize_code_lengths(header_lengths, cfg, &mut scratch);
        let full_metrics = compute_cl_metrics(&scratch, false);
        let is_better = match &best {
            None => true,
            Some((b, _, _)) => full_metrics.header_bits < b.header_bits,
        };
        if is_better {
            best = Some((full_metrics, cfg, false));
        }

        // Candidate 2: Trimmed trailing zeros (use_length = 1, max_symbol = tokens.len())
        if has_trailing_zeros {
            tokenize_code_lengths(&header_lengths[..=last_nz], cfg, &mut scratch);
            if scratch.len() == 1 && alphabet_size >= 2 {
                // `max_symbol` has minimum value 2; append one trailing zero token.
                scratch.push(ClToken::literal(0));
            }
            if scratch.len() >= 2 && scratch.len() <= alphabet_size {
                let trim_metrics = compute_cl_metrics(&scratch, true);
                let is_better = match &best {
                    None => true,
                    Some((b, _, _)) => trim_metrics.header_bits < b.header_bits,
                };
                if is_better {
                    best = Some((trim_metrics, cfg, true));
                }
            }
        }
    }

    let (best_metrics, best_cfg, best_use_length) =
        best.expect("at least one normal tree plan must be constructed");

    // Materialize only the winning token stream, reusing `scratch` and the retained `best_metrics`.
    if best_use_length {
        tokenize_code_lengths(&header_lengths[..=last_nz], best_cfg, &mut scratch);
        if scratch.len() == 1 && alphabet_size >= 2 {
            scratch.push(ClToken::literal(0));
        }
    } else {
        tokenize_code_lengths(header_lengths, best_cfg, &mut scratch);
    }

    finalize_plan(scratch, best_metrics, best_use_length, alphabet_size)
}

fn tokenize_code_lengths(lengths: &[u8], cfg: RleConfig, out: &mut Vec<ClToken>) {
    out.clear();
    let mut prev_code_len = DEFAULT_PREV_CODE_LEN;
    let mut i = 0usize;
    let n = lengths.len();

    while i < n {
        let val = lengths[i];
        let mut run = 1usize;
        while i + run < n && lengths[i + run] == val {
            run += 1;
        }
        i += run;

        if val == 0 {
            emit_zero_run(run, cfg.rle17, cfg.rle18, out);
        } else {
            if !cfg.rle16 {
                for _ in 0..run {
                    out.push(ClToken::literal(val));
                }
            } else {
                emit_nonzero_run(val, run, prev_code_len, out);
            }
            prev_code_len = val;
        }
    }
}

fn emit_zero_run(mut run: usize, rle17: bool, rle18: bool, out: &mut Vec<ClToken>) {
    while run > 0 {
        if rle18 && run >= 11 {
            let chunk = run.min(138);
            out.push(ClToken::repeat_zero_long(chunk));
            run -= chunk;
        } else if rle17 && run >= 3 {
            let chunk = run.min(10);
            out.push(ClToken::repeat_zero_short(chunk));
            run -= chunk;
        } else {
            out.push(ClToken::literal(0));
            run -= 1;
        }
    }
}

fn emit_nonzero_run(val: u8, mut run: usize, prev_code_len: u8, out: &mut Vec<ClToken>) {
    if val != prev_code_len {
        out.push(ClToken::literal(val));
        run -= 1;
    }
    while run >= 3 {
        let chunk = run.min(6);
        out.push(ClToken::repeat_prev(chunk));
        run -= chunk;
    }
    for _ in 0..run {
        out.push(ClToken::literal(val));
    }
}

#[inline]
fn max_symbol_bits(num_tokens: usize, use_length: bool) -> (u8, u64) {
    if !use_length {
        return (0, 1);
    }
    let max_minus_two = (num_tokens - 2) as u16;
    let bits_needed = if max_minus_two == 0 {
        1
    } else {
        16 - max_minus_two.leading_zeros() as u8
    };
    let bits_code = (bits_needed - 1) / 2;
    let length_nbits = 2 + 2 * bits_code;
    (bits_code, 1 + 3 + u64::from(length_nbits))
}

struct ClMetrics {
    active_cl: usize,
    wire_cl_lengths: [u8; CODE_LENGTH_CODES],
    cl_lengths: [u8; CODE_LENGTH_CODES],
    num_code_lengths: usize,
    length_bits_code: u8,
    header_bits: u64,
}

/// Computes exact code-length tree metrics and total header bits on the stack without allocating
/// or assigning canonical codes (shared by candidate scoring and final plan materialization).
fn compute_cl_metrics(tokens: &[ClToken], use_length: bool) -> ClMetrics {
    debug_assert!(!tokens.is_empty());

    let mut cl_freqs = [0u32; CODE_LENGTH_CODES];
    for tok in tokens {
        cl_freqs[usize::from(tok.symbol)] += 1;
    }

    let mut cl_lengths = [0u8; CODE_LENGTH_CODES];
    let active_cl = build_huffman_lengths(&cl_freqs, MAX_CODE_LENGTH_BITS, &mut cl_lengths);

    let wire_cl_lengths = if active_cl == 1 {
        let mut wire = [0u8; CODE_LENGTH_CODES];
        let single = cl_freqs.iter().position(|&f| f > 0).unwrap();
        wire[single] = 1;
        wire
    } else {
        cl_lengths
    };

    let last_cl_order_idx = CODE_LENGTH_CODE_ORDER
        .iter()
        .rposition(|&sym| wire_cl_lengths[sym] > 0)
        .unwrap_or(0);
    let num_code_lengths = (last_cl_order_idx + 1).max(4);
    let (length_bits_code, max_symbol_header_bits) = max_symbol_bits(tokens.len(), use_length);

    let token_bits: u64 = tokens
        .iter()
        .map(|tok| u64::from(cl_lengths[usize::from(tok.symbol)]) + u64::from(tok.extra_bits))
        .sum();

    let header_bits = 1 + 4 + 3 * (num_code_lengths as u64) + max_symbol_header_bits + token_bits;

    ClMetrics {
        active_cl,
        wire_cl_lengths,
        cl_lengths,
        num_code_lengths,
        length_bits_code,
        header_bits,
    }
}

/// Materializes the winning candidate's `NormalTreePlan` using its retained `ClMetrics`
/// (avoiding recomputing `compute_cl_metrics`).
fn finalize_plan(
    tokens: Vec<ClToken>,
    m: ClMetrics,
    use_length: bool,
    alphabet_size: usize,
) -> NormalTreePlan {
    debug_assert!(!use_length || (tokens.len() >= 2 && tokens.len() <= alphabet_size));

    let mut cl_codes = [0u16; CODE_LENGTH_CODES];
    if m.active_cl > 1 {
        assign_canonical_codes(&m.cl_lengths, MAX_CODE_LENGTH_BITS, &mut cl_codes);
    }

    NormalTreePlan {
        num_code_lengths: m.num_code_lengths,
        wire_cl_lengths: m.wire_cl_lengths,
        cl_lengths: m.cl_lengths,
        cl_codes,
        use_length,
        length_bits_code: m.length_bits_code,
        tokens,
        header_bits: m.header_bits,
    }
}

fn write_normal_tree_plan<W: Write>(w: &mut BitWriter<W>, plan: &NormalTreePlan) -> io::Result<()> {
    // Normal prefix code flag = 0
    w.write_bit(false)?;
    w.write_bits((plan.num_code_lengths - 4) as u64, 4)?;

    for &sym in &CODE_LENGTH_CODE_ORDER[..plan.num_code_lengths] {
        w.write_bits(u64::from(plan.wire_cl_lengths[sym]), 3)?;
    }

    if plan.use_length {
        w.write_bit(true)?;
        w.write_bits(u64::from(plan.length_bits_code), 3)?;
        w.write_bits(
            (plan.tokens.len() - 2) as u64,
            2 + 2 * plan.length_bits_code,
        )?;
    } else {
        w.write_bit(false)?;
    }

    for tok in &plan.tokens {
        let len = plan.cl_lengths[usize::from(tok.symbol)];
        if len > 0 {
            w.write_bits(u64::from(plan.cl_codes[usize::from(tok.symbol)]), len)?;
        }
        if tok.extra_bits > 0 {
            w.write_bits(u64::from(tok.extra_value), tok.extra_bits)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::lossless::decoder::{BitReader, LosslessDecoder};

    const SENTINEL: u8 = 0b1010_0101;

    /// Verifies a `HuffmanCode` against the real production `LosslessDecoder::read_huffman_code`
    /// and `HuffmanTree::read_symbol`, checking every active symbol's decoded identity (including
    /// 0-bit singletons) and the exact `header_bits()` + payload bit boundary.
    fn verify_huffman_roundtrip(freqs: &[u32]) -> HuffmanCode {
        let tree = HuffmanCode::build(freqs);
        let expected_syms: Vec<usize> = {
            let active: Vec<usize> = freqs
                .iter()
                .enumerate()
                .filter_map(|(s, &f)| (f > 0).then_some(s))
                .collect();
            if active.is_empty() {
                vec![0]
            } else {
                active
            }
        };

        // 1. Verify exact `header_bits()` boundary against the real production decoder.
        let mut header_bytes = Vec::new();
        {
            let mut w = BitWriter::new(&mut header_bytes);
            tree.write_header(&mut w).unwrap();
            w.write_bits(u64::from(SENTINEL), 8).unwrap();
            w.flush().unwrap();
        }
        let (_, mut r_hdr) =
            LosslessDecoder::decode_huffman_code_for_test(&header_bytes, freqs.len() as u16)
                .expect("production decoder rejected header");
        assert_eq!(r_hdr.read_bits::<u8>(8).unwrap(), SENTINEL);

        let mut r_skip = BitReader::new(Cursor::new(header_bytes.as_slice()));
        let mut remaining = tree.header_bits() as usize;
        while remaining > 0 {
            let step = remaining.min(32) as u8;
            let _ = r_skip.read_bits::<u32>(step).unwrap();
            remaining -= usize::from(step);
        }
        assert_eq!(
            r_skip.read_bits::<u8>(8).unwrap(),
            SENTINEL,
            "header_bits()={} does not match actual bit boundary",
            tree.header_bits()
        );

        // 2. Encode every active symbol and decode back via the real production decoder.
        let mut stream = Vec::new();
        {
            let mut w = BitWriter::new(&mut stream);
            tree.write_header(&mut w).unwrap();
            for &sym in &expected_syms {
                let (code, len) = tree.encode(sym);
                w.write_bits(u64::from(code), len).unwrap();
            }
            w.write_bits(u64::from(SENTINEL), 8).unwrap();
            w.flush().unwrap();
        }

        let (dec_tree, mut r) =
            LosslessDecoder::decode_huffman_code_for_test(&stream, freqs.len() as u16)
                .expect("production decoder rejected stream header");
        for &sym in &expected_syms {
            r.fill().unwrap();
            let decoded = dec_tree.read_symbol(&mut r).unwrap();
            assert_eq!(
                decoded, sym as u16,
                "production decoder returned {decoded}, expected symbol {sym}"
            );
        }
        assert_eq!(r.read_bits::<u8>(8).unwrap(), SENTINEL);

        tree
    }

    /// Verifies a custom Kraft-valid `header_lengths` vector through `build_normal_tree_plan`
    /// and the real production `LosslessDecoder::read_huffman_code` + `read_symbol`.
    fn verify_normal_lengths_roundtrip(custom_lengths: &[u8]) -> NormalTreePlan {
        let plan = build_normal_tree_plan(custom_lengths);
        let mut codes = vec![0u16; custom_lengths.len()];
        assign_canonical_codes(custom_lengths, MAX_HUFFMAN_BITS, &mut codes);

        let active: Vec<usize> = custom_lengths
            .iter()
            .enumerate()
            .filter_map(|(s, &l)| (l > 0).then_some(s))
            .collect();

        let mut bytes = Vec::new();
        {
            let mut w = BitWriter::new(&mut bytes);
            write_normal_tree_plan(&mut w, &plan).unwrap();
            for &sym in &active {
                w.write_bits(u64::from(codes[sym]), custom_lengths[sym])
                    .unwrap();
            }
            w.write_bits(u64::from(SENTINEL), 8).unwrap();
            w.flush().unwrap();
        }

        let (dec_tree, mut r) =
            LosslessDecoder::decode_huffman_code_for_test(&bytes, custom_lengths.len() as u16)
                .expect("production decoder rejected custom normal plan");
        for &sym in &active {
            r.fill().unwrap();
            assert_eq!(dec_tree.read_symbol(&mut r).unwrap(), sym as u16);
        }
        assert_eq!(r.read_bits::<u8>(8).unwrap(), SENTINEL);

        // Also check exact header_bits() independently.
        let mut hdr = Vec::new();
        {
            let mut w = BitWriter::new(&mut hdr);
            write_normal_tree_plan(&mut w, &plan).unwrap();
            w.write_bits(u64::from(SENTINEL), 8).unwrap();
            w.flush().unwrap();
        }
        let mut r_skip = BitReader::new(Cursor::new(hdr.as_slice()));
        let mut rem = plan.header_bits as usize;
        while rem > 0 {
            let step = rem.min(32) as u8;
            let _ = r_skip.read_bits::<u32>(step).unwrap();
            rem -= usize::from(step);
        }
        assert_eq!(r_skip.read_bits::<u8>(8).unwrap(), SENTINEL);

        plan
    }

    #[test]
    fn package_merge_enforces_limit_on_fibonacci_weights() {
        // Fibonacci sequence of length 22 produces unconstrained depth 21 (> 15) and > 7.
        let mut fib = vec![0u32; 22];
        fib[0] = 1;
        fib[1] = 1;
        for i in 2..22 {
            fib[i] = fib[i - 1] + fib[i - 2];
        }

        // Limit 7 (code-length tree limit) on 19 Fibonacci weights
        let mut lengths_7 = [0u8; 19];
        build_huffman_lengths(&fib[..19], 7, &mut lengths_7);
        assert!(*lengths_7.iter().max().unwrap() <= 7);
        assert!(*lengths_7.iter().min().unwrap() >= 1);

        // Limit 15 (primary tree limit) on 22 Fibonacci weights
        let mut lengths_15 = vec![0u8; 22];
        build_huffman_lengths(&fib, 15, &mut lengths_15);
        assert!(*lengths_15.iter().max().unwrap() <= 15);
        assert!(*lengths_15.iter().min().unwrap() >= 1);

        // Compare against known optimal cost for [1, 1, 2, 3, 6] with max_bits = 3:
        // Optimal is [3, 3, 3, 3, 1] -> cost = 3 + 3 + 6 + 9 + 6 = 27 (better than [3,3,2,2,2] = 28).
        let small = [1u32, 1, 2, 3, 6];
        let mut small_lengths = [0u8; 5];
        build_huffman_lengths(&small, 3, &mut small_lengths);
        assert_eq!(literal_bit_cost(&small, &small_lengths), 27);
        assert_eq!(small_lengths, [3, 3, 3, 3, 1]);
    }

    #[test]
    fn zero_one_two_symbol_trees_including_symbols_above_255() {
        // 0 active symbols (zero heap allocations)
        let t0 = verify_huffman_roundtrip(&[0u32; 256]);
        assert_eq!(t0.header_bits(), 4);
        assert!(matches!(t0.table, CodeTable::Empty));
        assert_eq!(t0.symbol_bit_length(0), None);

        // 1 active symbol <= 1
        for s in [0usize, 1] {
            let mut f = vec![0u32; 256];
            f[s] = 42;
            let t = verify_huffman_roundtrip(&f);
            assert_eq!(t.header_bits(), 4);
            assert_eq!(t.encode(s), (0, 0));
            assert!(matches!(t.table, CodeTable::Single(sym) if usize::from(sym) == s));
            assert_eq!(t.symbol_bit_length(s), Some(0));
            assert_eq!(t.symbol_bit_length(s ^ 1), None);
        }

        // 1 active symbol in 2..=255
        for s in [2usize, 127, 255] {
            let mut f = vec![0u32; 256];
            f[s] = 42;
            let t = verify_huffman_roundtrip(&f);
            assert_eq!(t.header_bits(), 11);
            assert_eq!(t.encode(s), (0, 0));
            assert!(matches!(t.table, CodeTable::Single(sym) if usize::from(sym) == s));
        }

        // 1 active symbol >= 256 (must use normal prefix code, 0 bits per payload symbol)
        for &(alphabet, sym) in &[(280usize, 256usize), (280, 277), (280, 279), (2328, 2327)] {
            let mut f = vec![0u32; alphabet];
            f[sym] = 99;
            let t = verify_huffman_roundtrip(&f);
            assert_eq!(t.encode(sym), (0, 0));
            assert!(matches!(t.table, CodeTable::Single(s) if usize::from(s) == sym));
        }

        // 2 active symbols < 256 (simple 2-symbol code, zero heap allocations)
        let mut f_low = vec![0u32; 256];
        f_low[1] = 10;
        f_low[200] = 30;
        let t_low = verify_huffman_roundtrip(&f_low);
        assert_eq!(t_low.header_bits(), 12);
        assert_eq!(t_low.encode(1), (0, 1));
        assert_eq!(t_low.encode(200), (1, 1));
        assert!(matches!(t_low.table, CodeTable::Two { .. }));

        let mut f_hi = vec![0u32; 256];
        f_hi[10] = 10;
        f_hi[250] = 30;
        let t_hi = verify_huffman_roundtrip(&f_hi);
        assert_eq!(t_hi.header_bits(), 19);
        assert_eq!(t_hi.encode(10), (0, 1));
        assert_eq!(t_hi.encode(250), (1, 1));

        // 2 active symbols with one or both >= 256 (normal prefix code)
        let mut f_mixed = vec![0u32; 2328];
        f_mixed[5] = 10;
        f_mixed[280] = 20;
        let t_mixed = verify_huffman_roundtrip(&f_mixed);
        assert!(matches!(t_mixed.table, CodeTable::Two { .. }));

        let mut f_both_hi = vec![0u32; 2328];
        f_both_hi[300] = 10;
        f_both_hi[2000] = 20;
        verify_huffman_roundtrip(&f_both_hi);
    }

    #[test]
    fn uniform_256_uses_single_code_length_tree_without_rle_bloat() {
        let uniform = [100u32; 256];
        let tree = verify_huffman_roundtrip(&uniform);
        // All 256 symbols have length 8 -> Single(8) CL tree:
        // 1 (normal) + 4 (num_cl=12) + 12*3 (36) + 1 (use_length=0) + 0 = 42 bits!
        assert_eq!(tree.header_bits(), 42);
    }

    #[test]
    fn rle_boundary_runs_and_prev_code_len_8_roundtrip() {
        // Construct distributions creating zero runs at every critical RLE boundary:
        // 1, 2, 3, 6, 7, 10, 11, 138, 139, 140, 256, 2000.
        for &gap in &[1usize, 2, 3, 6, 7, 10, 11, 138, 139, 140, 256, 2000] {
            let alphabet = (gap + 16).max(280);
            let mut freqs = vec![0u32; alphabet];
            freqs[0] = 50;
            freqs[gap + 1] = 30;
            freqs[gap + 2] = 20;
            freqs[gap + 3] = 10;
            verify_huffman_roundtrip(&freqs);
        }

        // Explicitly verify leading length-8 runs (where initial prev_code_len = 8 allows code 16
        // at symbol 0) and code 16 after zero runs (where zeros preserve prev_code_len).
        let mut custom_lengths = vec![0u8; 280];
        // 255 * 2^-8 + 2 * 2^-9 = 1
        for slot in &mut custom_lengths[..255] {
            *slot = 8;
        }
        custom_lengths[255] = 9;
        custom_lengths[256] = 9;
        verify_normal_lengths_roundtrip(&custom_lengths);

        // Pattern: [5, 0,0,0, 5,5,5, ...] -> 32 symbols of length 5 (Kraft sum = 1)
        let mut spaced = vec![0u8; 256];
        spaced[0] = 5;
        for slot in &mut spaced[4..35] {
            *slot = 5;
        }
        verify_normal_lengths_roundtrip(&spaced);

        // Verify `max_symbol` trimming saves bits when an alphabet has long trailing zeros.
        let mut front_loaded = vec![0u32; 2328];
        for (i, slot) in front_loaded[..16].iter_mut().enumerate() {
            *slot = (i as u32 + 1) * 5;
        }
        let front_tree = verify_huffman_roundtrip(&front_loaded);
        match &front_tree.encoding {
            TreeEncoding::Normal(plan) => {
                assert!(
                    plan.use_length,
                    "expected trailing-zero trimming to be selected for front-loaded 2328 alphabet"
                );
            }
            other => panic!("expected Normal encoding, got {other:?}"),
        }

        // Verify distinct non-zero RLE runs of length 138, 11, 10, 7, 6, 3, 2, 1 roundtrip cleanly.
        // Kraft sum in units of 2^-9 (= 512):
        // 138*1 + 11*2 + 10*1 + 7*2 + 6*4 + 3*8 + 2*16 + 1*128 + 60*2 = 512.
        let mut nz_lengths = vec![0u8; 280];
        let mut pos = 0usize;
        for &(val, count) in &[
            (9u8, 138usize),
            (8, 11),
            (9, 10),
            (8, 7),
            (7, 6),
            (6, 3),
            (5, 2),
            (2, 1),
            (8, 60),
        ] {
            for _ in 0..count {
                nz_lengths[pos] = val;
                pos += 1;
            }
        }
        verify_normal_lengths_roundtrip(&nz_lengths);
    }

    #[test]
    fn decoupled_rle18_without_rle17_saves_bits_on_single_short_gap() {
        // One long zero run (100 zeros -> needs RLE18) plus a single 3-zero gap (cheaper as three
        // literal 0s when symbol 0 is already active, avoiding symbol 17 in the CL tree).
        let mut lengths = vec![0u8; 256];
        lengths[0] = 2;
        lengths[4] = 2; // 3-zero gap at 1..=3
        lengths[6] = 2; // 1-zero gap at 5 (activates literal 0)
        lengths[107] = 2; // 100-zero gap at 7..=106
        let plan = verify_normal_lengths_roundtrip(&lengths);

        // Compare directly against forcing RLE17 + RLE18 coupled.
        let mut coupled_tokens = Vec::new();
        tokenize_code_lengths(
            &lengths[..=107],
            RleConfig {
                rle17: true,
                rle18: true,
                rle16: true,
            },
            &mut coupled_tokens,
        );
        let coupled_bits = compute_cl_metrics(&coupled_tokens, true).header_bits;
        assert!(
            plan.header_bits < coupled_bits,
            "expected decoupled RLE18 ({}) to beat coupled RLE17+RLE18 ({})",
            plan.header_bits,
            coupled_bits
        );
    }

    #[test]
    fn large_color_cache_alphabet_2328_roundtrips() {
        // Max VP8L Green+Length+Cache alphabet = 256 + 24 + 2048 = 2328 symbols.
        let mut freqs = vec![0u32; 2328];
        for (i, slot) in freqs.iter_mut().enumerate() {
            if i % 3 == 0 || i < 64 {
                *slot = ((i * 73 + 17) % 500 + 1) as u32;
            }
        }
        verify_huffman_roundtrip(&freqs);

        // All 2328 symbols active with skewed frequencies triggering Package-Merge.
        let mut skewed = vec![1u32; 2328];
        skewed[0] = 1_000_000;
        skewed[1] = 500_000;
        skewed[280] = 250_000;
        skewed[2327] = 125_000;
        let tree = verify_huffman_roundtrip(&skewed);
        for sym in 0..skewed.len() {
            assert!(tree.length(sym) >= 1 && tree.length(sym) <= MAX_HUFFMAN_BITS);
        }
    }

    #[test]
    fn synthetic_vp8l_single_symbol_ge_256_decodes_in_both_decoders() {
        let mut vp8l = Vec::new();
        {
            let mut w = BitWriter::new(&mut vp8l);
            // VP8L header: 8x1, alpha=1, version=0
            w.write_bits(0x2f, 8).unwrap();
            w.write_bits(7, 14).unwrap(); // width - 1 = 7
            w.write_bits(0, 14).unwrap(); // height - 1 = 0
            w.write_bit(true).unwrap(); // alpha_used
            w.write_bits(0, 3).unwrap(); // version = 0

            // No transforms, no color cache
            w.write_bit(false).unwrap();
            w.write_bit(false).unwrap();

            // Meta-Huffman = 1, huffman_bits = 2 (bits - 2 = 0 in 3 bits) -> 2x1 entropy image
            w.write_bit(true).unwrap();
            w.write_bits(0, 3).unwrap();
            // Entropy sub-image (2x1): no color cache
            w.write_bit(false).unwrap();
            let mut ent_g = [0u32; 280];
            ent_g[0] = 1;
            ent_g[1] = 1;
            let ent_g_tree = HuffmanCode::build(&ent_g);
            ent_g_tree.write_header(&mut w).unwrap();
            write_single_symbol_tree(&mut w, 0).unwrap();
            write_single_symbol_tree(&mut w, 0).unwrap();
            write_single_symbol_tree(&mut w, 255).unwrap();
            write_single_symbol_tree(&mut w, 0).unwrap();
            let (c0, l0) = ent_g_tree.encode(0);
            let (c1, l1) = ent_g_tree.encode(1);
            w.write_bits(u64::from(c0), l0).unwrap();
            w.write_bits(u64::from(c1), l1).unwrap();

            // Meta group 0: Green has {20, 258 (len=3)}, R=10, B=30, A=255, Dist=1
            let mut g0 = [0u32; 280];
            g0[20] = 1;
            g0[258] = 1; // 2-symbol normal tree with one symbol >= 256!
            let g0_tree = HuffmanCode::build(&g0);
            g0_tree.write_header(&mut w).unwrap();
            write_single_symbol_tree(&mut w, 10).unwrap();
            write_single_symbol_tree(&mut w, 30).unwrap();
            write_single_symbol_tree(&mut w, 255).unwrap();
            write_single_symbol_tree(&mut w, 1).unwrap();

            // Meta group 1: Green has ONLY symbol 259 (len=4 >= 256!), R/B/A dummy 0, Dist=1
            let mut g1 = [0u32; 280];
            g1[259] = 1; // 1-symbol normal tree >= 256!
            let g1_tree = HuffmanCode::build(&g1);
            assert_eq!(g1_tree.encode(259), (0, 0));
            g1_tree.write_header(&mut w).unwrap();
            write_single_symbol_tree(&mut w, 0).unwrap();
            write_single_symbol_tree(&mut w, 0).unwrap();
            write_single_symbol_tree(&mut w, 0).unwrap();
            write_single_symbol_tree(&mut w, 1).unwrap();

            // Image payload:
            let (gc0, gl0) = g0_tree.encode(20);
            let (gc1, gl1) = g0_tree.encode(258);
            let (gc2, gl2) = g1_tree.encode(259);
            w.write_bits(u64::from(gc0), gl0).unwrap();
            w.write_bits(u64::from(gc1), gl1).unwrap();
            w.write_bits(u64::from(gc2), gl2).unwrap();

            w.flush().unwrap();
        }

        // Wrap in simple RIFF WEBP container
        let padded_len = vp8l.len() + (vp8l.len() % 2);
        let riff_size = (4 + 8 + padded_len) as u32;
        let mut webp = Vec::new();
        webp.extend_from_slice(b"RIFF");
        webp.extend_from_slice(&riff_size.to_le_bytes());
        webp.extend_from_slice(b"WEBP");
        webp.extend_from_slice(b"VP8L");
        webp.extend_from_slice(&(vp8l.len() as u32).to_le_bytes());
        webp.extend_from_slice(&vp8l);
        if vp8l.len() % 2 == 1 {
            webp.push(0);
        }

        let expected: Vec<u8> = [10u8, 20, 30, 255].repeat(8);

        // Decode with image-webp
        let mut dec = crate::WebPDecoder::new(Cursor::new(&webp)).unwrap();
        assert_eq!(dec.dimensions(), (8, 1));
        let mut out = vec![0u8; expected.len()];
        dec.read_image(&mut out).unwrap();
        assert_eq!(out, expected, "image-webp failed on single-symbol >= 256");

        // Decode with libwebp
        let libwebp_out = webp::Decoder::new(&webp)
            .decode()
            .expect("libwebp rejected single-symbol >= 256 normal prefix code");
        assert_eq!(
            &*libwebp_out,
            expected.as_slice(),
            "libwebp pixel mismatch on single-symbol >= 256"
        );
    }
}
