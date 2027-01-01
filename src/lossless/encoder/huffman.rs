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
    lengths: Vec<u8>,
    codes: Vec<u16>,
    encoding: TreeEncoding,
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
struct ClToken {
    symbol: u8,
    extra_bits: u8,
    extra_value: u8,
}

impl ClToken {
    #[inline(always)]
    const fn literal(len: u8) -> Self {
        Self {
            symbol: len,
            extra_bits: 0,
            extra_value: 0,
        }
    }

    #[inline(always)]
    const fn repeat_prev(count: usize) -> Self {
        debug_assert!(count >= 3 && count <= 6);
        Self {
            symbol: 16,
            extra_bits: 2,
            extra_value: (count - 3) as u8,
        }
    }

    #[inline(always)]
    const fn repeat_zero_short(count: usize) -> Self {
        debug_assert!(count >= 3 && count <= 10);
        Self {
            symbol: 17,
            extra_bits: 3,
            extra_value: (count - 3) as u8,
        }
    }

    #[inline(always)]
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

impl HuffmanCode {
    /// Builds an optimal RFC 9649 prefix code for `frequencies` (alphabet size up to `u16::MAX`).
    pub(crate) fn build(frequencies: &[u32]) -> Self {
        assert!(!frequencies.is_empty());
        assert!(frequencies.len() <= usize::from(u16::MAX));

        let alphabet_size = frequencies.len();
        let mut lengths = vec![0u8; alphabet_size];
        let mut codes = vec![0u16; alphabet_size];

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

        let encoding = match active_count {
            0 => TreeEncoding::SimpleOne { symbol: 0 },
            1 => {
                if first_sym < 256 {
                    TreeEncoding::SimpleOne {
                        symbol: first_sym as u8,
                    }
                } else {
                    // RFC 9649 Section 3.5.2.2: single leaf node >= 256 must use a normal prefix
                    // code with code length 1 in the header, while consuming 0 bits per symbol.
                    let mut header_lengths = vec![0u8; alphabet_size];
                    header_lengths[first_sym] = 1;
                    TreeEncoding::Normal(build_normal_tree_plan(&header_lengths))
                }
            }
            2 => {
                lengths[first_sym] = 1;
                lengths[second_sym] = 1;
                codes[first_sym] = 0;
                codes[second_sym] = 1;
                if second_sym < 256 {
                    TreeEncoding::SimpleTwo {
                        zero: first_sym as u8,
                        one: second_sym as u8,
                    }
                } else {
                    TreeEncoding::Normal(build_normal_tree_plan(&lengths))
                }
            }
            _ => {
                build_huffman_lengths(frequencies, MAX_HUFFMAN_BITS, &mut lengths);
                assign_canonical_codes(&lengths, MAX_HUFFMAN_BITS, &mut codes);
                TreeEncoding::Normal(build_normal_tree_plan(&lengths))
            }
        };

        Self {
            lengths,
            codes,
            encoding,
        }
    }

    /// Returns the assigned codeword bit lengths per symbol (0 for unused or single-symbol trees).
    #[inline]
    pub(crate) fn lengths(&self) -> &[u8] {
        &self.lengths
    }

    /// Returns the LSB-first bit-reversed canonical codewords per symbol.
    #[inline]
    pub(crate) fn codes(&self) -> &[u16] {
        &self.codes
    }

    /// Returns the exact number of bits required to serialize this prefix code's header.
    #[allow(dead_code)]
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
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn total_bits(&self, frequencies: &[u32]) -> u64 {
        self.header_bits() + literal_bit_cost(frequencies, &self.lengths)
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
    let (depths, max_depth) = build_unconstrained_depths(&leaves);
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

fn build_unconstrained_depths(leaves: &[(u64, u16)]) -> (Vec<u16>, u16) {
    let n = leaves.len();
    let mut internals: Vec<(u64, usize, usize)> = Vec::with_capacity(n - 1);
    let mut leaf_idx = 0usize;
    let mut int_idx = 0usize;

    let mut pop_min = |internals: &[(u64, usize, usize)]| -> (u64, usize) {
        if leaf_idx < n
            && (int_idx >= internals.len() || leaves[leaf_idx].0 <= internals[int_idx].0)
        {
            let res = (leaves[leaf_idx].0, leaf_idx);
            leaf_idx += 1;
            res
        } else {
            let res = (internals[int_idx].0, n + int_idx);
            int_idx += 1;
            res
        }
    };

    for _ in 0..n - 1 {
        let (w1, c1) = pop_min(&internals);
        let (w2, c2) = pop_min(&internals);
        internals.push((w1 + w2, c1, c2));
    }

    let mut depths = vec![0u16; 2 * n - 1];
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

    depths.truncate(n);
    (depths, max_depth)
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

fn build_normal_tree_plan(header_lengths: &[u8]) -> NormalTreePlan {
    let alphabet_size = header_lengths.len();
    let last_nz = header_lengths
        .iter()
        .rposition(|&len| len > 0)
        .expect("normal prefix code requires at least one non-zero code length");
    let has_trailing_zeros = last_nz + 1 < alphabet_size;

    let modes = [(true, true), (true, false), (false, false)];
    let mut best: Option<NormalTreePlan> = None;
    let mut scratch = Vec::with_capacity(alphabet_size);

    for (rle_zeros, rle_nonzero) in modes {
        // Candidate 1: Full (use_length = 0)
        tokenize_code_lengths(header_lengths, rle_zeros, rle_nonzero, &mut scratch);
        let full_plan = evaluate_plan(&scratch, false, alphabet_size);
        let is_better = match &best {
            None => true,
            Some(b) => full_plan.header_bits < b.header_bits,
        };
        if is_better {
            best = Some(full_plan);
        }

        // Candidate 2: Trimmed trailing zeros (use_length = 1, max_symbol = tokens.len())
        if has_trailing_zeros {
            tokenize_code_lengths(
                &header_lengths[..=last_nz],
                rle_zeros,
                rle_nonzero,
                &mut scratch,
            );
            if scratch.len() == 1 && alphabet_size >= 2 {
                // `max_symbol` has minimum value 2; append one trailing zero token.
                scratch.push(ClToken::literal(0));
            }
            if scratch.len() >= 2 && scratch.len() <= alphabet_size {
                let trim_plan = evaluate_plan(&scratch, true, alphabet_size);
                let is_better = match &best {
                    None => true,
                    Some(b) => trim_plan.header_bits < b.header_bits,
                };
                if is_better {
                    best = Some(trim_plan);
                }
            }
        }
    }

    best.expect("at least one normal tree plan must be constructed")
}

fn tokenize_code_lengths(
    lengths: &[u8],
    rle_zeros: bool,
    rle_nonzero: bool,
    out: &mut Vec<ClToken>,
) {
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
            if !rle_zeros {
                for _ in 0..run {
                    out.push(ClToken::literal(0));
                }
            } else {
                emit_zero_run(run, out);
            }
        } else {
            if !rle_nonzero {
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

fn emit_zero_run(mut run: usize, out: &mut Vec<ClToken>) {
    while run > 0 {
        if run >= 11 {
            let chunk = run.min(138);
            out.push(ClToken::repeat_zero_long(chunk));
            run -= chunk;
        } else if run >= 3 {
            out.push(ClToken::repeat_zero_short(run));
            run = 0;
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

fn evaluate_plan(tokens: &[ClToken], use_length: bool, alphabet_size: usize) -> NormalTreePlan {
    debug_assert!(!tokens.is_empty());
    debug_assert!(!use_length || (tokens.len() >= 2 && tokens.len() <= alphabet_size));

    let mut cl_freqs = [0u32; CODE_LENGTH_CODES];
    for tok in tokens {
        cl_freqs[usize::from(tok.symbol)] += 1;
    }

    let mut cl_lengths = [0u8; CODE_LENGTH_CODES];
    let mut cl_codes = [0u16; CODE_LENGTH_CODES];
    let active_cl = build_huffman_lengths(&cl_freqs, MAX_CODE_LENGTH_BITS, &mut cl_lengths);

    let wire_cl_lengths = if active_cl == 1 {
        let mut wire = [0u8; CODE_LENGTH_CODES];
        let single = cl_freqs.iter().position(|&f| f > 0).unwrap();
        wire[single] = 1;
        wire
    } else {
        assign_canonical_codes(&cl_lengths, MAX_CODE_LENGTH_BITS, &mut cl_codes);
        cl_lengths
    };

    let last_cl_order_idx = CODE_LENGTH_CODE_ORDER
        .iter()
        .rposition(|&sym| wire_cl_lengths[sym] > 0)
        .unwrap_or(0);
    let num_code_lengths = (last_cl_order_idx + 1).max(4);

    let (length_bits_code, max_symbol_header_bits) = if use_length {
        let max_minus_two = (tokens.len() - 2) as u16;
        let bits_needed = if max_minus_two == 0 {
            1
        } else {
            16 - max_minus_two.leading_zeros() as u8
        };
        let bits_code = (bits_needed - 1) / 2;
        let length_nbits = 2 + 2 * bits_code;
        (bits_code, 1 + 3 + u64::from(length_nbits))
    } else {
        (0, 1)
    };

    let token_bits: u64 = tokens
        .iter()
        .map(|tok| u64::from(cl_lengths[usize::from(tok.symbol)]) + u64::from(tok.extra_bits))
        .sum();

    // 1 (normal flag) + 4 (num_code_lengths - 4) + 3 * num_code_lengths + max_symbol + tokens
    let header_bits = 1 + 4 + 3 * (num_code_lengths as u64) + max_symbol_header_bits + token_bits;

    NormalTreePlan {
        num_code_lengths,
        wire_cl_lengths,
        cl_lengths,
        cl_codes,
        use_length,
        length_bits_code,
        tokens: tokens.to_vec(),
        header_bits,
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
    use crate::lossless::decoder::BitReader;

    /// Reference RFC 9649 Section 3.5.2 decoder for verifying serialized prefix code headers
    /// and exact bit counts independently of the full image decoder.
    fn decode_prefix_code_header(bytes: &[u8], alphabet_size: usize) -> (Vec<u8>, Vec<u16>, usize) {
        let mut r = BitReader::new(Cursor::new(bytes));
        let mut bits_read = 0usize;
        let mut read = |r: &mut BitReader<Cursor<&[u8]>>, n: u8| -> u32 {
            bits_read += usize::from(n);
            r.read_bits::<u32>(n).unwrap()
        };

        let simple = read(&mut r, 1) == 1;
        let mut lengths = vec![0u8; alphabet_size];
        let mut codes = vec![0u16; alphabet_size];

        if simple {
            let num_symbols = read(&mut r, 1) + 1;
            let is_first_8bits = read(&mut r, 1) as u8;
            let sym0 = read(&mut r, 1 + 7 * is_first_8bits) as usize;
            assert!(sym0 < alphabet_size);
            if num_symbols == 2 {
                let sym1 = read(&mut r, 8) as usize;
                assert!(sym1 < alphabet_size);
                lengths[sym0] = 1;
                lengths[sym1] = 1;
                codes[sym0] = 0;
                codes[sym1] = 1;
            }
            return (lengths, codes, bits_read);
        }

        let num_code_lengths = 4 + read(&mut r, 4) as usize;
        assert!(num_code_lengths <= CODE_LENGTH_CODES);
        let mut cl_lengths = [0u8; CODE_LENGTH_CODES];
        for &sym in &CODE_LENGTH_CODE_ORDER[..num_code_lengths] {
            cl_lengths[sym] = read(&mut r, 3) as u8;
        }

        let active_cl: Vec<usize> = cl_lengths
            .iter()
            .enumerate()
            .filter_map(|(s, &l)| (l > 0).then_some(s))
            .collect();
        assert!(!active_cl.is_empty());

        let mut cl_codes = [0u16; CODE_LENGTH_CODES];
        if active_cl.len() > 1 {
            assign_canonical_codes(&cl_lengths, MAX_CODE_LENGTH_BITS, &mut cl_codes);
        }

        let use_length = read(&mut r, 1) == 1;
        let mut max_symbol = if use_length {
            let length_nbits = 2 + 2 * (read(&mut r, 3) as u8);
            let max_minus_two = read(&mut r, length_nbits) as usize;
            assert!(max_minus_two <= alphabet_size - 2);
            2 + max_minus_two
        } else {
            alphabet_size
        };

        let mut prev_code_len = 8u8;
        let mut symbol = 0usize;
        while symbol < alphabet_size {
            if max_symbol == 0 {
                break;
            }
            max_symbol -= 1;

            let cl_sym = if active_cl.len() == 1 {
                active_cl[0]
            } else {
                // Bit-by-bit decode using reversed canonical codes.
                let mut acc = 0u16;
                let mut found = None;
                for len in 1..=MAX_CODE_LENGTH_BITS {
                    let bit = read(&mut r, 1) as u16;
                    acc |= bit << (len - 1);
                    if let Some((s, _)) = cl_lengths
                        .iter()
                        .enumerate()
                        .find(|&(s, &l)| l == len && cl_codes[s] == acc)
                    {
                        found = Some(s);
                        break;
                    }
                }
                found.expect("failed to decode code-length symbol")
            };

            if cl_sym < 16 {
                lengths[symbol] = cl_sym as u8;
                symbol += 1;
                if cl_sym != 0 {
                    prev_code_len = cl_sym as u8;
                }
            } else {
                let (extra_bits, offset, fill_val) = match cl_sym {
                    16 => (2, 3, prev_code_len),
                    17 => (3, 3, 0),
                    18 => (7, 11, 0),
                    _ => unreachable!(),
                };
                let repeat = read(&mut r, extra_bits) as usize + offset;
                assert!(symbol + repeat <= alphabet_size);
                for _ in 0..repeat {
                    lengths[symbol] = fill_val;
                    symbol += 1;
                }
            }
        }

        let active_syms: Vec<usize> = lengths
            .iter()
            .enumerate()
            .filter_map(|(s, &l)| (l > 0).then_some(s))
            .collect();
        if active_syms.len() == 1 {
            // Single-symbol normal tree consumes 0 bits per symbol.
            lengths[active_syms[0]] = 0;
        } else {
            assign_canonical_codes(&lengths, MAX_HUFFMAN_BITS, &mut codes);
        }

        (lengths, codes, bits_read)
    }

    fn verify_huffman_roundtrip(freqs: &[u32]) -> HuffmanCode {
        let tree = HuffmanCode::build(freqs);
        let mut bytes = Vec::new();
        let mut w = BitWriter::new(&mut bytes);
        tree.write_header(&mut w).unwrap();
        // Sentinel bit pattern to verify exact bit boundary.
        w.write_bits(0b1010_0101, 8).unwrap();
        w.flush().unwrap();

        let (dec_lengths, dec_codes, bits_read) = decode_prefix_code_header(&bytes, freqs.len());
        assert_eq!(
            bits_read as u64,
            tree.header_bits(),
            "header_bits mismatch for alphabet len {}",
            freqs.len()
        );
        assert_eq!(dec_lengths, tree.lengths());
        assert_eq!(dec_codes, tree.codes());

        // Also verify sentinel bits immediately follow header_bits().
        let mut r = BitReader::new(Cursor::new(&bytes));
        let mut remaining = bits_read;
        while remaining > 0 {
            let step = remaining.min(32) as u8;
            let _ = r.read_bits::<u32>(step).unwrap();
            remaining -= usize::from(step);
        }
        assert_eq!(r.read_bits::<u8>(8).unwrap(), 0b1010_0101);

        tree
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
        // 0 active symbols
        let t0 = verify_huffman_roundtrip(&[0u32; 256]);
        assert_eq!(t0.header_bits(), 4);

        // 1 active symbol <= 1
        for s in [0usize, 1] {
            let mut f = vec![0u32; 256];
            f[s] = 42;
            let t = verify_huffman_roundtrip(&f);
            assert_eq!(t.header_bits(), 4);
            assert_eq!(t.lengths()[s], 0);
        }

        // 1 active symbol in 2..=255
        for s in [2usize, 127, 255] {
            let mut f = vec![0u32; 256];
            f[s] = 42;
            let t = verify_huffman_roundtrip(&f);
            assert_eq!(t.header_bits(), 11);
            assert_eq!(t.lengths()[s], 0);
        }

        // 1 active symbol >= 256 (must use normal prefix code, 0 bits per payload symbol)
        for &(alphabet, sym) in &[(280usize, 256usize), (280, 277), (280, 279), (2328, 2327)] {
            let mut f = vec![0u32; alphabet];
            f[sym] = 99;
            let t = verify_huffman_roundtrip(&f);
            assert_eq!(t.lengths()[sym], 0);
        }

        // 2 active symbols < 256 (simple 2-symbol code)
        let mut f_low = vec![0u32; 256];
        f_low[1] = 10;
        f_low[200] = 30;
        let t_low = verify_huffman_roundtrip(&f_low);
        assert_eq!(t_low.header_bits(), 12);
        assert_eq!(t_low.codes()[1], 0);
        assert_eq!(t_low.codes()[200], 1);

        let mut f_hi = vec![0u32; 256];
        f_hi[10] = 10;
        f_hi[250] = 30;
        let t_hi = verify_huffman_roundtrip(&f_hi);
        assert_eq!(t_hi.header_bits(), 19);
        assert_eq!(t_hi.codes()[10], 0);
        assert_eq!(t_hi.codes()[250], 1);

        // 2 active symbols with one or both >= 256 (normal prefix code)
        let mut f_mixed = vec![0u32; 2328];
        f_mixed[5] = 10;
        f_mixed[280] = 20;
        verify_huffman_roundtrip(&f_mixed);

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
        let plan = build_normal_tree_plan(&custom_lengths);
        let mut bytes = Vec::new();
        let mut w = BitWriter::new(&mut bytes);
        write_normal_tree_plan(&mut w, &plan).unwrap();
        w.flush().unwrap();
        let (dec_lengths, _, bits_read) = decode_prefix_code_header(&bytes, custom_lengths.len());
        assert_eq!(bits_read as u64, plan.header_bits);
        assert_eq!(dec_lengths, custom_lengths);

        // Pattern: [5, 0,0,0, 5,5,5, ...] -> 32 symbols of length 5 (Kraft sum = 1)
        let mut spaced = vec![0u8; 256];
        spaced[0] = 5;
        for slot in &mut spaced[4..35] {
            *slot = 5;
        }
        let plan2 = build_normal_tree_plan(&spaced);
        let mut bytes2 = Vec::new();
        let mut w2 = BitWriter::new(&mut bytes2);
        write_normal_tree_plan(&mut w2, &plan2).unwrap();
        w2.flush().unwrap();
        let (dec_lengths2, _, bits_read2) = decode_prefix_code_header(&bytes2, spaced.len());
        assert_eq!(bits_read2 as u64, plan2.header_bits);
        assert_eq!(dec_lengths2, spaced);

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
        let nz_plan = build_normal_tree_plan(&nz_lengths);
        let mut nz_bytes = Vec::new();
        let mut w_nz = BitWriter::new(&mut nz_bytes);
        write_normal_tree_plan(&mut w_nz, &nz_plan).unwrap();
        w_nz.flush().unwrap();
        let (dec_nz, _, bits_nz) = decode_prefix_code_header(&nz_bytes, nz_lengths.len());
        assert_eq!(bits_nz as u64, nz_plan.header_bits);
        assert_eq!(dec_nz, nz_lengths);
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
        assert!(*tree.lengths().iter().max().unwrap() <= MAX_HUFFMAN_BITS);
    }

    #[test]
    fn synthetic_vp8l_single_symbol_ge_256_decodes_in_both_decoders() {
        // Craft a minimal valid 4x1 RGBA VP8L stream using Meta-Huffman (block size 4? No, 2x1
        // doesn't split; use 8x1 with huffman_bits=2 -> 2 blocks of 4x1!).
        // Block 0 (x=0..4): uses meta group 0 (literal pixel [10,20,30,255] + 3 copies).
        // Block 1 (x=4..8): uses meta group 1 whose GREEN tree has ONLY ONE active symbol:
        // length code 259 (= length 4, >= 256!), encoded as a normal single-symbol tree!
        // Both image-webp AND libwebp must decode all 8 pixels identically as [10,20,30,255].
        let mut vp8l = Vec::new();
        {
            let mut w = BitWriter::new(&mut vp8l);
            // VP8L header: 8x1, alpha=1, version=0
            w.write_bits(0x2f, 8).unwrap();
            w.write_bits(7, 14).unwrap(); // width - 1 = 7
            w.write_bits(0, 14).unwrap(); // height - 1 = 0
            w.write_bit(true).unwrap(); // alpha_used
            w.write_bits(0, 3).unwrap(); // version = 0

            // No transforms
            w.write_bit(false).unwrap();
            // No color cache
            w.write_bit(false).unwrap();

            // Meta-Huffman = 1, huffman_bits = 2 (bits - 2 = 0 in 3 bits) -> 2x1 entropy image
            w.write_bit(true).unwrap();
            w.write_bits(0, 3).unwrap();
            // Entropy sub-image (2x1): no color cache
            w.write_bit(false).unwrap();
            // Green tree of entropy image: 2 symbols {0, 1} (simple 2-symbol)
            let mut ent_g = [0u32; 280];
            ent_g[0] = 1;
            ent_g[1] = 1;
            let ent_g_tree = HuffmanCode::build(&ent_g);
            ent_g_tree.write_header(&mut w).unwrap();
            write_single_symbol_tree(&mut w, 0).unwrap(); // Red = 0
            write_single_symbol_tree(&mut w, 0).unwrap(); // Blue = 0
            write_single_symbol_tree(&mut w, 255).unwrap(); // Alpha = 255
            write_single_symbol_tree(&mut w, 0).unwrap(); // Dist = 0
                                                          // Entropy image pixels: pixel 0 -> group 0, pixel 1 -> group 1
            w.write_bits(u64::from(ent_g_tree.codes()[0]), ent_g_tree.lengths()[0])
                .unwrap();
            w.write_bits(u64::from(ent_g_tree.codes()[1]), ent_g_tree.lengths()[1])
                .unwrap();

            // Meta group 0: Green has {20, 258 (len=3)}, R=10, B=30, A=255, Dist=1 (plane code 2 -> dist 1)
            let mut g0 = [0u32; 280];
            g0[20] = 1;
            g0[258] = 1; // 2-symbol normal tree with one symbol >= 256!
            let g0_tree = HuffmanCode::build(&g0);
            g0_tree.write_header(&mut w).unwrap();
            write_single_symbol_tree(&mut w, 10).unwrap();
            write_single_symbol_tree(&mut w, 30).unwrap();
            write_single_symbol_tree(&mut w, 255).unwrap();
            write_single_symbol_tree(&mut w, 1).unwrap(); // dist symbol 1 -> plane code 2 -> (1,0) -> dist 1

            // Meta group 1: Green has ONLY symbol 259 (len=4 >= 256!), R/B/A dummy 0, Dist=1
            let mut g1 = [0u32; 280];
            g1[259] = 1; // 1-symbol normal tree >= 256!
            let g1_tree = HuffmanCode::build(&g1);
            assert_eq!(g1_tree.lengths()[259], 0);
            g1_tree.write_header(&mut w).unwrap();
            write_single_symbol_tree(&mut w, 0).unwrap();
            write_single_symbol_tree(&mut w, 0).unwrap();
            write_single_symbol_tree(&mut w, 0).unwrap();
            write_single_symbol_tree(&mut w, 1).unwrap();

            // Image payload:
            // Block 0: literal green=20, then length=3 (symbol 258) at dist=1 (0 bits) -> pixels 0..4
            w.write_bits(u64::from(g0_tree.codes()[20]), g0_tree.lengths()[20])
                .unwrap();
            w.write_bits(u64::from(g0_tree.codes()[258]), g0_tree.lengths()[258])
                .unwrap();
            // Block 1: length=4 (symbol 259, 0 bits!) at dist=1 (0 bits!) -> pixels 4..8
            w.write_bits(u64::from(g1_tree.codes()[259]), g1_tree.lengths()[259])
                .unwrap();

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
