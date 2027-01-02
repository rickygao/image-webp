//! VP8L 5-channel histograms and greedy LZ77 backward-reference stream-plan selection.

use super::bit_writer::BitWriter;
use super::cost::{extra_bits_cost, prefix_encode};
use super::huffman::HuffmanCode;
use super::lz77::{
    distance_to_plane_code, find_box_lz77_refs_into, find_lz77_refs_into, BackwardRefs, RefToken,
    SlidingHashChain, TokenSource, MAX_SPECULATIVE_TOKENS, NUM_DISTANCE_CODES,
    NUM_GREEN_AND_LENGTH_CODES,
};
use super::pixel::{argb_alpha, argb_blue, argb_green, argb_red};

/// Exact serialized bit length of a compiled stream, transform, or frame.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct SerializedBits(pub(crate) u64);

/// A concrete stream token yielded during histogram accumulation or bitstream emission.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum EmittedToken {
    /// Unmatched packed `0xAARRGGBB` literal pixel.
    Literal(u32),
    /// Backward copy of `len` pixels from `dist` pixels back.
    Copy { len: u16, dist: u32 },
}

/// The 5 channel frequency histograms for one VP8L Huffman code group.
#[derive(Clone, Debug)]
pub(crate) struct HistogramSet {
    pub(crate) green: [u32; NUM_GREEN_AND_LENGTH_CODES],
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
    /// (meaning every pixel emits 0 payload bits).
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
    pub(crate) fn new() -> Self {
        Self {
            green: [0u32; NUM_GREEN_AND_LENGTH_CODES],
            red: [0u32; 256],
            blue: [0u32; 256],
            alpha: [0u32; 256],
            dist: [0u32; NUM_DISTANCE_CODES],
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
            EmittedToken::Copy { len, dist } => {
                let (len_code, _, _) = prefix_encode(u32::from(len));
                self.green[256 + usize::from(len_code)] += 1;
                let plane_code = distance_to_plane_code(width, dist as usize);
                let (dist_code, _, _) = prefix_encode(plane_code);
                self.dist[usize::from(dist_code)] += 1;
            }
        }
    }

    /// Builds the 5 exact RFC 9649 Huffman trees and returns `(trees, exact_group_bits)`.
    pub(crate) fn build_trees_with_exact_cost(&self) -> (HuffmanTreeGroup, u64) {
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
}

pub(crate) fn stream_tokens(
    argb: &[u32],
    tokens: &TokenSource,
    mut emit: impl FnMut(EmittedToken),
) {
    let mut pos = 0usize;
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
}

fn evaluate_tokens(argb: &[u32], tokens: &TokenSource, width: usize) -> (HuffmanTreeGroup, u64) {
    let mut hist = HistogramSet::new();
    stream_tokens(argb, tokens, |tok| hist.add_emitted(tok, width));
    hist.build_trees_with_exact_cost()
}

/// Top-level ARGB image stream plan (`is_argb_img = true` by type).
#[derive(Clone)]
pub(crate) struct MainStreamPlan {
    pub(crate) tokens: TokenSource,
    pub(crate) trees: HuffmanTreeGroup,
    pub(crate) exact_bits: SerializedBits,
}

impl MainStreamPlan {
    pub(crate) fn uniform(first: u32) -> Self {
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
        // +2 for `use_color_cache = 0` and `use_meta_huffman = 0`.
        let exact_bits = SerializedBits(
            2 + green.header_bits()
                + red.header_bits()
                + blue.header_bits()
                + alpha.header_bits()
                + dist.header_bits(),
        );

        Self {
            tokens: TokenSource::Uniform,
            trees: HuffmanTreeGroup {
                green,
                red,
                blue,
                alpha,
                dist,
            },
            exact_bits,
        }
    }
}

/// Evaluates zero-allocation RLE, Standard lazy LZ77, and zero-hash-chain 32-offset Box local-2D
/// modes by exact RFC 9649 Huffman stream bits.
pub(crate) fn select_best_stream_plan(argb: &[u32], width: usize) -> MainStreamPlan {
    if let Some(&first) = argb.first() {
        if argb.iter().all(|&p| p == first) {
            return MainStreamPlan::uniform(first);
        }
    }

    // Candidate 1: zero-allocation horizontal RLE.
    let mut best_tokens = TokenSource::Rle;
    let (mut best_trees, mut best_exact_bits) = evaluate_tokens(argb, &best_tokens, width);

    if argb.len() >= 4 {
        let mut chain = SlidingHashChain::new(argb.len());
        let mut scratch_refs = BackwardRefs::default();
        let hard_token_cap = argb.len().min(MAX_SPECULATIVE_TOKENS);

        // Candidate 2: Standard lazy LZ77.
        if find_lz77_refs_into(
            argb,
            width,
            &mut chain,
            32,
            hard_token_cap,
            &mut scratch_refs,
        ) && !best_tokens.eq_refs(argb, &scratch_refs)
        {
            let cand_tokens = TokenSource::Explicit(std::mem::take(&mut scratch_refs));
            let (trees, bits) = evaluate_tokens(argb, &cand_tokens, width);
            if bits < best_exact_bits {
                best_exact_bits = bits;
                best_trees = trees;
                let prev = std::mem::replace(&mut best_tokens, cand_tokens);
                if let TokenSource::Explicit(refs) = prev {
                    scratch_refs = refs;
                }
            } else if let TokenSource::Explicit(refs) = cand_tokens {
                scratch_refs = refs;
            }
        }

        // Candidate 3: zero-hash-chain Box local-2D neighborhood mode (`plane_code <= 32`).
        if find_box_lz77_refs_into(argb, width, hard_token_cap, &mut scratch_refs)
            && !best_tokens.eq_refs(argb, &scratch_refs)
            && (matches!(best_tokens, TokenSource::Rle)
                || !TokenSource::Rle.eq_refs(argb, &scratch_refs))
        {
            let cand_tokens = TokenSource::Explicit(std::mem::take(&mut scratch_refs));
            let (trees, bits) = evaluate_tokens(argb, &cand_tokens, width);
            if bits < best_exact_bits {
                best_exact_bits = bits;
                best_trees = trees;
                best_tokens = cand_tokens;
            }
        }
    }

    MainStreamPlan {
        tokens: best_tokens,
        trees: best_trees,
        exact_bits: SerializedBits(best_exact_bits + 2),
    }
}
