//! Internal orthogonal VP8L encoder configuration and preset profiles.

use super::color_cache::MAX_COLOR_CACHE_BITS;
use super::EncoderParams;

/// Transform-pipeline search strategy.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum CrunchMode {
    /// Single fast pipeline (Color Indexing vs Spatial).
    Standard,
    /// Multi-config crunch evaluating distinct transform pipelines (Palette, SubtractGreen-only,
    /// optional Raw, Spatial with and without Cross-Color) by exact bitstream bits.
    MultiConfig,
}

/// Orthogonal algorithm switches controlling the VP8L encoder pipeline.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct EncodeConfig {
    /// Preserve RGB values of fully transparent (`A == 0`) pixels when `true`.
    pub(crate) exact: bool,
    /// Allow the Subtract Green transform.
    pub(crate) use_subtract_green: bool,
    /// Allow the tiled Predictor transform.
    pub(crate) use_predictor: bool,
    /// Allow the tiled Cross-Color transform.
    pub(crate) use_cross_color: bool,
    /// Allow the Color Indexing (palette) transform.
    pub(crate) use_color_indexing: bool,
    /// Maximum color cache bit width (`0` disables, `1..=11` caps search).
    pub(crate) max_cache_bits: u8,
    /// Allow Meta-Huffman spatial histogram clustering on the main ARGB stream.
    pub(crate) use_meta_huffman: bool,
    /// Optional explicit Meta-Huffman tile size exponent (`2..=9`); `None` auto-selects.
    pub(crate) meta_huffman_bits: Option<u8>,
    /// Maximum target tile count when auto-selecting Meta-Huffman `huffman_bits`.
    pub(crate) meta_huffman_max_tiles: usize,
    /// Maximum hash-chain steps for greedy LZ77 (`0` skips Standard/Box LZ77).
    pub(crate) lz77_chain_depth: usize,
    /// Number of TraceBack Optimal DP refinement iterations (`0` disables DP).
    pub(crate) dp_iterations: u8,
    /// Maximum hash-chain steps during Optimal DP match enumeration.
    pub(crate) dp_chain_depth: usize,
    /// Transform-pipeline crunch mode.
    pub(crate) crunch: CrunchMode,
    /// Evaluate extra Raw and Predictor-without-CrossColor candidates in `MultiConfig` mode.
    pub(crate) extra_crunch_candidates: bool,
}

impl EncodeConfig {
    /// Fastest profile (~`libwebp -z 0`): minimal transforms, fast greedy LZ77, no Meta-Huffman/DP.
    #[allow(dead_code)] // Exposed publicly via the 5-tier preset enum in Phase 5.
    pub(crate) const fn fastest() -> Self {
        Self {
            exact: true,
            use_subtract_green: true,
            use_predictor: false,
            use_cross_color: false,
            use_color_indexing: true,
            max_cache_bits: 6,
            use_meta_huffman: false,
            meta_huffman_bits: None,
            meta_huffman_max_tiles: 0,
            lz77_chain_depth: 8,
            dp_iterations: 0,
            dp_chain_depth: 0,
            crunch: CrunchMode::Standard,
            extra_crunch_candidates: false,
        }
    }

    /// Fast profile (~`libwebp -z 2`): SubtractGreen + Predictor + Palette, no Cross-Color/Meta/DP.
    #[allow(dead_code)] // Exposed publicly via the 5-tier preset enum in Phase 5.
    pub(crate) const fn fast() -> Self {
        Self {
            exact: true,
            use_subtract_green: true,
            use_predictor: true,
            use_cross_color: false,
            use_color_indexing: true,
            max_cache_bits: 9,
            use_meta_huffman: false,
            meta_huffman_bits: None,
            meta_huffman_max_tiles: 0,
            lz77_chain_depth: 16,
            dp_iterations: 0,
            dp_chain_depth: 0,
            crunch: CrunchMode::Standard,
            extra_crunch_candidates: false,
        }
    }

    /// Balanced default profile (~`libwebp -z 4`): all 4 transforms + Meta-Huffman, no DP/Crunch.
    pub(crate) const fn balanced() -> Self {
        Self {
            exact: true,
            use_subtract_green: true,
            use_predictor: true,
            use_cross_color: true,
            use_color_indexing: true,
            max_cache_bits: MAX_COLOR_CACHE_BITS,
            use_meta_huffman: true,
            meta_huffman_bits: None,
            meta_huffman_max_tiles: 256,
            lz77_chain_depth: 32,
            dp_iterations: 0,
            dp_chain_depth: 0,
            crunch: CrunchMode::Standard,
            extra_crunch_candidates: false,
        }
    }

    /// High profile (~`libwebp -z 6`): all 4 transforms + Meta-Huffman + 1-pass DP + Crunch.
    #[allow(dead_code)] // Exposed publicly via the 5-tier preset enum in Phase 5.
    pub(crate) const fn high() -> Self {
        Self {
            exact: true,
            use_subtract_green: true,
            use_predictor: true,
            use_cross_color: true,
            use_color_indexing: true,
            max_cache_bits: MAX_COLOR_CACHE_BITS,
            use_meta_huffman: true,
            meta_huffman_bits: None,
            meta_huffman_max_tiles: 384,
            lz77_chain_depth: 32,
            dp_iterations: 1,
            dp_chain_depth: 32,
            crunch: CrunchMode::MultiConfig,
            extra_crunch_candidates: false,
        }
    }

    /// Best profile (~`libwebp -z 9`): all 4 transforms + finer Meta-Huffman + 2-pass DP + full Crunch.
    #[allow(dead_code)] // Exposed publicly via the 5-tier preset enum in Phase 5.
    pub(crate) const fn best() -> Self {
        Self {
            exact: true,
            use_subtract_green: true,
            use_predictor: true,
            use_cross_color: true,
            use_color_indexing: true,
            max_cache_bits: MAX_COLOR_CACHE_BITS,
            use_meta_huffman: true,
            meta_huffman_bits: None,
            meta_huffman_max_tiles: 512,
            lz77_chain_depth: 64,
            dp_iterations: 2,
            dp_chain_depth: 64,
            crunch: CrunchMode::MultiConfig,
            extra_crunch_candidates: true,
        }
    }

    /// Maps the current public [`EncoderParams`] to the default `Balanced` internal config.
    pub(crate) const fn from_params(params: EncoderParams) -> Self {
        let mut cfg = Self::balanced();
        cfg.use_predictor = params.use_predictor_transform;
        cfg
    }
}
