//! Internal orthogonal VP8L encoder configuration and preset profiles.

use super::color_cache::MAX_COLOR_CACHE_BITS;
use super::{EncoderParams, LosslessPreset};

/// Predictor transform search strategy.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum PredictorStrategy {
    /// Predictor transform disabled.
    Disabled,
    /// Single-pass O(N) fixed Mode 7 (`Avg2(L, T)`) with a uniform singleton mode sub-image.
    FixedAvg2,
    /// Fast tiled search over 6 core predictor modes (`0, 1, 2, 7, 11, 12`).
    TiledFast,
    /// Full tiled search over all 14 RFC 9649 predictor modes (`0..=13`).
    TiledFull,
}

/// Transform-pipeline search strategy.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum CrunchMode {
    /// Single fast pipeline (Color Indexing vs Spatial).
    Standard,
    /// Multi-config crunch evaluating distinct transform pipelines by exact bitstream bits.
    MultiConfig,
}

/// Orthogonal algorithm switches controlling the VP8L encoder pipeline.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct EncodeConfig {
    pub(crate) exact: bool,
    pub(crate) use_subtract_green: bool,
    pub(crate) predictor: PredictorStrategy,
    pub(crate) use_cross_color: bool,
    pub(crate) use_color_indexing: bool,
    pub(crate) max_cache_bits: u8,
    pub(crate) use_meta_huffman: bool,
    pub(crate) meta_huffman_bits: Option<u8>,
    pub(crate) meta_huffman_max_tiles: usize,
    pub(crate) lz77_chain_depth: usize,
    pub(crate) use_box_lz77: bool,
    pub(crate) dp_iterations: u8,
    pub(crate) dp_chain_depth: usize,
    pub(crate) crunch: CrunchMode,
    pub(crate) extra_crunch_candidates: bool,
}

impl EncodeConfig {
    pub(crate) const fn fastest() -> Self {
        Self {
            exact: true,
            use_subtract_green: true,
            predictor: PredictorStrategy::FixedAvg2,
            use_cross_color: false,
            use_color_indexing: true,
            max_cache_bits: 0,
            use_meta_huffman: false,
            meta_huffman_bits: None,
            meta_huffman_max_tiles: 0,
            lz77_chain_depth: 0,
            use_box_lz77: false,
            dp_iterations: 0,
            dp_chain_depth: 0,
            crunch: CrunchMode::Standard,
            extra_crunch_candidates: false,
        }
    }

    pub(crate) const fn fast() -> Self {
        Self {
            exact: true,
            use_subtract_green: true,
            predictor: PredictorStrategy::TiledFast,
            use_cross_color: false,
            use_color_indexing: true,
            max_cache_bits: 8,
            use_meta_huffman: false,
            meta_huffman_bits: None,
            meta_huffman_max_tiles: 0,
            lz77_chain_depth: 12,
            use_box_lz77: false,
            dp_iterations: 0,
            dp_chain_depth: 0,
            crunch: CrunchMode::Standard,
            extra_crunch_candidates: false,
        }
    }

    pub(crate) const fn balanced() -> Self {
        Self {
            exact: true,
            use_subtract_green: true,
            predictor: PredictorStrategy::TiledFull,
            use_cross_color: true,
            use_color_indexing: true,
            max_cache_bits: MAX_COLOR_CACHE_BITS,
            use_meta_huffman: true,
            meta_huffman_bits: None,
            meta_huffman_max_tiles: 256,
            lz77_chain_depth: 32,
            use_box_lz77: true,
            dp_iterations: 0,
            dp_chain_depth: 0,
            crunch: CrunchMode::Standard,
            extra_crunch_candidates: false,
        }
    }

    pub(crate) const fn high() -> Self {
        Self {
            exact: true,
            use_subtract_green: true,
            predictor: PredictorStrategy::TiledFull,
            use_cross_color: true,
            use_color_indexing: true,
            max_cache_bits: MAX_COLOR_CACHE_BITS,
            use_meta_huffman: true,
            meta_huffman_bits: None,
            meta_huffman_max_tiles: 512,
            lz77_chain_depth: 32,
            use_box_lz77: true,
            dp_iterations: 1,
            dp_chain_depth: 16,
            crunch: CrunchMode::MultiConfig,
            extra_crunch_candidates: false,
        }
    }

    pub(crate) const fn best() -> Self {
        Self {
            exact: true,
            use_subtract_green: true,
            predictor: PredictorStrategy::TiledFull,
            use_cross_color: true,
            use_color_indexing: true,
            max_cache_bits: MAX_COLOR_CACHE_BITS,
            use_meta_huffman: true,
            meta_huffman_bits: None,
            meta_huffman_max_tiles: 1024,
            lz77_chain_depth: 64,
            use_box_lz77: true,
            dp_iterations: 2,
            dp_chain_depth: 48,
            crunch: CrunchMode::MultiConfig,
            extra_crunch_candidates: true,
        }
    }

    /// Maps public [`EncoderParams`] onto an internal [`EncodeConfig`].
    ///
    /// The preset selects search strategy and budgets; each orthogonal feature flag and
    /// `max_color_cache_bits` strictly constrains or disables that VP8L format feature.
    pub(crate) const fn from_params(params: EncoderParams) -> Self {
        let mut cfg = match params.lossless_preset {
            LosslessPreset::Fastest => Self::fastest(),
            LosslessPreset::Fast => Self::fast(),
            LosslessPreset::Balanced => Self::balanced(),
            LosslessPreset::High => Self::high(),
            LosslessPreset::Best => Self::best(),
        };
        cfg.exact = params.exact;
        if !params.use_predictor_transform {
            cfg.predictor = PredictorStrategy::Disabled;
        }
        cfg.use_subtract_green &= params.use_subtract_green_transform;
        cfg.use_cross_color &= params.use_color_transform;
        cfg.use_color_indexing &= params.use_color_indexing_transform;
        cfg.use_meta_huffman &= params.use_meta_huffman;
        let user_cache_cap = match params.max_color_cache_bits {
            None => 0,
            Some(bits) => {
                let b = bits.get();
                if b > MAX_COLOR_CACHE_BITS {
                    MAX_COLOR_CACHE_BITS
                } else {
                    b
                }
            }
        };
        if cfg.max_cache_bits > user_cache_cap {
            cfg.max_cache_bits = user_cache_cap;
        }
        cfg
    }
}
