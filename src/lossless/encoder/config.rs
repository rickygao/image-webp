//! Internal VP8L encoder configuration.

use super::color_cache::MAX_COLOR_CACHE_BITS;
use super::EncoderParams;

/// Predictor transform search strategy.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum PredictorStrategy {
    /// Predictor transform disabled.
    Disabled,
    /// Full tiled search over all 14 RFC 9649 predictor modes (`0..=13`).
    TiledFull,
}

/// Orthogonal algorithm switches controlling the VP8L encoder pipeline.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct EncodeConfig {
    pub(crate) use_subtract_green: bool,
    pub(crate) predictor: PredictorStrategy,
    pub(crate) use_cross_color: bool,
    pub(crate) use_color_indexing: bool,
    pub(crate) palette_early_exit: bool,
    pub(crate) max_cache_bits: u8,
    pub(crate) use_meta_huffman: bool,
    pub(crate) meta_huffman_bits: Option<u8>,
    pub(crate) meta_huffman_target_max_tiles: usize,
    pub(crate) lz77_chain_depth: usize,
    pub(crate) use_box_lz77: bool,
    pub(crate) dp_iterations: u8,
    pub(crate) dp_chain_depth: usize,
    pub(crate) use_multi_config_crunch: bool,
    pub(crate) extra_crunch_candidates: bool,
}

impl EncodeConfig {
    #[cfg(test)]
    pub(crate) const fn fastest() -> Self {
        Self {
            use_subtract_green: true,
            predictor: PredictorStrategy::Disabled,
            use_cross_color: false,
            use_color_indexing: true,
            palette_early_exit: true,
            max_cache_bits: 0,
            use_meta_huffman: false,
            meta_huffman_bits: None,
            meta_huffman_target_max_tiles: 0,
            lz77_chain_depth: 0,
            use_box_lz77: false,
            dp_iterations: 0,
            dp_chain_depth: 0,
            use_multi_config_crunch: false,
            extra_crunch_candidates: false,
        }
    }

    pub(crate) const fn balanced() -> Self {
        Self {
            use_subtract_green: true,
            predictor: PredictorStrategy::TiledFull,
            use_cross_color: true,
            use_color_indexing: true,
            palette_early_exit: false,
            max_cache_bits: MAX_COLOR_CACHE_BITS,
            use_meta_huffman: true,
            meta_huffman_bits: None,
            meta_huffman_target_max_tiles: 256,
            lz77_chain_depth: 32,
            use_box_lz77: true,
            dp_iterations: 0,
            dp_chain_depth: 0,
            use_multi_config_crunch: false,
            extra_crunch_candidates: false,
        }
    }

    #[cfg(test)]
    pub(crate) const fn high() -> Self {
        Self {
            use_subtract_green: true,
            predictor: PredictorStrategy::TiledFull,
            use_cross_color: true,
            use_color_indexing: true,
            palette_early_exit: false,
            max_cache_bits: MAX_COLOR_CACHE_BITS,
            use_meta_huffman: true,
            meta_huffman_bits: None,
            meta_huffman_target_max_tiles: 512,
            lz77_chain_depth: 32,
            use_box_lz77: true,
            dp_iterations: 1,
            dp_chain_depth: 16,
            use_multi_config_crunch: true,
            extra_crunch_candidates: false,
        }
    }

    #[cfg(test)]
    pub(crate) const fn best() -> Self {
        Self {
            use_subtract_green: true,
            predictor: PredictorStrategy::TiledFull,
            use_cross_color: true,
            use_color_indexing: true,
            palette_early_exit: false,
            max_cache_bits: MAX_COLOR_CACHE_BITS,
            use_meta_huffman: true,
            meta_huffman_bits: None,
            meta_huffman_target_max_tiles: 1024,
            lz77_chain_depth: 64,
            use_box_lz77: true,
            dp_iterations: 2,
            dp_chain_depth: 48,
            use_multi_config_crunch: true,
            extra_crunch_candidates: true,
        }
    }

    pub(crate) const fn from_params(params: EncoderParams) -> Self {
        let mut cfg = Self::balanced();
        if !params.use_predictor_transform {
            cfg.predictor = PredictorStrategy::Disabled;
        }
        cfg
    }
}
