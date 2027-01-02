//! Internal VP8L encoder configuration.

use super::color_cache::MAX_COLOR_CACHE_BITS;
use super::EncoderParams;

/// Internal algorithm switches controlling the VP8L encoder pipeline.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct EncodeConfig {
    pub(crate) use_predictor: bool,
    pub(crate) max_cache_bits: u8,
    pub(crate) use_meta_huffman: bool,
    pub(crate) meta_huffman_bits: Option<u8>,
    pub(crate) meta_huffman_target_max_tiles: usize,
    pub(crate) lz77_chain_depth: usize,
}

impl EncodeConfig {
    #[cfg(test)]
    pub(crate) const fn fastest() -> Self {
        Self {
            use_predictor: false,
            max_cache_bits: 0,
            use_meta_huffman: false,
            meta_huffman_bits: None,
            meta_huffman_target_max_tiles: 0,
            lz77_chain_depth: 0,
        }
    }

    pub(crate) const fn balanced() -> Self {
        Self {
            use_predictor: true,
            max_cache_bits: MAX_COLOR_CACHE_BITS,
            use_meta_huffman: true,
            meta_huffman_bits: None,
            meta_huffman_target_max_tiles: 256,
            lz77_chain_depth: 32,
        }
    }

    pub(crate) const fn from_params(params: EncoderParams) -> Self {
        let mut cfg = Self::balanced();
        cfg.use_predictor = params.use_predictor_transform;
        cfg
    }
}
