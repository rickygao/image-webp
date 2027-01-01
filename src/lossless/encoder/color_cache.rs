//! RFC 9649 VP8L Color Cache and adaptive cache-size selection.

/// Maximum valid VP8L color cache size in bits (`1..=11`; `0` disables the cache).
pub(crate) const MAX_COLOR_CACHE_BITS: u8 = 11;

/// Multiplicative hash constant defined in RFC 9649 Section 3.4.3.
const COLOR_CACHE_HASH_MUL: u32 = 0x1e35_a7bd;

/// Tracks recently seen packed `0xAARRGGBB` pixels for VP8L color-cache coding.
///
/// Each slot holds `Option<u32>` so uninitialized slots (`None`) can never match `Some(0)`,
/// ensuring identical decoding across both `image-webp` and `libwebp`.
#[derive(Clone, Debug)]
pub(crate) struct ColorCache {
    bits: u8,
    slots: Vec<Option<u32>>,
}

impl ColorCache {
    /// Creates a new empty color cache with `1 << bits` slots (`1..=11`).
    pub(crate) fn new(bits: u8) -> Self {
        assert!((1..=MAX_COLOR_CACHE_BITS).contains(&bits));
        Self {
            bits,
            slots: vec![None; 1usize << bits],
        }
    }

    /// Resets the cache to empty, resizing if `bits` changed.
    pub(crate) fn reset(&mut self, bits: u8) {
        assert!((1..=MAX_COLOR_CACHE_BITS).contains(&bits));
        self.bits = bits;
        self.slots.resize(1usize << bits, None);
        self.slots.fill(None);
    }

    /// Computes the RFC 9649 color cache slot index for packed `0xAARRGGBB` pixel `argb`.
    #[inline]
    pub(crate) const fn hash(argb: u32, bits: u8) -> usize {
        (argb.wrapping_mul(COLOR_CACHE_HASH_MUL) >> (32 - bits)) as usize
    }

    /// Inserts `argb` into its hash slot.
    #[inline]
    pub(crate) fn insert(&mut self, argb: u32) {
        let idx = Self::hash(argb, self.bits);
        self.slots[idx] = Some(argb);
    }

    /// Inserts a slice of pixels in stream order.
    #[inline]
    pub(crate) fn insert_slice(&mut self, pixels: &[u32]) {
        for &argb in pixels {
            self.insert(argb);
        }
    }

    /// Inserts pixels emitted by a backward copy `(pos, len, dist)` into the cache.
    ///
    /// Overlapping copies (`len >= dist`) repeat `argb[pos - dist .. pos]`, which was already
    /// inserted in raster order immediately prior to `pos`. Full periods are idempotent on the
    /// cache state, so only the trailing `rem = len % dist` pixels can update any slot.
    #[inline]
    pub(crate) fn insert_copy(&mut self, argb: &[u32], pos: usize, len: usize, dist: usize) {
        if len >= dist {
            let rem = len % dist;
            if rem > 0 {
                self.insert_slice(&argb[pos + len - rem..pos + len]);
            }
        } else {
            self.insert_slice(&argb[pos..pos + len]);
        }
    }

    /// Returns `Some(slot_index)` if `argb` is already stored in its initialized slot;
    /// otherwise inserts `argb` into that slot and returns `None` (single hash & slot access).
    #[inline]
    pub(crate) fn lookup_or_insert(&mut self, argb: u32) -> Option<u16> {
        let idx = Self::hash(argb, self.bits);
        let slot = &mut self.slots[idx];
        if *slot == Some(argb) {
            Some(idx as u16)
        } else {
            *slot = Some(argb);
            None
        }
    }

    /// Returns `Some(slot_index)` if `argb` is currently stored in an initialized cache slot.
    #[cfg(test)]
    #[inline]
    pub(crate) fn lookup(&self, argb: u32) -> Option<u16> {
        let idx = Self::hash(argb, self.bits);
        (self.slots[idx] == Some(argb)).then_some(idx as u16)
    }

    /// Reads the raw slot state for test verification without duplicating cache logic.
    #[cfg(test)]
    pub(crate) fn slot(&self, idx: u16) -> Option<u32> {
        self.slots[usize::from(idx)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uninitialized_zero_slot_is_never_matched() {
        for bits in 1..=MAX_COLOR_CACHE_BITS {
            let mut cache = ColorCache::new(bits);
            // Slot 0 contains 0 initially, but must NOT match before 0 is actually inserted.
            assert_eq!(ColorCache::hash(0, bits), 0);
            assert_eq!(cache.lookup(0), None);

            // Once 0 is inserted, lookup succeeds.
            cache.insert(0);
            assert_eq!(cache.lookup(0), Some(0));

            // Resetting clears initialized state again.
            cache.reset(bits);
            assert_eq!(cache.lookup(0), None);
        }
    }

    #[test]
    fn hash_matches_rfc_formula_and_eviction_overwrites_slot() {
        let mut cache = ColorCache::new(4);
        let c1 = 0xff11_2233u32;
        let idx1 = ColorCache::hash(c1, 4);
        assert!(idx1 < 16);
        assert_eq!(cache.lookup(c1), None);

        cache.insert(c1);
        assert_eq!(cache.lookup(c1), Some(idx1 as u16));

        // Find a distinct color colliding with the same 4-bit slot.
        let c2 = (1u32..1000)
            .map(|k| 0xff00_0000 | k)
            .find(|&c| c != c1 && ColorCache::hash(c, 4) == idx1)
            .expect("must find 4-bit hash collision");

        assert_eq!(cache.lookup(c2), None);
        cache.insert(c2);
        assert_eq!(cache.lookup(c1), None);
        assert_eq!(cache.lookup(c2), Some(idx1 as u16));
    }
}
