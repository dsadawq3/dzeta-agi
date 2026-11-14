//! Stable 64-bit hashes shared by the tokenizer, context tails and
//! dimensional-interference seeding.
//!
//! Both functions reproduce the reference byte-for-byte (FNV-1a 64 and
//! SplitMix64), which keeps learned context tails comparable with models
//! written by the C++ build.

/// FNV-1a 64-bit over the UTF-8 bytes of `text`.
#[inline]
pub fn stable_hash(text: impl AsRef<[u8]>) -> u64 {
    let mut hash: u64 = 1_469_598_103_934_665_603;
    for &ch in text.as_ref() {
        hash ^= u64::from(ch);
        hash = hash.wrapping_mul(1_099_511_628_211);
    }
    hash
}

/// SplitMix64 step. Advances `state` and returns the mixed value.
#[inline]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_matches_reference_vector() {
        // The reference calls this FNV-1a but uses the 19-digit basis
        // 1469598103934665603 (the canonical constant has one more digit),
        // so the port keeps that value verbatim.
        assert_eq!(stable_hash("a"), 4_953_267_810_257_967_366);
        assert_eq!(stable_hash(""), 1_469_598_103_934_665_603);
    }

    #[test]
    fn splitmix_is_reproducible() {
        let mut a = 777u64;
        let mut b = 777u64;
        for _ in 0..16 {
            assert_eq!(splitmix64(&mut a), splitmix64(&mut b));
        }
    }
}
