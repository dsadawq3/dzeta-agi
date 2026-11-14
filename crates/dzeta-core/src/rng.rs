//! `std::mt19937_64` reimplementation (MT19937-64, Matsumoto & Nishimura 2000).
//!
//! Rust's `rand` crates do not ship MT19937-64, and the model file stores the
//! engine state as the C++ stream operators write it (312 state words followed
//! by the index), so the engine has to be bit-exact here.

use std::time::{SystemTime, UNIX_EPOCH};

const NN: usize = 312;
const MM: usize = 156;
const MATRIX_A: u64 = 0xB502_6F5A_A966_19E9;
const UPPER_MASK: u64 = 0xFFFF_FFFF_8000_0000;
const LOWER_MASK: u64 = 0x7FFF_FFFF;
const INIT_MULTIPLIER: u64 = 6_364_136_223_846_793_005;
const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;

/// 64-bit Mersenne Twister, drop-in for `std::mt19937_64`.
#[derive(Clone)]
pub struct Mt19937_64 {
    mt: [u64; NN],
    index: usize,
}

impl Mt19937_64 {
    /// Seeds exactly like the standard engine's `seed(value)`.
    pub fn new(seed: u64) -> Self {
        let mut engine = Mt19937_64 {
            mt: [0u64; NN],
            index: NN,
        };
        engine.mt[0] = seed;
        for i in 1..NN {
            let previous = engine.mt[i - 1];
            engine.mt[i] = INIT_MULTIPLIER
                .wrapping_mul(previous ^ (previous >> 62))
                .wrapping_add(i as u64);
        }
        engine
    }

    fn twist(&mut self) {
        for i in 0..NN {
            let x = (self.mt[i] & UPPER_MASK) | (self.mt[(i + 1) % NN] & LOWER_MASK);
            let mut xa = x >> 1;
            if x & 1 != 0 {
                xa ^= MATRIX_A;
            }
            self.mt[i] = self.mt[(i + MM) % NN] ^ xa;
        }
        self.index = 0;
    }

    /// Raw 64-bit output with the standard tempering.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        if self.index >= NN {
            self.twist();
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= (y >> 29) & 0x5555_5555_5555_5555;
        y ^= (y << 17) & 0x71D6_7FFF_EDA6_0000;
        y ^= (y << 37) & 0xFFF7_EEE0_0000_0000;
        y ^= y >> 43;
        y
    }

    /// One draw in `[0, 1)`, matching the reference's
    /// `std::generate_canonical<double, 53>` on a 64-bit engine (a single draw
    /// scaled by 2^-64).
    #[inline]
    pub fn canonical_f64(&mut self) -> f64 {
        (self.next_u64() as f64) / TWO_POW_64
    }

    /// Uniform value in `[0, bound)`, the shape `uniform_real_distribution`
    /// takes at the one sampling site in `forward()`.
    #[inline]
    pub fn uniform_below(&mut self, bound: f64) -> f64 {
        self.canonical_f64() * bound
    }

    /// Centered noise in `[-1, 1)`, the reference `centered_noise()`.
    #[inline]
    pub fn centered(&mut self) -> f64 {
        2.0 * self.canonical_f64() - 1.0
    }

    /// Current state words plus the read index.
    pub fn state_words(&self) -> (&[u64; NN], usize) {
        (&self.mt, self.index)
    }

    /// Rebuilds an engine from stored state words and index.
    pub fn from_state_words(words: [u64; NN], index: usize) -> Self {
        Mt19937_64 {
            mt: words,
            index: index.min(NN),
        }
    }

    /// Serializes as the C++ stream writer does: every state word, then the
    /// index, separated by single spaces.
    pub fn write_state(&self) -> String {
        let mut out = String::with_capacity(NN * 21 + 4);
        for (i, word) in self.mt.iter().enumerate() {
            if i != 0 {
                out.push(' ');
            }
            out.push_str(&word.to_string());
        }
        out.push(' ');
        out.push_str(&self.index.to_string());
        out
    }

    /// Parses the C++ stream layout. Returns `None` if the payload is not a
    /// full 312-word state, so callers can fall back to an entropy seed.
    pub fn parse_state(text: &str) -> Option<Self> {
        let mut words = [0u64; NN];
        let mut count = 0usize;
        let mut index = NN;
        for token in text.split_whitespace() {
            if count < NN {
                words[count] = token.parse::<u64>().ok()?;
                count += 1;
            } else {
                index = token.parse::<usize>().ok()?;
                break;
            }
        }
        if count != NN {
            return None;
        }
        Some(Mt19937_64 {
            mt: words,
            index: index.min(NN),
        })
    }
}

/// Non-deterministic seed for `Field::new(.., 0)`, mirroring the reference's
/// mix of wall clock, process identity and a monotonic counter.
pub fn entropy_seed() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let spin = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut state = nanos
        ^ (u64::from(std::process::id()) << 32)
        ^ spin.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut first = super::hash::splitmix64(&mut state);
    let second = super::hash::splitmix64(&mut state);
    first ^= second.rotate_left(17);
    first
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_reference_sequence() {
        // Values produced by C++ `std::mt19937_64(5489)`.
        let mut engine = Mt19937_64::new(5489);
        assert_eq!(engine.next_u64(), 14_514_284_786_278_117_030);
        assert_eq!(engine.next_u64(), 4_620_546_740_167_642_908);
        assert_eq!(engine.next_u64(), 13_109_570_281_517_897_720);
        assert_eq!(engine.next_u64(), 17_462_938_647_148_434_322);
    }

    #[test]
    fn state_round_trip() {
        let mut engine = Mt19937_64::new(777);
        for _ in 0..1000 {
            engine.next_u64();
        }
        let text = engine.write_state();
        let mut restored = Mt19937_64::parse_state(&text).expect("state parses");
        for _ in 0..64 {
            assert_eq!(engine.next_u64(), restored.next_u64());
        }
    }

    #[test]
    fn canonical_is_in_range() {
        let mut engine = Mt19937_64::new(1);
        for _ in 0..10_000 {
            let v = engine.canonical_f64();
            assert!((0.0..1.0).contains(&v), "v = {v}");
        }
    }
}
