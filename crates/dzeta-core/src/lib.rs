//! DZETA core — Rust port of the header-only C++20 reference
//! (`src/token_field.h` and friends).
//!
//! Design contract (see `PORTING.md` at the workspace root):
//! * All arithmetic is `f64`. The reference's `long double` is 8 bytes on
//!   MSVC, so the on-disk v2 model layout and the hot-path numerics coincide.
//! * Parallelism never changes a result: every parallel section partitions a
//!   read-only input and writes disjoint outputs.
//! * The model file format is byte-compatible with the C++ build (v2 exact,
//!   v3 int16-maxabs quantized).
//! * `unsafe` is confined to `simd` (AVX2/FMA intrinsics).

pub mod adaptive;
pub mod code_memory;
pub mod cx;
pub mod error;
pub mod field;
pub mod field_state;
pub mod handle;
pub mod hash;
pub mod primes;
pub mod profile;
pub mod rng;
pub mod sat;
pub mod simd;
pub mod threads;
pub mod tokens;
pub mod zeta;
pub mod zeros;

/// Scalar type used by every field vector and every model payload.
pub type Real = f64;

pub use cx::Cx;
pub use code_memory::{format_code_tokens, tokenize_code};
pub use error::{DzetaError, Result};
pub use field::{Field, TokenLink, TokenSummary};
pub use field::signature::padic_norm;
pub use hash::{splitmix64, stable_hash};
pub use rng::Mt19937_64;
pub use tokens::is_subword_continuation;
pub use zeta::{wrap_phase, DZETA_PI, DZETA_TWO_PI};
pub use zeros::{zeta_zero, zeta_zero_count};
