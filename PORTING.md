# DZETA core — Rust port contract

Reference: `C:\Users\PC MOD\Desktop\dzeta_work\dzeta-agi\src\`
(`token_field.h` is the core; the rest are its dependencies). The C++ tree is
read-only: never edit it.

## Hard rules

1. **Numeric type.** `f64` everywhere (`crate::Real`). The reference's
   `long double` is 8 bytes on MSVC, so this is not a downgrade.
2. **Formulas are ported verbatim.** Same operation order, same constants,
   same clamps and `1e-30` floors, same early returns. Do not "clean up"
   arithmetic: scoring constants were tuned against this exact code.
3. **Determinism.** Any parallel section must produce the same result for any
   worker count:
   * write only your own indices (`par_iter_mut().enumerate()`,
     `par_chunks_mut`), or
   * `into_par_iter().map(..).collect::<Vec<_>>()` (order preserving), or
   * collect per-range results and merge **in range order**, never in
     completion order.
   Never use a parallel float reduction (`.sum()`, `.reduce()`) for anything
   that feeds a comparison.
4. **No new dependencies.** Only `rayon` (already present) and `std`.
5. **`unsafe`** only in `simd.rs`.
6. **Errors** are `crate::Result<T>` (`DzetaError`), messages mirror the C++
   `std::runtime_error` text.
7. **File ownership.** Each agent writes only its assigned file. Shared types
   and `field/mod.rs` belong to the integrator.

## Module map

| Rust file | C++ source |
|---|---|
| `cx.rs`, `hash.rs`, `rng.rs`, `threads.rs` | primitives (done) |
| `zeros.rs`, `zeta.rs` | `zeta_zeros.h`, `zeta_rhythm.h` |
| `tokens.rs`, `adaptive.rs`, `code_memory.rs` | `sat.h`, `adaptive_tokenizer.h`, `code_memory.h` |
| `field_state.rs` | `field_state.h` |
| `simd.rs` | AVX2 kernels |
| `field/mod.rs` | constructor, knobs, accessors |
| `field/oscillator.rs` | `TokenOscillator`, `ContextPrototype`, `embed*` |
| `field/signature.rs` | `token_field.h:2415-2601` |
| `field/geometry.rs` | `token_field.h:2588-2980` |
| `field/similarity.rs` | static kernels |
| `field/learn.rs` | `token_field.h:264-420`, `3460-3703` |
| `field/generate.rs` | `token_field.h:422-1474` |
| `field/persist.rs` | `token_field.h:1623-2236` |
| `field/query.rs` | `token_field.h:1491-1566`, `2384-2413` |

## Available API (already implemented)

`crate::cx`: `Cx` (`re`, `im`, `ZERO`, `ONE`, `norm()`, `abs()`, `arg()`,
`conj()`, `from_polar`, ops), `conjugate_multiply(l, r)`.

`crate::simd`: `norm_sq_complex`, `norm_sq_real`, `dot_real`, `conj_dot`,
`normalized_complex_similarity`, `normalized_cosine`.

`crate::threads`: `run_ranges(items, workers, Fn(begin, end))`,
`range_partition`, `effective_workers`, `parallel_dim`.

`crate::field::Field` inherent helpers (`field/similarity.rs`):
`complex_norm`, `complex_vector_norm`, `real_vector_norm`,
`normalize_complex`, `normalize_real`, `complex_loss`, `complex_similarity`,
`normalized_complex_similarity`, `cosine`, `normalized_cosine`,
`cosine_cached`, `complex_similarity_cached`, `spectral_bridge_into`,
`apply_bridge`, `projected_bridge_similarity`, `mix_negative_key`,
`mix_negative_padic`, `repel_from`, `subtract_complex_projection`,
`subtract_real_projection`, `calculate_normalized_entropy`, `random_unit`,
`centered_noise`, `add_complex_noise`, `add_real_noise`,
`context_tail_hashes`, `lexical_tail`, `tail_overlap`.

`Field` fields (`pub(crate)`, same names as C++ members, trailing `_` dropped):
`max_osc`, `dim`, `thread_count`, `parallel_min_dimensions`, `steps`,
`zeta_basis`, `seed_primes`, `seed_theta`, `seed_energy`, `seed_padic_log`,
`seed_prime_phase`, `rng` (`Mt19937_64`), `learning_rate`,
`generation_temperature`, `contrastive_rate`, `contrastive_margin`,
`contrastive_strength`, `update_probability`, `update_noise`,
`random_init_scale`, `dimension_interference`, `contrast_beta`,
`contrast_floor`, `surprise_floor`, `max_prototypes_per_token`,
`max_hard_negatives`, `max_context_tokens`, `contrastive_period`,
`total_observations`, `contrastive_updates`, `loss_updates`, `loss_ema`,
`oscs`, `token_index`.

`crate::tokens`: `tokenize_query`, `is_subword_continuation`,
`is_structural_token`, `subword_surface`, `append_query_runs`.
`crate::code_memory::tokenize_code(text, max_tokens)`.
`crate::field_state`: `field_token_wave(token, out)`,
`FieldWaveAccumulator`, `field_impulse_signature`.
`crate::hash`: `stable_hash`, `splitmix64`. `crate::zeta`, `crate::zeros`.

## Verification

`cargo test -p dzeta-core` must stay green. Every module ships unit tests for
its own contracts (thresholds, clamps, round-trips), not for trivia.
