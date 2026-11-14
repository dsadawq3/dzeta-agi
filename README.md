# DZETA AGI — Rust core

A CPU-first spectral oscillator field, ported from the C++20 reference
(`token_field.h` and friends) to Rust with the same numerics, the same model
files and the same generation behaviour.

The C++ tree stays untouched in the original repository; this workspace is a
from-scratch reimplementation of the same algorithm with typed structures,
`Result`-based I/O and Rayon instead of a hand-rolled thread pool.

## What is inside

```
crates/dzeta-core   the field: tokenizer, wave signatures, learning, generation,
                    persistence, introspection
crates/dzeta-cli    `dzeta` binary: train / generate / inspect / bench / parity-dump
tools/parity        C++ dumper + diff harness (cross-language regression)
tools/bench         C++ reference benchmark for the speed comparison
```

No dependencies beyond `rayon`. `unsafe` appears only in the AVX2 kernels.

## Build and run

```bash
cargo build --release
cargo test                       # 106 unit + 13 integration tests

# train from a corpus for 60 seconds
dzeta train --corpus corpus.txt --seconds 60 --save-model model.dzeta.bin

# continue a prompt
dzeta generate --load-model model.dzeta.bin --prompt "the little robot" --tokens 32

# model stats, top tokens, links, prompt outputs
dzeta inspect --model model.dzeta.bin --top 20 --prompt "red apple"

# milliseconds per token on a saved model
dzeta bench --load-model model.dzeta.bin --tokens 32 --repeat 5
```

`dzeta train --help` lists every flag; they mirror the C++ `dzeta_train_smoke`
one-for-one.

## Model compatibility

* v2 (exact) and v3 (int16 max-abs quantized, `--save-compact`) are both read.
* Floating-point scalars on disk are `long double` payloads. A GCC/MinGW build
  writes 16 bytes each (x87 80-bit + padding), an MSVC build writes 8. The
  reader detects the width from the header values, and saves in the detected
  width (16 by default, `save_model_with_width` overrides).
* The header a Rust save produces is byte-identical to the C++ one for the same
  field, which the test suite checks against a real 335 MB model.
* Models trained by the C++ build load and generate identical tokens.

## Verification

```
cargo test                             106 unit + 13 integration, all green
tools/parity/run_parity.sh             PASS: 40 lines, tolerance 1e-9
```

The parity harness trains the same fixed corpus in both implementations and
compares pass counters, losses, token summaries, nearest-token links, three
generations and the saved model size. Scores agree to ~3e-13 relative (ULP
drift from `long double` wave accumulators in the reference), while the
generated token sequences agree exactly.

Beyond the harness:

* greedy (temperature 0) generation on the 4305-oscillator TinyStories model is
  token-for-token identical to the C++ build;
* sampled generation at temperature 0.30 is identical too, because the MT19937-64
  state is persisted and restored with the engine's own stream format;
* `learn()` counters, per-token `strength` and `error_ema` match an MSVC build
  to the last digits, with `mean_loss` within 2 ULP.

## Performance

Same machine, same model (`dzeta_tinystories_v3`, dim 2048, 4305 oscillators),
greedy decoding, C++ built with `g++ -O3 -march=native -DDZETA_NATIVE_SIMD=1`:

| | C++ reference | Rust port |
|---|---|---|
| model load | 3.43 s | 0.83 s |
| 4 threads, ms/token | 95.5 | 58.1 |
| 20 threads, ms/token | 59.6 | 54.3 |

Both builds plateau around 20 threads: the remaining cost is memory traffic,
not arithmetic — per token the scorer reads every candidate's key vectors
several times (~0.8 GB), and GPCC adds two more full passes. Fusing those passes
(or keeping candidate vectors in a packed, cache-friendly layout) is the next
optimisation, not more threads.

Set `DZETA_PROFILE=1` to print the per-phase millisecond breakdown of a
`forward()` call to stderr.

## Determinism and threading

Every parallel section partitions a read-only input and writes disjoint output,
so a result never depends on the worker count: 1 thread and 20 threads produce
bit-identical fields and outputs. `Field::set_thread_count(1)` forces the
serial paths; any value above 1 enables Rayon's pool. The reference caps the
pool at exactly that many workers — this port lets Rayon size it, which is the
one intentional divergence (results are unaffected).

## License

MIT, as the original project.
