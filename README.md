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

## GPU acceleration (optional)

Build with the `gpu` feature and set `DZETA_GPU=1`:

```bash
cargo build --release -p dzeta-cli --features gpu
DZETA_GPU=1 dzeta bench --load-model model.dzeta.bin --tokens 32 --repeat 5
```

The card computes the seven per-candidate dot products (and the GPCC scan and
accumulation); the CPU keeps the scoring formula, the rollout, sampling, state
updates and persistence. Requires Vulkan (`dx12` works too, ~20% slower);
`DZETA_GPU_BACKEND=vulkan|dx12` forces a backend. Without the feature the
crate has no wgpu dependency at all.

Measured on an RX 580 (`dzeta_tinystories_v3`, dim 2048, 4305 oscillators,
greedy, 20 threads):

| | ms/token | tokens/s |
|---|---|---|
| CPU | 61.3 | 16 |
| CPU, earlier build before the GPU hooks | 54 | 18 |
| **GPU (Vulkan)** | **13.4** | **74** |

Generated text is identical to the CPU path on both greedy and temperature
0.30 runs of 32 tokens, despite the f32 dots (max 5.7e-6 relative error,
verified over the whole 4305 x 7 output matrix).

Where the 13.4 ms goes per token on the GPU path: scoring + rollout +
inhibition 5.6 ms (2.2 of it GPU), GPCC 1.8 ms (0.9 GPU), state reseed 1.5 ms,
the rest is one-time geometry/statics amortised over the run. Every GPU call
costs a fixed ~0.22 ms round trip (three calls per token), which sets the floor
for the current split. Moving the rollout and inhibition dots to the card is
the next step; a batched variant is capped around 1.3k tokens/s on this GPU by
L2 re-reads (measured in `tools/gpu-batch`).

## Determinism and threading

Every parallel section partitions a read-only input and writes disjoint output,
so a result never depends on the worker count: 1 thread and 20 threads produce
bit-identical fields and outputs. `Field::set_thread_count(1)` forces the
serial paths; any value above 1 enables Rayon's pool. The reference caps the
pool at exactly that many workers — this port lets Rayon size it, which is the
one intentional divergence (results are unaffected).

## License

MIT, as the original project.
