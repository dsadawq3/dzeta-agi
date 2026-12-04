# DZETA AGI — Rust core

A CPU-first spectral oscillator field, ported from the C++20 reference
(`token_field.h` and friends) to Rust: same mathematics, same model files, same
generated text — plus an optional Vulkan compute path for the AMD RX 580.

The C++ tree stays untouched in its own repository; this workspace is a
from-scratch reimplementation with typed structures, `Result`-based I/O, Rayon
instead of a hand-rolled thread pool, and wgpu kernels for the parts that are
memory-bound.

```
crates/dzeta-core   tokenizer, wave signatures, learning, generation,
                    persistence, introspection, optional GPU hooks
crates/dzeta-cli    `dzeta` binary: train / generate / inspect / bench / parity-dump
crates/dzeta-gpu    wgpu compute kernels (Vulkan/DX12)
tools/parity        C++ dumper + diff harness (cross-language regression)
tools/bench         C++ reference benchmark
tools/gpu-*         GPU measurement harnesses behind the kernel shapes
docs/               kernel and harness notes, porting contract
```

No dependencies beyond `rayon` (and `wgpu` only when the `gpu` feature is on).
`unsafe` appears only in the AVX2 kernels.

## Status

| | |
|---|---|
| Rust port | 13k lines, 106 unit + 13 integration tests ported from the C++ suite |
| C++ parity | `tools/parity/run_parity.sh` → PASS (40 lines, 1e-9) |
| Real model | `dzeta_tinystories_v3`, 4305 oscillators, dim 2048 |
| Greedy output | token-for-token identical to the C++ build |
| Sampled output | identical at temperature 0.30 (MT19937-64 state round-trips) |
| CPU speed | 61.3 ms/token (16 tok/s), 20 threads |
| GPU speed | 13.4 ms/token (74 tok/s) on an RX 580, Vulkan |
| GPU parity | exact at 8 tokens, diverges on long runs (see below) |

## Quick start

```bash
cargo build --release
cargo test

# train for 60 seconds and save
dzeta train --corpus corpus.txt --seconds 60 --save-model model.dzeta.bin

# continue a prompt
dzeta generate --load-model model.dzeta.bin --prompt "the little robot" --tokens 32

# model stats, top tokens, links, prompt outputs
dzeta inspect --model model.dzeta.bin --top 20 --prompt "red apple"

# milliseconds per token
dzeta bench --load-model model.dzeta.bin --tokens 32 --repeat 5
```

Batch mode loads the model once instead of once per prompt:

```bash
dzeta generate --load-model model.dzeta.bin --prompts prompts.txt --tokens 16 --json
dzeta bench    --load-model model.dzeta.bin --prompts prompts.txt --tokens 16
```

Ten prompts, 16 tokens each, one process: CPU 22.5 s vs 36.9 s as separate
invocations; GPU 8.8 s vs 50.9 s (steady state ~0.4 s per prompt).

GPU path:

```bash
cargo build --release -p dzeta-cli --features gpu
DZETA_GPU=1 dzeta bench --load-model model.dzeta.bin --tokens 32 --repeat 5
```

Set `DZETA_PROFILE=1` for the per-phase millisecond breakdown of `forward()`.
`DZETA_GPU_BACKEND=dx12|vulkan` picks the backend (Vulkan is ~20% faster here).

## Model compatibility

* v2 (exact) and v3 (int16 max-abs quantized, `--save-compact`) are both read.
* Floating-point scalars on disk are `long double` payloads: 16 bytes from a
  GCC/MinGW build (x87 80-bit + padding), 8 from MSVC. The reader detects the
  width from the header and saves in the detected width (16 by default).
* A Rust save produces a byte-identical header for the same field, checked in
  the test suite against a real 335 MB model.
* Models trained by the C++ build load and generate identical tokens.

## Verification

```
cargo test                              106 unit + 13 integration, all green
cargo test -p dzeta-gpu                 15 kernel tests, full-array vs f64
tools/parity/run_parity.sh              PASS: 40 lines, tolerance 1e-9
```

The parity harness trains the same fixed corpus in both implementations and
compares pass counters, losses, token summaries, nearest-token links, three
generations and the saved model size. Scores agree to ~3e-13 relative (ULP drift
from the reference's `long double` wave accumulators); the generated token
sequences agree exactly.

Beyond the harness, greedy generation on the 4305-oscillator TinyStories model is
token-for-token identical to C++, sampled generation matches at temperature
0.30, and `learn()` counters, per-token `strength` and `error_ema` match an
MSVC build to the last digits (`mean_loss` within 2 ULP).

## Performance notes

Per token the scorer must compare the running state against every candidate:
4305 candidates x (4 complex + 2 real vectors) = 352 MB of reads at dim 2048.
At the card's measured 190-204 GB/s that is a 1.76 ms floor for a single stream
(570 tokens/s), and the current 13.4 ms is that floor plus the CPU glue
(rollout, inhibition, state reseed, formula).

Measured alternatives, all in `docs/`:

* int8 prefilter on keys (0.295 ms) + exact f32 re-rank of the top-64
  (0.028 ms) — 99.2% of the f64 top-64 retained, 100% after re-rank;
* int8 full pass: 0.574 ms (1743 tokens/s), but i32 is quarter rate on Polaris
  and batching makes it worse (S=8 collapses to 520 tokens/s);
* batching the f32 kernel: S=8 is the ceiling, ~1.3k tokens/s for the dot stage.

Roadmap: GPU-resident step (prefilter + formula + rollout + inhibition +
reseed in one command buffer), then a batched forward for throughput.

### Known limitation: the GPU path is approximate

The GPU kernels accumulate in f32; the CPU path is f64. Measured with
`tools/model-parity` on real models (`docs/model-parity.md`):

| model | temperature | exact runs (8) | first divergence |
|---|---|---|---|
| tinystories | 0.00 | 5/8 | token 33 |
| tinystories | 0.30 | 5/8 | token 39 |
| mbpp | 0.00 | 5/8 | token 23 |
| mbpp | 0.30 | 4/8 | token 23 |

Every 8-token run matches exactly (16/16 per model); the divergence appears
only on 40-token generations, where a 5.7e-6 dot-product error is enough to
flip an argmax between near-equal candidates. Both paths are deterministic and
reproducible, so this is precision loss, not flakiness. The fix in progress is
compensated (double-single) accumulation in the GPU kernels, which doubles
memory traffic and costs roughly 2 ms per token; until then treat GPU output as
an approximation of the CPU reference, or run with `DZETA_GPU` unset when exact
parity matters.

## Docs

* [`docs/gpu-core.md`](docs/gpu-core.md) — the production scorer/GPCC kernels
* [`docs/gpu-probe.md`](docs/gpu-probe.md) — bandwidth and shape measurements
* [`docs/gpu-batch.md`](docs/gpu-batch.md) — batching study and its ceiling
* [`docs/gpu-quant.md`](docs/gpu-quant.md) — int8 and ranking fidelity
* [`docs/parity.md`](docs/parity.md) — cross-language harness against C++
* [`docs/model-parity.md`](docs/model-parity.md) — CPU vs GPU generation matrix
* [`PORTING.md`](PORTING.md) — the porting contract used while writing this

## License

MIT, as the original project.
