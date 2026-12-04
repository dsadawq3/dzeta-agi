# int8 quantization and batching on the RX 580

Measured on the DZETA workload: 4305 candidates x dim 2048, Vulkan via wgpu 30,
driver 30.0.15021. The question was whether int8 storage and batching reach
2-4k tokens/s.

## Verdict

Yes for int8 as a **prefilter**, no for int8 + batching as a full scorer.

The floor before any kernel runs: one pass over the six candidate tensors in
int8 is 88.17 MB; at 190 GB/s that is 0.464 ms per token, i.e. 2155 tokens/s in
the best case. The best measured shape is 0.574 ms / 154 GB/s / 1743 tokens/s,
which is 81% of that floor.

Batching does not help on this card: S=4 costs 2.764 ms per pass = 0.691 ms per
token (1447 tokens/s, 17% worse than S=1), S=8 collapses to 520 tokens/s
because 96 i32 accumulators spill.

## Measured shapes

| shape | S | ms/pass | GB/s | tokens/s |
|---|---|---|---|---|
| single, T=1, 64 threads, grid 4305 | 1 | **0.574** | **154** | **1743** |
| single, T=2, 128 threads | 1 | 0.605 | 146 | 1653 |
| single, T=4, 256 threads | 1 | 0.787 | 112 | 1270 |
| batched, T=1 | 4 | 2.764 | 31.9 | 1447 |
| batched, T=1 | 8 | 15.387 | 5.7 | 520 |
| key-only scan (hard negatives) | - | **0.295** | 60 | - |
| GPCC accumulate | - | 0.545 | 32 | - |

Best run out of nine: 0.565 ms / 1771 tokens/s.

## Hardware findings

1. **int32 multiply is quarter rate on Polaris and MAD24 cannot be enabled.**
   The same 4.52e9 MAD costs 0.53 TMAD/s in i32, 0.55 in masked u24 and 2.15 in
   f32; the `& 255u` mask does not talk the driver into a 24-bit path. int8
   saves bytes, not arithmetic, so the win over f32 is 3-4x rather than 8x.
2. **There is nothing for batching to amortize.** Candidate tensors are already
   read exactly once per token, so S states divide the same stream by S while
   multiplying the arithmetic by S and putting 12*S accumulators in registers.
3. **The LDS tree is not free.** A kernel that only does the 12-field tree on
   256 threads (no reads at all) costs 0.76 ms, as much as the whole 64-thread
   kernel; 48 B per thread is 12 KB per workgroup, five workgroups per CU and
   eight-way bank conflicts.
4. **The driver occasionally corrupts integer sums too.** With 12 KB of shared
   memory and 128/256 threads, one run in five corrupted 25-264 of 30135 values;
   at 3-6 KB none. The same binary was correct in one run and wrong in the next,
   so every configuration here is verified over five runs.
5. **Subgroups are advertised and unavailable.** The adapter reports
   `SUBGROUP=true`, wgpu accepts the feature, naga refuses:
   `the 'subgroups' enable-extension is not yet supported`.

## Quantization and ranking quality

Per-element dequantization error: mean 1.97e-3, worst 3.94e-3 of max-abs.
Dot-product error against f64: rms 4.4-4.5e-3 for complex tensors, 9.8e-3 for
GPCC (worst "relative" values are 17-34% on components near zero).

Ranking over 200 states: the int8 top-64 contains **63.5 of 64 f64 winners
(99.2%)**, maximum displacement 9 positions; after an f32 re-rank the top-8 and
top-16 sets match 100%. The re-rank costs 5.24 MB, **0.028 ms**, 5.9% of a pass.

## What this means for the port

int8 is a prefilter, not a scorer: key-only int8 scan (0.295 ms) plus an exact
f32 re-rank of the top-64 (0.028 ms) is 0.323 ms per token for the dot stage,
with full f32 precision on the candidates that matter. Any design that scores
all 4305 candidates in int8 and keeps that ranking gives up 0.8% of the top-64
and should not be trusted with the final decision.

The GPCC accumulate kernel is honestly weak (0.545 ms / 32 GB/s): 144
workgroups with a sequential loop over candidates is a latency problem, not a
bandwidth one; the key scan with 4305 workgroups runs twice as fast for the same
stream.

Reproduce: `cd tools/gpu-quant && cargo run --release` (14 s, no warnings).
