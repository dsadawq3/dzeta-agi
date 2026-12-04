# gpu-batch

Does the projection from `tools/gpu-probe` hold? That README ended on a promise it
did not measure: *"a properly tiled kernel should reach roughly 0.7 to 0.9 ms per
pass"* at 32 states, i.e. 6 to 9k tokens/s, by staging states through the 64 KB of
workgroup memory instead of re-reading them from L2. This crate builds that kernel
family and measures it on the same card.

Short answer: **the projection does not hold, and on this driver it cannot be made
to hold.** The best measured shape is 0.42 ms at S=1, 1.03 ms at S=8, 5.0 ms at
S=32 and 13.8 ms at S=64, so the token rate peaks at S=8 with **1.3k tokens/s** and
then falls. The 6 to 9k was a 5x to 8x overestimate. Two things stand in the way,
and both are measured, not inferred:

1. Workgroup-memory staging *loses* to reading states straight from L2 here,
   because LDS capacity caps resident workgroups: a state tile big enough to be
   worth staging leaves 2 to 4 workgroups per CU, and the kernel becomes latency
   bound instead of bandwidth bound.
2. The driver (AMD 22.5.1, `30.0.15021.11005`, Vulkan) returns **wrong results**
   for exactly the shapes that stage through LDS at large workgroup sizes: every
   `KT_LDS=1` configuration with 512 or 1024 threads is off by 3% to 37% against
   an f64 reference, and the wide-LDS-tree baselines are off by up to 3900 values
   out of 4305. Nine configurations had to be excluded below. The 5-sample
   correctness check the probe used is too sparse to see this; this crate checks
   the whole output matrix.

## Reproduce

```
cd "C:\Users\PC MOD\Projects\dzeta-agi-rs\tools\gpu-batch"
set RUST_LOG=warn
cargo run --release
```

Roughly 3 minutes: 89 configurations, each warmed up for 250 ms of wall clock
(Polaris ramps clocks, the probe measured 15% drift otherwise) and then timed over
40 back-to-back passes in a single command buffer, so submission overhead does not
land in the per-pass number.

```
cargo run --release -- --states 1,8 --variant naive,kt     # subset
cargo run --release -- --verify-all                        # check every output value
cargo run --release -- --variant probe                     # read-path self-check
```

Diagnostics: `NAIVE_THREADS=64|128|256` and `WS_VEC4_OVERRIDE=<n>` reproduce the
driver findings in the last section.

Standalone crate on purpose: its own `[workspace]` table, so `wgpu` and `naga` never
enter the main project's dependency graph. Nothing outside this directory was
touched.

## What is measured

```
dot[s][c] = sum_j conj(state[s][j]) * key[c][j]        out[c * 64 + s] = |dot[s][c]|
```

4305 candidates x 2048 complex, keys as `vec4<f32>` (two complex per load),
states `f32` complex. One pass reads 70.5 MB of keys. A token step is 6 passes, so

```
tokens/s = S * 1000 / (6 * ms_per_pass)
```

which is the same convention the probe used (one pass advances S token steps, one
token step needs 6 passes over six tensors).

Correctness: five sampled `(candidate, state)` pairs against an f64 CPU reference
must agree to better than 1e-5 relative, and `--verify-all` additionally checks
every one of the `4305 x S` values with an absolute floor of 2e-4 so a dot near
zero cannot fake a failure. Results in the tables are from `--verify-all` runs;
`ok` in the program output means both checks passed.

## Floors

For reference, on this card: 70.5 MB of keys at the probe's measured 190 GB/s is
**0.371 ms**, and fp32 FMA at 6.17 TFLOPS costs **S x 0.011 ms**. So S=8 has 25x
ALU headroom, S=32 has none at all (0.366 ms of FMA against 0.371 ms of keys), and
anything past S=32 is compute bound before it starts.

## Variant 1 and the calibration baseline

`naive` is one workgroup per candidate with all S states as separate register
accumulators, 64 threads (one wave, see the driver section). `naive_c4` is the
probe's winning single-state layout: four candidates per workgroup, 64 threads
each, states re-read from L2 for every candidate.

| S | variant | ms/pass | GB/s | tok/s | verify |
| --- | --- | --- | --- | --- | --- |
| 1 | naive 1 cand/wg | 0.607 - 0.614 | 115 - 116 | 271 - 274 | exact |
| 1 | naive_c4 4 cand/wg | 0.407 - 0.424 | 166 - 173 | 393 - 410 | exact |
| 8 | naive 1 cand/wg | 1.181 - 1.194 | 59 - 60 | 1117 - 1129 | exact |
| 8 | naive_c4 4 cand/wg | 0.997 - 1.029 | 69 - 71 | 1296 - 1338 | exact |
| 16 | naive 1 cand/wg | 3.434 - 3.453 | 20.4 | 772 - 776 | exact |
| 32 | naive 1 cand/wg | 6.632 - 6.641 | 10.6 | 803 - 804 | exact |
| 64 | naive 1 cand/wg | 31.62 - 31.83 | 2.2 | 335 - 337 | exact |

At S=1 the probe's 0.46 ms c4 is reproduced as 0.41 ms; the difference is the
`vec4` load (the probe read `vec2`). At S=8 the naive shape has collapsed to 60 GB/s
because every candidate re-reads 8 state rows: 8 x 70.5 MB of L2 traffic per pass on
top of the 70.5 MB of keys. At S=32 the 32 register accumulators (64 VGPRs) spill and
the kernel drops to 10 GB/s, which is the probe's "register pressure beats bandwidth"
finding reproducing itself.

## Variant 2: LDS-staged, and why it loses

One candidate per workgroup, the state tile staged into workgroup memory for a
64-pair j tile, one key read per lane per tile, reduction 64 lanes wide (one wave)
so the dot order is fixed and identical every run.

| S | groups x states | thr | ms/pass | GB/s | tok/s |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 x 1 | 64 | 0.624 - 0.633 | 111 - 113 | 263 - 267 |
| 8 | 1 x 8 | 64 | 4.694 - 4.699 | 15.0 | 284 |
| 16 | 1 x 16 | 64 | 14.965 - 15.034 | 4.7 | 177 - 178 |
| 32 | 2 x 16 | 128 | 31.74 - 31.76 | 2.2 | 168 |
| 64 | 8 x 8 | 256 | 51.5 - 52.3 | 1.3 - 1.4 | 204 - 207 |

This is the shape the projection was about and it is the worst of the three at every
S above 1: 4.7 ms at S=8 against 1.0 ms for the naive c4 layout, 31.7 ms at S=32
against 5.0 ms for key-tiled. Staging the state costs a global read *and* an LDS write
*and* a barrier per tile, and a 16 KB tile (`LDS_NSPS * LDS_PK * 16 B`) means three
or four resident workgroups per CU instead of dozens, so the memory pipeline has far
too little to hide latency with. The bytes it saves (state reads from L2) are cheaper
than the concurrency it spends.

## Variant 3: key-tiled, tuned

The workgroup owns T candidates for a j tile of one of three widths (`p` = pairs per
tile: 32, 64, 128, i.e. 64, 128, 256 complex), split into groups of 32 lanes; each
thread carries a CS x SS register tile (8 or 16 accumulators) and reads CS keys +
SS states per pair for CS*SS outputs. `KT_LDS=1` stages the state tile in workgroup
memory, `KT_LDS=0` reads states straight from L2 through the same per-thread pattern.
Best three per state count, then the losers that matter:

| S | T | p | thr | state src | ms/pass | GB/s | tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 16 | 64 | 256 | lds | 0.857 - 0.887 | 79 - 82 | 188 - 194 |
| 1 | 16 | 128 | 256 | lds | 0.894 - 0.908 | 78 - 79 | 184 - 186 |
| 1 | 8 | 32 | 256 | lds | 1.428 - 1.462 | 47 - 48 | 111 - 117 |
| 8 | 4 | 128 | 256 | l2 | 1.365 - 1.397 | 50 - 52 | 955 - 977 |
| 8 | 8 | 128 | 256 | l2 | 1.360 - 1.361 | 51.8 - 51.9 | 979 - 980 |
| 8 | 8 | 64 | 256 | l2 | 1.366 - 1.494 | 47 - 52 | 892 - 976 |
| 16 | 4 | 128 | 256 | l2 | 2.446 - 2.466 | 28.6 - 28.8 | 1081 - 1090 |
| 16 | 4 | 64 | 256 | l2 | 2.455 - 2.471 | 28.5 - 28.7 | 1079 - 1086 |
| 16 | 8 | 128 | 256 | l2 | 2.611 - 2.623 | 26.9 - 27.0 | 1017 - 1021 |
| 32 | 4 | 128 | 256 | l2 | 4.996 - 5.025 | 14.0 - 14.1 | 1061 - 1068 |
| 32 | 4 | 64 | 256 | l2 | 5.002 - 5.056 | 14.0 - 14.1 | 1055 - 1066 |
| 32 | 4 | 32 | 256 | l2 | 5.039 - 5.060 | 13.9 - 14.0 | 1054 - 1058 |
| 64 | 4 | 128 | 512 | l2 | 13.829 - 13.847 | 5.1 | 770 - 771 |
| 64 | 4 | 64 | 512 | l2 | 13.849 - 13.864 | 5.1 | 769 - 770 |
| 64 | 4 | 32 | 512 | l2 | 13.952 - 13.961 | 5.1 | 764 - 765 |

What the sweep says:

- **The key tile has an optimum at T=4 with the state read from L2, not staged.**
  Every `lds` row is slower than its `l2` twin at the same T and p (S=32, T=4, p=64:
  17.3 ms against 5.0 ms; S=16, T=4, p=128: 11.2 ms against 2.5 ms). LDS pays only
  at S=1, where there is nothing to amortise and the tile is 64 entries.
- **T=16 and T=8 with 512 or 1024 threads lose badly** (16.6 ms at S=32 for T=16
  against 5.0 ms for T=4). Fewer, fatter workgroups do not help: they just reduce
  the number of independent memory streams.
- **Tile width barely matters** once it is not tiny: p=32, 64, 128 land within 1% of
  each other for the winning T=4 `l2` shape at S=32 and S=64. Wider tiles only cost
  LDS and occupancy, so p=32 or 64 is the right default.
- Key traffic is 70.5 MB per pass no matter what T is, but **state traffic is
  `C/T` state reads per pass**: at T=4 and S=32 that is 551 MB from L2 on top of the
  key stream. The winning kernel is doing 621 MB of traffic in 5.0 ms, i.e. 124 GB/s
  of combined load, where the projected kernel assumed the state side was free
  because it came from LDS at 6 TB/s.

## The answer to the projection

| S | best exact shape | ms/pass | GB/s of keys | tok/s | FMA floor | key floor |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | naive_c4, vec4 keys | 0.42 | 168 | 400 | 0.011 | 0.371 |
| 8 | naive_c4, vec4 keys | 1.03 | 69 | 1300 | 0.091 | 0.371 |
| 16 | key-tiled T4 p64, states from L2 | 2.44 | 29 | 1090 | 0.183 | 0.371 |
| 32 | key-tiled T4 p64, states from L2 | 5.00 | 14 | 1070 | 0.366 | 0.371 |
| 64 | key-tiled T4 p64, states from L2 | 13.83 | 5.1 | 770 | 0.731 | 0.371 |

- **S=1** is the only regime that behaves: 0.42 ms is 168 GB/s, 88% of the probe's
  measured raw read bandwidth. Nothing to amortise, nothing to tile.
- **S=8** is the sweet spot at 1.3k tokens/s, and the winner is *not* a tiled kernel:
  the probe's own four-candidates-per-workgroup shape, just with `vec4` key loads
  (1.48 ms with `vec2` loads in this crate's first revision, 1.03 ms now). Key-tiling buys nothing at
  S=8 because 8 states per key element is not enough reuse to pay for its barriers.
- **S=32** is 5.0 ms, 1.07k tokens/s. The projection said 0.7 to 0.9 ms. The gap is
  not arithmetic: the ALU floor is 0.37 ms and 5.0 ms is 13.6x that. It is the state
  stream (551 MB from L2 at T=4; halving it with T=8 costs more than it saves
  because 512-thread workgroups lose the memory pipeline) plus the fact that LDS
  staging, the mechanism the projection rested on, cannot be given enough residency
  to hide latency.
- **Past S=32 it gets worse, not better**: 13.8 ms and 770 tokens/s at S=64, because
  the FMA floor alone is 0.73 ms and 16 accumulators per thread plus 64 state rows
  of traffic do not fit.

**Real ceiling on this card: about 1.3k tokens/s, at S=8, with the naive
four-candidate layout and states from L2.** Against the probe's measured 866 to 921
tokens/s that is a 1.45x improvement, not the 7x the projection implied. The
memory-bound verdict at the top of the probe README is right; the arithmetic that
turned it into 6 to 9k tokens/s assumed the state side would be free, and on Polaris
it is not.

## Recommended shape

For the DZETA scorer on this driver:

- **Batch exactly 8 states.** Tokens/s peaks there (1.3k) and falls to 1.07k at
  S=32 and 0.77k at S=64. Batching wider is the wrong direction on this card.
- **Four candidates per workgroup, 256 threads, 64 threads per candidate**, and the
  reduction inside each 64-thread group (never across the workgroup).
- **Read keys and states as `vec4<f32>`** (two complex per load). This alone was
  1.44x at S=8 (1.48 to 1.03 ms) and it is free.
- **Keep states in L2, not LDS.** They are 128 KB at S=8 and stay resident; the LDS
  round trip costs a barrier and residency for nothing.
- If a wider batch is ever needed for other reasons, cap it at S=16 with
  key-tiled T=4, p=64, states from L2 (2.44 ms, 1.09k tokens/s) and accept that
  tokens/s does not improve.

## Driver findings (the part that changes what you can build)

All of these reproduce with the shipped binary. They are correctness problems, not
performance ones, and they shaped every kernel above.

**1. A reduction that spans more than one wave returns wrong partials.** The same
`naive` kernel, same data, only the workgroup size changed:

| threads | waves | wrong values (of 4305) |
| --- | --- | --- |
| 64 | 1 | 0 |
| 128 | 2 | 518 |
| 256 | 4 | 109 (serial reduction) / 3713 - 3748 (256-wide LDS tree) |

`NAIVE_THREADS=64|128|256 cargo run --release -- --states 1 --variant naive
--verify-all` reproduces it. With the 256-wide tree the wrongness starts at a fixed
candidate and continues to the end of the grid (candidate ~515 to ~576 depending on
the build, i.e. exactly where the key buffer crosses 8 MiB), and the values are
bit-identical from run to run, so it is not a race. `probe_acc` - the same
accumulate loop with no barrier and no branch - is exact for all 4305 candidates, so
the load and the FMA are fine; it is the cross-wave LDS exchange that is not.
Every reduction in this crate is therefore 32 or 64 lanes wide, inside one wave, and
all 89 configurations that respect that rule verified exact (except the nine listed
below, all of which are `KT_LDS=1`).

**2. LDS staging with large workgroups corrupts results.** Nine `KT_LDS=1`
configurations failed correctness outright, all of them at 512 or 1024 threads:

```
S=16  T16 p32/p64/p128 512thr  rel 2.1e-1 .. 3.7e-1
S=32  T8  p32/p64 512thr       rel 3.2e-2 .. 3.7e-2
S=32  T16 p32/p64 1024thr      rel 2.4e-1 .. 3.3e-1
S=64  T4  p32 512thr           rel 3.7e-2
S=64  T8  p32 1024thr          rel 2.4e-1
```

Full-matrix counts run from 20k to 191k wrong values out of 68880 to 275520, while
the five sampled pairs passed at 2.4e-7. That is the important methodological point:
**five sampled pairs cannot distinguish a correct kernel from one that corrupts
most workgroups**, and the probe's 3.3e-7 verdict on its own layouts was reached with
five pairs. This crate checks the whole matrix for that reason.

**3. Five-sample verification is not enough - by a wide margin.** `probe_read`
(all 275520 key reads) and `probe_acc` (all candidates, one thread's partial)
confirm the buffers and the read path are exact; the corruption is in the
cooperative part of the kernel and it is invisible to sparse sampling. Keep the
`--verify-all` pass in any CI that touches these kernels.

The grid rules from the probe are unchanged and were kept: explicit `grid` and
`wg_base` in the uniform, never `num_workgroups`, never more than 8192 workgroups
per dispatch (269 workgroups for T=16, 1077 for T=4, 4305 for the one-candidate
layouts).

## Layout

```
src/main.rs        benchmark driver: shapes, pipelines, timing, f64 reference,
                   full-matrix verification, two read-path self-checks
src/kernels.wgsl   naive / naive_c4 / lds_staged / key_tiled / probe_read / probe_acc
                   with the shape constants in one `//__CONFIG_BEGIN__` block that
                   main.rs rewrites per configuration; entry points not under test
                   are cut out before compilation, so an unused shape never reaches
                   the driver's shader compiler
```
