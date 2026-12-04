# dzeta-gpu

The DZETA candidate scorer as **one** `wgpu` compute pass: for every candidate,
seven scalars in a single loop over the candidate vectors.

```
1. dm_abs          |sum conj(routed_fp)  * keys[c]|
2. padic_dot        sum routed_padic     * padic[c]            (raw, CPU clamps)
3. raw_fit         |sum conj(counter_fp) * keys[c]|
4. bridge_sim      |sum conj(gpcc * transition[c]) * query[c]| / sqrt(pn * qn)
5. neg_dot         |sum conj(routed_fp)  * neg_key[c]|
6. neg_padic_dot    sum routed_padic     * neg_padic[c]
7. gpcc_sim         max(0, Re(sum conj(keys[c]) * gpcc_state))
```

The alternative — one pass per scalar — streams the candidate tensors once per
scalar. Per element the fused loop reads 40 B (four complex tensors at 8 B, two
real tensors at 4 B), which is 352.6 MB for 4305 x 2048; six separate passes would
move 423 MB and pay six launches and six readbacks. Fusing is both correct data
reuse and less traffic.

## API

```rust
let mut gpu = GpuScorer::new(count, dim)?;         // device + pipeline + buffers
gpu.upload(&batch)?;                               // once per model
let dots = gpu.run(&step_input)?;                  // once per token
```

`run` allocates nothing: the step vectors are repacked into a reused buffer, the
candidate buffer stays resident, one staging buffer is reused for the readback.
Slice lengths are validated against `count * dim * 2`, `count * dim` and `dim`, and
a mismatch returns `GpuError::Shape` instead of panicking. Adapter selection is
Vulkan first, then DX12; `DZETA_GPU_BACKEND=dx12|vulkan` pins one backend.

## Measured on Radeon RX 580 (Polaris 10, driver 30.0.15021)

```
adapter   Radeon RX 580 Series | Vulkan | DiscreteGpu
          driver 22.5.1 (30.0.15021.11005), vendor 0x1002 device 0x67df

count 4305, dim 2048, one run:
  run()            2.206 ms      452 runs/s, 513 ns per candidate
  candidate traffic 352.6 MB     159.9 GB/s
  upload (six tensors, 336 MiB)  0.27 s, once per model

accuracy, all 4305 candidates x 7 scalars against an f64 reference:
  max relative error (|ref| >= 1e-3)  5.7e-6
  max absolute error                  1.2e-8
```

159.9 GB/s is 92% of the 173 GB/s the probe measured for its best single-tensor
shape (4 candidates per workgroup, 64 threads each), and this kernel reads five
times as many bytes, so the pass is at the card's streaming limit, not at a
compute limit. Two earlier shapes were slower *and* wrong:

| shape | result |
| --- | --- |
| 1 candidate per workgroup, 256 thr, LDS tree over 256 | corrupt past the first resident tranche |
| 4 candidates per workgroup, 64 thr each, 64-lane tree | exact, 159.9 GB/s |

## Compensated mode: `set_precise(true)`

The seven scalars are accumulated in `f32` by default, and 2048 terms of a dot
product lose ~5.7e-6 relative that way. On the running model that is enough to
reorder near-tied candidates and flip the argmax after 12-33 generated tokens
(`tools/model-parity`). Both `GpuScorer` and `GpuKeys` therefore build a second
pipeline and expose a flag:

```rust
gpu.set_precise(true);          // compensated accumulators from now on
let dots = gpu.run(&input)?;    // same buffers, same bind group, no re-upload
gpu.precise()                   // false if the adapter could not build it
```

What the compensated pipeline does, all of it in `scorer_acc_precise.wgsl` /
`keys_acc_precise.wgsl` (the loop itself is shared, injected at the marker in
`scorer.wgsl` / `keys.wgsl`):

1. **Neumaier summation.** Every scalar accumulator is an `(s, c)` pair; the step
   is branchless (`select` on the larger operand, since a per-lane `if` diverges
   inside a wave and the driver issues both sides anyway).
2. **Exact products.** An `f32` product is rounded before it is summed, and on
   `dim 2048` that rounding alone is ~2e-7 relative once the summation is fixed.
   `two_prod` returns `(p, e)` with `p + e = a * b` exactly, and both halves go
   into the accumulator - separately, never as a pre-summed pair.
   **The split is `bitcast<u32>(a) & 0xfffff000`, never `fma`**: naga lowers WGSL
   `fma` to a plain multiply plus add on this driver, so an fma-based `two_prod`
   returns a residual of exactly 0 and every pair collapses to its high half.
3. **Compensated reduction.** The 64-lane tree merges `(s, c)` pairs
   (`c_merge`) instead of adding finished lanes, so the tree does not reintroduce
   the error the loop just removed.
4. **Double-float magnitudes and ratio.** `|z|` squares in `two_prod`, folds the
   residual of `sqrt` back in, and rounds once; `bridge_sim` divides two
   double-float quantities through a corrected quotient. Without this the
   reported magnitude sits a full ulp (1.19e-7) from the truth even with a
   perfect sum - two roundings instead of one.

Measured on the same RX 580, `--test-threads=1`, count 4305 x dim 2048:

```
                     max rel   rms rel   max abs   values > 1e-7   run()     traffic
f32                  6.7e-6    2.2e-7..5.2e-7   1.1e-8   13417 / 30135   2.199 ms  160.4 GB/s
compensated          5.9e-8    2.5e-8          3.7e-9       0 / 30135   2.736 ms  128.9 GB/s
```

Per scalar, compensated mode: `dm_abs 5.83e-8`, `padic_dot 5.93e-8`,
`raw_fit 5.83e-8`, `bridge_sim 5.83e-8`, `neg_dot 5.82e-8`,
`neg_padic_dot 5.83e-8`, `gpcc_sim 5.91e-8` — between a quarter and a half of an
f32 ulp (2^-23 = 1.19e-7), i.e. the values are the correctly rounded result of
exact arithmetic on the same inputs. `GpuKeys`' scan goes 2.9e-6 -> 5.6e-8.

Cost: **1.24x** of the plain kernel (2.199 -> 2.736 ms, 160.4 -> 128.9 GB/s). The
kernel was already at ~92% of the card's streaming rate, so the extra ALU has to
eat into it: 31 exact products per element (~5 shared-input multiplies each) plus
~62 branchless Neumaier steps. The first version, with a branching `c_add`, cost
1.37x; removing the divergence is most of the difference. Cutting the
double-float `|p|^2 |q|^2` product for `bridge_sim` would save ~7 of the 31
products per element and bring `bridge_sim` back to ~1.2e-7, so it is kept.

`GpuWeyl` also has `set_precise`/`precise`, and they are a **no-op by design**:
that transform is already carried in two-float arithmetic end to end (split-bit
`two_prod`, `two_sum`, compensated 64-lane reduction) because its phase reaches
6e5 rad, and it measures 2e-7 rms relative - the class this flag buys elsewhere.
The flag is stored so callers can set it uniformly on every GPU object.

## The driver trap this crate is built around

On this driver a workgroup reduction that crosses a wavefront returns wrong
values. Measured on this machine with the same data and kernels:

* 64-lane reduction: exact for every candidate;
* 256-thread LDS tree: thousands of wrong values, and the boundary moves with the
  kernel's register/LDS footprint (workgroups 180, 216 or 252 onward, i.e. 5-7
  workgroups per CU, varying per build);
* a five-candidate spot check passes on both, and corrupted values are only a few
  percent off, so the bug looks like rounding until you compare the whole array.

Consequences, all of them load-bearing:

1. Every per-candidate dot is reduced over at most 64 lanes (one wave). The
   reduction tree in `scorer.wgsl` stops at `span = 1` inside a 64-slot segment.
2. `cargo test` asserts **every** value of **every** array against an `f64`
   reference; `run_timing_4305x2048` checks all 4305 x 7 values before timing.
3. The dispatch grid is passed in the uniform, never read from
   `@builtin(num_workgroups)`, and stays at or below 8192 workgroups; larger
   batches are split into several dispatches with an explicit `grid_offset`.
4. The six candidate tensors are packed into one storage buffer viewed twice
   (`vec2<f32>` for complex sections, `f32` for real sections), which keeps the
   bind group at four storage buffers.

## Tests

```
cargo test -p dzeta-gpu -- --nocapture
```

1. `shapes_are_validated` — wrong lengths produce `GpuError::Shape`, not a panic
   (validator level always runs; the API level runs when an adapter exists).
2. `dots_match_cpu_reference` — 37x64, 37x63 (odd dim), 300x2048 and 33000x64
   (two dispatches), every element against an `f64` reference, relative 5e-5 with
   a 1e-6 absolute floor.
3. `run_is_deterministic` — two runs of the same input are bit-identical.
4. `upload_then_update_input` — one upload, three runs with two different step
   vectors, all matching the reference.
5. `run_timing_4305x2048` — full-array correctness check, then a 300 ms clock
   warmup (Polaris ramps) and 20 timed runs.
6. `precise_matches_reference_tight` — 300x2048, all seven scalars, `f64`
   reference: the compensated mode must stay under 1e-7 relative, and the f32
   mode's error is printed next to it for scale.
7. `precise_keeps_top64` — 100 random states, top-64 by `dm_abs` against the
   `f64` reference: the compensated set must be identical in all 100; the f32
   overlap is printed. A second, clustered pool (candidates that are one base
   vector plus 1.5e-4..5e-4 relative noise) puts the boundary gap at a few
   nanounits of `dm_abs`, where the f32 mode starts losing entries.
8. `precise_is_deterministic` — two compensated runs are bit-identical, including
   with a mode switch in between.
9. `precise_costs_little` — 4305x2048: the full 4305 x 7 error table in both
   modes, then 20 interleaved single-call samples per mode (median) and the ratio.
10. `gpukeys_precise_matches_reference` — the GP scan's compensated mode against
    its `f64` reference, plus the plain number for comparison.

GPU assertions are gated on an adapter: with no Vulkan or DX12 device the tests
print a warning and skip instead of failing.

## The second kernel: `GpuKeys`

`src/keys.rs` carries the GP concept scan, which needs one scalar per oscillator
instead of seven:

```
sim[c] = max(0, Re(sum_j conj(keys[c][j]) * state[j]))          keys.rs / keys.wgsl
out[j] = sum_i weight[i] * keys[i][j]                          keys.rs / keys_accum.wgsl
```

`GpuKeys` picks the same adapter as `GpuScorer` (`pick_adapter`), and the scan uses
the identical measured shape: 4 candidates per 256-thread workgroup, 64 threads
(one wave) per candidate, `vec2<f32>` loads, a 64-lane tree reduction, the grid in
the uniform, one dispatch per 32768 candidates. Buffers are allocated once (keys,
state, output, staging) and reused by every `run`.

`accumulate` is the GPCC state update. It parallelises over the `dim` axis and not
over `count`: one thread owns one complex output element and reduces over every
active candidate itself, so there is **no** cross-thread reduction, no workgroup
memory and no atomics — the result is bit-reproducible and independent of grid
size. Zero weights are compacted away on the host into an `(index, weight)` table,
so a zero row is never read.

Measured on the same RX 580 / driver 30.0.15021, quiet machine, tests run with
`--test-threads=1`:

```
                       kernel only   + per-call round trip
sim  4305x2048  70.5 MB   0.487 ms        run()       0.71-0.74 ms
acc  4305x2048  70.5 MB   0.467 ms        accumulate() 0.67-0.71 ms
GpuScorer 4305x2048 352.6 MB 1.985 ms     run()       2.21 ms
```

The per-call round trip is 0.22-0.26 ms on this driver (measured with a 1x1 batch:
submit + fence wait + map + unmap). It is the reason a 70.5 MB pass reports ~97
GB/s end to end while the kernel itself streams at 145-151 GB/s; the fused scorer
hides the same constant inside a 2.2 ms call. Kernel-only numbers come from
running the identical code with the constant subtracted, and both match the
probe's measured c4 rate of 141-154 GB/s.

Unrolling matters in `keys_accum.wgsl` and nowhere else: the determinism rule fixes
the number of independent streams at `dim`, so bytes in flight = `dim * 8 * UNROLL`.
At UNROLL = 4 the kernel measured 80 GB/s, at 16 it measures 151 GB/s. That is why
the inner loop is written out sixteen times with sixteen accumulators.

Shape validation is shared with the scorer: `GpuError::Shape` names the slice, the
expected length and the length received, for `keys` (`count*dim*2`), `state`
(`dim*2`) and `weights` (`count`).

`GpuKeys::set_precise(true)` switches the scan to the compensated accumulators
described above (2.9e-6 -> 5.6e-8 relative on 777x256). `accumulate` is
deliberately not affected: it reduces over candidates rather than dimensions, has
no cross-thread reduction to compensate, and its error is dominated by the f32
weight vector the caller hands it.
