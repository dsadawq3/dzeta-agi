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
