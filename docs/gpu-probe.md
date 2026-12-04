# gpu-probe

Feasibility probe for putting the DZETA scoring loop on the GPU. It measures what
an AMD Radeon RX 580 (Polaris 10, 36 CU, 2304 shaders, 6.17 TFLOPS fp32, 224 GB/s
of theoretical bandwidth) actually delivers through `wgpu`, with no CUDA and no
ROCm in the picture.

The answer, up front: the scoring kernel is memory bound, runs at 0.46 ms per
4305-candidate pass on Vulkan, and therefore scores one token (6 passes) in
2.8 ms. Real f16 is not available on this driver, and a single binding of
970 MiB is allowed, so no chunking is needed.

Standalone crate on purpose: its own `[workspace]` table, so `wgpu` and `naga`
never enter the main project's dependency graph.

## Reproduce

```
cd "C:\Users\PC MOD\Projects\dzeta-agi-rs\tools\gpu-probe"
set RUST_LOG=warn
cargo run --release
```

DX12 instead of the default Vulkan:

```
set PROBE_BACKEND=dx12
cargo run --release
```

`PROBE_BACKEND` accepts `vulkan`, `dx12`, `gles`, anything else falls back to
enumerating every backend. The run takes about 25 s: 512 MiB buffer fill plus
20 bandwidth passes, 100 scoring passes per layout, 30 passes per batch variant,
and a 250 ms clock warmup before each timed loop (Polaris ramps its clocks, so a
fixed pass count warmup penalises whatever runs first by about 15%).

Machine: Windows 11, Radeon RX 580 Series, AMD proprietary driver 22.5.1
(`30.0.15021.11005`), `C:\Windows\System32\vulkan-1.dll`, no ROCm installed.

## Probe 1: adapter and limits

Vulkan and DX12 report the same numbers, this is the Vulkan block:

```
Radeon RX 580 Series | backend=Vulkan | type=DiscreteGpu | vendor=0x1002 device=0x67df
max_storage_buffer_binding_size   = 2147483644 (2048 MiB)
max_buffer_size                   = 2147483648 (2048 MiB)
max_compute_workgroup_storage_size= 65536 B
max_compute_invocations_per_wg    = 1024
max_compute_workgroups_per_dim    = 65535
min_storage_buffer_offset_align   = 32
max_uniform_buffer_binding_size   = 2147483647 (2097152 KiB)
features: SHADER_F16=false SUBGROUP=true TIMESTAMP_QUERY=true

chunking check (binding cap 2048 MiB):
  one key tensor (70.5 MB): fits in one binding
  6 tensors fused (423 MB): fits in one binding
  970 MiB single binding: fits in one binding
```

So the chunking question has a clean answer for the current tensor sizes: one
key tensor is 70.5 MB, all six pass tensors fused are 423 MB, and even a single
970 MB binding is legal. The 2 GiB `max_buffer_size` is the real ceiling, so
anything above 2 GiB has to be split. The probe still carries the chunking code
path (it splits, sizes a per-chunk uniform, and loops the dispatch) so the same
binary works on a device with a 128 MiB binding cap.

`min_storage_buffer_offset_alignment = 32` matters if you ever bind sub-ranges of
one allocation instead of separate buffers.

## Probe 2: raw storage bandwidth

512 MiB storage buffer of `vec4<u32>`, filled by a compute shader, then read once
per pass by a read-only reduction (one partial sum per workgroup, tree reduction
in workgroup memory). 20 passes. The checksum is exact: every sum is a plain
`u32` add, i.e. modulo 2^32, and modulo-2^32 addition is associative, so the CPU
reference matches bit for bit regardless of reduction order. That is the check
that the loads really happened rather than being optimised away.

| grid (x 256 threads) | Vulkan | DX12 | checksum |
| --- | --- | --- | --- |
| 4096 | 184 - 204 GB/s | 173 GB/s | exact |
| 8192 | 181 - 193 GB/s | 178 GB/s | exact |

Best observed: 203.9 GB/s, typical 190 GB/s, against 224 GB/s theoretical. One
70.5 MB key tensor streams in 0.35 ms at that rate, which is the floor for the
scoring kernel.

Two things worth knowing:

- 16384 workgroups of 256 threads returns a wrong checksum on this driver, every
  time, with a different wrong value each run, and runs slower (138 GB/s). The
  grid is passed in the uniform, so this is not the `num_workgroups` builtin
  misreporting. It looks like a dispatch limit around 2^14 workgroups for this
  kernel. 4096 and 8192 are bit-exact and are what the probe uses. If you ship
  compute on Polaris, keep an eye on large dispatch counts.
- An earlier revision read the dispatch size from `@builtin(num_workgroups)` and
  produced a wrong checksum at grid 8192 in some runs. Passing `grid` explicitly
  in the uniform made 8192 exact. The probe now does that everywhere.

## Probe 3: the scoring shape

`dot(c) = sum_j conj(state[j]) * key[c][j]`, `out(c) = |dot(c)|`, with
`key[c][j]` and `state[j]` as `vec2<f32>`, 4305 candidates x 2048 complex, 70.5 MB
of key traffic per pass, 100 timed passes. Deterministic tree reduction inside
each workgroup, fixed order.

Keys and state are two separate storage buffers rather than the state appended to
the key array: the state is 16 KB, it is touched by every candidate of every
pass, and keeping it out of a 70.5 MB buffer means the driver never has to treat
one huge allocation as both a stream and a resident vector. It changes no traffic
counts, the state stays in L2 either way.

| layout | ms/pass | cand/s | GB/s | ms/token (6 passes) |
| --- | --- | --- | --- | --- |
| c1, 1 cand/wg, 256 thr/cand, 8 elem/thr | 0.96 - 1.04 | 4.2 - 4.5 M | 68 - 73 | 5.8 - 6.2 |
| c4, 4 cand/wg, 64 thr/cand, 32 elem/thr | 0.46 - 0.50 | 8.6 - 9.4 M | 141 - 154 | 2.75 - 3.00 |
| c8, 8 cand/wg, 32 thr/cand, 64 elem/thr | 1.15 - 1.23 | 3.5 - 3.7 M | 57 - 61 | 6.9 - 7.4 |

c4 wins on Polaris, on both backends, and it is what the rest of the probe uses.
One workgroup per candidate (c1) is three times slower: 8 elements per thread is
not enough in-flight loads to cover memory latency. Eight candidates per
workgroup (c8) is worse again, the per-workgroup reduction and the 32-thread
candidate span cost more than the extra parallelism buys.

Correctness: max relative error 3.3e-7 against an f64 CPU reference over five
sampled candidates, so the reduction and the `conj` sign convention are right.

CPU reference for scale: the same dot products in f64 on one thread take about
16 ms per pass, i.e. roughly 96 ms per token. The GPU does 2.8 ms. Single-thread
f64 is not the project's rayon baseline, but it puts the two in the same room.

## Probe 4: batch of 32 states

32 independent states (32 x 2048 complex, 512 KB total) and candidate-major loop
order: for each candidate, read its key vector once and compute 32 dots.

| variant | ms per pass | tok/s (6 passes/token) | vs 32 single passes |
| --- | --- | --- | --- |
| batch32_c1, 1 cand/wg, 32 accumulators | 8.1 - 8.4 | 631 - 650 | 1.75 - 1.95x |
| batch32_c4, 4 cand/wg, 32 accumulators | 9.6 - 9.9 | 537 - 555 | 1.48 - 1.66x |
| batch32_s8, 1 cand/wg, 8 accumulators | 5.8 - 6.2 | 866 - 921 | 2.40 - 2.74x |
| batch32_s8_c4, 4 cand/wg, 8 accumulators | 8.2 - 8.5 | 628 - 654 | 1.73 - 1.96x |

The interesting result is that the layout that wins here is not the layout that
won probe 3. Batching 32 states means 32 complex accumulators per thread (64
VGPRs) in the `32 acc` variants, and the wide inner loop spills. Splitting the
states into four chunks of eight (keys read four times, 282 MB per pass instead
of 70.5 MB) is 30% faster than holding all 32: 5.8 ms versus 8.2 ms. Register
pressure beats bandwidth here, which is the opposite of the single-state case.

Amortisation on the measured kernels is 2.4 to 2.7x, not 32x. Measured batch
throughput is 866 to 921 tokens/s against 334 to 363 tokens/s single stream.

There is real headroom left, and it is a projection, not a measurement: a
32-token pass only has to read 70.5 MB of keys (0.37 ms at 190 GB/s) and do
1.13e9 complex FMAs (0.37 ms at 6.17 TFLOPS) if states are staged through the
64 KB of workgroup memory instead of re-read from L2. That puts a properly tiled
kernel at roughly 0.7 to 0.9 ms per pass, i.e. 6 to 9k tokens/s, against the
866 to 921 tok/s the straightforward kernel gets. Doing that needs a j-tiled
GEMM (32 states x 128 j of `vec2<f32>` is 32 KB of workgroup memory, so only a
128-wide j tile fits) and is out of scope for a feasibility probe. All 32 states
at once are 512 KB and cannot fit in 64 KB.

## Probe 5: f16

`SHADER_F16` is not exposed on this adapter, on either backend, with driver
22.5.1. The probe prints the flag, skips the f16 kernels, and simulates nothing.
There is no halved-bandwidth number in this README because none was measured.

`Rgb10a2` packing was not attempted: it is 10-bit fixed point per channel, the
keys are signed floats in [-1, 1], and quantising them to 10 bits destroys the
dot products this probe verifies to 3e-7. It is also not trivial, so per the
brief it stays undone.

## What this means for DZETA

- One token costs 2.8 ms of scoring on the GPU (6 passes), i.e. 334 to 363
  tokens/s of raw scoring throughput, single stream. Batched 32 wide it is
  0.87 to 0.92k tokens/s as measured, with 6 to 9k projected for a tiled kernel.
- The workload sits at 1.0 flop/byte against a 27.5 flop/byte machine balance,
  so it is memory bound by a factor of 28. Getting more throughput means moving
  fewer bytes or amortising them over more tokens, not more FLOPS. That is why
  batching helps and why f16 would have helped.
- Vulkan is the right backend: 0.46 - 0.50 ms per pass against DX12's 0.60 ms,
  and 190 GB/s raw against 178 GB/s. Both work and both are correct to 3e-7.
- No chunking is required for anything up to 2 GiB per buffer. Keep dispatch
  grids at or below 8192 workgroups until the 16384 anomaly above is understood.

## Layout

```
src/main.rs          all five probes, buffers, timing, readback, CPU reference
src/kernels.wgsl     fill, reduction, score c1/c4/c8, batch32 c1/c4/s8/s8_c4
src/kernels_f16.wgsl f16 storage variants, separate module because `enable f16`
                     is module-wide and would fail the whole file
```
