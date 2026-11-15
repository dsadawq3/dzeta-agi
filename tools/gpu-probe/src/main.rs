//! DZETA GPU feasibility probe.
//!
//! Answers one question with measurements instead of guesses: how fast can a
//! Radeon RX 580 (Polaris, 36 CU, 6.2 TFLOPS fp32, 256 GB/s) score DZETA
//! candidates per token through the Vulkan or DX12 backend of wgpu.
//!
//! Probes:
//!   1. adapter + limits (+ chunking feasibility for a 970 MiB binding)
//!   2. raw storage read bandwidth (512 MiB, read-only reduction)
//!   3. the real scoring shape (4305 candidates x 2048 complex, 100 iters)
//!   4. batch of 32 states, candidate-major loop order
//!   5. f16 storage variant, only if the adapter reports SHADER_F16
//!
//! Everything is timed on the GPU: dispatch N passes into one command buffer,
//! submit, block on `poll(Wait)` and divide wall time by N. Warmup passes are run
//! and excluded. No GPU timestamps: wall clock is what the pipeline actually pays.

use std::sync::Arc;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};

const WGSL: &str = include_str!("kernels.wgsl");
const WGSL_F16: &str = include_str!("kernels_f16.wgsl");

/// State / key dimension of the real scorer.
const DIM: u32 = 2048;
/// Candidate count of the real scorer.
const CANDIDATES: u32 = 4305;
/// Batch width for probe 4.
const BATCH: u32 = 32;
/// Threads per workgroup, everywhere.
const WG: u32 = 256;
/// The scorer touches this many key-space tensors per token.
const PASSES_PER_TOKEN: f64 = 6.0;

const RAW_BYTES_TARGET: u64 = 512 << 20;
const RAW_ITERS: u32 = 20;
const SCORE_ITERS: u32 = 100;
const BATCH_ITERS: u32 = 30;
/// Hypothetical single binding from the task statement.
const BIG_BINDING_BYTES: u64 = 970 << 20;
/// Largest dispatch grid the raw sweep tries per chunk.
const RAW_GRID_MAX: u32 = 16384;

// ---------------------------------------------------------------------------
// uniform payloads
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RawParams {
    count: u32,
    seed: u32,
    base_lo: u32,
    base_hi: u32,
    grid: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScoreParams {
    n_cand: u32,
    dim: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BatchParams {
    n_cand: u32,
    dim: u32,
    n_state: u32,
    pad0: u32,
}

// ---------------------------------------------------------------------------
// gpu context
// ---------------------------------------------------------------------------

struct Gpu {
    info: wgpu::AdapterInfo,
    limits: wgpu::Limits,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn backends_from_env() -> (wgpu::Backends, &'static str) {
    let want = std::env::var("PROBE_BACKEND").unwrap_or_else(|_| "vulkan".to_string());
    match want.to_ascii_lowercase().as_str() {
        "vulkan" | "vk" => (wgpu::Backends::VULKAN, "vulkan"),
        "dx12" | "d3d12" => (wgpu::Backends::DX12, "dx12"),
        "gles" | "gl" => (wgpu::Backends::GL, "gles"),
        other => {
            eprintln!("[warn] unknown PROBE_BACKEND={other}, enumerating every backend");
            (wgpu::Backends::all(), "all")
        }
    }
}

fn main() {
    let (backends, backend_name) = backends_from_env();

    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    desc.flags = wgpu::InstanceFlags::from_build_config().with_env();
    let instance = wgpu::Instance::new(desc);

    let adapters = pollster::block_on(instance.enumerate_adapters(backends));

    println!("== probe 1: adapters ==");
    println!("requested backend: {backend_name}");
    if adapters.is_empty() {
        println!("no adapter for the requested backend; nothing to measure.");
        std::process::exit(2);
    }

    for (i, a) in adapters.iter().enumerate() {
        let info = a.get_info();
        println!(
            "\n[{i}] {} | backend={:?} | type={:?} | driver={} {} | vendor=0x{:04x} device=0x{:04x}",
            info.name,
            info.backend,
            info.device_type,
            info.driver,
            info.driver_info,
            info.vendor,
            info.device
        );
        print_limits(&a.limits(), "    ");
    }

    // Prefer the discrete GPU on the requested backend.
    let chosen = adapters
        .iter()
        .position(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
        .unwrap_or(0);
    let adapter = adapters[chosen].clone();
    let info = adapter.get_info();
    let features = adapter.features();
    let limits = adapter.limits();

    println!("\n== chosen adapter ==");
    println!(
        "{} | backend={:?} | type={:?}",
        info.name, info.backend, info.device_type
    );
    println!("driver: {} {}", info.driver, info.driver_info);
    print_limits(&limits, "  ");

    let has_f16 = features.contains(wgpu::Features::SHADER_F16);
    println!(
        "features: SHADER_F16={} SUBGROUP={} TIMESTAMP_QUERY={}",
        has_f16,
        features.contains(wgpu::Features::SUBGROUP),
        features.contains(wgpu::Features::TIMESTAMP_QUERY)
    );

    report_chunking(&limits);

    let mut req = wgpu::Features::empty();
    if has_f16 {
        req |= wgpu::Features::SHADER_F16;
    }

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("dzeta-gpu-probe"),
        required_features: req,
        required_limits: limits.clone(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .expect("request_device failed");

    device.on_uncaptured_error(Arc::new(|e: wgpu::Error| {
        eprintln!("[gpu error] {e}");
    }));

    let gpu = Gpu {
        info,
        limits,
        device,
        queue,
    };

    println!("\n== probe 2: raw storage bandwidth (512 MiB, read-only) ==");
    let raw_gbs = probe_raw(&gpu);

    println!("\n== probe 3: scoring shape (4305 x 2048 complex) ==");
    let single = probe_score(&gpu);

    println!("\n== probe 4: batch of 32 states ==");
    let batch = probe_batch(&gpu, single.best_ms);

    println!("\n== probe 5: f16 storage ==");
    if has_f16 {
        probe_f16(&gpu, single.best_ms, single.f32_scores.as_deref());
    } else {
        println!("SHADER_F16 not exposed on this adapter: f16 skipped, nothing simulated.");
    }

    // ---------------------------------------------------------------- summary
    println!("\n== summary ==");
    println!("backend                        : {:?}", gpu.info.backend);
    println!("raw read bandwidth             : {raw_gbs:.1} GB/s");
    println!(
        "single pass (best: {})  : {:.3} ms -> {:.0} cand/s, {:.1} GB/s of key traffic",
        single.best_name, single.best_ms, single.best_cand_s, single.best_gbs
    );
    println!(
        "one token, {PASSES_PER_TOKEN:.0} passes         : {:.2} ms -> {:.0} tokens/s (single stream)",
        single.best_ms * PASSES_PER_TOKEN,
        1000.0 / (single.best_ms * PASSES_PER_TOKEN)
    );
    println!(
        "batch 32 (best: {}) : {:.3} ms per pass -> {:.0} tok/s, {:.2}x vs single stream",
        batch.best_name, batch.best_ms, batch.best_tokens_s, batch.best_amortization
    );
    println!(
        "workload class                 : {:.2} flop/byte vs {:.1} flop/byte machine balance = memory-bound by {:.0}x",
        single.arithmetic_intensity,
        single.machine_balance,
        single.machine_balance / single.arithmetic_intensity
    );
}

fn print_limits(l: &wgpu::Limits, indent: &str) {
    println!("{indent}max_storage_buffer_binding_size   = {} ({:.0} MiB)", l.max_storage_buffer_binding_size, l.max_storage_buffer_binding_size as f64 / (1024.0 * 1024.0));
    println!("{indent}max_buffer_size                   = {} ({:.0} MiB)", l.max_buffer_size, l.max_buffer_size as f64 / (1024.0 * 1024.0));
    println!("{indent}max_compute_workgroup_storage_size= {} B", l.max_compute_workgroup_storage_size);
    println!("{indent}max_compute_invocations_per_wg    = {}", l.max_compute_invocations_per_workgroup);
    println!("{indent}max_compute_workgroups_per_dim    = {}", l.max_compute_workgroups_per_dimension);
    println!("{indent}min_storage_buffer_offset_align   = {}", l.min_storage_buffer_offset_alignment);
    println!("{indent}max_uniform_buffer_binding_size   = {} ({:.0} KiB)", l.max_uniform_buffer_binding_size, l.max_uniform_buffer_binding_size as f64 / 1024.0);
}

/// Decides up front whether the real project's buffers fit in one binding, and if
/// not, how many chunks a kernel has to loop over. This is the design constraint
/// the probe exists to nail down.
fn report_chunking(l: &wgpu::Limits) {
    let cap = l
        .max_storage_buffer_binding_size
        .min(l.max_buffer_size)
        .max(1);
    let one_pass = (CANDIDATES as u64) * (DIM as u64) * 8; // one key tensor, f32 complex
    println!("\nchunking check (binding cap {:.0} MiB):", cap as f64 / (1024.0 * 1024.0));
    for (label, bytes) in [
        ("one key tensor (70.5 MB)", one_pass),
        ("6 tensors fused (423 MB)", one_pass * 6),
        ("970 MiB single binding", BIG_BINDING_BYTES),
    ] {
        if bytes <= cap {
            println!("  {label}: fits in one binding");
        } else {
            let n = bytes.div_ceil(cap);
            println!(
                "  {label}: does NOT fit, needs {n} chunks of <= {:.0} MiB",
                cap as f64 / (1024.0 * 1024.0)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

fn make_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    entry: &str,
    label: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn dispatch(
    enc: &mut wgpu::CommandEncoder,
    pipe: &wgpu::ComputePipeline,
    bg: &wgpu::BindGroup,
    nwg: u32,
    label: &str,
) {
    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    cp.set_pipeline(pipe);
    cp.set_bind_group(0, bg, &[]);
    cp.dispatch_workgroups(nwg, 1, 1);
}

/// Warm up 3x, then run `nwg`-sized dispatches `iters` times inside one command
/// buffer and block until the queue is idle. Returns total seconds.
fn time_passes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipe: &wgpu::ComputePipeline,
    bg: &wgpu::BindGroup,
    nwg: u32,
    iters: u32,
) -> f64 {
    // Polaris ramps its clocks over a few hundred ms of load, so warm up to a wall
    // clock budget instead of a fixed pass count: otherwise whichever variant runs
    // first in a sweep is penalised by ~15%.
    let warm = Instant::now();
    while warm.elapsed() < std::time::Duration::from_millis(250) {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        dispatch(&mut enc, pipe, bg, nwg, "warmup");
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    let start = Instant::now();
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    for _ in 0..iters {
        dispatch(&mut enc, pipe, bg, nwg, "timed");
    }
    queue.submit(Some(enc.finish()));
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    start.elapsed().as_secs_f64()
}

fn read_back(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer, bytes: u64) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, bytes);
    queue.submit(Some(enc.finish()));

    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = slice
        .get_mapped_range()
        .expect("mapped range unavailable after poll(Wait)")
        .to_vec();
    staging.unmap();
    data
}

fn lcg_f32(s: &mut u32) -> f32 {
    *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    ((*s >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
}

/// Truncating f32 -> f16 bit conversion (no rounding). Good enough for a bandwidth
/// and precision probe, and it keeps the dependency list at three crates.
fn f32_to_f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x7f_ffff;

    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        return sign | (m >> shift) as u16;
    }
    sign | ((e as u16) << 10) | (mant >> 13) as u16
}

// ---------------------------------------------------------------------------
// probe 2: raw storage bandwidth
// ---------------------------------------------------------------------------

struct Chunk {
    buf: wgpu::Buffer,
    sink: wgpu::Buffer,
    params: wgpu::Buffer,
    bg: wgpu::BindGroup,
    count: u32,
    base: u32,
}

/// The dispatch size is passed in the uniform instead of being read from the
/// `num_workgroups` builtin: this is what the grid-8192 checksum experiment tests.
fn write_raw_params(queue: &wgpu::Queue, buf: &wgpu::Buffer, count: u32, base: u32, grid: u32) {
    queue.write_buffer(
        buf,
        0,
        bytemuck::bytes_of(&RawParams {
            count,
            seed: 0x5a5a_5a5a,
            base_lo: base,
            base_hi: 0,
            grid,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        }),
    );
}

fn probe_raw(gpu: &Gpu) -> f64 {
    let device = &gpu.device;
    let queue = &gpu.queue;
    let limits = &gpu.limits;

    let total = RAW_BYTES_TARGET;
    let cap = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
        .min(total)
        .max(256);
    let chunk_bytes = (cap / 256) * 256;
    let n_chunks = total.div_ceil(chunk_bytes) as u32;

    println!(
        "buffer {:.0} MiB in {n_chunks} chunk(s) of <= {:.0} MiB (cap: binding {:.0} MiB, max_buffer_size {:.0} MiB)",
        total as f64 / (1024.0 * 1024.0),
        chunk_bytes as f64 / (1024.0 * 1024.0),
        limits.max_storage_buffer_binding_size as f64 / (1024.0 * 1024.0),
        limits.max_buffer_size as f64 / (1024.0 * 1024.0),
    );

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("raw"),
        source: wgpu::ShaderSource::Wgsl(WGSL.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("raw-bgl"),
        entries: &[storage_entry(0, false), uniform_entry(1), storage_entry(2, false)],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("raw-layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let p_fill = make_pipeline(device, &module, &layout, "fill_pattern", "fill");
    let p_sum = make_pipeline(device, &module, &layout, "sum_readonly", "sum");

    const SEED: u32 = 0x5a5a_5a5a;
    let mut chunks = Vec::new();
    let mut consumed = 0u64;
    for _ in 0..n_chunks {
        let bytes = (total - consumed).min(chunk_bytes);
        let count = (bytes / 16) as u32;

        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raw-data"),
            size: count as u64 * 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let sink = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raw-sink"),
            size: RAW_GRID_MAX as u64 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let base = (consumed / 16) as u32;
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raw-params"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &params,
            0,
            bytemuck::bytes_of(&RawParams {
                count,
                seed: SEED,
                base_lo: base,
                base_hi: 0,
                grid: 0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            }),
        );
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raw-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: sink.as_entire_binding() },
            ],
        });

        chunks.push(Chunk { buf, sink, params, bg, count, base });
        consumed += bytes;
    }

    // fill
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    for ch in &chunks {
        let grid = ((ch.count / WG).max(1)).min(RAW_GRID_MAX);
        write_raw_params(queue, &ch.params, ch.count, ch.base, grid);
        dispatch(&mut enc, &p_fill, &ch.bg, grid, "fill");
    }
    queue.submit(Some(enc.finish()));
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();

    // Did the pattern actually land? Read back the first 32 B of chunk 0 and
    // compare with the pattern the shader is supposed to produce.
    let head = read_back(device, queue, &chunks[0].buf, 32);
    let head: &[u32] = bytemuck::cast_slice(&head);
    let want0 = [0u32, 0 ^ SEED, 1, 0x9e37_79b9];
    let want1 = [1u32, 1 ^ SEED, 2, 0x9e37_79b9];
    println!(
        "pattern head: {:08x?} {:08x?} (expected {:08x?} {:08x?})",
        &head[0..4],
        &head[4..8],
        want0,
        want1
    );

    let n_vec_total = total / 16;
    let cpu_sum = expected_checksum(n_vec_total, SEED);

    // 16384 groups of 256 threads returns a wrong checksum on this driver (and runs
    // slower), so the sweep stops at 8192. See README for the reproduction.
    // Bandwidth sweep over dispatch grids: more workgroups -> more loads in flight.
    let mut best_gbs = 0.0f64;
    let mut best_grid = 0u32;
    for grid in [4096u32, 8192] {
        // Checksum for this grid (each element must be read exactly once). Done twice:
        // the very first reduction dispatch after the 512 MiB fill came back wrong in
        // an earlier revision, so the probe reports both attempts instead of hiding it.
        let mut sums = [0u32; 2];
        for attempt in 0..2 {
            let mut gpu_sum: u32 = 0;
            for ch in &chunks {
                let g = grid.min((ch.count / WG).max(1));
                write_raw_params(queue, &ch.params, ch.count, ch.base, g);
                let mut enc =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                dispatch(&mut enc, &p_sum, &ch.bg, g, "checksum");
                queue.submit(Some(enc.finish()));
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                let raw = read_back(device, queue, &ch.sink, g as u64 * 16);
                let partials: &[u32] = bytemuck::cast_slice(&raw);
                for v in partials {
                    gpu_sum = gpu_sum.wrapping_add(*v);
                }
            }
            sums[attempt] = gpu_sum;
        }
        let gpu_sum = sums[1];
        println!("      checksum attempts: 0x{:08x} then 0x{:08x}", sums[0], sums[1]);

        for ch in &chunks {
            let g = grid.min((ch.count / WG).max(1));
            write_raw_params(queue, &ch.params, ch.count, ch.base, g);
        }
        for _ in 0..2 {
            let mut enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            for ch in &chunks {
                let g = grid.min((ch.count / WG).max(1));
                dispatch(&mut enc, &p_sum, &ch.bg, g, "warmup");
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }

        let start = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        for _ in 0..RAW_ITERS {
            for ch in &chunks {
                let g = grid.min((ch.count / WG).max(1));
                dispatch(&mut enc, &p_sum, &ch.bg, g, "timed");
            }
        }
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let secs = start.elapsed().as_secs_f64();

        let bytes_moved = total as f64 * RAW_ITERS as f64;
        let gbs = bytes_moved / secs / 1e9;
        println!(
            "grid {grid:>5} x {WG} thr: {gbs:.1} GB/s ({:.1} GiB/s) | checksum {}{:08x} vs cpu {:08x}{}",
            bytes_moved / secs / (1024.0 * 1024.0 * 1024.0),
            if gpu_sum == cpu_sum { "" } else { "MISMATCH " },
            gpu_sum,
            cpu_sum,
            if gpu_sum == cpu_sum { " (exact)" } else { "" },
        );
        if gbs > best_gbs {
            best_gbs = gbs;
            best_grid = grid;
        }
    }

    println!("best raw read bandwidth: {best_gbs:.1} GB/s at grid {best_grid}");
    println!(
        "a 70.5 MiB key tensor would stream in {:.3} ms at this rate",
        70.5e6 / (best_gbs * 1e9) * 1e3
    );

    best_gbs
}

fn expected_checksum(n_vec4: u64, seed: u32) -> u32 {
    let mut acc: u64 = 0;
    for g in 0..n_vec4 {
        let gi = g as u32;
        acc = acc
            .wrapping_add(gi as u64)
            .wrapping_add((gi ^ seed) as u64)
            .wrapping_add(gi as u64 + 1)
            .wrapping_add(0x9e37_79b9u64);
    }
    acc as u32
}

// ---------------------------------------------------------------------------
// probe 3: scoring shape
// ---------------------------------------------------------------------------

struct ScoreResult {
    best_name: &'static str,
    best_ms: f64,
    best_gbs: f64,
    best_cand_s: f64,
    arithmetic_intensity: f64,
    machine_balance: f64,
    f32_scores: Option<Vec<f32>>,
}

fn build_keys() -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
    let mut s = 0x1234_5678u32;
    let mut keys = Vec::with_capacity((CANDIDATES * DIM) as usize);
    for _ in 0..(CANDIDATES as usize * DIM as usize) {
        let re = lcg_f32(&mut s);
        let im = lcg_f32(&mut s);
        keys.push([re, im]);
    }
    let mut state = Vec::with_capacity(DIM as usize);
    for _ in 0..DIM {
        let re = lcg_f32(&mut s);
        let im = lcg_f32(&mut s);
        state.push([re, im]);
    }
    (keys, state)
}

fn cpu_dot(keys: &[[f32; 2]], state: &[[f32; 2]], c: usize) -> f64 {
    let base = c * DIM as usize;
    let mut acc = [0.0f64; 2];
    for j in 0..DIM as usize {
        let s = state[j];
        let k = keys[base + j];
        acc[0] += s[0] as f64 * k[0] as f64 + s[1] as f64 * k[1] as f64;
        acc[1] += s[0] as f64 * k[1] as f64 - s[1] as f64 * k[0] as f64;
    }
    (acc[0] * acc[0] + acc[1] * acc[1]).sqrt()
}

fn probe_score(gpu: &Gpu) -> ScoreResult {
    let device = &gpu.device;
    let queue = &gpu.queue;

    println!(
        "building {CANDIDATES} x {DIM} complex keys ({:.1} MiB)...",
        (CANDIDATES as f64 * DIM as f64 * 8.0) / (1024.0 * 1024.0)
    );
    let (keys, state) = build_keys();
    let keys_bytes = (keys.len() * 8) as u64;

    let key_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("keys"),
        size: keys_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&key_buf, 0, bytemuck::cast_slice(&keys));

    let state_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("state"),
        size: (state.len() * 8) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&state_buf, 0, bytemuck::cast_slice(&state));

    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scores"),
        size: CANDIDATES as u64 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let params = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("score-params"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &params,
        0,
        bytemuck::bytes_of(&ScoreParams { n_cand: CANDIDATES, dim: DIM, pad0: 0, pad1: 0 }),
    );

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("score"),
        source: wgpu::ShaderSource::Wgsl(WGSL.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("score-bgl"),
        entries: &[storage_entry(0, true), storage_entry(1, true), storage_entry(2, false), uniform_entry(3)],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("score-layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("score-bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: key_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: state_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: out_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: params.as_entire_binding() },
        ],
    });

    let mut results: Vec<(&'static str, f64)> = Vec::new();
    for (name, entry, per_wg, grid) in [
        ("c1  (1 cand/wg, 256 thr/cand, 8 elem/thr)", "score_c1", 1u32, CANDIDATES),
        ("c4  (4 cand/wg,  64 thr/cand, 32 elem/thr)", "score_c4", 4, CANDIDATES.div_ceil(4)),
        ("c8  (8 cand/wg,  32 thr/cand, 64 elem/thr)", "score_c8", 8, CANDIDATES.div_ceil(8)),
    ] {
        let _ = per_wg;
        if grid > gpu.limits.max_compute_workgroups_per_dimension {
            println!("  [skip] {name}: grid {grid} over the workgroup limit");
            continue;
        }
        let pipe = make_pipeline(device, &module, &layout, entry, name);
        let secs = time_passes(device, queue, &pipe, &bg, grid, SCORE_ITERS);
        let ms = secs * 1000.0 / SCORE_ITERS as f64;
        println!(
            "{name}: {ms:.3} ms/pass | {:.0} cand/s | {:.1} GB/s | {:.2} ms/token ({PASSES_PER_TOKEN:.0} passes)",
            CANDIDATES as f64 / (ms / 1000.0),
            keys_bytes as f64 / (ms / 1000.0) / 1e9,
            ms * PASSES_PER_TOKEN,
        );
        results.push((name, ms));
    }

    let best = results
        .iter()
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .copied()
        .expect("no scoring variant ran");

    let raw = read_back(device, queue, &out_buf, CANDIDATES as u64 * 4);
    let scores: &[f32] = bytemuck::cast_slice(&raw);

    let mut max_rel = 0.0f64;
    for c in [0usize, 1, 977, 1234, CANDIDATES as usize - 1] {
        let want = cpu_dot(&keys, &state, c);
        let got = scores[c] as f64;
        let rel = (got - want).abs() / want.abs().max(1e-30);
        max_rel = max_rel.max(rel);
        println!("  verify cand {c:>4}: gpu={got:.6} cpu={want:.6} rel={rel:.2e}");
    }
    println!("  max relative error vs f64 CPU reference: {max_rel:.2e}");

    // CPU calibration: single thread, 16 candidates, extrapolated.
    let sample = 16usize;
    let t0 = Instant::now();
    let mut sink = 0.0f64;
    for c in 0..sample {
        sink += cpu_dot(&keys, &state, c);
    }
    let sink = std::hint::black_box(sink);
    let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  cpu reference (1 thread, f64): {:.2} ms for {sample} cands -> ~{:.0} ms/pass extrapolated (sink {sink:.1})",
        cpu_ms,
        cpu_ms / sample as f64 * CANDIDATES as f64
    );

    // Roofline: 4 FMA per complex element = 8 flop, against 70.5 MB of key traffic.
    let flops_per_pass = CANDIDATES as f64 * DIM as f64 * 8.0;
    let arithmetic_intensity = flops_per_pass / keys_bytes as f64;
    let machine_balance = 6.17e12 / 224.0e9;
    println!(
        "  roofline: {arithmetic_intensity:.2} flop/byte vs RX 580 balance {machine_balance:.1} flop/byte -> memory-bound by {:.0}x",
        machine_balance / arithmetic_intensity
    );
    let best_gbs = keys_bytes as f64 / (best.1 / 1000.0) / 1e9;
    ScoreResult {
        best_name: best.0,
        best_ms: best.1,
        best_gbs,
        best_cand_s: CANDIDATES as f64 / (best.1 / 1000.0),
        arithmetic_intensity,
        machine_balance,
        f32_scores: Some(scores.to_vec()),
    }
}

// ---------------------------------------------------------------------------
// probe 4: batch of 32 states
// ---------------------------------------------------------------------------

struct BatchResult {
    best_name: &'static str,
    best_ms: f64,
    best_amortization: f64,
    best_tokens_s: f64,
}

fn probe_batch(gpu: &Gpu, single_ms: f64) -> BatchResult {
    let device = &gpu.device;
    let queue = &gpu.queue;

    let (keys, state) = build_keys();
    let keys_bytes = (keys.len() * 8) as u64;

    let key_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("b-keys"),
        size: keys_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&key_buf, 0, bytemuck::cast_slice(&keys));

    // 32 independent states, each a dim-sized complex vector.
    let mut states = Vec::with_capacity((BATCH * DIM) as usize);
    for s in 0..BATCH {
        for j in 0..DIM {
            let k = ((s as usize * 977 + j as usize) % state.len()) as usize;
            states.push(state[k]);
        }
    }
    let states_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("b-states"),
        size: (states.len() * 8) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&states_buf, 0, bytemuck::cast_slice(&states));

    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("b-out"),
        size: CANDIDATES as u64 * BATCH as u64 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let params = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("b-params"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &params,
        0,
        bytemuck::bytes_of(&BatchParams {
            n_cand: CANDIDATES,
            dim: DIM,
            n_state: BATCH,
            pad0: 0,
        }),
    );

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("batch"),
        source: wgpu::ShaderSource::Wgsl(WGSL.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("batch-bgl"),
        entries: &[storage_entry(0, true), storage_entry(1, true), storage_entry(2, false), uniform_entry(3)],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("batch-layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("batch-bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: key_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: states_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: out_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: params.as_entire_binding() },
        ],
    });

    let mut results: Vec<(&'static str, f64)> = Vec::new();
    for (name, entry, grid) in [
        ("batch32_c1 (1 cand/wg, 32 acc)", "batch32", CANDIDATES),
        ("batch32_c4 (4 cand/wg, 32 acc)", "batch32_c4", CANDIDATES.div_ceil(4)),
        ("batch32_s8 (1 cand/wg, 8 acc)", "batch32_s8", CANDIDATES),
        ("batch32_s8_c4 (4 cand/wg, 8 acc)", "batch32_s8_c4", CANDIDATES.div_ceil(4)),
    ] {
        let pipe = make_pipeline(device, &module, &layout, entry, name);
        let secs = time_passes(device, queue, &pipe, &bg, grid, BATCH_ITERS);
        let ms = secs * 1000.0 / BATCH_ITERS as f64;
        let naive = single_ms * BATCH as f64;
        println!(
            "{name}: {ms:.3} ms per pass | {:.1} GB/s | {:.0} tok/s (6 passes/token) | amortization {:.2}x vs {BATCH} single passes ({naive:.2} ms)",
            keys_bytes as f64 / (ms / 1000.0) / 1e9,
            BATCH as f64 / (PASSES_PER_TOKEN * ms / 1000.0),
            naive / ms,
        );
        results.push((name, ms));
    }

    let best = results
        .iter()
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .copied()
        .unwrap();

    // Cross-check three (candidate, state 0) pairs against the CPU reference.
    let state0: Vec<[f32; 2]> = states[0..DIM as usize].to_vec();
    let raw = read_back(device, queue, &out_buf, 8 * BATCH as u64 * 4);
    let vals: &[f32] = bytemuck::cast_slice(&raw);
    for c in [0usize, 1, 5] {
        let want = cpu_dot(&keys, &state0, c);
        let got = vals[c * BATCH as usize] as f64;
        println!(
            "  verify (cand {c}, state 0): gpu={got:.6} cpu={want:.6} rel={:.2e}",
            ((got - want) / want).abs()
        );
    }

    let best_amortization = single_ms * BATCH as f64 / best.1;
    BatchResult {
        best_name: best.0,
        best_ms: best.1,
        best_amortization,
        best_tokens_s: BATCH as f64 / (PASSES_PER_TOKEN * best.1 / 1000.0),
    }
}

// ---------------------------------------------------------------------------
// probe 5: f16 storage
// ---------------------------------------------------------------------------

fn probe_f16(gpu: &Gpu, single_ms: f64, f32_scores: Option<&[f32]>) {
    let device = &gpu.device;
    let queue = &gpu.queue;

    let (keys, state) = build_keys();
    let keys16: Vec<u16> = keys
        .iter()
        .flat_map(|k| [f32_to_f16_bits(k[0]), f32_to_f16_bits(k[1])])
        .collect();
    let state16: Vec<u16> = state
        .iter()
        .flat_map(|k| [f32_to_f16_bits(k[0]), f32_to_f16_bits(k[1])])
        .collect();
    let keys_bytes = (keys16.len() * 2) as u64;

    let key_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("h-keys"),
        size: keys_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&key_buf, 0, bytemuck::cast_slice(&keys16));

    let state_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("h-state"),
        size: (state16.len() * 2) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&state_buf, 0, bytemuck::cast_slice(&state16));

    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("h-out"),
        size: CANDIDATES as u64 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let params = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("h-params"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &params,
        0,
        bytemuck::bytes_of(&ScoreParams { n_cand: CANDIDATES, dim: DIM, pad0: 0, pad1: 0 }),
    );

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("f16"),
        source: wgpu::ShaderSource::Wgsl(WGSL_F16.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("f16-bgl"),
        entries: &[storage_entry(0, true), storage_entry(1, true), storage_entry(2, false), uniform_entry(3)],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("f16-layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let p_single = make_pipeline(device, &module, &layout, "score_f16_c1", "f16-c1");

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("f16-bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: key_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: state_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: out_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: params.as_entire_binding() },
        ],
    });

    let secs = time_passes(device, queue, &p_single, &bg, CANDIDATES, SCORE_ITERS);
    let ms = secs * 1000.0 / SCORE_ITERS as f64;
    println!(
        "f16 storage (single c1): {ms:.3} ms/pass | {:.0} cand/s | {:.1} GB/s | {:.2} ms/token",
        CANDIDATES as f64 / (ms / 1000.0),
        keys_bytes as f64 / (ms / 1000.0) / 1e9,
        ms * PASSES_PER_TOKEN
    );

    let raw = read_back(device, queue, &out_buf, CANDIDATES as u64 * 4);
    let scores: &[f32] = bytemuck::cast_slice(&raw);
    if let Some(reference) = f32_scores {
        let mut max_rel = 0.0f64;
        let mut mean_rel = 0.0f64;
        for (a, b) in scores.iter().zip(reference.iter()) {
            let rel = ((*a as f64 - *b as f64) / (*b as f64).abs().max(1e-30)).abs();
            max_rel = max_rel.max(rel);
            mean_rel += rel;
        }
        println!(
            "  f16 vs f32 scores: max rel {max_rel:.2e}, mean rel {:.2e}",
            mean_rel / scores.len() as f64
        );
    }

    // batch-32 in f16
    let mut states16 = Vec::with_capacity((BATCH * DIM * 2) as usize);
    for s in 0..BATCH {
        for j in 0..DIM {
            let k = ((s as usize * 977 + j as usize) % state.len()) as usize;
            states16.push(f32_to_f16_bits(state[k][0]));
            states16.push(f32_to_f16_bits(state[k][1]));
        }
    }
    let states_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("h-states"),
        size: (states16.len() * 2) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&states_buf, 0, bytemuck::cast_slice(&states16));

    let out_buf2 = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("h-bout"),
        size: CANDIDATES as u64 * BATCH as u64 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let bparams = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("h-bparams"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &bparams,
        0,
        bytemuck::bytes_of(&BatchParams { n_cand: CANDIDATES, dim: DIM, n_state: BATCH, pad0: 0 }),
    );
    let p_batch = make_pipeline(device, &module, &layout, "batch32_f16", "f16-batch32");
    let bg2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("f16-bg2"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: key_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: states_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: out_buf2.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: bparams.as_entire_binding() },
        ],
    });

    let secs = time_passes(device, queue, &p_batch, &bg2, CANDIDATES, BATCH_ITERS);
    let ms_batch = secs * 1000.0 / BATCH_ITERS as f64;
    println!(
        "f16 batch32: {ms_batch:.3} ms per pass | {:.0} tok/s | amortization vs 32 x f32 single {:.2}x",
        BATCH as f64 / (PASSES_PER_TOKEN * ms_batch / 1000.0),
        single_ms * BATCH as f64 / ms_batch
    );
}
