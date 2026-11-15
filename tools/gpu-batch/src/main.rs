// DZETA gpu-batch: batched scoring benchmark on the RX 580 / Vulkan path.
//
//   dot[s][c] = sum_j conj(state[s][j]) * key[c][j],  out[c][s] = |dot[s][c]|
//
// Measures three kernel families at S = 1, 8, 16, 32, 64 states and checks every
// configuration against an f64 CPU reference before it is allowed into a table.
//
// The shader is one file (`src/kernels.wgsl`) whose shape constants are rewritten
// per configuration, and entry points that are not under test are cut out before
// compilation, so the only difference between two rows is the kernel.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};

const CANDIDATES: u32 = 4305;
const DIM: u32 = 2048;
const DIM2: u32 = DIM / 2; // vec4 pairs per row
const OSTRIDE: u32 = 64;
const PASSES_PER_TOKEN: f64 = 6.0;
/// This driver returns wrong reductions at 16384 workgroups; the probe settled on
/// 8192 as the largest dispatch it trusts.
const MAX_WG_PER_DISPATCH: u32 = 8192;
/// One pass reads exactly this much key data.
const KEY_MB: f64 = (CANDIDATES as f64) * (DIM as f64) * 8.0 / 1.0e6;
/// fp32 FMA lanes per second at the RX 580 stock clock (2304 shaders x 1.34 GHz).
const FMA_PER_S: f64 = 2304.0 * 1.34e9;

/// Diagnostic knobs (0 = derive from the shape). See README.
static NAIVE_THREADS: AtomicU32 = AtomicU32::new(64);
static WS_OVERRIDE: AtomicU32 = AtomicU32::new(0);

// ---------------------------------------------------------------------------
// shape selection
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct LdsCfg {
    split: u32,
    nsps: u32,
    lanes: u32,
    pk: u32,
    threads: u32,
    logw: u32,
}

#[derive(Clone, Copy, Debug)]
struct KtCfg {
    t: u32,
    pk: u32,
    cs: u32,
    ss: u32,
    lanes: u32,
    ng: u32,
    threads: u32,
    logw: u32,
    lds: u32,
}

fn log2_u32(v: u32) -> u32 {
    debug_assert!(v.is_power_of_two());
    31 - v.leading_zeros()
}

/// lds-staged: at most 16 states per thread group, and a reduction that never
/// spans more than one wave (64 lanes; 32 for S = 64 where LDS runs out).
fn lds_cfg(ns: u32) -> LdsCfg {
    let lanes = if ns <= 32 { 64 } else { 32 };
    let pk = if lanes == 64 { 64 } else { 32 };
    let target = if lanes == 64 { 16 } else { 8 };
    let split = ns.div_ceil(target).max(1);
    LdsCfg {
        split,
        nsps: ns / split,
        lanes,
        pk,
        threads: split * lanes,
        logw: log2_u32(lanes),
    }
}

fn lds_ws4(ns: u32, c: &LdsCfg) -> u32 {
    ns * c.pk + c.threads
}

/// key-tiled: 16 accumulators per thread where the shape allows it, 256..1024
/// threads per workgroup, and the most square (candidate x state) register tile.
fn kt_cfg(ns: u32, t: u32, pk: u32, lds: u32) -> Option<KtCfg> {
    let total = t * ns; // outputs per workgroup
    let mut accs = 0u32;
    for a in [16u32, 8, 4, 2] {
        if total % a == 0 {
            let ng = total / a;
            if (8..=32).contains(&ng) {
                accs = a;
                break;
            }
        }
    }
    if accs == 0 {
        accs = 1;
    }
    let ng = total / accs;
    if ng == 0 || ng * 32 > 1024 || !ng.is_power_of_two() {
        return None;
    }

    let mut best: Option<(u32, u32, u32)> = None;
    for cs in 1..=t {
        if t % cs != 0 || accs % cs != 0 {
            continue;
        }
        let ss = accs / cs;
        if ss == 0 || ns % ss != 0 {
            continue;
        }
        if lds == 1 && (ns * pk + ng * 32) * 16 > 56 * 1024 {
            continue; // state tile plus scratch has to stay inside LDS
        }
        let spread = cs.abs_diff(ss);
        if best.map_or(true, |b| spread < b.2) {
            best = Some((cs, ss, spread));
        }
    }
    let (cs, ss, _) = best?;

    Some(KtCfg {
        t,
        pk,
        cs,
        ss,
        lanes: 32,
        ng,
        threads: ng * 32,
        logw: 5,
        lds,
    })
}

// ---------------------------------------------------------------------------
// shader assembly
// ---------------------------------------------------------------------------

fn config_block(ns: u32, lds: &LdsCfg, kt: &KtCfg, keep: &[&str], ws_override: u32) -> String {
    // Only the variants that survive the strip below matter for workgroup storage.
    let mut ws = 64u32;
    if keep.contains(&"naive_c4") {
        ws = ws.max(256); // 4 candidate groups of 64 lanes
    }
    if keep.contains(&"lds_staged") {
        ws = ws.max(lds_ws4(ns, lds));
    }
    if keep.contains(&"key_tiled") {
        // the state tile only exists when it is actually staged
        ws = ws.max(if kt.lds == 1 { ns * kt.pk } else { 0 } + kt.threads);
    }
    let mut ws = ws.next_power_of_two();
    if ws_override != 0 {
        ws = ws_override.max(64);
    }
    let naive_threads = NAIVE_THREADS.load(Ordering::Relaxed);
    format!(
        "//__CONFIG_BEGIN__\n\
         const DIM: u32 = {DIM}u;\n\
         const DIM2: u32 = {DIM2}u;\n\
         const OSTRIDE: u32 = {OSTRIDE}u;\n\
         const NS: u32 = {ns}u;\n\
         \n\
         const NAIVE_THREADS: u32 = {naive_threads}u;\n\
         \n\
         const LDS_SPLIT: u32 = {sp}u;\n\
         const LDS_NSPS: u32 = {nsps}u;\n\
         const LDS_LANES: u32 = {llanes}u;\n\
         const LDS_PK: u32 = {lpk}u;\n\
         const LDS_THREADS: u32 = {lthr}u;\n\
         const LDS_LOGW: u32 = {llogw}u;\n\
         \n\
         const KT_T: u32 = {kt_t}u;\n\
         const KT_PK: u32 = {kt_pk}u;\n\
         const KT_CS: u32 = {kt_cs}u;\n\
         const KT_SS: u32 = {kt_ss}u;\n\
         const KT_LANES: u32 = {kt_lanes}u;\n\
         const KT_NG: u32 = {kt_ng}u;\n\
         const KT_THREADS: u32 = {kt_thr}u;\n\
         const KT_LOGW: u32 = {kt_logw}u;\n\
         const KT_LDS: u32 = {kt_lds}u;\n\
         \n\
         const WS_VEC4: u32 = {ws}u;\n\
         //__CONFIG_END__",
        sp = lds.split,
        nsps = lds.nsps,
        llanes = lds.lanes,
        lpk = lds.pk,
        lthr = lds.threads,
        llogw = lds.logw,
        kt_t = kt.t,
        kt_pk = kt.pk,
        kt_cs = kt.cs,
        kt_ss = kt.ss,
        kt_lanes = kt.lanes,
        kt_ng = kt.ng,
        kt_thr = kt.threads,
        kt_logw = kt.logw,
        kt_lds = kt.lds,
    )
}

const FN_NAMES: [&str; 6] = ["probe_read", "probe_acc", "naive", "naive_c4", "lds_staged", "key_tiled"];

fn source_for(ns: u32, lds: &LdsCfg, kt: &KtCfg, keep: &[&str], ws_override: u32) -> String {
    let raw = include_str!("kernels.wgsl").replace("\r\n", "\n");
    let begin = raw.find("//__CONFIG_BEGIN__").expect("config marker");
    let end = raw.find("//__CONFIG_END__").expect("config marker") + "//__CONFIG_END__".len();

    let mut src = String::with_capacity(raw.len());
    src.push_str(&raw[..begin]);
    src.push_str(&config_block(ns, lds, kt, keep, ws_override));
    src.push_str(&raw[end..]);

    for name in FN_NAMES {
        if keep.contains(&name) {
            continue;
        }
        let b = format!("//__FN_BEGIN__ {name}\n");
        let e = format!("//__FN_END__ {name}\n");
        let bi = src.find(&b).unwrap_or_else(|| panic!("marker {b} missing"));
        let ei = src.find(&e).unwrap_or_else(|| panic!("marker {e} missing")) + e.len();
        src.replace_range(bi..ei, &format!("// {name}: not compiled for this shape\n"));
    }
    src
}

// ---------------------------------------------------------------------------
// GPU plumbing
// ---------------------------------------------------------------------------

struct Gpu {
    info: wgpu::AdapterInfo,
    limits: wgpu::Limits,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    n_cand: u32,
    wg_base: u32,
    grid: u32,
    _pad: u32,
}

struct Dispatch {
    bg: wgpu::BindGroup,
    grid: u32,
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
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll failed");
    let data = slice
        .get_mapped_range()
        .expect("mapped range unavailable")
        .to_vec();
    staging.unmap();
    data
}

// ---------------------------------------------------------------------------
// host data + reference
// ---------------------------------------------------------------------------

fn lcg_f32(s: &mut u32) -> f32 {
    *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    ((*s >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
}

fn build_host() -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
    let mut s = 0x1234_5678u32;
    let mut keys = Vec::with_capacity(CANDIDATES as usize * DIM as usize);
    for _ in 0..(CANDIDATES as usize * DIM as usize) {
        let re = lcg_f32(&mut s);
        let im = lcg_f32(&mut s);
        keys.push([re, im]);
    }
    let mut st = Vec::with_capacity(OSTRIDE as usize * DIM as usize);
    for _ in 0..(OSTRIDE as usize * DIM as usize) {
        let re = lcg_f32(&mut s);
        let im = lcg_f32(&mut s);
        st.push([re, im]);
    }
    (keys, st)
}

fn cpu_dot(keys: &[[f32; 2]], states: &[[f32; 2]], c: u32, s: u32) -> f64 {
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    let kb = c as usize * DIM as usize;
    let sb = s as usize * DIM as usize;
    for j in 0..DIM as usize {
        let k = keys[kb + j];
        let z = states[sb + j];
        let sr = z[0] as f64;
        let si = z[1] as f64;
        let kr = k[0] as f64;
        let ki = k[1] as f64;
        re += sr * kr + si * ki;
        im += sr * ki - si * kr;
    }
    (re * re + im * im).sqrt()
}

// ---------------------------------------------------------------------------
// one measured row
// ---------------------------------------------------------------------------

struct Row {
    ns: u32,
    variant: &'static str,
    label: String,
    ms: f64,
    gbs: f64,
    tok: f64,
    rel: f64,
    ok: bool,
}

struct Ctx {
    layout: wgpu::BindGroupLayout,
    keys_buf: wgpu::Buffer,
    states_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    keys_host: Vec<[f32; 2]>,
    states_host: Vec<[f32; 2]>,
}

struct Pipe {
    pipeline: wgpu::ComputePipeline,
    dispatches: Vec<Dispatch>,
}

fn build_pipe(
    gpu: &Gpu,
    ctx: &Ctx,
    src: &str,
    entry: &str,
    label: &str,
    cand_per_wg: u32,
) -> Option<Pipe> {
    let device = &gpu.device;
    let queue = &gpu.queue;
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("scoring"),
        bind_group_layouts: &[Some(&ctx.layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(err) = pollster::block_on(scope.pop()) {
        let _ = std::fs::create_dir_all("target");
        let _ = std::fs::write("target/last_failed.wgsl", src);
        println!("  {label:<40} SKIPPED: pipeline rejected, source in target/last_failed.wgsl\n    {err}");
        return None;
    }

    // Split the grid if it would cross the 8192 workgroup dispatch ceiling.
    let total_wg = CANDIDATES.div_ceil(cand_per_wg);
    let n_chunks = total_wg.div_ceil(MAX_WG_PER_DISPATCH).max(1);
    let mut dispatches = Vec::with_capacity(n_chunks as usize);
    for k in 0..n_chunks {
        let wg_base = k * MAX_WG_PER_DISPATCH;
        let grid = (total_wg - wg_base).min(MAX_WG_PER_DISPATCH);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &params,
            0,
            bytemuck::bytes_of(&Params {
                n_cand: CANDIDATES,
                wg_base,
                grid,
                _pad: 0,
            }),
        );
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scoring"),
            layout: &ctx.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ctx.keys_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ctx.states_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ctx.out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        dispatches.push(Dispatch { bg, grid });
    }
    Some(Pipe {
        pipeline,
        dispatches,
    })
}

fn encode(gpu: &Gpu, pipe: &Pipe, n: u32) -> wgpu::CommandBuffer {
    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    for _ in 0..n {
        for d in &pipe.dispatches {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scoring"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&pipe.pipeline);
            cp.set_bind_group(0, &d.bg, &[]);
            cp.dispatch_workgroups(d.grid, 1, 1);
        }
    }
    enc.finish()
}

#[allow(clippy::too_many_arguments)]
fn measure(
    gpu: &Gpu,
    ctx: &Ctx,
    ns: u32,
    lds: &LdsCfg,
    kt: &KtCfg,
    variant: &'static str,
    label: String,
    entry: &str,
    cand_per_wg: u32,
    keep: &[&str],
    iters: u32,
    verify_all: bool,
) -> Option<Row> {
    let device = &gpu.device;
    let queue = &gpu.queue;
    let src = source_for(ns, lds, kt, keep, WS_OVERRIDE.load(Ordering::Relaxed));
    let pipe = build_pipe(gpu, ctx, &src, entry, &label, cand_per_wg)?;

    // Polaris ramps its clocks for a few hundred ms, so warm up to a wall clock
    // budget instead of a pass count (the probe measured 15% drift otherwise).
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(250) {
        queue.submit(Some(encode(gpu, &pipe, 1)));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll failed");
    }

    // Poison the output first: a kernel that silently skips work must fail the
    // check instead of passing on the previous variant's results.
    queue.write_buffer(
        &ctx.out_buf,
        0,
        &vec![0x4bu8; (CANDIDATES * OSTRIDE) as usize * 4],
    );

    // One correctness pass, then `iters` timed passes back to back in one encoder
    // (one submit, so submission overhead does not land in the per-pass number).
    queue.submit(Some(encode(gpu, &pipe, 1)));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll failed");

    let t0 = Instant::now();
    queue.submit(Some(encode(gpu, &pipe, iters)));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll failed");
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let bytes = (CANDIDATES * OSTRIDE) as u64 * 4;
    let raw = read_back(device, queue, &ctx.out_buf, bytes);
    let gpu_out: &[f32] = bytemuck::cast_slice(&raw);

    let mut worst = 0.0f64;
    for i in 0..5u32 {
        let c = (i * 911 + 17) % CANDIDATES;
        let s = (i * 7 + 1) % ns;
        let want = cpu_dot(&ctx.keys_host, &ctx.states_host, c, s);
        let got = gpu_out[(c * OSTRIDE + s) as usize] as f64;
        worst = worst.max((got - want).abs() / want.abs().max(1e-12));
    }
    let mut ok = worst < 1e-5;

    let gbs = KEY_MB / ms;
    let tok = 1000.0 * ns as f64 / (ms * PASSES_PER_TOKEN);

    if verify_all {
        // Every candidate against every state, with an absolute floor so a dot
        // near zero does not fake a failure. This is the check that matters: the
        // five sampled pairs above miss a driver that corrupts 0.1% of workgroups.
        let mut bad = 0u32;
        let mut first = Vec::new();
        for c in 0..CANDIDATES {
            for s in 0..ns {
                let want = cpu_dot(&ctx.keys_host, &ctx.states_host, c, s);
                let got = gpu_out[(c * OSTRIDE + s) as usize] as f64;
                if (got - want).abs() > 1e-5 * want.abs() + 2e-4 {
                    bad += 1;
                    if first.len() < 5 {
                        first.push((c, s));
                    }
                }
            }
        }
        if bad > 0 {
            ok = false;
            println!("      verify-all: {bad}/{} values wrong, first {:?}", CANDIDATES * ns, first);
        } else {
            println!("      verify-all: all {} values exact", CANDIDATES * ns);
        }
    }

    println!(
        "  {label:<40} {:>8.3} ms  {:>6.1} GB/s  {:>8.0} tok/s  rel {:.1e}{}",
        ms,
        gbs,
        tok,
        worst,
        if ok { "" } else { "  WRONG" }
    );

    Some(Row {
        ns,
        variant,
        label,
        ms,
        gbs,
        tok,
        rel: worst,
        ok,
    })
}

// ---------------------------------------------------------------------------
// diagnostics
// ---------------------------------------------------------------------------

/// Full-coverage check of the key read path: every candidate's 64 sampled pairs
/// compared against the host copy, 275520 values in all. Separates "the driver
/// lost workgroups" from "the reduction is wrong".
fn probe_read_check(gpu: &Gpu, ctx: &Ctx, lds: &LdsCfg, kt: &KtCfg) {
    let src = source_for(1, lds, kt, &["probe_read"], WS_OVERRIDE.load(Ordering::Relaxed));
    let Some(pipe) = build_pipe(gpu, ctx, &src, "probe_read", "probe_read", 1) else {
        return;
    };
    gpu.queue.submit(Some(encode(gpu, &pipe, 1)));
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll failed");
    let raw = read_back(
        &gpu.device,
        &gpu.queue,
        &ctx.out_buf,
        (CANDIDATES * OSTRIDE) as u64 * 4,
    );
    let got: &[f32] = bytemuck::cast_slice(&raw);
    let mut bad = 0u32;
    let mut first = Vec::new();
    for c in 0..CANDIDATES as usize {
        for t in 0..64usize {
            let q = t * 16;
            let k0 = ctx.keys_host[c * DIM as usize + q * 2];
            let k1 = ctx.keys_host[c * DIM as usize + q * 2 + 1];
            let want = (k0[0] + k0[1] + k1[0] + k1[1]) as f64;
            let g = got[c * OSTRIDE as usize + t] as f64;
            if (g - want).abs() > 1e-5 * want.abs() + 1e-6 {
                bad += 1;
                if first.len() < 5 {
                    first.push((c, t, g, want));
                }
            }
        }
    }
    println!("  probe_read ({} values, grid {}): {bad} wrong {first:?}", CANDIDATES * OSTRIDE, CANDIDATES);
}

/// Checks one thread's accumulate loop (naive's exact read pattern) for every
/// candidate, with no barriers or reduction in the way.
fn probe_acc_check(gpu: &Gpu, ctx: &Ctx, lds: &LdsCfg, kt: &KtCfg) {
    let src = source_for(1, lds, kt, &["probe_acc"], WS_OVERRIDE.load(Ordering::Relaxed));
    let Some(pipe) = build_pipe(gpu, ctx, &src, "probe_acc", "probe_acc", 1) else {
        return;
    };
    gpu.queue.submit(Some(encode(gpu, &pipe, 1)));
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll failed");
    let raw = read_back(
        &gpu.device,
        &gpu.queue,
        &ctx.out_buf,
        (CANDIDATES * OSTRIDE) as u64 * 4,
    );
    let got: &[f32] = bytemuck::cast_slice(&raw);
    let lanes = NAIVE_THREADS.load(Ordering::Relaxed);
    let mut bad = 0u32;
    let mut first = Vec::new();
    for c in 0..CANDIDATES as usize {
        for t in 0..32usize {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            let mut q = t;
            while q < DIM2 as usize {
                let s0 = ctx.states_host[q * 2];
                let s1 = ctx.states_host[q * 2 + 1];
                let k0 = ctx.keys_host[c * DIM as usize + q * 2];
                let k1 = ctx.keys_host[c * DIM as usize + q * 2 + 1];
                let (sr0, si0, sr1, si1) = (s0[0] as f64, s0[1] as f64, s1[0] as f64, s1[1] as f64);
                let (kr0, ki0, kr1, ki1) = (k0[0] as f64, k0[1] as f64, k1[0] as f64, k1[1] as f64);
                re += sr0 * kr0 + si0 * ki0 + sr1 * kr1 + si1 * ki1;
                im += sr0 * ki0 - si0 * kr0 + sr1 * ki1 - si1 * kr1;
                q += lanes as usize;
            }
            let gr = got[c * OSTRIDE as usize + t * 2] as f64;
            let gi = got[c * OSTRIDE as usize + t * 2 + 1] as f64;
            if (gr - re).abs() + (gi - im).abs() > 1e-5 * re.abs().max(1.0) + 1e-5 {
                bad += 1;
                if first.len() < 5 {
                    first.push((c, t, (gr, gi), (re, im)));
                }
            }
        }
    }
    println!("  probe_acc ({lanes} lanes, {} values): {bad} wrong {first:?}", CANDIDATES * 64);
}

// ---------------------------------------------------------------------------

fn main() {
    let mut states_list: Vec<u32> = vec![1, 8, 16, 32, 64];
    let mut variants: Vec<String> = vec!["naive".into(), "lds".into(), "kt".into()];
    let mut iters: u32 = 40;
    let mut verify_all = false;

    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--states" => {
                i += 1;
                states_list = argv
                    .get(i)
                    .expect("--states needs a value")
                    .split(',')
                    .filter_map(|x| x.trim().parse().ok())
                    .collect();
            }
            "--variant" => {
                i += 1;
                variants = argv
                    .get(i)
                    .expect("--variant needs a value")
                    .split(',')
                    .map(|x| x.trim().to_ascii_lowercase())
                    .collect();
            }
            "--verify-all" => {
                verify_all = true;
            }
            "--iters" => {
                i += 1;
                iters = argv
                    .get(i)
                    .and_then(|x| x.parse().ok())
                    .unwrap_or(40)
                    .max(5);
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    if let Ok(v) = std::env::var("NAIVE_THREADS") {
        if let Ok(n) = v.parse::<u32>() {
            NAIVE_THREADS.store(n, Ordering::Relaxed);
        }
    }
    if let Ok(v) = std::env::var("WS_VEC4_OVERRIDE") {
        if let Ok(n) = v.parse::<u32>() {
            WS_OVERRIDE.store(n, Ordering::Relaxed);
        }
    }

    // ------------------------------------------------------------- device
    let want = std::env::var("PROBE_BACKEND").unwrap_or_else(|_| "vulkan".into());
    let backends = match want.to_ascii_lowercase().as_str() {
        "vulkan" | "vk" => wgpu::Backends::VULKAN,
        "dx12" | "d3d12" => wgpu::Backends::DX12,
        "gles" | "gl" => wgpu::Backends::GL,
        _ => wgpu::Backends::all(),
    };
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    desc.flags = wgpu::InstanceFlags::from_build_config().with_env();
    let instance = wgpu::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    if adapters.is_empty() {
        println!("no adapter on backend {want}; nothing to measure");
        std::process::exit(2);
    }
    let chosen = adapters
        .iter()
        .position(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
        .unwrap_or(0);
    let adapter = adapters[chosen].clone();
    let info = adapter.get_info();
    let limits = adapter.limits();

    println!(
        "{} | backend={:?} | driver {} {}",
        info.name, info.backend, info.driver, info.driver_info
    );
    println!(
        "wg storage {} B | max wg threads {} | wg per dim {} | binding cap {:.0} MiB",
        limits.max_compute_workgroup_storage_size,
        limits.max_compute_invocations_per_workgroup,
        limits.max_compute_workgroups_per_dimension,
        limits.max_storage_buffer_binding_size as f64 / (1024.0 * 1024.0)
    );
    println!(
        "pass = {:.1} MB of keys | one token step = {:.0} passes | {} candidates x {} complex",
        KEY_MB, PASSES_PER_TOKEN, CANDIDATES, DIM
    );

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("dzeta-gpu-batch"),
        required_features: wgpu::Features::empty(),
        required_limits: limits.clone(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .expect("request_device failed");
    device.on_uncaptured_error(Arc::new(|e: wgpu::Error| eprintln!("[gpu error] {e}")));

    let gpu = Gpu {
        info,
        limits,
        device,
        queue,
    };

    // ------------------------------------------------------------- data
    let (keys_host, states_host) = build_host();
    let keys_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("keys"),
        size: (CANDIDATES * DIM) as u64 * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue
        .write_buffer(&keys_buf, 0, bytemuck::cast_slice(&keys_host));
    let states_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("states"),
        size: (OSTRIDE * DIM) as u64 * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue
        .write_buffer(&states_buf, 0, bytemuck::cast_slice(&states_host));
    let out_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out"),
        size: (CANDIDATES * OSTRIDE) as u64 * 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let layout = gpu
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scoring"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                uniform_entry(3),
            ],
        });

    let ctx = Ctx {
        layout,
        keys_buf,
        states_buf,
        out_buf,
        keys_host,
        states_host,
    };

    // ------------------------------------------------------------- runs
    if variants.iter().any(|v| v == "probe") {
        let lds = lds_cfg(1);
        let kt = kt_cfg(1, 4, 64, 0).unwrap();
        println!("\n== read path self-check ==");
        probe_read_check(&gpu, &ctx, &lds, &kt);
        probe_acc_check(&gpu, &ctx, &lds, &kt);
    }

    let mut rows: Vec<Row> = Vec::new();

    for &ns in &states_list {
        let lds = lds_cfg(ns);
        let mut kt_grid: Vec<KtCfg> = Vec::new();
        for t in [4u32, 8, 16] {
            for pk in [32u32, 64, 128] {
                for lds_mode in [1u32, 0] {
                    if let Some(c) = kt_cfg(ns, t, pk, lds_mode) {
                        if !kt_grid
                            .iter()
                            .any(|e| e.t == c.t && e.pk == c.pk && e.lds == c.lds)
                        {
                            kt_grid.push(c);
                        }
                    }
                }
            }
        }
        let kt_fallback = kt_grid
            .first()
            .copied()
            .unwrap_or_else(|| kt_cfg(ns, 4, 64, 0).expect("no valid key-tiled shape"));

        println!(
            "\n===== S = {ns} =====  lds-staged: {} groups x {} states, {} pairs/tile, {} thr | floors: keys {:.3} ms, fma {:.3} ms",
            lds.split,
            lds.nsps,
            lds.pk,
            lds.threads,
            KEY_MB / 190.0,
            (ns as f64) * (CANDIDATES as f64) * (DIM as f64) * 4.0 / FMA_PER_S * 1e3,
        );

        for v in &variants {
            match v.as_str() {
                "naive" => {
                    if let Some(r) = measure(
                        &gpu, &ctx, ns, &lds, &kt_fallback, "naive", "naive 1 cand/wg".into(),
                        "naive", 1, &["naive"], iters, verify_all,
                    ) {
                        rows.push(r);
                    }
                    if ns <= 8 {
                        if let Some(r) = measure(
                            &gpu, &ctx, ns, &lds, &kt_fallback, "naive", "naive_c4 4 cand/wg".into(),
                            "naive_c4", 4, &["naive_c4"], iters, verify_all,
                        ) {
                            rows.push(r);
                        }
                    }
                }
                "lds" => {
                    let label = format!("lds-staged {}x{} thr", lds.split, lds.lanes);
                    if let Some(r) = measure(
                        &gpu, &ctx, ns, &lds, &kt_fallback, "lds", label, "lds_staged", 1,
                        &["lds_staged"], iters, verify_all,
                    ) {
                        rows.push(r);
                    }
                }
                "kt" => {
                    for c in &kt_grid {
                        let label = format!(
                            "key-tiled T{} p{} {}x{} {}thr {}",
                            c.t,
                            c.pk,
                            c.cs,
                            c.ss,
                            c.threads,
                            if c.lds == 1 { "lds" } else { "l2" }
                        );
                        if let Some(r) = measure(
                            &gpu, &ctx, ns, &lds, c, "kt", label, "key_tiled", c.t,
                            &["key_tiled"], iters, verify_all,
                        ) {
                            rows.push(r);
                        }
                    }
                }
                other => println!("  unknown variant {other}"),
            }
        }
    }

    // ------------------------------------------------------------- report
    println!("\n== summary ==");
    println!(
        "{:>3} | {:<40} {:>8} {:>8} {:>9} {:>5}",
        "S", "variant", "ms/pass", "GB/s", "tok/s", "ok"
    );
    println!("{}", "-".repeat(82));
    for r in &rows {
        println!(
            "{:>3} | {:<40} {:>8.3} {:>8.1} {:>9.0} {:>5}",
            r.ns,
            r.label,
            r.ms,
            r.gbs,
            r.tok,
            if r.ok { "yes" } else { "NO" }
        );
    }

    println!("\nbest per state count:");
    for &ns in &states_list {
        let best = rows
            .iter()
            .filter(|r| r.ns == ns && r.ok)
            .min_by(|a, b| a.ms.partial_cmp(&b.ms).unwrap());
        match best {
            Some(b) => println!(
                "  S={:<3} {:<40} {:.3} ms/pass, {:.1} GB/s, {:.0} tok/s ({})",
                ns, b.label, b.ms, b.gbs, b.tok, b.variant
            ),
            None => println!("  S={:<3} no correct variant", ns),
        }
    }

    let bad: Vec<&Row> = rows.iter().filter(|r| !r.ok).collect();
    if !bad.is_empty() {
        println!("\nEXCLUDED (failed correctness):");
        for r in bad {
            println!("  S={:<3} {:<40} rel={:.2e}", r.ns, r.label, r.rel);
        }
    }

    println!(
        "\nfloors per pass: keys at 190 GB/s = {:.3} ms; fp32 FMA at 6.17 TFLOPS = S x {:.3} ms",
        KEY_MB / 190.0,
        (CANDIDATES as f64) * (DIM as f64) * 4.0 / FMA_PER_S * 1e3
    );
    println!(
        "adapter: {} | {:?} | wg storage {} B",
        gpu.info.name, gpu.info.backend, gpu.limits.max_compute_workgroup_storage_size
    );
}
