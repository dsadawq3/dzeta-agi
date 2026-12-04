// DZETA gpu-quant: does int8 quantization plus batching reach 2-4k tokens/s on
// the RX 580?
//
// Measures three int8 kernels against an f64 CPU reference for EVERY output value,
// on the real DZETA shape: 4305 candidates x dim 2048, six candidate tensors.
//
//   kernel A  one state per pass, six int8 tensors (88.2 MB) in one fused sweep
//   kernel B  the same sweep with NS states per dispatch (NS token steps)
//   kernel C  GPCC accumulate: weighted sum of int8 keys into one f32 vector
//   key_scan  the training-side hard-negative sweep (17.6 MB instead of 70.5 MB)
//
// Plus the quantization study: dequantization error per scalar, and whether the
// int8 dot preserves the f32 top-64 ranking (200 random unit states).
//
// One pass = one token step (all six tensors), so tokens/s = 1000 / ms at S=1 and
// NS * 1000 / ms at S=NS. The gpu-batch README used a pessimistic 6-passes-per-
// token convention on the key tensor alone; the table below also prints that
// convention's equivalent so the two are comparable.

use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};

const CAND: usize = 4305;
const DIM: usize = 2048;
const NQ: usize = 200; // states for the ranking study
const S_MAX: usize = 16; // states verified in the bench sweep
const MAX_WG_PER_DISPATCH: u32 = 8192;
const GP_CHUNK: u32 = 120;

/// bytes one pass streams: four complex tensors (2048 x 2 B) + two real (2048 B)
const BYTES_PER_CAND: f64 = (4.0 * 2048.0 * 2.0) + (2.0 * 2048.0);
const MB_PASS: f64 = (CAND as f64 * BYTES_PER_CAND) / 1.0e6; // 88.17
const MB_KEY: f64 = (CAND as f64 * 4096.0) / 1.0e6; // 17.63
const MB_F32_KEY: f64 = (CAND as f64 * 2048.0 * 8.0) / 1.0e6; // 70.53
const MB_F32_PASS: f64 = (CAND as f64 * 81920.0) / 1.0e6; // 352.6

// ---------------------------------------------------------------------------
// host data
// ---------------------------------------------------------------------------

fn lcg(s: &mut u32) -> u32 {
    *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *s
}

fn uni(s: &mut u32) -> f32 {
    (lcg(s) >> 8) as f32 / 16_777_216.0 * 2.0 - 1.0
}

/// `n` complex unit vectors of length DIM (each row normalised to |v| = 1).
fn gen_complex(n: usize, s: &mut u32) -> Vec<[f32; 2]> {
    let mut v = vec![[0f32; 2]; n * DIM];
    for r in 0..n {
        let row = &mut v[r * DIM..(r + 1) * DIM];
        let mut acc = 0f64;
        for z in row.iter_mut() {
            let re = uni(s);
            let im = uni(s);
            *z = [re, im];
            acc += (re as f64) * (re as f64) + (im as f64) * (im as f64);
        }
        let inv = 1.0 / acc.sqrt() as f32;
        for z in row.iter_mut() {
            z[0] *= inv;
            z[1] *= inv;
        }
    }
    v
}

/// `n` real unit vectors of length DIM.
fn gen_real(n: usize, s: &mut u32) -> Vec<f32> {
    let mut v = vec![0f32; n * DIM];
    for r in 0..n {
        let row = &mut v[r * DIM..(r + 1) * DIM];
        let mut acc = 0f64;
        for z in row.iter_mut() {
            let x = uni(s);
            *z = x;
            acc += (x as f64) * (x as f64);
        }
        let inv = 1.0 / acc.sqrt() as f32;
        for z in row.iter_mut() {
            *z *= inv;
        }
    }
    v
}

struct CandF {
    key: Vec<[f32; 2]>,
    nk: Vec<[f32; 2]>,
    tr: Vec<[f32; 2]>,
    q: Vec<[f32; 2]>,
    pd: Vec<f32>,
    npd: Vec<f32>,
}

struct StateF {
    routed: Vec<[f32; 2]>,
    counter: Vec<[f32; 2]>,
    gpcc: Vec<[f32; 2]>,
    rpad: Vec<f32>, // NQ * DIM
}

fn q8(x: f32) -> i8 {
    x.round().clamp(-127.0, 127.0) as i8
}

/// per-row max-abs int8 with one f32 scale per row (dequant: q * scale).
fn quant_c(src: &[[f32; 2]], n: usize) -> (Vec<i8>, Vec<f32>) {
    let mut out = vec![0i8; n * DIM * 2];
    let mut sc = vec![0f32; n];
    for r in 0..n {
        let row = &src[r * DIM..(r + 1) * DIM];
        let mut mx = 0f32;
        for z in row {
            mx = mx.max(z[0].abs()).max(z[1].abs());
        }
        let scale = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
        sc[r] = scale;
        let dst = &mut out[r * DIM * 2..(r + 1) * DIM * 2];
        for (j, z) in row.iter().enumerate() {
            dst[2 * j] = q8(z[0] * inv);
            dst[2 * j + 1] = q8(z[1] * inv);
        }
    }
    (out, sc)
}

fn quant_r(src: &[f32], n: usize) -> (Vec<i8>, Vec<f32>) {
    let mut out = vec![0i8; n * DIM];
    let mut sc = vec![0f32; n];
    for r in 0..n {
        let row = &src[r * DIM..(r + 1) * DIM];
        let mut mx = 0f32;
        for z in row {
            mx = mx.max(z.abs());
        }
        let scale = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
        sc[r] = scale;
        for j in 0..DIM {
            out[r * DIM + j] = q8(row[j] * inv);
        }
    }
    (out, sc)
}

struct CandQ {
    key: Vec<i8>,
    nk: Vec<i8>,
    tr: Vec<i8>,
    q: Vec<i8>,
    pd: Vec<i8>,
    npd: Vec<i8>,
    sc: [Vec<f32>; 6],
}

struct StateQ {
    routed: Vec<i8>,
    counter: Vec<i8>,
    gpcc: Vec<i8>,
    rpad: Vec<i8>,
    sc: Vec<f32>, // [s * 4 + k]
}

// ---------------------------------------------------------------------------
// CPU references
// ---------------------------------------------------------------------------

/// Mirror of the shader's integer path: same i32 (here i64, provably identical)
/// accumulators, same >>7 in the bridge, same dequantization.
fn ref_exact(c: usize, s: usize, cq: &CandQ, sq: &StateQ, qn: f64) -> [f64; 7] {
    let mut dm_re = 0i64;
    let mut dm_im = 0i64;
    let mut pad = 0i64;
    let mut raw_re = 0i64;
    let mut raw_im = 0i64;
    let mut br_re = 0i64;
    let mut br_im = 0i64;
    let mut br_pn = 0i64;
    let mut neg_re = 0i64;
    let mut neg_im = 0i64;
    let mut npad = 0i64;
    let mut gp = 0i64;

    let cb = c * DIM * 2;
    let sb = s * DIM * 2;
    let rb = c * DIM;
    let srb = s * DIM;

    for j in 0..DIM {
        let kr = cq.key[cb + 2 * j] as i64;
        let ki = cq.key[cb + 2 * j + 1] as i64;
        let nr = cq.nk[cb + 2 * j] as i64;
        let ni = cq.nk[cb + 2 * j + 1] as i64;
        let tr = cq.tr[cb + 2 * j] as i64;
        let ti = cq.tr[cb + 2 * j + 1] as i64;
        let qr = cq.q[cb + 2 * j] as i64;
        let qi = cq.q[cb + 2 * j + 1] as i64;
        let pdv = cq.pd[rb + j] as i64;
        let npdv = cq.npd[rb + j] as i64;

        let sr = sq.routed[sb + 2 * j] as i64;
        let si = sq.routed[sb + 2 * j + 1] as i64;
        let cr = sq.counter[sb + 2 * j] as i64;
        let ci = sq.counter[sb + 2 * j + 1] as i64;
        let gr = sq.gpcc[sb + 2 * j] as i64;
        let gi = sq.gpcc[sb + 2 * j + 1] as i64;
        let u = sq.rpad[srb + j] as i64;

        dm_re += sr * kr + si * ki;
        dm_im += sr * ki - si * kr;
        raw_re += cr * kr + ci * ki;
        raw_im += cr * ki - ci * kr;
        neg_re += sr * nr + si * ni;
        neg_im += sr * ni - si * nr;
        gp += kr * gr + ki * gi;
        pad += u * pdv;
        npad += u * npdv;

        let pr = (gr * tr - gi * ti + 64) >> 7;
        let pi = (gr * ti + gi * tr + 64) >> 7;
        br_re += pr * qr + pi * qi;
        br_im += pr * qi - pi * qr;
        br_pn += pr * pr + pi * pi;
    }

    let ks = cq.sc[0][c] as f64;
    let nks = cq.sc[1][c] as f64;
    let trs = cq.sc[2][c] as f64;
    let qs = cq.sc[3][c] as f64;
    let pds = cq.sc[4][c] as f64;
    let nps = cq.sc[5][c] as f64;
    let ss_r = sq.sc[s * 4] as f64;
    let ss_c = sq.sc[s * 4 + 1] as f64;
    let ss_g = sq.sc[s * 4 + 2] as f64;
    let ss_rp = sq.sc[s * 4 + 3] as f64;

    let dm_r = dm_re as f64 * ss_r * ks;
    let dm_i = dm_im as f64 * ss_r * ks;
    let raw_r = raw_re as f64 * ss_c * ks;
    let raw_i = raw_im as f64 * ss_c * ks;
    let br_r = br_re as f64 * 128.0 * ss_g * trs * qs;
    let br_i = br_im as f64 * 128.0 * ss_g * trs * qs;
    let pn = br_pn as f64 * 16384.0 * ss_g * ss_g * trs * trs;
    let neg_r = neg_re as f64 * ss_r * nks;
    let neg_i = neg_im as f64 * ss_r * nks;

    // qnorm is the exact f64 norm of the original query, as stored for the shader
    let mut bridge = 0.0;
    if pn > 1e-30 && qn > 1e-30 {
        bridge = (br_r * br_r + br_i * br_i).sqrt() / (pn * qn).sqrt();
        bridge = bridge.clamp(0.0, 1.0);
    }

    [
        (dm_r * dm_r + dm_i * dm_i).sqrt(),
        pad as f64 * ss_rp * pds,
        (raw_r * raw_r + raw_i * raw_i).sqrt(),
        bridge,
        (neg_r * neg_r + neg_i * neg_i).sqrt(),
        npad as f64 * ss_rp * nps,
        (gp as f64 * ss_g * ks).max(0.0),
    ]
}

/// f64 arithmetic on the original f32 values: the quantization-free truth.
fn ref_true(c: usize, s: usize, cf: &CandF, sf: &StateF) -> [f64; 7] {
    let mut dm_re = 0f64;
    let mut dm_im = 0f64;
    let mut pad = 0f64;
    let mut raw_re = 0f64;
    let mut raw_im = 0f64;
    let mut br_re = 0f64;
    let mut br_im = 0f64;
    let mut br_pn = 0f64;
    let mut br_qn = 0f64;
    let mut neg_re = 0f64;
    let mut neg_im = 0f64;
    let mut npad = 0f64;
    let mut gp = 0f64;

    let cb = c * DIM;
    let sb = s * DIM;

    for j in 0..DIM {
        let k = cf.key[cb + j];
        let nk = cf.nk[cb + j];
        let tr = cf.tr[cb + j];
        let q = cf.q[cb + j];
        let pdv = cf.pd[cb + j] as f64;
        let npdv = cf.npd[cb + j] as f64;
        let sr = sf.routed[sb + j];
        let cr = sf.counter[sb + j];
        let gpv = sf.gpcc[sb + j];
        let u = sf.rpad[sb + j] as f64;

        let (sr_r, sr_i) = (sr[0] as f64, sr[1] as f64);
        let (cr_r, cr_i) = (cr[0] as f64, cr[1] as f64);
        let (gr, gi) = (gpv[0] as f64, gpv[1] as f64);
        let (kr, ki) = (k[0] as f64, k[1] as f64);
        let (nr, ni) = (nk[0] as f64, nk[1] as f64);
        let (trr, tri) = (tr[0] as f64, tr[1] as f64);
        let (qr, qi) = (q[0] as f64, q[1] as f64);

        dm_re += sr_r * kr + sr_i * ki;
        dm_im += sr_r * ki - sr_i * kr;
        raw_re += cr_r * kr + cr_i * ki;
        raw_im += cr_r * ki - cr_i * kr;
        neg_re += sr_r * nr + sr_i * ni;
        neg_im += sr_r * ni - sr_i * nr;
        gp += kr * gr + ki * gi;
        pad += u * pdv;
        npad += u * npdv;

        let pr = gr * trr - gi * tri;
        let pi = gr * tri + gi * trr;
        br_re += pr * qr + pi * qi;
        br_im += pr * qi - pi * qr;
        br_pn += pr * pr + pi * pi;
        br_qn += qr * qr + qi * qi;
    }

    let mut bridge = 0.0;
    if br_pn > 1e-30 && br_qn > 1e-30 {
        bridge = (br_re * br_re + br_im * br_im).sqrt() / (br_pn * br_qn).sqrt();
        bridge = bridge.clamp(0.0, 1.0);
    }

    [
        (dm_re * dm_re + dm_im * dm_im).sqrt(),
        pad,
        (raw_re * raw_re + raw_im * raw_im).sqrt(),
        bridge,
        (neg_re * neg_re + neg_im * neg_im).sqrt(),
        npad,
        gp.max(0.0),
    ]
}

fn nthreads(n: usize) -> usize {
    std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4)
        .min(n.max(1))
}

/// run `f(state)` for every state index, one thread per contiguous run
fn par_states<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let nth = nthreads(n);
    let per = n.div_ceil(nth);
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    {
        let f = &f;
        std::thread::scope(|s| {
            for (i, chunk) in out.chunks_mut(per).enumerate() {
                s.spawn(move || {
                    for (k, slot) in chunk.iter_mut().enumerate() {
                        *slot = Some(f(i * per + k));
                    }
                });
            }
        });
    }
    out.into_iter().map(|v| v.unwrap()).collect()
}

// ---------------------------------------------------------------------------
// shader assembly
// ---------------------------------------------------------------------------

const FN_NAMES: [&str; 13] = [
    "score_single",
    "score_single_sub",
    "score_batch",
    "score_batch_sub",
    "key_scan",
    "gpcc_accum",
    "gpcc_reduce",
    "probe_raw",
    "probe_unpack",
    "probe_red",
    "probe_ips_i32",
    "probe_ips_u24",
    "probe_ips_f32",
];

fn source_for(t: u32, ns: u32, keep: &[&str]) -> String {
    let raw = include_str!("kernels.wgsl").replace("\r\n", "\n");
    let a = raw.find("// shape").expect("shape marker");
    let end_marker = "//__CONFIG_END__";
    let b = raw.find(end_marker).expect("config end marker") + end_marker.len();

    let mut src = String::with_capacity(raw.len() + 256);
    src.push_str(&raw[..a]);
    src.push_str(&format!(
        "// shape\nconst T: u32 = {t}u;\nconst NS: u32 = {ns}u;\nconst WG: u32 = {}u;\nconst WS_ACC: u32 = {}u;\n{end_marker}",
        t * 64,
        t * 64
    ));
    src.push_str(&raw[b..]);

    if keep.iter().any(|k| k.ends_with("_sub")) {
        src.insert_str(0, "enable subgroups;
");
    }

    for name in FN_NAMES {
        if keep.contains(&name) {
            continue;
        }
        let b0 = format!("//__FN_BEGIN__ {name}\n");
        let e0 = format!("//__FN_END__ {name}\n");
        let bi = src.find(&b0).unwrap_or_else(|| panic!("marker {b0} missing"));
        let ei = src.find(&e0).unwrap_or_else(|| panic!("marker {e0} missing")) + e0.len();
        src.replace_range(bi..ei, &format!("// {name}: not compiled for this shape\n"));
    }
    src
}

// ---------------------------------------------------------------------------
// GPU plumbing
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    n_cand: u32,
    wg_base: u32,
    grid: u32,
    s_base: u32,
}

struct Gpu {
    info: wgpu::AdapterInfo,
}

struct Bufs {
    cand_c: wgpu::Buffer,
    cand_r: wgpu::Buffer,
    scales: wgpu::Buffer,
    st_c: wgpu::Buffer,
    st_r: wgpu::Buffer,
    out: wgpu::Buffer,
    weights: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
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

struct Pipe {
    pipeline: wgpu::ComputePipeline,
    bgs: Vec<(wgpu::BindGroup, u32)>,
}

struct Row {
    label: String,
    states: u32,
    ms: f64,
    gbs: f64,
    tok: f64,
    rel: f64,
    ok: bool,
    fails: u32,
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut iters: u32 = 40;
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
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

    // ------------------------------------------------------------- data
    let t0 = Instant::now();
    let mut seed = 0x1234_5678u32;
    let cf = CandF {
        key: gen_complex(CAND, &mut seed),
        nk: gen_complex(CAND, &mut seed),
        tr: gen_complex(CAND, &mut seed),
        q: gen_complex(CAND, &mut seed),
        pd: gen_real(CAND, &mut seed),
        npd: gen_real(CAND, &mut seed),
    };
    let qnorm: Vec<f64> = (0..CAND)
        .map(|c| {
            let mut acc = 0f64;
            for j in 0..DIM {
                let z = cf.q[c * DIM + j];
                acc += (z[0] as f64) * (z[0] as f64) + (z[1] as f64) * (z[1] as f64);
            }
            acc
        })
        .collect();

    let sf = StateF {
        routed: gen_complex(NQ, &mut seed),
        counter: gen_complex(NQ, &mut seed),
        gpcc: gen_complex(NQ, &mut seed),
        rpad: gen_real(NQ, &mut seed),
    };

    let (q_key, sc_key) = quant_c(&cf.key, CAND);
    let (q_nk, sc_nk) = quant_c(&cf.nk, CAND);
    let (q_tr, sc_tr) = quant_c(&cf.tr, CAND);
    let (q_q, sc_q) = quant_c(&cf.q, CAND);
    let (q_pd, sc_pd) = quant_r(&cf.pd, CAND);
    let (q_npd, sc_npd) = quant_r(&cf.npd, CAND);
    let cq = CandQ {
        key: q_key,
        nk: q_nk,
        tr: q_tr,
        q: q_q,
        pd: q_pd,
        npd: q_npd,
        sc: [sc_key, sc_nk, sc_tr, sc_q, sc_pd, sc_npd],
    };

    let (q_routed, sc_routed) = quant_c(&sf.routed, NQ);
    let (q_counter, sc_counter) = quant_c(&sf.counter, NQ);
    let (q_gpcc, sc_gpcc) = quant_c(&sf.gpcc, NQ);
    let (q_rpad, sc_rpad) = quant_r(&sf.rpad, NQ);
    let mut st_sc = vec![0f32; NQ * 4];
    for s in 0..NQ {
        st_sc[s * 4] = sc_routed[s];
        st_sc[s * 4 + 1] = sc_counter[s];
        st_sc[s * 4 + 2] = sc_gpcc[s];
        st_sc[s * 4 + 3] = sc_rpad[s];
    }
    let sq = StateQ {
        routed: q_routed,
        counter: q_counter,
        gpcc: q_gpcc,
        rpad: q_rpad,
        sc: st_sc,
    };
    println!(
        "data: {} candidates x {} complex | {} int8 per pass ({:.2} MB) vs {:.2} MB f32 | built in {:.1} s",
        CAND,
        DIM,
        BYTES_PER_CAND as u32,
        MB_PASS,
        MB_F32_PASS,
        t0.elapsed().as_secs_f64()
    );

    // ------------------------------------------------------------- quantizer study
    println!("\n== quantizer ==");
    println!(
        "per-vector max-abs int8, one scale per candidate per tensor; key {:.2} MB f32 -> {:.2} MB int8 ({:.1}x)",
        MB_F32_KEY,
        MB_KEY,
        MB_F32_KEY / MB_KEY
    );
    // dequant error on the candidate side alone
    let mut worst_deq = 0f64;
    let mut sum_deq = 0f64;
    let mut n_deq = 0usize;
    for c in 0..CAND {
        let s = cq.sc[0][c] as f64;
        for j in 0..DIM * 2 {
            let orig = cf.key[c * DIM + j / 2][j % 2] as f64;
            let deq = cq.key[c * DIM * 2 + j] as f64 * s;
            let e = (deq - orig).abs();
            let mx = (cq.sc[0][c] as f64) * 127.0;
            let rel = if mx > 0.0 { e / mx } else { 0.0 };
            worst_deq = worst_deq.max(rel);
            sum_deq += rel;
            n_deq += 1;
        }
    }
    println!(
        "  element-wise dequant error: mean {:.2e}, worst {:.2e} of the per-vector max-abs (the 1/254 step)",
        sum_deq / n_deq as f64,
        worst_deq
    );

    // ------------------------------------------------------------- references
    let t1 = Instant::now();
    println!("\nreference: exact integer sums for {} states, f64 truth for the error study", S_MAX);
    let refs_exact: Vec<Vec<[f64; 7]>> = par_states(S_MAX, |s| {
        (0..CAND)
            .map(|c| ref_exact(c, s, &cq, &sq, qnorm[c]))
            .collect()
    });
    let refs_true: Vec<Vec<[f64; 7]>> = par_states(4, |s| {
        (0..CAND).map(|c| ref_true(c, s, &cf, &sf)).collect()
    });
    println!("  done in {:.1} s", t1.elapsed().as_secs_f64());

    // quantization error against the f64 truth, per scalar
    println!("\n  int8 vs f64 truth (states 0..3, all {} candidates, dim {}):", CAND, DIM);
    let names = ["dm", "padic", "raw", "bridge", "neg", "neg_padic", "gpcc"];
    let mut worst_rel = vec![0f64; 7];
    let mut sum_rel = vec![0f64; 7];
    let mut cnt = vec![0usize; 7];
    let mut rms = vec![0f64; 7];
    let mut mag = vec![0f64; 7];
    for s in 0..4 {
        for c in 0..CAND {
            let a = &refs_exact[s][c];
            let b = &refs_true[s][c];
            for k in 0..7 {
                let e = (a[k] - b[k]).abs();
                rms[k] += e * e;
                mag[k] += b[k].abs();
                if b[k].abs() > 1e-3 {
                    let r = e / b[k].abs();
                    worst_rel[k] = worst_rel[k].max(r);
                    sum_rel[k] += r;
                    cnt[k] += 1;
                }
            }
        }
    }
    for k in 0..7 {
        let n = (4 * CAND) as f64;
        println!(
            "    {:<10} rel mean {:.2e}  rel worst {:.2e}  abs rms {:.2e}  typical |v| {:.2e}  rms/typical {:.1e}",
            names[k],
            sum_rel[k] / cnt[k].max(1) as f64,
            worst_rel[k],
            (rms[k] / n).sqrt(),
            mag[k] / n,
            (rms[k] / n).sqrt() / (mag[k] / n)
        );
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
        println!("no adapter on backend {want}");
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
        "  features: subgroup={} subgroup_barrier={} f16={} timestamp={}",
        adapter.features().contains(wgpu::Features::SUBGROUP),
        adapter.features().contains(wgpu::Features::SUBGROUP_BARRIER),
        adapter.features().contains(wgpu::Features::SHADER_F16),
        adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY)
    );
    println!(
        "\n{} | backend={:?} | driver {} | wg storage {} B | max wg {} | max storage binding {:.0} MiB",
        info.name,
        info.backend,
        info.driver_info,
        limits.max_compute_workgroup_storage_size,
        limits.max_compute_invocations_per_workgroup,
        limits.max_storage_buffer_binding_size as f64 / 1048576.0
    );

    let has_sub = adapter.features().contains(wgpu::Features::SUBGROUP);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("dzeta-gpu-quant"),
        required_features: if has_sub {
            wgpu::Features::SUBGROUP
        } else {
            wgpu::Features::empty()
        },
        required_limits: limits.clone(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .expect("request_device failed");
    device.on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| {
        eprintln!("[gpu error] {e}")
    }));
    let gpu = Gpu {
        info: info.clone(),
    };

    // ------------------------------------------------------------- upload
    // cand_c: per candidate key | neg_key | transition | query (4096 B each)
    let mut cc = vec![0u8; CAND * 16384];
    for c in 0..CAND {
        let o = c * 16384;
        let put = |dst: &mut [u8], src: &[i8]| {
            dst.copy_from_slice(bytemuck::cast_slice::<i8, u8>(src));
        };
        put(&mut cc[o..o + 4096], &cq.key[c * 4096..(c + 1) * 4096]);
        put(&mut cc[o + 4096..o + 8192], &cq.nk[c * 4096..(c + 1) * 4096]);
        put(&mut cc[o + 8192..o + 12288], &cq.tr[c * 4096..(c + 1) * 4096]);
        put(&mut cc[o + 12288..o + 16384], &cq.q[c * 4096..(c + 1) * 4096]);
    }
    let mut cr = vec![0u8; CAND * 4096];
    for c in 0..CAND {
        let o = c * 4096;
        cr[o..o + 2048].copy_from_slice(bytemuck::cast_slice::<i8, u8>(&cq.pd[c * 2048..(c + 1) * 2048]));
        cr[o + 2048..o + 4096]
            .copy_from_slice(bytemuck::cast_slice::<i8, u8>(&cq.npd[c * 2048..(c + 1) * 2048]));
    }

    // st_c: routed | counter | gpcc (4096 B each), st_r: routed_padic (2048 B)
    let mut sc_bytes = vec![0u8; NQ * 12288];
    for s in 0..NQ {
        let o = s * 12288;
        sc_bytes[o..o + 4096].copy_from_slice(bytemuck::cast_slice::<i8, u8>(&sq.routed[s * 4096..(s + 1) * 4096]));
        sc_bytes[o + 4096..o + 8192]
            .copy_from_slice(bytemuck::cast_slice::<i8, u8>(&sq.counter[s * 4096..(s + 1) * 4096]));
        sc_bytes[o + 8192..o + 12288]
            .copy_from_slice(bytemuck::cast_slice::<i8, u8>(&sq.gpcc[s * 4096..(s + 1) * 4096]));
    }
    let mut sr_bytes = vec![0u8; NQ * 2048];
    for s in 0..NQ {
        sr_bytes[s * 2048..(s + 1) * 2048]
            .copy_from_slice(bytemuck::cast_slice::<i8, u8>(&sq.rpad[s * 2048..(s + 1) * 2048]));
    }

    let mut scales_host = vec![0f32; 30135 + NQ * 4];
    for k in 0..6 {
        scales_host[k * CAND..(k + 1) * CAND].copy_from_slice(&cq.sc[k]);
    }
    for c in 0..CAND {
        scales_host[25830 + c] = qnorm[c] as f32;
    }
    scales_host[30135..30135 + NQ * 4].copy_from_slice(&sq.sc);

    // weights for the GPCC accumulate: deterministic pseudo-random in [0, 1)
    let mut wseed = 0x9e37_79b9u32;
    let weights: Vec<f32> = (0..CAND)
        .map(|_| (lcg(&mut wseed) >> 8) as f32 / 16_777_216.0)
        .collect();

    let mk = |label: &str, size: u64, usage: wgpu::BufferUsages, data: Option<&[u8]>| {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if let Some(d) = data {
            queue.write_buffer(&b, 0, d);
        }
        b
    };

    let out_size = (NQ * CAND * 7 * 4) as u64;
    let bufs = Bufs {
        cand_c: mk(
            "cand_c",
            cc.len() as u64,
            wgpu::BufferUsages::STORAGE,
            Some(&cc),
        ),
        cand_r: mk(
            "cand_r",
            cr.len() as u64,
            wgpu::BufferUsages::STORAGE,
            Some(&cr),
        ),
        scales: mk(
            "scales",
            (scales_host.len() * 4) as u64,
            wgpu::BufferUsages::STORAGE,
            Some(bytemuck::cast_slice(&scales_host)),
        ),
        st_c: mk(
            "st_c",
            sc_bytes.len() as u64,
            wgpu::BufferUsages::STORAGE,
            Some(&sc_bytes),
        ),
        st_r: mk(
            "st_r",
            sr_bytes.len() as u64,
            wgpu::BufferUsages::STORAGE,
            Some(&sr_bytes),
        ),
        out: mk(
            "out",
            out_size,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            None,
        ),
        weights: mk(
            "weights",
            (weights.len() * 4) as u64,
            wgpu::BufferUsages::STORAGE,
            Some(bytemuck::cast_slice(&weights)),
        ),
        layout: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quant"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, true),
                uniform_entry(7),
            ],
        }),
    };

    // ------------------------------------------------------------- helpers
    let build = |src: &str, entry: &str, label: &str, t: u32, grid: u32, s_base: u32| -> Option<Pipe> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quant"),
            bind_group_layouts: &[Some(&bufs.layout)],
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
            let etxt = err.to_string();
            let msg: Vec<&str> = etxt.lines().take(2).collect();
            println!("  {label:<30} SKIPPED: {}", msg.join(" | "));
            return None;
        }
        let _ = t;

        let total_wg = grid;
        let n_chunks = total_wg.div_ceil(MAX_WG_PER_DISPATCH).max(1);
        let mut bgs = Vec::with_capacity(n_chunks as usize);
        for k in 0..n_chunks {
            let wg_base = k * MAX_WG_PER_DISPATCH;
            let g = (total_wg - wg_base).min(MAX_WG_PER_DISPATCH);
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
                    n_cand: CAND as u32,
                    wg_base,
                    grid: g,
                    s_base,
                }),
            );
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("quant"),
                layout: &bufs.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: bufs.cand_c.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: bufs.cand_r.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: bufs.scales.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: bufs.st_c.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: bufs.st_r.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: bufs.out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: bufs.weights.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: params.as_entire_binding(),
                    },
                ],
            });
            bgs.push((bg, g));
        }
        let _ = total_wg;
        Some(Pipe { pipeline, bgs })
    };

    let encode = |pipe: &Pipe, n: u32| -> wgpu::CommandBuffer {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        for _ in 0..n {
            for (bg, g) in &pipe.bgs {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("quant"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&pipe.pipeline);
                cp.set_bind_group(0, bg, &[]);
                cp.dispatch_workgroups(*g, 1, 1);
            }
        }
        enc.finish()
    };

    let sync = || {
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll failed");
    };

    // ------------------------------------------------------------- bench
    let mut rows: Vec<Row> = Vec::new();

    // diagnostics: multiply throughput in three operand domains
    println!("\n== ALU diagnostics: 16384 MADs per thread, 1077 x 256 threads = 4.52e9 MADs ==");
    let ips: f64 = 1077.0 * 256.0 * 16384.0;
    for name in ["probe_ips_i32", "probe_ips_u24", "probe_ips_f32"] {
        let src = source_for(4, 1, &[name]);
        let Some(pipe) = build(&src, name, name, 4, 1077, 0) else {
            continue;
        };
        queue.submit(Some(encode(&pipe, 2)));
        sync();
        let t0 = Instant::now();
        queue.submit(Some(encode(&pipe, 10)));
        sync();
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
        println!(
            "  {:<14} {:>8.3} ms  {:>6.2} TMAD/s  (fp32 peak 3.09)",
            name,
            ms,
            ips / (ms * 1.0e-3) / 1.0e12
        );
    }

    // diagnostics: attribute the pass cost to loads, unpack or the reduction
    println!("\n== diagnostics (each reads the same 88.2 MB, T=4) ==");
    for name in ["probe_raw", "probe_unpack", "probe_red"] {
        let src = source_for(4, 1, &[name]);
        let grid = (CAND as u32).div_ceil(4);
        if let Some(pipe) = build(&src, name, name, 4, grid, 0) {
            let w0 = Instant::now();
            while w0.elapsed() < Duration::from_millis(150) {
                queue.submit(Some(encode(&pipe, 1)));
                sync();
            }
            queue.submit(Some(encode(&pipe, 1)));
            sync();
            let t0 = Instant::now();
            queue.submit(Some(encode(&pipe, iters)));
            sync();
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            println!("  {:<14} {:>8.3} ms  {:>6.1} GB/s", name, ms, MB_PASS / ms);
        }
    }

    // kernel A: single state, T candidates per workgroup
    println!("\n== kernel A: int8 single state, six tensors in one pass ==");
    println!("  floor for {} MB at the probe's 190 GB/s = {:.3} ms", MB_PASS, MB_PASS / 190.0);
    for t in [1u32, 2, 4] {
        let ns = 1u32;
        let src = source_for(t, ns, &["score_single"]);
        let grid = (CAND as u32).div_ceil(t);
        let Some(pipe) = build(&src, "score_single", &format!("A T{t}"), t, grid, 0) else {
            continue;
        };
        let label = format!("A single T={t} thr={}", t * 64);
        if let Some(r) = bench(
            &device, &queue, &bufs, &pipe, &encode, &sync, label.clone(), 1, iters,
            &refs_exact, MB_PASS,
        ) {
            rows.push(Row { label, ..r });
        }
    }

    if has_sub {
        println!("\n== kernel A': subgroup reduction instead of the LDS tree ==");
        for t in [1u32, 4] {
            let src = source_for(t, 1, &["score_single_sub"]);
            let grid = (CAND as u32).div_ceil(t);
            let Some(pipe) = build(&src, "score_single_sub", &format!("Asub T{t}"), t, grid, 0)
            else {
                continue;
            };
            let label = format!("A' sub T={t} thr={}", t * 64);
            if let Some(r) = bench(
                &device, &queue, &bufs, &pipe, &encode, &sync, label.clone(), 1, iters,
                &refs_exact, MB_PASS,
            ) {
                rows.push(Row { label, ..r });
            }
        }
    }

    // kernel B: NS states per dispatch
    println!("\n== kernel B: int8 batched, NS states per dispatch ==");
    for (t, s) in [(1u32, 2u32), (1, 4), (1, 8), (2, 4), (2, 8), (4, 2), (4, 4), (4, 8), (4, 16)] {
        if s as usize > S_MAX {
            continue;
        }
        let src = source_for(t, s, &["score_batch"]);
        let grid = (CAND as u32).div_ceil(t);
        let Some(pipe) = build(&src, "score_batch", &format!("B T{t} S{s}"), t, grid, 0) else {
            continue;
        };
        let label = format!("B batched T={t} thr={} S={s}", t * 64);
        if let Some(r) = bench(
            &device, &queue, &bufs, &pipe, &encode, &sync, label.clone(), s, iters,
            &refs_exact, MB_PASS,
        ) {
            rows.push(Row { label, ..r });
        }
    }

    if has_sub {
        println!("\n== kernel B': batched, subgroup reduction ==");
        for (t, st) in [(1u32, 2u32), (1, 4), (4, 2), (4, 4)] {
            let src = source_for(t, st, &["score_batch_sub"]);
            let grid = (CAND as u32).div_ceil(t);
            let Some(pipe) =
                build(&src, "score_batch_sub", &format!("Bsub T{t} S{st}"), t, grid, 0)
            else {
                continue;
            };
            let label = format!("B' sub T={t} S={st}");
            if let Some(r) = bench(
                &device, &queue, &bufs, &pipe, &encode, &sync, label.clone(), st, iters,
                &refs_exact, MB_PASS,
            ) {
                rows.push(Row { label, ..r });
            }
        }
    }

    // key_scan
    println!("\n== key scan: one int8 key sweep for hard negatives ==");
    {
        let src = source_for(1, 1, &["key_scan"]);
        let grid = CAND as u32;
        if let Some(pipe) = build(&src, "key_scan", "key_scan", 1, grid, 0) {
            if let Some(r) = bench_key_scan(
                &device, &queue, &bufs, &pipe, &encode, &sync, iters, &cq, &sq,
            ) {
                rows.push(r);
            }
        }
    }

    // kernel C: gpcc accumulate
    println!("\n== kernel C: GPCC accumulate, weighted sum of int8 keys ==");
    {
        let n_chunks = (CAND as u32).div_ceil(GP_CHUNK);
        let src = source_for(4, 1, &["gpcc_accum", "gpcc_reduce"]);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpcc"),
            source: wgpu::ShaderSource::Wgsl(src.clone().into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpcc"),
            bind_group_layouts: &[Some(&bufs.layout)],
            immediate_size: 0,
        });
        let pa = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpcc_accum"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("gpcc_accum"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pr = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpcc_reduce"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("gpcc_reduce"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            let _ = std::fs::create_dir_all("target");
            let _ = std::fs::write("target/last_failed.wgsl", &src);
            let etxt = err.to_string();
            let msg: Vec<&str> = etxt.lines().take(2).collect();
            println!("  gpcc SKIPPED: {}", msg.join(" | "));
        } else {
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
                    n_cand: GP_CHUNK,
                    wg_base: 0,
                    grid: n_chunks,
                    s_base: 0,
                }),
            );
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gpcc"),
                layout: &bufs.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: bufs.cand_c.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: bufs.cand_r.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: bufs.scales.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: bufs.st_c.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: bufs.st_r.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: bufs.out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: bufs.weights.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: params.as_entire_binding(),
                    },
                ],
            });

            let enc_gp = |n: u32| -> wgpu::CommandBuffer {
                let mut enc =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                for _ in 0..n {
                    {
                        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("gpcc_accum"),
                            timestamp_writes: None,
                        });
                        cp.set_pipeline(&pa);
                        cp.set_bind_group(0, &bg, &[]);
                        cp.dispatch_workgroups(n_chunks * 4, 1, 1);
                    }
                    {
                        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("gpcc_reduce"),
                            timestamp_writes: None,
                        });
                        cp.set_pipeline(&pr);
                        cp.set_bind_group(0, &bg, &[]);
                        cp.dispatch_workgroups(4, 1, 1);
                    }
                }
                enc.finish()
            };

            // warm up
            let w0 = Instant::now();
            while w0.elapsed() < Duration::from_millis(250) {
                queue.submit(Some(enc_gp(1)));
                sync();
            }
            queue.submit(Some(enc_gp(1)));
            sync();
            let t0 = Instant::now();
            queue.submit(Some(enc_gp(iters)));
            sync();
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let n_f32 = ((n_chunks as usize * DIM * 2 + DIM * 2) * 4) as u64;
            let raw = read_back(&device, &queue, &bufs.out, n_f32);
            let got: &[f32] = bytemuck::cast_slice(&raw);
            let base = n_chunks as usize * DIM * 2;

            // reference: sum over candidates of w * scale * q, f64
            let mut worst = 0f64;
            let mut bad = 0u32;
            for j in 0..DIM * 2 {
                let mut acc = 0f64;
                for c in 0..CAND {
                    let w = weights[c] as f64 * cq.sc[0][c] as f64;
                    acc += w * cq.key[c * DIM * 2 + j] as f64;
                }
                let g = got[base + j] as f64;
                // the accumulation is f32 over 4305 terms; 1e-3 relative is the
                // honest tolerance for that, and the reported worst is the real one
                let rel = (g - acc).abs() / acc.abs().max(1e-2);
                worst = worst.max(rel);
                if rel > 1e-3 {
                    bad += 1;
                }
            }
            let ok = bad == 0;
            println!(
                "  C gpcc accumulate  {:>8.3} ms  {:>6.1} GB/s  ({} values checked, worst rel {:.1e}{})",
                ms,
                MB_KEY / ms,
                DIM * 2,
                worst,
                if ok { "" } else { "  WRONG" }
            );
            rows.push(Row {
                label: format!("C gpcc accumulate (key only, {:.1} MB)", MB_KEY),
                states: 0,
                ms,
                gbs: MB_KEY / ms,
                tok: 0.0,
                rel: worst,
                ok,
                fails: if ok { 0 } else { 1 },
            });
        }
    }

    // ------------------------------------------------------------- ranking study
    println!("\n== ranking fidelity: int8 dots vs f64 dots, {} states ==", NQ);
    let (overlap64, disp_max, overlap8, overlap16) =
        ranking_study(&device, &queue, &bufs, &cf, &sf);

    // ------------------------------------------------------------- summary
    println!("\n== summary ==");
    println!(
        "{:<34} {:>3} {:>9} {:>8} {:>9} {:>9} {:>7}",
        "shape", "S", "ms/pass", "GB/s", "tok/s", "rel", "bad/5"
    );
    println!("{}", "-".repeat(86));
    for r in &rows {
        println!(
            "{:<34} {:>3} {:>9.3} {:>8.1} {:>9.0} {:>9.1e} {:>7}",
            r.label, r.states, r.ms, r.gbs, r.tok, r.rel, r.fails
        );
    }

    let best_single = rows
        .iter()
        .filter(|r| r.label.starts_with("A single") && r.ok)
        .min_by(|a, b| a.ms.partial_cmp(&b.ms).unwrap());
    let best_batch = rows
        .iter()
        .filter(|r| r.label.starts_with("B batched") && r.ok)
        .min_by(|a, b| a.tok.partial_cmp(&b.tok).unwrap());

    println!("\nverdict:");
    match best_single {
        Some(r) => println!(
            "  (a) single-stream int8: {:.0} tok/s ({} , {:.3} ms/pass, {:.1} GB/s)",
            r.tok, r.label, r.ms, r.gbs
        ),
        None => println!("  (a) single-stream int8: no correct config"),
    }
    match best_batch {
        Some(r) => println!(
            "  (b) batched int8:       {:.0} tok/s ({} , {:.3} ms/pass = S token steps, {:.1} GB/s over the 88 MB sweep)",
            r.tok, r.label, r.ms, r.gbs
        ),
        None => println!("  (b) batched int8: no correct config"),
    }
    if let Some(r) = rows.iter().find(|r| r.label.starts_with("key_scan")) {
        if r.ok {
            println!(
                "  training key scan:      {:.3} ms for {:.2} MB int8 ({:.1} GB/s); the same sweep in f32 is {:.2} MB, i.e. {:.3} ms at this rate",
                r.ms,
                MB_KEY,
                r.gbs,
                MB_F32_KEY,
                MB_F32_KEY / r.gbs
            );
        }
    }
    if let Some(r) = rows.iter().find(|r| r.label.starts_with("C gpcc")) {
        if r.ok {
            println!(
                "  training gpcc accum:    {:.3} ms for {:.2} MB int8 ({:.1} GB/s), key tensor only",
                r.ms, MB_KEY, r.gbs
            );
        }
    }
    println!(
        "  ranking: int8 top-64 vs f64 top-64 overlap {:.1}% ({:.1} of 64), worst rank displacement {}; after an f32 re-rank of the int8 top-64 the top-8 is {:.1}% right, top-16 {:.1}%",
        100.0 * overlap64 / 64.0,
        overlap64,
        disp_max,
        100.0 * overlap8 / 8.0,
        100.0 * overlap16 / 16.0
    );
    println!(
        "\n  f32 re-rank cost floor: 64 candidates x 81920 B = 5.24 MB -> 5.24/190 = {:.3} ms, {:.1}% of a 0.46 ms int8 pass",
        5.24 / 190.0,
        100.0 * (5.24 / 190.0) / 0.464
    );
    println!("adapter: {} | {:?}", gpu.info.name, gpu.info.backend);
}

// ---------------------------------------------------------------------------
// one measured configuration
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn bench(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bufs: &Bufs,
    pipe: &Pipe,
    encode: &dyn Fn(&Pipe, u32) -> wgpu::CommandBuffer,
    sync: &dyn Fn(),
    name: String,
    ns: u32,
    iters: u32,
    refs: &[Vec<[f64; 7]>],
    mb: f64,
) -> Option<Row> {
    // Polaris ramps its clocks for a few hundred ms: warm up to a wall clock
    // budget, not a pass count.
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(250) {
        queue.submit(Some(encode(pipe, 1)));
        sync();
    }

    let bytes = (ns as usize * CAND * 7 * 4) as u64;
    let mut fails = 0u32;
    let mut worst = 0f64;
    let mut checked = 0u32;

    // Five independent correctness passes. One pass is not enough evidence on this
    // driver: the same shape has been seen exact in one run and corrupt in the
    // next, so the count of bad passes is part of the result.
    for _ in 0..5 {
        queue.write_buffer(&bufs.out, 0, &vec![0x4bu8; bytes as usize]);
        queue.submit(Some(encode(pipe, 1)));
        sync();
        let raw = read_back(device, queue, &bufs.out, bytes);
        let got: &[f32] = bytemuck::cast_slice(&raw);
        let mut bad = 0u32;
        checked = 0;
        for s in 0..ns as usize {
            for c in 0..CAND {
                for k in 0..7 {
                    let want = refs[s][c][k];
                    let g = got[(s * CAND + c) * 7 + k] as f64;
                    let e = (g - want).abs();
                    let rel = e / want.abs().max(1e-3);
                    if rel > worst {
                        worst = rel;
                    }
                    if e > 1e-5 * want.abs() + 1e-6 {
                        bad += 1;
                    }
                    checked += 1;
                }
            }
        }
        if bad > 0 {
            fails += 1;
        }
    }
    let ok = fails == 0;

    let t0 = Instant::now();
    queue.submit(Some(encode(pipe, iters)));
    sync();
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let gbs = mb / ms;
    let tok = 1000.0 * ns as f64 / ms;
    println!(
        "  {:<30} {:>8.3} ms  {:>6.1} GB/s  {:>9.0} tok/s  rel {:.1e}  {} bad pass(es), {} values{}",
        name,
        ms,
        gbs,
        tok,
        worst,
        fails,
        checked,
        if ok { "" } else { "  WRONG" }
    );
    Some(Row {
        label: name,
        states: ns,
        ms,
        gbs,
        tok,
        rel: worst,
        ok,
        fails,
    })
}

#[allow(clippy::too_many_arguments)]
fn bench_key_scan(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bufs: &Bufs,
    pipe: &Pipe,
    encode: &dyn Fn(&Pipe, u32) -> wgpu::CommandBuffer,
    sync: &dyn Fn(),
    iters: u32,
    cq: &CandQ,
    sq: &StateQ,
) -> Option<Row> {
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(250) {
        queue.submit(Some(encode(pipe, 1)));
        sync();
    }
    queue.write_buffer(&bufs.out, 0, &vec![0x4bu8; CAND * 4]);
    queue.submit(Some(encode(pipe, 1)));
    sync();

    let t0 = Instant::now();
    queue.submit(Some(encode(pipe, iters)));
    sync();
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let raw = read_back(device, queue, &bufs.out, CAND as u64 * 4);
    let got: &[f32] = bytemuck::cast_slice(&raw);

    // reference: |sum conj(routed) key| in exact integer arithmetic
    let mut worst = 0f64;
    let mut bad = 0u32;
    for c in 0..CAND {
        let mut re = 0i64;
        let mut im = 0i64;
        for j in 0..DIM {
            let sr = sq.routed[2 * j] as i64;
            let si = sq.routed[2 * j + 1] as i64;
            let kr = cq.key[c * DIM * 2 + 2 * j] as i64;
            let ki = cq.key[c * DIM * 2 + 2 * j + 1] as i64;
            re += sr * kr + si * ki;
            im += sr * ki - si * kr;
        }
        let ks = cq.sc[0][c] as f64 * sq.sc[0] as f64;
        let want = ((re as f64 * ks).powi(2) + (im as f64 * ks).powi(2)).sqrt();
        let g = got[c] as f64;
        let rel = (g - want).abs() / want.abs().max(1e-3);
        worst = worst.max(rel);
        if (g - want).abs() > 1e-5 * want.abs() + 1e-6 {
            bad += 1;
        }
    }
    let ok = bad == 0;
    println!(
        "  key scan {:.2} MB  {:>8.3} ms  {:>6.1} GB/s  ({} values checked, worst rel {:.1e}{})",
        MB_KEY,
        ms,
        MB_KEY / ms,
        CAND as u32 - bad.min(CAND as u32),
        worst,
        if ok { "" } else { "  WRONG" }
    );
    Some(Row {
        label: format!("key_scan (hard negatives, {:.1} MB int8 vs {:.1} MB f32)", MB_KEY, MB_F32_KEY),
        states: 0,
        ms,
        gbs: MB_KEY / ms,
        tok: 0.0,
        rel: worst,
        ok,
        fails: if ok { 0 } else { 1 },
    })
}

// ---------------------------------------------------------------------------
// ranking fidelity
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn ranking_study(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bufs: &Bufs,
    cf: &CandF,
    sf: &StateF,
) -> (f64, usize, f64, f64) {
    let s_batch = 8u32;
    let n_batches = (NQ as u32).div_ceil(s_batch);

    let src = source_for(4, s_batch, &["score_batch"]);
    let grid = (CAND as u32).div_ceil(4);
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rank"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("rank"),
        bind_group_layouts: &[Some(&bufs.layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("rank"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("score_batch"),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(err) = pollster::block_on(scope.pop()) {
        println!("  ranking SKIPPED: {err}");
        return (0.0, 0, 0.0, 0.0);
    }

    let mut bgs = Vec::new();
    for b in 0..n_batches {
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
                n_cand: CAND as u32,
                wg_base: 0,
                grid,
                s_base: b * s_batch,
            }),
        );
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rank"),
            layout: &bufs.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bufs.cand_c.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bufs.cand_r.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bufs.scales.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bufs.st_c.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bufs.st_r.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: bufs.out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: bufs.weights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        bgs.push(bg);
    }

    // run all batches; the last batch may overlap states past NQ, which only
    // writes past the region read back below, so keep the readback at NQ.
    {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        for bg in &bgs {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rank"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&pipeline);
            cp.set_bind_group(0, bg, &[]);
            cp.dispatch_workgroups(grid, 1, 1);
        }
        queue.submit(Some(enc.finish()));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll failed");
    }

    let bytes = (NQ * CAND * 7 * 4) as u64;
    let raw = read_back(device, queue, &bufs.out, bytes);
    let got: &[f32] = bytemuck::cast_slice(&raw);

    // truth: f64 dots on the original f32 values
    let truth: Vec<Vec<f64>> = par_states(NQ, |s| {
        let mut v = Vec::with_capacity(CAND);
        for c in 0..CAND {
            let mut re = 0f64;
            let mut im = 0f64;
            for j in 0..DIM {
                let z = sf.routed[s * DIM + j];
                let k = cf.key[c * DIM + j];
                let (sr, si) = (z[0] as f64, z[1] as f64);
                let (kr, ki) = (k[0] as f64, k[1] as f64);
                re += sr * kr + si * ki;
                im += sr * ki - si * kr;
            }
            v.push((re * re + im * im).sqrt());
        }
        v
    });

    let mut sum_overlap64 = 0usize;
    let mut sum_overlap8 = 0usize;
    let mut sum_overlap16 = 0usize;
    let mut disp_max = 0usize;

    for s in 0..NQ {
        let mut i8: Vec<(f32, usize)> = (0..CAND)
            .map(|c| (got[(s * CAND + c) * 7], c))
            .collect();
        let mut f64v: Vec<(f64, usize)> = (0..CAND).map(|c| (truth[s][c], c)).collect();
        i8.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        f64v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

        let mut true_rank = vec![0usize; CAND];
        for (r, (_, c)) in f64v.iter().enumerate() {
            true_rank[*c] = r;
        }

        let top_i8: Vec<usize> = i8[..64].iter().map(|(_, c)| *c).collect();
        let top_f64: Vec<usize> = f64v[..64].iter().map(|(_, c)| *c).collect();
        let mut ov = 0usize;
        for (r, c) in top_i8.iter().enumerate() {
            if true_rank[*c] < 64 {
                ov += 1;
            }
            disp_max = disp_max.max(true_rank[*c].abs_diff(r));
        }
        sum_overlap64 += ov;

        // f32 re-rank of the int8 top-64
        let mut rerank: Vec<(f64, usize)> = top_i8.iter().map(|c| (truth[s][*c], *c)).collect();
        rerank.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let r8: std::collections::HashSet<usize> = rerank[..8].iter().map(|(_, c)| *c).collect();
        let r16: std::collections::HashSet<usize> =
            rerank[..16].iter().map(|(_, c)| *c).collect();
        for k in 0..8 {
            if r8.contains(&top_f64[k]) {
                sum_overlap8 += 1;
            }
        }
        for k in 0..16 {
            if r16.contains(&top_f64[k]) {
                sum_overlap16 += 1;
            }
        }
    }

    let o64 = sum_overlap64 as f64 / NQ as f64;
    println!(
        "  {} states: int8 top-64 contains {:.1} of the true top-64 on average ({:.1}%), worst single displacement {} ranks",
        NQ,
        o64,
        100.0 * o64 / 64.0,
        disp_max
    );
    (
        o64,
        disp_max,
        sum_overlap8 as f64 / NQ as f64,
        sum_overlap16 as f64 / NQ as f64,
    )
}
