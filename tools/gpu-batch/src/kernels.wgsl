// DZETA gpu-batch: batched scoring kernel family.
//
//   dot[s][c] = sum_j conj(state[s][j]) * key[c][j]
//   out[c * OSTRIDE + s] = |dot[s][c]|
//
// Complex values are vec2<f32> (re, im) in memory and are consumed as vec4<f32>
// (two complex in a row) because on Polaris the inner loop is load-instruction
// bound long before it is bandwidth bound: halving the number of load
// instructions per complex element is worth about 1.7x here (see README).
// So `keys4[c * DIM2 + p]` is complex element 2p and 2p+1 of candidate c:
//
//   s = vec4(sr0, si0, sr1, si1),  k = vec4(kr0, ki0, kr1, ki1)
//   re += dot(s.xy, k.xy) + dot(s.zw, k.zw)
//   im += sr0*ki0 - si0*kr0 + sr1*ki1 - si1*kr1   (s.x*k.y - s.y*k.x + s.z*k.w - s.w*k.z)
//
// i.e. eight FMAs per pair, four per complex element, same arithmetic as the
// probe but half the load instructions.
//
// Every shape constant lives in the block below and src/main.rs rewrites it per
// measured configuration (the file as it sits on disk is a valid module for the
// default 32-state key-tiled shape). Keeping them `const` is what lets naga
// unroll every accumulator loop into registers; a runtime bound would put the
// accumulators in scratch memory and destroy the kernel.
//
// Two hard-won constraints this file encodes:
//   * the grid arrives in the uniform (`p.grid`, `p.wg_base`), never from
//     @builtin(num_workgroups) and never derived by the driver;
//   * a reduction tree never spans more than one wave (64 threads). On this
//     driver (30.0.15021, Vulkan) a 128- or 256-lane LDS tree reduction returns
//     wrong partials -- verified against a full f64 reference, see README. Every
//     reduction here is 32- or 64-wide and therefore inside one wave.
//
// The family shares one workgroup array with manual offsets, so the declared
// workgroup storage is the maximum a single entry point needs, not the sum.

//__CONFIG_BEGIN__
const DIM: u32 = 2048u;
const DIM2: u32 = 1024u;
const OSTRIDE: u32 = 64u;
const NS: u32 = 32u;

// variant 1: naive (one candidate per workgroup, NS register accumulators)
const NAIVE_THREADS: u32 = 64u; // exactly one wave: see the reduction rule above

// variant 2: lds-staged (one candidate per workgroup, state tile in LDS)
const LDS_SPLIT: u32 = 2u; // thread groups, each owning LDS_NSPS states
const LDS_NSPS: u32 = 16u; // states per thread group = NS / LDS_SPLIT
const LDS_LANES: u32 = 64u; // threads per group; also the reduction width
const LDS_PK: u32 = 64u; // vec4 pairs staged per tile (64 pairs = 128 complex)
const LDS_THREADS: u32 = 128u; // LDS_SPLIT * LDS_LANES
const LDS_LOGW: u32 = 6u; // log2(LDS_LANES)

// variant 3: key-tiled (KT_T candidates per workgroup, per-thread register tile)
const KT_T: u32 = 8u; // candidates per workgroup
const KT_PK: u32 = 64u; // vec4 pairs per j tile (64 pairs = 128 complex)
const KT_CS: u32 = 4u; // candidates per thread tile
const KT_SS: u32 = 4u; // states per thread tile
const KT_LANES: u32 = 32u; // lanes per group, all of them split the j tile
const KT_NG: u32 = 16u; // (KT_T / KT_CS) * (NS / KT_SS)
const KT_THREADS: u32 = 512u; // KT_NG * KT_LANES
const KT_LOGW: u32 = 5u; // log2(KT_LANES)
const KT_LDS: u32 = 1u; // 1 = stage the state tile in LDS, 0 = read states from L2

const WS_VEC4: u32 = 2048u;
//__CONFIG_END__

struct Params {
    n_cand: u32,
    wg_base: u32, // workgroup index of this dispatch's first workgroup
    grid: u32, // workgroups in this dispatch, from the host
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> keys4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> states4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> ws: array<vec4<f32>, WS_VEC4>;

// acc = conj(s) * k for two complex elements at once
fn cmac2(acc: vec2<f32>, s: vec4<f32>, k: vec4<f32>) -> vec2<f32> {
    let re = acc.x + (s.x * k.x + s.y * k.y) + (s.z * k.z + s.w * k.w);
    let im = acc.y + (s.x * k.y - s.y * k.x) + (s.z * k.w - s.w * k.z);
    return vec2<f32>(re, im);
}

fn cmag(d: vec2<f32>) -> f32 {
    return sqrt(d.x * d.x + d.y * d.y);
}

// ---------------------------------------------------------------------------
// Variant 1: naive. One candidate per workgroup, NS register accumulators per
// thread, states re-read from L2 for every candidate. 64 threads = one wave, so
// the reduction stays inside a wave. This is the probe's batch32 shape at NS > 1
// and its score_c1 shape at NS = 1.
// ---------------------------------------------------------------------------
//__FN_BEGIN__ naive
@compute @workgroup_size(NAIVE_THREADS)
fn naive(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = lid.x;
    let c = p.wg_base + wid.x;
    if (c < p.n_cand) {
        let base = c * DIM2;

        var acc: array<vec2<f32>, NS>;
        for (var s = 0u; s < NS; s = s + 1u) {
            acc[s] = vec2<f32>(0.0, 0.0);
        }

        for (var q = t; q < DIM2; q = q + NAIVE_THREADS) {
            let k = keys4[base + q];
            for (var s = 0u; s < NS; s = s + 1u) {
                acc[s] = cmac2(acc[s], states4[s * DIM2 + q], k);
            }
        }

        // reduction over one wave: 64 lanes, log2(64) = 6 steps
        for (var s = 0u; s < NS; s = s + 1u) {
            ws[t] = vec4<f32>(acc[s].x, acc[s].y, 0.0, 0.0);
            workgroupBarrier();
            var step = NAIVE_THREADS / 2u;
            for (var i = 0u; i < 6u; i = i + 1u) {
                if (t < step) {
                    ws[t] = ws[t] + ws[t + step];
                }
                workgroupBarrier();
                step = step >> 1u;
            }
            if (t == 0u) {
                out[c * OSTRIDE + s] = cmag(ws[0].xy);
            }
            workgroupBarrier();
        }
    }
}
//__FN_END__ naive

// Four candidates per workgroup, 64 threads each: the probe's winning single
// state layout. Each 64-lane group reduces inside itself, so the 256-thread
// workgroup never needs an LDS exchange across a wave boundary.
//__FN_BEGIN__ naive_c4
@compute @workgroup_size(256)
fn naive_c4(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 64u;
    let t = lid.x % 64u;
    let c = (p.wg_base + wid.x) * 4u + g;

    var acc: array<vec2<f32>, NS>;
    for (var s = 0u; s < NS; s = s + 1u) {
        acc[s] = vec2<f32>(0.0, 0.0);
    }

    if (c < p.n_cand) {
        let base = c * DIM2;
        for (var q = t; q < DIM2; q = q + 64u) {
            let k = keys4[base + q];
            for (var s = 0u; s < NS; s = s + 1u) {
                acc[s] = cmac2(acc[s], states4[s * DIM2 + q], k);
            }
        }
    }

    for (var s = 0u; s < NS; s = s + 1u) {
        ws[lid.x] = vec4<f32>(acc[s].x, acc[s].y, 0.0, 0.0);
        workgroupBarrier();
        var step = 32u;
        for (var i = 0u; i < 6u; i = i + 1u) {
            if (t < step) {
                ws[lid.x] = ws[lid.x] + ws[lid.x + step];
            }
            workgroupBarrier();
            step = step >> 1u;
        }
        if (t == 0u && c < p.n_cand) {
            out[c * OSTRIDE + s] = cmag(ws[g * 64u].xy);
        }
        workgroupBarrier();
    }
}
//__FN_END__ naive_c4

// ---------------------------------------------------------------------------
// Variant 2: lds-staged. One candidate per workgroup. Each thread group stages
// its LDS_NSPS states for a j tile of LDS_PK pairs (LDS_PK * 16 B per state) into
// workgroup memory, then every lane consumes one pair against all of its states,
// so a key element is read from global exactly once per pass.
//
// A state's dot is: lane partials over q = lane, lane + LANES, ... in tile
// order, then a fixed 64-wide (one wave) tree. Same order every run.
// ---------------------------------------------------------------------------
//__FN_BEGIN__ lds_staged
@compute @workgroup_size(LDS_THREADS)
fn lds_staged(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let g = tid / LDS_LANES;
    let lane = tid % LDS_LANES;
    let c = p.wg_base + wid.x;

    if (c < p.n_cand) {
        let base = c * DIM2;
        let s0 = g * LDS_NSPS;
        let gbase = g * LDS_NSPS * LDS_PK;
        let scratch = NS * LDS_PK;

        var acc: array<vec2<f32>, LDS_NSPS>;
        for (var s = 0u; s < LDS_NSPS; s = s + 1u) {
            acc[s] = vec2<f32>(0.0, 0.0);
        }

        for (var jt = 0u; jt < DIM2 / LDS_PK; jt = jt + 1u) {
            let pbase = jt * LDS_PK;
            // stage this group's state rows for the tile
            for (var e = lane; e < LDS_NSPS * LDS_PK; e = e + LDS_LANES) {
                ws[gbase + e] = states4[(s0 + e / LDS_PK) * DIM2 + pbase + e % LDS_PK];
            }
            workgroupBarrier();

            let k = keys4[base + pbase + lane];
            for (var s = 0u; s < LDS_NSPS; s = s + 1u) {
                acc[s] = cmac2(acc[s], ws[gbase + s * LDS_PK + lane], k);
            }
            workgroupBarrier();
        }

        for (var s = 0u; s < LDS_NSPS; s = s + 1u) {
            ws[scratch + tid] = vec4<f32>(acc[s].x, acc[s].y, 0.0, 0.0);
            workgroupBarrier();
            var step = LDS_LANES / 2u;
            for (var i = 0u; i < LDS_LOGW; i = i + 1u) {
                if (lane < step) {
                    let ix = scratch + g * LDS_LANES + lane;
                    ws[ix] = ws[ix] + ws[ix + step];
                }
                workgroupBarrier();
                step = step >> 1u;
            }
            if (lane == 0u) {
                out[c * OSTRIDE + s0 + s] = cmag(ws[scratch + g * LDS_LANES].xy);
            }
            workgroupBarrier();
        }
    }
}
//__FN_END__ lds_staged

// ---------------------------------------------------------------------------
// Variant 3: key-tiled. The workgroup owns KT_T candidates for a KT_PK pair wide
// j tile and every thread carries a KT_CS x KT_SS register tile of accumulators.
// The workgroup is split into KT_NG groups of KT_LANES (32, so a quarter wave); a
// group owns one (candidate slot, state slot) of the output tile and its lanes
// split the j tile, so one lane's LDS read per pair is KT_CS keys + KT_SS states
// for KT_CS*KT_SS outputs.
//
// Key traffic is 70.5 MB per pass whatever KT_T is. KT_LDS picks whether the
// state tile goes through workgroup memory (KT_LDS = 1, the shape the probe
// projected 0.7-0.9 ms from) or is read straight from L2 by every group
// (KT_LDS = 0); both are measured.
// ---------------------------------------------------------------------------
//__FN_BEGIN__ key_tiled
@compute @workgroup_size(KT_THREADS)
fn key_tiled(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let g = tid / KT_LANES;
    let lane = tid % KT_LANES;
    let cslots = KT_T / KT_CS;
    let cg = g % cslots;
    let sg = g / cslots;

    let wg_c = (p.wg_base + wid.x) * KT_T;
    let c0 = wg_c + cg * KT_CS;
    let s0 = sg * KT_SS;
    // the state tile only occupies the array when KT_LDS stages it; the scratch
    // must never point past the declared size in the L2 shape
    var scratch = 0u;
    if (KT_LDS == 1u) {
        scratch = NS * KT_PK;
    }

    // acc[ci * KT_SS + si]
    var acc: array<vec2<f32>, KT_CS * KT_SS>;
    for (var i = 0u; i < KT_CS * KT_SS; i = i + 1u) {
        acc[i] = vec2<f32>(0.0, 0.0);
    }

    for (var jt = 0u; jt < DIM2 / KT_PK; jt = jt + 1u) {
        let pbase = jt * KT_PK;

        if (KT_LDS == 1u) {
            for (var e = tid; e < NS * KT_PK; e = e + KT_THREADS) {
                ws[e] = states4[(e / KT_PK) * DIM2 + pbase + e % KT_PK];
            }
            workgroupBarrier();
        }

        for (var q = lane; q < KT_PK; q = q + KT_LANES) {
            var kv: array<vec4<f32>, KT_CS>;
            for (var ci = 0u; ci < KT_CS; ci = ci + 1u) {
                // clamp the read so a tail workgroup never walks off the buffer;
                // the write below is what checks the real bound
                let cc = min(c0 + ci, p.n_cand - 1u);
                kv[ci] = keys4[cc * DIM2 + pbase + q];
            }
            for (var si = 0u; si < KT_SS; si = si + 1u) {
                var st = vec4<f32>(0.0, 0.0, 0.0, 0.0);
                if (KT_LDS == 1u) {
                    st = ws[(s0 + si) * KT_PK + q];
                } else {
                    st = states4[(s0 + si) * DIM2 + pbase + q];
                }
                for (var ci = 0u; ci < KT_CS; ci = ci + 1u) {
                    let ix = ci * KT_SS + si;
                    acc[ix] = cmac2(acc[ix], st, kv[ci]);
                }
            }
        }

        if (KT_LDS == 1u) {
            workgroupBarrier();
        }
    }

    for (var si = 0u; si < KT_SS; si = si + 1u) {
        for (var ci = 0u; ci < KT_CS; ci = ci + 1u) {
            ws[scratch + tid] = vec4<f32>(acc[ci * KT_SS + si].x, acc[ci * KT_SS + si].y, 0.0, 0.0);
            workgroupBarrier();
            var step = KT_LANES / 2u;
            for (var i = 0u; i < KT_LOGW; i = i + 1u) {
                if (lane < step) {
                    let ix = scratch + g * KT_LANES + lane;
                    ws[ix] = ws[ix] + ws[ix + step];
                }
                workgroupBarrier();
                step = step >> 1u;
            }
            if (lane == 0u) {
                let c = c0 + ci;
                if (c < p.n_cand) {
                    out[c * OSTRIDE + s0 + si] = cmag(ws[scratch + g * KT_LANES].xy);
                }
            }
            workgroupBarrier();
        }
    }
}
//__FN_END__ key_tiled

// ---------------------------------------------------------------------------
// Diagnostics, not part of the scoring family. They exist because the five
// sampled pairs the benchmark checks by default are far too few to catch a
// driver that corrupts a fraction of a percent of workgroups: probe_read checks
// the whole key read path (275520 values) and probe_acc checks one thread's
// accumulate loop against an f64 reference (137760 values).
// ---------------------------------------------------------------------------
//__FN_BEGIN__ probe_read
@compute @workgroup_size(64)
fn probe_read(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = lid.x;
    let c = p.wg_base + wid.x;
    if (c < p.n_cand && t < 64u) {
        let q = t * 16u;
        let k = keys4[c * DIM2 + q];
        out[c * OSTRIDE + t] = k.x + k.y + k.z + k.w;
    }
}
//__FN_END__ probe_read

// Exactly the naive accumulate read pattern, but no barriers and no reduction:
// threads 0..31 publish their own complex partial, so the host can check the
// read and the FMA of a single thread with no cross-thread cooperation involved.
//__FN_BEGIN__ probe_acc
@compute @workgroup_size(NAIVE_THREADS)
fn probe_acc(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = lid.x;
    let c = p.wg_base + wid.x;
    if (c < p.n_cand && t < 32u) {
        let base = c * DIM2;
        var acc = vec2<f32>(0.0, 0.0);
        for (var q = t; q < DIM2; q = q + NAIVE_THREADS) {
            acc = cmac2(acc, states4[q], keys4[base + q]);
        }
        out[c * OSTRIDE + t * 2u] = acc.x;
        out[c * OSTRIDE + t * 2u + 1u] = acc.y;
    }
}
//__FN_END__ probe_acc
