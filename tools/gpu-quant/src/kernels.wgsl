// DZETA gpu-quant: int8 scorer kernels for the RX 580 / Vulkan path.
//
// Six candidate tensors per candidate, each quantized int8 with ONE f32 scale per
// candidate per tensor (max-abs):
//
//   complex (2 bytes per complex element, re,im,re,im,...):  key, neg_key,
//                                                          transition, query
//   real    (1 byte per element):                           padic, neg_padic
//
// 20480 B per candidate instead of 81920 B in f32, exactly 4.0x. One pass over all
// six tensors is one token step (the same fused pass scorer.wgsl makes in f32).
//
// LAYOUT. Per-candidate rows, natural order inside a row, rows back to back.
// A 64-lane group owns one candidate and reads, per tensor, one vec4<u32> (16 B)
// per lane per j-block: lane t takes vec4 index t, t+64, t+128, t+192 of the row,
// so one instruction covers 32 x 16 = 512 contiguous bytes = 16 full 32-byte
// sectors. Nothing is wasted, and a row is 4096 B (complex) / 2048 B (real), both
// multiples of 32, so every row is sector aligned.
//
//   cand_c: vec4<u32>, stride 1024 (4 tensors x 256), 8 complex per vec4
//   cand_r: vec2<u32>, stride  512 (2 tensors x 256), 8 real    per vec2
//   st_c  : vec4<u32>, stride  768 (routed, counter, gpcc)
//   st_r  : vec2<u32>, stride  256 (routed_padic)
//
// Why not candidate-interleaved (4 candidates per 32-byte segment)? Because a
// warp would then have to split itself across four candidates, which breaks the
// 64-lane-per-candidate ownership the reduction depends on, and it buys nothing:
// per-candidate rows are already sector aligned and a warp already reads them
// with zero waste. The layout that matters here is the one that minimises LOAD
// INSTRUCTIONS, because that is what the f32 kernel was bound by (80 loads per
// candidate there, 24 here at S=1).
//
// Integer only. Every accumulator is i32 and every product is int8 x int8 ->
// i32, so the 64-lane reduction is exact and order independent. The driver bug
// that corrupts f32 reduction trees wider than a wave cannot produce a wrong
// integer sum: an integer sum has no rounding to reorder. Dequantization happens
// once at the end, with the candidate scale and the state scale.
//
// Bridge note. bridge needs a triple product (gpcc * transition, then dot query),
// which has no bilinear int8 form. The two int8 products are formed exactly in
// i32 (range +-16129), then rounded to 8 bits with (x + 64) >> 7 so the second
// product against query stays in i32 with a provable bound (2048 * 2 * 252 * 127
// = 1.3e8 < 2^31). That costs one bit of the eight, i.e. less than the
// quantization itself.
//
// Constraints inherited from tools/gpu-batch (measured on this driver):
//   * reduction trees never span more than one wave: 32 or 64 lanes here;
//   * the grid arrives in the uniform, never from @builtin(num_workgroups);
//   * at most 8192 workgroups per dispatch, the host splits if needed.

//__CONFIG_BEGIN__
const DIM: u32 = 2048u;
const NC: u32 = 4305u;

// candidate complex section: 4 tensors x 256 vec4
const C_STRIDE4: u32 = 1024u;
const O_KEY: u32 = 0u;
const O_NK: u32 = 256u;
const O_TR: u32 = 512u;
const O_Q: u32 = 768u;
// candidate real section: 2 tensors x 256 vec2
const R_STRIDE2: u32 = 512u;
const O_PD: u32 = 0u;
const O_NPD: u32 = 256u;
// state sections
const S_STRIDE4: u32 = 768u;
const S_R_STRIDE2: u32 = 256u;
const O_ROUTED: u32 = 0u;
const O_COUNTER: u32 = 256u;
const O_GPCC: u32 = 512u;
// scale buffer: 6 candidate scale arrays, then qnorm, then 4 state scales/state
const SCALE_STRIDE: u32 = 4305u;
const O_QNORM: u32 = 25830u;
const STATE_SCALE_OFF: u32 = 30135u;

// shape
const T: u32 = 4u; // candidates per workgroup
const NS: u32 = 1u; // states per pass (1 = single-state kernel)
const WG: u32 = 256u; // T * 64
const WS_ACC: u32 = 256u; // LDS slots for the reduction (>= T * 64)
//__CONFIG_END__

struct Params {
    n_cand: u32, // candidates in the buffer (also the chunk size for gpcc)
    wg_base: u32, // workgroup index of this dispatch's first workgroup
    grid: u32, // workgroups in this dispatch / chunk count for gpcc
    s_base: u32, // first state index of this dispatch
};

struct Acc {
    dm_re: i32, // 1. conj(routed) . key
    dm_im: i32,
    pad: i32, // 2. routed_padic . padic
    raw_re: i32, // 3. conj(counter) . key
    raw_im: i32,
    br_re: i32, // 4. conj(gpcc*transition) . query
    br_im: i32,
    br_pn: i32,
    neg_re: i32, // 5. conj(routed) . neg_key
    neg_im: i32,
    npad: i32, // 6. routed_padic . neg_padic
    gp: i32, // 7. Re(conj(key) . gpcc)
};

@group(0) @binding(0) var<storage, read> cand_c: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> cand_r: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> st_c: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> st_r: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<storage, read> weights: array<f32>;
@group(0) @binding(7) var<uniform> p: Params;

var<workgroup> red: array<Acc, WS_ACC>;
// key_scan only needs two of the twelve sums; a two-field tree is 12x less LDS
// traffic, and on this card the tree, not the stream, is what bounds a 17 MB scan.
var<workgroup> red2: array<vec2<i32>, WS_ACC>;

fn acc_zero() -> Acc {
    return Acc(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
}

fn acc_add(a: Acc, b: Acc) -> Acc {
    return Acc(
        a.dm_re + b.dm_re,
        a.dm_im + b.dm_im,
        a.pad + b.pad,
        a.raw_re + b.raw_re,
        a.raw_im + b.raw_im,
        a.br_re + b.br_re,
        a.br_im + b.br_im,
        a.br_pn + b.br_pn,
        a.neg_re + b.neg_re,
        a.neg_im + b.neg_im,
        a.npad + b.npad,
        a.gp + b.gp,
    );
}

// sign-extend byte `sh/8` of v (sh in 0,8,16,24)
fn s8(v: u32, sh: u32) -> i32 {
    return bitcast<i32>(v << (24u - sh)) >> 24u;
}

// Two complex elements of every tensor plus two real elements of every real
// tensor, i.e. 16 int8 per complex tensor and 8 per real tensor, at the same
// j positions. `psh` selects which byte pair of the real word belongs here.
fn core2(
    a: Acc,
    kw: u32,
    nkw: u32,
    trw: u32,
    qw: u32,
    srw: u32,
    scw: u32,
    sgw: u32,
    srpw: u32,
    pdw: u32,
    npdw: u32,
    psh: u32,
) -> Acc {
    var r = a;

    let kr0 = s8(kw, 0u);
    let ki0 = s8(kw, 8u);
    let kr1 = s8(kw, 16u);
    let ki1 = s8(kw, 24u);

    // 1. |conj(routed) . key|
    let sr0 = s8(srw, 0u);
    let si0 = s8(srw, 8u);
    let sr1 = s8(srw, 16u);
    let si1 = s8(srw, 24u);
    r.dm_re = r.dm_re + (sr0 * kr0 + si0 * ki0 + sr1 * kr1 + si1 * ki1);
    r.dm_im = r.dm_im + (sr0 * ki0 - si0 * kr0 + sr1 * ki1 - si1 * kr1);

    // 3. |conj(counter) . key|
    let cr0 = s8(scw, 0u);
    let ci0 = s8(scw, 8u);
    let cr1 = s8(scw, 16u);
    let ci1 = s8(scw, 24u);
    r.raw_re = r.raw_re + (cr0 * kr0 + ci0 * ki0 + cr1 * kr1 + ci1 * ki1);
    r.raw_im = r.raw_im + (cr0 * ki0 - ci0 * kr0 + cr1 * ki1 - ci1 * kr1);

    // 5. |conj(routed) . neg_key|
    let nr0 = s8(nkw, 0u);
    let ni0 = s8(nkw, 8u);
    let nr1 = s8(nkw, 16u);
    let ni1 = s8(nkw, 24u);
    r.neg_re = r.neg_re + (sr0 * nr0 + si0 * ni0 + sr1 * nr1 + si1 * ni1);
    r.neg_im = r.neg_im + (sr0 * ni0 - si0 * nr0 + sr1 * ni1 - si1 * nr1);

    // 7. Re(conj(key) . gpcc)
    let gr0 = s8(sgw, 0u);
    let gi0 = s8(sgw, 8u);
    let gr1 = s8(sgw, 16u);
    let gi1 = s8(sgw, 24u);
    r.gp = r.gp + (kr0 * gr0 + ki0 * gi0 + kr1 * gr1 + ki1 * gi1);

    // 4. bridge: projected = gpcc * transition, then conj(projected) . query
    let t0 = s8(trw, 0u);
    let t1 = s8(trw, 8u);
    let t2 = s8(trw, 16u);
    let t3 = s8(trw, 24u);
    let q0 = s8(qw, 0u);
    let q1 = s8(qw, 8u);
    let q2 = s8(qw, 16u);
    let q3 = s8(qw, 24u);

    // exact i32 product of two int8 pairs, then 8-bit renormalisation
    let pr0 = (gr0 * t0 - gi0 * t1 + 64) >> 7u;
    let pi0 = (gr0 * t1 + gi0 * t0 + 64) >> 7u;
    let pr1 = (gr1 * t2 - gi1 * t3 + 64) >> 7u;
    let pi1 = (gr1 * t3 + gi1 * t2 + 64) >> 7u;

    r.br_re = r.br_re + (pr0 * q0 + pi0 * q1 + pr1 * q2 + pi1 * q3);
    r.br_im = r.br_im + (pr0 * q1 - pi0 * q0 + pr1 * q3 - pi1 * q2);
    r.br_pn = r.br_pn + (pr0 * pr0 + pi0 * pi0 + pr1 * pr1 + pi1 * pi1);

    // 2. routed_padic . padic ; 6. routed_padic . neg_padic
    let d0 = s8(pdw, psh);
    let d1 = s8(pdw, psh + 8u);
    let m0 = s8(npdw, psh);
    let m1 = s8(npdw, psh + 8u);
    let u0 = s8(srpw, psh);
    let u1 = s8(srpw, psh + 8u);
    r.pad = r.pad + (u0 * d0 + u1 * d1);
    r.npad = r.npad + (u0 * m0 + u1 * m1);

    return r;
}

// Dequantize one finished integer sum and publish the seven scalars.
fn emit(c: u32, s: u32, a: Acc) {
    let ks = scales[0u * SCALE_STRIDE + c];
    let nks = scales[1u * SCALE_STRIDE + c];
    let trs = scales[2u * SCALE_STRIDE + c];
    let qs = scales[3u * SCALE_STRIDE + c];
    let pds = scales[4u * SCALE_STRIDE + c];
    let nps = scales[5u * SCALE_STRIDE + c];
    let qn = scales[O_QNORM + c];

    let so = STATE_SCALE_OFF + s * 4u;
    let ss_r = scales[so + 0u];
    let ss_c = scales[so + 1u];
    let ss_g = scales[so + 2u];
    let ss_rp = scales[so + 3u];

    let o = (s * NC + c) * 7u;

    let d_r = f32(a.dm_re) * (ss_r * ks);
    let d_i = f32(a.dm_im) * (ss_r * ks);
    out[o + 0u] = sqrt(d_r * d_r + d_i * d_i);

    out[o + 1u] = f32(a.pad) * (ss_rp * pds);

    let w_r = f32(a.raw_re) * (ss_c * ks);
    let w_i = f32(a.raw_im) * (ss_c * ks);
    out[o + 2u] = sqrt(w_r * w_r + w_i * w_i);

    // numerator carries the >>7 (a factor 128), pn carries it squared
    let bs = 128.0 * ss_g * trs * qs;
    let b_r = f32(a.br_re) * bs;
    let b_i = f32(a.br_im) * bs;
    let pn = f32(a.br_pn) * (16384.0 * ss_g * ss_g * trs * trs);
    var bridge = 0.0;
    if (pn > 1.0e-30 && qn > 1.0e-30) {
        bridge = clamp(sqrt(b_r * b_r + b_i * b_i) / sqrt(pn * qn), 0.0, 1.0);
    }
    out[o + 3u] = bridge;

    let e_r = f32(a.neg_re) * (ss_r * nks);
    let e_i = f32(a.neg_im) * (ss_r * nks);
    out[o + 4u] = sqrt(e_r * e_r + e_i * e_i);

    out[o + 5u] = f32(a.npad) * (ss_rp * nps);
    out[o + 6u] = max(0.0, f32(a.gp) * (ss_g * ks));
}

// ---------------------------------------------------------------------------
// Kernel A: one state, one fused pass over the six int8 tensors.
// T candidates per workgroup, 64 lanes per candidate.
// ---------------------------------------------------------------------------
//__FN_BEGIN__ score_single
@compute @workgroup_size(WG)
fn score_single(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 64u;
    let t = lid.x % 64u;
    let c = (p.wg_base + wid.x) * T + g;
    let s = p.s_base;

    var a = acc_zero();

    if (c < p.n_cand) {
        let cb = c * C_STRIDE4;
        let rb = c * R_STRIDE2;
        let sb4 = s * S_STRIDE4;
        let sb2 = s * S_R_STRIDE2;

        for (var i = 0u; i < 4u; i = i + 1u) {
            let q = i * 64u + t;
            let kk = cand_c[cb + O_KEY + q];
            let nk = cand_c[cb + O_NK + q];
            let tr = cand_c[cb + O_TR + q];
            let qq = cand_c[cb + O_Q + q];
            let pd = cand_r[rb + O_PD + q];
            let npd = cand_r[rb + O_NPD + q];

            let sr = st_c[sb4 + O_ROUTED + q];
            let sc = st_c[sb4 + O_COUNTER + q];
            let sg = st_c[sb4 + O_GPCC + q];
            let srp = st_r[sb2 + q];

            a = core2(a, kk.x, nk.x, tr.x, qq.x, sr.x, sc.x, sg.x, srp.x, pd.x, npd.x, 0u);
            a = core2(a, kk.y, nk.y, tr.y, qq.y, sr.y, sc.y, sg.y, srp.x, pd.x, npd.x, 16u);
            a = core2(a, kk.z, nk.z, tr.z, qq.z, sr.z, sc.z, sg.z, srp.y, pd.y, npd.y, 0u);
            a = core2(a, kk.w, nk.w, tr.w, qq.w, sr.w, sc.w, sg.w, srp.y, pd.y, npd.y, 16u);
        }
    }

    red[lid.x] = a;
    workgroupBarrier();
    var span = 32u;
    for (var it = 0u; it < 6u; it = it + 1u) {
        if (t < span) {
            red[lid.x] = acc_add(red[lid.x], red[lid.x + span]);
        }
        workgroupBarrier();
        span = span >> 1u;
    }
    if (t == 0u && c < p.n_cand) {
        emit(c, s, red[g * 64u]);
    }
}
//__FN_END__ score_single

// ---------------------------------------------------------------------------
// Kernel A', same accumulation, subgroup reduction instead of an LDS tree.
// The 64-lane group IS one subgroup on this hardware, so subgroupAdd is exactly
// the 64-lane sum with no workgroup memory and no barrier at all. Only built when
// the adapter reports Features::SUBGROUP.
// ---------------------------------------------------------------------------
//__FN_BEGIN__ score_single_sub
@compute @workgroup_size(WG)
fn score_single_sub(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 64u;
    let t = lid.x % 64u;
    let c = (p.wg_base + wid.x) * T + g;
    let s = p.s_base;

    var a = acc_zero();

    if (c < p.n_cand) {
        let cb = c * C_STRIDE4;
        let rb = c * R_STRIDE2;
        let sb4 = s * S_STRIDE4;
        let sb2 = s * S_R_STRIDE2;

        for (var i = 0u; i < 4u; i = i + 1u) {
            let q = i * 64u + t;
            let kk = cand_c[cb + O_KEY + q];
            let nk = cand_c[cb + O_NK + q];
            let tr = cand_c[cb + O_TR + q];
            let qq = cand_c[cb + O_Q + q];
            let pd = cand_r[rb + O_PD + q];
            let npd = cand_r[rb + O_NPD + q];

            let sr = st_c[sb4 + O_ROUTED + q];
            let sc = st_c[sb4 + O_COUNTER + q];
            let sg = st_c[sb4 + O_GPCC + q];
            let srp = st_r[sb2 + q];

            a = core2(a, kk.x, nk.x, tr.x, qq.x, sr.x, sc.x, sg.x, srp.x, pd.x, npd.x, 0u);
            a = core2(a, kk.y, nk.y, tr.y, qq.y, sr.y, sc.y, sg.y, srp.x, pd.x, npd.x, 16u);
            a = core2(a, kk.z, nk.z, tr.z, qq.z, sr.z, sc.z, sg.z, srp.y, pd.y, npd.y, 0u);
            a = core2(a, kk.w, nk.w, tr.w, qq.w, sr.w, sc.w, sg.w, srp.y, pd.y, npd.y, 16u);
        }
    }

    let r = Acc(
        subgroupAdd(a.dm_re),
        subgroupAdd(a.dm_im),
        subgroupAdd(a.pad),
        subgroupAdd(a.raw_re),
        subgroupAdd(a.raw_im),
        subgroupAdd(a.br_re),
        subgroupAdd(a.br_im),
        subgroupAdd(a.br_pn),
        subgroupAdd(a.neg_re),
        subgroupAdd(a.neg_im),
        subgroupAdd(a.npad),
        subgroupAdd(a.gp),
    );
    if (t == 0u && c < p.n_cand) {
        emit(c, s, r);
    }
}
//__FN_END__ score_single_sub

//__FN_BEGIN__ score_batch_sub
@compute @workgroup_size(WG)
fn score_batch_sub(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 64u;
    let t = lid.x % 64u;
    let c = (p.wg_base + wid.x) * T + g;

    var a: array<Acc, NS>;
    for (var s0 = 0u; s0 < NS; s0 = s0 + 1u) {
        a[s0] = acc_zero();
    }

    if (c < p.n_cand) {
        let cb = c * C_STRIDE4;
        let rb = c * R_STRIDE2;

        for (var i = 0u; i < 4u; i = i + 1u) {
            let q = i * 64u + t;
            let kk = cand_c[cb + O_KEY + q];
            let nk = cand_c[cb + O_NK + q];
            let tr = cand_c[cb + O_TR + q];
            let qq = cand_c[cb + O_Q + q];
            let pd = cand_r[rb + O_PD + q];
            let npd = cand_r[rb + O_NPD + q];

            for (var s0 = 0u; s0 < NS; s0 = s0 + 1u) {
                let sb4 = (p.s_base + s0) * S_STRIDE4;
                let sb2 = (p.s_base + s0) * S_R_STRIDE2;
                let sr = st_c[sb4 + O_ROUTED + q];
                let sc = st_c[sb4 + O_COUNTER + q];
                let sg = st_c[sb4 + O_GPCC + q];
                let srp = st_r[sb2 + q];

                a[s0] = core2(a[s0], kk.x, nk.x, tr.x, qq.x, sr.x, sc.x, sg.x, srp.x, pd.x, npd.x, 0u);
                a[s0] = core2(a[s0], kk.y, nk.y, tr.y, qq.y, sr.y, sc.y, sg.y, srp.x, pd.x, npd.x, 16u);
                a[s0] = core2(a[s0], kk.z, nk.z, tr.z, qq.z, sr.z, sc.z, sg.z, srp.y, pd.y, npd.y, 0u);
                a[s0] = core2(a[s0], kk.w, nk.w, tr.w, qq.w, sr.w, sc.w, sg.w, srp.y, pd.y, npd.y, 16u);
            }
        }
    }

    for (var s0 = 0u; s0 < NS; s0 = s0 + 1u) {
        let v = a[s0];
        let r = Acc(
            subgroupAdd(v.dm_re),
            subgroupAdd(v.dm_im),
            subgroupAdd(v.pad),
            subgroupAdd(v.raw_re),
            subgroupAdd(v.raw_im),
            subgroupAdd(v.br_re),
            subgroupAdd(v.br_im),
            subgroupAdd(v.br_pn),
            subgroupAdd(v.neg_re),
            subgroupAdd(v.neg_im),
            subgroupAdd(v.npad),
            subgroupAdd(v.gp),
        );
        if (t == 0u && c < p.n_cand) {
            emit(c, p.s_base + s0, r);
        }
    }
}
//__FN_END__ score_batch_sub

// ---------------------------------------------------------------------------
// Kernel B: same pass, NS states per dispatch. Candidate-major: the six int8
// words are loaded once per j-block and every state does its dots against them,
// which is what turns 88 MB per token into 88/NS MB per token.
// ---------------------------------------------------------------------------
//__FN_BEGIN__ score_batch
@compute @workgroup_size(WG)
fn score_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 64u;
    let t = lid.x % 64u;
    let c = (p.wg_base + wid.x) * T + g;

    var a: array<Acc, NS>;
    for (var s0 = 0u; s0 < NS; s0 = s0 + 1u) {
        a[s0] = acc_zero();
    }

    if (c < p.n_cand) {
        let cb = c * C_STRIDE4;
        let rb = c * R_STRIDE2;

        for (var i = 0u; i < 4u; i = i + 1u) {
            let q = i * 64u + t;
            let kk = cand_c[cb + O_KEY + q];
            let nk = cand_c[cb + O_NK + q];
            let tr = cand_c[cb + O_TR + q];
            let qq = cand_c[cb + O_Q + q];
            let pd = cand_r[rb + O_PD + q];
            let npd = cand_r[rb + O_NPD + q];

            for (var s0 = 0u; s0 < NS; s0 = s0 + 1u) {
                let sb4 = (p.s_base + s0) * S_STRIDE4;
                let sb2 = (p.s_base + s0) * S_R_STRIDE2;
                let sr = st_c[sb4 + O_ROUTED + q];
                let sc = st_c[sb4 + O_COUNTER + q];
                let sg = st_c[sb4 + O_GPCC + q];
                let srp = st_r[sb2 + q];

                a[s0] = core2(a[s0], kk.x, nk.x, tr.x, qq.x, sr.x, sc.x, sg.x, srp.x, pd.x, npd.x, 0u);
                a[s0] = core2(a[s0], kk.y, nk.y, tr.y, qq.y, sr.y, sc.y, sg.y, srp.x, pd.x, npd.x, 16u);
                a[s0] = core2(a[s0], kk.z, nk.z, tr.z, qq.z, sr.z, sc.z, sg.z, srp.y, pd.y, npd.y, 0u);
                a[s0] = core2(a[s0], kk.w, nk.w, tr.w, qq.w, sr.w, sc.w, sg.w, srp.y, pd.y, npd.y, 16u);
            }
        }
    }

    for (var s0 = 0u; s0 < NS; s0 = s0 + 1u) {
        red[lid.x] = a[s0];
        workgroupBarrier();
        var span = 32u;
        for (var it = 0u; it < 6u; it = it + 1u) {
            if (t < span) {
                red[lid.x] = acc_add(red[lid.x], red[lid.x + span]);
            }
            workgroupBarrier();
            span = span >> 1u;
        }
        if (t == 0u && c < p.n_cand) {
            emit(c, p.s_base + s0, red[g * 64u]);
        }
        workgroupBarrier();
    }
}
//__FN_END__ score_batch

// ---------------------------------------------------------------------------
// key_scan: the training-side hard-negative sweep. One int8 key row per
// candidate, |conj(routed) . key| out. This is the 17.6 MB that replaces 70.5 MB.
// ---------------------------------------------------------------------------
//__FN_BEGIN__ key_scan
@compute @workgroup_size(WG)
fn key_scan(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 64u;
    let t = lid.x % 64u;
    let c = (p.wg_base + wid.x) * T + g;
    let sb4 = p.s_base * S_STRIDE4;

    var a = acc_zero();
    if (c < p.n_cand) {
        let cb = c * C_STRIDE4;
        for (var i = 0u; i < 4u; i = i + 1u) {
            let q = i * 64u + t;
            let kk = cand_c[cb + O_KEY + q];
            let sr = st_c[sb4 + O_ROUTED + q];
            a.dm_re = a.dm_re + (s8(sr.x, 0u) * s8(kk.x, 0u) + s8(sr.x, 8u) * s8(kk.x, 8u)
                + s8(sr.x, 16u) * s8(kk.x, 16u) + s8(sr.x, 24u) * s8(kk.x, 24u));
            a.dm_im = a.dm_im + (s8(sr.x, 0u) * s8(kk.x, 8u) - s8(sr.x, 8u) * s8(kk.x, 0u)
                + s8(sr.x, 16u) * s8(kk.x, 24u) - s8(sr.x, 24u) * s8(kk.x, 16u));
            a.dm_re = a.dm_re + (s8(sr.y, 0u) * s8(kk.y, 0u) + s8(sr.y, 8u) * s8(kk.y, 8u)
                + s8(sr.y, 16u) * s8(kk.y, 16u) + s8(sr.y, 24u) * s8(kk.y, 24u));
            a.dm_im = a.dm_im + (s8(sr.y, 0u) * s8(kk.y, 8u) - s8(sr.y, 8u) * s8(kk.y, 0u)
                + s8(sr.y, 16u) * s8(kk.y, 24u) - s8(sr.y, 24u) * s8(kk.y, 16u));
            a.dm_re = a.dm_re + (s8(sr.z, 0u) * s8(kk.z, 0u) + s8(sr.z, 8u) * s8(kk.z, 8u)
                + s8(sr.z, 16u) * s8(kk.z, 16u) + s8(sr.z, 24u) * s8(kk.z, 24u));
            a.dm_im = a.dm_im + (s8(sr.z, 0u) * s8(kk.z, 8u) - s8(sr.z, 8u) * s8(kk.z, 0u)
                + s8(sr.z, 16u) * s8(kk.z, 24u) - s8(sr.z, 24u) * s8(kk.z, 16u));
            a.dm_re = a.dm_re + (s8(sr.w, 0u) * s8(kk.w, 0u) + s8(sr.w, 8u) * s8(kk.w, 8u)
                + s8(sr.w, 16u) * s8(kk.w, 16u) + s8(sr.w, 24u) * s8(kk.w, 24u));
            a.dm_im = a.dm_im + (s8(sr.w, 0u) * s8(kk.w, 8u) - s8(sr.w, 8u) * s8(kk.w, 0u)
                + s8(sr.w, 16u) * s8(kk.w, 24u) - s8(sr.w, 24u) * s8(kk.w, 16u));
        }
    }

    red2[lid.x] = vec2<i32>(a.dm_re, a.dm_im);
    workgroupBarrier();
    var span = 32u;
    for (var it = 0u; it < 6u; it = it + 1u) {
        if (t < span) {
            red2[lid.x] = red2[lid.x] + red2[lid.x + span];
        }
        workgroupBarrier();
        span = span >> 1u;
    }
    if (t == 0u && c < p.n_cand) {
        let v = red2[g * 64u];
        let ks = scales[c] * scales[STATE_SCALE_OFF + p.s_base * 4u];
        let re = f32(v.x) * ks;
        let im = f32(v.y) * ks;
        out[c] = sqrt(re * re + im * im);
    }
}
//__FN_END__ key_scan

fn wvec(v: u32, w: f32, sh: u32) -> vec2<f32> {
    return vec2<f32>(f32(s8(v, sh)), f32(s8(v, sh + 8u))) * w;
}

// ---------------------------------------------------------------------------
// Kernel C: GPCC accumulate. out[j] += weight[c] * scale[c] * key[c][j], int8
// keys streamed once (17.6 MB), f32 weights. Partial per candidate chunk, then
// a reduce pass, so no float atomics are needed and the order is fixed.
// Grid: n_chunks * 4 workgroups, one per (chunk, j-block of 512 complex).
// ---------------------------------------------------------------------------
//__FN_BEGIN__ gpcc_accum
@compute @workgroup_size(64)
fn gpcc_accum(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = lid.x;
    let chunk = wid.x / 4u;
    let jb = wid.x % 4u;
    let c0 = chunk * p.n_cand;
    let c1 = min(c0 + p.n_cand, NC);
    let q = jb * 64u + t;

    var a0 = vec2<f32>(0.0, 0.0);
    var a1 = vec2<f32>(0.0, 0.0);
    var a2 = vec2<f32>(0.0, 0.0);
    var a3 = vec2<f32>(0.0, 0.0);
    var a4 = vec2<f32>(0.0, 0.0);
    var a5 = vec2<f32>(0.0, 0.0);
    var a6 = vec2<f32>(0.0, 0.0);
    var a7 = vec2<f32>(0.0, 0.0);

    for (var c = c0; c < c1; c = c + 1u) {
        let w = weights[c] * scales[c];
        let kk = cand_c[c * C_STRIDE4 + O_KEY + q];
        a0 = a0 + wvec(kk.x, w, 0u);
        a1 = a1 + wvec(kk.x, w, 16u);
        a2 = a2 + wvec(kk.y, w, 0u);
        a3 = a3 + wvec(kk.y, w, 16u);
        a4 = a4 + wvec(kk.z, w, 0u);
        a5 = a5 + wvec(kk.z, w, 16u);
        a6 = a6 + wvec(kk.w, w, 0u);
        a7 = a7 + wvec(kk.w, w, 16u);
    }

    let base = (chunk * DIM + jb * 512u + t * 8u) * 2u;
    out[base + 0u] = a0.x;
    out[base + 1u] = a0.y;
    out[base + 2u] = a1.x;
    out[base + 3u] = a1.y;
    out[base + 4u] = a2.x;
    out[base + 5u] = a2.y;
    out[base + 6u] = a3.x;
    out[base + 7u] = a3.y;
    out[base + 8u] = a4.x;
    out[base + 9u] = a4.y;
    out[base + 10u] = a5.x;
    out[base + 11u] = a5.y;
    out[base + 12u] = a6.x;
    out[base + 13u] = a6.y;
    out[base + 14u] = a7.x;
    out[base + 15u] = a7.y;
}
//__FN_END__ gpcc_accum

//__FN_BEGIN__ gpcc_reduce
@compute @workgroup_size(64)
fn gpcc_reduce(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = lid.x;
    let jb = wid.x;
    let nchunk = p.grid;

    var a: array<vec2<f32>, 8>;
    for (var k = 0u; k < 8u; k = k + 1u) {
        a[k] = vec2<f32>(0.0, 0.0);
    }
    for (var ch = 0u; ch < nchunk; ch = ch + 1u) {
        let base = (ch * DIM + jb * 512u + t * 8u) * 2u;
        for (var k = 0u; k < 8u; k = k + 1u) {
            a[k] = a[k] + vec2<f32>(out[base + 2u * k], out[base + 2u * k + 1u]);
        }
    }

    let wbase = nchunk * DIM * 2u + (jb * 512u + t * 8u) * 2u;
    for (var k = 0u; k < 8u; k = k + 1u) {
        out[wbase + 2u * k] = a[k].x;
        out[wbase + 2u * k + 1u] = a[k].y;
    }
}
//__FN_END__ gpcc_reduce

// ---------------------------------------------------------------------------
// Diagnostics. Each isolates one cost so the numbers above can be attributed
// instead of guessed at:
//   probe_raw     the load pattern, no unpack, no reduction
//   probe_unpack  the load pattern plus every s8() unpack, no reduction
//   probe_red     a trivial body but the full 12-field Acc reduction (LDS cost)
// None of them computes a scalar; they only publish a checksum.
// ---------------------------------------------------------------------------
//__FN_BEGIN__ probe_raw
@compute @workgroup_size(WG)
fn probe_raw(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 64u;
    let t = lid.x % 64u;
    let c = (p.wg_base + wid.x) * T + g;
    var s0 = 0u;
    if (c < p.n_cand) {
        let cb = c * C_STRIDE4;
        let rb = c * R_STRIDE2;
        let sb4 = p.s_base * S_STRIDE4;
        let sb2 = p.s_base * S_R_STRIDE2;
        for (var i = 0u; i < 4u; i = i + 1u) {
            let q = i * 64u + t;
            let a = cand_c[cb + O_KEY + q];
            let b = cand_c[cb + O_NK + q];
            let d = cand_c[cb + O_TR + q];
            let e = cand_c[cb + O_Q + q];
            let f = cand_r[rb + O_PD + q];
            let h = cand_r[rb + O_NPD + q];
            let sa = st_c[sb4 + O_ROUTED + q];
            let sc = st_c[sb4 + O_COUNTER + q];
            let sg = st_c[sb4 + O_GPCC + q];
            let sr = st_r[sb2 + q];
            s0 = s0 + (a.x ^ a.y ^ a.z ^ a.w) + (b.x ^ b.w) + (d.y ^ d.z) + (e.x ^ e.w)
                + (f.x ^ f.y) + (h.x ^ h.y) + (sa.x ^ sa.w) + (sc.y ^ sc.z)
                + (sg.x ^ sg.y) + (sr.x ^ sr.y);
        }
    }
    if (t == 0u && c < p.n_cand) {
        out[c] = f32(s0 & 1023u);
    }
}
//__FN_END__ probe_raw

//__FN_BEGIN__ probe_unpack
@compute @workgroup_size(WG)
fn probe_unpack(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 64u;
    let t = lid.x % 64u;
    let c = (p.wg_base + wid.x) * T + g;
    var s0 = 0;
    if (c < p.n_cand) {
        let cb = c * C_STRIDE4;
        let rb = c * R_STRIDE2;
        let sb4 = p.s_base * S_STRIDE4;
        let sb2 = p.s_base * S_R_STRIDE2;
        for (var i = 0u; i < 4u; i = i + 1u) {
            let q = i * 64u + t;
            let a = cand_c[cb + O_KEY + q];
            let b = cand_c[cb + O_NK + q];
            let d = cand_c[cb + O_TR + q];
            let e = cand_c[cb + O_Q + q];
            let f = cand_r[rb + O_PD + q];
            let h = cand_r[rb + O_NPD + q];
            let sa = st_c[sb4 + O_ROUTED + q];
            let sc = st_c[sb4 + O_COUNTER + q];
            let sg = st_c[sb4 + O_GPCC + q];
            let sr = st_r[sb2 + q];
            s0 = s0 + s8(a.x, 0u) + s8(a.y, 8u) + s8(a.z, 16u) + s8(a.w, 24u);
            s0 = s0 + s8(b.x, 0u) + s8(b.y, 8u) + s8(b.z, 16u) + s8(b.w, 24u);
            s0 = s0 + s8(d.x, 0u) + s8(d.y, 8u) + s8(d.z, 16u) + s8(d.w, 24u);
            s0 = s0 + s8(e.x, 0u) + s8(e.y, 8u) + s8(e.z, 16u) + s8(e.w, 24u);
            s0 = s0 + s8(f.x, 0u) + s8(f.y, 8u) + s8(h.x, 0u) + s8(h.y, 8u);
            s0 = s0 + s8(sa.x, 0u) + s8(sa.y, 8u) + s8(sa.z, 16u) + s8(sa.w, 24u);
            s0 = s0 + s8(sa.x, 0u) + s8(sa.y, 8u) + s8(sc.x, 0u) + s8(sc.y, 8u);
            s0 = s0 + s8(sg.x, 0u) + s8(sg.y, 8u) + s8(sr.x, 0u) + s8(sr.y, 8u);
        }
    }
    if (t == 0u && c < p.n_cand) {
        out[c] = f32(s0 & 1023);
    }
}
//__FN_END__ probe_unpack

//__FN_BEGIN__ probe_red
@compute @workgroup_size(WG)
fn probe_red(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 64u;
    let t = lid.x % 64u;
    let c = (p.wg_base + wid.x) * T + g;
    var a = acc_zero();
    a.dm_re = i32(c & 63u);

    red[lid.x] = a;
    workgroupBarrier();
    var span = 32u;
    for (var it = 0u; it < 6u; it = it + 1u) {
        if (t < span) {
            red[lid.x] = acc_add(red[lid.x], red[lid.x + span]);
        }
        workgroupBarrier();
        span = span >> 1u;
    }
    if (t == 0u && c < p.n_cand) {
        out[c] = f32(red[g * 64u].dm_re);
    }
}
//__FN_END__ probe_red

// ---------------------------------------------------------------------------
// probe_ips: identical MAD count, three operand domains. On GCN, V_MUL_LO_U32
// (full 32x32) is quarter rate while V_MAD_U32_U24 (24-bit) is full rate, so the
// domain the compiler can bound decides the throughput. These three kernels are
// the whole reason for the shape of core2.
// ---------------------------------------------------------------------------
const IPS_ITERS: u32 = 2048u;

//__FN_BEGIN__ probe_ips_i32
@compute @workgroup_size(256)
fn probe_ips_i32(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    var a0 = i32(lid.x) + 1;
    var a1 = a0 + 3;
    var a2 = a1 + 5;
    var a3 = a2 + 7;
    var a4 = a3 + 9;
    var a5 = a4 + 11;
    var a6 = a5 + 13;
    var a7 = a6 + 15;
    let m = s8(bitcast<u32>(a0 * 7), 0u); // sign-extended i8, i32 domain
    var i = 0u;
    loop {
        if (i >= IPS_ITERS) {
            break;
        }
        a0 = a0 * m + a1;
        a1 = a1 * m + a2;
        a2 = a2 * m + a3;
        a3 = a3 * m + a4;
        a4 = a4 * m + a5;
        a5 = a5 * m + a6;
        a6 = a6 * m + a7;
        a7 = a7 * m + a0;
        i = i + 1u;
    }
    if (lid.x == 0u) {
        out[wid.x] = f32(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7);
    }
}
//__FN_END__ probe_ips_i32

//__FN_BEGIN__ probe_ips_u24
@compute @workgroup_size(256)
fn probe_ips_u24(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    var a0 = lid.x + 1u;
    var a1 = a0 + 3u;
    var a2 = a1 + 5u;
    var a3 = a2 + 7u;
    var a4 = a3 + 9u;
    var a5 = a4 + 11u;
    var a6 = a5 + 13u;
    var a7 = a6 + 15u;
    // 8-bit operands: the compiler can prove < 2^24 and emit MAD24
    let m = (a0 * 7u) & 255u;
    var i = 0u;
    loop {
        if (i >= IPS_ITERS) {
            break;
        }
        a0 = a0 * m + a1;
        a1 = a1 * m + a2;
        a2 = a2 * m + a3;
        a3 = a3 * m + a4;
        a4 = a4 * m + a5;
        a5 = a5 * m + a6;
        a6 = a6 * m + a7;
        a7 = a7 * m + a0;
        i = i + 1u;
    }
    if (lid.x == 0u) {
        out[wid.x] = f32(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7);
    }
}
//__FN_END__ probe_ips_u24

//__FN_BEGIN__ probe_ips_f32
@compute @workgroup_size(256)
fn probe_ips_f32(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    var a0 = f32(lid.x) + 1.0;
    var a1 = a0 + 3.0;
    var a2 = a1 + 5.0;
    var a3 = a2 + 7.0;
    var a4 = a3 + 9.0;
    var a5 = a4 + 11.0;
    var a6 = a5 + 13.0;
    var a7 = a6 + 15.0;
    let m = f32(s8(bitcast<u32>(i32(a0) * 7), 0u));
    var i = 0u;
    loop {
        if (i >= IPS_ITERS) {
            break;
        }
        a0 = a0 * m + a1;
        a1 = a1 * m + a2;
        a2 = a2 * m + a3;
        a3 = a3 * m + a4;
        a4 = a4 * m + a5;
        a5 = a5 * m + a6;
        a6 = a6 * m + a7;
        a7 = a7 * m + a0;
        i = i + 1u;
    }
    if (lid.x == 0u) {
        out[wid.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    }
}
//__FN_END__ probe_ips_f32


