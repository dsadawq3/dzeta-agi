// Weyl context transform of a DZETA signature.
//
//   ampl[z]  = sum_i weight[i] * exp(i * (theta[i]*zeta_basis[z] + charge[i]/2
//                                        + 0.03*dither[i][z]))
//   padic[j] = padic_base, renormalised to unit L2
//   padic_base = sum_i act[i] * energy[i] * padic_norm(padic_log[i]*(1+charge[i]),
//                                                      prime[i] % 997 + 2)
//   act[i]   = clamp(0.45 + 0.35*|charge[i]|, 0, 1)
//   weight[i]= act[i] * energy[i]
//
// The reference (`seed_weyl_transform_from_signature`) restarts the dither
// recurrence from its closed form at every 64-dimension block boundary:
//
//   dither[i][z0] = sin/cos(charge[i]*(z0+1)*12.9898 + prime_phase[i])
//   dither[i][z+1] = rotate(dither[i][z]) by (sin, cos)(charge[i]*12.9898)
//
// The rotation only exists to bound floating-point drift; the value it converges
// to is the closed form sin/cos(charge[i]*(z+1)*12.9898 + prime_phase[i]). A GPU
// has no f64, and that argument reaches ~26,000 rad at dim 2048, where one f32
// ulp is 2e-3 rad: computing it directly in f32 would put 2e-4 of noise into the
// phase. The kernel therefore evaluates the same closed form with a double-float
// (hi + lo, two f32) argument and a mod-pi/2 reduction, so the block-start value
// agrees with the f64 reference to ~1e-8 rad while costing a fixed handful of
// instructions instead of up to 63 dependent rotations per lane.
//
// theta[i]*zeta_basis[z] is far worse: theta reaches ~450 rad and a zeta zero
// ~1,400, so the product reaches ~6e5 rad, where the f32 ulp is 0.06 rad and the
// f32 rounding of the two factors alone is 0.04 rad. No amount of in-kernel
// arithmetic recovers that, so the host precomputes the product once, reduces it
// mod 2*pi in f64 and uploads it as `phase_base[i*dim + z]` (the same arithmetic
// the reference does every token, hoisted out of the loop because both factors
// are constants). The kernel adds the two small remaining terms to it.
//
// Shape, from the measured probe: one 64-thread workgroup per 64-dimension block
// (one dimension per lane), reductions inside one wave (64 lanes, never wider:
// wider workgroup reductions return wrong values on driver 30.0.15021), the grid
// in the uniform with at most 8192 workgroups, no f16, 1.5 KB of workgroup
// memory. The two global normalisations run as a 64-lane partial-sum reduction
// over the per-workgroup sums, so every output value is produced by one lane with
// a fixed loop order and two runs of the same input are bit-identical.

// ---------------------------------------------------------------------------
// uniform blocks (one per entry point; a pipeline layout only binds its own)
// ---------------------------------------------------------------------------

struct AmplParams {
    dim: u32,      // complex elements
    n: u32,        // seed primes
    en_off: u32,   // float offset of energy[n]     in `constants`
    pp_off: u32,   // float offset of prime_phase[n]
    base_off: u32, // float offset of phase_base[n*dim]
    grid: u32,     // workgroups in this dispatch
    pad0: u32,
    pad1: u32,
};

struct ReduceParams {
    blocks: u32,      // partial sums to reduce
    dst: u32,         // scalar slot: 0 = norm1, 1 = norm2
    n: u32,           // seed primes
    en_off: u32,      // energy[n]
    plog_off: u32,    // padic_log[n]
    pval_off: u32,    // prime % 997 + 2, as f32
    scalars_off: u32, // float offset of the scalar area inside `aux`
    pad0: u32,
};

struct ScaleParams {
    dim: u32,
    inv_index: u32,   // scalar slot holding the squared norm to normalise by
    scalars_off: u32,
    pad0: u32,
};

struct DiParams {
    dim: u32,
    n: u32,
    shift_a: u32,
    shift_b: u32,
    shift_c: u32,
    stride: u32,
    strength: f32,
    scalars_off: u32,
};

// ---------------------------------------------------------------------------
// buffers
// ---------------------------------------------------------------------------

// Packed host constants: energy[n] | prime_phase[n] | padic_log[n] | pval[n] |
// phase_base[n*dim]. Read-only, uploaded once by `GpuWeyl::new`.
@group(0) @binding(0) var<storage, read> constants: array<f32>;

// Per-token signature, `n` floats.
@group(0) @binding(1) var<storage, read> signature: array<f32>;

// Unnormalised amplitudes (interleaved re, im) and the dimensional-interference
// output. Only one of them is written per run and only one is scaled into `out`.
@group(0) @binding(2) var<storage, read_write> buf_a: array<f32>;
@group(0) @binding(3) var<storage, read_write> buf_b: array<f32>;

// [0..grid) per-workgroup partial sums, then the four scalars:
// [scalars_off + 0] = sum |ampl|^2, +1 = sum |di|^2, +2 = padic_base, +3 spare.
@group(0) @binding(4) var<storage, read_write> aux: array<f32>;

// [0..2*dim) normalised amplitudes, [2*dim..3*dim) normalised p-adic seed.
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

// One uniform per entry point: a bind group layout only carries the one its
// pipeline uses, so the module holds four declarations.
@group(0) @binding(6) var<uniform> ampl_p: AmplParams;
@group(0) @binding(7) var<uniform> red_p: ReduceParams;
@group(0) @binding(8) var<uniform> scale_p: ScaleParams;
@group(0) @binding(9) var<uniform> di_p: DiParams;

// ---------------------------------------------------------------------------
// workgroup memory
// ---------------------------------------------------------------------------

var<workgroup> red: array<f32, 64>;
var<workgroup> w_weight: array<f32, 64>;
var<workgroup> w_step_sin: array<f32, 64>;
var<workgroup> w_step_cos: array<f32, 64>;
var<workgroup> w_start_sin: array<f32, 64>;
var<workgroup> w_start_cos: array<f32, 64>;

// ---------------------------------------------------------------------------
// double-float helpers: a value is (hi, lo) with hi + lo the exact sum
// ---------------------------------------------------------------------------

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    return vec2<f32>(s, e);
}

fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    // Requires |a| >= |b|.
    let s = a + b;
    let e = b - (s - a);
    return vec2<f32>(s, e);
}

fn two_prod(a: f32, b: f32) -> vec2<f32> {
    // `fma` is a fused multiply-add on this backend, so the residual is exact.
    let p = a * b;
    let e = fma(a, b, -p);
    return vec2<f32>(p, e);
}

// Exact product of a double-float and an f32, one rounding of the small part.
fn df_mul_f(a: vec2<f32>, b: f32) -> vec2<f32> {
    let p = two_prod(a.x, b);
    let lo = p.y + a.y * b;
    return quick_two_sum(p.x, lo);
}

// ---------------------------------------------------------------------------
// sin/cos: quadrant reduction plus minimax-quality polynomials
// ---------------------------------------------------------------------------
//
// The hardware sin/cos is only specified to 2^-11 absolute on some drivers, and
// the crate's contract is "same value as the f64 reference to ~1e-6", so the
// kernel carries its own kernels of ~2e-7 absolute error on the reduced range.

const HALF_PI_HI: f32 = 1.5707963705062866; // f32(pi/2)
const HALF_PI_LO: f32 = -4.371138828673793e-8; // pi/2 - f64(HALF_PI_HI)
const INV_HALF_PI: f32 = 0.6366197466850281; // f32(2/pi)

fn sin_taylor(x: f32) -> f32 {
    // |x| <= pi/4: x - x^3/6 + ... + x^11/11!, truncation < 1e-11.
    let u = x * x;
    var s = -2.5052108e-8;
    s = fma(s, u, 2.7557319e-6);
    s = fma(s, u, -1.9841270e-4);
    s = fma(s, u, 8.3333338e-3);
    s = fma(s, u, -1.6666667e-1);
    return x * fma(s, u, 1.0);
}

fn cos_taylor(x: f32) -> f32 {
    // |x| <= pi/4: 1 - x^2/2 + ... + x^12/12!, truncation < 1e-12.
    let u = x * x;
    var c = 2.0876756e-9;
    c = fma(c, u, -2.7557320e-7);
    c = fma(c, u, 2.4801588e-5);
    c = fma(c, u, -1.3888889e-3);
    c = fma(c, u, 4.1666668e-2);
    c = fma(c, u, -0.5);
    return fma(c, u, 1.0);
}

// `sc` is (sin r, cos r) for an angle r in [-pi/4, pi/4] that is q quadrants
// short of the requested angle.
fn apply_quadrant(q: i32, sc: vec2<f32>) -> vec2<f32> {
    let odd = (q & 1) != 0;
    var s = select(sc.x, sc.y, odd);
    var c = select(sc.y, sc.x, odd);
    let q2 = (q & 2) != 0;
    if (q2) {
        s = -s;
    }
    if ((q & 1) != 0) != q2 {
        c = -c;
    }
    return vec2<f32>(s, c);
}

// sin/cos of a plain f32, for angles already small (|x| <~ 4).
fn sincos_reduced(x: f32) -> vec2<f32> {
    let kf = round(x * INV_HALF_PI);
    let r = fma(-kf, HALF_PI_HI, x) - kf * HALF_PI_LO;
    return apply_quadrant(i32(kf) & 3, vec2<f32>(sin_taylor(r), cos_taylor(r)));
}

// sin/cos of the double-float (hi + lo), for large arguments.
fn sincos_df(hi: f32, lo: f32) -> vec2<f32> {
    let kf = round(hi * INV_HALF_PI);
    let p = two_prod(kf, HALF_PI_HI);
    let plo = p.y + kf * HALF_PI_LO;
    let r = (hi - p.x) + (lo - plo);
    return apply_quadrant(i32(kf) & 3, vec2<f32>(sin_taylor(r), cos_taylor(r)));
}

// ---------------------------------------------------------------------------
// dither phase: charge * (z+1) * 12.9898 + prime_phase, as a double-float
// ---------------------------------------------------------------------------

const C_HI: f32 = 12.989800453186035; // f32(12.9898)
const C_LO: f32 = -4.531860327006143e-7; // 12.9898 - f64(C_HI)

fn dither_phase(charge: f32, z1: f32, pp: f32) -> vec2<f32> {
    // q = charge * 12.9898 to ~48 bits, then q * (z+1) exactly in hi/lo.
    let q = two_prod(charge, C_HI);
    let qlo = q.y + charge * C_LO;
    let a = two_prod(z1, q.x);
    let alo = a.y + z1 * qlo + pp;
    return two_sum(a.x, alo);
}

// ---------------------------------------------------------------------------
// p-adic norm p^-v_p(x), verbatim from the reference's scaling loops
// ---------------------------------------------------------------------------

fn padic_norm(x: f32, p: f32) -> f32 {
    if (p < 2.0) {
        return 0.0;
    }
    var ax = abs(x);
    if (ax < 1.0e-30) {
        return 0.0;
    }
    // NaN fails both comparisons; an infinity exceeds the f32 maximum.
    if (!(ax <= 3.4028235e38)) {
        return 0.0;
    }
    var v = 0.0;
    var guard: u32 = 0u;
    while (ax > 1.0 && guard < 512u) {
        ax = ax / p;
        v = v + 1.0;
        guard = guard + 1u;
    }
    guard = 0u;
    while (ax > 0.0 && ax < 1.0 && guard < 512u) {
        ax = ax * p;
        v = v - 1.0;
        guard = guard + 1u;
    }
    return pow(p, -v);
}

// ---------------------------------------------------------------------------
// fixed-order 64-lane tree reduction (one wave, never wider)
// ---------------------------------------------------------------------------

fn reduce64(lane: u32, value: f32) -> f32 {
    red[lane] = value;
    workgroupBarrier();
    var span: u32 = 32u;
    for (var step: u32 = 0u; step < 6u; step = step + 1u) {
        if (lane < span) {
            red[lane] = red[lane] + red[lane + span];
        }
        workgroupBarrier();
        span = span >> 1u;
    }
    // Everything is settled: the caller may reuse `red` immediately.
    let total = red[0];
    workgroupBarrier();
    return total;
}

// ---------------------------------------------------------------------------
// 1. amplitudes: one workgroup per 64-dimension block, one dimension per lane
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn weyl_ampl(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    let n = ampl_p.n;
    let bstart = wid.x * 64u;

    // Per-prime values, one prime per lane: weight, step rotation, and the
    // block-start dither (shared by all 64 dimensions of the block).
    if (lane < n) {
        let charge = signature[lane];
        let act = clamp(0.45 + 0.35 * abs(charge), 0.0, 1.0);
        w_weight[lane] = act * constants[ampl_p.en_off + lane];

        let q = two_prod(charge, C_HI);
        let qlo = q.y + charge * C_LO;
        let step = sincos_df(q.x, qlo);
        w_step_sin[lane] = step.x;
        w_step_cos[lane] = step.y;

        let start_phase = dither_phase(
            charge,
            f32(bstart) + 1.0,
            constants[ampl_p.pp_off + lane],
        );
        let start = sincos_df(start_phase.x, start_phase.y);
        w_start_sin[lane] = start.x;
        w_start_cos[lane] = start.y;
    }
    workgroupBarrier();

    let z = bstart + lane;
    var part = 0.0;
    if (z < ampl_p.dim) {
        var acc_re = 0.0;
        var acc_im = 0.0;
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            let charge = signature[i];
            let step_sin = w_step_sin[i];
            let step_cos = w_step_cos[i];
            var d_sin = w_start_sin[i];
            var d_cos = w_start_cos[i];
            // Restart from the closed form at the block boundary, advance by the
            // rotation exactly as the reference does.
            for (var k: u32 = 0u; k < lane; k = k + 1u) {
                let next_sin = d_sin * step_cos + d_cos * step_sin;
                let next_cos = d_cos * step_cos - d_sin * step_sin;
                d_sin = next_sin;
                d_cos = next_cos;
            }
            let phase = constants[ampl_p.base_off + i * ampl_p.dim + z]
                + charge * 0.5
                + 0.03 * d_sin;
            let sc = sincos_reduced(phase);
            acc_re = acc_re + w_weight[i] * sc.y; // cos
            acc_im = acc_im + w_weight[i] * sc.x; // sin
        }
        buf_a[2u * z] = acc_re;
        buf_a[2u * z + 1u] = acc_im;
        part = acc_re * acc_re + acc_im * acc_im;
    }

    let total = reduce64(lane, part);
    if (lane == 0u) {
        aux[wid.x] = total;
    }
}

// ---------------------------------------------------------------------------
// 2. reduction: padic_base and the global squared norm, both in one workgroup
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn weyl_reduce(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let n = red_p.n;

    // padic_base = sum_i act * energy * padic_norm(...)
    var term = 0.0;
    if (lane < n) {
        let charge = signature[lane];
        let act = clamp(0.45 + 0.35 * abs(charge), 0.0, 1.0);
        let en = constants[red_p.en_off + lane];
        let coord = constants[red_p.plog_off + lane] * (1.0 + charge);
        term = act * en * padic_norm(coord, constants[red_p.pval_off + lane]);
    }
    let padic_base = reduce64(lane, term);
    if (lane == 0u) {
        aux[red_p.scalars_off + 2u] = padic_base;
    }

    // sum of the per-workgroup squared norms
    var partial = 0.0;
    for (var i: u32 = lane; i < red_p.blocks; i = i + 64u) {
        partial = partial + aux[i];
    }
    let norm2 = reduce64(lane, partial);
    if (lane == 0u) {
        aux[red_p.scalars_off + red_p.dst] = norm2;
    }
}

// ---------------------------------------------------------------------------
// 3. scaling into the output. Two entry points so the source buffer is a
//    static binding: buf_a without dimensional interference, buf_b with it.
// ---------------------------------------------------------------------------

fn write_scaled(z: u32, re: f32, im: f32) {
    let nrm2 = aux[scale_p.scalars_off + scale_p.inv_index];
    var inv = 1.0;
    if (nrm2 > 1.0e-30) {
        inv = inverseSqrt(nrm2);
    }
    out[2u * z] = re * inv;
    out[2u * z + 1u] = im * inv;

    // The p-adic vector is the constant `padic_base` renormalised: the norm is
    // |padic_base| * sqrt(dim), so every element is sign(padic_base)/sqrt(dim).
    // Zero when the reference's 1e-30 floor keeps the vector untouched.
    let pb = aux[scale_p.scalars_off + 2u];
    var pv = 0.0;
    if (abs(pb) > 1.0e-30) {
        pv = sign(pb) * inverseSqrt(f32(scale_p.dim));
    }
    out[2u * scale_p.dim + z] = pv;
}

@compute @workgroup_size(64)
fn weyl_scale_plain(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let z = wid.x * 64u + lid.x;
    if (z < scale_p.dim) {
        write_scaled(z, buf_a[2u * z], buf_a[2u * z + 1u]);
    }
}

@compute @workgroup_size(64)
fn weyl_scale_di(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let z = wid.x * 64u + lid.x;
    if (z < scale_p.dim) {
        write_scaled(z, buf_b[2u * z], buf_b[2u * z + 1u]);
    }
}

// ---------------------------------------------------------------------------
// 4. dimensional interference: fold shifted copies of the normalised amplitude
//    back into it, gated by the signature charge, then renormalise.
//
//    fold[z] = sqrt(dim) * (src[ia]*conj(src[ib]) + 0.5*src[z]*conj(src[ic]))
//    out[z]  = src[z] + strength*gate*phase_gate*fold[z]
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn weyl_interference(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lane = lid.x;
    let z = wid.x * 64u + lane;
    var part = 0.0;
    if (z < di_p.dim) {
        let count = di_p.dim;
        let nrm1 = aux[di_p.scalars_off];
        var inv = 1.0;
        if (nrm1 > 1.0e-30) {
            inv = inverseSqrt(nrm1);
        }

        let ia = (z + di_p.shift_a) % count;
        let ib = (z * di_p.stride + di_p.shift_b) % count;
        let ic = (z + di_p.shift_c) % count;

        let ar = buf_a[2u * ia] * inv;
        let ai = buf_a[2u * ia + 1u] * inv;
        let br = buf_a[2u * ib] * inv;
        let bi = buf_a[2u * ib + 1u] * inv;
        let zr = buf_a[2u * z] * inv;
        let zi = buf_a[2u * z + 1u] * inv;
        let cr = buf_a[2u * ic] * inv;
        let ci = buf_a[2u * ic + 1u] * inv;

        let charge = signature[z % di_p.n];
        let gate = 0.55 + 0.45 * abs(charge);
        let pg_re = 1.0 + 0.15 * charge;
        let pg_im = 0.35 * charge;

        // a*conj(b): re = ar*br + ai*bi, im = ai*br - ar*bi
        let p1r = ar * br + ai * bi;
        let p1i = ai * br - ar * bi;
        let p2r = zr * cr + zi * ci;
        let p2i = zi * cr - zr * ci;

        let fold_scale = sqrt(f32(count));
        let fr = fold_scale * (p1r + 0.5 * p2r);
        let fi = fold_scale * (p1i + 0.5 * p2i);

        let s = di_p.strength * gate;
        let out_re = zr + s * (pg_re * fr - pg_im * fi);
        let out_im = zi + s * (pg_re * fi + pg_im * fr);

        buf_b[2u * z] = out_re;
        buf_b[2u * z + 1u] = out_im;
        part = out_re * out_re + out_im * out_im;
    }

    let total = reduce64(lane, part);
    if (lane == 0u) {
        aux[wid.x] = total;
    }
}
