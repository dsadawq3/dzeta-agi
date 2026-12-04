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
// The reference (`seed_weyl_transform_from_signature`) restarts the dither from
// its closed form at every 64-dimension block boundary:
//
//   dither[i][z0] = sin/cos(charge[i]*(z0+1)*12.9898 + prime_phase[i])
//   dither[i][z+1] = rotate(dither[i][z]) by (sin, cos)(charge[i]*12.9898)
//
// One lane owns one prime and walks that recurrence exactly, writing the 64
// sines of the block into workgroup memory; every lane then reads the dither of
// its own dimension out of that table. The alternative - each lane running the
// recurrence for all 64 primes itself - repeats the same 63 dependent rotations
// 64 times per lane and measured 8x slower.
//
// # Two-float arithmetic
//
// The reference is f64; the card has f32 only, and two terms live where that
// matters:
//
// * `theta[i]*zeta_basis[z]` reaches ~6e5 rad (theta ~450, a zeta zero ~1,400).
//   One f32 ulp there is 0.06 rad, and rounding the two *factors* alone costs
//   0.04 rad, so this product is precomputed once on the host in f64, reduced
//   modulo 2*pi and uploaded as a table: both factors are constants, so this is
//   the same arithmetic the reference does per token, hoisted out of the loop.
// * The dither argument `charge*(z+1)*12.9898 + prime_phase` reaches ~26,000 rad
//   and depends on the signature, so it cannot be precomputed. The block-start
//   value is evaluated as a double-float (two f32, ~48 significant bits) and
//   reduced modulo pi/2 before the polynomial; the 63 rotations after it are f32
//   exactly as the reference's recurrence is, one rounding step at a time.
// * `sin`/`cos` are a quadrant reduction plus degree-9/10 polynomials, not the
//   hardware transcendentals, whose absolute accuracy is only specified to
//   2^-11 on some drivers. Measured ~2.5e-7 absolute on the reduced range.
//
// `two_prod` does NOT use `fma`: on driver 30.0.15021 a WGSL `fma` is lowered to
// a plain multiply plus add (measured: fma(1+2^-23, 1-2^-23, -1) returns 0, and
// fma(kf, f32(pi/2), -kf*f32(pi/2)) returns 0), so a fused multiply-add would
// silently collapse every two-float pair to its high half - that mistake cost a
// factor of 50 in accuracy before it was found. Dekker's product with an exact
// 12-bit split needs no fused op at all.
//
// # Shape
//
// One 64-thread workgroup per 64-dimension block, one dimension per lane. Every
// global quantity (the two normalisations, padic_base) is a fixed-order 64-lane
// tree reduction: wider workgroup reductions return wrong values on driver
// 30.0.15021 (see the crate docs), so the reduction width is a correctness
// requirement. The grid travels in the uniform and stays at or below 8192
// workgroups. No f16; 17 KB of workgroup memory (the 16 KB dither table plus
// 0.5 KB of reductions).

// ---------------------------------------------------------------------------
// uniform blocks (one per entry point family; a pipeline binds only its own)
// ---------------------------------------------------------------------------

struct AmplParams {
    dim: u32,      // complex elements
    n: u32,        // seed primes
    en_off: u32,   // float offset of energy[n]      in `constants`
    pp_off: u32,   // float offset of prime_phase[n]
    base_off: u32, // float offset of phase_base[n*dim]
    grid: u32,     // workgroups in this dispatch
    pad0: u32,
    pad1: u32,
};

struct FinalizeParams {
    dim: u32,
    blocks: u32,      // per-workgroup partial sums to reduce
    n: u32,           // seed primes
    en_off: u32,      // energy[n]
    plog_off: u32,    // padic_log[n]
    pval_off: u32,    // prime % 997 + 2, as f32
    scalars_off: u32, // float offset of the scalar area inside `aux`
    dst: u32,         // scalar slot: 0 = norm of the first pass, 1 = after DI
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

// Unnormalised amplitudes (interleaved re, im; `2*dim` floats), and the
// dimensional-interference output. One of them is written per run.
@group(0) @binding(2) var<storage, read_write> buf_a: array<f32>;
@group(0) @binding(3) var<storage, read_write> buf_b: array<f32>;

// [0..grid) per-workgroup partial sums, then the scalars:
// [scalars_off + 0] = sum |ampl|^2, +1 = sum |di|^2, +2 = padic_base.
@group(0) @binding(4) var<storage, read_write> aux: array<f32>;

// [0..2*dim) normalised amplitudes, [2*dim..3*dim) normalised p-adic seed.
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

@group(0) @binding(6) var<uniform> ampl_p: AmplParams;
@group(0) @binding(7) var<uniform> fin_p: FinalizeParams;
@group(0) @binding(8) var<uniform> di_p: DiParams;

// ---------------------------------------------------------------------------
// workgroup memory
// ---------------------------------------------------------------------------

var<workgroup> red: array<f32, 64>;
var<workgroup> w_weight: array<f32, 64>;
var<workgroup> w_charge: array<f32, 64>;
// dither[i * 64 + lane]: the 64 sines of the block, one row per prime. Rows are
// contiguous per dimension, so the read below is one coalesced 256 B line per
// prime and per workgroup.
var<workgroup> w_dither: array<f32, 4096>;

// ---------------------------------------------------------------------------
// double-float helpers: a value is (hi, lo) with hi + lo the exact sum
// ---------------------------------------------------------------------------

fn split_bits(a: f32) -> vec2<f32> {
    // Top 12 significand bits, exactly; the remainder is exact too.
    let hi = bitcast<f32>(bitcast<u32>(a) & 0xfffff000u);
    return vec2<f32>(hi, a - hi);
}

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
    let p = a * b;
    let sa = split_bits(a);
    let sb = split_bits(b);
    // Each partial product is exact (12 + 12 bits), so the sum is the exact
    // residual of `a * b` up to a few ulps of its own magnitude.
    let e = ((sa.x * sb.x - p) + sa.x * sb.y + sa.y * sb.x) + sa.y * sb.y;
    return vec2<f32>(p, e);
}

// ---------------------------------------------------------------------------
// sin/cos: quadrant reduction plus polynomials
// ---------------------------------------------------------------------------

const HALF_PI_HI: f32 = 1.5707963705062866; // f32(pi/2)
const HALF_PI_LO: f32 = -4.371138828673793e-8; // pi/2 - f64(HALF_PI_HI)
const INV_HALF_PI: f32 = 0.6366197466850281; // f32(2/pi)

fn sin_poly(x: f32) -> f32 {
    // |x| <= pi/4: x - x^3/6 + ... + x^9/9!, truncation < 2e-9.
    let u = x * x;
    var s = 2.7557319e-6;
    s = s * u - 1.9841270e-4;
    s = s * u + 8.3333338e-3;
    s = s * u - 1.6666667e-1;
    return x * (s * u + 1.0);
}

fn cos_poly(x: f32) -> f32 {
    // |x| <= pi/4: 1 - x^2/2 + ... + x^10/10!, truncation < 2e-10.
    let u = x * x;
    var c = -2.7557320e-7;
    c = c * u + 2.4801588e-5;
    c = c * u - 1.3888889e-3;
    c = c * u + 4.1666668e-2;
    c = c * u - 0.5;
    return c * u + 1.0;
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

// sin/cos of a plain f32 phase (|x| <~ 5.5 here, so kf <= 4 and `kf * HALF_PI_HI`
// is exact: multiplying a 24-bit number by 1..4 adds no significand bits).
fn sincos_phase(x: f32) -> vec2<f32> {
    let kf = round(x * INV_HALF_PI);
    let r = (x - kf * HALF_PI_HI) - kf * HALF_PI_LO;
    return apply_quadrant(i32(kf) & 3, vec2<f32>(sin_poly(r), cos_poly(r)));
}

// sin/cos of the double-float (hi + lo), for the large dither argument.
fn sincos_df(hi: f32, lo: f32) -> vec2<f32> {
    let kf = round(hi * INV_HALF_PI);
    let p = two_prod(kf, HALF_PI_HI);
    let plo = p.y + kf * HALF_PI_LO;
    let r = (hi - p.x) + (lo - plo);
    return apply_quadrant(i32(kf) & 3, vec2<f32>(sin_poly(r), cos_poly(r)));
}

// ---------------------------------------------------------------------------
// dither phase of one (prime, dimension): charge*(z+1)*12.9898 + prime_phase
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

    // One lane per prime: weight and the whole block's dither recurrence.
    if (lane < n) {
        let charge = signature[lane];
        w_charge[lane] = charge;
        let act = clamp(0.45 + 0.35 * abs(charge), 0.0, 1.0);
        w_weight[lane] = act * constants[ampl_p.en_off + lane];

        let q = two_prod(charge, C_HI);
        let qlo = q.y + charge * C_LO;
        let step = sincos_df(q.x, qlo); // (sin, cos)(charge*12.9898)
        let ph = dither_phase(
            charge,
            f32(bstart) + 1.0,
            constants[ampl_p.pp_off + lane],
        );
        let start = sincos_df(ph.x, ph.y);
        var d_sin = start.x;
        var d_cos = start.y;
        let row = lane * 64u;
        for (var t: u32 = 0u; t < 64u; t = t + 1u) {
            w_dither[row + t] = d_sin;
            let next_sin = d_sin * step.y + d_cos * step.x;
            let next_cos = d_cos * step.y - d_sin * step.x;
            d_sin = next_sin;
            d_cos = next_cos;
        }
    }
    workgroupBarrier();

    let z = bstart + lane;
    var part = 0.0;
    if (z < ampl_p.dim) {
        var acc_re = 0.0;
        var acc_im = 0.0;
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            let phase = constants[ampl_p.base_off + i * ampl_p.dim + z]
                + w_charge[i] * 0.5
                + 0.03 * w_dither[i * 64u + lane];
            let sc = sincos_phase(phase);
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
// 2. padic_base and the global squared norm, in one workgroup
// ---------------------------------------------------------------------------

fn padic_base_of(lane: u32) -> f32 {
    var term = 0.0;
    if (lane < fin_p.n) {
        let charge = signature[lane];
        let act = clamp(0.45 + 0.35 * abs(charge), 0.0, 1.0);
        let coordinate = constants[fin_p.plog_off + lane] * (1.0 + charge);
        term = act * constants[fin_p.en_off + lane]
            * padic_norm(coordinate, constants[fin_p.pval_off + lane]);
    }
    return reduce64(lane, term);
}

fn partial_sum_of(lane: u32) -> f32 {
    var partial = 0.0;
    for (var i: u32 = lane; i < fin_p.blocks; i = i + 64u) {
        partial = partial + aux[i];
    }
    return reduce64(lane, partial);
}

/// `sign(padic_base)/sqrt(dim)`, or zero below the reference's 1e-30 floor.
fn padic_value(padic_base: f32, dim: u32) -> f32 {
    if (abs(padic_base) > 1.0e-30) {
        return sign(padic_base) * inverseSqrt(f32(dim));
    }
    return 0.0;
}

@compute @workgroup_size(64)
fn weyl_reduce_norm(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let padic_base = padic_base_of(lane);
    if (lane == 0u) {
        aux[fin_p.scalars_off + 2u] = padic_base;
    }
    let norm2 = partial_sum_of(lane);
    if (lane == 0u) {
        aux[fin_p.scalars_off + fin_p.dst] = norm2;
    }
}

// ---------------------------------------------------------------------------
// 3. finishing: reduce the squared norm, normalise the amplitudes and write the
//    p-adic seed. One workgroup walks the whole vector, so the two global sums
//    and the scaling cost a single dispatch. Two entry points pick the source
//    buffer: worse than doubling the copy for a `bool` uniform.
// ---------------------------------------------------------------------------

fn write_scaled(z: u32, re: f32, im: f32, inv: f32, padic: f32) {
    out[2u * z] = re * inv;
    out[2u * z + 1u] = im * inv;
    out[2u * fin_p.dim + z] = padic;
}

fn norm_inverse(norm2: f32) -> f32 {
    if (norm2 > 1.0e-30) {
        return inverseSqrt(norm2);
    }
    return 1.0;
}

@compute @workgroup_size(64)
fn weyl_finish_plain(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let padic_base = padic_base_of(lane);
    let norm2 = partial_sum_of(lane);
    let inv = norm_inverse(norm2);
    let padic = padic_value(padic_base, fin_p.dim);
    for (var z: u32 = lane; z < fin_p.dim; z = z + 64u) {
        write_scaled(z, buf_a[2u * z], buf_a[2u * z + 1u], inv, padic);
    }
}

// ---------------------------------------------------------------------------
// 3b. dimensional interference: fold shifted copies of the normalised amplitude
//     back into it, gated by the signature charge. Runs across the dimension
//     grid; `weyl_finish_di` then renormalises and writes the output.
//
//     fold[z] = sqrt(dim) * (src[ia]*conj(src[ib]) + 0.5*src[z]*conj(src[ic]))
//     out[z]  = src[z] + strength*gate*phase_gate*fold[z]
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
        // norm1 was published by `weyl_reduce_norm`.
        let inv = norm_inverse(aux[di_p.scalars_off]);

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

// 3c. renormalise the folded amplitudes and write the output.
@compute @workgroup_size(64)
fn weyl_finish_di(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let norm2 = partial_sum_of(lane);
    let inv = norm_inverse(norm2);
    // padic_base was published by `weyl_reduce_norm`.
    let padic = padic_value(aux[fin_p.scalars_off + 2u], fin_p.dim);
    for (var z: u32 = lane; z < fin_p.dim; z = z + 64u) {
        write_scaled(z, buf_b[2u * z], buf_b[2u * z + 1u], inv, padic);
    }
}
