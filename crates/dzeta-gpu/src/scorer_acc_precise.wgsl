// Compensated accumulator block for `scorer.wgsl` (injected at `//@@ACC@@`),
// selected by `GpuScorer::set_precise(true)`.
//
// Two things are compensated here, and both are needed:
//
// 1. Summation. Every scalar accumulator is a Neumaier pair `(s, c)` holding
//    `s + c`, so the 2048 terms of a dot product (32 per lane, then a 6-level
//    tree over 64 lanes) do not lose the low bits of each add.
// 2. Products. An f32 product is rounded before it is summed, and on a
//    dot of two unit vectors that rounding alone is ~2e-7 relative - larger
//    than the accumulation error once (1) is fixed. Every product therefore
//    carries its exact residual via Dekker's two_prod, and both halves go into
//    the accumulator. WGSL `fma` is NOT fused on the Polaris driver (it lowers
//    to a plain multiply plus add, so the residual would be exactly 0), which is
//    why `two_prod` uses the bit-mask split `& 0xfffff000` and never `fma`.
//
// The magnitudes |z| are formed in double-float as well: squaring two f32
// components and taking an f32 sqrt costs ~1.2e-7 relative on its own, which
// would put the reported |dm_abs| above the accumulation error it is meant to
// expose.
//
// `c_add` is the symmetric Neumaier step:
//   t = s + x;  |s| >= |x| ? c += (s - t) + x : c += (x - t) + s;  s = t
// and `c_value` finally rounds s + c to f32. Everything here stays in a fixed
// operation order, so the kernel remains bit-reproducible.

// Neumaier pair: the value is s + c.
struct C {
    s: f32,
    c: f32,
};

// One accumulator per scalar, same seven as the plain block.
struct Acc {
    dm_re: C,         // 1. conj(routed_fp) * keys
    dm_im: C,
    padic_dot: C,     // 2. routed_padic * padic
    raw_re: C,        // 3. conj(counter_fp) * keys
    raw_im: C,
    bridge_re: C,     // 4. conj(projected) * query
    bridge_im: C,
    bridge_pn: C,     //    sum |projected|^2
    bridge_qn: C,     //    sum |query|^2
    neg_re: C,        // 5. conj(routed_fp) * neg_key
    neg_im: C,
    neg_padic_dot: C, // 6. routed_padic * neg_padic
    gpcc: C,          // 7. Re(conj(keys) * gpcc_state)
};

// 13 pairs = 104 B per slot, 26624 B per workgroup of 256: four 64-slot
// segments. Fits the 32 KB the adapter offers.
var<workgroup> red: array<Acc, 256>;

fn c_zero() -> C {
    return C(0.0, 0.0);
}

// Neumaier add of one f32 term.
//
// Branchless on purpose: a per-lane `if` on |a.s| >= |x| diverges inside a wave
// and the driver runs both sides anyway, so the larger and smaller operands are
// selected with `select` instead. Same value, same rounding, one straight line.
fn c_add(a: C, x: f32) -> C {
    let t = a.s + x;
    let big = abs(a.s) >= abs(x);
    let hi = select(x, a.s, big);
    let lo = select(a.s, x, big);
    return C(t, a.c + ((hi - t) + lo));
}

// a += b, b in full (s, c) precision.
fn c_merge(a: C, b: C) -> C {
    return c_add(c_add(a, b.s), b.c);
}

// The value the caller reports: one f32 rounding of s + c.
fn c_value(a: C) -> f32 {
    return a.s + a.c;
}

// Exact 12/12 bit split; exact under contraction because it is a mask.
fn split_bits(a: f32) -> vec2<f32> {
    let hi = bitcast<f32>(bitcast<u32>(a) & 0xfffff000u);
    return vec2<f32>(hi, a - hi);
}

// (p, e) with p = f32(a * b) and p + e = a * b exactly.
fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let sa = split_bits(a);
    let sb = split_bits(b);
    let e = ((sa.x * sb.x - p) + sa.x * sb.y + sa.y * sb.x) + sa.y * sb.y;
    return vec2<f32>(p, e);
}

// (hi, lo) sum of two exact products, kept as a double-float pair.
fn df_add2(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    let s = x.x + y.x;
    let v = s - x.x;
    let e = ((x.x - (s - v)) + (y.x - v)) + (x.y + y.y);
    return vec2<f32>(s, e);
}

fn acc_zero() -> Acc {
    return Acc(
        c_zero(), c_zero(),
        c_zero(),
        c_zero(), c_zero(),
        c_zero(), c_zero(), c_zero(), c_zero(),
        c_zero(), c_zero(),
        c_zero(),
        c_zero(),
    );
}

// a += u * v, with the exact product residual kept.
fn acc_mul(a: C, u: f32, v: f32) -> C {
    let p = two_prod(u, v);
    return c_add(c_add(a, p.x), p.y);
}

// a += u1 * v1 + u2 * v2. The two products are added separately on purpose: a
// pair sum would round the pair before it ever reaches the accumulator, which is
// the error this mode exists to remove.
fn acc_mul2(a: C, u1: f32, v1: f32, u2: f32, v2: f32) -> C {
    return acc_mul(acc_mul(a, u1, v1), u2, v2);
}

fn acc_value(a: C) -> f32 {
    return c_value(a);
}

// |(x, y)| from two compensated components, in double-float:
// squares via two_prod, two_sum on the high halves, then the sqrt residual
// (including the rounding of sqrt itself) folded back in, with a single final
// rounding to f32.
//
// Correcting the sqrt matters: `sqrt(s)` rounds to 0.5 ulp on its own, and an
// uncorrected second rounding of the sum lands the reported magnitude at a full
// ulp (1.19e-7 relative), which is exactly the error this mode is meant to be
// below.
fn c_abs_pair(x: C, y: C) -> vec2<f32> {
    let xh = x.s + x.c;
    let xl = x.c - (xh - x.s);
    let yh = y.s + y.c;
    let yl = y.c - (yh - y.s);
    let px = two_prod(xh, xh);
    let py = two_prod(yh, yh);
    let s = px.x + py.x;
    if (s <= 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let v = s - px.x;
    let lo = ((px.x - (s - v)) + (py.x - v))
        + ((px.y + 2.0 * xh * xl) + (py.y + 2.0 * yh * yl));
    let h = sqrt(s);
    let hh = two_prod(h, h);
    let r = ((s - hh.x) - hh.y) + lo;
    return vec2<f32>(h, r / (2.0 * h));
}

fn acc_abs(x: C, y: C) -> f32 {
    let h = c_abs_pair(x, y);
    return h.x + h.y;
}

// A compensated sum as a (hi, lo) pair, renormalised.
fn c_pair(a: C) -> vec2<f32> {
    let hi = a.s + a.c;
    return vec2<f32>(hi, a.c - (hi - a.s));
}

// (hi, lo) product of two pairs; the terms below x.y * y.y are negligible.
fn df_mul(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    let p = two_prod(x.x, y.x);
    return vec2<f32>(p.x, p.y + (x.x * y.y + x.y * y.x));
}

// sqrt of a pair, corrected for the rounding of sqrt(hi).
fn df_sqrt(x: vec2<f32>) -> vec2<f32> {
    if (x.x <= 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let h = sqrt(x.x);
    let hh = two_prod(h, h);
    let r = ((x.x - hh.x) - hh.y) + x.y;
    return vec2<f32>(h, r / (2.0 * h));
}

// x / y to one final rounding: the quotient is corrected by the exact residual
// of q * y, so the result is the correctly rounded ratio.
fn df_div(x: vec2<f32>, y: vec2<f32>) -> f32 {
    let q = x.x / y.x;
    if (q == 0.0) {
        return 0.0;
    }
    let p = two_prod(q, y.x);
    let r = (((x.x - p.x) - p.y) + x.y) - q * y.y;
    return q + r / y.x;
}

// bridge_sim, assembled from the compensated parts:
//   |Re(conj(p) q) + i Im(conj(p) q)| / sqrt(|p|^2 |q|^2)
fn bridge_value(a: Acc) -> f32 {
    let pn = c_pair(a.bridge_pn);
    let qn = c_pair(a.bridge_qn);
    if (pn.x > 1.0e-30 && qn.x > 1.0e-30) {
        let num = c_abs_pair(a.bridge_re, a.bridge_im);
        let den = df_sqrt(df_mul(pn, qn));
        return clamp(df_div(num, den), 0.0, 1.0);
    }
    return 0.0;
}

// Reduction-tree step: merge two lane totals without dropping either
// compensation.
fn acc_add(a: Acc, b: Acc) -> Acc {
    return Acc(
        c_merge(a.dm_re, b.dm_re),
        c_merge(a.dm_im, b.dm_im),
        c_merge(a.padic_dot, b.padic_dot),
        c_merge(a.raw_re, b.raw_re),
        c_merge(a.raw_im, b.raw_im),
        c_merge(a.bridge_re, b.bridge_re),
        c_merge(a.bridge_im, b.bridge_im),
        c_merge(a.bridge_pn, b.bridge_pn),
        c_merge(a.bridge_qn, b.bridge_qn),
        c_merge(a.neg_re, b.neg_re),
        c_merge(a.neg_im, b.neg_im),
        c_merge(a.neg_padic_dot, b.neg_padic_dot),
        c_merge(a.gpcc, b.gpcc),
    );
}

// One element of the bridge section.
//
// The plain block forms the projected vector `p = g * t` in f32 and dots it with
// q. That rounds `p` before the dot, which is a ~7e-7 floor on the similarity no
// amount of compensated summation can remove. Here the projection is folded into
// the dot algebraically:
//
//   A = Re(conj(t) * q),  B = Im(conj(t) * q)
//   Re(conj(p) * q) = g.x * A + g.y * B
//   Im(conj(p) * q) = g.x * B - g.y * A
//   |p|^2 = (g.x^2 + g.y^2) * (t.x^2 + t.y^2)
//
// and every product is exact (two_prod) with the low parts carried in, so the
// only rounding left is the final f32 report.
fn bridge_add(a: Acc, g: vec2<f32>, t: vec2<f32>, q: vec2<f32>) -> Acc {
    var r = a;

    let ab = df_add2(two_prod(t.x, q.x), two_prod(t.y, q.y));
    let bb = df_add2(two_prod(t.x, q.y), -two_prod(t.y, q.x));

    // g.x * A + g.y * B, each product split into (high, low).
    let ga = two_prod(ab.x, g.x);
    let gb = two_prod(bb.x, g.y);
    let gba = two_prod(bb.x, g.x);
    let gab = two_prod(ab.x, g.y);

    r.bridge_re = c_add(c_add(r.bridge_re, ga.x), ga.y + ab.y * g.x);
    r.bridge_re = c_add(c_add(r.bridge_re, gb.x), gb.y + bb.y * g.y);
    r.bridge_im = c_add(c_add(r.bridge_im, gba.x), gba.y + bb.y * g.x);
    r.bridge_im = c_add(c_add(r.bridge_im, -gab.x), -(gab.y + ab.y * g.y));

    // |g|^2 and |t|^2 and |q|^2 as double-float pairs.
    let gn = df_add2(two_prod(g.x, g.x), two_prod(g.y, g.y));
    let tn = df_add2(two_prod(t.x, t.x), two_prod(t.y, t.y));
    let qn = df_add2(two_prod(q.x, q.x), two_prod(q.y, q.y));

    // pn += |g|^2 * |t|^2 (double-float times double-float).
    let pp = two_prod(gn.x, tn.x);
    let plo = pp.y + gn.x * tn.y + gn.y * tn.x;
    r.bridge_pn = c_add(c_add(r.bridge_pn, pp.x), plo);
    r.bridge_qn = c_add(c_add(r.bridge_qn, qn.x), qn.y);

    return r;
}
