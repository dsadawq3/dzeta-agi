// Plain f32 accumulator block for `scorer.wgsl` (injected at `//@@ACC@@`).
//
// This is the arithmetic the crate shipped with: one f32 per scalar, every
// product written out, every add in the order the source spells it. It stays
// bit-identical to the kernel measured in docs/gpu-core.md, which is why the
// compensated variant is a separate block instead of a runtime branch.

// One accumulator per scalar (complex ones keep their two components separate
// so |.| is applied after the reduction, not per element).
struct Acc {
    dm_re: f32,         // 1. conj(routed_fp) * keys
    dm_im: f32,
    padic_dot: f32,     // 2. routed_padic * padic
    raw_re: f32,        // 3. conj(counter_fp) * keys
    raw_im: f32,
    bridge_re: f32,     // 4. conj(projected) * query
    bridge_im: f32,
    bridge_pn: f32,     //    sum |projected|^2
    bridge_qn: f32,     //    sum |query|^2
    neg_re: f32,        // 5. conj(routed_fp) * neg_key
    neg_im: f32,
    neg_padic_dot: f32, // 6. routed_padic * neg_padic
    gpcc: f32,          // 7. Re(conj(keys) * gpcc_state)
};

// 13 f32 = 52 B per slot, 13312 B per workgroup of 256: four 64-slot segments.
var<workgroup> red: array<Acc, 256>;

fn acc_zero() -> Acc {
    return Acc(
        0.0, 0.0,
        0.0,
        0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0,
        0.0,
        0.0,
    );
}

// a += u * v
fn acc_mul(a: f32, u: f32, v: f32) -> f32 {
    return a + u * v;
}

// a += u1 * v1 + u2 * v2, the pair summed before it joins the accumulator.
fn acc_mul2(a: f32, u1: f32, v1: f32, u2: f32, v2: f32) -> f32 {
    return a + (u1 * v1 + u2 * v2);
}

// Scalar accumulator to the value the caller reports.
fn acc_value(a: f32) -> f32 {
    return a;
}

// |(x, y)| of a complex accumulator.
fn acc_abs(x: f32, y: f32) -> f32 {
    return sqrt(x * x + y * y);
}

// Reduction-tree step: both sides are finished lane totals.
fn acc_add(a: Acc, b: Acc) -> Acc {
    return Acc(
        a.dm_re + b.dm_re,
        a.dm_im + b.dm_im,
        a.padic_dot + b.padic_dot,
        a.raw_re + b.raw_re,
        a.raw_im + b.raw_im,
        a.bridge_re + b.bridge_re,
        a.bridge_im + b.bridge_im,
        a.bridge_pn + b.bridge_pn,
        a.bridge_qn + b.bridge_qn,
        a.neg_re + b.neg_re,
        a.neg_im + b.neg_im,
        a.neg_padic_dot + b.neg_padic_dot,
        a.gpcc + b.gpcc,
    );
}

// Scalar updates of one element: the projected bridge vector and its two norms.
fn bridge_add(a: Acc, g: vec2<f32>, t: vec2<f32>, q: vec2<f32>) -> Acc {
    let pr = g.x * t.x - g.y * t.y;
    let pi = g.x * t.y + g.y * t.x;
    var r = a;
    r.bridge_re = r.bridge_re + (pr * q.x + pi * q.y);
    r.bridge_im = r.bridge_im + (pr * q.y - pi * q.x);
    r.bridge_pn = r.bridge_pn + (pr * pr + pi * pi);
    r.bridge_qn = r.bridge_qn + (q.x * q.x + q.y * q.y);
    return r;
}

// bridge_sim from the finished candidate: the same expression the kernel always
// used, unchanged.
fn bridge_value(a: Acc) -> f32 {
    let pn = a.bridge_pn;
    let qn = a.bridge_qn;
    var v = 0.0;
    if (pn > 1.0e-30 && qn > 1.0e-30) {
        let mag = sqrt(a.bridge_re * a.bridge_re + a.bridge_im * a.bridge_im);
        v = clamp(mag / sqrt(pn * qn), 0.0, 1.0);
    }
    return v;
}
