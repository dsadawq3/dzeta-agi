// Compensated accumulator for `keys.wgsl` (injected at `//@@ACC@@`), selected by
// `GpuKeys::set_precise(true)`.
//
// Same Neumaier + Dekker scheme as the scorer (`scorer_acc_precise.wgsl`): the
// per-lane sum is a (s, c) pair, every product keeps its exact residual via
// two_prod with the mask split (WGSL `fma` is not fused on this driver, so an
// fma-based two_prod would collapse), and the 64-lane tree merges the
// compensations. For this scalar that matters twice: the scan feeds the GPCC
// similarities the sampler uses, and its value is `max(0, .)`, so a sum that
// should be a small positive number can be reported as a clamped zero.

struct C {
    s: f32,
    c: f32,
};

alias Acc = C;

// 8 B per thread, 2048 B per workgroup.
var<workgroup> red: array<Acc, 256>;

fn c_zero() -> C {
    return C(0.0, 0.0);
}

// Branchless Neumaier step (see `scorer_acc_precise.wgsl`: a per-lane `if`
// diverges inside a wave).
fn c_add(a: C, x: f32) -> C {
    let t = a.s + x;
    let big = abs(a.s) >= abs(x);
    let hi = select(x, a.s, big);
    let lo = select(a.s, x, big);
    return C(t, a.c + ((hi - t) + lo));
}

fn c_merge(a: C, b: C) -> C {
    return c_add(c_add(a, b.s), b.c);
}

fn split_bits(a: f32) -> vec2<f32> {
    let hi = bitcast<f32>(bitcast<u32>(a) & 0xfffff000u);
    return vec2<f32>(hi, a - hi);
}

fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let sa = split_bits(a);
    let sb = split_bits(b);
    let e = ((sa.x * sb.x - p) + sa.x * sb.y + sa.y * sb.x) + sa.y * sb.y;
    return vec2<f32>(p, e);
}

fn acc_zero() -> Acc {
    return c_zero();
}

// a += u1 * v1 + u2 * v2, both products exact and added separately.
fn acc_dot2(a: Acc, u1: f32, v1: f32, u2: f32, v2: f32) -> Acc {
    let p = two_prod(u1, v1);
    let q = two_prod(u2, v2);
    return c_add(c_add(c_add(c_add(a, p.x), p.y), q.x), q.y);
}

fn acc_add(a: Acc, b: Acc) -> Acc {
    return c_merge(a, b);
}

fn acc_value(a: Acc) -> f32 {
    return a.s + a.c;
}
