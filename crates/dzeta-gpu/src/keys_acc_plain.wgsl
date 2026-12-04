// Plain f32 accumulator for `keys.wgsl` (injected at `//@@ACC@@`): the scan as
// this crate shipped it, unchanged.

alias Acc = f32;

// One f32 per thread: four 64-slot segments, 1024 B per workgroup.
var<workgroup> red: array<Acc, 256>;

fn acc_zero() -> Acc {
    return 0.0;
}

// a += u1 * v1 + u2 * v2 with the pair summed first, exactly as before.
fn acc_dot2(a: Acc, u1: f32, v1: f32, u2: f32, v2: f32) -> Acc {
    return a + (u1 * v1 + u2 * v2);
}

fn acc_add(a: Acc, b: Acc) -> Acc {
    return a + b;
}

fn acc_value(a: Acc) -> f32 {
    return a;
}
