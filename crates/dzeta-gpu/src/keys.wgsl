// GP concept scan: one real dot product per oscillator.
//
//   sim[c] = max(0, Re(sum_j conj(keys[c][j]) * state[j]))
//          = max(0, sum_j keys[c][j].x * state[j].x + keys[c][j].y * state[j].y)
//
// The complex conjugate only flips the sign of the imaginary part, and the real
// part of the product does not use it, so the dot is two real multiply-adds per
// element. No imaginary accumulator is carried.
//
// Layout is the same one the probe measured as the fastest on Polaris and the
// only one that is exact on this driver: 4 candidates per workgroup, 64 threads
// (one wave) per candidate, 256 threads total. Each thread sums dim / 64
// elements, then a fixed-order tree reduction runs inside that candidate's
// 64-slot segment of workgroup memory. Widening the reduction past one wave
// returns wrong values on driver 30.0.15021 (see README).
//
// The dispatch grid arrives in the uniform, never from `num_workgroups`, and the
// host keeps it at or below 8192: 16384 workgroups of 256 threads was measured
// returning a wrong checksum on this driver.
//
// keys and state are separate buffers. The state is 16 KB and is read by every
// candidate of every pass, so it stays resident in L2 while the 70.5 MB key
// buffer streams past it.
//
// Like `scorer.wgsl`, this file is the body of two compiled variants: the
// accumulator marker line is replaced by `keys_acc_plain.wgsl` or
// `keys_acc_precise.wgsl` (`GpuKeys::set_precise`). The loop and the reduction
// are shared; only the accumulator type and its arithmetic differ.

struct Params {
    count: u32,       // candidates in the batch
    dim: u32,         // complex elements per candidate vector
    grid: u32,        // workgroups in this dispatch
    grid_offset: u32, // global index of the first candidate of this dispatch
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
};

@group(0) @binding(0) var<storage, read> keys: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> state: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

//@@ACC@@

@compute @workgroup_size(256)
fn scan_keys(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 64u; // candidate slot inside the workgroup
    let t = lid.x % 64u; // lane inside that slot
    let c = p.grid_offset + wid.x * 4u + g;
    let slot = g * 64u;

    var acc = acc_zero();

    // An out-of-range slot cannot leave early: the barriers below are reached by
    // the whole workgroup. It contributes zeros and writes nothing.
    if (c < p.count) {
        let base = c * p.dim;
        for (var j: u32 = t; j < p.dim; j = j + 64u) {
            let k = keys[base + j];
            let s = state[j];
            acc = acc_dot2(acc, k.x, s.x, k.y, s.y);
        }
    }

    // Fixed-order tree reduction inside the 64-slot segment: 32 -> ... -> 1.
    red[lid.x] = acc;
    workgroupBarrier();
    var span: u32 = 32u;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        if (t < span) {
            red[slot + t] = acc_add(red[slot + t], red[slot + t + span]);
        }
        workgroupBarrier();
        span = span >> 1u;
    }

    if (t == 0u && c < p.count) {
        out[c] = max(0.0, acc_value(red[slot]));
    }
}
