// GP key accumulation for the GPCC state update:
//
//   out[j] = sum_i weight[i] * keys[i][j]        (complex: re and im separately)
//
// Parallelism is over `j`, never over `i`: one thread owns one complex output
// element and reduces over all active candidates itself. There is no cross-thread
// reduction, no workgroup memory and no atomics anywhere in this kernel, so the
// result is bit-reproducible and independent of workgroup size and grid size.
// (Workgroup memory is where this driver's bug lives, so not touching it at all
// is also the safest option here.)
//
// The host compacts the weight vector into `table`, a list of (candidate index,
// weight bits) pairs, and passes only that list. A zero weight is therefore never
// read from the key buffer: the pass costs `n_active` rows, not `count` rows.
//
// Memory pattern: thread `t` of workgroup `w` reads `keys[i * dim + j]` for every
// i. A warp reads 32 consecutive `vec2<f32>` = 256 B per row, so each row is
// streamed with full transactions and each key element is touched exactly once.
//
// Why the loop is unrolled 16 ways: the determinism rule fixes the number of
// independent streams at `dim` (one per output element), so the only way to keep
// enough bytes in flight is to have several rows in flight per stream. Bytes in
// flight = dim * 8 * UNROLL = 16 KB * 16 = 256 KB here, above the ~110 KB this
// card needs to cover its latency. At UNROLL = 4 the same kernel measured
// 80 GB/s; the unroll is the whole difference. Sixteen accumulators cost 32 VGPRs.

struct Params {
    dim: u32,         // complex elements per candidate vector
    n_active: u32,    // entries in `table`
    grid: u32,        // workgroups in this dispatch
    grid_offset: u32, // complex index of the first element of this dispatch
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
};

@group(0) @binding(0) var<storage, read> keys: array<vec2<f32>>;
// (candidate index, weight bits) pairs: table[2 * k] and table[2 * k + 1].
@group(0) @binding(1) var<storage, read> table: array<u32>;
// The complex accumulator, one vec2 per element.
@group(0) @binding(2) var<storage, read_write> acc_out: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(64)
fn accumulate_keys(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let j = p.grid_offset + wid.x * 64u + lid.x;
    // No barriers in this kernel, so an out-of-range lane may leave immediately.
    if (j >= p.dim) {
        return;
    }

    var a0 = vec2<f32>(0.0, 0.0);
    var a1 = vec2<f32>(0.0, 0.0);
    var a2 = vec2<f32>(0.0, 0.0);
    var a3 = vec2<f32>(0.0, 0.0);
    var a4 = vec2<f32>(0.0, 0.0);
    var a5 = vec2<f32>(0.0, 0.0);
    var a6 = vec2<f32>(0.0, 0.0);
    var a7 = vec2<f32>(0.0, 0.0);
    var a8 = vec2<f32>(0.0, 0.0);
    var a9 = vec2<f32>(0.0, 0.0);
    var a10 = vec2<f32>(0.0, 0.0);
    var a11 = vec2<f32>(0.0, 0.0);
    var a12 = vec2<f32>(0.0, 0.0);
    var a13 = vec2<f32>(0.0, 0.0);
    var a14 = vec2<f32>(0.0, 0.0);
    var a15 = vec2<f32>(0.0, 0.0);

    var i: u32 = 0u;
    loop {
        if (i + 16u > p.n_active) {
            break;
        }
        a0 = a0 + keys[table[2u * (i + 0u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 0u) + 1u]);
        a1 = a1 + keys[table[2u * (i + 1u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 1u) + 1u]);
        a2 = a2 + keys[table[2u * (i + 2u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 2u) + 1u]);
        a3 = a3 + keys[table[2u * (i + 3u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 3u) + 1u]);
        a4 = a4 + keys[table[2u * (i + 4u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 4u) + 1u]);
        a5 = a5 + keys[table[2u * (i + 5u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 5u) + 1u]);
        a6 = a6 + keys[table[2u * (i + 6u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 6u) + 1u]);
        a7 = a7 + keys[table[2u * (i + 7u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 7u) + 1u]);
        a8 = a8 + keys[table[2u * (i + 8u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 8u) + 1u]);
        a9 = a9 + keys[table[2u * (i + 9u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 9u) + 1u]);
        a10 = a10 + keys[table[2u * (i + 10u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 10u) + 1u]);
        a11 = a11 + keys[table[2u * (i + 11u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 11u) + 1u]);
        a12 = a12 + keys[table[2u * (i + 12u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 12u) + 1u]);
        a13 = a13 + keys[table[2u * (i + 13u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 13u) + 1u]);
        a14 = a14 + keys[table[2u * (i + 14u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 14u) + 1u]);
        a15 = a15 + keys[table[2u * (i + 15u)] * p.dim + j] * bitcast<f32>(table[2u * (i + 15u) + 1u]);
        i = i + 16u;
    }
    // Tail: the last `n_active % 16` entries, in a fixed order.
    for (var k: u32 = i; k < p.n_active; k = k + 1u) {
        let e = 2u * k;
        a0 = a0 + keys[table[e] * p.dim + j] * bitcast<f32>(table[e + 1u]);
    }

    // Fixed combination order, so the sum is reproducible bit for bit.
    let s0 = (a0 + a1) + (a2 + a3);
    let s1 = (a4 + a5) + (a6 + a7);
    let s2 = (a8 + a9) + (a10 + a11);
    let s3 = (a12 + a13) + (a14 + a15);
    acc_out[j] = (s0 + s1) + (s2 + s3);
}
