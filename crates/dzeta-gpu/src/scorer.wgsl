// DZETA fused candidate scorer.
//
// Layout: 4 candidates per workgroup, 64 threads each (one warp owns one
// candidate), 256 threads total. Each thread sums dim / 64 elements, then a
// fixed-order tree reduction runs inside that candidate's 64-slot segment of
// workgroup memory. All seven scalars come out of the same loop, so the candidate
// tensors are streamed once per pass instead of once per scalar.
//
// The dispatch grid is passed in the uniform, never read from the
// `num_workgroups` builtin, and the host keeps it at or below 8192 workgroups
// (see tools/gpu-probe/README.md for the driver anomaly behind that rule).
//
// The six candidate tensors live in ONE packed buffer viewed twice: `vec2<f32>`
// for the complex sections, `f32` for the real ones. Section offsets come in
// through the uniform.
//
// This file is the body of TWO compiled variants, and it is the only copy of the
// loop. `//@@ACC@@` is replaced at pipeline build time with either
// `scorer_acc_plain.wgsl` (f32 accumulators, the original kernel) or
// `scorer_acc_precise.wgsl` (Neumaier-compensated accumulators with exact
// two-float products, `GpuScorer::set_precise(true)`). The body only touches the
// accumulators through `acc_*` helpers, so both variants run the same loads, the
// same loop order and the same reduction tree; they differ in the arithmetic of
// the accumulation only. Every product is still written out as `u * v` (never a
// dot builtin, never a fused multiply-add), so the rounding order is fixed and
// the plain variant is bit-identical to the kernel measured in docs/gpu-core.md.

struct Params {
    count: u32,        // candidates in the batch
    dim: u32,          // elements per candidate vector
    grid: u32,         // workgroups in this dispatch
    grid_offset: u32,  // global index of the first candidate of this dispatch
    c_neg_key: u32,    // vec2 offset of the negative-key section
    c_transition: u32, // vec2 offset of the transition section
    c_query: u32,      // vec2 offset of the query section
    f_padic: u32,      // f32 offset of the p-adic section
    f_neg_padic: u32,  // f32 offset of the negative p-adic section
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

// One packed candidate buffer, two views. `cand_c` starts at float offset 0, so
// its index 0 is the first complex element of candidate 0's keys.
@group(0) @binding(0) var<storage, read> cand_c: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> cand_r: array<f32>;
// Per-step vectors packed back to back:
//   routed_fp    [0 .. 2*dim)
//   counter_fp   [2*dim .. 4*dim)
//   gpcc_state   [4*dim .. 6*dim)
//   routed_padic [6*dim .. 7*dim)
@group(0) @binding(2) var<storage, read> step: array<f32>;
// Seven scalars per candidate, interleaved: out[c * 7 + k].
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

//@@ACC@@

@compute @workgroup_size(256)
fn score_candidates(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 64u; // candidate slot inside the workgroup
    let t = lid.x % 64u; // lane inside that slot
    let c = p.grid_offset + wid.x * 4u + g;
    let slot = g * 64u;

    let o_counter = 2u * p.dim;
    let o_gpcc = 4u * p.dim;
    let o_routed_padic = 6u * p.dim;
    let base = c * p.dim;

    var a = acc_zero();

    // Out-of-range slots cannot leave early: the barrier below is reached by the
    // whole workgroup. They simply contribute zeros.
    if (c < p.count) {
        for (var j: u32 = t; j < p.dim; j = j + 64u) {
            let routed = vec2<f32>(step[2u * j], step[2u * j + 1u]);
            let counter = vec2<f32>(step[o_counter + 2u * j], step[o_counter + 2u * j + 1u]);
            let gpcc = vec2<f32>(step[o_gpcc + 2u * j], step[o_gpcc + 2u * j + 1u]);
            let routed_padic = step[o_routed_padic + j];

            let k = cand_c[base + j];
            let nk = cand_c[p.c_neg_key + base + j];
            let tr = cand_c[p.c_transition + base + j];
            let q = cand_c[p.c_query + base + j];
            let pd = cand_r[p.f_padic + base + j];
            let npd = cand_r[p.f_neg_padic + base + j];

            // 1. conj(routed_fp[j]) * keys[c][j]
            a.dm_re = acc_mul2(a.dm_re, routed.x, k.x, routed.y, k.y);
            a.dm_im = acc_mul2(a.dm_im, routed.x, k.y, -routed.y, k.x);

            // 2. routed_padic[j] * padic[c][j]
            a.padic_dot = acc_mul(a.padic_dot, routed_padic, pd);

            // 3. conj(counter_fp[j]) * keys[c][j]
            a.raw_re = acc_mul2(a.raw_re, counter.x, k.x, counter.y, k.y);
            a.raw_im = acc_mul2(a.raw_im, counter.x, k.y, -counter.y, k.x);

            // 4. projected = gpcc_state[j] * transition[c][j], then
            //    conj(projected) * query[c][j] plus both squared norms.
            a = bridge_add(a, gpcc, tr, q);

            // 5. conj(routed_fp[j]) * neg_key[c][j]
            a.neg_re = acc_mul2(a.neg_re, routed.x, nk.x, routed.y, nk.y);
            a.neg_im = acc_mul2(a.neg_im, routed.x, nk.y, -routed.y, nk.x);

            // 6. routed_padic[j] * neg_padic[c][j]
            a.neg_padic_dot = acc_mul(a.neg_padic_dot, routed_padic, npd);

            // 7. Re(conj(keys[c][j]) * gpcc_state[j])
            a.gpcc = acc_mul2(a.gpcc, k.x, gpcc.x, k.y, gpcc.y);
        }
    }

    // Fixed-order tree reduction inside the 64-slot segment: 32 -> ... -> 1.
    red[lid.x] = a;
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
        let s = red[slot];
        let o = c * 7u;

        out[o + 0u] = acc_abs(s.dm_re, s.dm_im);
        out[o + 1u] = acc_value(s.padic_dot);
        out[o + 2u] = acc_abs(s.raw_re, s.raw_im);

        var bridge = 0.0;
        let pn = acc_value(s.bridge_pn);
        let qn = acc_value(s.bridge_qn);
        if (pn > 1.0e-30 && qn > 1.0e-30) {
            let mag = acc_abs(s.bridge_re, s.bridge_im);
            bridge = mag / sqrt(pn * qn);
            bridge = clamp(bridge, 0.0, 1.0);
        }
        out[o + 3u] = bridge;

        out[o + 4u] = acc_abs(s.neg_re, s.neg_im);
        out[o + 5u] = acc_value(s.neg_padic_dot);
        out[o + 6u] = max(0.0, acc_value(s.gpcc));
    }
}
