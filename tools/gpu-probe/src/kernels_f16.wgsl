// f16 variants of the scoring kernels, kept in their own module because `enable f16`
// is a module-wide directive: a device without Features::SHADER_F16 cannot compile a
// single entry point of this file, and it must not take probes 2-4 down with it.
//
// Storage is f16 (half the bytes per key vector), accumulation stays f32. So this
// isolates "does halving key traffic help" and does not silently claim packed-math
// throughput that GCN4 may or may not deliver through this compiler stack.

enable f16;

struct ScoreParams {
    n_cand: u32,
    dim: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> keys16: array<vec2<f16>>;
@group(0) @binding(1) var<storage, read> state16: array<vec2<f16>>;
@group(0) @binding(2) var<storage, read_write> score_out16: array<f32>;
@group(0) @binding(3) var<uniform> sp16: ScoreParams;

var<workgroup> h_red: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn score_f16_c1(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let c = wid.x;
    if (c >= sp16.n_cand) { return; }
    let t = lid.x;
    let base = c * sp16.dim;

    var acc = vec2<f32>(0.0, 0.0);
    for (var j = t; j < sp16.dim; j = j + 256u) {
        let s = vec2<f32>(state16[j]);
        let k = vec2<f32>(keys16[base + j]);
        acc.x = acc.x + (s.x * k.x + s.y * k.y);
        acc.y = acc.y + (s.x * k.y - s.y * k.x);
    }

    h_red[t] = acc;
    workgroupBarrier();
    var step = 128u;
    for (var i = 0u; i < 8u; i = i + 1u) {
        if (t < step) { h_red[t] = h_red[t] + h_red[t + step]; }
        workgroupBarrier();
        step = step >> 1u;
    }
    if (t == 0u) {
        let d = h_red[0];
        score_out16[c] = sqrt(d.x * d.x + d.y * d.y);
    }
}

struct BatchParams {
    n_cand: u32,
    dim: u32,
    n_state: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<storage, read> hb_keys: array<vec2<f16>>;
@group(0) @binding(1) var<storage, read> hb_states: array<vec2<f16>>;
@group(0) @binding(2) var<storage, read_write> hb_out: array<f32>;
@group(0) @binding(3) var<uniform> hbp: BatchParams;

var<workgroup> hb_red: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn batch32_f16(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let c = wid.x;
    if (c >= hbp.n_cand) { return; }
    let t = lid.x;
    let base = c * hbp.dim;

    var acc: array<vec2<f32>, 32>;
    for (var s = 0u; s < 32u; s = s + 1u) { acc[s] = vec2<f32>(0.0, 0.0); }

    for (var j = t; j < hbp.dim; j = j + 256u) {
        let k = vec2<f32>(hb_keys[base + j]);
        for (var s = 0u; s < 32u; s = s + 1u) {
            let st = vec2<f32>(hb_states[s * hbp.dim + j]);
            acc[s].x = acc[s].x + (st.x * k.x + st.y * k.y);
            acc[s].y = acc[s].y + (st.x * k.y - st.y * k.x);
        }
    }

    for (var s = 0u; s < 32u; s = s + 1u) {
        hb_red[t] = acc[s];
        workgroupBarrier();
        var step = 128u;
        for (var i = 0u; i < 8u; i = i + 1u) {
            if (t < step) { hb_red[t] = hb_red[t] + hb_red[t + step]; }
            workgroupBarrier();
            step = step >> 1u;
        }
        if (t == 0u) {
            let d = hb_red[0];
            hb_out[c * hbp.n_state + s] = sqrt(d.x * d.x + d.y * d.y);
        }
    }
}
