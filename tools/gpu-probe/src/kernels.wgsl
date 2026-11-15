// DZETA GPU probe kernels. f32 only; the f16 variants live in kernels_f16.wgsl
// because WGSL has no conditional `enable` directive.

// ---------------------------------------------------------------------------
// Probe 2: raw storage bandwidth.
//
// The raw buffer is bound as vec4<u32> (16 B per access). `fill_pattern` writes a
// deterministic pattern, `sum_readonly` reads every word exactly once and reduces
// per workgroup. Sums are plain u32 additions, i.e. modulo 2^32: addition is
// associative modulo 2^32, so the reference checksum on the CPU matches bit for
// bit no matter how the tree reduction is ordered.
// ---------------------------------------------------------------------------

struct RawParams {
    count: u32,   // number of vec4<u32> in this chunk
    seed: u32,
    base_lo: u32, // global vec4 index of chunk element 0 (low 32 bits)
    base_hi: u32, // high 32 bits; 0 for buffers below 64 GiB
    grid: u32,    // workgroups in this dispatch, passed explicitly
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<storage, read_write> raw_buf: array<vec4<u32>>;
@group(0) @binding(1) var<uniform> raw_p: RawParams;
@group(0) @binding(2) var<storage, read_write> raw_sink: array<vec4<u32>>;

var<workgroup> raw_red: array<vec4<u32>, 256>;

@compute @workgroup_size(256)
fn fill_pattern(@builtin(global_invocation_id) gid: vec3<u32>) {
    let stride = raw_p.grid * 256u;
    var i = gid.x;
    loop {
        if (i >= raw_p.count) { break; }
        let g = i + raw_p.base_lo;
        raw_buf[i] = vec4<u32>(g, g ^ raw_p.seed, g + 1u, 0x9e3779b9u);
        i = i + stride;
    }
}

@compute @workgroup_size(256)
fn sum_readonly(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = lid.x;
    let stride = raw_p.grid * 256u;
    var acc = vec4<u32>(0u, 0u, 0u, 0u);
    var i = wid.x * 256u + t;
    loop {
        if (i >= raw_p.count) { break; }
        acc = acc + raw_buf[i];
        i = i + stride;
    }
    raw_red[t] = acc;
    workgroupBarrier();

    var step = 128u;
    for (var k = 0u; k < 8u; k = k + 1u) {
        if (t < step) { raw_red[t] = raw_red[t] + raw_red[t + step]; }
        workgroupBarrier();
        step = step >> 1u;
    }
    if (t == 0u) { raw_sink[wid.x] = raw_red[0]; }
}

// ---------------------------------------------------------------------------
// Probe 3: the DZETA scoring shape.
//
//   dot(c) = sum_j conj(state[j]) * key[c][j]
//   out(c) = |dot(c)|
//
// key[c][j] = vec2(re, im), state[j] = vec2(re, im).
// conj(s)*k = (sr*kr + si*ki) + i*(sr*ki - si*kr)  -- 4 FMAs per element.
//
// Two layouts, both with a deterministic tree reduction in workgroup memory:
//   score_c1 : 1 candidate per workgroup, 256 threads, 8 elements each.
//   score_c4 : 4 candidates per workgroup, 64 threads per candidate, 32 elements each.
// ---------------------------------------------------------------------------

struct ScoreParams {
    n_cand: u32,
    dim: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> keys: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> state: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> score_out: array<f32>;
@group(0) @binding(3) var<uniform> sp: ScoreParams;

var<workgroup> s_red: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn score_c1(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let c = wid.x;
    if (c >= sp.n_cand) { return; } // whole workgroup leaves together: c is wg-uniform
    let t = lid.x;
    let base = c * sp.dim;

    var acc = vec2<f32>(0.0, 0.0);
    for (var j = t; j < sp.dim; j = j + 256u) {
        let s = state[j];
        let k = keys[base + j];
        acc.x = acc.x + (s.x * k.x + s.y * k.y);
        acc.y = acc.y + (s.x * k.y - s.y * k.x);
    }

    s_red[t] = acc;
    workgroupBarrier();
    var step = 128u;
    for (var i = 0u; i < 8u; i = i + 1u) {
        if (t < step) { s_red[t] = s_red[t] + s_red[t + step]; }
        workgroupBarrier();
        step = step >> 1u;
    }
    if (t == 0u) {
        let d = s_red[0];
        score_out[c] = sqrt(d.x * d.x + d.y * d.y);
    }
}

@compute @workgroup_size(256)
fn score_c4(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 64u;   // candidate slot inside the workgroup
    let t = lid.x % 64u;   // lane inside that slot
    let c = wid.x * 4u + g;

    var acc = vec2<f32>(0.0, 0.0);
    if (c < sp.n_cand) {
        let base = c * sp.dim;
        for (var j = t; j < sp.dim; j = j + 64u) {
            let s = state[j];
            let k = keys[base + j];
            acc.x = acc.x + (s.x * k.x + s.y * k.y);
            acc.y = acc.y + (s.x * k.y - s.y * k.x);
        }
    }

    s_red[lid.x] = acc;
    workgroupBarrier();
    var step = 32u;
    for (var i = 0u; i < 6u; i = i + 1u) {
        if (t < step) { s_red[lid.x] = s_red[lid.x] + s_red[lid.x + step]; }
        workgroupBarrier();
        step = step >> 1u;
    }
    if (t == 0u && c < sp.n_cand) {
        let d = s_red[lid.x];
        score_out[c] = sqrt(d.x * d.x + d.y * d.y);
    }
}

// 8 candidates per workgroup: 32 threads (one warp) per candidate, 64 elements each.
// One warp owns one candidate, so every load in the loop is a full 256 B warp
// transaction and a warp can keep far more loads in flight than the c1 layout.
@compute @workgroup_size(256)
fn score_c8(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 32u;
    let t = lid.x % 32u;
    let c = wid.x * 8u + g;

    var acc = vec2<f32>(0.0, 0.0);
    if (c < sp.n_cand) {
        let base = c * sp.dim;
        for (var j = t; j < sp.dim; j = j + 32u) {
            let s = state[j];
            let k = keys[base + j];
            acc.x = acc.x + (s.x * k.x + s.y * k.y);
            acc.y = acc.y + (s.x * k.y - s.y * k.x);
        }
    }

    s_red[lid.x] = acc;
    workgroupBarrier();
    var step = 16u;
    for (var i = 0u; i < 5u; i = i + 1u) {
        if (t < step) { s_red[lid.x] = s_red[lid.x] + s_red[lid.x + step]; }
        workgroupBarrier();
        step = step >> 1u;
    }
    if (t == 0u && c < sp.n_cand) {
        let d = s_red[lid.x];
        score_out[c] = sqrt(d.x * d.x + d.y * d.y);
    }
}

// ---------------------------------------------------------------------------
// Probe 4: batch of 32 states, candidate-major.
//
// One candidate per workgroup. Each thread reads its key elements once and reuses
// them against all 32 states, so key traffic stays 70.5 MB per 32-token pass while
// the 32 state vectors (512 KB) stay hot in L2. 32 complex accumulators = 64 VGPRs.
// ---------------------------------------------------------------------------

struct BatchParams {
    n_cand: u32,
    dim: u32,
    n_state: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<storage, read> b_keys: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> b_states: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> b_out: array<f32>;
@group(0) @binding(3) var<uniform> bp: BatchParams;

var<workgroup> b_red: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn batch32(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let c = wid.x;
    if (c >= bp.n_cand) { return; }
    let t = lid.x;
    let base = c * bp.dim;

    var acc: array<vec2<f32>, 32>;
    for (var s = 0u; s < 32u; s = s + 1u) { acc[s] = vec2<f32>(0.0, 0.0); }

    for (var j = t; j < bp.dim; j = j + 256u) {
        let k = b_keys[base + j];
        for (var s = 0u; s < 32u; s = s + 1u) {
            let st = b_states[s * bp.dim + j];
            acc[s].x = acc[s].x + (st.x * k.x + st.y * k.y);
            acc[s].y = acc[s].y + (st.x * k.y - st.y * k.x);
        }
    }

    // 32 sequential reductions through the same 2 KB of workgroup memory. Cheap
    // next to the ALU work and it keeps LDS pressure at one workgroup slot.
    for (var s = 0u; s < 32u; s = s + 1u) {
        b_red[t] = acc[s];
        workgroupBarrier();
        var step = 128u;
        for (var i = 0u; i < 8u; i = i + 1u) {
            if (t < step) { b_red[t] = b_red[t] + b_red[t + step]; }
            workgroupBarrier();
            step = step >> 1u;
        }
        if (t == 0u) {
            let d = b_red[0];
            b_out[c * bp.n_state + s] = sqrt(d.x * d.x + d.y * d.y);
        }
    }
}

// Same batch shape, 4 candidates per workgroup (64 threads each). State traffic
// from L2 drops 4x because four candidates share every state read.
@group(0) @binding(0) var<storage, read> b4_keys: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> b4_states: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> b4_out: array<f32>;
@group(0) @binding(3) var<uniform> b4p: BatchParams;

var<workgroup> b4_red: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn batch32_c4(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 64u;
    let t = lid.x % 64u;
    let c = wid.x * 4u + g;

    var acc: array<vec2<f32>, 32>;
    for (var s = 0u; s < 32u; s = s + 1u) { acc[s] = vec2<f32>(0.0, 0.0); }

    if (c < b4p.n_cand) {
        let base = c * b4p.dim;
        for (var j = t; j < b4p.dim; j = j + 64u) {
            let k = b4_keys[base + j];
            for (var s = 0u; s < 32u; s = s + 1u) {
                let st = b4_states[s * b4p.dim + j];
                acc[s].x = acc[s].x + (st.x * k.x + st.y * k.y);
                acc[s].y = acc[s].y + (st.x * k.y - st.y * k.x);
            }
        }
    }

    for (var s = 0u; s < 32u; s = s + 1u) {
        b4_red[lid.x] = acc[s];
        workgroupBarrier();
        var step = 32u;
        for (var i = 0u; i < 6u; i = i + 1u) {
            if (t < step) { b4_red[lid.x] = b4_red[lid.x] + b4_red[lid.x + step]; }
            workgroupBarrier();
            step = step >> 1u;
        }
        if (t == 0u && c < b4p.n_cand) {
            let d = b4_red[lid.x];
            b4_out[c * b4p.n_state + s] = sqrt(d.x * d.x + d.y * d.y);
        }
    }
}

// Same batch shape, but the 32 states are processed in 4 chunks of 8 so only 8
// complex accumulators (16 VGPRs) are live instead of 32 (64 VGPRs). Costs 4x the
// key traffic; buys back register pressure if the wide version spills to scratch.
@group(0) @binding(0) var<storage, read> s8_keys: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> s8_states: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> s8_out: array<f32>;
@group(0) @binding(3) var<uniform> s8p: BatchParams;

var<workgroup> s8_red: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn batch32_s8(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let c = wid.x;
    if (c >= s8p.n_cand) { return; }
    let t = lid.x;
    let base = c * s8p.dim;

    for (var chunk = 0u; chunk < 4u; chunk = chunk + 1u) {
        var acc: array<vec2<f32>, 8>;
        for (var s = 0u; s < 8u; s = s + 1u) { acc[s] = vec2<f32>(0.0, 0.0); }

        for (var j = t; j < s8p.dim; j = j + 256u) {
            let k = s8_keys[base + j];
            for (var s = 0u; s < 8u; s = s + 1u) {
                let st = s8_states[(chunk * 8u + s) * s8p.dim + j];
                acc[s].x = acc[s].x + (st.x * k.x + st.y * k.y);
                acc[s].y = acc[s].y + (st.x * k.y - st.y * k.x);
            }
        }

        for (var s = 0u; s < 8u; s = s + 1u) {
            s8_red[t] = acc[s];
            workgroupBarrier();
            var step = 128u;
            for (var i = 0u; i < 8u; i = i + 1u) {
                if (t < step) { s8_red[t] = s8_red[t] + s8_red[t + step]; }
                workgroupBarrier();
                step = step >> 1u;
            }
            if (t == 0u) {
                let d = s8_red[0];
                s8_out[c * s8p.n_state + chunk * 8u + s] = sqrt(d.x * d.x + d.y * d.y);
            }
        }
    }
}

// Best of both: 4 candidates per workgroup (states shared by 4 candidates, so L2
// state traffic /4) and only 8 live accumulators (no register spill).
@group(0) @binding(0) var<storage, read> s84_keys: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> s84_states: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> s84_out: array<f32>;
@group(0) @binding(3) var<uniform> s84p: BatchParams;

var<workgroup> s84_red: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn batch32_s8_c4(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let g = lid.x / 64u;
    let t = lid.x % 64u;
    let c = wid.x * 4u + g;

    for (var chunk = 0u; chunk < 4u; chunk = chunk + 1u) {
        var acc: array<vec2<f32>, 8>;
        for (var s = 0u; s < 8u; s = s + 1u) { acc[s] = vec2<f32>(0.0, 0.0); }

        if (c < s84p.n_cand) {
            let base = c * s84p.dim;
            for (var j = t; j < s84p.dim; j = j + 64u) {
                let k = s84_keys[base + j];
                for (var s = 0u; s < 8u; s = s + 1u) {
                    let st = s84_states[(chunk * 8u + s) * s84p.dim + j];
                    acc[s].x = acc[s].x + (st.x * k.x + st.y * k.y);
                    acc[s].y = acc[s].y + (st.x * k.y - st.y * k.x);
                }
            }
        }

        for (var s = 0u; s < 8u; s = s + 1u) {
            s84_red[lid.x] = acc[s];
            workgroupBarrier();
            var step = 32u;
            for (var i = 0u; i < 6u; i = i + 1u) {
                if (t < step) { s84_red[lid.x] = s84_red[lid.x] + s84_red[lid.x + step]; }
                workgroupBarrier();
                step = step >> 1u;
            }
            if (t == 0u && c < s84p.n_cand) {
                let d = s84_red[lid.x];
                s84_out[c * s84p.n_state + chunk * 8u + s] = sqrt(d.x * d.x + d.y * d.y);
            }
        }
    }
}
