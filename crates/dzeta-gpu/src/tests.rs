//! Tests for the fused scorer.
//!
//! Every GPU assertion is gated on an adapter being present: if
//! [`GpuScorer::new`] fails (no Vulkan, no DX12), the test prints a warning and
//! returns instead of failing, so the suite stays green on machines without a
//! usable GPU. The shape validation test is not gated, because it exercises the
//! same validators directly.

use super::*;

// ---------------------------------------------------------------------------
// deterministic input generation
// ---------------------------------------------------------------------------

/// xorshift64: tiny, deterministic, no dependency.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }

    fn signed(&mut self) -> f64 {
        (self.next_u32() as f64 / u32::MAX as f64) * 2.0 - 1.0
    }
}

/// Appends `dim` complex values normalized to unit L2 norm as interleaved f32.
fn push_unit_complex(rng: &mut Rng, dim: usize, out: &mut Vec<f32>) {
    let start = out.len();
    let mut norm2 = 0.0f64;
    for _ in 0..dim {
        let re = rng.signed();
        let im = rng.signed();
        norm2 += re * re + im * im;
        out.push(re as f32);
        out.push(im as f32);
    }
    let scale = 1.0 / norm2.sqrt();
    for v in &mut out[start..] {
        *v = (*v as f64 * scale) as f32;
    }
}

/// Appends `dim` real values normalized to unit L2 norm.
fn push_unit_real(rng: &mut Rng, dim: usize, out: &mut Vec<f32>) {
    let start = out.len();
    let mut norm2 = 0.0f64;
    for _ in 0..dim {
        let v = rng.signed();
        norm2 += v * v;
        out.push(v as f32);
    }
    let scale = 1.0 / norm2.sqrt();
    for v in &mut out[start..] {
        *v = (*v as f64 * scale) as f32;
    }
}

struct Fixture {
    count: usize,
    dim: usize,
    keys: Vec<f32>,
    padic: Vec<f32>,
    neg_key: Vec<f32>,
    neg_padic: Vec<f32>,
    transition: Vec<f32>,
    query: Vec<f32>,
}

impl Fixture {
    fn new(count: usize, dim: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut f = Fixture {
            count,
            dim,
            keys: Vec::with_capacity(count * dim * 2),
            padic: Vec::with_capacity(count * dim),
            neg_key: Vec::with_capacity(count * dim * 2),
            neg_padic: Vec::with_capacity(count * dim),
            transition: Vec::with_capacity(count * dim * 2),
            query: Vec::with_capacity(count * dim * 2),
        };
        for _ in 0..count {
            push_unit_complex(&mut rng, dim, &mut f.keys);
            push_unit_real(&mut rng, dim, &mut f.padic);
            push_unit_complex(&mut rng, dim, &mut f.neg_key);
            push_unit_real(&mut rng, dim, &mut f.neg_padic);
            push_unit_complex(&mut rng, dim, &mut f.transition);
            push_unit_complex(&mut rng, dim, &mut f.query);
        }
        f
    }

    fn batch(&self) -> CandidateBatch<'_> {
        CandidateBatch {
            keys: &self.keys,
            padic: &self.padic,
            neg_key: &self.neg_key,
            neg_padic: &self.neg_padic,
            transition: &self.transition,
            query: &self.query,
        }
    }
}

struct StepFixture {
    routed_fp: Vec<f32>,
    counter_fp: Vec<f32>,
    gpcc_state: Vec<f32>,
    routed_padic: Vec<f32>,
}

impl StepFixture {
    fn new(dim: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut routed_fp = Vec::with_capacity(dim * 2);
        push_unit_complex(&mut rng, dim, &mut routed_fp);
        let mut counter_fp = Vec::with_capacity(dim * 2);
        push_unit_complex(&mut rng, dim, &mut counter_fp);
        let mut gpcc_state = Vec::with_capacity(dim * 2);
        push_unit_complex(&mut rng, dim, &mut gpcc_state);
        let mut routed_padic = Vec::with_capacity(dim);
        push_unit_real(&mut rng, dim, &mut routed_padic);
        StepFixture {
            routed_fp,
            counter_fp,
            gpcc_state,
            routed_padic,
        }
    }

    fn input(&self) -> StepInput<'_> {
        StepInput {
            routed_fp: &self.routed_fp,
            counter_fp: &self.counter_fp,
            gpcc_state: &self.gpcc_state,
            routed_padic: &self.routed_padic,
        }
    }
}

// ---------------------------------------------------------------------------
// f64 reference, straight from the formulas in the crate docs
// ---------------------------------------------------------------------------

fn reference(fx: &Fixture, st: &StepFixture, c: usize) -> [f64; 7] {
    let dim = fx.dim;
    let base_c = c * dim * 2;
    let base_r = c * dim;

    let (mut dm_re, mut dm_im) = (0.0f64, 0.0f64);
    let (mut raw_re, mut raw_im) = (0.0f64, 0.0f64);
    let (mut br_re, mut br_im) = (0.0f64, 0.0f64);
    let (mut br_pn, mut br_qn) = (0.0f64, 0.0f64);
    let (mut neg_re, mut neg_im) = (0.0f64, 0.0f64);
    let mut padic_dot = 0.0f64;
    let mut neg_padic_dot = 0.0f64;
    let mut gpcc = 0.0f64;

    for j in 0..dim {
        let rr = st.routed_fp[2 * j] as f64;
        let ri = st.routed_fp[2 * j + 1] as f64;
        let cr = st.counter_fp[2 * j] as f64;
        let ci = st.counter_fp[2 * j + 1] as f64;
        let gr = st.gpcc_state[2 * j] as f64;
        let gi = st.gpcc_state[2 * j + 1] as f64;
        let rp = st.routed_padic[j] as f64;

        let kr = fx.keys[base_c + 2 * j] as f64;
        let ki = fx.keys[base_c + 2 * j + 1] as f64;
        let nr = fx.neg_key[base_c + 2 * j] as f64;
        let ni = fx.neg_key[base_c + 2 * j + 1] as f64;
        let tr = fx.transition[base_c + 2 * j] as f64;
        let ti = fx.transition[base_c + 2 * j + 1] as f64;
        let qr = fx.query[base_c + 2 * j] as f64;
        let qi = fx.query[base_c + 2 * j + 1] as f64;

        dm_re += rr * kr + ri * ki;
        dm_im += rr * ki - ri * kr;

        padic_dot += rp * fx.padic[base_r + j] as f64;

        raw_re += cr * kr + ci * ki;
        raw_im += cr * ki - ci * kr;

        let pr = gr * tr - gi * ti;
        let pi = gr * ti + gi * tr;
        br_re += pr * qr + pi * qi;
        br_im += pr * qi - pi * qr;
        br_pn += pr * pr + pi * pi;
        br_qn += qr * qr + qi * qi;

        neg_re += rr * nr + ri * ni;
        neg_im += rr * ni - ri * nr;

        neg_padic_dot += rp * fx.neg_padic[base_r + j] as f64;

        gpcc += kr * gr + ki * gi;
    }

    let bridge = if br_pn <= BRIDGE_NORM_FLOOR as f64 || br_qn <= BRIDGE_NORM_FLOOR as f64 {
        0.0
    } else {
        ((br_re * br_re + br_im * br_im).sqrt() / (br_pn * br_qn).sqrt()).clamp(0.0, 1.0)
    };

    [
        (dm_re * dm_re + dm_im * dm_im).sqrt(),
        padic_dot,
        (raw_re * raw_re + raw_im * raw_im).sqrt(),
        bridge,
        (neg_re * neg_re + neg_im * neg_im).sqrt(),
        neg_padic_dot,
        gpcc.max(0.0),
    ]
}

fn reference_all(fx: &Fixture, st: &StepFixture) -> [Vec<f64>; 7] {
    let mut out: [Vec<f64>; 7] = std::array::from_fn(|_| Vec::with_capacity(fx.count));
    for c in 0..fx.count {
        let values = reference(fx, st, c);
        for (k, v) in values.iter().enumerate() {
            out[k].push(*v);
        }
    }
    out
}

/// Elementwise tolerance: relative 5e-5, with a 1e-6 absolute floor for values
/// that sit near zero.
///
/// Returns `(worst relative error for well-conditioned values, worst absolute
/// error)`. A relative bound is meaningless near zero, so the reported relative
/// number only covers values whose |reference| is at least 1e-3 (three orders of
/// magnitude above the 1e-6 absolute floor the assertions allow).
fn assert_matches(name: &str, got: &[f32], want: &[f64]) -> (f64, f64) {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let mut worst_rel = 0.0f64;
    let mut worst_abs = 0.0f64;
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let g = *g as f64;
        let diff = (g - *w).abs();
        let rel = diff / w.abs().max(1.0e-30);
        worst_abs = worst_abs.max(diff);
        if w.abs() >= 1.0e-3 && rel > worst_rel {
            worst_rel = rel;
        }
        assert!(
            rel <= 5.0e-5 || diff <= 1.0e-6,
            "{name}[{i}]: gpu={g:e} reference={w:e} rel={rel:e} abs={diff:e}"
        );
    }
    (worst_rel, worst_abs)
}

fn check_all_dots(tag: &str, dots: &StepDots, want: &[Vec<f64>; 7]) -> (f64, f64) {
    let mut worst_rel = 0.0f64;
    let mut worst_abs = 0.0f64;
    for (name, got, want) in [
        ("dm_abs", &dots.dm_abs, &want[0]),
        ("padic_dot", &dots.padic_dot, &want[1]),
        ("raw_fit", &dots.raw_fit, &want[2]),
        ("bridge_sim", &dots.bridge_sim, &want[3]),
        ("neg_dot", &dots.neg_dot, &want[4]),
        ("neg_padic_dot", &dots.neg_padic_dot, &want[5]),
        ("gpcc_sim", &dots.gpcc_sim, &want[6]),
    ] {
        let (rel, abs) = assert_matches(&format!("{tag} {name}"), got, want);
        worst_rel = worst_rel.max(rel);
        worst_abs = worst_abs.max(abs);
    }
    (worst_rel, worst_abs)
}

/// Builds a scorer or prints why the GPU assertions are skipped.
fn gpu_or_skip(count: usize, dim: usize) -> Option<GpuScorer> {
    match GpuScorer::new(count, dim) {
        Ok(scorer) => {
            println!("[gpu] {} | {}x{}", scorer.adapter_summary(), count, dim);
            Some(scorer)
        }
        Err(e) => {
            eprintln!("[gpu] skipped {count}x{dim}: {e}");
            None
        }
    }
}

// ---------------------------------------------------------------------------
// 1. shape validation
// ---------------------------------------------------------------------------

#[test]
fn shapes_are_validated() {
    // Validator level: no GPU required, this is the same code `upload`/`run` use.
    assert!(matches!(
        expect_len("keys", 15, 16),
        Err(GpuError::Shape {
            what: "keys",
            expected: 16,
            got: 15
        })
    ));
    assert!(expect_len("keys", 16, 16).is_ok());

    let count = 4usize;
    let dim = 8usize;
    let fx = Fixture::new(count, dim, 0x5eed_0001);
    let st = StepFixture::new(dim, 0x5eed_0002);

    // Through the public API, when there is a device to talk to.
    let Some(mut gpu) = gpu_or_skip(count, dim) else {
        return;
    };
    assert_eq!(gpu.count(), count);
    assert_eq!(gpu.dim(), dim);

    let short = &fx.keys[..fx.keys.len() - 2];
    let err = gpu
        .upload(&CandidateBatch {
            keys: short,
            ..fx.batch()
        })
        .expect_err("short keys must be rejected");
    match &err {
        GpuError::Shape {
            what,
            expected,
            got,
        } => {
            assert_eq!(*what, "keys");
            assert_eq!(*expected, count * dim * 2);
            assert_eq!(*got, count * dim * 2 - 2);
        }
        other => panic!("expected GpuError::Shape, got {other:?}"),
    }
    println!("[gpu] upload shape error: {err}");

    let long_padic = vec![0.0f32; count * dim + 1];
    let err = gpu
        .upload(&CandidateBatch {
            padic: &long_padic,
            ..fx.batch()
        })
        .expect_err("long padic must be rejected");
    assert!(matches!(err, GpuError::Shape { what: "padic", .. }), "{err:?}");

    // A valid upload still works after the rejected ones.
    gpu.upload(&fx.batch()).expect("valid upload");

    let bad_step = vec![0.0f32; dim * 2 + 4];
    let err = gpu
        .run(&StepInput {
            routed_fp: &bad_step,
            ..st.input()
        })
        .expect_err("long routed_fp must be rejected");
    assert!(
        matches!(err, GpuError::Shape { what: "routed_fp", .. }),
        "{err:?}"
    );

    let bad_padic = vec![0.0f32; dim - 1];
    let err = gpu
        .run(&StepInput {
            routed_padic: &bad_padic,
            ..st.input()
        })
        .expect_err("short routed_padic must be rejected");
    assert!(
        matches!(err, GpuError::Shape { what: "routed_padic", .. }),
        "{err:?}"
    );
}

// ---------------------------------------------------------------------------
// 2. accuracy against the f64 reference
// ---------------------------------------------------------------------------

#[test]
fn dots_match_cpu_reference() {
    let cases = [
        // (count, dim, label) - even dim, odd dim, the production x1 batch,
        // and one batch above the 8192 dispatch limit.
        (37usize, 64usize, "37x64"),
        (37, 63, "37x63 odd dim"),
        (300, 2048, "300x2048"),
        (33000, 64, "33000x64 two dispatches"),
    ];

    let mut worst = 0.0f64;
    let mut ran = 0usize;
    for (count, dim, label) in cases {
        let fx = Fixture::new(count, dim, 0xa5a5_0000 + count as u64 * 7 + dim as u64);
        let st = StepFixture::new(dim, 0xb6b6_0000 + count as u64 * 3 + dim as u64);
        let want = reference_all(&fx, &st);

        let Some(mut gpu) = gpu_or_skip(count, dim) else {
            continue;
        };
        let per_dispatch = MAX_GRID as usize * CANDIDATES_PER_WORKGROUP as usize;
        if count > per_dispatch {
            assert!(
                gpu.dispatch_count() > 1,
                "{label}: {count} candidates should need more than one dispatch"
            );
        }
        gpu.upload(&fx.batch()).expect("upload");
        let dots = gpu.run(&st.input()).expect("run");
        assert_eq!(dots.dm_abs.len(), count, "{label}: output length");

        let (case_rel, case_abs) = check_all_dots(label, &dots, &want);
        println!(
            "{label}: {count} candidates x {dim} elements, max rel {case_rel:.3e}, max abs {case_abs:.3e}, {} dispatch(es)",
            gpu.dispatch_count()
        );
        worst = worst.max(case_rel);
        ran += 1;
    }

    if ran == 0 {
        eprintln!("[gpu] no adapter available, accuracy test skipped");
        return;
    }
    // The elementwise assertions above already enforce the contract; this line
    // only reports what was measured. `worst` covers values with |ref| >= 1e-3.
    println!("[gpu] worst relative error across all cases (|ref| >= 1e-3): {worst:.3e}");
}

// ---------------------------------------------------------------------------
// 3. determinism
// ---------------------------------------------------------------------------

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn run_is_deterministic() {
    let (count, dim) = (37usize, 64usize);
    let fx = Fixture::new(count, dim, 0x1111_2222);
    let st = StepFixture::new(dim, 0x3333_4444);

    let Some(mut gpu) = gpu_or_skip(count, dim) else {
        return;
    };
    gpu.upload(&fx.batch()).expect("upload");

    let first = gpu.run(&st.input()).expect("first run");
    let second = gpu.run(&st.input()).expect("second run");

    assert_eq!(bits(&first.dm_abs), bits(&second.dm_abs));
    assert_eq!(bits(&first.padic_dot), bits(&second.padic_dot));
    assert_eq!(bits(&first.raw_fit), bits(&second.raw_fit));
    assert_eq!(bits(&first.bridge_sim), bits(&second.bridge_sim));
    assert_eq!(bits(&first.neg_dot), bits(&second.neg_dot));
    assert_eq!(bits(&first.neg_padic_dot), bits(&second.neg_padic_dot));
    assert_eq!(bits(&first.gpcc_sim), bits(&second.gpcc_sim));
    println!("[gpu] two runs of the same input are bit-identical");
}

// ---------------------------------------------------------------------------
// 4. buffer reuse across different step inputs
// ---------------------------------------------------------------------------

#[test]
fn upload_then_update_input() {
    let (count, dim) = (300usize, 2048usize);
    let fx = Fixture::new(count, dim, 0x7777_8888);
    let st_a = StepFixture::new(dim, 0x9999_aaaa);
    let st_b = StepFixture::new(dim, 0xbbbb_cccc);

    let Some(mut gpu) = gpu_or_skip(count, dim) else {
        return;
    };
    gpu.upload(&fx.batch()).expect("upload once");

    let want_a = reference_all(&fx, &st_a);
    let want_b = reference_all(&fx, &st_b);
    // Sanity: the two inputs really do produce different numbers.
    assert!(
        (want_a[0][0] - want_b[0][0]).abs() > 1.0e-9,
        "test inputs are not distinct"
    );

    let dots_a = gpu.run(&st_a.input()).expect("run a");
    let (worst_a, _abs_a) = check_all_dots("step-a", &dots_a, &want_a);

    // No re-upload: only the small per-step vectors change.
    let dots_b = gpu.run(&st_b.input()).expect("run b");
    let (worst_b, _abs_b) = check_all_dots("step-b", &dots_b, &want_b);

    // And back to the first input, to prove nothing is sticky.
    let dots_a2 = gpu.run(&st_a.input()).expect("run a again");
    let (worst_a2, _abs_a2) = check_all_dots("step-a-repeat", &dots_a2, &want_a);

    println!(
        "[gpu] one upload, three runs: worst rel {:.3e} / {:.3e} / {:.3e}",
        worst_a.max(worst_b),
        worst_b,
        worst_a2
    );
    assert_eq!(bits(&dots_a.dm_abs), bits(&dots_a2.dm_abs));
}

// ---------------------------------------------------------------------------
// 5. production shape: count = 4305, dim = 2048
// ---------------------------------------------------------------------------

#[test]
fn run_timing_4305x2048() {
    let (count, dim) = (4305usize, 2048usize);
    let fx = Fixture::new(count, dim, 0xdead_beef);
    let st = StepFixture::new(dim, 0xfeed_face);

    let Some(mut gpu) = gpu_or_skip(count, dim) else {
        return;
    };
    let t = std::time::Instant::now();
    gpu.upload(&fx.batch()).expect("upload");
    println!(
        "[gpu] upload of six tensors ({:.1} MiB) took {:.3} s",
        (count as f64 * dim as f64 * 40.0) / (1024.0 * 1024.0),
        t.elapsed().as_secs_f64()
    );

    // Correctness on EVERY candidate and EVERY scalar: coarse sampling is what
    // hides the driver's reduction bug, so this pass is exhaustive.
    let dots = gpu.run(&st.input()).expect("first run");
    let t_check = std::time::Instant::now();
    let want = reference_all(&fx, &st);
    let (worst_rel, worst_abs) = check_all_dots("4305x2048", &dots, &want);
    assert!(worst_rel <= 5.0e-5, "4305x2048 max relative error {worst_rel:e}");
    println!(
        "[gpu] full-array check: {count} candidates x 7 scalars against the f64 reference in {:.2} s
         [gpu]   max relative error (|ref| >= 1e-3): {worst_rel:.3e}, max absolute error: {worst_abs:.3e}",
        t_check.elapsed().as_secs_f64()
    );

    // Polaris ramps its clocks for a few hundred ms, so warm up on wall time.
    let warm = std::time::Instant::now();
    let mut warmups = 0u32;
    while warm.elapsed() < std::time::Duration::from_millis(300) {
        gpu.run(&st.input()).expect("warmup");
        warmups += 1;
    }

    const ITERS: u32 = 20;
    let start = std::time::Instant::now();
    for _ in 0..ITERS {
        std::hint::black_box(gpu.run(&st.input()).expect("timed run"));
    }
    let secs = start.elapsed().as_secs_f64();
    let ms = secs * 1000.0 / ITERS as f64;

    // Per candidate per pass: 4 complex tensors * 8 B + 2 real tensors * 4 B.
    let bytes = count as f64 * dim as f64 * 40.0;
    println!(
        "[gpu] run(): {ms:.3} ms for {count} candidates x {dim} ({warmups} warmup runs)\n\
         [gpu]   {:.1} GB/s of candidate traffic, {:.0} tokens/s if a token needs one consolidated pass,\n\
         [gpu]   {:.1} ns per candidate",
        bytes / (ms / 1000.0) / 1e9,
        1000.0 / ms,
        ms * 1e6 / count as f64
    );
    assert!(ms > 0.0);
}

// ---------------------------------------------------------------------------
// 6. the GP concept scan (src/keys.rs)
//     sim[c] = max(0, Re(sum_j conj(keys[c][j]) * state[j]))
// ---------------------------------------------------------------------------

/// `count` unit-norm complex key vectors, interleaved, `count * dim * 2` floats.
fn keys_fixture(count: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut keys = Vec::with_capacity(count * dim * 2);
    for _ in 0..count {
        push_unit_complex(&mut rng, dim, &mut keys);
    }
    keys
}

/// One unit-norm complex state vector, interleaved, `dim * 2` floats.
fn state_fixture(dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut state = Vec::with_capacity(dim * 2);
    push_unit_complex(&mut rng, dim, &mut state);
    state
}

/// f64 reference for the whole scan, straight from the formula.
///
/// `Re(conj(k) * s) = k.x * s.x + k.y * s.y`; the clamp is applied after the sum.
fn keys_reference(keys: &[f32], state: &[f32], count: usize, dim: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(count);
    for c in 0..count {
        let base = c * dim * 2;
        let mut acc = 0.0f64;
        for j in 0..dim {
            let kr = keys[base + 2 * j] as f64;
            let ki = keys[base + 2 * j + 1] as f64;
            let sr = state[2 * j] as f64;
            let si = state[2 * j + 1] as f64;
            acc += kr * sr + ki * si;
        }
        out.push(acc.max(0.0));
    }
    out
}

/// Builds a scan or prints why the GPU assertions are skipped.
fn gpukeys_or_skip(count: usize, dim: usize) -> Option<GpuKeys> {
    match GpuKeys::new(count, dim) {
        Ok(gpu) => {
            println!("[gpukeys] {} | {}x{}", gpu.adapter_summary(), count, dim);
            Some(gpu)
        }
        Err(e) => {
            eprintln!("[gpukeys] skipped {count}x{dim}: {e}");
            None
        }
    }
}

#[test]
fn gpukeys_matches_full_reference() {
    let cases = [
        // (count, dim, label): production-ish, and odd dim, where the last
        // reduction step has 63 idle lanes and lane 0 holds two elements.
        (777usize, 256usize, "777x256"),
        (37usize, 63usize, "37x63 odd dim"),
    ];

    let mut worst_rel = 0.0f64;
    let mut worst_abs = 0.0f64;
    let mut ran = 0usize;

    for (count, dim, label) in cases {
        let keys = keys_fixture(count, dim, 0xc0de_0000 + count as u64 * 11 + dim as u64);
        let state = state_fixture(dim, 0xd00d_0000 + count as u64 * 5 + dim as u64);
        let want = keys_reference(&keys, &state, count, dim);

        // Sanity: the fixture has to exercise both sides of the clamp.
        assert!(
            want.iter().any(|v| *v > 1.0e-3),
            "{label}: no positive similarity in the reference, the fixture is useless"
        );
        assert!(
            want.iter().any(|v| *v == 0.0),
            "{label}: no clamped value in the reference, the fixture is useless"
        );

        let Some(mut gpu) = gpukeys_or_skip(count, dim) else {
            continue;
        };
        assert_eq!(gpu.count(), count, "{label}: count()");
        assert_eq!(gpu.dim(), dim, "{label}: dim()");
        gpu.upload(&keys).expect("upload");
        let sim = gpu.run(&state).expect("run");
        assert_eq!(sim.len(), count, "{label}: output length");

        // Every value of every candidate, not a spot check: the driver's
        // reduction bug leaves thousands of plausible-looking wrong values.
        let (rel, abs) = assert_matches(label, &sim, &want);
        println!(
            "{label}: {count} oscillators x {dim} elements, max rel {rel:.3e}, max abs {abs:.3e}"
        );
        worst_rel = worst_rel.max(rel);
        worst_abs = worst_abs.max(abs);
        ran += 1;
    }

    if ran == 0 {
        eprintln!("[gpukeys] no adapter available, accuracy test skipped");
        return;
    }
    println!(
        "[gpukeys] worst relative error across all cases (|ref| >= 1e-3): {worst_rel:.3e}, \
         max absolute error: {worst_abs:.3e}"
    );
}

#[test]
fn gpukeys_is_deterministic() {
    let (count, dim) = (777usize, 256usize);
    let keys = keys_fixture(count, dim, 0x1234_5678);
    let state = state_fixture(dim, 0x8765_4321);

    let Some(mut gpu) = gpukeys_or_skip(count, dim) else {
        return;
    };
    gpu.upload(&keys).expect("upload");

    let first = gpu.run(&state).expect("first run");
    let second = gpu.run(&state).expect("second run");
    assert_eq!(bits(&first), bits(&second), "two identical runs differ");
    println!("[gpukeys] two runs of the same state are bit-identical");
}

#[test]
fn gpukeys_reuses_buffers() {
    let (count, dim) = (777usize, 256usize);
    let keys = keys_fixture(count, dim, 0x2468_ace0);
    let state_a = state_fixture(dim, 0x1357_9bdf);
    // A second state that is not a copy of the first.
    let mut state_b = state_fixture(dim, 0xfdb9_7531);
    for (j, v) in state_b.iter_mut().enumerate() {
        *v = if j % 2 == 0 { -*v } else { *v * 0.5 };
    }

    let want_a = keys_reference(&keys, &state_a, count, dim);
    let want_b = keys_reference(&keys, &state_b, count, dim);
    assert!(
        (want_a[0] - want_b[0]).abs() > 1.0e-9,
        "the two states are not distinct"
    );

    let Some(mut gpu) = gpukeys_or_skip(count, dim) else {
        return;
    };
    // One upload, the key buffer never moves again.
    gpu.upload(&keys).expect("upload once");

    let sim_a = gpu.run(&state_a).expect("run a");
    let (rel_a, _) = assert_matches("state-a", &sim_a, &want_a);

    let sim_b = gpu.run(&state_b).expect("run b");
    let (rel_b, _) = assert_matches("state-b", &sim_b, &want_b);

    // And back to the first state, to prove nothing is sticky.
    let sim_a2 = gpu.run(&state_a).expect("run a again");
    let (rel_a2, _) = assert_matches("state-a-repeat", &sim_a2, &want_a);

    // The clamp, checked from both sides against the reference: a dot at or
    // below zero must come back as an exact 0.0, a clearly positive one must
    // stay positive.
    for (i, w) in want_a.iter().enumerate() {
        if *w == 0.0 {
            assert_eq!(sim_a[i], 0.0, "sim[{i}] must be clamped to 0");
        } else if *w > 1.0e-4 {
            assert!(sim_a[i] > 0.0, "sim[{i}] must stay positive, got {}", sim_a[i]);
        }
    }

    // A negated state flips every dot, so it is an independent pass through the
    // same key buffer. Its reference is NOT the negation of `want_a`: the clamp
    // only keeps one side, which is the whole point of the max(0, .).
    let mut negated = state_a.clone();
    for v in &mut negated {
        *v = -*v;
    }
    let want_neg = keys_reference(&keys, &negated, count, dim);
    let sim_neg = gpu.run(&negated).expect("run negated");
    let (rel_neg, _) = assert_matches("state-negated", &sim_neg, &want_neg);

    assert_eq!(bits(&sim_a), bits(&sim_a2));

    println!(
        "[gpukeys] one upload, four runs: worst rel {:.3e} / {:.3e} / {:.3e} / {:.3e}",
        rel_a.max(rel_b).max(rel_a2).max(rel_neg),
        rel_b,
        rel_a2,
        rel_neg
    );
}

#[test]
fn gpukeys_splits_large_grids() {
    // 40000 candidates at 4 per workgroup is 10000 workgroups, above MAX_GRID,
    // so this batch is split and the second chunk's grid_offset has to land on
    // candidate 32768. dim stays small: this test is about the grid, not loads.
    let (count, dim) = (40000usize, 8usize);
    let keys = keys_fixture(count, dim, 0x5a5a_1234);
    let state = state_fixture(dim, 0xa5a5_4321);
    let want = keys_reference(&keys, &state, count, dim);

    let Some(mut gpu) = gpukeys_or_skip(count, dim) else {
        return;
    };
    let per_dispatch = MAX_GRID as usize * CANDIDATES_PER_WORKGROUP as usize;
    assert!(count > per_dispatch);
    assert!(
        gpu.dispatch_count() > 1,
        "{count} oscillators should need more than one dispatch"
    );

    gpu.upload(&keys).expect("upload");
    let sim = gpu.run(&state).expect("run");
    let (rel, abs) = assert_matches("40000x8 split", &sim, &want);
    // Candidate 0 of the second chunk is the value a missing grid_offset breaks.
    println!(
        "[gpukeys] {count}x{dim} over {} dispatches, max rel {rel:.3e}, max abs {abs:.3e}, \
         sim[{per_dispatch}] = {:.6} vs reference {:.6}",
        gpu.dispatch_count(),
        sim[per_dispatch],
        want[per_dispatch]
    );
}

#[test]
fn gpukeys_validates_shapes() {
    let count = 4usize;
    let dim = 8usize;
    let keys = keys_fixture(count, dim, 0x0bad_f00d);
    let state = state_fixture(dim, 0x0bad_f00e);

    let Some(mut gpu) = gpukeys_or_skip(count, dim) else {
        return;
    };
    assert_eq!(gpu.count(), count);
    assert_eq!(gpu.dim(), dim);

    let short = &keys[..keys.len() - 2];
    let err = gpu.upload(short).expect_err("short keys must be rejected");
    match &err {
        GpuError::Shape {
            what,
            expected,
            got,
        } => {
            assert_eq!(*what, "keys");
            assert_eq!(*expected, count * dim * 2);
            assert_eq!(*got, count * dim * 2 - 2);
        }
        other => panic!("expected GpuError::Shape, got {other:?}"),
    }
    println!("[gpukeys] upload shape error: {err}");

    let mut long = keys.clone();
    long.push(0.0);
    let err = gpu.upload(&long).expect_err("long keys must be rejected");
    assert!(matches!(err, GpuError::Shape { what: "keys", .. }), "{err:?}");

    // A valid upload still works after the rejected ones.
    gpu.upload(&keys).expect("valid upload");

    let short_state = vec![0.0f32; dim * 2 - 1];
    let err = gpu
        .run(&short_state)
        .expect_err("short state must be rejected");
    match &err {
        GpuError::Shape {
            what,
            expected,
            got,
        } => {
            assert_eq!(*what, "state");
            assert_eq!(*expected, dim * 2);
            assert_eq!(*got, dim * 2 - 1);
        }
        other => panic!("expected GpuError::Shape, got {other:?}"),
    }
    println!("[gpukeys] run shape error: {err}");

    let long_state = vec![0.0f32; dim * 2 + 2];
    let err = gpu.run(&long_state).expect_err("long state must be rejected");
    assert!(
        matches!(err, GpuError::Shape { what: "state", .. }),
        "{err:?}"
    );

    // The rejected runs must not have left the staging buffer mapped: a valid
    // run has to complete afterwards.
    let sim = gpu.run(&state).expect("valid run after rejected ones");
    assert_eq!(sim.len(), count);

    // `accumulate` validates the weight vector the same way.
    let err = gpu
        .accumulate(&vec![0.0f32; count - 1])
        .expect_err("short weights must be rejected");
    match &err {
        GpuError::Shape {
            what,
            expected,
            got,
        } => {
            assert_eq!(*what, "weights");
            assert_eq!(*expected, count);
            assert_eq!(*got, count - 1);
        }
        other => panic!("expected GpuError::Shape, got {other:?}"),
    }
    println!("[gpukeys] accumulate shape error: {err}");
    assert!(matches!(
        gpu.accumulate(&vec![0.0f32; count + 1]),
        Err(GpuError::Shape { what: "weights", .. })
    ));
    // An all-zero weight vector is legal and returns zeros without a dispatch.
    let zeros = gpu.accumulate(&vec![0.0f32; count]).expect("zero weights");
    assert_eq!(zeros.len(), dim * 2);
    assert!(zeros.iter().all(|v| *v == 0.0));

    // Zero-sized shapes are refused before any device work.
    assert!(matches!(
        GpuKeys::new(0, 8),
        Err(GpuError::Unsupported { .. })
    ));
    assert!(matches!(
        GpuKeys::new(8, 0),
        Err(GpuError::Unsupported { .. })
    ));
}

#[test]
fn gpukeys_timing_4305x2048() {
    let (count, dim) = (4305usize, 2048usize);
    let keys = keys_fixture(count, dim, 0xfeed_1234);
    let state = state_fixture(dim, 0xdead_5678);

    let Some(mut gpu) = gpukeys_or_skip(count, dim) else {
        return;
    };
    let t_upload = std::time::Instant::now();
    gpu.upload(&keys).expect("upload");
    println!(
        "[gpukeys] upload of one key tensor ({:.1} MB) took {:.3} s",
        gpu.key_bytes() as f64 / 1e6,
        t_upload.elapsed().as_secs_f64()
    );

    // Correctness on EVERY oscillator before anything is timed: a coarse sample
    // is exactly what hides the driver's reduction bug.
    let t_cold = std::time::Instant::now();
    let sim = gpu.run(&state).expect("first run");
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    let t_check = std::time::Instant::now();
    let want = keys_reference(&keys, &state, count, dim);
    let (worst_rel, worst_abs) = assert_matches("4305x2048", &sim, &want);
    assert!(
        worst_rel <= 5.0e-5,
        "4305x2048 max relative error {worst_rel:e}"
    );
    println!(
        "[gpukeys] full-array check: {count} oscillators against the f64 reference in {:.2} s\n\
         [gpukeys]   max relative error (|ref| >= 1e-3): {worst_rel:.3e}, max absolute error: {worst_abs:.3e}\n\
         [gpukeys]   cold first run: {cold_ms:.3} ms",
        t_check.elapsed().as_secs_f64()
    );

    // Polaris ramps its clocks for a few hundred ms, so warm up on wall time.
    let warm = std::time::Instant::now();
    let mut warmups = 0u32;
    while warm.elapsed() < std::time::Duration::from_millis(300) {
        gpu.run(&state).expect("warmup");
        warmups += 1;
    }

    const ITERS: u32 = 20;
    let start = std::time::Instant::now();
    for _ in 0..ITERS {
        std::hint::black_box(gpu.run(&state).expect("timed run"));
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0 / ITERS as f64;

    // One vec2<f32> per element of the key tensor, and nothing else of size.
    let bytes = gpu.key_bytes() as f64;
    println!(
        "[gpukeys] run(): {ms:.3} ms for {count} oscillators x {dim} ({warmups} warmup runs)\n\
         [gpukeys]   {:.1} GB/s over {:.1} MB of keys, {:.0} scans/s, {:.1} ns per oscillator",
        bytes / (ms / 1000.0) / 1e9,
        bytes / 1e6,
        1000.0 / ms,
        ms * 1e6 / count as f64
    );
    assert!(ms > 0.0);
}

// ---------------------------------------------------------------------------
// 7. accumulate: out[j] = sum_i weight[i] * keys[i][j]
// ---------------------------------------------------------------------------

/// Worst relative error restricted to well-conditioned references (`|ref| >=
/// min_ref`), and the worst absolute error over the whole array.
///
/// A relative error is meaningless on a value that is small next to the terms
/// that built it: summing 4305 f32 terms of magnitude ~0.01 has an absolute
/// rounding error of ~5e-7 no matter how the sum is ordered, which is 1e-4
/// relative on a component that lands near 1e-3. The crate's contract is
/// therefore "relative 5e-5, absolute floor 1e-6", and this split reports both
/// halves of it instead of hiding one.
fn error_profile(got: &[f32], want: &[f64], min_ref: f64) -> (f64, f64) {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let mut worst_rel = 0.0f64;
    let mut worst_abs = 0.0f64;
    for (g, w) in got.iter().zip(want.iter()) {
        let diff = (*g as f64 - *w).abs();
        worst_abs = worst_abs.max(diff);
        if w.abs() >= min_ref {
            worst_rel = worst_rel.max(diff / w.abs());
        }
    }
    (worst_rel, worst_abs)
}

/// f64 reference for the whole accumulation, both components of every element.
///
/// A zero weight is skipped, which is exactly "contributes nothing".
fn accumulate_reference(keys: &[f32], weights: &[f32], count: usize, dim: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; dim * 2];
    for i in 0..count {
        let w = weights[i] as f64;
        if w == 0.0 {
            continue;
        }
        let base = i * dim * 2;
        for j in 0..dim {
            out[2 * j] += w * keys[base + 2 * j] as f64;
            out[2 * j + 1] += w * keys[base + 2 * j + 1] as f64;
        }
    }
    out
}

/// Wall-clock milliseconds per `accumulate` call, after a 200 ms clock warmup.
fn time_accumulate(gpu: &mut GpuKeys, weights: &[f32], iters: u32) -> f64 {
    for _ in 0..5 {
        std::hint::black_box(gpu.accumulate(weights).expect("warmup"));
    }
    let warm = std::time::Instant::now();
    while warm.elapsed() < std::time::Duration::from_millis(200) {
        std::hint::black_box(gpu.accumulate(weights).expect("warmup"));
    }
    let start = std::time::Instant::now();
    for _ in 0..iters {
        std::hint::black_box(gpu.accumulate(weights).expect("timed"));
    }
    start.elapsed().as_secs_f64() * 1000.0 / iters as f64
}

#[test]
fn accumulate_matches_full_reference() {
    let cases = [
        // (count, dim, label): 63 is odd, so the last lane of the workgroup
        // returns early and 63 of 64 threads own an element.
        (777usize, 256usize, "777x256"),
        (777usize, 63usize, "777x63 odd dim"),
    ];

    let mut worst_rel = 0.0f64;
    let mut worst_abs = 0.0f64;
    let mut ran = 0usize;

    for (count, dim, label) in cases {
        let keys = keys_fixture(count, dim, 0xace0_0000 + count as u64 * 13 + dim as u64);
        // Weights in [-1, 1], none of them zero: this case must exercise every row.
        let weights = {
            let mut rng = Rng::new(0xbeef_0000 + dim as u64);
            (0..count).map(|_| rng.signed() as f32).collect::<Vec<f32>>()
        };
        assert!(weights.iter().all(|w| *w != 0.0));
        let want = accumulate_reference(&keys, &weights, count, dim);

        let Some(mut gpu) = gpukeys_or_skip(count, dim) else {
            continue;
        };
        gpu.upload(&keys).expect("upload");
        let got = gpu.accumulate(&weights).expect("accumulate");
        assert_eq!(got.len(), dim * 2, "{label}: output length");

        // Every element of both components, not a sample. `assert_matches`
        // enforces the contract (relative 5e-5 or absolute 1e-6); the extra check
        // here is the relative half on well-conditioned values, which is the
        // number that means something for a sum of this length.
        let (rel, abs) = assert_matches(label, &got, &want);
        let (rel_wc, abs_all) = error_profile(&got, &want, 0.1);
        assert!(
            rel_wc <= 5.0e-5,
            "{label}: well-conditioned relative error {rel_wc:e}"
        );
        assert!(abs_all <= 1.0e-6, "{label}: absolute error {abs_all:e}");
        // The magnitudes are far from zero, so the relative bound is the real one.
        assert!(want.iter().any(|v| v.abs() > 0.1), "{label}: fixture is all zeros");
        println!(
            "{label}: accumulate over {count} rows x {dim} elements, max rel {rel_wc:.3e} \
             (any |ref|: {rel:.3e}), max abs {abs:.3e}"
        );
        worst_rel = worst_rel.max(rel_wc);
        worst_abs = worst_abs.max(abs.max(abs_all));
        ran += 1;
    }

    if ran == 0 {
        eprintln!("[gpukeys] no adapter available, accumulate accuracy test skipped");
        return;
    }
    println!(
        "[gpukeys] accumulate worst relative error across all cases \
         (well-conditioned, |ref| >= 0.1): {worst_rel:.3e}, max absolute error: {worst_abs:.3e}"
    );
}

#[test]
fn accumulate_skips_zero_weights() {
    let (count, dim) = (777usize, 256usize);
    let keys = keys_fixture(count, dim, 0x5151_2323);
    // One row in four keeps its weight: 195 active out of 777.
    let weights: Vec<f32> = {
        let mut rng = Rng::new(0x7171_4545);
        (0..count)
            .map(|i| if i % 4 == 0 { rng.signed() as f32 } else { 0.0 })
            .collect()
    };
    let active: Vec<usize> = (0..count).filter(|i| weights[*i] != 0.0).collect();
    assert_eq!(active.len(), count.div_ceil(4));
    let want = accumulate_reference(&keys, &weights, count, dim);

    let Some(mut gpu) = gpukeys_or_skip(count, dim) else {
        return;
    };
    gpu.upload(&keys).expect("upload");
    let got = gpu.accumulate(&weights).expect("accumulate");
    let (rel, abs) = assert_matches("sparse", &got, &want);
    println!(
        "[gpukeys] sparse weights ({} of {count} active): max rel {rel:.3e}, max abs {abs:.3e}",
        active.len()
    );

    // Exactness of the skip: the same sum computed from a compacted key set (only
    // the active rows) has to come back bit for bit identical. If a zero weight
    // leaked into the device sum, the two would differ.
    let mut compact_keys = Vec::with_capacity(active.len() * dim * 2);
    let mut compact_weights = Vec::with_capacity(active.len());
    for i in active.iter().copied() {
        compact_keys.extend_from_slice(&keys[i * dim * 2..(i + 1) * dim * 2]);
        compact_weights.push(weights[i]);
    }
    let Some(mut compact) = gpukeys_or_skip(active.len(), dim) else {
        return;
    };
    compact.upload(&compact_keys).expect("upload compacted");
    let compacted = compact.accumulate(&compact_weights).expect("accumulate compacted");
    assert_eq!(
        bits(&got),
        bits(&compacted),
        "a zero weight changed the result: it is not contributing exactly nothing"
    );
    println!("[gpukeys] sparse result is bit-identical to the compacted-keys run");

    // Timing must follow the active rows, not the batch. 4305 x 2048 is the shape
    // where the kernel dominates the per-call round trip.
    let (big, big_dim) = (4305usize, 2048usize);
    let big_keys = keys_fixture(big, big_dim, 0x6161_8989);
    let Some(mut big_gpu) = gpukeys_or_skip(big, big_dim) else {
        return;
    };
    big_gpu.upload(&big_keys).expect("upload big");
    let dense: Vec<f32> = {
        let mut rng = Rng::new(0x8181_abab);
        (0..big).map(|_| rng.signed() as f32).collect()
    };
    let sparse: Vec<f32> = dense
        .iter()
        .enumerate()
        .map(|(i, w)| if i % 100 == 0 { *w } else { 0.0 })
        .collect();
    let dense_active = dense.len();
    let sparse_active = sparse.iter().filter(|w| **w != 0.0).count();

    let m_dense = time_accumulate(&mut big_gpu, &dense, 20);
    let m_sparse = time_accumulate(&mut big_gpu, &sparse, 20);

    // 99% of the rows are dropped, so at most a fraction of the kernel's traffic
    // remains. The per-call round trip (~0.25 ms, measured separately) is the
    // floor and it does not shrink with the work, so this is a ratio with a wide
    // margin: an implementation that multiplied the zeros instead of skipping them
    // would sit at ~1.0.
    let ratio = m_sparse / m_dense;
    println!(
        "[gpukeys] skip-zeros timing on {big}x{big_dim}: {dense_active} active {m_dense:.3} ms, \
         {sparse_active} active {m_sparse:.3} ms, ratio {ratio:.3}"
    );
    assert!(
        ratio < 0.7,
        "zero weights did not reduce the work: dense {m_dense:.3} ms, sparse {m_sparse:.3} ms"
    );
}

#[test]
fn accumulate_is_deterministic() {
    let (count, dim) = (777usize, 256usize);
    let keys = keys_fixture(count, dim, 0x9292_cdcd);
    let weights: Vec<f32> = {
        let mut rng = Rng::new(0xb2b2_efef);
        (0..count)
            .map(|i| if i % 3 == 0 { rng.signed() as f32 } else { 0.0 })
            .collect()
    };

    let Some(mut gpu) = gpukeys_or_skip(count, dim) else {
        return;
    };
    gpu.upload(&keys).expect("upload");

    let first = gpu.accumulate(&weights).expect("first");
    let second = gpu.accumulate(&weights).expect("second");
    assert_eq!(bits(&first), bits(&second), "two identical calls differ");
    println!("[gpukeys] two accumulate calls are bit-identical");
}

#[test]
fn accumulate_timing_4305x2048() {
    let (count, dim) = (4305usize, 2048usize);
    let keys = keys_fixture(count, dim, 0x4343_9191);
    // ~4000 non-zero weights: 1 in 21 is zeroed, 4100 stay active.
    let weights: Vec<f32> = {
        let mut rng = Rng::new(0x6363_b3b3);
        (0..count)
            .map(|i| if i % 21 == 0 { 0.0 } else { rng.signed() as f32 })
            .collect()
    };
    let active = weights.iter().filter(|w| **w != 0.0).count();

    let Some(mut gpu) = gpukeys_or_skip(count, dim) else {
        return;
    };
    gpu.upload(&keys).expect("upload");

    // Correctness on every element before anything is timed.
    let t_cold = std::time::Instant::now();
    let got = gpu.accumulate(&weights).expect("first call");
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    let t_check = std::time::Instant::now();
    let want = accumulate_reference(&keys, &weights, count, dim);
    let (worst_rel, worst_abs) = assert_matches("4305x2048 accumulate", &got, &want);
    let (rel_wc, abs_all) = error_profile(&got, &want, 0.1);
    assert!(
        rel_wc <= 5.0e-5,
        "4305x2048 accumulate well-conditioned relative error {rel_wc:e}"
    );
    assert!(abs_all <= 1.0e-6, "4305x2048 accumulate absolute error {abs_all:e}");
    println!(
        "[gpukeys] accumulate full-array check: {dim} elements x 2 components against the f64 \
         reference in {:.2} s\n\
         [gpukeys]   max relative error (|ref| >= 0.1): {rel_wc:.3e} (any |ref|: {worst_rel:.3e}), \
         max absolute error: {worst_abs:.3e}\n\
         [gpukeys]   cold first call: {cold_ms:.3} ms, {} dispatch(es)",
        t_check.elapsed().as_secs_f64(),
        gpu.accumulate_dispatch_count()
    );

    const ITERS: u32 = 20;
    let ms = time_accumulate(&mut gpu, &weights, ITERS);
    let streamed = active as f64 * dim as f64 * 8.0;
    let full = gpu.key_bytes() as f64;
    println!(
        "[gpukeys] accumulate(): {ms:.3} ms for {active} active rows x {dim} ({}) \n\
         [gpukeys]   {:.1} GB/s over the {:.1} MB actually streamed, {:.1} GB/s over the full \
         {:.1} MB key buffer, {:.0} accumulations/s",
        gpu.accumulate_dispatch_count(),
        streamed / (ms / 1000.0) / 1e9,
        streamed / 1e6,
        full / (ms / 1000.0) / 1e9,
        full / 1e6,
        1000.0 / ms
    );
    assert!(ms > 0.0);
}

// ---------------------------------------------------------------------------
// 8. the Weyl context transform (src/weyl.rs)
//    seed_weyl_transform_from_signature: ampl (dim complex) + padic (dim real)
// ---------------------------------------------------------------------------

/// First `count` primes. The production table is the first 64 (2 .. 311).
fn first_primes(count: usize) -> Vec<u32> {
    let mut primes: Vec<u32> = Vec::with_capacity(count);
    let mut candidate = 2u32;
    while primes.len() < count {
        if primes.iter().all(|p| candidate % p != 0) {
            primes.push(candidate);
        }
        candidate += 1;
    }
    primes
}

/// Constants with the magnitude ranges of the real ones: theta reaches ~450 rad
/// for the 64th prime, a zeta zero reaches ~1,420, energy is a sum of 32 cos^2
/// terms (0..32). The exact values do not matter for parity; the ranges do, they
/// are what makes a naive f32 phase computation lose 3% of the amplitude.
fn weyl_constants(dim: usize, n: usize, seed: u64) -> WeylConstants {
    let primes = first_primes(n);
    let mut rng = Rng::new(seed);
    let theta = primes
        .iter()
        .map(|&p| {
            let t = f64::from(p);
            // Riemann-Siegel asymptote, the same leading terms the model uses.
            (0.5 * t * (t / std::f64::consts::TAU).ln()
                - 0.5 * t
                - std::f64::consts::PI / 8.0) as f32
        })
        .collect();
    let energy = (0..n)
        .map(|_| (4.0 + 12.0 * (rng.signed() + 1.0)) as f32)
        .collect();
    let padic_log = primes
        .iter()
        .map(|&p| (1.0 + f64::from(p % 997)).ln() as f32)
        .collect();
    let prime_phase = primes
        .iter()
        .map(|&p| (f64::from(p) * 0.017_453_3) as f32)
        .collect();
    let zeta_basis = (0..dim)
        .map(|_| (14.0 + 1405.0 * (0.5 * (rng.signed() + 1.0))) as f32)
        .collect();
    WeylConstants {
        primes,
        theta,
        energy,
        padic_log,
        prime_phase,
        zeta_basis,
    }
}

/// SplitMix64, byte-identical to the one the interference seeding uses.
fn splitmix_ref(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `p^-v_p(x)` with the reference's overshooting scaling loops.
fn padic_norm_ref(x: f64, p: u32) -> f64 {
    if p < 2 || !x.is_finite() {
        return 0.0;
    }
    let mut ax = x.abs();
    if ax < 1.0e-30 {
        return 0.0;
    }
    let pf = f64::from(p);
    let mut v = 0.0f64;
    while ax > 1.0 {
        ax /= pf;
        v += 1.0;
    }
    while ax > 0.0 && ax < 1.0 {
        ax *= pf;
        v -= 1.0;
    }
    pf.powf(-v)
}

fn normalize_cx(values: &mut [(f64, f64)]) {
    let norm2: f64 = values.iter().map(|(re, im)| re * re + im * im).sum();
    if norm2 <= 1.0e-30 {
        return;
    }
    let norm = norm2.sqrt();
    for value in values.iter_mut() {
        value.0 /= norm;
        value.1 /= norm;
    }
}

fn normalize_real(values: &mut [f64]) {
    let norm2: f64 = values.iter().map(|v| v * v).sum();
    if norm2 <= 1.0e-30 {
        return;
    }
    let norm = norm2.sqrt();
    for value in values.iter_mut() {
        *value /= norm;
    }
}

/// f64 reference of the whole transform, straight from `signature.rs`: the
/// dither is the running recurrence restarted from its closed form every 64
/// dimensions, and the interference fold follows `apply_dimensional_interference`.
fn weyl_reference(
    c: &WeylConstants,
    signature: &[f64],
    interference: Option<(f64, u64)>,
) -> (Vec<f64>, Vec<f64>) {
    let dim = c.zeta_basis.len();
    let n = c.primes.len();
    assert_eq!(signature.len(), n);

    let mut charges = vec![0.0f64; n];
    let mut weight = vec![0.0f64; n];
    let mut padic_base = 0.0f64;
    for i in 0..n {
        let charge = signature[i];
        let act = (0.45 + 0.35 * charge.abs()).clamp(0.0, 1.0);
        charges[i] = charge;
        weight[i] = act * f64::from(c.energy[i]);
        let coordinate = f64::from(c.padic_log[i]) * (1.0 + charge);
        let prime = c.primes[i] % 997 + 2;
        padic_base += act * f64::from(c.energy[i]) * padic_norm_ref(coordinate, prime);
    }
    let mut padic = vec![0.0f64; dim];
    if padic_base.abs() > 1.0e-30 {
        for value in padic.iter_mut() {
            *value = padic_base;
        }
    }

    let mut step_sin = vec![0.0f64; n];
    let mut step_cos = vec![0.0f64; n];
    for i in 0..n {
        let q = charges[i] * 12.9898;
        step_sin[i] = q.sin();
        step_cos[i] = q.cos();
    }

    let mut ampl = vec![(0.0f64, 0.0f64); dim];
    let mut dither_sin = vec![0.0f64; n];
    let mut dither_cos = vec![0.0f64; n];
    let init = |z0: usize, sin: &mut [f64], cos: &mut [f64]| {
        for i in 0..n {
            let start = charges[i] * (z0 as f64 + 1.0) * 12.9898 + f64::from(c.prime_phase[i]);
            sin[i] = start.sin();
            cos[i] = start.cos();
        }
    };
    init(0, &mut dither_sin, &mut dither_cos);
    for z in 0..dim {
        if z != 0 && z % 64 == 0 {
            init(z, &mut dither_sin, &mut dither_cos);
        }
        let zr = f64::from(c.zeta_basis[z]);
        let mut sum_re = 0.0f64;
        let mut sum_im = 0.0f64;
        for i in 0..n {
            let phase =
                f64::from(c.theta[i]) * zr + charges[i] * 0.5 + 0.03 * dither_sin[i];
            sum_re += weight[i] * phase.cos();
            sum_im += weight[i] * phase.sin();
        }
        ampl[z] = (sum_re, sum_im);
        for i in 0..n {
            let next_sin = dither_sin[i] * step_cos[i] + dither_cos[i] * step_sin[i];
            let next_cos = dither_cos[i] * step_cos[i] - dither_sin[i] * step_sin[i];
            dither_sin[i] = next_sin;
            dither_cos[i] = next_cos;
        }
    }
    normalize_cx(&mut ampl);

    if let Some((strength, impulse_hash)) = interference {
        if strength > 0.0 && dim >= 8 {
            let source = ampl.clone();
            let count = source.len();
            let mut state = impulse_hash ^ ((count as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut next_shift = || (1 + (splitmix_ref(&mut state) % (count as u64 - 1))) as usize;
            let shift_a = next_shift();
            let shift_b = next_shift();
            let shift_c = next_shift();
            let mut stride = next_shift();
            if stride & 1 == 0 {
                stride += 1;
            }
            if stride >= count {
                stride = 1;
            }
            let dim_gain = ((count as f64 + 2.0).log2() / 194.0f64.log2()).sqrt();
            let strength = (strength * dim_gain).min(0.65);
            let fold_scale = (count as f64).sqrt();
            for z in 0..count {
                let ia = (z + shift_a) % count;
                let ib = (z * stride + shift_b) % count;
                let ic = (z + shift_c) % count;
                let charge = signature[z % signature.len()];
                let gate = 0.55 + 0.45 * charge.abs();
                let (pg_re, pg_im) = (1.0 + 0.15 * charge, 0.35 * charge);
                let (ar, ai) = source[ia];
                let (br, bi) = source[ib];
                let (zr, zi) = source[z];
                let (cr, ci) = source[ic];
                let folded = (
                    fold_scale * ((ar * br + ai * bi) + 0.5 * (zr * cr + zi * ci)),
                    fold_scale * ((ai * br - ar * bi) + 0.5 * (zi * cr - zr * ci)),
                );
                let rotated = (
                    pg_re * folded.0 - pg_im * folded.1,
                    pg_re * folded.1 + pg_im * folded.0,
                );
                ampl[z] = (
                    zr + strength * gate * rotated.0,
                    zi + strength * gate * rotated.1,
                );
            }
            normalize_cx(&mut ampl);
        }
    }

    normalize_real(&mut padic);
    let mut ampl_flat = Vec::with_capacity(dim * 2);
    for (re, im) in ampl {
        ampl_flat.push(re);
        ampl_flat.push(im);
    }
    (ampl_flat, padic)
}

/// Builds a Weyl transform or prints why the GPU assertions are skipped.
fn weyl_or_skip(dim: usize, constants: &WeylConstants) -> Option<GpuWeyl> {
    match GpuWeyl::new(dim, constants) {
        Ok(gpu) => {
            println!(
                "[weyl] {} | dim {dim}, n {}",
                gpu.adapter_summary(),
                gpu.n()
            );
            Some(gpu)
        }
        Err(e) => {
            eprintln!("[weyl] skipped dim {dim}: {e}");
            None
        }
    }
}

/// Elementwise check against the f64 reference.
///
/// Enforces the crate's contract, relative 1e-4 with a 1e-6 absolute floor (a
/// component produced by cancellation has no meaningful relative error), and
/// returns `(worst relative above a third of the rms, worst absolute, rms
/// relative)`. The rms number is the honest headline: per-component f32
/// arithmetic lands at ~2e-7 of the vector rms on both dimensions.
fn weyl_check(tag: &str, got: &[f32], want: &[f64]) -> (f64, f64, f64) {
    assert_eq!(got.len(), want.len(), "{tag}: length mismatch");
    let mut sum2 = 0.0f64;
    for w in want {
        sum2 += w * w;
    }
    let rms = (sum2 / want.len() as f64).sqrt();
    let mut worst_rel = 0.0f64;
    let mut worst_abs = 0.0f64;
    let mut err2 = 0.0f64;
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let diff = (*g as f64 - *w).abs();
        worst_abs = worst_abs.max(diff);
        err2 += diff * diff;
        if w.abs() >= 0.3 * rms {
            worst_rel = worst_rel.max(diff / w.abs());
        }
        assert!(
            diff <= 1.0e-4 * w.abs() + 1.0e-6,
            "{tag}[{i}]: gpu={g:e} reference={w:e} rel={:e} abs={diff:e}",
            diff / w.abs().max(1.0e-30)
        );
    }
    (worst_rel, worst_abs, (err2 / want.len() as f64).sqrt() / rms)
}

fn weyl_fixture(dim: usize, seed: u64) -> (WeylConstants, Vec<f32>) {
    let n = 64usize;
    let constants = weyl_constants(dim, n, seed);
    let mut rng = Rng::new(seed ^ 0x9e37_79b9_7f4a_7c15);
    let signature: Vec<f32> = (0..n).map(|_| rng.signed() as f32).collect();
    (constants, signature)
}

#[test]
fn weyl_matches_cpu_reference() {
    let mut worst_rel = 0.0f64;
    let mut worst_abs = 0.0f64;
    let mut ran = 0usize;

    for dim in [64usize, 2048usize] {
        let (constants, signature) = weyl_fixture(dim, 0x5eed_0000 + dim as u64);
        let signature64: Vec<f64> = signature.iter().map(|v| f64::from(*v)).collect();

        let Some(mut gpu) = weyl_or_skip(dim, &constants) else {
            continue;
        };
        assert_eq!(gpu.dim(), dim);
        assert_eq!(gpu.n(), 64);

        for (tag, interference) in [
            ("di off", None),
            ("di on", Some((0.18f32, 0x1234_5678_9abc_def0u64))),
        ] {
            let want = weyl_reference(
                &constants,
                &signature64,
                interference.map(|(s, h)| (f64::from(s), h)),
            );
            let out = gpu
                .run(&signature, interference)
                .unwrap_or_else(|e| panic!("{dim} {tag}: {e}"));
            assert_eq!(out.ampl.len(), dim * 2, "{dim} {tag}: ampl length");
            assert_eq!(out.padic.len(), dim, "{dim} {tag}: padic length");

            let label = format!("weyl {dim} {tag}");
            let (rel_a, abs_a, rms_a) = weyl_check(&format!("{label} ampl"), &out.ampl, &want.0);
            let (rel_p, abs_p, rms_p) = weyl_check(&format!("{label} padic"), &out.padic, &want.1);
            println!(
                "{label}: rms rel {:.2e} (ampl) / {:.2e} (padic), max rel {:.2e} / {:.2e}, \
                 max abs {:.2e} / {:.2e}, {} dispatch(es)",
                rms_a,
                rms_p,
                rel_a.max(rel_p),
                rel_p,
                abs_a.max(abs_p),
                abs_p,
                gpu.dispatch_count()
            );
            worst_rel = worst_rel.max(rms_a.max(rms_p));
            worst_abs = worst_abs.max(abs_a.max(abs_p));
            ran += 1;
        }
    }

    if ran == 0 {
        eprintln!("[weyl] no adapter available, accuracy test skipped");
        return;
    }
    println!(
        "[weyl] worst rms relative error across all cases: {worst_rel:.3e}, max abs {worst_abs:.3e}"
    );
    assert!(worst_rel <= 1.0e-5, "weyl worst rms relative error {worst_rel:e}");
}

#[test]
fn weyl_is_deterministic() {
    let dim = 2048usize;
    let (constants, signature) = weyl_fixture(dim, 0x0de7_e3d1);
    let Some(mut gpu) = weyl_or_skip(dim, &constants) else {
        return;
    };
    for interference in [None, Some((0.18f32, 0xdead_beef_cafe_f00du64))] {
        let first = gpu.run(&signature, interference).expect("first run");
        let second = gpu.run(&signature, interference).expect("second run");
        assert_eq!(
            bits(&first.ampl),
            bits(&second.ampl),
            "ampl is not reproducible"
        );
        assert_eq!(
            bits(&first.padic),
            bits(&second.padic),
            "padic is not reproducible"
        );
    }
    println!("[weyl] two runs of the same signature are bit-identical (DI off and on)");
}

#[test]
fn weyl_validates_shapes() {
    let dim = 512usize;
    let (constants, signature) = weyl_fixture(dim, 0x5a5a_1234);

    // Constants are validated before any device work, so these run without a GPU.
    let mut short = constants.clone();
    short.theta.pop();
    match GpuWeyl::new(dim, &short) {
        Err(GpuError::Shape {
            what,
            expected,
            got,
        }) => {
            assert_eq!((what, expected, got), ("theta", 64, 63));
        }
        other => panic!("short theta must be GpuError::Shape, got {:?}", other.err()),
    }
    let mut short = constants.clone();
    short.zeta_basis.pop();
    assert!(matches!(
        GpuWeyl::new(dim, &short),
        Err(GpuError::Shape {
            what: "zeta_basis",
            ..
        })
    ));
    let mut empty = constants.clone();
    empty.primes.clear();
    empty.theta.clear();
    empty.energy.clear();
    empty.padic_log.clear();
    empty.prime_phase.clear();
    assert!(matches!(
        GpuWeyl::new(dim, &empty),
        Err(GpuError::Unsupported { .. })
    ));
    assert!(matches!(
        GpuWeyl::new(0, &constants),
        Err(GpuError::Unsupported { .. })
    ));

    let Some(mut gpu) = weyl_or_skip(dim, &constants) else {
        return;
    };

    let short_sig = &signature[..signature.len() - 1];
    let err = gpu
        .run(short_sig, None)
        .expect_err("short signature must be rejected");
    match &err {
        GpuError::Shape {
            what,
            expected,
            got,
        } => {
            assert_eq!(*what, "signature");
            assert_eq!(*expected, 64);
            assert_eq!(*got, 63);
        }
        other => panic!("expected GpuError::Shape, got {other:?}"),
    }
    println!("[weyl] signature shape error: {err}");
    assert!(matches!(
        gpu.run(&vec![0.0f32; 65], None),
        Err(GpuError::Shape {
            what: "signature",
            ..
        })
    ));

    // A valid run still works after the rejected ones.
    let out = gpu.run(&signature, None).expect("valid run");
    assert_eq!(out.ampl.len(), dim * 2);
}

#[test]
fn weyl_reuses_buffers() {
    let dim = 2048usize;
    let (constants, signature_a) = weyl_fixture(dim, 0x1357_9bdf);
    // A second signature that is not a copy of the first.
    let signature_b: Vec<f32> = signature_a
        .iter()
        .enumerate()
        .map(|(i, v)| if i % 2 == 0 { -*v } else { *v * 0.5 })
        .collect();
    let signal64 = |s: &[f32]| -> Vec<f64> { s.iter().map(|v| f64::from(*v)).collect() };

    let Some(mut gpu) = weyl_or_skip(dim, &constants) else {
        return;
    };
    // One upload of the constants (inside `new`), two signatures through the same
    // buffers, DI on so every stage of the pipeline is exercised twice.
    let interference = Some((0.14f32, 0x2468_ace0_1357_9bdf_u64));
    let want_a = weyl_reference(
        &constants,
        &signal64(&signature_a),
        interference.map(|(s, h)| (f64::from(s), h)),
    );
    let want_b = weyl_reference(
        &constants,
        &signal64(&signature_b),
        interference.map(|(s, h)| (f64::from(s), h)),
    );
    assert!(
        (want_a.0[0] - want_b.0[0]).abs() > 1.0e-9,
        "the two signatures are not distinct"
    );

    let out_a = gpu.run(&signature_a, interference).expect("run a");
    let (rel_a, _, _) = weyl_check("signature-a ampl", &out_a.ampl, &want_a.0);
    weyl_check("signature-a padic", &out_a.padic, &want_a.1);

    let out_b = gpu.run(&signature_b, interference).expect("run b");
    let (rel_b, _, _) = weyl_check("signature-b ampl", &out_b.ampl, &want_b.0);
    weyl_check("signature-b padic", &out_b.padic, &want_b.1);

    let out_a2 = gpu.run(&signature_a, interference).expect("run a again");
    let (rel_a2, _, _) = weyl_check("signature-a again ampl", &out_a2.ampl, &want_a.0);
    assert_eq!(bits(&out_a.ampl), bits(&out_a2.ampl));
    println!(
        "[weyl] one constants upload, three runs: worst rel {:.3e} / {:.3e} / {:.3e}",
        rel_a.max(rel_b).max(rel_a2),
        rel_b,
        rel_a2
    );
    assert!(rel_a.max(rel_b).max(rel_a2) <= 1.0e-4);
}

#[test]
fn weyl_timing_2048() {
    let dim = 2048usize;
    let (constants, signature) = weyl_fixture(dim, 0xfeed_face_2048_0001);
    let signature64: Vec<f64> = signature.iter().map(|v| f64::from(*v)).collect();

    let Some(mut gpu) = weyl_or_skip(dim, &constants) else {
        return;
    };
    println!(
        "[weyl] phase table {:.0} KB (n 64 x dim {dim}, uploaded once)",
        (64.0 * dim as f64 * 4.0) / 1024.0
    );

    // Correctness first, on the exact shape that is timed.
    let want = weyl_reference(&constants, &signature64, None);
    let out = gpu.run(&signature, None).expect("first run");
    let (rel, abs, rms) = weyl_check("timed ampl", &out.ampl, &want.0);
    weyl_check("timed padic", &out.padic, &want.1);
    println!(
        "[weyl] full-array check dim {dim}, n 64, DI off: rms rel {rms:.2e}, max rel {rel:.2e}, \
         max abs {abs:.3e}"
    );

    // Polaris ramps its clocks for a few hundred ms, so warm up on wall time.
    let warm = std::time::Instant::now();
    let mut warmups = 0u32;
    while warm.elapsed() < std::time::Duration::from_millis(300) {
        gpu.run(&signature, None).expect("warmup");
        warmups += 1;
    }

    // Per-call wall time, timed one call at a time: on this machine the driver's
    // submit/fence/map path is the dominant term and it is noisy, so the median
    // is the number that means something.
    fn time_calls(mut run: impl FnMut(), iters: usize) -> (f64, f64) {
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let start = std::time::Instant::now();
            run();
            samples.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (samples[samples.len() / 2], samples[0])
    }

    const ITERS: usize = 50;
    let (ms_plain, min_plain) = time_calls(|| {
        std::hint::black_box(gpu.run(&signature, None).expect("timed run"));
    }, ITERS);

    // The fixed cost of one call: submit, fence, map, unmap, with a single
    // workgroup doing one prime. Whatever `ms_plain` is above this is the
    // transform itself.
    let tiny_constants = WeylConstants {
        primes: vec![2],
        theta: vec![0.5],
        energy: vec![8.0],
        padic_log: vec![1.0],
        prime_phase: vec![0.25],
        zeta_basis: vec![14.0; 64],
    };
    let tiny_signature = vec![0.25f32; 1];
    let Some(mut tiny) = weyl_or_skip(64, &tiny_constants) else {
        return;
    };
    let warm = std::time::Instant::now();
    while warm.elapsed() < std::time::Duration::from_millis(200) {
        tiny.run(&tiny_signature, None).expect("warmup");
    }
    let (ms_floor, min_floor) = time_calls(|| {
        std::hint::black_box(tiny.run(&tiny_signature, None).expect("timed run"));
    }, ITERS);

    let interference = Some((0.18f32, 0x1234_5678_9abc_def0_u64));
    let warm = std::time::Instant::now();
    while warm.elapsed() < std::time::Duration::from_millis(200) {
        gpu.run(&signature, interference).expect("warmup");
    }
    let (ms_di, min_di) = time_calls(|| {
        std::hint::black_box(gpu.run(&signature, interference).expect("timed run"));
    }, ITERS);

    println!(
        "[weyl] run(): {ms_plain:.3} ms median, {min_plain:.3} ms min, DI off (2 dispatches)\n\
         [weyl] run(): {ms_di:.3} ms median, {min_di:.3} ms min, DI on (4 dispatches)\n\
         [weyl]   dim {dim}, n 64, {warmups} warmup runs; the CPU step it replaces costs \
         1.5-2.0 ms\n\
         [weyl]   fixed per-call cost, dim 64 n 1: {ms_floor:.3} ms median, {min_floor:.3} ms min\n\
         [weyl]   kernel-only: {:.3} ms DI off (median - floor), {:.3} ms DI on; {:.0} transforms/s",
        (ms_plain - ms_floor).max(0.0),
        (ms_di - ms_floor).max(0.0),
        1000.0 / ms_plain
    );
    // A sanity bound, not a benchmark: a wrong shape lands far above it.
    assert!(ms_plain < 1.0, "DI-off run took {ms_plain:.3} ms");
    assert!(ms_di < 1.0, "DI-on run took {ms_di:.3} ms");
}

// ---------------------------------------------------------------------------
// 9. compensated accumulation: GpuScorer::set_precise
// ---------------------------------------------------------------------------

/// The seven scalar arrays paired with their references.
fn seven<'a>(
    dots: &'a StepDots,
    want: &'a [Vec<f64>; 7],
) -> [(&'static str, &'a [f32], &'a [f64]); 7] {
    [
        ("dm_abs", &dots.dm_abs, &want[0]),
        ("padic_dot", &dots.padic_dot, &want[1]),
        ("raw_fit", &dots.raw_fit, &want[2]),
        ("bridge_sim", &dots.bridge_sim, &want[3]),
        ("neg_dot", &dots.neg_dot, &want[4]),
        ("neg_padic_dot", &dots.neg_padic_dot, &want[5]),
        ("gpcc_sim", &dots.gpcc_sim, &want[6]),
    ]
}

/// `(max relative error, rms relative error, max absolute error, values above
/// 1e-7)`. The relative numbers only cover values whose |reference| is at least
/// 1e-3: below that a relative error measures the cancellation, not the kernel.
fn rel_profile(got: &[f32], want: &[f64]) -> (f64, f64, f64, usize) {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let mut max_rel = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut n = 0usize;
    let mut over = 0usize;
    for (g, w) in got.iter().zip(want.iter()) {
        let d = (*g as f64 - *w).abs();
        max_abs = max_abs.max(d);
        if w.abs() >= 1.0e-3 {
            let rel = d / w.abs();
            max_rel = max_rel.max(rel);
            sum2 += rel * rel;
            n += 1;
            if rel > 1.0e-7 {
                over += 1;
            }
        }
    }
    let rms = if n > 0 {
        (sum2 / n as f64).sqrt()
    } else {
        0.0
    };
    (max_rel, rms, max_abs, over)
}

/// One table of the seven scalars against the f64 reference.
fn print_error_table(tag: &str, dots: &StepDots, want: &[Vec<f64>; 7]) {
    println!("{tag:<22} {:<11} {:>11} {:>11} {:>11} {:>8}", "scalar", "max rel", "rms rel", "max abs", ">1e-7");
    for (name, got, want) in seven(dots, want) {
        let (max_rel, rms, max_abs, over) = rel_profile(got, want);
        println!(
            "{tag:<22} {name:<11} {max_rel:>11.3e} {rms:>11.3e} {max_abs:>11.3e} {over:>8}"
        );
    }
}

/// Worst relative error over all seven scalars, same population.
fn worst_rel_all(dots: &StepDots, want: &[Vec<f64>; 7]) -> (f64, usize) {
    let mut worst = 0.0f64;
    let mut over = 0usize;
    for (_name, got, want) in seven(dots, want) {
        let (max_rel, _rms, _abs, n_over) = rel_profile(got, want);
        worst = worst.max(max_rel);
        over += n_over;
    }
    (worst, over)
}

#[test]
fn precise_matches_reference_tight() {
    let (count, dim) = (300usize, 2048usize);
    let fx = Fixture::new(count, dim, 0x5eed_0a11);
    let st = StepFixture::new(dim, 0x5eed_0b22);
    let want = reference_all(&fx, &st);

    let Some(mut gpu) = gpu_or_skip(count, dim) else {
        return;
    };
    gpu.upload(&fx.batch()).expect("upload");

    // Default is the kernel as it always was.
    assert!(!gpu.precise(), "precise mode must be off by default");
    let approx = gpu.run(&st.input()).expect("approximate run");

    gpu.set_precise(true);
    assert!(
        gpu.precise(),
        "the compensated pipeline is unavailable on this adapter"
    );
    let exact = gpu.run(&st.input()).expect("precise run");

    println!(
        "[precise] {count} candidates x {dim}, all 7 scalars, |ref| >= 1e-3 population:"
    );
    print_error_table("[precise] f32", &approx, &want);
    print_error_table("[precise] compensated", &exact, &want);

    let (approx_worst, approx_over) = worst_rel_all(&approx, &want);
    let (exact_worst, exact_over) = worst_rel_all(&exact, &want);
    println!(
        "[precise] worst rel across all 7 scalars: f32 {approx_worst:.3e} ({approx_over} values \
         above 1e-7) vs compensated {exact_worst:.3e} ({exact_over} values above 1e-7)"
    );

    // The tight contract, compensated mode only.
    for (name, got, want) in seven(&exact, &want) {
        let (max_rel, _rms, _abs, _over) = rel_profile(got, want);
        assert!(
            max_rel <= 1.0e-7,
            "{name}: compensated max relative error {max_rel:e} is above 1e-7"
        );
    }
    // And a guard against the test silently comparing two identical runs.
    assert!(
        approx_worst > exact_worst * 3.0,
        "compensated mode is not measurably better: f32 {approx_worst:e} vs {exact_worst:e}"
    );
}

/// `dm_abs` for one candidate, f64, straight from the formula.
fn dm_reference(fx: &Fixture, st: &StepFixture, c: usize) -> f64 {
    let dim = fx.dim;
    let base = c * dim * 2;
    let (mut re, mut im) = (0.0f64, 0.0f64);
    for j in 0..dim {
        let rr = st.routed_fp[2 * j] as f64;
        let ri = st.routed_fp[2 * j + 1] as f64;
        let kr = fx.keys[base + 2 * j] as f64;
        let ki = fx.keys[base + 2 * j + 1] as f64;
        re += rr * kr + ri * ki;
        im += rr * ki - ri * kr;
    }
    (re * re + im * im).sqrt()
}

/// Indices of the 64 largest values, descending.
fn top64(values: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|a, b| values[*b].total_cmp(&values[*a]));
    order.truncate(64);
    order.sort_unstable();
    order
}

fn top64_of(values: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|a, b| values[*b].total_cmp(&values[*a]));
    order.truncate(64);
    order.sort_unstable();
    order
}

#[test]
fn precise_keeps_top64() {
    // dim 2048 because that is where the f32 path loses the argument, and a
    // candidate pool 15x the list being compared.
    let (count, dim, states) = (1000usize, 2048usize, 100usize);
    let mut fx = Fixture::new(count, dim, 0x7064_0011);

    let Some(mut gpu) = gpu_or_skip(count, dim) else {
        return;
    };

    // Part A: independent random candidates. Their dm_abs values are spread over
    // ~2e-2 with ~2e-5 between neighbours, i.e. four decades wider than either
    // mode's error, so this part cannot discriminate - it is the baseline.
    gpu.upload(&fx.batch()).expect("upload");
    let (exact_full, _exact_overlap, approx_overlap) =
        top64_sweep(&mut gpu, &fx, dim, states, 0x1000_0000);
    println!(
        "[precise] top-64 by dm_abs, {states} random states, independent random candidates \
         ({count} x {dim}):\n\
         [precise]   compensated: {exact_full}/{states} states with a 64/64 identical set\n\
         [precise]   f32        : {approx_overlap} of {} entries right ({:.2}/64 per state)",
        states * 64,
        approx_overlap as f64 / states as f64
    );
    assert_eq!(exact_full, states, "compensated mode lost a top-64 entry");

    // Part B: the failure mode that matters. Every candidate is the same base
    // vector plus a 5e-4 relative perturbation, so the whole pool lands in a
    // ~1e-5 wide band of dm_abs with ~1e-8 between neighbours: above the
    // compensated error (~1e-9 absolute) and below the f32 error (~1e-7). This
    // is the near-tie situation the sampler actually hits on a running model.
    for scale in [5.0e-4f64, 3.0e-4, 1.5e-4] {
        fx.keys = cluster_keys(count, dim, scale, 0x7064_1000 + (scale * 1e6) as u64);
        gpu.upload(&fx.batch()).expect("upload");
        let (exact_full, exact_overlap, approx_overlap) =
            top64_sweep(&mut gpu, &fx, dim, states, 0x2000_0000 + (scale * 1e6) as u64);
        println!(
            "[precise] top-64, candidates clustered to {scale:.0e} relative ({states} states):\n\
             [precise]   compensated: {exact_overlap} of {} entries right, {exact_full}/{states} \
             states 64/64\n\
             [precise]   f32        : {approx_overlap} of {} entries right ({:.2}/64 per state)",
            states * 64,
            states * 64,
            approx_overlap as f64 / states as f64
        );
        // At this spacing the pool is a near-tie band: the boundary gap is a few
        // nanounits of dm_abs, at the f32 input-rounding floor itself, so one
        // entry of 6400 is the most either mode may lose.
        assert!(
            exact_overlap + 1 >= states * 64,
            "compensated lost {} of {} top-64 entries at {scale:.0e}",
            states * 64 - exact_overlap,
            states * 64
        );
        assert!(
            exact_overlap >= approx_overlap,
            "f32 beat the compensated mode at {scale:.0e}: {approx_overlap} vs {exact_overlap}"
        );
    }
}

/// Keys that are all one base vector perturbed by `scale` relative noise,
/// normalised, interleaved.
fn cluster_keys(count: usize, dim: usize, scale: f64, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut base = Vec::with_capacity(dim * 2);
    push_unit_complex(&mut rng, dim, &mut base);
    let mut out = Vec::with_capacity(count * dim * 2);
    let mut noise = Vec::with_capacity(dim * 2);
    for _ in 0..count {
        noise.clear();
        push_unit_complex(&mut rng, dim, &mut noise);
        let cand: Vec<f64> = base
            .iter()
            .zip(noise.iter())
            .map(|(b, n)| *b as f64 + scale * *n as f64)
            .collect();
        let norm2: f64 = cand.iter().map(|v| v * v).sum();
        let s = 1.0 / norm2.sqrt();
        for v in cand {
            out.push((v * s) as f32);
        }
    }
    out
}

/// Runs `states` random steps and compares the top-64 by `dm_abs` with the f64
/// reference. Returns `(states where the compensated set is exactly 64/64,
/// entries the compensated set got right, entries the f32 set got right)`.
fn top64_sweep(
    gpu: &mut GpuScorer,
    fx: &Fixture,
    dim: usize,
    states: usize,
    seed: u64,
) -> (usize, usize, usize) {
    let mut exact_full = 0usize;
    let mut exact_overlap = 0usize;
    let mut approx_overlap = 0usize;
    for s in 0..states {
        let st = StepFixture::new(dim, seed + s as u64 * 7919);
        let want: Vec<f64> = (0..fx.count).map(|c| dm_reference(fx, &st, c)).collect();
        let want_top = top64_of(&want);

        gpu.set_precise(true);
        let exact = gpu.run(&st.input()).expect("precise run");
        gpu.set_precise(false);
        let approx = gpu.run(&st.input()).expect("approximate run");

        let exact_top = top64(&exact.dm_abs);
        if exact_top == want_top {
            exact_full += 1;
        }
        exact_overlap += exact_top
            .iter()
            .filter(|i| want_top.binary_search(i).is_ok())
            .count();
        approx_overlap += top64(&approx.dm_abs)
            .iter()
            .filter(|i| want_top.binary_search(i).is_ok())
            .count();
    }
    (exact_full, exact_overlap, approx_overlap)
}

#[test]
fn precise_is_deterministic() {
    let (count, dim) = (37usize, 64usize);
    let fx = Fixture::new(count, dim, 0x0de7_0011);
    let st = StepFixture::new(dim, 0x0de7_0022);

    let Some(mut gpu) = gpu_or_skip(count, dim) else {
        return;
    };
    gpu.upload(&fx.batch()).expect("upload");
    gpu.set_precise(true);
    assert!(gpu.precise(), "the compensated pipeline is unavailable");

    let first = gpu.run(&st.input()).expect("first precise run");
    let second = gpu.run(&st.input()).expect("second precise run");

    assert_eq!(bits(&first.dm_abs), bits(&second.dm_abs));
    assert_eq!(bits(&first.padic_dot), bits(&second.padic_dot));
    assert_eq!(bits(&first.raw_fit), bits(&second.raw_fit));
    assert_eq!(bits(&first.bridge_sim), bits(&second.bridge_sim));
    assert_eq!(bits(&first.neg_dot), bits(&second.neg_dot));
    assert_eq!(bits(&first.neg_padic_dot), bits(&second.neg_padic_dot));
    assert_eq!(bits(&first.gpcc_sim), bits(&second.gpcc_sim));

    // Switching modes and back must not change the compensated result either:
    // both pipelines share the candidate buffer.
    gpu.set_precise(false);
    let _ = gpu.run(&st.input()).expect("approximate run");
    gpu.set_precise(true);
    let third = gpu.run(&st.input()).expect("third precise run");
    assert_eq!(bits(&first.dm_abs), bits(&third.dm_abs));
    assert_eq!(bits(&first.gpcc_sim), bits(&third.gpcc_sim));
    println!("[precise] two compensated runs are bit-identical, and a mode switch in between changes nothing");
}

#[test]
fn precise_costs_little() {
    let (count, dim) = (4305usize, 2048usize);
    let fx = Fixture::new(count, dim, 0x0c05_4305);
    let st = StepFixture::new(dim, 0x0c05_2048);
    let want = reference_all(&fx, &st);

    let Some(mut gpu) = gpu_or_skip(count, dim) else {
        return;
    };
    gpu.upload(&fx.batch()).expect("upload");

    // Full 4305 x 7 matrix, both modes, against the f64 reference.
    gpu.set_precise(false);
    let approx = gpu.run(&st.input()).expect("approximate run");
    gpu.set_precise(true);
    let exact = gpu.run(&st.input()).expect("precise run");
    println!("[precise] full {count} x 7 matrix:");
    print_error_table("[precise] f32", &approx, &want);
    print_error_table("[precise] compensated", &exact, &want);

    // Polaris ramps its clocks for a few hundred ms; warm both modes on wall time.
    let warm = std::time::Instant::now();
    let mut warmups = 0u32;
    while warm.elapsed() < std::time::Duration::from_millis(400) {
        gpu.set_precise(false);
        gpu.run(&st.input()).expect("warmup");
        gpu.set_precise(true);
        gpu.run(&st.input()).expect("warmup");
        warmups += 1;
    }

    // Interleaved A/B samples so a clock drift hits both modes equally.
    const ITERS: usize = 20;
    let mut ms_approx = Vec::with_capacity(ITERS);
    let mut ms_precise = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        gpu.set_precise(false);
        let t = std::time::Instant::now();
        std::hint::black_box(gpu.run(&st.input()).expect("timed approximate run"));
        ms_approx.push(t.elapsed().as_secs_f64() * 1000.0);

        gpu.set_precise(true);
        let t = std::time::Instant::now();
        std::hint::black_box(gpu.run(&st.input()).expect("timed precise run"));
        ms_precise.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let ms_a = median(&mut ms_approx);
    let ms_p = median(&mut ms_precise);

    // Per candidate per pass: 4 complex tensors * 8 B + 2 real tensors * 4 B.
    let bytes = count as f64 * dim as f64 * 40.0;
    let gbs = |ms: f64| bytes / (ms / 1000.0) / 1e9;
    println!(
        "[precise] run() {count} x {dim}, median of {ITERS} interleaved single calls \
         ({warmups} warmup pairs):\n\
         [precise]   f32          {ms_a:.3} ms   {:.1} GB/s\n\
         [precise]   compensated  {ms_p:.3} ms   {:.1} GB/s\n\
         [precise]   ratio        {:.2}x",
        gbs(ms_a),
        gbs(ms_p),
        ms_p / ms_a
    );
    // Timing is reported, not asserted (one GPU, one noisy driver path); only a
    // number that means "the kernel did not run" fails.
    assert!(ms_a > 0.05 && ms_p > 0.05, "timing looks like a no-op");
}

// ---------------------------------------------------------------------------
// 10. compensated accumulation: GpuKeys::set_precise
// ---------------------------------------------------------------------------

#[test]
fn gpukeys_precise_matches_reference() {
    let cases = [(777usize, 256usize, "777x256"), (37, 63, "37x63 odd dim")];
    for (count, dim, label) in cases {
        let keys = keys_fixture(count, dim, 0x9c0d_e001 + count as u64);
        let state = state_fixture(dim, 0x9c0d_e002 + dim as u64);
        let want = keys_reference(&keys, &state, count, dim);

        let Some(mut gpu) = gpukeys_or_skip(count, dim) else {
            return;
        };
        gpu.upload(&keys).expect("upload");

        assert!(!gpu.precise(), "scan must default to the plain kernel");
        let approx = gpu.run(&state).expect("plain scan");
        let (approx_rel, _) = assert_matches(&format!("{label} f32"), &approx, &want);

        gpu.set_precise(true);
        assert!(gpu.precise(), "{label}: compensated scan is unavailable");
        let exact = gpu.run(&state).expect("compensated scan");
        let (exact_rel, exact_abs) = assert_matches(&format!("{label} precise"), &exact, &want);

        println!(
            "{label}: {count} oscillators x {dim}, scan max rel f32 {approx_rel:.3e} -> \
             compensated {exact_rel:.3e} (max abs {exact_abs:.3e})"
        );
        assert!(
            exact_rel <= 1.0e-7,
            "{label}: compensated scan max relative error {exact_rel:e} is above 1e-7"
        );
    }
}



