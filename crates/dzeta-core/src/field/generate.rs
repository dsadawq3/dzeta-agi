//! `forward()`: the generation half of the field.
//!
//! Port of `token_field.h:422-1474`. Every constant, clamp, floor and
//! multiplication order is the reference's, including the hoisting of the
//! step-invariant candidate statics (the reference computes those once for the
//! whole loop; each hoisted expression is written exactly like the inline one
//! it replaced, so the scores are bit-identical).
//!
//! Determinism: every parallel section either partitions a read-only input
//! into independently computed items (`into_par_iter().map(..).collect()`,
//! which preserves index order) or writes disjoint slices, so the result never
//! depends on the worker count. The reference's gate conditions are kept
//! verbatim (`threads > 1 && dim >= parallel_min && …`), so the same work is
//! parallel in the port as in C++.
//!
//! The reference indexes `dim` entries of vectors that are `dim` long on a
//! well-formed model. Where a malformed model could be shorter, the span is
//! clamped: on real models the arithmetic is unchanged.

use std::cmp::Ordering;

use rayon::prelude::*;

use crate::cx::Cx;
use crate::hash::stable_hash;
use crate::tokens::{
    append_query_runs, is_structural_token, is_subword_continuation, subword_surface,
    tokenize_query,
};

use super::{ContextPrototype, TokenOscillator};

/// Marker for "score the oscillator, not one of its prototypes".
pub(crate) const NO_PROTOTYPE: usize = usize::MAX;
/// `long_pen[33]` in the reference.
const LONG_PEN_LEN: usize = 33;
/// Bounded generation memory (`recently_generated`) and lexical tail.
const RECENT_LIMIT: usize = 32;
const TAIL_LIMIT: usize = 6;

/// One scored `(oscillator, prototype)` pair.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    score: f64,
    oscillator: usize,
    prototype: usize,
}

/// Everything about a candidate that does not move during the loop.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CandidateStatic {
    pub(crate) oscillator: usize,
    pub(crate) prototype: usize,
    padic_norm: f64,
    negative_key_norm: f64,
    negative_padic_norm: f64,
    reliability: f64,
    prompt_specificity: f64,
    differential_drive: f64,
    route_gain: f64,
    anti_template: f64,
    subspace_penalty: f64,
    attractor_pressure: f64,
    delta_fit: f64,
    anchor_fit: f64,
    axis_best: f64,
    /// `0.84*anchor_fit + 0.16*anchor_padic_fit`.
    anchor_mix84: f64,
    /// `0.82*anchor_fit + 0.18*anchor_padic_fit`.
    anchor_mix82: f64,
    /// `0.68*delta_fit + 0.32*delta_padic_fit`.
    delta_mix68: f64,
    /// `0.45*prompt_fit + 0.25*prompt_padic_fit`.
    prompt_mix: f64,
    /// `|<key, corpus centre>|`, the conditional-contrast reference.
    center_fit: f64,
}

/// Fast-weight state saved before the transient Hebbian update.
struct SavedOscillator {
    index: usize,
    query: Vec<Cx>,
    transition: Vec<Cx>,
    proto_queries: Vec<Vec<Cx>>,
    proto_transitions: Vec<Vec<Cx>>,
}

/// One prompt axis (a token, a bigram or the whole text), deflated.
struct PromptAxis {
    field: Vec<Cx>,
    padic: Vec<f64>,
    weight: f64,
}

/// Read-only inputs of the static fill pass.
struct StaticContext<'a> {
    oscs: &'a [TokenOscillator],
    has_interference: bool,
    di: f64,
    prompt_trace: &'a [Cx],
    prompt_padic_trace: &'a [f64],
    prompt_delta: &'a [Cx],
    prompt_padic_delta: &'a [f64],
    attractor_center: &'a [Cx],
    attractor_padic_center: &'a [f64],
    attractor_basis: &'a [Vec<Cx>],
    attractor_padic_basis: &'a [Vec<f64>],
    prompt_axes: &'a [PromptAxis],
    prompt_anchor_field: &'a [Cx],
    prompt_anchor_padic: &'a [f64],
}

/// Read-only inputs of one per-step scoring pass.
/// Per-candidate scalars that the scorer needs. They are the only part of the
/// scoring loop that touches the candidate vectors, so an accelerator can fill
/// them instead of the CPU (see `candidate_dots`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CandidateDots {
    pub dm_abs: f64,
    pub padic_dot: f64,
    pub raw_fit: f64,
    pub bridge_fit: f64,
    pub neg_dot: f64,
    pub neg_padic_dot: f64,
}

struct ScoreContext<'a> {
    oscs: &'a [TokenOscillator],
    statics: &'a [CandidateStatic],
    recent: &'a [String],
    active_tail: &'a [u64],
    routed_fp: &'a [Cx],
    routed_padic: &'a [f64],
    counter_routed_fp: &'a [Cx],
    routed_fp_norm: f64,
    routed_padic_norm: f64,
    dim: usize,
    has_interference: bool,
    beta_eff: f64,
    contrast_floor: f64,
    contrastive_strength: f64,
    dd_coeff: f64,
    sens_coeff: f64,
    long_pen: &'a [f64; LONG_PEN_LEN],
    run2: usize,
    run3: usize,
    /// `!prompt_anchor_field.empty()` of the reference.
    anchor_present: bool,
    /// Precomputed dots (GPU path); `None` means compute them on the CPU.
    dots: Option<&'a [CandidateDots]>,
}

// ---- candidate accessors (the reference's lambdas) ----------------------

#[inline]
fn prototype_of(oscs: &[TokenOscillator], candidate: Candidate) -> Option<&ContextPrototype> {
    let oscillator = &oscs[candidate.oscillator];
    if candidate.prototype != NO_PROTOTYPE && candidate.prototype < oscillator.prototypes.len() {
        Some(&oscillator.prototypes[candidate.prototype])
    } else {
        None
    }
}

/// Prototype record for `(oscillator, prototype)`, or `None` when the
/// candidate carries `NO_PROTOTYPE`.
#[inline]
pub(crate) fn prototype_vectors<'a>(
    oscillator: &'a TokenOscillator,
    prototype: usize,
) -> Option<&'a ContextPrototype> {
    if prototype != NO_PROTOTYPE && prototype < oscillator.prototypes.len() {
        Some(&oscillator.prototypes[prototype])
    } else {
        None
    }
}

#[inline]
fn candidate_query<'a>(oscs: &'a [TokenOscillator], candidate: Candidate) -> &'a [Cx] {
    match prototype_of(oscs, candidate) {
        Some(prototype) => &prototype.query,
        None => &oscs[candidate.oscillator].query,
    }
}

#[inline]
fn candidate_key<'a>(oscs: &'a [TokenOscillator], candidate: Candidate) -> &'a [Cx] {
    match prototype_of(oscs, candidate) {
        Some(prototype) => &prototype.key,
        None => &oscs[candidate.oscillator].key,
    }
}

#[inline]
fn candidate_padic<'a>(oscs: &'a [TokenOscillator], candidate: Candidate) -> &'a [f64] {
    match prototype_of(oscs, candidate) {
        Some(prototype) => &prototype.padic_signature,
        None => &oscs[candidate.oscillator].padic_signature,
    }
}

#[inline]
fn candidate_transition<'a>(oscs: &'a [TokenOscillator], candidate: Candidate) -> &'a [Cx] {
    match prototype_of(oscs, candidate) {
        Some(prototype) => &prototype.transition,
        None => &oscs[candidate.oscillator].transition,
    }
}

#[inline]
fn candidate_negative_key<'a>(oscs: &'a [TokenOscillator], candidate: Candidate) -> &'a [Cx] {
    match prototype_of(oscs, candidate) {
        Some(prototype) => &prototype.negative_key,
        None => &oscs[candidate.oscillator].negative_key,
    }
}

#[inline]
fn candidate_negative_padic<'a>(oscs: &'a [TokenOscillator], candidate: Candidate) -> &'a [f64] {
    match prototype_of(oscs, candidate) {
        Some(prototype) => &prototype.negative_padic_signature,
        None => &oscs[candidate.oscillator].negative_padic_signature,
    }
}

/// Prototype tails only: an oscillator has no tail of its own in the reference.
#[inline]
fn candidate_tail<'a>(oscs: &'a [TokenOscillator], candidate: Candidate) -> &'a [u64] {
    match prototype_of(oscs, candidate) {
        Some(prototype) => &prototype.context_tail,
        None => &[],
    }
}

// ---- small helpers -----------------------------------------------------

/// Appends the query-space runs of an emitted token to the active tail.
fn push_active_token(active_tail: &mut Vec<u64>, token: &str) {
    let mut runs: Vec<String> = Vec::new();
    append_query_runs(token, &mut runs);
    for run in &runs {
        if run.len() <= 1 {
            continue;
        }
        active_tail.push(stable_hash(run));
    }
    if active_tail.len() > TAIL_LIMIT {
        let excess = active_tail.len() - TAIL_LIMIT;
        active_tail.drain(..excess);
    }
}

/// Longest consecutive suffix of `recent` satisfying `W[n-i] == W[n-i-p]`.
fn periodic_run(recent: &[String], period: usize) -> usize {
    let n = recent.len();
    let mut run = 0usize;
    let mut i = 1usize;
    while i + period <= n {
        if recent[n - i] == recent[n - i - period] {
            run += 1;
            i += 1;
        } else {
            break;
        }
    }
    run
}

fn sort_candidates_desc(candidates: &mut [Candidate]) {
    candidates.sort_unstable_by(|left, right| {
        right.score.partial_cmp(&left.score).unwrap_or(Ordering::Equal)
    });
}

/// Stable variant, the one the sampler ranks with.
fn stable_sort_candidates_desc(candidates: &mut [Candidate]) {
    candidates.sort_by(|left, right| {
        right.score.partial_cmp(&left.score).unwrap_or(Ordering::Equal)
    });
}

/// Saves the fast-weight fields of one oscillator (first save wins).
fn save_oscillator(saved: &mut Vec<SavedOscillator>, oscs: &[TokenOscillator], index: usize) {
    if saved.iter().any(|entry| entry.index == index) {
        return;
    }
    let oscillator = &oscs[index];
    saved.push(SavedOscillator {
        index,
        query: oscillator.query.clone(),
        transition: oscillator.transition.clone(),
        proto_queries: oscillator
            .prototypes
            .iter()
            .map(|prototype| prototype.query.clone())
            .collect(),
        proto_transitions: oscillator
            .prototypes
            .iter()
            .map(|prototype| prototype.transition.clone())
            .collect(),
    });
}

/// Seed one prompt axis, deflated against the corpus geometry.
fn push_prompt_axis(
    field: &super::Field,
    axis_text: &str,
    weight: f64,
    center: &[Cx],
    padic_center: &[f64],
    basis: &[Vec<Cx>],
    padic_basis: &[Vec<f64>],
    axes: &mut Vec<PromptAxis>,
) {
    let mut axis = PromptAxis {
        field: Vec::new(),
        padic: Vec::new(),
        weight,
    };
    field.seed_weyl_transform_into(axis_text, &mut axis.field, &mut axis.padic, true, true);
    super::Field::remove_attractor_projection(&mut axis.field, center);
    super::Field::remove_attractor_projection_real(&mut axis.padic, padic_center);
    super::Field::remove_attractor_subspace_projection(&mut axis.field, basis);
    super::Field::remove_attractor_subspace_projection_real(&mut axis.padic, padic_basis);
    axes.push(axis);
}

// ---- static fill -------------------------------------------------------

fn fill_static(ctx: &StaticContext<'_>, mut entry: CandidateStatic) -> CandidateStatic {
    let candidate = Candidate {
        score: 0.0,
        oscillator: entry.oscillator,
        prototype: entry.prototype,
    };
    let oscs = ctx.oscs;
    let key = candidate_key(oscs, candidate);
    let padic = candidate_padic(oscs, candidate);
    let negative_key = candidate_negative_key(oscs, candidate);
    let negative_padic_sig = candidate_negative_padic(oscs, candidate);

    let mut padic_norm_value = 0.0;
    for value in padic {
        padic_norm_value += value * value;
    }
    entry.padic_norm = padic_norm_value;

    let mut negative_key_norm = 0.0;
    for value in negative_key {
        negative_key_norm += super::Field::complex_norm(*value);
    }
    entry.negative_key_norm = negative_key_norm;

    let mut negative_padic_norm = 0.0;
    for value in negative_padic_sig {
        negative_padic_norm += value * value;
    }
    entry.negative_padic_norm = negative_padic_norm;

    let oscillator = &oscs[entry.oscillator];
    let observations = oscillator.observations.max(1) as f64;
    // Structural tokens are fully exempt from the frequency prior: syntax glue
    // is frequent BECAUSE it is structural.
    let structural_candidate = is_structural_token(&oscillator.token);
    let count_prior = if structural_candidate {
        1.0
    } else {
        1.0 / (1.0 + 0.02 * observations.sqrt())
    };
    entry.reliability = oscillator.strength * count_prior / (1.0 + oscillator.error_ema);

    entry.center_fit = if !ctx.attractor_center.is_empty() {
        super::Field::normalized_complex_similarity(ctx.attractor_center, key)
    } else {
        0.0
    };

    let prompt_fit = if ctx.has_interference {
        super::Field::normalized_complex_similarity(ctx.prompt_trace, key)
    } else {
        0.0
    };
    let prompt_padic_fit = if ctx.has_interference {
        super::Field::normalized_cosine(ctx.prompt_padic_trace, padic).max(0.0)
    } else {
        0.0
    };
    let delta_fit = if ctx.has_interference && !ctx.prompt_delta.is_empty() {
        super::Field::normalized_complex_similarity(ctx.prompt_delta, key)
    } else {
        0.0
    };
    let delta_padic_fit = if ctx.has_interference && !ctx.prompt_padic_delta.is_empty() {
        super::Field::normalized_cosine(ctx.prompt_padic_delta, padic).max(0.0)
    } else {
        0.0
    };
    let attractor_fit = if ctx.has_interference {
        entry.center_fit
    } else {
        0.0
    };
    let attractor_padic_fit = if ctx.has_interference && !ctx.attractor_padic_center.is_empty() {
        0.5 + 0.5 * super::Field::normalized_cosine(ctx.attractor_padic_center, padic)
    } else {
        0.0
    };
    let attractor_mode_fit = if ctx.has_interference && !ctx.attractor_basis.is_empty() {
        super::Field::complex_subspace_pressure(key, ctx.attractor_basis)
    } else {
        0.0
    };
    let attractor_padic_mode_fit =
        if ctx.has_interference && !ctx.attractor_padic_basis.is_empty() {
            super::Field::real_subspace_pressure(padic, ctx.attractor_padic_basis)
        } else {
            0.0
        };
    let attractor_pressure = (0.42 * attractor_fit
        + 0.16 * attractor_padic_fit
        + 0.31 * attractor_mode_fit
        + 0.11 * attractor_padic_mode_fit)
        .clamp(0.0, 1.0);

    let anchor_fit = if ctx.has_interference && !ctx.prompt_anchor_field.is_empty() {
        super::Field::normalized_complex_similarity(ctx.prompt_anchor_field, key)
    } else {
        0.0
    };
    let anchor_padic_fit = if ctx.has_interference && !ctx.prompt_anchor_padic.is_empty() {
        super::Field::normalized_cosine(ctx.prompt_anchor_padic, padic).max(0.0)
    } else {
        0.0
    };

    let mut axis_best = 0.0f64;
    let mut axis_mean = 0.0f64;
    if ctx.has_interference && !ctx.prompt_axes.is_empty() {
        for axis in ctx.prompt_axes {
            let axis_field = super::Field::normalized_complex_similarity(&axis.field, key);
            let axis_padic = super::Field::normalized_cosine(&axis.padic, padic).max(0.0);
            let axis_score = axis.weight * (0.88 * axis_field + 0.12 * axis_padic);
            axis_best = axis_best.max(axis_score);
            axis_mean += axis_score;
        }
        axis_mean /= ctx.prompt_axes.len() as f64;
    }
    let axis_drive = if ctx.has_interference {
        (axis_best - 0.72 * axis_mean - 0.42 * attractor_pressure).max(0.0)
    } else {
        0.0
    };

    entry.prompt_specificity = (0.40 * prompt_fit
        + 0.16 * prompt_padic_fit
        + 0.28 * delta_fit
        + 0.08 * delta_padic_fit
        + 0.34 * axis_drive
        + 0.32 * anchor_fit
        + 0.10 * anchor_padic_fit
        - 0.62 * attractor_fit
        - 0.18 * attractor_padic_fit)
        .max(0.0);
    entry.delta_mix68 = 0.68 * delta_fit + 0.32 * delta_padic_fit;
    entry.differential_drive = if ctx.has_interference {
        (entry.delta_mix68.max(axis_drive) - 0.35 * attractor_pressure).max(0.0)
    } else {
        0.0
    };
    entry.route_gain = if ctx.has_interference {
        (0.25 + 26.0 * ctx.di * entry.prompt_specificity).clamp(0.30, 4.60)
    } else {
        1.0
    };
    // The conditional-contrast drive owns centre suppression; anti_template
    // only trims.
    entry.anti_template = if ctx.has_interference {
        (1.18 - (0.40 + 0.80 * ctx.di) * attractor_pressure).clamp(0.45, 1.18)
    } else {
        1.0
    };
    entry.subspace_penalty = if ctx.has_interference {
        (1.0 - (0.86 + 2.85 * ctx.di) * attractor_mode_fit
            - (0.16 + 1.05 * ctx.di) * attractor_padic_mode_fit)
            .clamp(0.25, 1.0)
    } else {
        1.0
    };
    entry.attractor_pressure = attractor_pressure;
    entry.delta_fit = delta_fit;
    entry.anchor_fit = anchor_fit;
    entry.axis_best = axis_best;
    entry.anchor_mix84 = 0.84 * anchor_fit + 0.16 * anchor_padic_fit;
    entry.anchor_mix82 = 0.82 * anchor_fit + 0.18 * anchor_padic_fit;
    entry.prompt_mix = 0.45 * prompt_fit + 0.25 * prompt_padic_fit;
    entry
}

// ---- per-step scoring --------------------------------------------------

/// One candidate's score for this step, or `-1.0` when it is hard-banned.
/// Candidate-side dot products, on the CPU or already produced by the GPU.
fn candidate_dots(ctx: &ScoreContext<'_>, k: usize) -> CandidateDots {
    if let Some(dots) = ctx.dots {
        return dots[k];
    }
    candidate_dots_cpu(ctx, k)
}

/// Exact f64 dots for one candidate, ignoring any precomputed (GPU) values.
fn candidate_dots_cpu(ctx: &ScoreContext<'_>, k: usize) -> CandidateDots {
    let cs = &ctx.statics[k];
    let candidate = Candidate {
        score: 0.0,
        oscillator: cs.oscillator,
        prototype: cs.prototype,
    };
    let key = candidate_key(ctx.oscs, candidate);
    let span = ctx.dim.min(key.len()).min(ctx.routed_fp.len());
    let dm_abs = crate::simd::conj_dot(&key[..span], &ctx.routed_fp[..span]).abs();
    let padic = candidate_padic(ctx.oscs, candidate);
    let padic_span = ctx.dim.min(padic.len()).min(ctx.routed_padic.len());
    let padic_dot = crate::simd::dot_real(&ctx.routed_padic[..padic_span], &padic[..padic_span]);
    let raw_fit = if ctx.has_interference {
        let counter_span = ctx
            .dim
            .min(key.len())
            .min(ctx.counter_routed_fp.len());
        crate::simd::conj_dot(&ctx.counter_routed_fp[..counter_span], &key[..counter_span])
            .abs()
            .clamp(0.0, 1.0)
    } else {
        0.0
    };
    let bridge_fit = super::Field::projected_bridge_similarity(
        ctx.routed_fp,
        candidate_transition(ctx.oscs, candidate),
        candidate_query(ctx.oscs, candidate),
    );
    let negative = candidate_negative_key(ctx.oscs, candidate);
    let negative_span = ctx.dim.min(negative.len()).min(ctx.routed_fp.len());
    let neg_dot = crate::simd::conj_dot(&ctx.routed_fp[..negative_span], &negative[..negative_span])
        .abs();
    let negative_padic = candidate_negative_padic(ctx.oscs, candidate);
    let negative_padic_span = ctx
        .dim
        .min(negative_padic.len())
        .min(ctx.routed_padic.len());
    let neg_padic_dot = crate::simd::dot_real(
        &ctx.routed_padic[..negative_padic_span],
        &negative_padic[..negative_padic_span],
    );
    CandidateDots {
        dm_abs,
        padic_dot,
        raw_fit,
        bridge_fit,
        neg_dot,
        neg_padic_dot,
    }
}

/// Cosine from a raw dot product, matching the reference `cosine_cached`:
/// clamped to [-1, 1] with the 1e-30 norm floor.
#[inline]
fn cosine_from_dot(dot: f64, left_norm: f64, right_norm: f64) -> f64 {
    if left_norm <= 1.0e-30 || right_norm <= 1.0e-30 {
        return 0.0;
    }
    (dot / (left_norm * right_norm).sqrt()).clamp(-1.0, 1.0)
}

/// Similarity from a raw complex dot magnitude (`complex_similarity_cached`).
#[inline]
fn similarity_from_dot_abs(dot_abs: f64, left_norm: f64, right_norm: f64) -> f64 {
    if left_norm <= 1.0e-30 || right_norm <= 1.0e-30 {
        return 0.0;
    }
    (dot_abs / (left_norm * right_norm).sqrt()).clamp(0.0, 1.0)
}

fn score_candidate(ctx: &ScoreContext<'_>, k: usize) -> f64 {
    let dots = candidate_dots(ctx, k);
    score_with_dots(ctx, k, dots)
}

/// The scoring formula for one candidate, given its dots.
fn score_with_dots(ctx: &ScoreContext<'_>, k: usize, dots: CandidateDots) -> f64 {
    let statics = ctx.statics;
    let cs = &statics[k];
    let oscs = ctx.oscs;
    let token = &oscs[cs.oscillator].token;

    // Strict repetition ban for the last 10 tokens (except short words).
    let mut strictly_banned = false;
    let mut repetition_penalty = 1.0f64;
    if !ctx.recent.is_empty() {
        for (r, generated) in ctx.recent.iter().enumerate() {
            if generated != token {
                continue;
            }
            let distance = ctx.recent.len() - r;
            if distance <= 10 && token.len() > 3 {
                strictly_banned = true;
                break;
            }
            let dist_ld = distance as f64;
            // Short tokens keep the smooth formula at every distance: they are
            // never hard-banned, and switching them to the long tail would
            // punish an OLDER occurrence harder than a recent one across the
            // 10 -> 11 seam. Long tokens are banned through distance 10, so for
            // them the long tail starts monotonically at 0.45.
            let penalty = if distance <= 10 || token.len() <= 3 {
                0.08 + 0.92 * (1.0 - 1.0 / dist_ld)
            } else {
                ctx.long_pen[distance]
            };
            repetition_penalty = repetition_penalty.min(penalty);
        }
    }
    if strictly_banned {
        return -1.0;
    }

    // Bigram/trigram cycle damping: fires only when a full period already
    // exists in the window AND this candidate would extend it.
    let rec_n = ctx.recent.len();
    let mut cycle_penalty = 1.0f64;
    let structural_token = is_structural_token(token);
    let cycle_beta = if structural_token { 1.20 } else { 0.35 };
    if structural_token && rec_n > 0 {
        // Occupancy guard: broken ping-pong dodges the consecutive-cycle
        // detector, so structural flooding decays past 3 in the last 12.
        let occ_window = rec_n.min(12);
        let mut recent_count = 0usize;
        for r in (rec_n - occ_window)..rec_n {
            if ctx.recent[r] == *token {
                recent_count += 1;
            }
        }
        if recent_count > 3 {
            cycle_penalty *= 0.5_f64.powf((recent_count - 3) as f64);
        }
    }
    let cycle2_token = if rec_n >= 2 {
        Some(&ctx.recent[rec_n - 2])
    } else {
        None
    };
    let cycle3_token = if rec_n >= 3 {
        Some(&ctx.recent[rec_n - 3])
    } else {
        None
    };
    if let Some(cycle2) = cycle2_token {
        if ctx.run2 >= 2 && token == cycle2 {
            let cycles = (ctx.run2 as f64 + 1.0) / 2.0;
            cycle_penalty /= 1.0 + cycle_beta * cycles * cycles;
        }
    }
    if let Some(cycle3) = cycle3_token {
        if ctx.run3 >= 3 && token == cycle3 {
            let cycles = (ctx.run3 as f64 + 1.0) / 3.0;
            cycle_penalty /= 1.0 + cycle_beta * cycles * cycles;
        }
    }
    let rep_total = (repetition_penalty * cycle_penalty).max(1.0e-4);

    let candidate = Candidate {
        score: 0.0,
        oscillator: cs.oscillator,
        prototype: cs.prototype,
    };
    let abs_dm = dots.dm_abs;
    let padic_match =
        0.5 + 0.5 * cosine_from_dot(dots.padic_dot, ctx.routed_padic_norm, cs.padic_norm);
    let lexical_match = super::Field::tail_overlap(ctx.active_tail, candidate_tail(oscs, candidate));
    let raw_state_fit = dots.raw_fit;
    let transported_fit = if ctx.has_interference {
        abs_dm.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let differential_sensitivity = if ctx.has_interference {
        (transported_fit - raw_state_fit + 0.22 * cs.delta_fit
            - 0.24 * cs.attractor_pressure)
            .max(0.0)
    } else {
        0.0
    };
    // Conditional-contrast drive (half-PMI): the raw fit is discounted by the
    // fit to the global corpus centre, so a token wins by fitting THIS context
    // better than contexts in general. Ramped off at di=0.
    let conditional_drive = if ctx.has_interference {
        abs_dm * (1.0 - ctx.beta_eff * cs.center_fit).max(ctx.contrast_floor)
    } else {
        abs_dm
    };
    let field_drive = if ctx.has_interference {
        conditional_drive.max(ctx.dd_coeff * cs.differential_drive)
    } else {
        conditional_drive
    };
    let context_gate = if ctx.has_interference {
        (0.10 + 1.50 * lexical_match + 1.15 * cs.prompt_specificity).clamp(0.30, 2.10)
    } else {
        0.40 + 0.90 * lexical_match
    };
    let bridge_fit = dots.bridge_fit;
    let negative_spectral = similarity_from_dot_abs(
        dots.neg_dot,
        ctx.routed_fp_norm,
        cs.negative_key_norm,
    );
    let negative_padic = 0.5
        + 0.5
            * cosine_from_dot(
                dots.neg_padic_dot,
                ctx.routed_padic_norm,
                cs.negative_padic_norm,
            );
    let collision = (0.78 * negative_spectral + 0.22 * negative_padic).clamp(0.0, 1.0);
    let contrastive_penalty = (1.0 - ctx.contrastive_strength * collision).clamp(0.12, 1.0);
    let sensitivity_gain = if ctx.has_interference {
        (0.58 + ctx.sens_coeff * differential_sensitivity).clamp(0.30, 2.35)
    } else {
        1.0
    };
    let prompt_axis_signal = if ctx.has_interference {
        cs.axis_best
            .max(cs.anchor_mix82)
            .max(cs.delta_mix68)
            .max(cs.prompt_mix + 0.30 * lexical_match)
    } else {
        1.0
    };
    let prompt_axis_gate = if ctx.has_interference {
        (0.06 + 1.85 * prompt_axis_signal + 0.55 * differential_sensitivity
            - 0.38 * cs.attractor_pressure)
            .clamp(0.20, 1.75)
    } else {
        1.0
    };
    let anchor_gate = if ctx.has_interference && ctx.anchor_present {
        (0.05 + 2.15 * cs.anchor_mix84 + 0.35 * differential_sensitivity
            - 0.22 * cs.attractor_pressure)
            .clamp(0.20, 1.85)
    } else {
        1.0
    };
    let context_specificity_gate = if ctx.has_interference {
        (0.08 + 3.20 * lexical_match + 0.72 * differential_sensitivity
            + 0.34 * cs.anchor_fit
            - 0.18 * cs.attractor_pressure)
            .clamp(0.20, 1.85)
    } else {
        1.0
    };

    field_drive
        * (0.70 + 0.30 * padic_match)
        * (0.75 + 0.25 * bridge_fit)
        * cs.reliability
        * context_gate
        * contrastive_penalty
        * cs.route_gain
        * cs.anti_template
        * sensitivity_gain
        * cs.subspace_penalty
        * prompt_axis_gate
        * anchor_gate
        * context_specificity_gate
        * rep_total
}


// ---- Feynman rollout ---------------------------------------------------

/// Three-step lookahead in phase space for one of the top candidates.
fn rollout_one(
    field: &super::Field,
    raw: &[Candidate],
    fp: &[Cx],
    prompt_trace: &[Cx],
    recent: &[String],
    index: usize,
    successor_limit: usize,
) -> f64 {
    let dim = field.dim;
    let oscs = &field.oscs;
    let candidate = raw[index];
    let mut path_action = 0.0;
    let mut discount = 1.0;

    let query_1 = candidate_query(oscs, candidate);
    let bridged_1 = super::Field::apply_bridge(fp, candidate_transition(oscs, candidate));
    let mut sim_fp = fp.to_vec();
    for j in 0..dim.min(sim_fp.len()) {
        let trace_j = prompt_trace.get(j).copied().unwrap_or(Cx::ZERO);
        let query_j = query_1.get(j).copied().unwrap_or(Cx::ZERO);
        let bridged_j = bridged_1.get(j).copied().unwrap_or(Cx::ZERO);
        sim_fp[j] = 0.38 * query_j + 0.40 * bridged_j + 0.22 * trace_j;
    }
    if field.dimension_interference > 0.0 {
        let oscillator = &oscs[candidate.oscillator];
        field.apply_dimensional_interference(
            &oscillator.token,
            &oscillator.padic_signature,
            &mut sim_fp,
        );
    }
    super::Field::normalize_complex(&mut sim_fp);

    // Ban-consistent lookahead: the rollout must not reward continuations the
    // real scorer would ban.
    let mut sim_hist: [Option<&str>; 3] = [Some(oscs[candidate.oscillator].token.as_str()), None, None];
    let mut sim_count = 1usize;
    let rec_n = recent.len();

    for h in 0..2usize {
        let mut best_next_score = 0.0;
        let mut best_next = 0usize;
        let mut have_filtered = false;
        let mut best_any_score = 0.0;
        let mut best_any = 0usize;

        for t in 0..successor_limit {
            let next_cand = Candidate {
                score: 0.0,
                oscillator: raw[t].oscillator,
                prototype: raw[t].prototype,
            };
            let next_key = candidate_key(oscs, next_cand);
            let span = dim.min(sim_fp.len()).min(next_key.len());
            let dm_val = crate::simd::conj_dot(&sim_fp[..span], &next_key[..span]).abs();
            if dm_val > best_any_score {
                best_any_score = dm_val;
                best_any = t;
            }

            let successor_token = &oscs[raw[t].oscillator].token;
            let mut repeats = false;
            for si in 0..sim_count {
                if let Some(history) = sim_hist[si] {
                    if successor_token.as_str() == history {
                        repeats = true;
                        break;
                    }
                }
            }
            if !repeats {
                let horizon = 9 - h;
                let mut j = 1usize;
                while j <= horizon && j <= rec_n {
                    if successor_token == &recent[rec_n - j] {
                        repeats = true;
                        break;
                    }
                    j += 1;
                }
            }
            let mut scored = dm_val;
            if repeats {
                if successor_token.len() > 3 {
                    continue;
                }
                scored *= 0.5;
            }
            if scored > best_next_score {
                best_next_score = scored;
                best_next = t;
                have_filtered = true;
            }
        }
        if !have_filtered {
            // Every successor was a banned repeat: keep the best one so the
            // simulation can continue, at the same halved credit.
            best_next = best_any;
            best_next_score = best_any_score * 0.5;
        }

        let next_best = Candidate {
            score: 0.0,
            oscillator: raw[best_next].oscillator,
            prototype: raw[best_next].prototype,
        };
        let query_next = candidate_query(oscs, next_best);
        let bridged_next =
            super::Field::apply_bridge(&sim_fp, candidate_transition(oscs, next_best));
        for j in 0..dim.min(sim_fp.len()) {
            let trace_j = prompt_trace.get(j).copied().unwrap_or(Cx::ZERO);
            let query_j = query_next.get(j).copied().unwrap_or(Cx::ZERO);
            let bridged_j = bridged_next.get(j).copied().unwrap_or(Cx::ZERO);
            sim_fp[j] = 0.38 * query_j + 0.40 * bridged_j + 0.22 * trace_j;
        }
        if field.dimension_interference > 0.0 {
            let oscillator = &oscs[next_best.oscillator];
            field.apply_dimensional_interference(
                &oscillator.token,
                &oscillator.padic_signature,
                &mut sim_fp,
            );
        }
        super::Field::normalize_complex(&mut sim_fp);
        if sim_count < 3 {
            sim_hist[sim_count] = Some(oscs[next_best.oscillator].token.as_str());
            sim_count += 1;
        }

        discount *= 0.70;
        path_action += discount * best_next_score;
    }

    let path_gate = 0.45 + 1.25 * path_action;
    candidate.score * path_gate
}

/// Lateral inhibition of one row against every earlier row.
fn inhibit_one(
    raw: &[Candidate],
    queries: &[&[Cx]],
    norms: &[f64],
    row: usize,
    dim: usize,
) -> Candidate {
    let mut candidate = raw[row];
    let mut score = candidate.score;
    let query = queries[row];
    for u in 0..row {
        let other = queries[u];
        let span = dim.min(query.len()).min(other.len());
        let cross = crate::simd::conj_dot(&query[..span], &other[..span]);
        let n1 = norms[row];
        let n2 = norms[u];
        let sim = cross.re.max(0.0) / ((n1 * n2).sqrt() + 1e-30);
        score -= 0.3 * sim * candidate.score;
    }
    candidate.score = score;
    candidate
}

// ---- forward -----------------------------------------------------------

impl super::Field {
    /// Generates at most `max_tokens` tokens continuing `text`.
    pub fn forward(&mut self, text: &str, max_tokens: usize) -> String {
        let dim = self.dim;
        let di = self.dimension_interference;
        let has_interference = di > 0.0;
        let thread_count = self.thread_count;
        let parallel_min = self.parallel_min_dimensions;
        let temperature = self.generation_temperature;
        let contrast_floor = self.contrast_floor;
        let contrastive_strength = self.contrastive_strength;
        let beta_eff = self.contrast_beta * (di / 0.25).clamp(0.0, 1.0);
        let dd_coeff = 0.16 + 1.85 * di;
        let sens_coeff = 7.0 * di;
        let can_parallel = thread_count > 1 && dim >= parallel_min;
        let mut profile = crate::profile::Profile::new();
        let mut lap = std::time::Instant::now();

        // ---- phase 1: seed, prompt resonance, traces -------------------
        let (mut fp, mut current_padic) = self.seed_weyl_transform(text, true);
        let mut out = String::new();
        let mut recently_generated: Vec<String> = Vec::new();

        // Long-tail repetition penalty table: the short-range formula returns
        // ~0.996 at distance 11, so period-11+ loops used to be nearly free.
        // pen(11)=0.45, pen(16)=0.68, pen(24)=0.87, pen(32)=0.95.
        let mut long_pen = [0.0f64; LONG_PEN_LEN];
        for d in 11..=32usize {
            long_pen[d] = 1.0 - 0.55 * (-((d as f64) - 11.0) / 9.0).exp();
        }

        let mut saved_oscs: Vec<SavedOscillator> = Vec::new();

        super::Field::normalize_complex(&mut fp);
        self.inject_prompt_resonance(text, &mut fp, &mut current_padic);
        super::Field::normalize_complex(&mut fp);
        let prompt_trace: Vec<Cx> = fp.clone();
        let prompt_padic_trace: Vec<f64> = current_padic.clone();

                lap = profile.lap("seed", lap);
// ---- phase 2: corpus geometry ----------------------------------
        // The corpus geometry depends only on the learned vectors, so it is
        // cached until `learn()`/`load_model()` bumps the revision. This is
        // what makes a batch of prompts (one model, many `forward` calls)
        // pay for it once instead of once per prompt.
        let geometry = self.geometry_snapshot(di);
        let attractor_center: Vec<Cx> = geometry.center;
        let attractor_padic_center: Vec<f64> = geometry.padic_center;
        let attractor_basis: Vec<Vec<Cx>> = geometry.basis;
        let attractor_padic_basis: Vec<Vec<f64>> = geometry.padic_basis;

        let mut prompt_delta: Vec<Cx> = prompt_trace.clone();
        let mut prompt_padic_delta: Vec<f64> = prompt_padic_trace.clone();
        if has_interference {
            super::Field::remove_attractor_projection(&mut prompt_delta, &attractor_center);
            super::Field::remove_attractor_projection_real(
                &mut prompt_padic_delta,
                &attractor_padic_center,
            );
            super::Field::remove_attractor_subspace_projection(&mut prompt_delta, &attractor_basis);
            super::Field::remove_attractor_subspace_projection_real(
                &mut prompt_padic_delta,
                &attractor_padic_basis,
            );
        }

                lap = profile.lap("geometry", lap);
// ---- phase 3: prompt axes --------------------------------------
        let mut prompt_axes: Vec<PromptAxis> = Vec::new();
        if has_interference {
            let prompt_tokens = tokenize_query(text);
            prompt_axes.reserve(prompt_tokens.len() * 2 + 1);
            for i in 0..prompt_tokens.len() {
                if prompt_tokens[i].len() > 1 {
                    let weight = ((prompt_tokens[i].len() as f64) / 6.0).clamp(0.65, 1.65);
                    push_prompt_axis(
                        self,
                        &prompt_tokens[i],
                        weight,
                        &attractor_center,
                        &attractor_padic_center,
                        &attractor_basis,
                        &attractor_padic_basis,
                        &mut prompt_axes,
                    );
                }
                if i > 0 && prompt_tokens[i - 1].len() > 1 && prompt_tokens[i].len() > 1 {
                    let bigram = format!("{} {}", prompt_tokens[i - 1], prompt_tokens[i]);
                    push_prompt_axis(
                        self,
                        &bigram,
                        1.35,
                        &attractor_center,
                        &attractor_padic_center,
                        &attractor_basis,
                        &attractor_padic_basis,
                        &mut prompt_axes,
                    );
                }
            }
            push_prompt_axis(
                self,
                text,
                1.0,
                &attractor_center,
                &attractor_padic_center,
                &attractor_basis,
                &attractor_padic_basis,
                &mut prompt_axes,
            );
        }

                lap = profile.lap("axes", lap);
// ---- phase 4: prompt anchor field ------------------------------
        let mut prompt_anchor_field: Vec<Cx> = Vec::new();
        let mut prompt_anchor_padic: Vec<f64> = Vec::new();
        if has_interference {
            self.build_prompt_anchor_field(
                text,
                &attractor_center,
                &attractor_padic_center,
                &attractor_basis,
                &attractor_padic_basis,
                &mut prompt_anchor_field,
                &mut prompt_anchor_padic,
            );
        }
        let anchor_present = !prompt_anchor_field.is_empty();

                lap = profile.lap("anchor", lap);
// ---- phase 5: lexical state ------------------------------------
        let mut active_tail: Vec<u64> = super::Field::lexical_tail(text);
        let mut previous_oscillator_index = usize::MAX;
        let mut previous_prototype_index = NO_PROTOTYPE;
        let mut previous_fp: Vec<Cx> = fp.clone();

                lap = profile.lap("lexical", lap);
// ---- phase 6: candidate statics --------------------------------
        let mut base: Vec<CandidateStatic> = Vec::with_capacity(self.oscs.len());
        for (i, oscillator) in self.oscs.iter().enumerate() {
            if !Self::generation_candidate_token(&oscillator.token) {
                continue;
            }
            if is_subword_continuation(&oscillator.token) {
                continue;
            }
            let prototypes = oscillator.prototypes.len().max(1);
            for p in 0..prototypes {
                base.push(CandidateStatic {
                    oscillator: i,
                    prototype: if oscillator.prototypes.is_empty() {
                        NO_PROTOTYPE
                    } else {
                        p
                    },
                    ..CandidateStatic::default()
                });
            }
        }
        let statics: Vec<CandidateStatic> = {
            let context = StaticContext {
                oscs: &self.oscs,
                has_interference,
                di,
                prompt_trace: &prompt_trace,
                prompt_padic_trace: &prompt_padic_trace,
                prompt_delta: &prompt_delta,
                prompt_padic_delta: &prompt_padic_delta,
                attractor_center: &attractor_center,
                attractor_padic_center: &attractor_padic_center,
                attractor_basis: &attractor_basis,
                attractor_padic_basis: &attractor_padic_basis,
                prompt_axes: &prompt_axes,
                prompt_anchor_field: &prompt_anchor_field,
                prompt_anchor_padic: &prompt_anchor_padic,
            };
            let parallel_candidates =
                can_parallel && base.len() >= thread_count.saturating_mul(2);
            if parallel_candidates {
                base.into_par_iter()
                    .map(|entry| fill_static(&context, entry))
                    .collect()
            } else {
                base.into_iter()
                    .map(|entry| fill_static(&context, entry))
                    .collect()
            }
        };

                lap = profile.lap("statics", lap);
// ---- phase 8..12: generation loop ------------------------------
        for s in 0..max_tokens {
            // -- per-step phase rotation
            let dim_workers = self.effective_thread_count(dim);
            if dim_workers > 1 {
                fp.par_iter_mut().take(dim).enumerate().for_each(|(z, value)| {
                    let theta = s as f64 * 0.005 * (1.0 + z as f64 * 0.1);
                    let (st, ct) = theta.sin_cos();
                    *value *= Cx::new(ct, st);
                });
            } else {
                for (z, value) in fp.iter_mut().take(dim).enumerate() {
                    let theta = s as f64 * 0.005 * (1.0 + z as f64 * 0.1);
                    let (st, ct) = theta.sin_cos();
                    *value *= Cx::new(ct, st);
                }
            }

            let mut routed_fp: Vec<Cx> = fp.clone();
            let mut routed_padic: Vec<f64> = current_padic.clone();
            let mut counter_routed_fp: Vec<Cx> = fp.clone();
            if has_interference {
                self.apply_prompt_hamiltonian_transport(
                    &mut routed_fp,
                    &mut routed_padic,
                    &prompt_delta,
                    &prompt_padic_delta,
                    s,
                    1.0,
                );
                let mut counter_padic: Vec<f64> = current_padic.clone();
                self.apply_prompt_hamiltonian_transport(
                    &mut counter_routed_fp,
                    &mut counter_padic,
                    &prompt_delta,
                    &prompt_padic_delta,
                    s,
                    -1.0,
                );
            }

            let mut routed_fp_norm = 0.0;
            for j in 0..dim.min(routed_fp.len()) {
                routed_fp_norm += super::Field::complex_norm(routed_fp[j]);
            }
            let mut routed_padic_norm = 0.0;
            for value in routed_padic.iter() {
                routed_padic_norm += value * value;
            }

            let run2 = periodic_run(&recently_generated, 2);
            let run3 = periodic_run(&recently_generated, 3);

            let parallel_candidates =
                can_parallel && statics.len() >= thread_count.saturating_mul(2);
            // Filled by the GPU path when it is enabled; `None` keeps the
            // scalar CPU loop authoritative.
            let gpu_dots = self.try_gpu_dots(
                &statics,
                &routed_fp,
                &counter_routed_fp,
                &fp,
                &routed_padic,
            );
            let precomputed_dots: Option<&[CandidateDots]> = gpu_dots.as_deref();
            let context = ScoreContext {
                    oscs: &self.oscs,
                    statics: &statics,
                    recent: &recently_generated,
                    active_tail: &active_tail,
                    routed_fp: &routed_fp,
                    routed_padic: &routed_padic,
                    counter_routed_fp: &counter_routed_fp,
                    routed_fp_norm,
                    routed_padic_norm,
                    dim,
                    has_interference,
                    beta_eff,
                    contrast_floor,
                    contrastive_strength,
                    dd_coeff,
                    sens_coeff,
                    long_pen: &long_pen,
                    run2,
                    run3,
                    anchor_present,
                    dots: precomputed_dots,
            };
            let candidate_scores: Vec<f64> = if parallel_candidates {
                (0..statics.len())
                    .into_par_iter()
                    .map(|k| score_candidate(&context, k))
                    .collect()
            } else {
                (0..statics.len())
                    .map(|k| score_candidate(&context, k))
                    .collect()
            };

            let mut candidate_scores = candidate_scores;
            // GPU dots are computed from f32 storage, so near-ties can be
            // decided differently than on the f64 CPU path. Re-score the
            // shortlist with exact CPU dots: the ranking is still the GPU's,
            // but the winner is decided on exact numbers.
            if gpu_dots.is_some() {
                let shortlist = shortlist_top(&candidate_scores, RERANK_SHORTLIST);
                for &k in &shortlist {
                    let exact = candidate_dots_cpu(&context, k);
                    candidate_scores[k] = score_with_dots(&context, k, exact);
                }
            }
            let mut raw: Vec<Candidate> = Vec::with_capacity(statics.len());
            for (k, score) in candidate_scores.iter().enumerate() {
                if *score > 1e-12 {
                    raw.push(Candidate {
                        score: *score,
                        oscillator: statics[k].oscillator,
                        prototype: statics[k].prototype,
                    });
                }
            }
            if raw.is_empty() {
                break;
            }
            sort_candidates_desc(&mut raw);

            // -- Feynman rollout over the top-16
            if raw.len() > 1 {
                let rollout_candidates = raw.len().min(16);
                let successor_limit = raw.len().min(48);
                let rollout_parallel = can_parallel && rollout_candidates > 1;
                let rescored: Vec<f64> = if rollout_parallel {
                    (0..rollout_candidates)
                        .into_par_iter()
                        .map(|c| {
                            rollout_one(
                                self,
                                &raw,
                                &fp,
                                &prompt_trace,
                                &recently_generated,
                                c,
                                successor_limit,
                            )
                        })
                        .collect()
                } else {
                    (0..rollout_candidates)
                        .map(|c| {
                            rollout_one(
                                self,
                                &raw,
                                &fp,
                                &prompt_trace,
                                &recently_generated,
                                c,
                                successor_limit,
                            )
                        })
                        .collect()
                };
                for (c, score) in rescored.into_iter().enumerate() {
                    raw[c].score = score;
                }
                sort_candidates_desc(&mut raw);
            }

            let top_k = raw.len().min(64);
            let mut top_queries: Vec<&[Cx]> = Vec::with_capacity(top_k);
            let mut top_query_norms: Vec<f64> = Vec::with_capacity(top_k);
            for entry in raw.iter().take(top_k) {
                let query = candidate_query(&self.oscs, *entry);
                let mut norm = 0.0;
                for value in query.iter().take(dim) {
                    norm += super::Field::complex_norm(*value);
                }
                top_queries.push(query);
                top_query_norms.push(norm);
            }

            let inhibit_parallel = can_parallel && top_k >= 8;
            let mut inhibited: Vec<Candidate> = if inhibit_parallel {
                (0..top_k)
                    .into_par_iter()
                    .map(|t| inhibit_one(&raw, &top_queries, &top_query_norms, t, dim))
                    .collect()
            } else {
                (0..top_k)
                    .map(|t| inhibit_one(&raw, &top_queries, &top_query_norms, t, dim))
                    .collect()
            };

            if temperature > 0.01 && inhibited.len() > 1 {
                // Inhibition reorders scores, so re-rank before sampling.
                stable_sort_candidates_desc(&mut inhibited);
                let sample_k = inhibited.len().min(16);
                let mut probs = vec![0.0f64; sample_k];
                for i in 0..sample_k {
                    let logit = inhibited[i].score.max(1e-15).ln();
                    probs[i] = (logit / temperature).exp();
                }
                let mut sum_p = 0.0;
                for p in &probs {
                    sum_p += *p;
                }
                let r = self.rng.uniform_below(sum_p);
                let mut running_sum = 0.0;
                let mut chosen = 0usize;
                for i in 0..sample_k {
                    running_sum += probs[i];
                    if r <= running_sum {
                        chosen = i;
                        break;
                    }
                }
                if chosen > 0 {
                    inhibited.swap(0, chosen);
                }
            } else if inhibited.len() > 1 {
                stable_sort_candidates_desc(&mut inhibited);
            }

            let best = inhibited[0];
            let best_i = best.oscillator;

            lap = profile.lap("step_scoring_rollout_inhibit", lap);
            // ---- phase 9: fast weights, Kuramoto + Josephson ------------
            if s > 0 && previous_oscillator_index != usize::MAX {
                save_oscillator(&mut saved_oscs, &self.oscs, previous_oscillator_index);
                let current_key: Vec<Cx> = candidate_key(&self.oscs, best).to_vec();
                let mut trans_step: Vec<Cx> = Vec::new();
                super::Field::spectral_bridge_into(&previous_fp, &current_key, &mut trans_step);
                let prev_index = previous_oscillator_index;
                {
                    let prev = &mut self.oscs[prev_index];
                    let fast_rate = 0.20;
                    let span = dim
                        .min(prev.transition.len())
                        .min(prev.query.len())
                        .min(trans_step.len())
                        .min(current_key.len());
                    for j in 0..span {
                        let transition = prev.transition[j];
                        prev.transition[j] = transition + fast_rate * (trans_step[j] - transition);
                        let query = prev.query[j];
                        prev.query[j] = query + fast_rate * (current_key[j] - query);
                    }
                    super::Field::normalize_complex(&mut prev.transition);
                    super::Field::normalize_complex(&mut prev.query);
                    if previous_prototype_index != NO_PROTOTYPE
                        && previous_prototype_index < prev.prototypes.len()
                    {
                        let proto = &mut prev.prototypes[previous_prototype_index];
                        let span = dim
                            .min(proto.transition.len())
                            .min(proto.query.len())
                            .min(trans_step.len())
                            .min(current_key.len());
                        for j in 0..span {
                            let transition = proto.transition[j];
                            proto.transition[j] =
                                transition + fast_rate * (trans_step[j] - transition);
                            let query = proto.query[j];
                            proto.query[j] = query + fast_rate * (current_key[j] - query);
                        }
                        super::Field::normalize_complex(&mut proto.transition);
                        super::Field::normalize_complex(&mut proto.query);
                    }

                    // Kuramoto-Adler phase locking to the prompt.
                    let eta = 0.14;
                    let kuramoto = |j: usize, value: &mut Cx| {
                        let trace = prompt_trace.get(j).copied().unwrap_or(Cx::ZERO);
                        let held = previous_fp.get(j).copied().unwrap_or(Cx::ZERO);
                        let coupling = trace * (held * *value).conj();
                        let diff = coupling.im.atan2(coupling.re);
                        let (st, ct) = (eta * diff).sin_cos();
                        *value *= Cx::new(ct, st);
                    };
                    if dim_workers > 1 {
                        prev.transition
                            .par_iter_mut()
                            .take(dim)
                            .enumerate()
                            .for_each(|(j, value)| kuramoto(j, value));
                    } else {
                        for (j, value) in prev.transition.iter_mut().take(dim).enumerate() {
                            kuramoto(j, value);
                        }
                    }

                    // Josephson-junction phase lock to the state phase velocity.
                    let g = 0.18;
                    let josephson = |j: usize, value: &mut Cx| {
                        let state = fp.get(j).copied().unwrap_or(Cx::ZERO);
                        let held = previous_fp.get(j).copied().unwrap_or(Cx::ZERO);
                        let state_delta = state * held.conj();
                        let delta_phase = state_delta.im.atan2(state_delta.re);
                        let trans_phase = value.arg();
                        let diff = delta_phase - trans_phase;
                        let (st, ct) = (g * diff.sin()).sin_cos();
                        *value *= Cx::new(ct, st);
                    };
                    if dim_workers > 1 {
                        prev.transition
                            .par_iter_mut()
                            .take(dim)
                            .enumerate()
                            .for_each(|(j, value)| josephson(j, value));
                    } else {
                        for (j, value) in prev.transition.iter_mut().take(dim).enumerate() {
                            josephson(j, value);
                        }
                    }
                    super::Field::normalize_complex(&mut prev.transition);
                }
            }

            previous_oscillator_index = best_i;
            previous_prototype_index = best.prototype;
            previous_fp = fp.clone();

            lap = profile.lap("step_fastweights", lap);
            // ---- emit ------------------------------------------------
            if !is_subword_continuation(&self.oscs[best_i].token) {
                let surface = subword_surface(&self.oscs[best_i].token);
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(surface);
            }
            recently_generated.push(self.oscs[best_i].token.clone());
            if recently_generated.len() > RECENT_LIMIT {
                recently_generated.remove(0);
            }
            push_active_token(&mut active_tail, &self.oscs[best_i].token);

            lap = profile.lap("step_emit", lap);
            // ---- reseed on the grown text -----------------------------
            let prefix = format!("{} {}", text, out);
            let reseeded_on_gpu =
                self.try_gpu_reseed(&prefix, di, &mut fp, &mut current_padic);
            if !reseeded_on_gpu {
                self.seed_weyl_transform_into(&prefix, &mut fp, &mut current_padic, true, true);
            }

            // Quantum prompt anchoring: keep the state trapped in the prompt
            // semantic field.
            let alpha = 0.28 / (1.0 + 0.05 * s as f64);
            for j in 0..dim.min(fp.len()).min(prompt_trace.len()) {
                fp[j] = (1.0 - alpha) * fp[j] + alpha * prompt_trace[j];
            }
            super::Field::normalize_complex(&mut fp);

            lap = profile.lap("step_reseed", lap);
            // ---- phase 10: Gross-Pitaevskii concept condensation -------
            let osc_count = self.oscs.len();
            let dim_workers = self.effective_thread_count(dim);
            let gpcc_parallel = can_parallel && osc_count >= thread_count.saturating_mul(2);
            let attraction_weight: Vec<f64> = if let Some(similarities) = self.try_gpu_gpcc(&fp) {
                gpcc_weights_from_similarities(&self.oscs, &similarities)
            } else if gpcc_parallel {
                (0..osc_count)
                    .into_par_iter()
                    .map(|i| gpcc_weight(&self.oscs[i], &fp, dim))
                    .collect()
            } else {
                (0..osc_count)
                    .map(|i| gpcc_weight(&self.oscs[i], &fp, dim))
                    .collect()
            };
            let mut attracting: Vec<usize> = Vec::new();
            let mut total_attr = 0.0;
            for (i, weight) in attraction_weight.iter().enumerate() {
                if *weight > 0.0 {
                    attracting.push(i);
                    total_attr += *weight;
                }
            }
            let gpu_attraction = self.try_gpu_accumulate(&attraction_weight);
            let used_gpu_attraction = gpu_attraction.is_some();
            let mut concept_attraction: Vec<Cx> =
                gpu_attraction.unwrap_or_else(|| vec![Cx::ZERO; dim]);
            if !used_gpu_attraction && !attracting.is_empty() {
                if dim_workers > 1 {
                    concept_attraction
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(j, slot)| {
                            let mut sum = Cx::ZERO;
                            for i in attracting.iter() {
                                if let Some(key) = self.oscs[*i].key.get(j) {
                                    sum += attraction_weight[*i] * *key;
                                }
                            }
                            *slot = sum;
                        });
                } else {
                    for j in 0..dim {
                        let mut sum = Cx::ZERO;
                        for i in attracting.iter() {
                            if let Some(key) = self.oscs[*i].key.get(j) {
                                sum += attraction_weight[*i] * *key;
                            }
                        }
                        concept_attraction[j] = sum;
                    }
                }
            }
            if total_attr > 0.0 {
                // Condensation is damped under dimensional interference.
                let mu = if has_interference { 0.015 } else { 0.16 };
                super::Field::normalize_complex(&mut concept_attraction);
                if has_interference {
                    super::Field::remove_attractor_projection(
                        &mut concept_attraction,
                        &attractor_center,
                    );
                    super::Field::remove_attractor_subspace_projection(
                        &mut concept_attraction,
                        &attractor_basis,
                    );
                }
                for j in 0..dim.min(fp.len()).min(concept_attraction.len()) {
                    fp[j] = (1.0 - mu) * fp[j] + mu * concept_attraction[j];
                }
                super::Field::normalize_complex(&mut fp);
            }

            lap = profile.lap("step_gpcc", lap);
            // ---- phase 11: braiding, attractor deflection, NLSE --------
            if has_interference {
                self.apply_conformal_braiding(&mut fp);
            }
            if has_interference {
                super::Field::remove_attractor_projection(&mut fp, &attractor_center);
                super::Field::remove_attractor_subspace_projection(&mut fp, &attractor_basis);
                super::Field::remove_attractor_projection_real(
                    &mut current_padic,
                    &attractor_padic_center,
                );
                super::Field::remove_attractor_subspace_projection_real(
                    &mut current_padic,
                    &attractor_padic_basis,
                );

                // Cross-dimensional mixing, then cubic NLSE self-focusing.
                let oscillator = &self.oscs[best_i];
                self.apply_dimensional_interference(
                    &oscillator.token,
                    &oscillator.padic_signature,
                    &mut fp,
                );

                let norm_entropy = super::Field::calculate_normalized_entropy(&fp);
                let kappa = 0.22 * (1.0 - 0.5 * norm_entropy);
                for j in 0..dim.min(fp.len()) {
                    let value = fp[j];
                    fp[j] = value + kappa * super::Field::complex_norm(value) * value;
                }
                super::Field::normalize_complex(&mut fp);
            }
        }

        let _ = profile.lap("step_braiding_nlse", lap);
        // ---- phase 12: roll back the transient fast weights ------------
        for saved in saved_oscs {
            let oscillator = &mut self.oscs[saved.index];
            oscillator.query = saved.query;
            oscillator.transition = saved.transition;
            for (p, query) in saved.proto_queries.into_iter().enumerate() {
                if p < oscillator.prototypes.len() {
                    oscillator.prototypes[p].query = query;
                }
            }
            for (p, transition) in saved.proto_transitions.into_iter().enumerate() {
                if p < oscillator.prototypes.len() {
                    oscillator.prototypes[p].transition = transition;
                }
            }
        }
        profile.report(max_tokens, out.len());
        out
    }
}

/// One oscillator's condensation weight against the current state.
impl super::Field {
    /// Corpus centre and deflation subspace for the current field revision.
    fn geometry_snapshot(&mut self, dimension_interference: f64) -> super::GeometryCache {
        if let Some(cache) = &self.geometry_cache {
            if cache.revision == self.revision
                && cache.dim == self.dim
                && cache.dimension_interference == dimension_interference
            {
                return cache.clone();
            }
        }
        let mut center = Vec::new();
        let mut padic_center = Vec::new();
        self.build_attractor_center(&mut center, &mut padic_center);
        let mut basis = Vec::new();
        let mut padic_basis = Vec::new();
        if dimension_interference > 0.0 {
            self.build_attractor_subspace(&center, &padic_center, &mut basis, &mut padic_basis);
        }
        let cache = super::GeometryCache {
            revision: self.revision,
            dimension_interference,
            dim: self.dim,
            center,
            padic_center,
            basis,
            padic_basis,
        };
        self.geometry_cache = Some(cache.clone());
        cache
    }
}

/// How many candidates the GPU shortlist is re-scored for on the CPU.
const RERANK_SHORTLIST: usize = 64;

/// Indices of the `count` highest scores, descending (ties by index).
fn shortlist_top(scores: &[f64], count: usize) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..scores.len()).filter(|&k| scores[k] > 1.0e-12).collect();
    indices.sort_unstable_by(|&left, &right| {
        scores[right]
            .partial_cmp(&scores[left])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.cmp(&right))
    });
    indices.truncate(count);
    indices
}

/// Same weights as [`gpcc_weight`], from precomputed similarities (GPU path).
fn gpcc_weights_from_similarities(
    oscs: &[TokenOscillator],
    similarities: &[f64],
) -> Vec<f64> {
    let mut weights = vec![0.0; oscs.len()];
    for (i, oscillator) in oscs.iter().enumerate() {
        if oscillator.token.len() <= 1
            || is_structural_token(&oscillator.token)
            || is_subword_continuation(&oscillator.token)
        {
            continue;
        }
        let similarity = similarities.get(i).copied().unwrap_or(0.0).max(0.0) as f64;
        if similarity > 0.04 {
            weights[i] = similarity * oscillator.strength / (1.0 + oscillator.error_ema);
        }
    }
    weights
}

fn gpcc_weight(oscillator: &TokenOscillator, fp: &[Cx], dim: usize) -> f64 {
    // Structural tokens stay out of concept condensation: their keys are
    // context anchors, not concepts.
    if oscillator.token.len() <= 1
        || is_structural_token(&oscillator.token)
        || is_subword_continuation(&oscillator.token)
    {
        return 0.0;
    }
    let span = dim.min(oscillator.key.len()).min(fp.len());
    let dot = crate::simd::conj_dot(&oscillator.key[..span], &fp[..span]);
    let similarity = dot.re.max(0.0);
    if similarity > 0.04 {
        similarity * oscillator.strength / (1.0 + oscillator.error_ema)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::super::Field;
    use super::*;

    /// Deterministic pseudo-trained oscillator: unit key/query/transition in
    /// both the complex and the p-adic channel, with hard-negative memory.
    fn seed_oscillator(
        field: &mut Field,
        token: &str,
        observations: usize,
        strength: f64,
        error_ema: f64,
        seed: f64,
    ) -> usize {
        field.embed_tokens(&[token.to_string()]);
        let index = *field.token_index.get(token).expect("token registered");
        let dim = field.dim;
        let oscillator = &mut field.oscs[index];
        oscillator.observations = observations;
        oscillator.strength = strength;
        oscillator.error_ema = error_ema;
        for j in 0..dim {
            let angle = seed + j as f64 * 0.37;
            let re = (angle * 1.7).sin();
            let im = (angle * 0.9 + 0.4).cos();
            oscillator.key[j] = Cx::new(re, im);
            oscillator.query[j] = Cx::new(im, re * 0.5 + 0.25);
            oscillator.transition[j] = Cx::new(0.5 * re, -0.5 * im);
            oscillator.negative_key[j] = Cx::new(0.15 * im, -0.2 * re);
            oscillator.padic_signature[j] = (angle * 2.3).sin();
            oscillator.query_padic_signature[j] = (angle * 1.1 + 0.6).cos();
            oscillator.negative_padic_signature[j] = 0.3 * (angle * 0.7).sin();
        }
        Field::normalize_complex(&mut oscillator.key);
        Field::normalize_complex(&mut oscillator.query);
        Field::normalize_complex(&mut oscillator.transition);
        Field::normalize_complex(&mut oscillator.negative_key);
        Field::normalize_real(&mut oscillator.padic_signature);
        Field::normalize_real(&mut oscillator.query_padic_signature);
        Field::normalize_real(&mut oscillator.negative_padic_signature);
        index
    }

    /// One extra context prototype with a lexical tail, so prototype routing
    /// and `tail_overlap` are exercised for real.
    fn seed_prototype(field: &mut Field, token: &str, seed: f64, tail: &[&str]) {
        let index = *field.token_index.get(token).expect("token registered");
        let dim = field.dim;
        let mut prototype = ContextPrototype::default();
        prototype.observations = 3;
        prototype.error_ema = 0.25;
        prototype.context_tail = tail.iter().map(|entry| stable_hash(entry)).collect();
        for j in 0..dim {
            let angle = seed + j as f64 * 0.29;
            let re = (angle * 1.3).sin();
            let im = (angle * 0.7 + 0.3).cos();
            prototype.key.push(Cx::new(im, re));
            prototype.query.push(Cx::new(re, im * 0.5));
            prototype.transition.push(Cx::new(0.6 * re, 0.6 * im));
            prototype.negative_key.push(Cx::new(0.1 * im, 0.1 * re));
            prototype.padic_signature.push((angle * 1.9).cos());
            prototype.query_padic_signature.push((angle * 1.4 + 0.2).sin());
            prototype.negative_padic_signature.push(0.2 * (angle * 0.5).cos());
        }
        Field::normalize_complex(&mut prototype.key);
        Field::normalize_complex(&mut prototype.query);
        Field::normalize_complex(&mut prototype.transition);
        Field::normalize_real(&mut prototype.padic_signature);
        Field::normalize_real(&mut prototype.query_padic_signature);
        field.oscs[index].prototypes.push(prototype);
    }

    fn seeded_field(threads: usize) -> Field {
        let mut field = Field::new(1024, 64, 7);
        field.set_thread_count(threads);
        // Force the parallel branches on a 64-dim field: the reference gates on
        // `dim >= parallel_min_dimensions`, and the default of 2048 would keep
        // every section serial regardless of `thread_count`.
        field.set_parallel_min_dimensions(1);
        field.set_dimension_interference(0.12);
        for (i, token) in ["alpha", "beta", "gamma", "delta", "epsilon"]
            .iter()
            .enumerate()
        {
            seed_oscillator(
                &mut field,
                token,
                4 + i * 3,
                1.0 + 0.5 * i as f64,
                0.1 + 0.05 * i as f64,
                0.11 + 0.29 * i as f64,
            );
        }
        seed_prototype(&mut field, "gamma", 1.37, &["alpha", "beta"]);
        field
    }

    #[test]
    fn forward_is_deterministic_across_thread_counts() {
        let mut serial = seeded_field(1);
        let mut parallel = seeded_field(4);
        serial.set_generation_temperature(0.30);
        parallel.set_generation_temperature(0.30);
        let before_words = *serial.rng.state_words().0;
        let before_index = serial.rng.state_words().1;

        let first = serial.forward("alpha beta", 6);
        assert!(!first.is_empty(), "forward produced nothing");
        assert_eq!(first, parallel.forward("alpha beta", 6));

        // The RNG stream advanced (sampling draws once per emitted token), and
        // the second call is still bit-identical between worker counts even
        // though it starts from a moved generator.
        let after_words = *serial.rng.state_words().0;
        let after_index = serial.rng.state_words().1;
        assert_ne!(
            (after_words, after_index),
            (before_words, before_index),
            "sampling never touched the shared generator"
        );

        let second = serial.forward("alpha beta", 6);
        assert_eq!(second, parallel.forward("alpha beta", 6));
        assert_ne!(
            (*serial.rng.state_words().0, serial.rng.state_words().1),
            (after_words, after_index)
        );
    }

    #[test]
    fn forward_rolls_back_transient_fast_weights() {
        let mut field = seeded_field(2);
        field.set_generation_temperature(0.0);
        let before = field.oscs.clone();

        let out = field.forward("alpha beta gamma", 5);
        assert!(!out.is_empty());
        assert!(out.split(' ').count() >= 2, "out = {out:?}");
        assert_eq!(before, field.oscs, "fast weights leaked into the model");
    }

    #[test]
    fn zero_max_tokens_returns_empty_and_touches_nothing() {
        let mut field = seeded_field(2);
        field.set_generation_temperature(0.5);
        let before = field.oscs.clone();
        assert_eq!(field.forward("alpha beta", 0), "");
        assert_eq!(before, field.oscs);
    }

    #[test]
    fn empty_field_returns_empty_without_panicking() {
        let mut field = Field::new(1024, 64, 7);
        field.set_generation_temperature(0.4);
        assert_eq!(field.forward("nothing here", 8), "");
        assert_eq!(field.size(), 0);

        // Interference on, still nothing to emit and no panic on the empty
        // attractor centre/subspace.
        field.set_dimension_interference(0.15);
        assert_eq!(field.forward("nothing here", 8), "");
    }

    #[test]
    fn zero_temperature_takes_the_argmax_without_drawing() {
        let mut field = seeded_field(1);
        field.set_generation_temperature(0.0);
        let before_words = *field.rng.state_words().0;
        let before_index = field.rng.state_words().1;

        let out = field.forward("alpha beta", 5);
        assert!(!out.is_empty());
        // Temperature 0 must not consume the sampler's generator at all.
        assert_eq!(*field.rng.state_words().0, before_words);
        assert_eq!(field.rng.state_words().1, before_index);

        // Pure argmax is repeatable, so the same field yields the same string.
        let mut twin = seeded_field(1);
        twin.set_generation_temperature(0.0);
        assert_eq!(out, twin.forward("alpha beta", 5));
    }

    #[test]
    fn interference_off_path_still_generates() {
        let build = |threads: usize| {
            let mut field = Field::new(1024, 64, 11);
            field.set_thread_count(threads);
            field.set_parallel_min_dimensions(1);
            field.set_dimension_interference(0.0);
            field.set_generation_temperature(0.30);
            for (i, token) in ["red", "apple", "green", "leaf"].iter().enumerate() {
                seed_oscillator(
                    &mut field,
                    token,
                    3 + i * 2,
                    1.0 + 0.25 * i as f64,
                    0.15,
                    0.21 + 0.37 * i as f64,
                );
            }
            field
        };
        let mut serial = build(1);
        let mut parallel = build(3);
        let out = serial.forward("red apple", 4);
        assert!(!out.is_empty());
        // The pure-drive baseline (di = 0) must be worker-count independent too.
        assert_eq!(out, parallel.forward("red apple", 4));
        assert_eq!(serial.oscs, parallel.oscs);
    }
}
