//! Training half of `impl Field`: `learn()`, oscillator consolidation and
//! contrastive hard negatives.
//!
//! Reference: `token_field.h:264-420` (`learn`) and `token_field.h:3460-3703`
//! (`update_oscillator`, `update_contrastive_negatives`).
//!
//! Three properties of the reference are load-bearing and are kept verbatim:
//!
//! * Training projections live in QUERY-TOKEN SPACE. `learn` runs the same
//!   lowercased alnum stream through the same multi-scale wave kernel that
//!   `forward()` uses, so a learned key is directly comparable with an
//!   inference-time state. Building them from the raw `tokenize_code` stream
//!   (case-sensitive, `##` twins and punctuation shifting every position)
//!   made learned keys statistically independent of inference states.
//! * Learning is surprise-gated. A context the memory already predicts moves
//!   it by the floor rate (consolidation), a genuinely novel context may learn
//!   at up to 1.6x base rate.
//! * Hard negatives are chosen under a total order, so the same state yields
//!   the same negatives for any worker count.

use std::cmp::Ordering;

use rayon::prelude::*;

use crate::code_memory::tokenize_code;
use crate::cx::Cx;
use crate::field_state::{field_token_wave, FieldWaveAccumulator};
use crate::threads::range_partition;
use crate::tokens::{append_query_runs, is_structural_token, is_subword_continuation};

/// `std::clamp` with the reference's call shape. The reference is undefined
/// behaviour when `floor > ceiling`; the defined reading is the ordered
/// interval, which is identical for every reachable knob value
/// (`surprise_floor` is capped at 1.0 by its setter).
#[inline]
fn gate_clamp(value: f64, floor: f64, ceiling: f64) -> f64 {
    value.clamp(floor.min(ceiling), floor.max(ceiling))
}

/// Prefix projection of the query-space stream (`learn`'s `FieldProjection`).
struct FieldProjection {
    ampl: Vec<Cx>,
    padic: Vec<f64>,
}

impl FieldProjection {
    fn empty() -> Self {
        FieldProjection {
            ampl: Vec::new(),
            padic: Vec::new(),
        }
    }
}

/// One contrastive candidate (`update_contrastive_negatives`' `HardNegative`).
struct HardNegative {
    score: f64,
    oscillator: usize,
    prototype: usize,
}

/// Sentinel for "the candidate scored the oscillator's own key, not a
/// prototype" (`std::numeric_limits<std::size_t>::max()`).
const NO_PROTOTYPE: usize = usize::MAX;

impl super::Field {
    /// Trains on one text.
    ///
    /// Texts shorter than three lexical tokens only register oscillators: a
    /// 1-2 token line has no context to bind, and training it against a
    /// degenerate `context == current` pair pulls unrelated oscillators
    /// together.
    pub fn learn(&mut self, text: &str) {
        // Learned vectors changed: invalidate the GPU candidate cache.
        self.revision = self.revision.wrapping_add(1);
        let tokens = tokenize_code(text, text.len().min(2048));
        if tokens.len() < 3 {
            self.embed_tokens(&tokens);
            return;
        }
        self.embed_tokens(&tokens);
        let train_tokens = tokens.len().min(128);

        // Query-space runs and the absolute prefix length BEFORE each lexical
        // token. A `##` twin contributes no query runs, so its prefix pair is
        // equal and it can never become a training target.
        let mut query_runs: Vec<String> = Vec::with_capacity(train_tokens);
        let mut query_prefix = vec![0usize; train_tokens + 1];
        for i in 0..train_tokens {
            query_prefix[i] = query_runs.len();
            if is_subword_continuation(&tokens[i]) {
                continue;
            }
            append_query_runs(&tokens[i], &mut query_runs);
        }
        query_prefix[train_tokens] = query_runs.len();
        let query_count = query_runs.len();
        if query_count == 0 {
            return;
        }

        // Prefix signatures accumulate sequentially (cheap): one wave push and
        // one snapshot per query token. Index 0 of `projections` stays empty,
        // exactly like the reference's `query_count + 1` sized vector.
        let width = self.seed_primes.len();
        let mut projections: Vec<FieldProjection> =
            (0..=query_count).map(|_| FieldProjection::empty()).collect();
        let mut signatures: Vec<Vec<f64>> = vec![Vec::new(); query_count];
        {
            let mut accumulator = FieldWaveAccumulator::new(width);
            let mut wave = vec![0.0f64; width];
            let mut snapshot: Vec<f64> = Vec::new();
            for len in 1..=query_count {
                field_token_wave(&query_runs[len - 1], &mut wave);
                accumulator.push_wave(&wave);
                accumulator.signature_into(&mut snapshot);
                signatures[len - 1].extend_from_slice(&snapshot);
            }
        }

        // The transforms are independent per prefix. With more than one worker
        // each prefix is its own serial work item (the reference passes
        // `allow_parallel = false` there); otherwise one prefix at a time
        // parallelizes internally over dimensions. Both paths are bit-identical
        // because the dither restarts at fixed block boundaries.
        if self.effective_thread_count(query_count) > 1 {
            let field: &Self = self;
            // Order-preserving collect: `projections[i + 1]` gets prefix `i`
            // whatever the worker count.
            let computed: Vec<FieldProjection> = (0..query_count)
                .into_par_iter()
                .map(|index| {
                    let mut projection = FieldProjection::empty();
                    field.seed_weyl_transform_from_signature(
                        &signatures[index],
                        &mut projection.ampl,
                        &mut projection.padic,
                        "",
                        false,
                        false,
                    );
                    projection
                })
                .collect();
            for (index, projection) in computed.into_iter().enumerate() {
                projections[index + 1] = projection;
            }
        } else {
            for len in 1..=query_count {
                let projection = &mut projections[len];
                self.seed_weyl_transform_from_signature(
                    &signatures[len - 1],
                    &mut projection.ampl,
                    &mut projection.padic,
                    "",
                    false,
                    true,
                );
            }
        }

        let update_probability = self.update_probability;
        let update_noise = self.update_noise;
        let mut transition: Vec<Cx> = Vec::new();
        let mut context_tokens: Vec<String> = Vec::new();

        for ti in 0..train_tokens {
            // Absolute query-space prefix lengths strictly before and after
            // this token. STRUCTURAL tokens (punctuation/operators) advance
            // nothing in query space but train deliberately as
            // context-anchored milestones: key == query == the context
            // projection, so ':' is retrievable where it belongs while leaving
            // the state trajectory untouched.
            let context_len = query_prefix[ti];
            let current_len = query_prefix[ti + 1];
            let structural = is_structural_token(&tokens[ti]);
            if self.bad_token(&tokens[ti])
                || context_len == 0
                || (current_len == context_len && !structural)
            {
                self.push_context_token(&mut context_tokens, &tokens[ti]);
                continue;
            }
            let positive_index = match self.token_index.get(tokens[ti].as_str()) {
                Some(index) => *index,
                None => {
                    self.push_context_token(&mut context_tokens, &tokens[ti]);
                    continue;
                }
            };
            let target_len = if structural { context_len } else { current_len };
            if context_len >= projections.len()
                || target_len >= projections.len()
                || projections[context_len].ampl.is_empty()
                || projections[target_len].ampl.is_empty()
            {
                self.push_context_token(&mut context_tokens, &tokens[ti]);
                continue;
            }

            let context_projection = &projections[context_len];
            let current_projection = &projections[target_len];
            if context_projection
                .ampl
                .iter()
                .all(|value| value.abs() < 1.0e-30)
            {
                self.push_context_token(&mut context_tokens, &tokens[ti]);
                continue;
            }

            if update_probability < 1.0 && self.random_unit() > update_probability {
                self.push_context_token(&mut context_tokens, &tokens[ti]);
                continue;
            }

            // The noise is applied to COPIES: the stored projections are the
            // canonical per-prefix states and must not drift between tokens.
            let mut ctx_ampl = context_projection.ampl.clone();
            let mut curr_ampl = current_projection.ampl.clone();
            let mut ctx_padic = context_projection.padic.clone();
            let mut curr_padic = current_projection.padic.clone();

            if update_noise > 0.0 {
                self.add_complex_noise(&mut ctx_ampl, update_noise);
                self.add_complex_noise(&mut curr_ampl, update_noise);
                self.add_real_noise(&mut ctx_padic, update_noise);
                self.add_real_noise(&mut curr_padic, update_noise);
            }

            // Context -> current phase bridge, then consolidate the target
            // oscillator and repel the competitors that match this context
            // more strongly than the true token does.
            Self::spectral_bridge_into(&ctx_ampl, &curr_ampl, &mut transition);
            let tail = Self::context_tail_hashes(&context_tokens);
            let own_match = self.update_oscillator_at(
                positive_index,
                &ctx_ampl,
                &curr_ampl,
                &transition,
                &ctx_padic,
                &curr_padic,
                &tail,
            );
            self.update_contrastive_negatives(positive_index, &ctx_ampl, &ctx_padic, own_match);
            self.push_context_token(&mut context_tokens, &tokens[ti]);
        }
    }

    /// Consolidates one oscillator towards a context and returns how well the
    /// PRE-update memory already predicted it (`|<key, context>|`).
    ///
    /// Takes the oscillator index instead of `&mut self.oscs[i]`: the caller
    /// holds `&mut self` for the noise, bridge and contrastive steps, and the
    /// reference's `update_oscillator(oscs_[i], ...)` aliasing has no Rust
    /// equivalent. Every scalar read from `self` is copied before the
    /// oscillator borrow starts, so `self.oscs[i]` is the only live borrow.
    pub(crate) fn update_oscillator_at(
        &mut self,
        oscillator_index: usize,
        target_key: &[Cx],
        target_query: &[Cx],
        target_transition: &[Cx],
        target_padic: &[f64],
        target_query_padic: &[f64],
        context_tail: &[u64],
    ) -> f64 {
        let dim = self.dim;
        let learning_rate = self.learning_rate;
        let surprise_floor = self.surprise_floor;
        let max_prototypes = self.max_prototypes_per_token;
        if oscillator_index >= self.oscs.len() {
            // The reference would read out of bounds here; a missing target is
            // a no-op and reports "no prediction".
            return 0.0;
        }

        let oscillator = &mut self.oscs[oscillator_index];
        let before_loss = 0.5 * Self::complex_loss(&oscillator.key, target_key)
            + 0.5 * Self::complex_loss(&oscillator.query, target_query);
        // Surprise-gated (delta-rule flavoured) learning: contexts the memory
        // already predicts barely move it, novel contexts learn at full rate.
        let predicted = Self::normalized_complex_similarity(&oscillator.key, target_key);
        let surprise = (1.0 - predicted).clamp(0.0, 1.0);
        // The gate can exceed 1: a frequent token binding a genuinely NOVEL
        // context learns above base rate (cap 1.6), while well-predicted
        // repeats idle at the floor.
        let surprise_gate = gate_clamp(surprise_floor + 1.60 * surprise, surprise_floor, 1.60);
        let rate_base = learning_rate / (1.0 + 0.02 * oscillator.observations as f64).sqrt();
        let rate = if oscillator.observations == 0 {
            1.0
        } else {
            (surprise_gate * rate_base).min(1.0)
        };

        for (slot, target) in oscillator.key.iter_mut().zip(target_key) {
            *slot = (1.0 - rate) * *slot + rate * *target;
        }
        for (slot, target) in oscillator.query.iter_mut().zip(target_query) {
            *slot = (1.0 - rate) * *slot + rate * *target;
        }
        for (slot, target) in oscillator.transition.iter_mut().zip(target_transition) {
            *slot = (1.0 - rate) * *slot + rate * *target;
        }
        for (slot, target) in oscillator.padic_signature.iter_mut().zip(target_padic) {
            *slot = (1.0 - rate) * *slot + rate * *target;
        }
        for (slot, target) in oscillator
            .query_padic_signature
            .iter_mut()
            .zip(target_query_padic)
        {
            *slot = (1.0 - rate) * *slot + rate * *target;
        }
        Self::normalize_complex(&mut oscillator.key);
        Self::normalize_complex(&mut oscillator.query);
        Self::normalize_complex(&mut oscillator.transition);
        Self::normalize_real(&mut oscillator.padic_signature);
        Self::normalize_real(&mut oscillator.query_padic_signature);

        // Best prototype: 0.82 spectral + 0.18 p-adic. `best_match` starts at
        // -1 so any real prototype beats "no prototype".
        let mut best_prototype: Option<usize> = None;
        let mut best_match = -1.0f64;
        for (i, prototype) in oscillator.prototypes.iter().enumerate() {
            let spectral_match = Self::normalized_complex_similarity(&prototype.key, target_key);
            let padic_match =
                0.5 + 0.5 * Self::normalized_cosine(&prototype.padic_signature, target_padic);
            let candidate = 0.82 * spectral_match + 0.18 * padic_match;
            if candidate > best_match {
                best_match = candidate;
                best_prototype = Some(i);
            }
        }

        let mut assigned_loss = before_loss;
        // Reference condition: no prototype at all, or a weak best match while
        // the per-token budget still allows another context.
        let push_new = best_prototype.is_none()
            || (best_match < 0.74 && oscillator.prototypes.len() < max_prototypes);
        if push_new {
            oscillator.prototypes.push(super::ContextPrototype {
                key: target_key.to_vec(),
                query: target_query.to_vec(),
                transition: target_transition.to_vec(),
                padic_signature: target_padic.to_vec(),
                query_padic_signature: target_query_padic.to_vec(),
                negative_key: vec![Cx::ZERO; dim],
                negative_padic_signature: vec![0.0; dim],
                context_tail: context_tail.to_vec(),
                error_ema: before_loss,
                observations: 1,
            });
        } else if let Some(index) = best_prototype {
            let prototype = &mut oscillator.prototypes[index];
            let proto_loss = 0.5 * Self::complex_loss(&prototype.key, target_key)
                + 0.5 * Self::complex_loss(&prototype.query, target_query);
            // Prototype-level credit assignment: the gate follows how well
            // THIS prototype predicts the context, not the top-level key's
            // surprise (the right signal for multi-context tokens).
            let proto_gate =
                gate_clamp(surprise_floor + 1.60 * (1.0 - best_match), surprise_floor, 1.60);
            let proto_rate = if prototype.observations == 0 {
                1.0
            } else {
                (rate_base * 1.25 * proto_gate).min(0.65)
            };
            for (slot, target) in prototype.key.iter_mut().zip(target_key) {
                *slot = (1.0 - proto_rate) * *slot + proto_rate * *target;
            }
            for (slot, target) in prototype.query.iter_mut().zip(target_query) {
                *slot = (1.0 - proto_rate) * *slot + proto_rate * *target;
            }
            for (slot, target) in prototype.transition.iter_mut().zip(target_transition) {
                *slot = (1.0 - proto_rate) * *slot + proto_rate * *target;
            }
            for (slot, target) in prototype.padic_signature.iter_mut().zip(target_padic) {
                *slot = (1.0 - proto_rate) * *slot + proto_rate * *target;
            }
            for (slot, target) in prototype
                .query_padic_signature
                .iter_mut()
                .zip(target_query_padic)
            {
                *slot = (1.0 - proto_rate) * *slot + proto_rate * *target;
            }
            Self::normalize_complex(&mut prototype.key);
            Self::normalize_complex(&mut prototype.query);
            Self::normalize_complex(&mut prototype.transition);
            Self::normalize_real(&mut prototype.padic_signature);
            Self::normalize_real(&mut prototype.query_padic_signature);
            prototype.observations += 1;
            prototype.error_ema = 0.90 * prototype.error_ema + 0.10 * proto_loss;
            // Credited error: the responsible prototype absorbs the error, so
            // multi-context tokens are not billed the mixture loss of contexts
            // their prototypes already separate.
            assigned_loss = before_loss.min(proto_loss);
        }

        oscillator.observations += 1;
        self.total_observations += 1;
        oscillator.error_ema = if oscillator.observations == 1 {
            before_loss
        } else {
            0.92 * oscillator.error_ema + 0.08 * assigned_loss
        };
        oscillator.strength = gate_clamp(
            0.35 + (oscillator.observations as f64).ln_1p() / (1.0 + oscillator.error_ema),
            0.10,
            8.0,
        );
        self.loss_ema = if self.loss_updates == 0 {
            before_loss
        } else {
            0.98 * self.loss_ema + 0.02 * before_loss
        };
        self.loss_updates += 1;
        predicted
    }

    /// Repels the strongest competitors of `positive_index` from a context.
    ///
    /// The scan reads only, so it parallelizes; the candidates are merged in
    /// range order and then totally ordered, so thread count cannot change
    /// which ones are chosen.
    pub(crate) fn update_contrastive_negatives(
        &mut self,
        positive_index: usize,
        target_key: &[Cx],
        target_padic: &[f64],
        own_match: f64,
    ) {
        if self.oscs.len() < 2 {
            return;
        }
        let period = self.contrastive_period;
        if period == 0 {
            // `total % 0` is undefined behaviour in the reference.
            return;
        }
        if period > 1 && self.total_observations % period != 0 {
            return;
        }

        let count = self.oscs.len();
        let margin = self.contrastive_margin;
        let scan_workers = if self.thread_count > 1
            && self.dim >= self.parallel_min_dimensions
            && count >= self.thread_count * 2
        {
            self.thread_count.min(count)
        } else {
            1
        };

        // Scoped so the read-only borrow of `self.oscs` ends before the
        // oscillators are mutated below.
        let mut candidates: Vec<HardNegative> = {
            let oscs = &self.oscs;
            let scan = |begin: usize, end: usize| -> Vec<HardNegative> {
                let mut found: Vec<HardNegative> = Vec::new();
                for i in begin..end {
                    let oscillator = &oscs[i];
                    if i == positive_index || oscillator.observations == 0 {
                        continue;
                    }
                    let has_prototype = !oscillator.prototypes.is_empty();
                    let prototypes = oscillator.prototypes.len().max(1);
                    for p in 0..prototypes {
                        let (key, padic) = if has_prototype {
                            (
                                &oscillator.prototypes[p].key,
                                &oscillator.prototypes[p].padic_signature,
                            )
                        } else {
                            (&oscillator.key, &oscillator.padic_signature)
                        };
                        let spectral_match =
                            Self::normalized_complex_similarity(key, target_key);
                        // Mathematical upper bound: max padic_match is 1.0, so
                        // below this the score cannot reach the margin and the
                        // p-adic dot product is skipped entirely.
                        if 0.84 * spectral_match + 0.16 <= margin {
                            continue;
                        }
                        let padic_match =
                            0.5 + 0.5 * Self::normalized_cosine(padic, target_padic);
                        let score = 0.84 * spectral_match + 0.16 * padic_match;
                        if score > margin {
                            found.push(HardNegative {
                                score,
                                oscillator: i,
                                prototype: if has_prototype { p } else { NO_PROTOTYPE },
                            });
                        }
                    }
                }
                found
            };

            let ranges = range_partition(count, scan_workers);
            if ranges.len() <= 1 {
                let mut found = Vec::with_capacity(count.min(256));
                found.extend(scan(0, count));
                found
            } else {
                // Merged in range order, never in completion order.
                let parts: Vec<Vec<HardNegative>> =
                    ranges.par_iter().map(|&(begin, end)| scan(begin, end)).collect();
                let mut found = Vec::with_capacity(count.min(256));
                for part in parts {
                    found.extend(part);
                }
                found
            }
        };
        if candidates.is_empty() {
            return;
        }

        // Total order: a bare score comparison would let exact ties resolve
        // differently between runs and thread counts.
        candidates.sort_by(|left, right| {
            if left.score != right.score {
                return right.score.partial_cmp(&left.score).unwrap_or(Ordering::Equal);
            }
            if left.oscillator != right.oscillator {
                return left.oscillator.cmp(&right.oscillator);
            }
            left.prototype.cmp(&right.prototype)
        });
        let take = self.max_hard_negatives.min(candidates.len());
        let contrastive_rate = self.contrastive_rate;
        for candidate in candidates.iter().take(take) {
            // Error-driven pressure (perceptron flavour): a competitor that
            // matches this context BETTER than the true token's own memory is
            // repelled hard; competitors the true token already dominates get
            // only residual pressure.
            let violation = (candidate.score - own_match).max(0.0);
            let error_gain = gate_clamp(0.25 + 2.0 * violation, 0.25, 1.6);
            let rate = gate_clamp(contrastive_rate * candidate.score * error_gain, 0.005, 0.14);
            let oscillator = &mut self.oscs[candidate.oscillator];
            Self::mix_negative_key(&mut oscillator.negative_key, target_key, rate);
            Self::mix_negative_padic(
                &mut oscillator.negative_padic_signature,
                target_padic,
                rate,
            );
            Self::repel_from(&mut oscillator.key, target_key, rate * 0.35);
            if candidate.prototype != NO_PROTOTYPE
                && candidate.prototype < oscillator.prototypes.len()
            {
                let prototype = &mut oscillator.prototypes[candidate.prototype];
                Self::mix_negative_key(&mut prototype.negative_key, target_key, rate);
                Self::mix_negative_padic(
                    &mut prototype.negative_padic_signature,
                    target_padic,
                    rate,
                );
                Self::repel_from(&mut prototype.key, target_key, rate * 0.45);
            }
            self.contrastive_updates += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{ContextPrototype, Field, TokenOscillator};

    const CORPUS: [&str; 4] = [
        "let total = alpha + beta;",
        "if total > limit { stop(); }",
        "alpha = beta * 2;",
        "return alpha total;",
    ];

    fn trained(seed: u64, threads: usize) -> Field {
        let mut field = Field::new(1024, 64, seed);
        field.set_thread_count(threads);
        field.set_parallel_min_dimensions(1);
        for line in CORPUS {
            field.learn(line);
        }
        field
    }

    /// Every learned number, as raw bits: `f64 ==` would let `0.0` and `-0.0`
    /// compare equal and NaN never compare at all.
    fn fingerprint(field: &Field) -> Vec<u64> {
        fn push_real(bits: &mut Vec<u64>, values: &[f64]) {
            bits.push(values.len() as u64);
            for value in values {
                bits.push(value.to_bits());
            }
        }
        fn push_complex(bits: &mut Vec<u64>, values: &[Cx]) {
            bits.push(values.len() as u64);
            for value in values {
                bits.push(value.re.to_bits());
                bits.push(value.im.to_bits());
            }
        }
        let mut bits: Vec<u64> = Vec::new();
        for oscillator in &field.oscs {
            bits.push(oscillator.token.len() as u64);
            for byte in oscillator.token.bytes() {
                bits.push(u64::from(byte));
            }
            bits.push(oscillator.observations as u64);
            bits.push(oscillator.strength.to_bits());
            bits.push(oscillator.error_ema.to_bits());
            push_complex(&mut bits, &oscillator.query);
            push_complex(&mut bits, &oscillator.key);
            push_complex(&mut bits, &oscillator.transition);
            push_real(&mut bits, &oscillator.padic_signature);
            push_real(&mut bits, &oscillator.query_padic_signature);
            push_complex(&mut bits, &oscillator.negative_key);
            push_real(&mut bits, &oscillator.negative_padic_signature);
            bits.push(oscillator.prototypes.len() as u64);
            for prototype in &oscillator.prototypes {
                push_complex(&mut bits, &prototype.key);
                push_complex(&mut bits, &prototype.query);
                push_complex(&mut bits, &prototype.transition);
                push_real(&mut bits, &prototype.padic_signature);
                push_real(&mut bits, &prototype.query_padic_signature);
                push_complex(&mut bits, &prototype.negative_key);
                push_real(&mut bits, &prototype.negative_padic_signature);
                bits.push(prototype.context_tail.len() as u64);
                for tail in &prototype.context_tail {
                    bits.push(*tail);
                }
                bits.push(prototype.error_ema.to_bits());
                bits.push(prototype.observations as u64);
            }
        }
        bits.push(field.total_observations as u64);
        bits.push(field.contrastive_updates as u64);
        bits.push(field.loss_updates as u64);
        bits.push(field.loss_ema.to_bits());
        bits
    }

    #[test]
    fn learn_registers_tokens_and_observes() {
        let field = trained(777, 1);
        // Golden values measured from the reference build (MSVC 19.44, C++20,
        // `OscillatorField(1024, 64, 777)`, threads = 1, no noise, no rng
        // draws on this path). They pin the control flow: the tokenizer, the
        // query-space prefix map, every training guard and the contrastive
        // gate all have to agree for these three counters to land here.
        assert_eq!(field.size(), 17);
        assert_eq!(field.observation_count(), 22);
        assert_eq!(field.contrastive_update_count(), 26);
        assert!(
            (field.mean_loss() - 0.013_382_100_775_943_8).abs() < 1.0e-12,
            "loss = {:?}",
            field.mean_loss()
        );
        assert_eq!(field.size(), field.token_index.len());
        for oscillator in &field.oscs {
            assert!(!is_subword_continuation(&oscillator.token));
            assert!(!field.bad_token(&oscillator.token));
        }
        assert_eq!(field.loss_updates, field.observation_count());

        let observed = field.oscs.iter().filter(|o| o.observations > 0).count();
        assert!(observed > 0);
        for oscillator in &field.oscs {
            assert!(oscillator.prototypes.len() <= field.max_prototypes_per_token);
            assert!(
                (0.10..=8.0).contains(&oscillator.strength),
                "strength = {}",
                oscillator.strength
            );
            assert!(oscillator.error_ema.is_finite() && oscillator.error_ema >= 0.0);
            for prototype in &oscillator.prototypes {
                assert!(prototype.error_ema.is_finite());
                assert!(prototype.observations > 0);
                assert!(!prototype.key.is_empty());
                assert_eq!(prototype.negative_key.len(), prototype.key.len());
            }
        }
    }

    #[test]
    fn repeated_learn_consolidates_and_stays_finite() {
        let mut field = Field::new(1024, 64, 777);
        field.set_thread_count(1);
        field.set_parallel_min_dimensions(1);
        for line in CORPUS {
            field.learn(line);
        }
        let first_loss = field.mean_loss();
        let first_observations = field.observation_count();
        for line in CORPUS {
            field.learn(line);
        }
        let second_loss = field.mean_loss();
        assert!(first_loss.is_finite() && second_loss.is_finite());
        assert_eq!(field.observation_count(), first_observations * 2);
        // Same text, memory already predicts it: the surprise gate lowers the
        // error instead of washing the field out.
        assert!(
            second_loss <= first_loss,
            "second = {second_loss}, first = {first_loss}"
        );
        for oscillator in &field.oscs {
            assert!(oscillator.error_ema.is_finite());
            for prototype in &oscillator.prototypes {
                assert!(prototype.error_ema.is_finite());
            }
        }
    }

    #[test]
    fn learn_is_deterministic_across_worker_counts() {
        let one = trained(777, 1);
        let four = trained(777, 4);
        let eight = trained(777, 8);

        assert_eq!(one.size(), four.size());
        assert_eq!(one.observation_count(), four.observation_count());
        assert_eq!(one.contrastive_update_count(), four.contrastive_update_count());
        let print_one = fingerprint(&one);
        let print_four = fingerprint(&four);
        let print_eight = fingerprint(&eight);
        assert_eq!(print_one.len(), print_four.len(), "fingerprint lengths differ");
        for (index, (left, right)) in print_one.iter().zip(&print_four).enumerate() {
            assert_eq!(left, right, "fingerprint index {index} differs");
        }
        for (index, (left, right)) in print_one.iter().zip(&print_eight).enumerate() {
            assert_eq!(left, right, "8-thread fingerprint index {index} differs");
        }

        let summaries_one = one.token_summaries(usize::MAX);
        let summaries_four = four.token_summaries(usize::MAX);
        assert_eq!(summaries_one.len(), summaries_four.len());
        for (left, right) in summaries_one.iter().zip(&summaries_four) {
            assert_eq!(left.token, right.token);
            assert_eq!(left.observations, right.observations);
            assert_eq!(left.prototypes, right.prototypes);
            assert_eq!(left.strength.to_bits(), right.strength.to_bits());
            assert_eq!(left.error_ema.to_bits(), right.error_ema.to_bits());
        }

        // The persist API writes the whole learned state, header included, and
        // the header stores `thread_count` as a knob. The two fields were
        // trained with different worker counts on purpose, so that one knob is
        // levelled before the byte comparison; everything else must match.
        let mut one = one;
        one.set_thread_count(four.thread_count);
        let mut four = four;
        four.set_thread_count(one.thread_count);
        let mut directory = std::env::temp_dir();
        directory.push(format!("dzeta-learn-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("temp directory");
        let path_one = directory.join("one.model");
        let path_four = directory.join("four.model");
        let path_one = path_one.to_str().expect("utf-8 path");
        let path_four = path_four.to_str().expect("utf-8 path");
        one.save_model(path_one, false).expect("save one");
        four.save_model(path_four, false).expect("save four");
        let bytes_one = std::fs::read(path_one).expect("read one");
        let bytes_four = std::fs::read(path_four).expect("read four");
        assert_eq!(bytes_one.len(), bytes_four.len());
        assert_eq!(bytes_one, bytes_four);
        let _ = std::fs::remove_file(path_one);
        let _ = std::fs::remove_file(path_four);
        let _ = std::fs::remove_dir(&directory);
    }

    #[test]
    fn contrastive_updates_gate_on_the_period() {
        let mut field = trained(777, 1);
        field.set_thread_count(1);
        let period = field.contrastive_period;
        assert_eq!(period, 3);

        // Pick a real competitor: its own key is a guaranteed hard negative
        // for its own context (spectral 1.0 beats the margin on its own).
        let competitor = field
            .oscs
            .iter()
            .position(|oscillator| oscillator.observations > 0)
            .expect("an observed oscillator");
        let positive = field
            .oscs
            .iter()
            .enumerate()
            .position(|(i, oscillator)| i != competitor && oscillator.observations > 0)
            .expect("a second observed oscillator");
        let key = field.oscs[competitor].key.clone();
        let padic = field.oscs[competitor].padic_signature.clone();

        let before = field.contrastive_update_count();
        field.total_observations = period * 5 + 1;
        field.update_contrastive_negatives(positive, &key, &padic, 0.0);
        assert_eq!(field.contrastive_update_count(), before, "off-period must be a no-op");

        field.total_observations = period * 5;
        field.update_contrastive_negatives(positive, &key, &padic, 0.0);
        assert!(
            field.contrastive_update_count() > before,
            "on-period must repel at least one negative"
        );

        // A single oscillator has nobody to repel.
        let mut lonely = Field::new(1024, 64, 7);
        lonely.embed_tokens(&["solo".to_string()]);
        lonely.total_observations = 0;
        lonely.update_contrastive_negatives(0, &[], &[], 0.0);
        assert_eq!(lonely.contrastive_update_count(), 0);
    }

    #[test]
    fn hard_negatives_respect_the_total_order() {
        let mut field = trained(777, 1);
        field.set_thread_count(1);
        field.max_hard_negatives = 2;
        let period = field.contrastive_period;

        let key = field.oscs[3].key.clone();
        let padic = field.oscs[3].padic_signature.clone();
        let before: Vec<Vec<Cx>> = field.oscs.iter().map(|o| o.negative_key.clone()).collect();
        let counter_before = field.contrastive_update_count();
        field.total_observations = period;
        field.update_contrastive_negatives(3, &key, &padic, 0.0);

        let changed: Vec<usize> = field
            .oscs
            .iter()
            .enumerate()
            .filter(|(i, oscillator)| *i != 3 && oscillator.negative_key != before[*i])
            .map(|(i, _)| i)
            .collect();
        assert!(!changed.is_empty(), "no negative was repelled");
        // At most `max_hard_negatives` candidates are applied, and an applied
        // candidate always moves its oscillator's negative key.
        let applied = field.contrastive_update_count() - counter_before;
        assert!(applied <= 2, "applied = {applied}");
        assert!(applied >= changed.len(), "applied = {applied}, changed = {changed:?}");
        assert_eq!(applied, 2);
    }

    #[test]
    fn noise_and_probability_paths_stay_deterministic() {
        // `update_noise` and `update_probability < 1` are the only branches of
        // `learn` that draw from the field RNG. Same seed, same corpus, any
        // worker count: the draws must line up bit for bit.
        let build = |threads: usize| {
            let mut field = Field::new(1024, 64, 777);
            field.set_thread_count(threads);
            field.set_parallel_min_dimensions(1);
            field.set_update_noise(0.02);
            field.set_update_probability(0.7);
            for line in CORPUS {
                field.learn(line);
            }
            field
        };
        let one = build(1);
        let four = build(4);
        assert!(one.observation_count() > 0);
        assert!(one.observation_count() <= 22);
        assert_eq!(fingerprint(&one), fingerprint(&four));

        // The noisy path really ran: the state differs from the clean run.
        let clean = trained(777, 1);
        assert_ne!(fingerprint(&one), fingerprint(&clean));
    }

    #[test]
    fn short_text_only_embeds() {
        // `tokenize_code` emits the word plus its `##` twin, so a one-word line
        // is exactly two lexical tokens: below the three-token training floor.
        assert_eq!(tokenize_code("cat", 64).len(), 2);
        let mut field = Field::new(1024, 64, 777);
        field.set_thread_count(1);
        field.set_parallel_min_dimensions(1);
        field.learn("cat");
        assert_eq!(field.size(), 1);
        assert_eq!(field.observation_count(), 0);
        assert_eq!(field.contrastive_update_count(), 0);
        assert_eq!(field.loss_updates, 0);
        assert_eq!(field.mean_loss(), 0.0);
        for oscillator in &field.oscs {
            assert_eq!(oscillator.observations, 0);
            assert!(oscillator.prototypes.is_empty());
            assert_eq!(oscillator.key, vec![Cx::ZERO; field.dimensions()]);
            assert_eq!(oscillator.transition, vec![Cx::ONE; field.dimensions()]);
        }
    }

    #[test]
    fn prototypes_are_capped_and_updated_in_place() {
        let mut field = Field::new(1024, 64, 777);
        field.set_thread_count(1);
        field.set_parallel_min_dimensions(1);
        for _ in 0..6 {
            for line in CORPUS {
                field.learn(line);
            }
        }
        for oscillator in &field.oscs {
            assert!(oscillator.prototypes.len() <= field.max_prototypes_per_token);
        }
        let total: usize = field.oscs.iter().map(|o| o.prototypes.len()).sum();
        let prototypes: Vec<&ContextPrototype> = field
            .oscs
            .iter()
            .flat_map(|oscillator| oscillator.prototypes.iter())
            .collect();
        assert_eq!(prototypes.len(), total);
        // Credit assignment: a reused prototype keeps absorbing observations.
        assert!(prototypes.iter().any(|prototype| prototype.observations > 2));
        let _: Option<&TokenOscillator> = field.oscs.first();
    }
}
