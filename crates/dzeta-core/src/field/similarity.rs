//! Vector kernels shared by learning, geometry and generation.
//!
//! Every helper reproduces one reference static method, including its
//! thresholds (`1e-30` floors, clamps) — downstream scoring constants were
//! tuned against these exact floors.

use crate::cx::{conjugate_multiply, Cx};
use crate::hash::stable_hash;
use crate::simd;
use crate::tokens::{self, append_query_runs};

impl super::Field {
    #[inline]
    pub(crate) fn complex_norm(value: Cx) -> f64 {
        value.re * value.re + value.im * value.im
    }

    pub(crate) fn complex_vector_norm(values: &[Cx]) -> f64 {
        let norm: f64 = values.iter().map(|v| v.re * v.re + v.im * v.im).sum();
        if norm <= 1.0e-30 { 0.0 } else { norm.sqrt() }
    }

    pub(crate) fn real_vector_norm(values: &[f64]) -> f64 {
        let norm: f64 = values.iter().map(|v| v * v).sum();
        if norm <= 1.0e-30 { 0.0 } else { norm.sqrt() }
    }

    pub(crate) fn normalize_complex(values: &mut [Cx]) {
        let norm = simd::norm_sq_complex(values);
        if norm <= 1.0e-30 {
            return;
        }
        let norm = norm.sqrt();
        for value in values.iter_mut() {
            *value /= norm;
        }
    }

    pub(crate) fn normalize_real(values: &mut [f64]) {
        let norm = simd::norm_sq_real(values);
        if norm <= 1.0e-30 {
            return;
        }
        let norm = norm.sqrt();
        for value in values.iter_mut() {
            *value /= norm;
        }
    }

    /// Mean squared distance, `sum |left - right|^2 / count`.
    pub(crate) fn complex_loss(left: &[Cx], right: &[Cx]) -> f64 {
        let count = left.len().min(right.len());
        if count == 0 {
            return 0.0;
        }
        let mut loss = 0.0;
        for i in 0..count {
            let diff = left[i] - right[i];
            loss += diff.re * diff.re + diff.im * diff.im;
        }
        loss / count as f64
    }

    /// Normalized |dot|; both norms are computed here.
    pub(crate) fn complex_similarity(left: &[Cx], right: &[Cx]) -> f64 {
        let count = left.len().min(right.len());
        if count == 0 {
            return 0.0;
        }
        let mut dot = Cx::ZERO;
        let mut left_norm = 0.0;
        let mut right_norm = 0.0;
        for i in 0..count {
            dot += conjugate_multiply(left[i], right[i]);
            left_norm += Self::complex_norm(left[i]);
            right_norm += Self::complex_norm(right[i]);
        }
        if left_norm <= 1.0e-30 || right_norm <= 1.0e-30 {
            return 0.0;
        }
        (dot.abs() / (left_norm * right_norm).sqrt()).clamp(0.0, 1.0)
    }

    /// Normalized |dot| assuming both vectors are already unit length.
    pub(crate) fn normalized_complex_similarity(left: &[Cx], right: &[Cx]) -> f64 {
        simd::normalized_complex_similarity(left, right)
    }

    /// Cosine of two real vectors, computing both norms.
    pub(crate) fn cosine(left: &[f64], right: &[f64]) -> f64 {
        let count = left.len().min(right.len());
        if count == 0 {
            return 0.0;
        }
        let mut dot = 0.0;
        let mut left_norm = 0.0;
        let mut right_norm = 0.0;
        for i in 0..count {
            dot += left[i] * right[i];
            left_norm += left[i] * left[i];
            right_norm += right[i] * right[i];
        }
        if left_norm <= 1.0e-30 || right_norm <= 1.0e-30 {
            return 0.0;
        }
        (dot / (left_norm * right_norm).sqrt()).clamp(-1.0, 1.0)
    }

    /// Dot of unit-normalized real vectors.
    pub(crate) fn normalized_cosine(left: &[f64], right: &[f64]) -> f64 {
        simd::normalized_cosine(left, right)
    }

    /// `cosine` with caller-supplied norms. Kept for parity with the reference
    /// API; the scorer now derives cosines from the raw dots.
    #[allow(dead_code)]
    pub(crate) fn cosine_cached(
        left: &[f64],
        right: &[f64],
        left_norm: f64,
        right_norm: f64,
    ) -> f64 {
        let count = left.len().min(right.len());
        if count == 0 {
            return 0.0;
        }
        if left_norm <= 1.0e-30 || right_norm <= 1.0e-30 {
            return 0.0;
        }
        let mut dot = 0.0;
        for i in 0..count {
            dot += left[i] * right[i];
        }
        (dot / (left_norm * right_norm).sqrt()).clamp(-1.0, 1.0)
    }

    /// `complex_similarity` with cached norms. Same role as `cosine_cached`:
    /// reference parity, the scorer now normalises raw dots itself.
    #[allow(dead_code)]
    pub(crate) fn complex_similarity_cached(
        left: &[Cx],
        right: &[Cx],
        left_norm: f64,
        right_norm: f64,
    ) -> f64 {
        let count = left.len().min(right.len());
        if count == 0 {
            return 0.0;
        }
        if left_norm <= 1.0e-30 || right_norm <= 1.0e-30 {
            return 0.0;
        }
        let mut dot = Cx::ZERO;
        for i in 0..count {
            dot += conjugate_multiply(left[i], right[i]);
        }
        (dot.abs() / (left_norm * right_norm).sqrt()).clamp(0.0, 1.0)
    }

    /// Phase bridge `normalize(to * conj(from) / |from|)`.
    pub(crate) fn spectral_bridge_into(from: &[Cx], to: &[Cx], bridge: &mut Vec<Cx>) {
        let count = from.len().min(to.len());
        bridge.clear();
        bridge.resize(count, Cx::ZERO);
        for i in 0..count {
            let magnitude = from[i].abs().max(1.0e-12);
            bridge[i] = to[i] * from[i].conj() / magnitude;
        }
        Self::normalize_complex(bridge);
    }

    pub(crate) fn apply_bridge(state: &[Cx], bridge: &[Cx]) -> Vec<Cx> {
        let count = state.len().min(bridge.len());
        let mut projected = vec![Cx::ZERO; state.len()];
        for i in 0..count {
            projected[i] = state[i] * bridge[i];
        }
        Self::normalize_complex(&mut projected);
        projected
    }

    /// Similarity of `state * bridge` to `target`.
    pub(crate) fn projected_bridge_similarity(
        state: &[Cx],
        bridge: &[Cx],
        target: &[Cx],
    ) -> f64 {
        let count = state.len().min(bridge.len()).min(target.len());
        if count == 0 {
            return 0.0;
        }
        let mut dot = Cx::ZERO;
        let mut projected_norm = 0.0;
        let mut target_norm = 0.0;
        for i in 0..count {
            let projected = state[i] * bridge[i];
            dot += conjugate_multiply(projected, target[i]);
            projected_norm += Self::complex_norm(projected);
            target_norm += Self::complex_norm(target[i]);
        }
        if projected_norm <= 1.0e-30 || target_norm <= 1.0e-30 {
            return 0.0;
        }
        (dot.abs() / (projected_norm * target_norm).sqrt()).clamp(0.0, 1.0)
    }

    pub(crate) fn mix_negative_key(negative_key: &mut [Cx], target_key: &[Cx], rate: f64) {
        let count = negative_key.len().min(target_key.len());
        for i in 0..count {
            negative_key[i] = negative_key[i] * (1.0 - rate) + target_key[i] * rate;
        }
        Self::normalize_complex(negative_key);
    }

    pub(crate) fn mix_negative_padic(
        negative_padic: &mut [f64],
        target_padic: &[f64],
        rate: f64,
    ) {
        let count = negative_padic.len().min(target_padic.len());
        for i in 0..count {
            negative_padic[i] = (1.0 - rate) * negative_padic[i] + rate * target_padic[i];
        }
        Self::normalize_real(negative_padic);
    }

    /// Removes the component along `away` and renormalizes.
    pub(crate) fn repel_from(vector: &mut [Cx], away: &[Cx], rate: f64) {
        let count = vector.len().min(away.len());
        if count == 0 {
            return;
        }
        let mut projection = Cx::ZERO;
        for i in 0..count {
            projection += conjugate_multiply(away[i], vector[i]);
        }
        for i in 0..count {
            vector[i] -= projection * away[i] * rate;
        }
        Self::normalize_complex(vector);
    }

    pub(crate) fn subtract_complex_projection(values: &mut [Cx], axis: &[Cx]) {
        let count = values.len().min(axis.len());
        if count == 0 {
            return;
        }
        let mut projection = Cx::ZERO;
        for i in 0..count {
            projection += conjugate_multiply(axis[i], values[i]);
        }
        for i in 0..count {
            values[i] -= projection * axis[i];
        }
    }

    pub(crate) fn subtract_real_projection(values: &mut [f64], axis: &[f64]) {
        let count = values.len().min(axis.len());
        if count == 0 {
            return;
        }
        let mut projection = 0.0;
        for i in 0..count {
            projection += values[i] * axis[i];
        }
        for i in 0..count {
            values[i] -= projection * axis[i];
        }
    }

    /// Normalized Shannon entropy of the state magnitudes.
    pub(crate) fn calculate_normalized_entropy(state: &[Cx]) -> f64 {
        let mut entropy = 0.0;
        for value in state {
            let p = Self::complex_norm(*value);
            if p > 1.0e-15 {
                entropy -= p * p.ln();
            }
        }
        let max_entropy = (state.len() as f64).ln();
        if max_entropy > 0.0 {
            (entropy / max_entropy).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// One uniform draw in `[0, 1)` from the field's seeded generator.
    pub(crate) fn random_unit(&mut self) -> f64 {
        self.rng.canonical_f64()
    }

    pub(crate) fn centered_noise(&mut self) -> f64 {
        2.0 * self.random_unit() - 1.0
    }

    pub(crate) fn add_complex_noise(&mut self, values: &mut [Cx], scale: f64) {
        if scale <= 0.0 {
            return;
        }
        for value in values.iter_mut() {
            let re = scale * self.centered_noise();
            let im = scale * self.centered_noise();
            *value += Cx::new(re, im);
        }
        Self::normalize_complex(values);
    }

    pub(crate) fn add_real_noise(&mut self, values: &mut [f64], scale: f64) {
        if scale <= 0.0 {
            return;
        }
        for value in values.iter_mut() {
            *value += scale * self.centered_noise();
        }
        Self::normalize_real(values);
    }

    /// Tail hashes of a lexical context, one per lowercased alnum run.
    pub(crate) fn context_tail_hashes(context_tokens: &[String]) -> Vec<u64> {
        const TAIL_LIMIT: usize = 6;
        let mut tail = Vec::new();
        let mut runs = Vec::new();
        for token in context_tokens {
            if tokens::is_subword_continuation(token) {
                continue;
            }
            runs.clear();
            append_query_runs(token, &mut runs);
            for run in &runs {
                if run.len() <= 1 {
                    continue;
                }
                tail.push(stable_hash(run));
                if tail.len() > TAIL_LIMIT {
                    tail.remove(0);
                }
            }
        }
        tail
    }

    /// Tail hashes of raw text in query space.
    pub(crate) fn lexical_tail(text: &str) -> Vec<u64> {
        const TAIL_LIMIT: usize = 6;
        let mut tail = Vec::new();
        for token in tokens::tokenize_query(text) {
            if token.len() <= 1 {
                continue;
            }
            tail.push(stable_hash(&token));
            if tail.len() > TAIL_LIMIT {
                tail.remove(0);
            }
        }
        tail
    }

    /// Recency-weighted overlap of two hash tails, clamped to `[0, 1]`.
    pub(crate) fn tail_overlap(active_tail: &[u64], prototype_tail: &[u64]) -> f64 {
        if active_tail.is_empty() || prototype_tail.is_empty() {
            return 0.0;
        }
        let mut score = 0.0;
        let mut denominator = 0.0;
        for (ai, active) in active_tail.iter().enumerate() {
            let active_recency = active_tail.len() - 1 - ai;
            let base_weight = 1.0 / (1.0 + active_recency as f64);
            denominator += base_weight;
            let mut best: f64 = 0.0;
            for (pi, prototype) in prototype_tail.iter().enumerate() {
                if active != prototype {
                    continue;
                }
                let proto_recency = prototype_tail.len() - 1 - pi;
                let distance = active_recency.abs_diff(proto_recency);
                best = best.max(base_weight / (1.0 + 0.5 * distance as f64));
            }
            score += best;
        }
        if denominator <= 1.0e-30 {
            0.0
        } else {
            (score / denominator).clamp(0.0, 1.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::cx::Cx;
    use crate::field::Field;

    #[test]
    fn normalization_yields_unit_norm() {
        let mut values = vec![Cx::new(3.0, 0.0), Cx::new(0.0, 4.0)];
        Field::normalize_complex(&mut values);
        let norm: f64 = values.iter().map(|v| v.norm()).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-12);
    }

    #[test]
    fn zero_vectors_stay_untouched() {
        let mut values = vec![Cx::ZERO, Cx::ZERO];
        Field::normalize_complex(&mut values);
        assert_eq!(values, vec![Cx::ZERO, Cx::ZERO]);
    }

    #[test]
    fn tail_overlap_rewards_recent_matches() {
        let active = vec![1u64, 2, 3];
        let same = vec![1u64, 2, 3];
        let old = vec![3u64, 1, 2];
        assert!((Field::tail_overlap(&active, &same) - 1.0).abs() < 1e-12);
        assert!(Field::tail_overlap(&active, &old) < 1.0);
        assert_eq!(Field::tail_overlap(&active, &[]), 0.0);
    }

    #[test]
    fn bridge_projects_state_onto_target() {
        let from = vec![Cx::new(1.0, 0.0), Cx::new(0.0, 1.0)];
        let to = vec![Cx::new(0.0, 1.0), Cx::new(1.0, 0.0)];
        let mut bridge = Vec::new();
        Field::spectral_bridge_into(&from, &to, &mut bridge);
        let projected = Field::apply_bridge(&from, &bridge);
        let similarity = Field::projected_bridge_similarity(&from, &bridge, &to);
        assert!(similarity > 0.99, "similarity = {similarity}");
        assert_eq!(projected.len(), 2);
    }
}
