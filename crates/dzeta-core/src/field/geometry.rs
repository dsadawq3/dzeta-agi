//! Attractor geometry, prompt transport and conformal braiding.
//!
//! Port of `token_field.h:2588-2980`. Every arm keeps the reference's filters,
//! weights, clamps and operation order; anything the reference computed with
//! `parallel_for_ranges` runs here through rayon over disjoint indices, so the
//! result is identical for any worker count.
//!
//! Two reference behaviours would index out of bounds on a malformed model
//! (oscillator vectors shorter than `dim`, `padic` shorter than the state). The
//! ports clamp those spans instead of faulting; on a well-formed model the
//! spans equal `dim` and the arithmetic is unchanged.

use std::cmp::Ordering;

use rayon::prelude::*;

use crate::cx::{conjugate_multiply, Cx};
use crate::tokens::{is_structural_token, is_subword_continuation, tokenize_query};

use super::TokenOscillator;

/// Row of the attractor-subspace candidate list.
struct AttractorCandidate {
    weight: f64,
    oscillator: usize,
}

impl super::Field {
    /// Safe indexing span for one oscillator: `dim` on a well-formed model.
    #[inline]
    fn oscillator_span(&self, oscillator: &TokenOscillator) -> usize {
        self.dim
            .min(oscillator.key.len())
            .min(oscillator.query.len())
            .min(oscillator.transition.len())
            .min(oscillator.negative_key.len())
            .min(oscillator.padic_signature.len())
            .min(oscillator.query_padic_signature.len())
            .min(oscillator.negative_padic_signature.len())
    }

    /// Exact token, else the same token with its first byte upper-cased.
    ///
    /// The reference retries once after `std::toupper` on `token[0]`; on a
    /// UTF-8 multibyte lead byte that call is a no-op, and so is the byte-wise
    /// `to_ascii_uppercase` used here.
    pub(crate) fn find_prompt_oscillator(&self, token: &str) -> Option<usize> {
        if let Some(&index) = self.token_index.get(token) {
            return Some(index);
        }
        if !token.is_empty() {
            let mut bytes = token.as_bytes().to_vec();
            bytes[0] = bytes[0].to_ascii_uppercase();
            if let Ok(capitalized) = String::from_utf8(bytes) {
                if let Some(&index) = self.token_index.get(capitalized.as_str()) {
                    return Some(index);
                }
            }
        }
        None
    }

    /// Recency/specificity weighted prompt anchor with the attractor centre and
    /// subspace projected out. Leaves both outputs empty when nothing matched.
    pub(crate) fn build_prompt_anchor_field(
        &self,
        text: &str,
        attractor_center: &[Cx],
        attractor_padic_center: &[f64],
        attractor_basis: &[Vec<Cx>],
        attractor_padic_basis: &[Vec<f64>],
        anchor_field: &mut Vec<Cx>,
        anchor_padic: &mut Vec<f64>,
    ) {
        anchor_field.clear();
        anchor_field.resize(self.dim, Cx::ZERO);
        anchor_padic.clear();
        anchor_padic.resize(self.dim, 0.0);

        let tokens = tokenize_query(text);
        if tokens.is_empty() {
            anchor_field.clear();
            anchor_padic.clear();
            return;
        }

        let token_count = tokens.len().max(1) as f64;
        let mut total_weight = 0.0;
        for (i, token) in tokens.iter().enumerate() {
            if token.len() <= 1 {
                continue;
            }
            let Some(index) = self.find_prompt_oscillator(token) else {
                continue;
            };
            let oscillator = &self.oscs[index];
            let recency = 1.0 + i as f64 / token_count;
            let weight = recency
                * (token.len() as f64 / 6.0).clamp(0.55, 1.75)
                * ((oscillator.observations as f64).ln_1p() + 0.7).clamp(0.7, 3.0);
            let span = self.oscillator_span(oscillator);
            for j in 0..span {
                anchor_field[j] += weight
                    * (0.26 * oscillator.key[j]
                        + 0.62 * oscillator.query[j]
                        + 0.22 * oscillator.transition[j]
                        - 0.42 * oscillator.negative_key[j]);
                anchor_padic[j] += weight
                    * (0.32 * oscillator.padic_signature[j]
                        + 0.68 * oscillator.query_padic_signature[j]
                        - 0.38 * oscillator.negative_padic_signature[j]);
            }
            total_weight += weight;
        }

        if total_weight <= 1.0e-18 {
            anchor_field.clear();
            anchor_padic.clear();
            return;
        }
        let inv_weight = 1.0 / total_weight;
        for value in anchor_field.iter_mut() {
            *value *= inv_weight;
        }
        for value in anchor_padic.iter_mut() {
            *value *= inv_weight;
        }
        Self::normalize_complex(anchor_field);
        Self::normalize_real(anchor_padic);
        Self::remove_attractor_projection(anchor_field, attractor_center);
        Self::remove_attractor_projection_real(anchor_padic, attractor_padic_center);
        Self::remove_attractor_subspace_projection(anchor_field, attractor_basis);
        Self::remove_attractor_subspace_projection_real(anchor_padic, attractor_padic_basis);
    }

    /// Observation-weighted mean of every trainable oscillator.
    pub(crate) fn build_attractor_center(&self, center: &mut Vec<Cx>, padic_center: &mut Vec<f64>) {
        center.clear();
        center.resize(self.dim, Cx::ZERO);
        padic_center.clear();
        padic_center.resize(self.dim, 0.0);

        let mut total_weight = 0.0;
        for oscillator in &self.oscs {
            if oscillator.observations == 0
                || oscillator.token.len() <= 1
                || is_structural_token(&oscillator.token)
                || is_subword_continuation(&oscillator.token)
            {
                continue;
            }
            let observations = oscillator.observations as f64;
            let weight = observations.sqrt() * (oscillator.strength / 4.0).clamp(0.10, 2.00);
            if weight <= 1.0e-18 {
                continue;
            }
            let span = self.oscillator_span(oscillator);
            for j in 0..span {
                center[j] +=
                    weight * (0.55 * oscillator.key[j] + 0.45 * oscillator.query[j]);
                padic_center[j] += weight
                    * (0.55 * oscillator.padic_signature[j]
                        + 0.45 * oscillator.query_padic_signature[j]);
            }
            total_weight += weight;
        }

        if total_weight <= 1.0e-18 {
            center.clear();
            padic_center.clear();
            return;
        }
        let inv_weight = 1.0 / total_weight;
        for value in center.iter_mut() {
            *value *= inv_weight;
        }
        for value in padic_center.iter_mut() {
            *value *= inv_weight;
        }
        Self::normalize_complex(center);
        Self::normalize_real(padic_center);
    }

    /// Up to six surviving directions after removing the centre and every
    /// earlier axis. Weights are `sqrt(observations) * clamp(strength/(1+error_ema))`;
    /// the candidate prefix is the reference `partial_sort` top-64.
    pub(crate) fn build_attractor_subspace(
        &self,
        center: &[Cx],
        padic_center: &[f64],
        basis: &mut Vec<Vec<Cx>>,
        padic_basis: &mut Vec<Vec<f64>>,
    ) {
        basis.clear();
        padic_basis.clear();
        if self.oscs.is_empty() || self.dim == 0 {
            return;
        }

        let mut candidates: Vec<AttractorCandidate> = Vec::with_capacity(self.oscs.len());
        for (i, oscillator) in self.oscs.iter().enumerate() {
            if oscillator.observations == 0
                || oscillator.token.len() <= 1
                || is_structural_token(&oscillator.token)
                || is_subword_continuation(&oscillator.token)
            {
                continue;
            }
            let observations = oscillator.observations as f64;
            let weight = observations.sqrt()
                * (oscillator.strength / (1.0 + oscillator.error_ema)).clamp(0.05, 10.0);
            candidates.push(AttractorCandidate {
                weight,
                oscillator: i,
            });
        }
        if candidates.is_empty() {
            return;
        }

        // The comparator is a total order on `(weight, index)`; sorting the
        // whole list therefore leaves the same sorted prefix that
        // `partial_sort(begin, begin + inspect, end)` produced in the reference.
        candidates.sort_by(|left, right| match right.weight.partial_cmp(&left.weight) {
            Some(Ordering::Equal) | None => left.oscillator.cmp(&right.oscillator),
            Some(order) => order,
        });

        const MAX_AXES: usize = 6;
        let inspect = 64.min(candidates.len());
        for candidate in candidates.iter().take(inspect) {
            if basis.len() >= MAX_AXES {
                break;
            }
            let oscillator = &self.oscs[candidate.oscillator];
            let span = self.oscillator_span(oscillator);
            let mut direction = vec![Cx::ZERO; self.dim];
            let mut padic_direction = vec![0.0; self.dim];
            for j in 0..span {
                direction[j] = 0.55 * oscillator.key[j] + 0.45 * oscillator.query[j];
                padic_direction[j] = 0.55 * oscillator.padic_signature[j]
                    + 0.45 * oscillator.query_padic_signature[j];
            }

            Self::subtract_complex_projection(&mut direction, center);
            Self::subtract_real_projection(&mut padic_direction, padic_center);
            for axis in basis.iter() {
                Self::subtract_complex_projection(&mut direction, axis);
            }
            for axis in padic_basis.iter() {
                Self::subtract_real_projection(&mut padic_direction, axis);
            }

            let field_norm = Self::complex_vector_norm(&direction);
            let padic_norm_value = Self::real_vector_norm(&padic_direction);
            if field_norm <= 1.0e-12 || padic_norm_value <= 1.0e-12 {
                continue;
            }
            for value in direction.iter_mut() {
                *value /= field_norm;
            }
            for value in padic_direction.iter_mut() {
                *value /= padic_norm_value;
            }
            basis.push(direction);
            padic_basis.push(padic_direction);
        }
    }

    /// Removes `0.02` of the centre component and renormalizes.
    pub(crate) fn remove_attractor_projection(values: &mut [Cx], center: &[Cx]) {
        let count = values.len().min(center.len());
        if count == 0 {
            return;
        }
        let mut projection = Cx::ZERO;
        for i in 0..count {
            projection += conjugate_multiply(center[i], values[i]);
        }
        for i in 0..count {
            values[i] -= 0.02 * projection * center[i];
        }
        Self::normalize_complex(values);
    }

    /// Real-vector overload of [`Field::remove_attractor_projection`].
    pub(crate) fn remove_attractor_projection_real(values: &mut [f64], center: &[f64]) {
        let count = values.len().min(center.len());
        if count == 0 {
            return;
        }
        let mut projection = 0.0;
        for i in 0..count {
            projection += values[i] * center[i];
        }
        for i in 0..count {
            values[i] -= 0.02 * projection * center[i];
        }
        Self::normalize_real(values);
    }

    /// Removes `0.02` of every axis component, renormalizing once at the end.
    pub(crate) fn remove_attractor_subspace_projection(values: &mut [Cx], basis: &[Vec<Cx>]) {
        for axis in basis {
            let count = values.len().min(axis.len());
            if count == 0 {
                continue;
            }
            let mut projection = Cx::ZERO;
            for i in 0..count {
                projection += conjugate_multiply(axis[i], values[i]);
            }
            for i in 0..count {
                values[i] -= 0.02 * projection * axis[i];
            }
        }
        Self::normalize_complex(values);
    }

    /// Real-vector overload of [`Field::remove_attractor_subspace_projection`].
    pub(crate) fn remove_attractor_subspace_projection_real(
        values: &mut [f64],
        basis: &[Vec<f64>],
    ) {
        for axis in basis {
            let count = values.len().min(axis.len());
            if count == 0 {
                continue;
            }
            let mut projection = 0.0;
            for i in 0..count {
                projection += values[i] * axis[i];
            }
            for i in 0..count {
                values[i] -= 0.02 * projection * axis[i];
            }
        }
        Self::normalize_real(values);
    }

    /// `clamp(sqrt(Σ |<axis, values>|²), 0, 1)`.
    pub(crate) fn complex_subspace_pressure(values: &[Cx], basis: &[Vec<Cx>]) -> f64 {
        let mut energy = 0.0;
        for axis in basis {
            let count = values.len().min(axis.len());
            let mut projection = Cx::ZERO;
            for i in 0..count {
                projection += conjugate_multiply(axis[i], values[i]);
            }
            energy += Self::complex_norm(projection);
        }
        energy.sqrt().clamp(0.0, 1.0)
    }

    /// Real-vector overload of [`Field::complex_subspace_pressure`].
    pub(crate) fn real_subspace_pressure(values: &[f64], basis: &[Vec<f64>]) -> f64 {
        let mut energy = 0.0;
        for axis in basis {
            let count = values.len().min(axis.len());
            let mut projection = 0.0;
            for i in 0..count {
                projection += values[i] * axis[i];
            }
            energy += projection * projection;
        }
        energy.sqrt().clamp(0.0, 1.0)
    }

    /// Rotates each component by `0.08 * (phase[j*2+1] - phase[j*3+2])`.
    /// A no-op unless dimensional interference is switched on.
    pub(crate) fn apply_conformal_braiding(&self, state: &mut Vec<Cx>) {
        if self.dimension_interference <= 0.0 {
            return;
        }
        const LAMBDA: f64 = 0.08;
        let dim = self.dim;
        let mut braided = state.clone();
        {
            // Every read goes to the pre-braiding state, every write to its own
            // index of `braided`; the whole pass is therefore race free.
            let source: &[Cx] = state;
            let braid_one = |j: usize, value: &mut Cx| {
                let k_plus = (2 * j + 1) % dim;
                let k_minus = (3 * j + 2) % dim;
                if k_plus >= source.len() || k_minus >= source.len() {
                    return;
                }
                let phase_plus = source[k_plus].arg();
                let phase_minus = source[k_minus].arg();
                let (st, ct) = (LAMBDA * (phase_plus - phase_minus)).sin_cos();
                *value *= Cx::new(ct, st);
            };
            if self.effective_thread_count(dim) > 1 {
                braided
                    .par_iter_mut()
                    .take(dim)
                    .enumerate()
                    .for_each(|(j, value)| braid_one(j, value));
            } else {
                for (j, value) in braided.iter_mut().take(dim).enumerate() {
                    braid_one(j, value);
                }
            }
        }
        *state = braided;
        Self::normalize_complex(state);
    }

    /// One imaginary-time step of the prompt Hamiltonian: a phase rotation by
    /// the prompt coupling, blended with the prompt direction, then the p-adic
    /// channel mixes with the same strength and sign.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_prompt_hamiltonian_transport(
        &self,
        state: &mut Vec<Cx>,
        padic: &mut Vec<f64>,
        prompt_delta: &[Cx],
        prompt_padic_delta: &[f64],
        step: usize,
        polarity: f64,
    ) {
        let count = state.len().min(prompt_delta.len());
        if count == 0 {
            return;
        }
        let decay = 1.0 / (1.0 + 0.06 * step as f64);
        let phase_strength =
            0.62_f64.min(0.12 + 1.70 * self.dimension_interference) * decay;
        let mix_strength = 0.24_f64.min(0.04 + 0.58 * self.dimension_interference) * decay;

        {
            let padic_read: &[f64] = padic;
            let transport_one = |j: usize, value: &mut Cx| {
                let prompt_direction = prompt_delta[j] * polarity;
                let coupling = conjugate_multiply(prompt_direction, *value);
                let padic_charge = if j < padic_read.len() && j < prompt_padic_delta.len() {
                    polarity * padic_read[j] * prompt_padic_delta[j]
                } else {
                    0.0
                };
                let phase = phase_strength
                    * (coupling.im + 0.35 * padic_charge).atan2(1.0 + coupling.re.abs());
                let (st, ct) = phase.sin_cos();
                let transported = *value * Cx::new(ct, st);
                let gate = (0.55 + 0.45 * padic_charge.abs()).clamp(0.20, 1.25);
                *value =
                    (1.0 - mix_strength) * transported + mix_strength * gate * prompt_direction;
            };
            if self.effective_thread_count(count) > 1 {
                state[..count]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(j, value)| transport_one(j, value));
            } else {
                for j in 0..count {
                    transport_one(j, &mut state[j]);
                }
            }
        }

        let padic_count = padic.len().min(prompt_padic_delta.len());
        for j in 0..padic_count {
            padic[j] = (1.0 - mix_strength) * padic[j]
                + mix_strength * polarity * prompt_padic_delta[j];
        }
        Self::normalize_complex(state);
        Self::normalize_real(padic);
    }

    /// Pulls the state towards every prompt anchor in turn, renormalizing after
    /// each one so that later anchors see the already-rotated state.
    pub(crate) fn inject_prompt_resonance(
        &self,
        text: &str,
        state: &mut Vec<Cx>,
        padic: &mut Vec<f64>,
    ) {
        if self.dimension_interference <= 0.0 || state.len() != self.dim {
            return;
        }
        let tokens = tokenize_query(text);
        if tokens.is_empty() {
            return;
        }

        let mut anchors: Vec<usize> = Vec::with_capacity(tokens.len());
        for token in &tokens {
            if token.len() <= 1 {
                continue;
            }
            if let Some(index) = self.find_prompt_oscillator(token) {
                anchors.push(index);
            }
        }
        if anchors.is_empty() {
            return;
        }

        let anchor_count = anchors.len() as f64;
        let base_weight = 0.58_f64.min(self.dimension_interference * 1.85) / anchor_count.sqrt();
        for (a, &index) in anchors.iter().enumerate() {
            let oscillator = &self.oscs[index];
            let recency = 1.0 + a as f64 / anchor_count;
            let weight = 0.62_f64.min(base_weight * recency);
            let span = self.oscillator_span(oscillator);
            for j in 0..span {
                let anchor = 0.35 * oscillator.key[j] + 0.65 * oscillator.query[j];
                state[j] = (1.0 - weight) * state[j] + weight * anchor;
            }
            for j in 0..span.min(padic.len()) {
                padic[j] = (1.0 - weight) * padic[j]
                    + weight * oscillator.query_padic_signature[j];
            }
            Self::normalize_complex(state);
            Self::normalize_real(padic);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::Field;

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
        index
    }

    fn seeded_field() -> Field {
        let mut field = Field::new(1024, 64, 7);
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
        field
    }

    fn unit_complex(dim: usize, seed: f64) -> Vec<Cx> {
        let mut values: Vec<Cx> = (0..dim)
            .map(|j| {
                let angle = seed + j as f64 * 0.29;
                Cx::new(angle.sin(), (angle * 1.3 + 0.2).cos())
            })
            .collect();
        Field::normalize_complex(&mut values);
        values
    }

    fn unit_real(dim: usize, seed: f64) -> Vec<f64> {
        let mut values: Vec<f64> = (0..dim)
            .map(|j| (seed + j as f64 * 0.41).sin())
            .collect();
        Field::normalize_real(&mut values);
        values
    }

    fn complex_dot(left: &[Cx], right: &[Cx]) -> Cx {
        let count = left.len().min(right.len());
        let mut dot = Cx::ZERO;
        for i in 0..count {
            dot += conjugate_multiply(left[i], right[i]);
        }
        dot
    }

    fn real_dot(left: &[f64], right: &[f64]) -> f64 {
        let count = left.len().min(right.len());
        let mut dot = 0.0;
        for i in 0..count {
            dot += left[i] * right[i];
        }
        dot
    }

    #[test]
    fn find_prompt_oscillator_matches_exact_and_capitalised() {
        let mut field = Field::new(1024, 32, 7);
        field.embed_tokens(&["The".to_string(), "the".to_string()]);
        let exact = *field.token_index.get("the").unwrap();
        let capitalised = *field.token_index.get("The").unwrap();
        assert_eq!(field.find_prompt_oscillator("The"), Some(capitalised));
        assert_eq!(field.find_prompt_oscillator("the"), Some(exact));
        assert_eq!(field.find_prompt_oscillator("missing"), None);
        assert_eq!(field.find_prompt_oscillator(""), None);
    }

    #[test]
    fn capitalised_retry_only_touches_the_first_byte() {
        let mut field = Field::new(1024, 32, 7);
        field.embed_tokens(&["Apple".to_string()]);
        let index = *field.token_index.get("Apple").unwrap();
        assert_eq!(field.find_prompt_oscillator("apple"), Some(index));
        // Lower-casing the rest was never part of the reference retry.
        assert_eq!(field.find_prompt_oscillator("aPPLE"), None);
    }

    #[test]
    fn attractor_center_is_unit_norm() {
        let field = seeded_field();
        let mut center = Vec::new();
        let mut padic = Vec::new();
        field.build_attractor_center(&mut center, &mut padic);
        assert_eq!(center.len(), field.dim);
        assert_eq!(padic.len(), field.dim);
        assert!((Field::complex_vector_norm(&center) - 1.0).abs() < 1e-12);
        assert!((Field::real_vector_norm(&padic) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn attractor_center_skips_unobserved_and_structural() {
        let mut field = Field::new(1024, 64, 7);
        seed_oscillator(&mut field, "alpha", 9, 1.5, 0.2, 0.11);
        seed_oscillator(&mut field, "beta", 0, 1.5, 0.2, 0.53);
        seed_oscillator(&mut field, "==", 6, 1.5, 0.2, 0.79);

        let mut center = Vec::new();
        let mut padic = Vec::new();
        field.build_attractor_center(&mut center, &mut padic);

        let alpha = &field.oscs[*field.token_index.get("alpha").unwrap()];
        let mut expected: Vec<Cx> = (0..64)
            .map(|j| 0.55 * alpha.key[j] + 0.45 * alpha.query[j])
            .collect();
        Field::normalize_complex(&mut expected);
        for j in 0..64 {
            assert!((center[j].re - expected[j].re).abs() < 1e-12);
            assert!((center[j].im - expected[j].im).abs() < 1e-12);
        }

        let mut empty_field = Field::new(1024, 64, 7);
        seed_oscillator(&mut empty_field, "beta", 0, 1.5, 0.2, 0.53);
        let mut empty_center = Vec::new();
        let mut empty_padic = Vec::new();
        empty_field.build_attractor_center(&mut empty_center, &mut empty_padic);
        assert!(empty_center.is_empty());
        assert!(empty_padic.is_empty());
    }

    #[test]
    fn subspace_axes_are_unit_and_orthogonal() {
        let field = seeded_field();
        let mut center = Vec::new();
        let mut padic = Vec::new();
        field.build_attractor_center(&mut center, &mut padic);

        let mut basis = Vec::new();
        let mut padic_basis = Vec::new();
        field.build_attractor_subspace(&center, &padic, &mut basis, &mut padic_basis);

        assert!(!basis.is_empty(), "expected at least one axis");
        assert_eq!(basis.len(), padic_basis.len());
        assert!(basis.len() <= 6);

        for axis in &basis {
            assert!((Field::complex_vector_norm(axis) - 1.0).abs() < 1e-12);
            // The centre was projected out of every axis.
            assert!(complex_dot(axis, &center).abs() < 1e-9);
        }
        for axis in &padic_basis {
            assert!((Field::real_vector_norm(axis) - 1.0).abs() < 1e-12);
            assert!(real_dot(axis, &padic).abs() < 1e-9);
        }
        for i in 0..basis.len() {
            for k in (i + 1)..basis.len() {
                assert!(
                    complex_dot(&basis[i], &basis[k]).abs() < 1e-9,
                    "axes {i} and {k} not orthogonal"
                );
                assert!(real_dot(&padic_basis[i], &padic_basis[k]).abs() < 1e-9);
            }
        }

        for axis in &basis {
            assert!(Field::complex_subspace_pressure(axis, &basis) <= 1.0);
        }
        for axis in &padic_basis {
            assert!(Field::real_subspace_pressure(axis, &padic_basis) <= 1.0);
        }
        // A unit axis inside its own basis carries real pressure.
        assert!(Field::complex_subspace_pressure(&basis[0], &basis) > 0.5);
    }

    #[test]
    fn projection_removal_reduces_the_component() {
        let field = seeded_field();
        let mut center = Vec::new();
        let mut padic_center = Vec::new();
        field.build_attractor_center(&mut center, &mut padic_center);
        let mut basis = Vec::new();
        let mut padic_basis = Vec::new();
        field.build_attractor_subspace(&center, &padic_center, &mut basis, &mut padic_basis);

        let mut values: Vec<Cx> = (0..field.dim)
            .map(|j| center[j] + 0.5 * basis[0][j])
            .collect();
        Field::normalize_complex(&mut values);
        let before = complex_dot(&values, &center).abs();
        Field::remove_attractor_projection(&mut values, &center);
        let after = complex_dot(&values, &center).abs();
        assert!(after < before, "after = {after}, before = {before}");
        assert!(after > before * 0.97, "component collapsed: {after} vs {before}");
        assert!((Field::complex_vector_norm(&values) - 1.0).abs() < 1e-12);

        let mut real_values: Vec<f64> = (0..field.dim)
            .map(|j| padic_center[j] + 0.5 * padic_basis[0][j])
            .collect();
        Field::normalize_real(&mut real_values);
        let before = real_dot(&real_values, &padic_center).abs();
        Field::remove_attractor_projection_real(&mut real_values, &padic_center);
        let after = real_dot(&real_values, &padic_center).abs();
        assert!(after < before);
        assert!((Field::real_vector_norm(&real_values) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn subspace_removal_shrinks_every_axis_component() {
        let field = seeded_field();
        let mut center = Vec::new();
        let mut padic_center = Vec::new();
        field.build_attractor_center(&mut center, &mut padic_center);
        let mut basis = Vec::new();
        let mut padic_basis = Vec::new();
        field.build_attractor_subspace(&center, &padic_center, &mut basis, &mut padic_basis);

        let mut values = unit_complex(field.dim, 0.37);
        let before = Field::complex_subspace_pressure(&values, &basis);
        Field::remove_attractor_subspace_projection(&mut values, &basis);
        let after = Field::complex_subspace_pressure(&values, &basis);
        assert!(after < before, "after = {after}, before = {before}");
        assert!((Field::complex_vector_norm(&values) - 1.0).abs() < 1e-12);

        let mut real_values = unit_real(field.dim, 0.61);
        let before = Field::real_subspace_pressure(&real_values, &padic_basis);
        Field::remove_attractor_subspace_projection_real(&mut real_values, &padic_basis);
        let after = Field::real_subspace_pressure(&real_values, &padic_basis);
        assert!(after < before);
        assert!((Field::real_vector_norm(&real_values) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn braiding_preserves_norm_and_is_disabled_at_zero_interference() {
        let dim = 64;
        let mut field = Field::new(1024, dim, 7);
        let original = unit_complex(dim, 0.23);
        let mut untouched = original.clone();
        field.apply_conformal_braiding(&mut untouched);
        assert_eq!(untouched, original);

        field.set_dimension_interference(0.10);
        let mut state = original.clone();
        field.apply_conformal_braiding(&mut state);
        assert_ne!(state, original);
        assert!((Field::complex_vector_norm(&state) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn transport_preserves_norms_and_honours_polarity() {
        let dim = 64;
        let mut field = Field::new(1024, dim, 7);
        field.set_dimension_interference(0.12);

        let mut state = unit_complex(dim, 0.17);
        let mut padic = unit_real(dim, 0.43);
        let delta = unit_complex(dim, 0.91);
        let padic_delta = unit_real(dim, 0.05);

        let mut forward = state.clone();
        let mut forward_padic = padic.clone();
        field.apply_prompt_hamiltonian_transport(
            &mut forward,
            &mut forward_padic,
            &delta,
            &padic_delta,
            3,
            1.0,
        );
        assert!((Field::complex_vector_norm(&forward) - 1.0).abs() < 1e-12);
        assert!((Field::real_vector_norm(&forward_padic) - 1.0).abs() < 1e-12);

        let mut reverse = state.clone();
        let mut reverse_padic = padic.clone();
        field.apply_prompt_hamiltonian_transport(
            &mut reverse,
            &mut reverse_padic,
            &delta,
            &padic_delta,
            3,
            -1.0,
        );
        assert!((Field::complex_vector_norm(&reverse) - 1.0).abs() < 1e-12);
        assert_ne!(forward, reverse);

        // Step 0 decays least: its mix must stay strictly smaller than step 40's.
        let mut early = state.clone();
        let mut early_padic = padic.clone();
        field.apply_prompt_hamiltonian_transport(
            &mut early,
            &mut early_padic,
            &delta,
            &padic_delta,
            0,
            1.0,
        );
        let mut late = state.clone();
        let mut late_padic = padic.clone();
        field.apply_prompt_hamiltonian_transport(
            &mut late,
            &mut late_padic,
            &delta,
            &padic_delta,
            40,
            1.0,
        );
        let early_pull = complex_dot(&early, &delta).abs();
        let late_pull = complex_dot(&late, &delta).abs();
        assert!(early_pull > late_pull, "decay did not weaken the pull");
    }

    #[test]
    fn prompt_resonance_pulls_towards_anchors() {
        let mut field = Field::new(1024, 64, 7);
        let alpha = seed_oscillator(&mut field, "alpha", 6, 1.2, 0.2, 0.33);
        seed_oscillator(&mut field, "beta", 5, 1.1, 0.3, 0.71);

        let mut state = unit_complex(64, 0.13);
        let mut padic = unit_real(64, 0.87);
        let original = state.clone();

        // Interference off: reference returns immediately.
        field.inject_prompt_resonance("alpha beta", &mut state, &mut padic);
        assert_eq!(state, original);

        field.set_dimension_interference(0.15);
        field.inject_prompt_resonance("alpha beta", &mut state, &mut padic);
        assert!((Field::complex_vector_norm(&state) - 1.0).abs() < 1e-12);
        assert!((Field::real_vector_norm(&padic) - 1.0).abs() < 1e-12);
        assert_ne!(state, original);

        let alpha_dot = complex_dot(&state, &field.oscs[alpha].query).abs();
        let original_dot = complex_dot(&original, &field.oscs[alpha].query).abs();
        assert!(alpha_dot > original_dot);
    }

    #[test]
    fn anchor_field_is_normalized_and_projected() {
        let field = seeded_field();
        let mut center = Vec::new();
        let mut padic_center = Vec::new();
        field.build_attractor_center(&mut center, &mut padic_center);
        let mut basis = Vec::new();
        let mut padic_basis = Vec::new();
        field.build_attractor_subspace(&center, &padic_center, &mut basis, &mut padic_basis);

        let mut anchor = Vec::new();
        let mut anchor_padic = Vec::new();
        field.build_prompt_anchor_field(
            "alpha beta gamma",
            &center,
            &padic_center,
            &basis,
            &padic_basis,
            &mut anchor,
            &mut anchor_padic,
        );
        assert_eq!(anchor.len(), field.dim);
        assert!((Field::complex_vector_norm(&anchor) - 1.0).abs() < 1e-12);
        assert!((Field::real_vector_norm(&anchor_padic) - 1.0).abs() < 1e-12);
        // 2% of each axis component was removed and the state renormalized.
        assert!(Field::complex_subspace_pressure(&anchor, &basis) < 1.0);

        let mut empty_anchor = Vec::new();
        let mut empty_padic = Vec::new();
        field.build_prompt_anchor_field(
            "zzz",
            &center,
            &padic_center,
            &basis,
            &padic_basis,
            &mut empty_anchor,
            &mut empty_padic,
        );
        assert!(empty_anchor.is_empty());
        assert!(empty_padic.is_empty());
    }

    #[test]
    fn geometry_is_deterministic_across_worker_counts() {
        let build = |threads: usize, parallel_min: usize| {
            let mut field = seeded_field();
            field.set_thread_count(threads);
            field.set_parallel_min_dimensions(parallel_min);
            field.set_dimension_interference(0.12);

            let mut center = Vec::new();
            let mut padic = Vec::new();
            field.build_attractor_center(&mut center, &mut padic);
            let mut basis = Vec::new();
            let mut padic_basis = Vec::new();
            field.build_attractor_subspace(&center, &padic, &mut basis, &mut padic_basis);

            let mut state = unit_complex(field.dim, 0.31);
            field.apply_conformal_braiding(&mut state);
            let mut padic_state = unit_real(field.dim, 0.57);
            let delta = unit_complex(field.dim, 0.73);
            let padic_delta = unit_real(field.dim, 0.19);
            field.apply_prompt_hamiltonian_transport(
                &mut state,
                &mut padic_state,
                &delta,
                &padic_delta,
                2,
                1.0,
            );
            field.inject_prompt_resonance("alpha beta", &mut state, &mut padic_state);
            (center, padic, basis, padic_basis, state, padic_state)
        };

        let serial = build(1, 1 << 30);
        let parallel = build(4, 1);
        assert_eq!(serial.0, parallel.0);
        assert_eq!(serial.1, parallel.1);
        assert_eq!(serial.2, parallel.2);
        assert_eq!(serial.3, parallel.3);
        assert_eq!(serial.4, parallel.4);
        assert_eq!(serial.5, parallel.5);

        let repeated = build(4, 1);
        assert_eq!(parallel.4, repeated.4);
        assert_eq!(parallel.5, repeated.5);
    }
}
