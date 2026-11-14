//! Multi-scale damped-oscillator context waves and the field-state container
//! (reference `src/dzeta/field_state.h`).
//!
//! The context signature is a translation-invariant function of the recent
//! query-token stream: token wave (no position term), three damped rotating
//! banks with horizons 4 / 12 / 48 and RoPE-style per-block rotation. Order
//! and distance live in the smooth rotations, old context decays
//! exponentially, and the same word yields the same base wave at every offset.

use crate::handle::Handle;
use crate::hash::{splitmix64, stable_hash};
use crate::primes::generate_first_primes;
use crate::tokens::tokenize_query;
use crate::zeta::{riemann_siegel_theta, spectral_energy, wrap_phase};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FieldChart {
    pub indices: Vec<usize>,
    pub anchor_prime: u32,
    pub mean_phase: f64,
    pub mean_activation: f64,
    pub locality: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FieldState {
    pub primes: Vec<u32>,
    pub phases: Vec<f64>,
    pub activations: Vec<f64>,
    pub resistances: Vec<f64>,
    pub theta: Vec<f64>,
    pub energy: Vec<f64>,
    pub semantic_charge: Vec<f64>,
    pub zeta_spectrum: Vec<f64>,
    pub padic_coordinates: Vec<f64>,
    pub charts: Vec<FieldChart>,
    pub generation: u64,
}

impl FieldState {
    pub fn size(&self) -> usize {
        self.primes.len()
    }

    pub fn empty(&self) -> bool {
        self.primes.is_empty()
    }

    pub fn resize(&mut self, new_size: usize) {
        self.primes.resize(new_size, 0);
        self.phases.resize(new_size, 0.0);
        self.activations.resize(new_size, 0.0);
        self.resistances.resize(new_size, 0.0);
        self.theta.resize(new_size, 0.0);
        self.energy.resize(new_size, 0.0);
        self.semantic_charge.resize(new_size, 0.0);
        self.zeta_spectrum.resize(new_size, 0.0);
        self.padic_coordinates.resize(new_size, 0.0);
    }
}

#[inline]
pub fn field_unit_from_hash(value: u64) -> f64 {
    (value % 1_000_003) as f64 / 1_000_003.0
}

pub const K_WAVE_HORIZON_LEN: [f64; 3] = [4.0, 12.0, 48.0];
pub const K_WAVE_HORIZON_THETA: [f64; 3] = [0.90, 0.30, 0.075];
pub const K_WAVE_HORIZON_MIX: [f64; 3] = [0.60, 0.25, 0.15];
pub const K_WAVE_FREQUENCY_SPREAD: f64 = 0.125;

/// Position-free token wave: `2 * u - 1` per dimension from a SplitMix stream.
pub fn field_token_wave(token: &str, out: &mut [f64]) {
    let mut seed = stable_hash(token);
    for slot in out.iter_mut() {
        *slot = 2.0 * field_unit_from_hash(splitmix64(&mut seed)) - 1.0;
    }
}

/// Three damped rotating banks (fast/mid/slow horizons).
#[derive(Clone, Debug)]
pub struct FieldWaveAccumulator {
    width: usize,
    blocks: usize,
    lambda: [f64; 3],
    gain: [f64; 3],
    state: [Vec<f64>; 3],
    cos_omega: [Vec<f64>; 3],
    sin_omega: [Vec<f64>; 3],
}

impl FieldWaveAccumulator {
    pub fn new(width: usize) -> Self {
        let blocks = width / 2;
        let mut accumulator = FieldWaveAccumulator {
            width,
            blocks,
            lambda: [0.0; 3],
            gain: [0.0; 3],
            state: [Vec::new(), Vec::new(), Vec::new()],
            cos_omega: [Vec::new(), Vec::new(), Vec::new()],
            sin_omega: [Vec::new(), Vec::new(), Vec::new()],
        };
        for h in 0..3 {
            let lambda = (-1.0 / K_WAVE_HORIZON_LEN[h]).exp();
            accumulator.lambda[h] = lambda;
            // Energy-equalized gains so the mix weights are true energy shares.
            accumulator.gain[h] = K_WAVE_HORIZON_MIX[h] * (1.0 - lambda * lambda).sqrt();
            accumulator.state[h] = vec![0.0; width];
            accumulator.cos_omega[h].resize(blocks, 0.0);
            accumulator.sin_omega[h].resize(blocks, 0.0);
            for k in 0..blocks {
                let spread = if blocks > 1 {
                    K_WAVE_FREQUENCY_SPREAD.powf(k as f64 / (blocks - 1) as f64)
                } else {
                    1.0
                };
                let omega = K_WAVE_HORIZON_THETA[h] * spread;
                accumulator.cos_omega[h][k] = omega.cos();
                accumulator.sin_omega[h][k] = omega.sin();
            }
        }
        accumulator
    }

    pub fn push_wave(&mut self, wave: &[f64]) {
        self.push_wave_with_surprise(wave, 1.0);
    }

    pub fn push_wave_with_surprise(&mut self, wave: &[f64], surprise: f64) {
        let surprise = surprise.clamp(0.22, 1.60);
        for h in 0..3 {
            let state = &mut self.state[h];
            let lambda = self.lambda[h];
            let lambda_att = lambda * (0.94 + 0.08 * (surprise - 0.22) / 1.38);
            for k in 0..self.blocks {
                let a = state[2 * k];
                let b = state[2 * k + 1];
                let c = self.cos_omega[h][k];
                let s = self.sin_omega[h][k];
                state[2 * k] = lambda_att * (a * c - b * s) + surprise * wave[2 * k];
                state[2 * k + 1] = lambda_att * (a * s + b * c) + surprise * wave[2 * k + 1];
            }
            if self.width % 2 != 0 && self.width > 0 {
                let last = self.width - 1;
                state[last] = lambda_att * state[last] + surprise * wave[last];
            }
        }
    }

    pub fn signature_into(&self, signature: &mut Vec<f64>) {
        signature.clear();
        signature.resize(self.width, 0.0);
        for j in 0..self.width {
            signature[j] = self.gain[0] * self.state[0][j]
                + self.gain[1] * self.state[1][j]
                + self.gain[2] * self.state[2][j];
        }
        let norm: f64 = signature.iter().map(|value| value * value).sum::<f64>().sqrt();
        if norm.is_finite() && norm > self.width as f64 * f64::EPSILON * 10.0 {
            for value in signature.iter_mut() {
                *value /= norm;
            }
        }
    }
}

pub const K_ADELIC_PRIMES: [u32; 3] = [2, 3, 5];
pub const K_ADELIC_KAPPA: f64 = 0.18;

#[inline]
pub fn adelic_j(p: u32, q: u32) -> f64 {
    1.0 / f64::from(p.max(q))
}

/// Adelic 9-wave (3 horizons x 3 p-adic branches) Gross-Pitaevskii bank.
#[derive(Clone, Debug)]
pub struct FieldWaveAdelicAccumulator {
    width: usize,
    blocks: usize,
    lambda: [[f64; 3]; 3],
    gain: [[f64; 3]; 3],
    state: [[Vec<f64>; 3]; 3],
    cos_omega: [[Vec<f64>; 3]; 3],
    sin_omega: [[Vec<f64>; 3]; 3],
}

impl FieldWaveAdelicAccumulator {
    pub fn new(width: usize) -> Self {
        let blocks = width / 2;
        let mut accumulator = FieldWaveAdelicAccumulator {
            width,
            blocks,
            lambda: [[0.0; 3]; 3],
            gain: [[0.0; 3]; 3],
            state: std::array::from_fn(|_| std::array::from_fn(|_| Vec::new())),
            cos_omega: std::array::from_fn(|_| std::array::from_fn(|_| Vec::new())),
            sin_omega: std::array::from_fn(|_| std::array::from_fn(|_| Vec::new())),
        };
        for h in 0..3 {
            for pi in 0..3 {
                let p_value = f64::from(K_ADELIC_PRIMES[pi]);
                let lambda = (-p_value / K_WAVE_HORIZON_LEN[h]).exp();
                accumulator.lambda[h][pi] = lambda;
                let base_gain =
                    K_WAVE_HORIZON_MIX[h] * (1.0 - lambda * lambda).sqrt();
                accumulator.gain[h][pi] = base_gain / p_value;
                accumulator.state[h][pi] = vec![0.0; width];
                accumulator.cos_omega[h][pi].resize(blocks, 0.0);
                accumulator.sin_omega[h][pi].resize(blocks, 0.0);
                for k in 0..blocks {
                    let spread = if blocks > 1 {
                        K_WAVE_FREQUENCY_SPREAD.powf(k as f64 / (blocks - 1) as f64)
                    } else {
                        1.0
                    };
                    let omega = K_WAVE_HORIZON_THETA[h] * spread / p_value;
                    accumulator.cos_omega[h][pi][k] = omega.cos();
                    accumulator.sin_omega[h][pi][k] = omega.sin();
                }
            }
        }
        accumulator
    }

    pub fn push_adelic_wave(&mut self, wave: &[f64], surprise: f64) {
        self.push_wave(wave, surprise);
    }

    pub fn push_wave(&mut self, wave: &[f64], surprise: f64) {
        for h in 0..3 {
            for pi in 0..3 {
                let state = &mut self.state[h][pi];
                let lambda = self.lambda[h][pi];
                for k in 0..self.blocks {
                    let a = state[2 * k];
                    let b = state[2 * k + 1];
                    let c = self.cos_omega[h][pi][k];
                    let s = self.sin_omega[h][pi][k];
                    state[2 * k] = lambda * (a * c - b * s) + surprise * wave[2 * k];
                    state[2 * k + 1] = lambda * (a * s + b * c) + surprise * wave[2 * k + 1];
                }
                if self.width % 2 != 0 && self.width > 0 {
                    let last = self.width - 1;
                    state[last] = lambda * state[last] + surprise * wave[last];
                }
            }
        }
        // Strang symplectic cubic step: per-block phase rotation, J-coupled.
        for h in 0..3 {
            for k in 0..self.blocks {
                for pi in 0..3 {
                    let mut sum = 0.0;
                    for qi in 0..3 {
                        let p_value = f64::from(K_ADELIC_PRIMES[pi]);
                        let q_value = f64::from(K_ADELIC_PRIMES[qi]);
                        let j_value = adelic_j(p_value as u32, q_value as u32);
                        let qa = self.state[h][qi][2 * k];
                        let qb = if 2 * k + 1 < self.width {
                            self.state[h][qi][2 * k + 1]
                        } else {
                            0.0
                        };
                        sum += j_value * (qa * qa + qb * qb);
                    }
                    let theta = K_ADELIC_KAPPA * sum;
                    let c = theta.cos();
                    let s = theta.sin();
                    let state_p = &mut self.state[h][pi];
                    let a = state_p[2 * k];
                    let b = state_p[2 * k + 1];
                    state_p[2 * k] = a * c - b * s;
                    state_p[2 * k + 1] = a * s + b * c;
                }
            }
            if self.width % 2 != 0 && self.width > 0 {
                let j = self.width - 1;
                for pi in 0..3 {
                    let mut sum = 0.0;
                    for qi in 0..3 {
                        let p_value = f64::from(K_ADELIC_PRIMES[pi]);
                        let q_value = f64::from(K_ADELIC_PRIMES[qi]);
                        let j_value = adelic_j(p_value as u32, q_value as u32);
                        sum += j_value * self.state[h][qi][j] * self.state[h][qi][j];
                    }
                    self.state[h][pi][j] *= (K_ADELIC_KAPPA * sum).cos();
                }
            }
        }
    }

    pub fn signature_into(&self, signature: &mut Vec<f64>) {
        signature.clear();
        signature.resize(self.width, 0.0);
        for j in 0..self.width {
            let mut acc = 0.0;
            for h in 0..3 {
                for pi in 0..3 {
                    acc += self.gain[h][pi] * self.state[h][pi][j];
                }
            }
            signature[j] = acc;
        }
        let norm: f64 = signature.iter().map(|value| value * value).sum::<f64>().sqrt();
        if norm.is_finite() && norm > self.width as f64 * f64::EPSILON * 10.0 {
            for value in signature.iter_mut() {
                *value /= norm;
            }
        }
    }
}

/// Adelic context signature (9-wave bank).
pub fn field_impulse_adelic_signature(text: &str, width: usize) -> Vec<f64> {
    let mut signature = vec![0.0; width];
    if width == 0 {
        return signature;
    }
    let mut accumulator = FieldWaveAdelicAccumulator::new(width);
    let mut wave = vec![0.0; width];
    for token in tokenize_query(text) {
        field_token_wave(&token, &mut wave);
        accumulator.push_adelic_wave(&wave, 1.0);
    }
    accumulator.signature_into(&mut signature);
    signature
}

/// Context signature consumed by `learn()` and `forward()`.
pub fn field_impulse_signature(text: &str, width: usize) -> Vec<f64> {
    let mut signature = vec![0.0; width];
    if width == 0 {
        return signature;
    }
    let mut accumulator = FieldWaveAccumulator::new(width);
    let mut wave = vec![0.0; width];
    for token in tokenize_query(text) {
        field_token_wave(&token, &mut wave);
        accumulator.push_wave(&wave);
    }
    accumulator.signature_into(&mut signature);
    signature
}

pub fn field_cosine_similarity(left: &[f64], right: &[f64]) -> f64 {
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
    let floor = count as f64 * f64::EPSILON * f64::EPSILON;
    if !left_norm.is_finite() || !right_norm.is_finite() || left_norm <= floor || right_norm <= floor {
        return 0.0;
    }
    (dot / (left_norm * right_norm).sqrt()).clamp(-1.0, 1.0)
}

pub fn build_field_charts(field: &FieldState, chart_count: usize) -> Vec<FieldChart> {
    if field.empty() {
        return Vec::new();
    }
    let chart_count = chart_count.clamp(1, field.size());
    let mut charts = vec![FieldChart::default(); chart_count];
    for i in 0..field.size() {
        let chart_index = field.primes[i] as usize % chart_count;
        charts[chart_index].indices.push(i);
    }
    for chart in charts.iter_mut() {
        if chart.indices.is_empty() {
            continue;
        }
        chart.anchor_prime = field.primes[chart.indices[0]];
        let mut phase_sum = 0.0;
        let mut activation_sum = 0.0;
        let mut locality_sum = 0.0;
        for &index in &chart.indices {
            phase_sum += field.phases[index];
            activation_sum += field.activations[index];
            locality_sum += 1.0 / (1.0 + field.padic_coordinates[index].abs());
        }
        let denominator = chart.indices.len() as f64;
        chart.mean_phase = phase_sum / denominator;
        chart.mean_activation = activation_sum / denominator;
        chart.locality = locality_sum / denominator;
    }
    charts
}

pub fn make_field_state(handles: &[Handle], impulse: &str, limit: usize) -> FieldState {
    let take = if limit == 0 { handles.len() } else { limit.min(handles.len()) };
    let mut field = FieldState::default();
    field.primes.reserve(take);
    field.phases.reserve(take);
    field.activations.reserve(take);
    field.resistances.reserve(take);
    field.theta.reserve(take);
    field.energy.reserve(take);
    field.padic_coordinates.reserve(take);
    field.zeta_spectrum.reserve(take);
    field.semantic_charge = field_impulse_signature(impulse, take);

    for (i, handle) in handles.iter().take(take).enumerate() {
        field.primes.push(handle.prime);
        field.phases.push(handle.phase);
        field.activations.push(handle.activation);
        field.resistances.push(handle.resistance);
        field.theta.push(handle.theta);
        field.energy.push(handle.energy);
        let charge = field.semantic_charge[i];
        field.padic_coordinates.push(
            f64::from(handle.prime % 997).ln_1p() * (1.0 + charge),
        );
        field.zeta_spectrum.push(
            (handle.theta + handle.phase).cos() * (handle.energy.max(0.0) + 1.0).sqrt(),
        );
    }
    field.charts = build_field_charts(&field, 4);
    field
}

pub fn make_seed_field_state(impulse: &str, count: usize) -> FieldState {
    let count = count.max(1);
    let primes = generate_first_primes(count);
    let mut field = FieldState {
        primes,
        ..FieldState::default()
    };
    field.semantic_charge = field_impulse_signature(impulse, count);
    field.phases.reserve(count);
    field.activations.reserve(count);
    field.resistances.reserve(count);
    field.theta.reserve(count);
    field.energy.reserve(count);
    field.padic_coordinates.reserve(count);
    field.zeta_spectrum.reserve(count);
    let mut spectrum = Vec::with_capacity(count);
    for i in 0..count {
        let prime = field.primes[i];
        let charge = field.semantic_charge[i];
        let theta = riemann_siegel_theta(f64::from(prime));
        let phase = wrap_phase(theta + charge);
        let energy = spectral_energy(prime, 32);
        field.phases.push(phase);
        field.activations.push((0.45 + 0.35 * charge.abs()).clamp(0.0, 1.0));
        field.resistances.push((0.55 - 0.10 * charge).clamp(0.05, 1.0));
        field.theta.push(theta);
        field.energy.push(energy);
        field.padic_coordinates.push(
            f64::from(prime % 997).ln_1p() * (1.0 + charge),
        );
        spectrum.push((phase + theta).cos() * (energy.max(0.0) + 1.0).sqrt());
    }
    field.zeta_spectrum = spectrum;
    field.charts = build_field_charts(&field, 4);
    field
}

pub fn normalize_field_state(field: &mut FieldState) {
    let count = field.size();
    field.phases.resize(count, 0.0);
    field.activations.resize(count, 0.0);
    field.resistances.resize(count, 0.5);
    field.theta.resize(count, 0.0);
    field.energy.resize(count, 0.0);
    field.semantic_charge.resize(count, 0.0);
    field.zeta_spectrum.resize(count, 0.0);
    field.padic_coordinates.resize(count, 0.0);
    for phase in field.phases.iter_mut() {
        *phase = wrap_phase(*phase);
    }
    for activation in field.activations.iter_mut() {
        *activation = activation.clamp(0.0, 1.0);
    }
    for resistance in field.resistances.iter_mut() {
        *resistance = resistance.clamp(0.0, 1.0);
    }
    field.charts = build_field_charts(field, 4);
}

pub fn append_field_handle(
    field: &mut FieldState,
    prime: u32,
    phase: f64,
    activation: f64,
    semantic_charge: f64,
) {
    field.primes.push(prime);
    field.phases.push(wrap_phase(phase));
    field.activations.push(activation.clamp(0.0, 1.0));
    field.resistances.push(0.5);
    let theta = riemann_siegel_theta(f64::from(prime));
    let energy = spectral_energy(prime, 32);
    field.theta.push(theta);
    field.energy.push(energy);
    field.semantic_charge.push(semantic_charge);
    let last_phase = *field.phases.last().unwrap();
    field.zeta_spectrum.push((last_phase + theta).cos() * (energy.max(0.0) + 1.0).sqrt());
    field.padic_coordinates.push(
        f64::from(prime % 997).ln_1p() * (1.0 + semantic_charge),
    );
    field.generation += 1;
    normalize_field_state(field);
}

pub fn field_geometry_signature(field: &FieldState) -> u64 {
    let mut hash: u64 = 1_469_598_103_934_665_603;
    for i in 0..field.size() {
        let phase_bucket =
            ((wrap_phase(field.phases[i]) + crate::zeta::DZETA_PI) * 1000.0) as u64;
        hash ^= u64::from(field.primes[i])
            .wrapping_add(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(hash << 6)
            .wrapping_add(hash >> 2);
        hash ^= phase_bucket
            .wrapping_add(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(hash << 6)
            .wrapping_add(hash >> 2);
    }
    hash ^= field
        .generation
        .wrapping_add(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(hash << 6)
        .wrapping_add(hash >> 2);
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave_is_position_free_and_normalized() {
        let a = field_impulse_signature("red apple", 64);
        let b = field_impulse_signature("red apple", 64);
        assert_eq!(a, b);
        let norm: f64 = a.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-9, "norm = {norm}");
        assert_eq!(a.len(), 64);
    }

    #[test]
    fn context_order_changes_signature() {
        let ab = field_impulse_signature("red apple", 64);
        let ba = field_impulse_signature("apple red", 64);
        assert!(field_cosine_similarity(&ab, &ba) < 0.99);
    }

    #[test]
    fn adelic_signature_is_normalized() {
        let signature = field_impulse_adelic_signature("blue ocean", 64);
        let norm: f64 = signature.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-9);
    }

    #[test]
    fn seed_field_state_is_consistent() {
        let field = make_seed_field_state("hello world", 16);
        assert_eq!(field.size(), 16);
        assert_eq!(field.primes[0], 2);
        assert_eq!(field.charts.len(), 4);
        assert!(field.phases.iter().all(|phase| (-std::f64::consts::PI..=std::f64::consts::PI).contains(phase)));
    }
}
