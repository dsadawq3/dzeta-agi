//! The Weyl transform of a context signature: the amplitude vector and the
//! p-adic seed vector every learned state is projected from.
//!
//! Reference: `token_field.h:2415-2601` (`seed_weyl_transform*`,
//! `apply_dimensional_interference`) and the free `padic_norm`
//! (`token_field.h:59-67`).
//!
//! The dither recurrence is the only delicate part. The reference restarts it
//! from the closed form on fixed 64-dimension boundaries and advances it with
//! the sin/cos rotation, so any partition of `[0, dim)` gives bit-identical
//! output. Here every dimension index recomputes its own block prefix, which
//! reproduces the running values exactly and lets rayon own the loop.

use rayon::prelude::*;

use crate::cx::Cx;
use crate::field_state::field_impulse_signature;
use crate::hash::{splitmix64, stable_hash};

/// The dither recurrence restarts from the closed form on this stride
/// (reference `dither_block`).
const DITHER_BLOCK: usize = 64;

/// Prime-seeded stack capacity of the reference (`seed_stack_capacity`); the
/// constructor seeds at most this many primes.
const DITHER_CAPACITY: usize = 128;

/// p-adic norm `p^-v_p(x)`, with the reference's scaling loops.
///
/// `p < 2` and non-finite `x` have no valid valuation (the loops below would
/// never terminate), so both return `0`.
pub fn padic_norm(x: f64, p: u32) -> f64 {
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

impl super::Field {
    /// Weyl transform of an explicit `signature`.
    ///
    /// `signature` may be shorter than the prime table; missing entries count
    /// as a zero charge (the reference reads out of bounds there, which is
    /// undefined behaviour, so this is the defined reading).
    pub(crate) fn seed_weyl_transform_from_signature(
        &self,
        signature: &[f64],
        ampl: &mut Vec<Cx>,
        padic: &mut Vec<f64>,
        impulse_for_di: &str,
        enable_dimensional_interference: bool,
        allow_parallel: bool,
    ) {
        let dim = self.dim;
        ampl.clear();
        ampl.resize(dim, Cx::ZERO);
        padic.clear();
        padic.resize(dim, 0.0);
        if self.seed_primes.is_empty() {
            return;
        }

        let primes = &self.seed_primes;
        let n = primes.len().min(DITHER_CAPACITY);

        let mut charges = vec![0.0f64; n];
        let mut seed_weight = vec![0.0f64; n];
        let mut padic_base = 0.0f64;
        for i in 0..n {
            let charge = signature.get(i).copied().unwrap_or(0.0);
            let act = (0.45 + 0.35 * charge.abs()).clamp(0.0, 1.0);
            let en = self.seed_energy[i];
            charges[i] = charge;
            seed_weight[i] = act * en;
            let padic_coordinate = self.seed_padic_log[i] * (1.0 + charge);
            padic_base +=
                act * en * padic_norm(padic_coordinate, primes[i % primes.len()] % 997 + 2);
        }
        if padic_base.abs() > 1.0e-30 {
            for value in padic.iter_mut() {
                *value = padic_base;
            }
        }

        // The per-prime rotation is independent of the dimension index, so the
        // reference hoists it out of the loop and so do we.
        let mut step_sin = [0.0f64; DITHER_CAPACITY];
        let mut step_cos = [0.0f64; DITHER_CAPACITY];
        for i in 0..n {
            let step_phase = charges[i] * 12.9898;
            step_sin[i] = step_phase.sin();
            step_cos[i] = step_phase.cos();
        }

        let compute_dim = |z: usize| -> Cx {
            let block_start = z - (z % DITHER_BLOCK);
            let mut dither_sin = [0.0f64; DITHER_CAPACITY];
            let mut dither_cos = [0.0f64; DITHER_CAPACITY];
            for i in 0..n {
                let start_phase = charges[i] * (block_start as f64 + 1.0) * 12.9898
                    + self.seed_prime_phase[i];
                dither_sin[i] = start_phase.sin();
                dither_cos[i] = start_phase.cos();
            }
            for _ in block_start..z {
                for i in 0..n {
                    let next_sin =
                        dither_sin[i] * step_cos[i] + dither_cos[i] * step_sin[i];
                    let next_cos =
                        dither_cos[i] * step_cos[i] - dither_sin[i] * step_sin[i];
                    dither_sin[i] = next_sin;
                    dither_cos[i] = next_cos;
                }
            }
            let zr = self.zeta_basis[z];
            let mut sum_re = 0.0f64;
            let mut sum_im = 0.0f64;
            for i in 0..n {
                let phase_dither = 0.03 * dither_sin[i];
                let phase = self.seed_theta[i] * zr + charges[i] * 0.5 + phase_dither;
                let weight = seed_weight[i];
                sum_re += weight * phase.cos();
                sum_im += weight * phase.sin();
            }
            Cx::new(sum_re, sum_im)
        };

        let workers = if allow_parallel {
            self.effective_thread_count(dim)
        } else {
            1
        };
        if workers <= 1 {
            for (z, slot) in ampl.iter_mut().enumerate() {
                *slot = compute_dim(z);
            }
        } else {
            // Order-preserving: every index computes itself, so the collected
            // vector is identical to the sequential one for any worker count.
            let block = dim.div_ceil(workers).max(1);
            let computed: Vec<Cx> = (0..dim)
                .into_par_iter()
                .with_min_len(block)
                .map(compute_dim)
                .collect();
            ampl.copy_from_slice(&computed);
        }

        Self::normalize_complex(ampl);
        if enable_dimensional_interference && !impulse_for_di.is_empty() {
            self.apply_dimensional_interference(impulse_for_di, signature, ampl);
        }
        Self::normalize_real(padic);
    }

    /// `signature = field_impulse_signature(impulse, seed_primes.len())`.
    pub(crate) fn seed_weyl_transform_into(
        &self,
        impulse: &str,
        ampl: &mut Vec<Cx>,
        padic: &mut Vec<f64>,
        enable_dimensional_interference: bool,
        allow_parallel: bool,
    ) {
        let signature = field_impulse_signature(impulse, self.seed_primes.len());
        self.seed_weyl_transform_from_signature(
            &signature,
            ampl,
            padic,
            impulse,
            enable_dimensional_interference,
            allow_parallel,
        );
    }

    /// Amplitude and p-adic seed vectors for `impulse`.
    pub(crate) fn seed_weyl_transform(
        &self,
        impulse: &str,
        allow_parallel: bool,
    ) -> (Vec<Cx>, Vec<f64>) {
        let mut ampl = Vec::new();
        let mut padic = Vec::new();
        self.seed_weyl_transform_into(impulse, &mut ampl, &mut padic, true, allow_parallel);
        (ampl, padic)
    }

    /// Folds shifted copies of `ampl` back into it, gated by the signature
    /// charge. No-op below 8 dimensions, on an empty signature, or when
    /// `dimension_interference` is 0.
    pub(crate) fn apply_dimensional_interference(
        &self,
        impulse: &str,
        signature: &[f64],
        ampl: &mut Vec<Cx>,
    ) {
        if self.dimension_interference <= 0.0 || ampl.len() < 8 || signature.is_empty() {
            return;
        }

        let source: Vec<Cx> = ampl.clone();
        let count = source.len();
        let mut state = stable_hash(impulse)
            ^ ((count as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut next_shift = || -> usize {
            (1 + (splitmix64(&mut state) % (count as u64 - 1))) as usize
        };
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
        let strength = (self.dimension_interference * dim_gain).min(0.65);
        let fold_scale = (count as f64).sqrt();

        for z in 0..count {
            let ia = (z + shift_a) % count;
            let ib = (z * stride + shift_b) % count;
            let ic = (z + shift_c) % count;
            let charge = signature[z % signature.len()];
            let gate = 0.55 + 0.45 * charge.abs();
            let phase_gate = Cx::new(1.0 + 0.15 * charge, 0.35 * charge);
            let folded = fold_scale
                * (source[ia] * source[ib].conj()
                    + 0.5 * source[z] * source[ic].conj());
            ampl[z] = source[z] + strength * gate * phase_gate * folded;
        }
        Self::normalize_complex(ampl);
    }
}

#[cfg(test)]
mod tests {
    use crate::cx::Cx;
    use crate::field::signature::padic_norm;
    use crate::field::Field;

    fn field() -> Field {
        Field::new(1024, 192, 7)
    }

    fn vector_norm(values: &[Cx]) -> f64 {
        values.iter().map(|v| v.norm()).sum::<f64>().sqrt()
    }

    fn real_norm(values: &[f64]) -> f64 {
        values.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    #[test]
    fn transform_is_normalized_and_full_length() {
        let field = field();
        let (ampl, padic) = field.seed_weyl_transform("red apple", false);
        assert_eq!(ampl.len(), field.dimensions());
        assert_eq!(padic.len(), field.dimensions());
        assert!(ampl.iter().all(|v| v.is_finite()));
        assert!(padic.iter().all(|v| v.is_finite()));
        assert!((vector_norm(&ampl) - 1.0).abs() < 1e-12);
        assert!((real_norm(&padic) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn parallel_and_sequential_are_bit_identical() {
        let mut field = field();
        // Force the parallel branch on a small dimension.
        field.set_parallel_min_dimensions(1);
        field.set_thread_count(4);
        let (par_ampl, par_padic) = field.seed_weyl_transform("red apple", true);
        let (seq_ampl, seq_padic) = field.seed_weyl_transform("red apple", false);
        assert_eq!(par_ampl, seq_ampl);
        assert_eq!(par_padic, seq_padic);

        // A single worker must also reproduce it, as must a second run.
        field.set_thread_count(1);
        let (one_ampl, one_padic) = field.seed_weyl_transform("red apple", true);
        assert_eq!(one_ampl, seq_ampl);
        assert_eq!(one_padic, seq_padic);
    }

    #[test]
    fn running_dither_matches_the_reference_loop() {
        // Independent transcription of the reference range loop: one running
        // dither state, restarted from the closed form every 64 dimensions.
        // The ported per-index recomputation must agree bit for bit.
        let field = field();
        let signature = vec![0.3f64; 64];
        let n = field.seed_primes.len();
        let mut expected = Vec::with_capacity(field.dimensions());
        let mut dither_sin = vec![0.0f64; n];
        let mut dither_cos = vec![0.0f64; n];
        let mut step_sin = vec![0.0f64; n];
        let mut step_cos = vec![0.0f64; n];
        for i in 0..n {
            let step_phase = signature[i] * 12.9898;
            step_sin[i] = step_phase.sin();
            step_cos[i] = step_phase.cos();
        }
        let init = |z0: usize, sin: &mut [f64], cos: &mut [f64]| {
            for i in 0..n {
                let start_phase = signature[i] * (z0 as f64 + 1.0) * 12.9898
                    + field.seed_prime_phase[i];
                sin[i] = start_phase.sin();
                cos[i] = start_phase.cos();
            }
        };
        init(0, &mut dither_sin, &mut dither_cos);
        for z in 0..field.dimensions() {
            if z != 0 && z % 64 == 0 {
                init(z, &mut dither_sin, &mut dither_cos);
            }
            let zr = field.zeta_basis[z];
            let mut sum_re = 0.0f64;
            let mut sum_im = 0.0f64;
            for i in 0..n {
                let act = (0.45 + 0.35 * signature[i].abs()).clamp(0.0, 1.0);
                let weight = act * field.seed_energy[i];
                let phase = field.seed_theta[i] * zr
                    + signature[i] * 0.5
                    + 0.03 * dither_sin[i];
                sum_re += weight * phase.cos();
                sum_im += weight * phase.sin();
            }
            expected.push(Cx::new(sum_re, sum_im));
            for i in 0..n {
                let next_sin = dither_sin[i] * step_cos[i] + dither_cos[i] * step_sin[i];
                let next_cos = dither_cos[i] * step_cos[i] - dither_sin[i] * step_sin[i];
                dither_sin[i] = next_sin;
                dither_cos[i] = next_cos;
            }
        }
        let norm = expected.iter().map(|v| v.norm()).sum::<f64>().sqrt();
        for value in expected.iter_mut() {
            *value /= norm;
        }

        let mut ampl = Vec::new();
        let mut padic = Vec::new();
        field.seed_weyl_transform_from_signature(
            &signature,
            &mut ampl,
            &mut padic,
            "",
            false,
            false,
        );
        assert_eq!(ampl, expected);
    }

    #[test]
    fn empty_and_short_signatures_stay_finite() {
        let field = field();
        let (ampl, padic) = field.seed_weyl_transform("", false);
        assert!(ampl.iter().all(|v| v.is_finite()));
        assert!(padic.iter().all(|v| v.is_finite()));
        assert!((vector_norm(&ampl) - 1.0).abs() < 1e-12);
        assert!((real_norm(&padic) - 1.0).abs() < 1e-12);

        // A signature far shorter than the 64-entry prime table must not panic
        // and must still produce a unit vector.
        let mut short_ampl = Vec::new();
        let mut short_padic = Vec::new();
        field.seed_weyl_transform_from_signature(
            &[0.25],
            &mut short_ampl,
            &mut short_padic,
            "gate",
            true,
            false,
        );
        assert_eq!(short_ampl.len(), field.dimensions());
        assert!(short_ampl.iter().all(|v| v.is_finite()));
        assert!((vector_norm(&short_ampl) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn dimensional_interference_changes_and_renormalizes() {
        let plain = field();
        let (base, _) = plain.seed_weyl_transform("red apple", false);

        let mut folded = field();
        folded.set_dimension_interference(0.2);
        let (with_di, _) = folded.seed_weyl_transform("red apple", false);
        assert_ne!(base, with_di);
        assert!((vector_norm(&with_di) - 1.0).abs() < 1e-12);

        // Disabling the switch must give back the untouched transform even
        // with a non-zero strength.
        let mut disabled = Vec::new();
        let mut disabled_padic = Vec::new();
        let signature = crate::field_state::field_impulse_signature("red apple", 64);
        folded.seed_weyl_transform_from_signature(
            &signature,
            &mut disabled,
            &mut disabled_padic,
            "red apple",
            false,
            false,
        );
        assert_eq!(disabled, base);
    }

    #[test]
    fn apply_dimensional_interference_guards() {
        let mut field = field();
        field.set_dimension_interference(0.3);
        let (mut ampl, _) = field.seed_weyl_transform("red apple", false);
        let before = ampl.clone();

        // Empty signature and short vectors are left alone.
        field.apply_dimensional_interference("red apple", &[], &mut ampl);
        assert_eq!(ampl, before);
        let mut tiny = vec![Cx::new(1.0, 0.0); 4];
        let tiny_before = tiny.clone();
        let signature = vec![0.5f64; 64];
        field.apply_dimensional_interference("red apple", &signature, &mut tiny);
        assert_eq!(tiny, tiny_before);

        // Zero strength is also a no-op.
        field.set_dimension_interference(0.0);
        field.apply_dimensional_interference("red apple", &signature, &mut ampl);
        assert_eq!(ampl, before);
    }

    #[test]
    fn different_impulses_give_different_amplitudes() {
        let field = field();
        let (a, _) = field.seed_weyl_transform("red apple", false);
        let (b, _) = field.seed_weyl_transform("blue ocean", false);
        assert_ne!(a, b);
    }

    #[test]
    fn padic_norm_known_values() {
        // v_2(8) = 3 -> 2^-3
        assert_eq!(padic_norm(8.0, 2), 0.125);
        // v_2(1) = 0 -> 2^0
        assert_eq!(padic_norm(1.0, 2), 1.0);
        // v_2(1/4) = -2 -> 2^2
        assert_eq!(padic_norm(0.25, 2), 4.0);
        // The reference loops overshoot: they scale until the magnitude lands
        // near 1, so 12 -> 0.75 costs four divisions and one multiplication
        // back (2^-3 instead of the true 2^-2) and 6 lands on 2^-2 instead of
        // 2^-1. Kept verbatim; the p-adic coordinates feeding it are logs.
        assert_eq!(padic_norm(12.0, 2), 0.125);
        assert_eq!(padic_norm(6.0, 2), 0.25);
        // v_3(9) = 2 -> 3^-2
        assert!((padic_norm(9.0, 3) - 1.0 / 9.0).abs() < 1e-15);

        // Degenerate inputs.
        assert_eq!(padic_norm(8.0, 0), 0.0);
        assert_eq!(padic_norm(8.0, 1), 0.0);
        assert_eq!(padic_norm(0.0, 2), 0.0);
        assert_eq!(padic_norm(1e-40, 2), 0.0);
        assert_eq!(padic_norm(f64::INFINITY, 2), 0.0);
        assert_eq!(padic_norm(f64::NAN, 2), 0.0);
    }
}
