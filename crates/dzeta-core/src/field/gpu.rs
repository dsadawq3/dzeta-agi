//! Optional GPU acceleration.
//!
//! The CPU scorer spends its time streaming candidate vectors; the RX 580
//! reaches ~160 GB/s on exactly this shape, so the dots are computed on the
//! card and the CPU only applies the (cheap) scoring formula. Everything else
//! — rollout, sampling, state updates, persistence — stays on the CPU.
//!
//! Enabled with `DZETA_GPU=1` or `Field::set_gpu(true)`. With the `gpu` feature
//! off this file compiles to no-ops, so the default build has no wgpu
//! dependency at all.

use crate::cx::Cx;
use crate::field::generate::{CandidateDots, CandidateStatic};

#[cfg(feature = "gpu")]
pub(crate) struct GpuState {
    scorer: dzeta_gpu::GpuScorer,
    keys: dzeta_gpu::GpuKeys,
    weyl: Option<dzeta_gpu::GpuWeyl>,
    revision: u64,
    count: usize,
}

#[cfg(feature = "gpu")]
impl GpuState {
    fn matches(&self, revision: u64, count: usize) -> bool {
        self.revision == revision && self.count == count
    }
}

#[cfg(feature = "gpu")]
fn interleave_complex(values: &[Cx], dim: usize, out: &mut [f32], offset: usize) {
    let span = values.len().min(dim);
    let base = offset * dim * 2;
    for j in 0..span {
        out[base + 2 * j] = values[j].re as f32;
        out[base + 2 * j + 1] = values[j].im as f32;
    }
}

#[cfg(feature = "gpu")]
fn write_real(values: &[f64], dim: usize, out: &mut [f32], offset: usize) {
    let span = values.len().min(dim);
    let base = offset * dim;
    for j in 0..span {
        out[base + j] = values[j] as f32;
    }
}

#[cfg(feature = "gpu")]
impl super::Field {
    /// Turns the GPU path on or off (no-op when the feature is compiled out).
    pub fn set_gpu(&mut self, enabled: bool) {
        self.gpu_requested = enabled;
    }

    pub fn gpu_active(&self) -> bool {
        self.gpu.is_some()
    }

    /// Uploads the candidate and oscillator-level tensors once per revision.
    fn gpu_ensure(&mut self, statics: &[CandidateStatic]) -> bool {
        let dim = self.dim;
        let count = statics.len();
        let osc_count = self.oscs.len();
        if count == 0 || osc_count == 0 {
            return false;
        }
        if let Some(state) = &self.gpu {
            if state.matches(self.revision, count) {
                return true;
            }
        }

        let mut keys = vec![0f32; count * dim * 2];
        let mut padic = vec![0f32; count * dim];
        let mut neg_key = vec![0f32; count * dim * 2];
        let mut neg_padic = vec![0f32; count * dim];
        let mut transition = vec![0f32; count * dim * 2];
        let mut query = vec![0f32; count * dim * 2];

        for (k, cs) in statics.iter().enumerate() {
            let (key, padic_src, neg_key_src, neg_padic_src, transition_src, query_src) = {
                let oscillator = &self.oscs[cs.oscillator];
                match super::generate::prototype_vectors(oscillator, cs.prototype) {
                    Some(prototype) => (
                        &prototype.key,
                        &prototype.padic_signature,
                        &prototype.negative_key,
                        &prototype.negative_padic_signature,
                        &prototype.transition,
                        &prototype.query,
                    ),
                    None => (
                        &oscillator.key,
                        &oscillator.padic_signature,
                        &oscillator.negative_key,
                        &oscillator.negative_padic_signature,
                        &oscillator.transition,
                        &oscillator.query,
                    ),
                }
            };
            interleave_complex(key, dim, &mut keys, k);
            write_real(padic_src, dim, &mut padic, k);
            interleave_complex(neg_key_src, dim, &mut neg_key, k);
            write_real(neg_padic_src, dim, &mut neg_padic, k);
            interleave_complex(transition_src, dim, &mut transition, k);
            interleave_complex(query_src, dim, &mut query, k);
        }

        let mut scorer = match dzeta_gpu::GpuScorer::new(count, dim) {
            Ok(scorer) => scorer,
            Err(error) => {
                eprintln!("dzeta: GPU unavailable, staying on the CPU: {error}");
                self.gpu_requested = false;
                self.gpu = None;
                return false;
            }
        };
        let batch = dzeta_gpu::CandidateBatch {
            keys: &keys,
            padic: &padic,
            neg_key: &neg_key,
            neg_padic: &neg_padic,
            transition: &transition,
            query: &query,
        };
        // Compensated accumulation is the default: it costs ~24% and keeps the
        // generated text identical to the f64 CPU path. `DZETA_GPU_FAST=1`
        // switches back to plain f32 for speed measurements.
        if std::env::var_os("DZETA_GPU_FAST").is_none() {
            scorer.set_precise(true);
        }
        if let Err(error) = scorer.upload(&batch) {
            eprintln!("dzeta: GPU upload failed, staying on the CPU: {error}");
            self.gpu_requested = false;
            self.gpu = None;
            return false;
        }

        let mut osc_keys = vec![0f32; osc_count * dim * 2];
        for (i, oscillator) in self.oscs.iter().enumerate() {
            interleave_complex(&oscillator.key, dim, &mut osc_keys, i);
        }
        let mut keys_scorer = match dzeta_gpu::GpuKeys::new(osc_count, dim) {
            Ok(scorer) => scorer,
            Err(error) => {
                eprintln!("dzeta: GPU keys scorer unavailable: {error}");
                self.gpu_requested = false;
                self.gpu = None;
                return false;
            }
        };
        if std::env::var_os("DZETA_GPU_FAST").is_none() {
            keys_scorer.set_precise(true);
        }
        if let Err(error) = keys_scorer.upload(&osc_keys) {
            eprintln!("dzeta: GPU keys upload failed: {error}");
            self.gpu_requested = false;
            self.gpu = None;
            return false;
        }

        let weyl = self.gpu_build_weyl();
        self.gpu = Some(GpuState {
            scorer,
            keys: keys_scorer,
            weyl,
            revision: self.revision,
            count,
        });
        true
    }

    fn gpu_build_weyl(&self) -> Option<dzeta_gpu::GpuWeyl> {
        let constants = dzeta_gpu::WeylConstants {
            primes: self.seed_primes.clone(),
            theta: self.seed_theta.iter().map(|value| *value as f32).collect(),
            energy: self.seed_energy.iter().map(|value| *value as f32).collect(),
            padic_log: self.seed_padic_log.iter().map(|value| *value as f32).collect(),
            prime_phase: self.seed_prime_phase.iter().map(|value| *value as f32).collect(),
            zeta_basis: self.zeta_basis.iter().map(|value| *value as f32).collect(),
        };
        match dzeta_gpu::GpuWeyl::new(self.dim, &constants) {
            Ok(weyl) => Some(weyl),
            Err(error) => {
                eprintln!("dzeta: GPU Weyl unavailable, reseeding on the CPU: {error}");
                None
            }
        }
    }

    /// Reseeds the running state on the card. Returns `false` when the caller
    /// must fall back to the CPU transform.
    pub(crate) fn try_gpu_reseed(
        &mut self,
        text: &str,
        dimension_interference: f64,
        ampl: &mut Vec<Cx>,
        padic: &mut Vec<f64>,
    ) -> bool {
        // Off by default: the kernel receives the signature as f32 and that
        // quantization alone produces ~2e-7 amplitude error, enough to flip a
        // near-tie over a long generation. `DZETA_GPU_WEYL=1` opts in.
        if !self.gpu_requested || std::env::var_os("DZETA_GPU_WEYL").is_none() {
            return false;
        }
        let Some(state) = self.gpu.as_mut() else {
            return false;
        };
        let Some(weyl) = state.weyl.as_mut() else {
            return false;
        };
        let signature: Vec<f32> = crate::field_state::field_impulse_signature(
            text,
            self.seed_primes.len(),
        )
        .into_iter()
        .map(|value| value as f32)
        .collect();
        let interference = if dimension_interference > 0.0 {
            Some((dimension_interference as f32, crate::hash::stable_hash(text)))
        } else {
            None
        };
        match weyl.run(&signature, interference) {
            Ok(output) => {
                let dim = self.dim;
                ampl.clear();
                ampl.reserve(dim);
                for j in 0..dim {
                    let re = output.ampl.get(2 * j).copied().unwrap_or(0.0) as f64;
                    let im = output.ampl.get(2 * j + 1).copied().unwrap_or(0.0) as f64;
                    ampl.push(Cx::new(re, im));
                }
                padic.clear();
                padic.extend(output.padic.iter().take(dim).map(|value| *value as f64));
                true
            }
            Err(error) => {
                eprintln!("dzeta: GPU reseed failed, falling back to the CPU: {error}");
                false
            }
        }
    }

    /// Candidate dots for one generation step, or `None` to use the CPU.
    pub(crate) fn try_gpu_dots(
        &mut self,
        statics: &[CandidateStatic],
        routed_fp: &[Cx],
        counter_routed_fp: &[Cx],
        gpcc_state: &[Cx],
        routed_padic: &[f64],
    ) -> Option<Vec<CandidateDots>> {
        if !self.gpu_requested || !self.gpu_ensure(statics) {
            return None;
        }
        let dim = self.dim;
        let mut routed = vec![0f32; dim * 2];
        let mut counter = vec![0f32; dim * 2];
        let mut gpcc = vec![0f32; dim * 2];
        let mut padic = vec![0f32; dim];
        interleave_complex(routed_fp, dim, &mut routed, 0);
        interleave_complex(counter_routed_fp, dim, &mut counter, 0);
        interleave_complex(gpcc_state, dim, &mut gpcc, 0);
        write_real(routed_padic, dim, &mut padic, 0);

        let state = self.gpu.as_mut()?;
        let dots = match state.scorer.run(&dzeta_gpu::StepInput {
            routed_fp: &routed,
            counter_fp: &counter,
            gpcc_state: &gpcc,
            routed_padic: &padic,
        }) {
            Ok(dots) => dots,
            Err(error) => {
                eprintln!("dzeta: GPU run failed, falling back to the CPU: {error}");
                self.gpu_requested = false;
                self.gpu = None;
                return None;
            }
        };
        Some(
            (0..dots.dm_abs.len())
                .map(|k| CandidateDots {
                    dm_abs: dots.dm_abs[k] as f64,
                    padic_dot: dots.padic_dot[k] as f64,
                    raw_fit: dots.raw_fit[k] as f64,
                    bridge_fit: dots.bridge_sim[k] as f64,
                    neg_dot: dots.neg_dot[k] as f64,
                    neg_padic_dot: dots.neg_padic_dot[k] as f64,
                })
                .collect(),
        )
    }

    /// Weighted sum of oscillator keys for the GPCC attraction vector.
    pub(crate) fn try_gpu_accumulate(&mut self, weights: &[f64]) -> Option<Vec<Cx>> {
        if !self.gpu_requested {
            return None;
        }
        let weights32: Vec<f32> = weights.iter().map(|value| *value as f32).collect();
        let gpu = self.gpu.as_mut()?;
        match gpu.keys.accumulate(&weights32) {
            Ok(values) => {
                let dim = self.dim;
                let mut out = Vec::with_capacity(dim);
                for j in 0..dim {
                    let re = values.get(2 * j).copied().unwrap_or(0.0) as f64;
                    let im = values.get(2 * j + 1).copied().unwrap_or(0.0) as f64;
                    out.push(Cx::new(re, im));
                }
                Some(out)
            }
            Err(error) => {
                eprintln!("dzeta: GPU accumulation failed, falling back to the CPU: {error}");
                self.gpu_requested = false;
                self.gpu = None;
                None
            }
        }
    }

    /// Per-oscillator GPCC similarities, or `None` to use the CPU.
    pub(crate) fn try_gpu_gpcc(&mut self, fp: &[Cx]) -> Option<Vec<f64>> {
        if !self.gpu_requested {
            return None;
        }
        let dim = self.dim;
        let mut state = vec![0f32; dim * 2];
        interleave_complex(fp, dim, &mut state, 0);
        let gpu = self.gpu.as_mut()?;
        match gpu.keys.run(&state) {
            Ok(similarities) => Some(similarities.into_iter().map(f64::from).collect()),
            Err(error) => {
                eprintln!("dzeta: GPU GPCC failed, falling back to the CPU: {error}");
                self.gpu_requested = false;
                self.gpu = None;
                None
            }
        }
    }
}

#[cfg(not(feature = "gpu"))]
impl super::Field {
    pub fn set_gpu(&mut self, enabled: bool) {
        if enabled {
            eprintln!("dzeta: built without the `gpu` feature");
        }
    }

    pub fn gpu_active(&self) -> bool {
        false
    }

    pub(crate) fn try_gpu_dots(
        &mut self,
        _statics: &[CandidateStatic],
        _routed_fp: &[Cx],
        _counter_routed_fp: &[Cx],
        _gpcc_state: &[Cx],
        _routed_padic: &[f64],
    ) -> Option<Vec<CandidateDots>> {
        None
    }

    pub(crate) fn try_gpu_gpcc(&mut self, _fp: &[Cx]) -> Option<Vec<f64>> {
        None
    }

    pub(crate) fn try_gpu_accumulate(&mut self, _weights: &[f64]) -> Option<Vec<Cx>> {
        None
    }

    pub(crate) fn try_gpu_reseed(
        &mut self,
        _text: &str,
        _dimension_interference: f64,
        _ampl: &mut Vec<Cx>,
        _padic: &mut Vec<f64>,
    ) -> bool {
        false
    }
}
