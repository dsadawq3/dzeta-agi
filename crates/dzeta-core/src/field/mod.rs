//! The oscillator field: state container, configuration and shared plumbing.
//!
//! Method bodies are split across sibling modules — every module opens
//! `impl Field` and adds one coherent slice of behaviour:
//!
//! * [`oscillator`] — oscillator/prototype types, `embed`, eviction
//! * [`signature`] — spectral basis and the Weyl transform of a context
//! * [`geometry`] — attractor centre/subspace, prompt transport, braiding
//! * [`similarity`] — vector kernels, tails, noise, bridges
//! * [`learn`] — `learn()`, oscillator updates, contrastive negatives
//! * [`generate`] — `forward()`
//! * [`persist`] — model v2/v3 read/write
//! * [`query`] — summaries and nearest-token links

pub mod generate;
pub mod gpu;
pub mod geometry;
pub mod learn;
pub mod oscillator;
pub mod persist;
pub mod query;
pub mod signature;
pub mod similarity;

use std::collections::HashMap;

use crate::cx::Cx;
use crate::primes::generate_first_primes;
use crate::rng::{entropy_seed, Mt19937_64};
use crate::threads::{default_parallel_min_dimensions, default_thread_count};
use crate::zeta::riemann_siegel_theta;
use crate::zeros::{zeta_zero, zeta_zero_count};

pub use oscillator::{
    ContextPrototype, TokenLink, TokenOscillator, TokenSummary,
};

/// Corpus geometry snapshot: depends only on the learned vectors, so it can be
/// reused across `forward()` calls until the field changes.
#[derive(Clone)]
pub(crate) struct GeometryCache {
    pub(crate) revision: u64,
    pub(crate) dimension_interference: f64,
    pub(crate) dim: usize,
    pub(crate) center: Vec<Cx>,
    pub(crate) padic_center: Vec<f64>,
    pub(crate) basis: Vec<Vec<Cx>>,
    pub(crate) padic_basis: Vec<Vec<f64>>,
}

/// Conditional-contrast defaults (reference `default_contrast_*`).
pub const DEFAULT_CONTRAST_BETA: f64 = 1.25;
pub const DEFAULT_CONTRAST_FLOOR: f64 = 0.15;
pub const DEFAULT_SURPRISE_FLOOR: f64 = 0.22;

/// The whole learned state plus its scoring knobs.
pub struct Field {
    pub(crate) max_osc: usize,
    pub(crate) dim: usize,
    pub(crate) thread_count: usize,
    pub(crate) parallel_min_dimensions: usize,

    pub(crate) steps: Vec<usize>,
    pub(crate) zeta_basis: Vec<f64>,
    pub(crate) seed_primes: Vec<u32>,
    pub(crate) seed_theta: Vec<f64>,
    pub(crate) seed_energy: Vec<f64>,
    pub(crate) seed_padic_log: Vec<f64>,
    pub(crate) seed_prime_phase: Vec<f64>,

    pub(crate) rng: Mt19937_64,

    pub(crate) learning_rate: f64,
    pub(crate) generation_temperature: f64,
    pub(crate) contrastive_rate: f64,
    pub(crate) contrastive_margin: f64,
    pub(crate) contrastive_strength: f64,
    pub(crate) update_probability: f64,
    pub(crate) update_noise: f64,
    pub(crate) random_init_scale: f64,
    pub(crate) dimension_interference: f64,
    pub(crate) contrast_beta: f64,
    pub(crate) contrast_floor: f64,
    pub(crate) surprise_floor: f64,

    pub(crate) max_prototypes_per_token: usize,
    pub(crate) max_hard_negatives: usize,
    pub(crate) max_context_tokens: usize,
    pub(crate) contrastive_period: usize,

    pub(crate) total_observations: usize,
    pub(crate) contrastive_updates: usize,
    pub(crate) loss_updates: usize,
    pub(crate) loss_ema: f64,

    pub(crate) oscs: Vec<TokenOscillator>,
    pub(crate) token_index: HashMap<String, usize>,

    /// Bumped whenever learned vectors change; the GPU upload cache keys on it.
    pub(crate) revision: u64,
    /// `DZETA_GPU=1` or `set_gpu(true)` asks for the card.
    pub(crate) gpu_requested: bool,
    #[cfg(feature = "gpu")]
    pub(crate) gpu: Option<gpu::GpuState>,
    pub(crate) geometry_cache: Option<GeometryCache>,

    /// Width of `long double` payloads on disk: 16 for GCC/MinGW builds
    /// (x87 80-bit extended + padding), 8 for MSVC builds. Detected on load,
    /// used on save; default 16 to stay byte-compatible with the reference
    /// models on this machine.
    pub(crate) model_real_width: usize,
}

impl Field {
    /// Same defaults as the reference constructor: 4096 oscillators, dim 192,
    /// seed 0 means "entropy".
    pub fn new(max_osc: usize, dim: usize, seed: u64) -> Self {
        let mut field = Field {
            max_osc: max_osc.max(128),
            dim: dim.max(16),
            thread_count: default_thread_count(),
            parallel_min_dimensions: default_parallel_min_dimensions(),
            steps: Vec::new(),
            zeta_basis: Vec::new(),
            seed_primes: Vec::new(),
            seed_theta: Vec::new(),
            seed_energy: Vec::new(),
            seed_padic_log: Vec::new(),
            seed_prime_phase: Vec::new(),
            rng: Mt19937_64::new(if seed == 0 { entropy_seed() } else { seed }),
            learning_rate: 0.32,
            generation_temperature: 0.08,
            contrastive_rate: 0.08,
            contrastive_margin: 0.62,
            contrastive_strength: 0.74,
            update_probability: 1.0,
            update_noise: 0.0,
            random_init_scale: 0.0,
            dimension_interference: 0.0,
            contrast_beta: DEFAULT_CONTRAST_BETA,
            contrast_floor: DEFAULT_CONTRAST_FLOOR,
            surprise_floor: DEFAULT_SURPRISE_FLOOR,
            max_prototypes_per_token: 4,
            max_hard_negatives: 4,
            max_context_tokens: 24,
            contrastive_period: 3,
            total_observations: 0,
            contrastive_updates: 0,
            loss_updates: 0,
            loss_ema: 0.0,
            oscs: Vec::new(),
            token_index: HashMap::new(),
            revision: 1,
            gpu_requested: std::env::var_os("DZETA_GPU").is_some(),
            #[cfg(feature = "gpu")]
            gpu: None,
            geometry_cache: None,
            model_real_width: 16,
        };
        field.initialize_spectral_basis();
        field.initialize_seed_projection(64);
        field
    }

    // ---- configuration -------------------------------------------------

    pub fn set_generation_temperature(&mut self, temperature: f64) {
        self.generation_temperature = temperature.clamp(0.0, 2.0);
    }

    pub fn set_learning_rate(&mut self, rate: f64) {
        self.learning_rate = rate.clamp(1.0e-4, 1.0);
    }

    pub fn set_update_probability(&mut self, probability: f64) {
        self.update_probability = probability.clamp(0.0, 1.0);
    }

    pub fn set_update_noise(&mut self, scale: f64) {
        self.update_noise = scale.clamp(0.0, 0.25);
    }

    pub fn set_random_init_scale(&mut self, scale: f64) {
        self.random_init_scale = scale.clamp(0.0, 0.25);
    }

    pub fn set_dimension_interference(&mut self, strength: f64) {
        self.dimension_interference = strength.clamp(0.0, 0.25);
    }

    pub fn set_contrast_beta(&mut self, beta: f64) {
        self.contrast_beta = beta.clamp(0.0, 2.0);
    }

    pub fn set_surprise_floor(&mut self, floor: f64) {
        self.surprise_floor = floor.clamp(0.05, 1.0);
    }

    pub fn set_thread_count(&mut self, count: usize) {
        let fallback = std::thread::available_parallelism().map_or(1, |n| n.get());
        self.thread_count = if count == 0 {
            fallback.max(1)
        } else {
            count.clamp(1, 1024)
        };
    }

    pub fn set_parallel_min_dimensions(&mut self, dimensions: usize) {
        self.parallel_min_dimensions = dimensions.max(1);
    }

    pub fn contrast_beta(&self) -> f64 {
        self.contrast_beta
    }

    pub fn surprise_floor(&self) -> f64 {
        self.surprise_floor
    }

    pub fn dimension_interference(&self) -> f64 {
        self.dimension_interference
    }

    pub fn thread_count(&self) -> usize {
        self.thread_count
    }

    pub fn generation_temperature(&self) -> f64 {
        self.generation_temperature
    }

    // ---- state ---------------------------------------------------------

    pub fn size(&self) -> usize {
        self.oscs.len()
    }

    pub fn clear(&mut self) {
        self.revision = self.revision.wrapping_add(1);
        self.geometry_cache = None;
        self.oscs.clear();
        self.token_index.clear();
        self.total_observations = 0;
        self.contrastive_updates = 0;
        self.loss_updates = 0;
        self.loss_ema = 0.0;
    }

    pub fn observation_count(&self) -> usize {
        self.total_observations
    }

    pub fn contrastive_update_count(&self) -> usize {
        self.contrastive_updates
    }

    pub fn mean_loss(&self) -> f64 {
        if self.loss_updates == 0 { 0.0 } else { self.loss_ema }
    }

    pub fn dimensions(&self) -> usize {
        self.dim
    }

    pub fn oscillator_limit(&self) -> usize {
        self.max_osc
    }

    /// Number of workers for a job of `work_items` items, mirroring the
    /// reference's `effective_thread_count`.
    pub(crate) fn effective_thread_count(&self, work_items: usize) -> usize {
        if self.thread_count <= 1 || self.dim < self.parallel_min_dimensions || work_items <= 1 {
            return 1;
        }
        self.thread_count.min(work_items)
    }

    // ---- spectral basis ------------------------------------------------

    /// `steps_` and `zeta_basis_`: first 64 dims step 1, next 64 step 4, the
    /// rest spread across the zero table.
    pub(crate) fn initialize_spectral_basis(&mut self) {
        self.steps = vec![0; self.dim];
        let nz = zeta_zero_count();
        self.zeta_basis = vec![0.0; self.dim];
        for z in 0..self.dim {
            let step = if z < 64 {
                1
            } else if z < 128 {
                4
            } else {
                (nz / self.dim).max(1)
            };
            self.steps[z] = step;
            self.zeta_basis[z] = zeta_zero((z * step) % nz);
        }
    }

    /// Seed primes and their precomputed theta/energy/p-adic constants.
    pub(crate) fn initialize_seed_projection(&mut self, count: usize) {
        // The Weyl dither keeps 128-entry stack arrays in the reference.
        let count = count.min(128);
        self.seed_primes = generate_first_primes(count.max(1));
        let n = self.seed_primes.len();
        self.seed_theta = vec![0.0; n];
        self.seed_energy = vec![0.0; n];
        self.seed_padic_log = vec![0.0; n];
        self.seed_prime_phase = vec![0.0; n];
        for i in 0..n {
            let prime = self.seed_primes[i];
            self.seed_theta[i] = riemann_siegel_theta(f64::from(prime));
            self.seed_energy[i] = crate::zeta::spectral_energy(prime, 32);
            self.seed_padic_log[i] = f64::from(prime % 997).ln_1p();
            self.seed_prime_phase[i] = f64::from(prime) * 0.017_453_3;
        }
    }
}
