//! The Weyl context transform as a GPU pass.
//!
//! Once per token the CPU builds a context signature and projects it through
//! `seed_weyl_transform_from_signature` into an amplitude vector (`dim`
//! complex) and a p-adic seed vector (`dim` real). At `dim = 2048` that step
//! costs 1.5-2.0 ms on the CPU, which is a large slice of a token's forward
//! pass; the work is `dim * n` independent phase sums plus one dither
//! recurrence, so it maps onto the card cleanly:
//!
//! ```text
//! act[i]     = clamp(0.45 + 0.35*|charge[i]|, 0, 1)
//! weight[i]  = act[i] * energy[i]
//! padic_base = sum_i act[i] * energy[i]
//!                * padic_norm(padic_log[i]*(1+charge[i]), prime[i]%997+2)
//! dither[i][z0] = sin/cos(charge[i]*(z0+1)*12.9898 + prime_phase[i])
//! dither[i][z+1] = rotate(dither[i][z]) by (sin, cos)(charge[i]*12.9898)
//! ampl[z]    = sum_i weight[i] * exp(i*(theta[i]*zeta_basis[z]
//!                                     + charge[i]/2 + 0.03*dither[i][z]))
//! ampl      /= |ampl|,  padic[j] = padic_base / (|padic_base|*sqrt(dim))
//! ```
//!
//! followed by optional dimensional interference (a charge-gated fold of
//! shifted copies of `ampl`, then a second normalisation).
//!
//! ```no_run
//! use dzeta_gpu::weyl::{GpuWeyl, WeylConstants};
//! # fn demo(c: &WeylConstants) -> Result<(), Box<dyn std::error::Error>> {
//! let mut gpu = GpuWeyl::new(2048, c)?;
//! let signature = vec![0.0f32; c.primes.len()];
//! let out = gpu.run(&signature, None)?;                 // DI off
//! let out = gpu.run(&signature, Some((0.18, 0x1234)))?; // DI on, precomputed hash
//! assert_eq!(out.ampl.len(), 2048 * 2);
//! assert_eq!(out.padic.len(), 2048);
//! # Ok(())
//! # }
//! ```
//!
//! # Why the kernel carries two-float arithmetic
//!
//! The reference is `f64`; the card has `f32` only. Two terms live in a
//! magnitude range where that difference matters, and both are handled
//! explicitly rather than left to chance:
//!
//! * `theta[i]*zeta_basis[z]` reaches ~6e5 rad (theta ~450 rad, a zeta zero
//!   ~1,400). One f32 ulp there is 0.06 rad and the *rounding of the two factors*
//!   alone is already 0.04 rad, so this product is precomputed once on the host in
//!   `f64`, reduced modulo `2*pi` and uploaded as a table. Both factors are
//!   constants, so this is the same arithmetic the reference does per token, just
//!   hoisted out of the loop.
//! * The dither argument `charge*(z+1)*12.9898 + prime_phase` reaches ~26,000 rad.
//!   It depends on the signature, so it cannot be precomputed; the kernel
//!   evaluates the block-start value as a double-float (two `f32`, ~48 significant
//!   bits) and reduces it modulo `pi/2` before the polynomial, then walks the
//!   reference's 63-step rotation in `f32`.
//! * `sin`/`cos` are evaluated by a quadrant reduction plus degree-9/10
//!   polynomials, not the hardware transcendentals, whose accuracy is only
//!   specified to `2^-11` absolute on some drivers.
//!
//! `fma` is deliberately not used anywhere: on driver 30.0.15021 a WGSL `fma` is
//! lowered to a plain multiply plus add (measured), which silently collapses every
//! two-float pair to its high half. `two_prod` therefore uses Dekker's split.
//!
//! # Shape
//!
//! One 64-thread workgroup per 64-dimension block, one dimension per lane, and
//! one lane per prime to walk that prime's dither recurrence into a 16 KB
//! workgroup table. Every global quantity (the two normalisations, `padic_base`)
//! is a fixed-order 64-lane tree reduction: wider workgroup reductions return
//! wrong values on driver 30.0.15021 (see [`crate`]), so the reduction width is a
//! correctness requirement, not a tuning knob. The grid travels in the uniform
//! and stays at or below [`crate::MAX_GRID`]. No `f16`, at most five storage
//! buffers per pipeline.
//!
//! Buffers are allocated once in [`GpuWeyl::new`]; a `run` writes `n` floats of
//! signature, dispatches 2 grids (DI off) or 4 (DI on) in one command encoder,
//! and reads `3*dim` floats back through one staging buffer.

use crate::{
    expect_len, open_device, pick_adapter, storage_entry, storage_entry_rw, uniform_entry, GpuError,
    MAX_GRID,
};

const WEYL_WGSL: &str = include_str!("weyl.wgsl");

/// Threads per workgroup: one dimension per lane, 64 dimensions per block.
const WORKGROUP: u32 = 64;

/// The shader keeps one `array<f32, 64>` per prime; the reference caps its seed
/// table at 128 entries (`DITHER_CAPACITY`), but the production model seeds 64.
pub const MAX_PRIMES: usize = 64;

const _: () = assert!(
    WORKGROUP == 64,
    "weyl.wgsl hardcodes @workgroup_size(64) and 64-lane workgroup arrays"
);

/// Workgroup memory the shader declares: the 64x64 dither table plus the tree
/// and the two per-prime vectors.
const WORKGROUP_BYTES: u32 = (64 * 64 + 64 * 3) * 4;

/// Per-prime constants and the precomputed phase table.
///
/// `primes`, `theta`, `energy`, `padic_log` and `prime_phase` hold one entry per
/// seed prime (`n`, at most [`MAX_PRIMES`]); `zeta_basis` holds one entry per
/// dimension. Everything is `f32`: the kernel is `f32`, and `new` folds
/// `theta * zeta_basis` into an `f64`-reduced table before rounding exactly once.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeylConstants {
    /// Seed primes, `n` entries.
    pub primes: Vec<u32>,
    /// Riemann-Siegel theta per prime, `n` entries (radians, up to ~450).
    pub theta: Vec<f32>,
    /// Spectral energy per prime, `n` entries (positive).
    pub energy: Vec<f32>,
    /// `ln(1 + prime % 997)` per prime, `n` entries.
    pub padic_log: Vec<f32>,
    /// `prime * 0.0174533` per prime, `n` entries.
    pub prime_phase: Vec<f32>,
    /// Spectral basis, `dim` entries (zeta zeros, up to ~1,400).
    pub zeta_basis: Vec<f32>,
}

/// Normalised amplitude (`dim * 2` interleaved re, im) and p-adic seed (`dim`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeylOutput {
    /// `dim * 2` floats, `(re, im)` pairs.
    pub ampl: Vec<f32>,
    /// `dim` floats.
    pub padic: Vec<f32>,
}

/// Uniform block of `weyl_ampl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AmplParams {
    dim: u32,
    n: u32,
    en_off: u32,
    pp_off: u32,
    base_off: u32,
    grid: u32,
    pad0: u32,
    pad1: u32,
}

/// Uniform block of the reduction and finishing entry points.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FinalizeParams {
    dim: u32,
    blocks: u32,
    n: u32,
    en_off: u32,
    plog_off: u32,
    pval_off: u32,
    scalars_off: u32,
    dst: u32,
}

/// Uniform block of `weyl_interference`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DiParams {
    dim: u32,
    n: u32,
    shift_a: u32,
    shift_b: u32,
    shift_c: u32,
    stride: u32,
    strength: f32,
    scalars_off: u32,
}

/// Float offsets inside the packed constants buffer.
#[derive(Clone, Copy)]
struct Offsets {
    energy: u32,
    prime_phase: u32,
    padic_log: u32,
    prime_value: u32,
    phase_base: u32,
    total: u32,
}

impl Offsets {
    fn new(n: usize, dim: usize) -> Option<Self> {
        let base = 4usize.checked_mul(n)?;
        let table = n.checked_mul(dim)?;
        let total = base.checked_add(table)?;
        if total > u32::MAX as usize {
            return None;
        }
        Some(Offsets {
            energy: 0,
            prime_phase: n as u32,
            padic_log: 2 * n as u32,
            prime_value: 3 * n as u32,
            phase_base: base as u32,
            total: total as u32,
        })
    }
}

/// A Weyl transform bound to one `dim` and one prime table.
///
/// Construction picks the same adapter, in the same order, as
/// [`crate::GpuScorer::new`] (see `pick_adapter`), so every kernel in the crate
/// lands on the same device.
pub struct GpuWeyl {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    dim: usize,
    n: usize,
    grid: u32,
    last_dispatches: usize,
    signature: wgpu::Buffer,
    // Held for the bind groups' lifetime; the buffers are only ever written by
    // the dispatches, never by the host after construction.
    #[allow(dead_code)]
    buf_a: wgpu::Buffer,
    #[allow(dead_code)]
    buf_b: wgpu::Buffer,
    #[allow(dead_code)]
    aux: wgpu::Buffer,
    out: wgpu::Buffer,
    out_bytes: u64,
    staging: wgpu::Buffer,
    out_scratch: Vec<f32>,
    di_uniform: wgpu::Buffer,
    ampl_bg: wgpu::BindGroup,
    reduce_bg: wgpu::BindGroup,
    finish_plain_bg: wgpu::BindGroup,
    finish_di_bg: wgpu::BindGroup,
    di_bg: wgpu::BindGroup,
    ampl_pipeline: wgpu::ComputePipeline,
    reduce_pipeline: wgpu::ComputePipeline,
    finish_plain_pipeline: wgpu::ComputePipeline,
    finish_di_pipeline: wgpu::ComputePipeline,
    di_pipeline: wgpu::ComputePipeline,
    /// Last value passed to [`GpuWeyl::set_precise`]; see its docs, the arithmetic
    /// is compensated in both states.
    precise_flag: bool,
}

impl GpuWeyl {
    /// Builds the device, the five pipelines and every buffer for one `dim`.
    ///
    /// Validates the constant tables ([`GpuError::Shape`], naming the table) and
    /// the shape ([`GpuError::Unsupported`] when `n` is outside `1..=64` or the
    /// grid would exceed [`crate::MAX_GRID`]). [`GpuError::NoAdapter`] means
    /// there is no Vulkan or DX12 device, so the caller can keep the CPU path.
    pub fn new(dim: usize, constants: &WeylConstants) -> Result<Self, GpuError> {
        if dim == 0 {
            return Err(GpuError::Unsupported {
                detail: "dim must be non-zero".to_string(),
            });
        }
        let n = constants.primes.len();
        if n == 0 || n > MAX_PRIMES {
            return Err(GpuError::Unsupported {
                detail: format!("the kernel holds 1..={MAX_PRIMES} seed primes, got {n}"),
            });
        }
        expect_len("theta", constants.theta.len(), n)?;
        expect_len("energy", constants.energy.len(), n)?;
        expect_len("padic_log", constants.padic_log.len(), n)?;
        expect_len("prime_phase", constants.prime_phase.len(), n)?;
        expect_len("zeta_basis", constants.zeta_basis.len(), dim)?;

        let grid = dim.div_ceil(WORKGROUP as usize);
        if grid > MAX_GRID as usize {
            return Err(GpuError::Unsupported {
                detail: format!(
                    "dim {dim} needs {grid} workgroups, above the {MAX_GRID} this driver handles"
                ),
            });
        }
        let offsets = Offsets::new(n, dim).ok_or_else(|| GpuError::Unsupported {
            detail: format!("n * dim = {n} * {dim} floats does not fit the constants buffer"),
        })?;

        let adapter = pick_adapter()?;
        let info = adapter.get_info();
        let limits = adapter.limits();

        if limits.max_compute_invocations_per_workgroup < WORKGROUP {
            return Err(GpuError::Unsupported {
                detail: format!(
                    "adapter allows {} invocations per workgroup, the kernel needs {WORKGROUP}",
                    limits.max_compute_invocations_per_workgroup
                ),
            });
        }
        if limits.max_compute_workgroup_storage_size < WORKGROUP_BYTES {
            return Err(GpuError::Unsupported {
                detail: format!(
                    "adapter offers {} B of workgroup storage, the kernel declares {WORKGROUP_BYTES} B",
                    limits.max_compute_workgroup_storage_size
                ),
            });
        }
        if limits.max_storage_buffers_per_shader_stage < 4 {
            return Err(GpuError::Unsupported {
                detail: format!(
                    "adapter allows {} storage buffers per stage, the kernel binds 4",
                    limits.max_storage_buffers_per_shader_stage
                ),
            });
        }

        let (device, queue) = open_device(&adapter, "dzeta-weyl")?;

        // Buffer sizes, checked against what the device actually accepts.
        let constants_bytes = offsets.total as u64 * 4;
        let signature_bytes = n as u64 * 4;
        let complex_bytes = 2 * dim as u64 * 4;
        let out_bytes = 3 * dim as u64 * 4;
        let aux_bytes = (grid as u64 + 3) * 4;
        let cap = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if constants_bytes > cap {
            return Err(GpuError::Unsupported {
                detail: format!(
                    "the constants + phase table is {constants_bytes} B, above the {cap} B binding limit"
                ),
            });
        }
        if signature_bytes > cap
            || complex_bytes > cap
            || aux_bytes > cap
            || out_bytes > limits.max_buffer_size
        {
            return Err(GpuError::Unsupported {
                detail: format!(
                    "a buffer exceeds the device limit ({cap} B): signature {signature_bytes} B, \
                     amplitudes {complex_bytes} B, partial sums {aux_bytes} B, output {out_bytes} B"
                ),
            });
        }

        // Constants: the tables, plus `theta * zeta_basis` reduced mod 2*pi.
        let mut packed = vec![0.0f32; offsets.total as usize];
        packed[offsets.energy as usize..offsets.energy as usize + n]
            .copy_from_slice(&constants.energy);
        packed[offsets.prime_phase as usize..offsets.prime_phase as usize + n]
            .copy_from_slice(&constants.prime_phase);
        packed[offsets.padic_log as usize..offsets.padic_log as usize + n]
            .copy_from_slice(&constants.padic_log);
        for i in 0..n {
            packed[offsets.prime_value as usize + i] = (constants.primes[i] % 997 + 2) as f32;
        }
        let two_pi = std::f64::consts::TAU;
        let base = offsets.phase_base as usize;
        for i in 0..n {
            let theta = f64::from(constants.theta[i]);
            for z in 0..dim {
                // The reference forms this product in f64 on every token; both
                // factors are constants, so it is hoisted here and reduced mod
                // 2*pi to keep the kernel's phase small.
                let x = theta * f64::from(constants.zeta_basis[z]);
                let r = x - two_pi * (x / two_pi).round();
                packed[base + i * dim + z] = r as f32;
            }
        }

        // Pipelines. A broken shader comes back as an error instead of a panic.
        let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dzeta-weyl module"),
            source: wgpu::ShaderSource::Wgsl(WEYL_WGSL.into()),
        });

        let constants_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-weyl constants"),
            size: constants_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&constants_buffer, 0, bytemuck::cast_slice(&packed));

        let signature = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-weyl signature"),
            size: signature_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let buf_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-weyl amplitudes"),
            size: complex_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let buf_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-weyl interference"),
            size: complex_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let aux = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-weyl partial sums"),
            size: aux_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-weyl out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-weyl readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Uniforms: one per dispatch stage. Only the DI one changes per call.
        let uniform = |label: &str, size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let ampl_u = uniform("dzeta-weyl ampl params", std::mem::size_of::<AmplParams>());
        let plain_u = uniform(
            "dzeta-weyl finish params",
            std::mem::size_of::<FinalizeParams>(),
        );
        let di_finish_u = uniform(
            "dzeta-weyl finish-di params",
            std::mem::size_of::<FinalizeParams>(),
        );
        let di_uniform = uniform("dzeta-weyl di params", std::mem::size_of::<DiParams>());

        let scalars_off = grid as u32;
        queue.write_buffer(
            &ampl_u,
            0,
            bytemuck::bytes_of(&AmplParams {
                dim: dim as u32,
                n: n as u32,
                en_off: offsets.energy,
                pp_off: offsets.prime_phase,
                base_off: offsets.phase_base,
                grid: grid as u32,
                pad0: 0,
                pad1: 0,
            }),
        );
        let finalize_params = |dst: u32| FinalizeParams {
            dim: dim as u32,
            blocks: grid as u32,
            n: n as u32,
            en_off: offsets.energy,
            plog_off: offsets.padic_log,
            pval_off: offsets.prime_value,
            scalars_off,
            dst,
        };
        queue.write_buffer(&plain_u, 0, bytemuck::bytes_of(&finalize_params(0)));
        queue.write_buffer(&di_finish_u, 0, bytemuck::bytes_of(&finalize_params(1)));
        queue.write_buffer(
            &di_uniform,
            0,
            bytemuck::bytes_of(&DiParams {
                dim: dim as u32,
                n: n as u32,
                shift_a: 0,
                shift_b: 0,
                shift_c: 0,
                stride: 1,
                strength: 0.0,
                scalars_off,
            }),
        );

        // Bind group layouts: each pipeline gets exactly the bindings its entry
        // point uses, so no kernel ever sees more than five storage buffers.
        let ampl_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dzeta-weyl ampl bgl"),
            entries: &[
                storage_entry(0),
                storage_entry(1),
                storage_entry_rw(2),
                storage_entry_rw(4),
                uniform_entry(6),
            ],
        });
        let reduce_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dzeta-weyl reduce bgl"),
            entries: &[
                storage_entry(0),
                storage_entry(1),
                storage_entry_rw(4),
                uniform_entry(7),
            ],
        });
        let finish_plain_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dzeta-weyl finish bgl"),
            entries: &[
                storage_entry(0),
                storage_entry(1),
                storage_entry_rw(2),
                storage_entry_rw(4),
                storage_entry_rw(5),
                uniform_entry(7),
            ],
        });
        let finish_di_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dzeta-weyl finish-di bgl"),
            entries: &[
                storage_entry_rw(3),
                storage_entry_rw(4),
                storage_entry_rw(5),
                uniform_entry(7),
            ],
        });
        let di_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dzeta-weyl di bgl"),
            entries: &[
                storage_entry(1),
                storage_entry_rw(2),
                storage_entry_rw(3),
                storage_entry_rw(4),
                uniform_entry(8),
            ],
        });

        let pipeline_layout = |label: &str, bgl: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            })
        };
        let ampl_layout = pipeline_layout("dzeta-weyl ampl layout", &ampl_bgl);
        let reduce_layout = pipeline_layout("dzeta-weyl reduce layout", &reduce_bgl);
        let finish_plain_layout = pipeline_layout("dzeta-weyl finish layout", &finish_plain_bgl);
        let finish_di_layout = pipeline_layout("dzeta-weyl finish-di layout", &finish_di_bgl);
        let di_layout = pipeline_layout("dzeta-weyl di layout", &di_bgl);

        let pipeline = |label: &str, layout: &wgpu::PipelineLayout, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let ampl_pipeline = pipeline("dzeta-weyl amplitudes", &ampl_layout, "weyl_ampl");
        let reduce_pipeline = pipeline(
            "dzeta-weyl reduce",
            &reduce_layout,
            "weyl_reduce_norm",
        );
        let finish_plain_pipeline = pipeline(
            "dzeta-weyl finish",
            &finish_plain_layout,
            "weyl_finish_plain",
        );
        let finish_di_pipeline = pipeline(
            "dzeta-weyl finish di",
            &finish_di_layout,
            "weyl_finish_di",
        );
        let di_pipeline = pipeline(
            "dzeta-weyl interference",
            &di_layout,
            "weyl_interference",
        );
        if let Some(err) = pollster::block_on(error_scope.pop()) {
            return Err(GpuError::Device {
                stage: "weyl pipeline creation",
                detail: format!("{err:?}"),
            });
        }

        let bind_group =
            |label: &str, layout: &wgpu::BindGroupLayout, entries: &[(u32, &wgpu::Buffer)]| {
                let entries: Vec<wgpu::BindGroupEntry<'_>> = entries
                    .iter()
                    .map(|(binding, buffer)| wgpu::BindGroupEntry {
                        binding: *binding,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries: &entries,
                })
            };

        let ampl_bg = bind_group(
            "dzeta-weyl ampl bg",
            &ampl_bgl,
            &[
                (0, &constants_buffer),
                (1, &signature),
                (2, &buf_a),
                (4, &aux),
                (6, &ampl_u),
            ],
        );
        let reduce_bg = bind_group(
            "dzeta-weyl reduce bg",
            &reduce_bgl,
            &[
                (0, &constants_buffer),
                (1, &signature),
                (4, &aux),
                (7, &plain_u),
            ],
        );
        let finish_plain_bg = bind_group(
            "dzeta-weyl finish bg",
            &finish_plain_bgl,
            &[
                (0, &constants_buffer),
                (1, &signature),
                (2, &buf_a),
                (4, &aux),
                (5, &out),
                (7, &plain_u),
            ],
        );
        let finish_di_bg = bind_group(
            "dzeta-weyl finish-di bg",
            &finish_di_bgl,
            &[(3, &buf_b), (4, &aux), (5, &out), (7, &di_finish_u)],
        );
        let di_bg = bind_group(
            "dzeta-weyl di bg",
            &di_bgl,
            &[
                (1, &signature),
                (2, &buf_a),
                (3, &buf_b),
                (4, &aux),
                (8, &di_uniform),
            ],
        );

        Ok(Self {
            device,
            queue,
            info,
            dim,
            n,
            grid: grid as u32,
            last_dispatches: 0,
            signature,
            buf_a,
            buf_b,
            aux,
            out,
            out_bytes,
            staging,
            out_scratch: vec![0.0; 3 * dim],
            di_uniform,
            ampl_bg,
            reduce_bg,
            finish_plain_bg,
            finish_di_bg,
            di_bg,
            ampl_pipeline,
            reduce_pipeline,
            finish_plain_pipeline,
            finish_di_pipeline,
            di_pipeline,
            precise_flag: false,
        })
    }

    /// Transforms one signature: `n` charges, the p-adic seed, and the amplitude
    /// vector normalised to unit L2 (with the optional interference fold).
    ///
    /// `interference` is `Some((dimension_interference, impulse_hash))`, where
    /// the hash is `stable_hash(impulse)` computed by the caller; `None` (or a
    /// non-positive strength, or `dim < 8`) skips the fold exactly as the CPU
    /// does.
    pub fn run(
        &mut self,
        signature: &[f32],
        interference: Option<(f32, u64)>,
    ) -> Result<WeylOutput, GpuError> {
        expect_len("signature", signature.len(), self.n)?;
        self.queue
            .write_buffer(&self.signature, 0, bytemuck::cast_slice(signature));

        let di = interference
            .and_then(|(strength, hash)| di_params(self.dim, self.n, strength, hash, self.grid));
        if let Some(params) = &di {
            self.queue
                .write_buffer(&self.di_uniform, 0, bytemuck::bytes_of(params));
        }
        self.last_dispatches = if di.is_some() { 4 } else { 2 };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dzeta-weyl run"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dzeta-weyl"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.ampl_pipeline);
            pass.set_bind_group(0, &self.ampl_bg, &[]);
            pass.dispatch_workgroups(self.grid, 1, 1);

            match &di {
                Some(_) => {
                    // norm1 + padic_base, fold, then norm2 + scale.
                    pass.set_pipeline(&self.reduce_pipeline);
                    pass.set_bind_group(0, &self.reduce_bg, &[]);
                    pass.dispatch_workgroups(1, 1, 1);

                    pass.set_pipeline(&self.di_pipeline);
                    pass.set_bind_group(0, &self.di_bg, &[]);
                    pass.dispatch_workgroups(self.grid, 1, 1);

                    pass.set_pipeline(&self.finish_di_pipeline);
                    pass.set_bind_group(0, &self.finish_di_bg, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                None => {
                    // norm1 + padic_base + scale, in one workgroup.
                    pass.set_pipeline(&self.finish_plain_pipeline);
                    pass.set_bind_group(0, &self.finish_plain_bg, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }
        }
        encoder.copy_buffer_to_buffer(&self.out, 0, &self.staging, 0, self.out_bytes);
        self.queue.submit(Some(encoder.finish()));

        // One poll: the map request is sequenced after the submission, so the
        // single wait below is enough (same reasoning as `keys.rs`).
        let slice = self.staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::Readback {
                detail: format!("device poll while mapping: {e}"),
            })?;
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                return Err(GpuError::Readback {
                    detail: format!("map_async: {e}"),
                })
            }
            Err(e) => {
                return Err(GpuError::Readback {
                    detail: format!("map callback never fired: {e}"),
                })
            }
        }

        {
            let view = self
                .staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| GpuError::Readback {
                    detail: format!("get_mapped_range: {e}"),
                })?;
            let floats: &[f32] = bytemuck::cast_slice(&view);
            if floats.len() != self.out_scratch.len() {
                self.staging.unmap();
                return Err(GpuError::Readback {
                    detail: format!(
                        "mapped {} f32, expected {}",
                        floats.len(),
                        self.out_scratch.len()
                    ),
                });
            }
            self.out_scratch.copy_from_slice(floats);
        }
        self.staging.unmap();

        Ok(WeylOutput {
            ampl: self.out_scratch[..2 * self.dim].to_vec(),
            padic: self.out_scratch[2 * self.dim..].to_vec(),
        })
    }

    /// Switches the transform to compensated (Neumaier) accumulation.
    ///
    /// A no-op, and deliberately so: `GpuWeyl` is already carried in two-float
    /// arithmetic end to end (split-bit `two_prod`, `two_sum`/`quick_two_sum`,
    /// and a compensated 64-lane reduction in `weyl_reduce_norm`), because the
    /// phase `theta * zeta_basis` reaches ~6e5 rad where an f32 ulp is wider
    /// than the phase itself. Its measured accuracy is 2e-7 rms relative, i.e.
    /// the same class this flag buys elsewhere. The flag is stored and reported
    /// so callers can set it uniformly on every GPU object.
    pub fn set_precise(&mut self, precise: bool) {
        self.precise_flag = precise;
    }

    /// What [`GpuWeyl::set_precise`] was last set to; the transform's arithmetic
    /// does not change, it is compensated in both states.
    pub fn precise(&self) -> bool {
        self.precise_flag
    }

    /// One-line description of the adapter actually in use.
    pub fn adapter_summary(&self) -> String {
        format!(
            "{} | {:?} | {:?} | driver {} ({}) | vendor 0x{:04x} device 0x{:04x}",
            self.info.name,
            self.info.backend,
            self.info.device_type,
            self.info.driver,
            self.info.driver_info,
            self.info.vendor,
            self.info.device
        )
    }

    /// Complex elements of the amplitude vector.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Seed primes this transform consumes.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Workgroups per dimension sweep.
    pub fn grid(&self) -> u32 {
        self.grid
    }

    /// Dispatches the last `run` issued: 2 without interference, 4 with it.
    pub fn dispatch_count(&self) -> usize {
        self.last_dispatches
    }
}

/// SplitMix64 step, byte-identical to `dzeta_core::hash::splitmix64`.
///
/// The dimensional-interference seeds are integers, so deriving them on the host
/// loses nothing and keeps the shader free of hash state.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Shifts, stride and strength of the interference fold.
///
/// Reproduces `apply_dimensional_interference`: the three shifts, the odd stride
/// and the strength all derive from `impulse_hash` the same way, so the caller
/// only has to hash the impulse string. Returns `None` when the reference would
/// skip the fold (`strength <= 0`, `dim < 8`).
fn di_params(
    dim: usize,
    n: usize,
    strength: f32,
    impulse_hash: u64,
    grid: u32,
) -> Option<DiParams> {
    if dim < 8 || !(strength > 0.0) {
        return None;
    }
    let count = dim as u64;
    let mut state = impulse_hash ^ count.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut next_shift = || 1 + splitmix64(&mut state) % (count - 1);
    let shift_a = next_shift() as u32;
    let shift_b = next_shift() as u32;
    let shift_c = next_shift() as u32;
    let mut stride = next_shift();
    if stride & 1 == 0 {
        stride += 1;
    }
    if stride >= count {
        stride = 1;
    }
    let dim_gain = (((count as f64) + 2.0).log2() / 194.0f64.log2()).sqrt();
    let strength = ((strength as f64) * dim_gain).min(0.65) as f32;
    Some(DiParams {
        dim: dim as u32,
        n: n as u32,
        shift_a,
        shift_b,
        shift_c,
        stride: stride as u32,
        strength,
        scalars_off: grid,
    })
}
