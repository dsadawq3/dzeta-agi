//! GPU scoring for the DZETA candidate scorer.
//!
//! The CPU scorer needs seven scalars per candidate per token. Computing them
//! with seven separate kernels would stream the same candidate vectors seven
//! times, and the workload is already memory bound by roughly 28x on the target
//! hardware (see `tools/gpu-probe/README.md`). This crate fuses all seven into a
//! single compute pass:
//!
//! ```text
//! 1. dm_abs          |sum conj(routed_fp)  * keys[c]|
//! 2. padic_dot        sum routed_padic     * padic[c]          (raw, CPU clamps)
//! 3. raw_fit         |sum conj(counter_fp) * keys[c]|
//! 4. bridge_sim      |sum conj(gpcc * transition[c]) * query[c]| / sqrt(pn * qn)
//! 5. neg_dot         |sum conj(routed_fp)  * neg_key[c]|
//! 6. neg_padic_dot    sum routed_padic     * neg_padic[c]
//! 7. gpcc_sim         max(0, Re(sum conj(keys[c]) * gpcc_state))
//! ```
//!
//! Shape of the kernel, taken from the measured probe: 4 candidates per 256-thread
//! workgroup, 64 threads (one wave) per candidate, a fixed-order tree reduction
//! inside each 64-lane group, and the dispatch grid passed explicitly in a
//! uniform. Arithmetic is `f32` with every product written out, so the rounding
//! order never depends on the compiler.
//!
//! Two accumulator variants are built from the same kernel body
//! (`scorer.wgsl`): the plain `f32` one, and a compensated one selected by
//! [`GpuScorer::set_precise`]. The plain variant accumulates 2048 terms in `f32`
//! and lands ~5.7e-6 relative from the `f64` reference on the production shape,
//! which is enough to flip the argmax after a dozen generated tokens. The
//! compensated variant keeps a Neumaier `(sum, comp)` pair per scalar, carries the
//! exact residual of every product (Dekker `two_prod` with a bit-mask split -
//! WGSL `fma` is **not** fused on this driver, so an fma-based `two_prod`
//! collapses to its high half), merges the compensations through the 64-lane
//! reduction, and forms the magnitudes in double-float. It measures ~5.8e-8
//! relative, i.e. one f32 rounding, for ~1.3x the wall time.
//!
//! The 64-lane reduction width is a correctness requirement on this hardware, not
//! a preference. Driver 30.0.15021 on the RX 580 (Polaris) returns wrong values
//! for workgroup reductions that cross a wavefront: the same data verified with
//! 64-lane groups is exact, and a 256-thread LDS tree corrupts thousands of
//! output values while still passing a five-candidate spot check. Anything that
//! widens the reduction past one wave will silently produce a plausible-looking
//! but wrong score, so [`crate::CANDIDATES_PER_WORKGROUP`] and the 64-lane
//! segments in `scorer.wgsl` must stay in step.
//!
//! The six per-candidate tensors are packed into one storage buffer (viewed
//! twice: `vec2<f32>` for the complex sections, `f32` for the real ones), which
//! keeps the bind group at four storage buffers. That is not cosmetic: on the
//! RX 580 driver 30.0.15021 a bind group with eight storage buffers makes the
//! workgroup tree reduction return wrong values for every workgroup past the
//! first resident tranche, while the identical kernel with four storage buffers
//! is exact.
//!
//! ```no_run
//! use dzeta_gpu::{CandidateBatch, GpuScorer, StepInput};
//! # fn demo() -> Result<(), Box<dyn std::error::Error>> {
//! let (count, dim) = (4usize, 8usize);
//! let zeros_c = vec![0.0f32; count * dim * 2];
//! let zeros_r = vec![0.0f32; count * dim];
//! let mut gpu = GpuScorer::new(count, dim)?;
//! gpu.upload(&CandidateBatch {
//!     keys: &zeros_c, padic: &zeros_r, neg_key: &zeros_c,
//!     neg_padic: &zeros_r, transition: &zeros_c, query: &zeros_c,
//! })?;
//! let step_c = vec![0.0f32; dim * 2];
//! let step_r = vec![0.0f32; dim];
//! let dots = gpu.run(&StepInput {
//!     routed_fp: &step_c, counter_fp: &step_c,
//!     gpcc_state: &step_c, routed_padic: &step_r,
//! })?;
//! assert_eq!(dots.dm_abs.len(), count);
//! # Ok(())
//! # }
//! ```
//!
//! [`GpuScorer::new`] returns an error, not a panic, when no Vulkan or DX12
//! adapter exists, so a caller can fall back to the CPU path.
//!
//! A second, much smaller kernel lives in [`keys::GpuKeys`]: the Gross-Pitaevskii
//! concept scan, `sim[c] = max(0, Re(sum conj(keys[c]) * state))`, which streams
//! one key vector per candidate. It shares this crate's adapter selection, kernel
//! shape and 64-lane reduction rule, and it is the same shape the probe measured
//! at 0.46 - 0.50 ms for 4305 x 2048.
//!
//! [`weyl::GpuWeyl`] is the Weyl context transform: the per-token amplitude and
//! p-adic seed vectors the CPU otherwise builds in 1.5-2.0 ms. It keeps the same
//! workgroup shape and reduction rule, and carries its own two-float phase
//! arithmetic because the transform's `theta * zeta_basis` product reaches 6e5
//! radians, where an f32 ulp is larger than the phase itself.

use std::fmt;

const SCORER_WGSL: &str = include_str!("scorer.wgsl");
const SCORER_ACC_PLAIN: &str = include_str!("scorer_acc_plain.wgsl");
const SCORER_ACC_PRECISE: &str = include_str!("scorer_acc_precise.wgsl");

/// The scorer body with one of the two accumulator blocks substituted.
///
/// `scorer.wgsl` carries the loop, the layout and the reduction tree exactly
/// once; the accumulator block is the only thing that differs between the plain
/// and the compensated pipeline, so the two variants cannot drift apart.
fn scorer_source(precise: bool) -> String {
    let acc = if precise {
        SCORER_ACC_PRECISE
    } else {
        SCORER_ACC_PLAIN
    };
    assert_eq!(
        SCORER_WGSL.matches("//@@ACC@@").count(),
        1,
        "scorer.wgsl must contain exactly one accumulator marker"
    );
    SCORER_WGSL.replace("//@@ACC@@", acc)
}

/// Threads per workgroup. One workgroup scores one candidate.
pub const WORKGROUP_SIZE: u32 = 256;

/// Largest dispatch grid this driver handles correctly.
///
/// The probe found 16384 workgroups of 256 threads returning wrong sums on the
/// Polaris driver (`30.0.15021`), so batches that need more workgroups than this
/// are split into several dispatches instead of one big grid. With
/// [`CANDIDATES_PER_WORKGROUP`] candidates scored per workgroup, one dispatch
/// covers `MAX_GRID * CANDIDATES_PER_WORKGROUP` candidates.
pub const MAX_GRID: u32 = 8192;

/// Scalars produced per candidate.
const OUT_STRIDE: usize = 7;

/// Candidates scored by one workgroup: 64 threads each, one wave per candidate.
///
/// Do not raise this without raising the workgroup size by the same factor: the
/// per-candidate reduction has to stay inside one wave (64 lanes) on this driver.
pub const CANDIDATES_PER_WORKGROUP: u32 = 4;

/// Workgroup memory the reduction needs: 13 `f32` per thread.
const REDUCTION_BYTES: u32 = 13 * 4 * WORKGROUP_SIZE;

/// Workgroup memory the compensated reduction needs: 13 `(s, c)` pairs per
/// thread, so twice the plain footprint (26624 B at 256 threads).
const PRECISE_REDUCTION_BYTES: u32 = 13 * 8 * WORKGROUP_SIZE;

/// Norm floor below which `bridge_sim` is reported as zero (same constant the
/// CPU scorer uses). Baked into the shader; exposed so callers can tell an exact
/// zero from a small value.
pub const BRIDGE_NORM_FLOOR: f32 = 1.0e-30;

/// Immutable per-candidate tensors, uploaded once and reused for every token.
///
/// Complex vectors are interleaved `(re, im)` pairs: `count * dim * 2` floats.
/// Real vectors are `count * dim` floats. Candidate `c` starts at
/// `c * dim * 2` (complex) or `c * dim` (real).
#[derive(Debug, Clone, Copy)]
pub struct CandidateBatch<'a> {
    /// `count * dim * 2` interleaved complex keys.
    pub keys: &'a [f32],
    /// `count * dim` p-adic weights.
    pub padic: &'a [f32],
    /// `count * dim * 2` interleaved complex negative keys.
    pub neg_key: &'a [f32],
    /// `count * dim` negative p-adic weights.
    pub neg_padic: &'a [f32],
    /// `count * dim * 2` interleaved complex bridge transitions.
    pub transition: &'a [f32],
    /// `count * dim * 2` interleaved complex query vectors.
    pub query: &'a [f32],
}

/// The small vectors that change every token.
#[derive(Debug, Clone, Copy)]
pub struct StepInput<'a> {
    /// `dim * 2` interleaved complex routed fingerprint.
    pub routed_fp: &'a [f32],
    /// `dim * 2` interleaved complex counter fingerprint.
    pub counter_fp: &'a [f32],
    /// `dim * 2` interleaved complex GPCC state.
    pub gpcc_state: &'a [f32],
    /// `dim` routed p-adic weights.
    pub routed_padic: &'a [f32],
}

/// The seven scalars per candidate, all of length `count`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepDots {
    /// `|sum conj(routed_fp) * keys[c]|`.
    pub dm_abs: Vec<f32>,
    /// `sum routed_padic * padic[c]`, raw (the CPU clamps).
    pub padic_dot: Vec<f32>,
    /// `|sum conj(counter_fp) * keys[c]|`.
    pub raw_fit: Vec<f32>,
    /// Projected-bridge similarity in `[0, 1]`.
    pub bridge_sim: Vec<f32>,
    /// `|sum conj(routed_fp) * neg_key[c]|`.
    pub neg_dot: Vec<f32>,
    /// `sum routed_padic * neg_padic[c]`, raw.
    pub neg_padic_dot: Vec<f32>,
    /// `max(0, Re(sum conj(keys[c]) * gpcc_state))`.
    pub gpcc_sim: Vec<f32>,
}

/// Everything that can go wrong before a [`StepDots`] comes back.
#[derive(Debug)]
pub enum GpuError {
    /// A slice did not have the length the batch shape requires.
    Shape {
        /// Which input was wrong.
        what: &'static str,
        /// Elements expected.
        expected: usize,
        /// Elements received.
        got: usize,
    },
    /// The requested shape cannot be expressed on this device.
    Unsupported {
        /// Human-readable reason.
        detail: String,
    },
    /// No Vulkan or DX12 adapter was usable.
    NoAdapter {
        /// What was asked for.
        backends: &'static str,
        /// Why nothing matched.
        detail: String,
    },
    /// Adapter/device/pipeline creation failed.
    Device {
        /// Which stage failed.
        stage: &'static str,
        /// Driver or validation message.
        detail: String,
    },
    /// The result could not be mapped back to the CPU.
    Readback {
        /// Mapping or polling message.
        detail: String,
    },
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::Shape {
                what,
                expected,
                got,
            } => write!(f, "{what}: expected {expected} elements, got {got}"),
            GpuError::Unsupported { detail } => {
                write!(f, "unsupported shape or device: {detail}")
            }
            GpuError::NoAdapter { backends, detail } => {
                write!(f, "no usable GPU adapter ({backends}): {detail}")
            }
            GpuError::Device { stage, detail } => write!(f, "{stage} failed: {detail}"),
            GpuError::Readback { detail } => write!(f, "readback failed: {detail}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Float offsets of the six sections inside the packed candidate buffer.
///
/// Every section length is rounded up to an even number of floats, so every
/// complex section starts on an 8-byte boundary and its `vec2` index is exact.
#[derive(Debug, Clone, Copy)]
struct Layout {
    keys: u32,
    padic: u32,
    neg_key: u32,
    neg_padic: u32,
    transition: u32,
    query: u32,
    total: u32,
}

impl Layout {
    fn new(count: usize, dim: usize) -> Option<Self> {
        let cd = count.checked_mul(dim)?;
        let cd_even = cd.checked_add(cd & 1)?;
        let keys = 0u32;
        let padic = 2 * cd_even;
        let neg_key = 3 * cd_even;
        let neg_padic = 5 * cd_even;
        let transition = 6 * cd_even;
        let query = 8 * cd_even;
        let total = 10 * cd_even;
        // Every offset and every vec2 index has to fit a u32.
        if total > u32::MAX as usize {
            return None;
        }
        Some(Layout {
            keys: keys as u32,
            padic: padic as u32,
            neg_key: neg_key as u32,
            neg_padic: neg_padic as u32,
            transition: transition as u32,
            query: query as u32,
            total: total as u32,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    count: u32,
    dim: u32,
    grid: u32,
    grid_offset: u32,
    c_neg_key: u32,
    c_transition: u32,
    c_query: u32,
    f_padic: u32,
    f_neg_padic: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

struct Chunk {
    bind_group: wgpu::BindGroup,
    grid: u32,
}

/// A GPU scorer bound to one `count x dim` candidate batch.
///
/// Buffers are allocated once in [`GpuScorer::new`] and reused by every
/// [`GpuScorer::run`], so a token costs one upload of the small step vectors, one
/// dispatch per 8192 candidates, and one readback.
pub struct GpuScorer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    count: usize,
    dim: usize,
    real_len: usize,
    complex_len: usize,
    layout: Layout,
    candidates: wgpu::Buffer,
    step: wgpu::Buffer,
    step_scratch: Vec<f32>,
    out: wgpu::Buffer,
    out_bytes: u64,
    staging: wgpu::Buffer,
    out_scratch: Vec<f32>,
    chunks: Vec<Chunk>,
    pipeline: wgpu::ComputePipeline,
    /// Compensated variant of the same kernel; `None` when the adapter's
    /// workgroup storage cannot hold the wider reduction.
    precise_pipeline: Option<wgpu::ComputePipeline>,
    /// Whether `run` dispatches the compensated pipeline.
    want_precise: bool,
}

impl GpuScorer {
    /// Builds the device, the pipeline and every buffer for a `count x dim` batch.
    ///
    /// Picks a Vulkan adapter first, then DX12; `DZETA_GPU_BACKEND=dx12` or
    /// `DZETA_GPU_BACKEND=vulkan` restricts the search to one backend. Returns
    /// [`GpuError::NoAdapter`] when nothing is usable, so callers can fall back
    /// to the CPU scorer.
    pub fn new(count: usize, dim: usize) -> Result<Self, GpuError> {
        if count == 0 || dim == 0 {
            return Err(GpuError::Unsupported {
                detail: format!("count and dim must be non-zero (count={count}, dim={dim})"),
            });
        }
        let real_len = count.checked_mul(dim).ok_or_else(|| GpuError::Unsupported {
            detail: format!("count * dim overflows usize (count={count}, dim={dim})"),
        })?;
        let complex_len = real_len.checked_mul(2).ok_or_else(|| GpuError::Unsupported {
            detail: format!("count * dim * 2 overflows usize (count={count}, dim={dim})"),
        })?;
        let layout = Layout::new(count, dim).ok_or_else(|| GpuError::Unsupported {
            detail: format!(
                "count * dim = {real_len} is too large: the packed candidate buffer needs \
                 10 * count * dim float indices, which no longer fit a u32"
            ),
        })?;

        let adapter = pick_adapter()?;
        let info = adapter.get_info();
        let limits = adapter.limits();

        if limits.max_compute_workgroup_storage_size < REDUCTION_BYTES {
            return Err(GpuError::Unsupported {
                detail: format!(
                    "adapter offers {} B of workgroup storage, the reduction needs {REDUCTION_BYTES} B",
                    limits.max_compute_workgroup_storage_size
                ),
            });
        }
        if limits.max_compute_invocations_per_workgroup < WORKGROUP_SIZE {
            return Err(GpuError::Unsupported {
                detail: format!(
                    "adapter allows {} invocations per workgroup, the kernel needs {WORKGROUP_SIZE}",
                    limits.max_compute_invocations_per_workgroup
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

        let (device, queue) = open_device(&adapter, "dzeta-gpu")?;

        // Buffer sizes, checked against what the device actually accepts.
        let packed_bytes = layout.total as u64 * 4;
        let step_bytes = dim as u64 * 7 * 4;
        let out_bytes = count as u64 * OUT_STRIDE as u64 * 4;
        let cap = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if packed_bytes > cap {
            return Err(GpuError::Unsupported {
                detail: format!(
                    "the packed candidate buffer is {packed_bytes} B, above the {cap} B binding limit"
                ),
            });
        }
        if step_bytes > cap || out_bytes > limits.max_buffer_size {
            return Err(GpuError::Unsupported {
                detail: format!(
                    "step ({step_bytes} B) or output ({out_bytes} B) buffer exceeds the device limit {cap} B"
                ),
            });
        }

        // Pipeline. A broken shader comes back as an error instead of a panic.
        let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let plain_source = scorer_source(false);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dzeta-gpu scorer"),
            source: wgpu::ShaderSource::Wgsl(plain_source.as_str().into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dzeta-gpu bgl"),
            entries: &[
                storage_entry(0),
                storage_entry(1),
                storage_entry(2),
                storage_entry_rw(3),
                uniform_entry(4),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dzeta-gpu layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("dzeta-gpu score"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("score_candidates"),
            compilation_options: Default::default(),
            cache: None,
        });
        // The compensated variant is the same kernel body with the other
        // accumulator block. It is only built when the adapter can hold the
        // wider workgroup reduction; otherwise `set_precise(true)` reports an
        // error from `run` instead of silently scoring in f32.
        let precise_pipeline = if limits.max_compute_workgroup_storage_size
            >= PRECISE_REDUCTION_BYTES
        {
            let precise_source = scorer_source(true);
            let precise_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("dzeta-gpu scorer precise"),
                source: wgpu::ShaderSource::Wgsl(precise_source.as_str().into()),
            });
            Some(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("dzeta-gpu score precise"),
                layout: Some(&pipeline_layout),
                module: &precise_module,
                entry_point: Some("score_candidates"),
                compilation_options: Default::default(),
                cache: None,
            }))
        } else {
            None
        };
        if let Some(err) = pollster::block_on(error_scope.pop()) {
            return Err(GpuError::Device {
                stage: "pipeline creation",
                detail: err.to_string(),
            });
        }

        let candidates = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-gpu candidates"),
            size: packed_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let step = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-gpu step"),
            size: step_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-gpu out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-gpu readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // One bind group per dispatch chunk: the uniform holds the grid, and the
        // grid never changes for a given batch, so it is written once here.
        let per_chunk = MAX_GRID as usize * CANDIDATES_PER_WORKGROUP as usize;
        let chunk_count = count.div_ceil(per_chunk);
        let mut chunks = Vec::with_capacity(chunk_count);
        for i in 0..chunk_count {
            let start = i * per_chunk;
            let in_chunk = (count - start).min(per_chunk);
            let grid = in_chunk.div_ceil(CANDIDATES_PER_WORKGROUP as usize) as u32;
            let params = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dzeta-gpu params"),
                size: std::mem::size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(
                &params,
                0,
                bytemuck::bytes_of(&Params {
                    count: count as u32,
                    dim: dim as u32,
                    grid,
                    grid_offset: start as u32,
                    // vec2 indices of the complex sections (float offset / 2).
                    c_neg_key: layout.neg_key / 2,
                    c_transition: layout.transition / 2,
                    c_query: layout.query / 2,
                    f_padic: layout.padic,
                    f_neg_padic: layout.neg_padic,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                }),
            );
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dzeta-gpu bg"),
                layout: &bind_group_layout,
                entries: &[
                    // The packed buffer, viewed twice: complex sections as vec2,
                    // real sections as f32. Both bindings are read-only.
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: candidates.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: candidates.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: step.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: params.as_entire_binding(),
                    },
                ],
            });
            chunks.push(Chunk { bind_group, grid });
        }

        Ok(Self {
            device,
            queue,
            info,
            count,
            dim,
            real_len,
            complex_len,
            layout,
            candidates,
            step,
            step_scratch: vec![0.0; dim * 7],
            out,
            out_bytes,
            staging,
            out_scratch: vec![0.0; count * OUT_STRIDE],
            chunks,
            pipeline,
            precise_pipeline,
            want_precise: false,
        })
    }

    /// Uploads the per-candidate tensors. Lengths are validated, never assumed.
    pub fn upload(&mut self, batch: &CandidateBatch<'_>) -> Result<(), GpuError> {
        expect_len("keys", batch.keys.len(), self.complex_len)?;
        expect_len("padic", batch.padic.len(), self.real_len)?;
        expect_len("neg_key", batch.neg_key.len(), self.complex_len)?;
        expect_len("neg_padic", batch.neg_padic.len(), self.real_len)?;
        expect_len("transition", batch.transition.len(), self.complex_len)?;
        expect_len("query", batch.query.len(), self.complex_len)?;

        // One buffer, six writes at fixed offsets: no combined copy on the CPU.
        let l = self.layout;
        self.write_section(l.keys, batch.keys);
        self.write_section(l.padic, batch.padic);
        self.write_section(l.neg_key, batch.neg_key);
        self.write_section(l.neg_padic, batch.neg_padic);
        self.write_section(l.transition, batch.transition);
        self.write_section(l.query, batch.query);
        Ok(())
    }

    /// Writes one section into the packed candidate buffer at a float offset.
    fn write_section(&self, offset_floats: u32, data: &[f32]) {
        debug_assert!(
            (offset_floats as u64 + data.len() as u64) * 4 <= self.layout.total as u64 * 4,
            "section write runs past the packed candidate buffer"
        );
        self.queue.write_buffer(
            &self.candidates,
            offset_floats as u64 * 4,
            bytemuck::cast_slice(data),
        );
    }

    /// Scores every candidate for one token and reads the seven scalars back.
    ///
    /// Allocates nothing: the step vectors are packed into a reused buffer, the
    /// candidate buffer stays resident, and the readback goes through one reused
    /// staging buffer.
    pub fn run(&mut self, input: &StepInput<'_>) -> Result<StepDots, GpuError> {
        let step_complex = self.dim * 2;
        expect_len("routed_fp", input.routed_fp.len(), step_complex)?;
        expect_len("counter_fp", input.counter_fp.len(), step_complex)?;
        expect_len("gpcc_state", input.gpcc_state.len(), step_complex)?;
        expect_len("routed_padic", input.routed_padic.len(), self.dim)?;

        // Pack: routed_fp | counter_fp | gpcc_state | routed_padic.
        let d2 = self.dim * 2;
        let s = &mut self.step_scratch;
        s[0..d2].copy_from_slice(input.routed_fp);
        s[d2..2 * d2].copy_from_slice(input.counter_fp);
        s[2 * d2..3 * d2].copy_from_slice(input.gpcc_state);
        s[3 * d2..3 * d2 + self.dim].copy_from_slice(input.routed_padic);
        self.queue
            .write_buffer(&self.step, 0, bytemuck::cast_slice(&self.step_scratch));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dzeta-gpu run"),
            });
        let pipeline = self.active_pipeline()?;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dzeta-gpu score"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            for chunk in &self.chunks {
                pass.set_bind_group(0, &chunk.bind_group, &[]);
                pass.dispatch_workgroups(chunk.grid, 1, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&self.out, 0, &self.staging, 0, self.out_bytes);
        self.queue.submit(Some(encoder.finish()));

        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::Readback {
                detail: format!("device poll: {e}"),
            })?;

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
            let view = slice
                .get_mapped_range()
                .map_err(|e| GpuError::Readback {
                    detail: format!("get_mapped_range: {e}"),
                })?;
            let floats: &[f32] = bytemuck::cast_slice(&view);
            if floats.len() != self.out_scratch.len() {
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

        let raw = &self.out_scratch;
        let mut dots = StepDots {
            dm_abs: Vec::with_capacity(self.count),
            padic_dot: Vec::with_capacity(self.count),
            raw_fit: Vec::with_capacity(self.count),
            bridge_sim: Vec::with_capacity(self.count),
            neg_dot: Vec::with_capacity(self.count),
            neg_padic_dot: Vec::with_capacity(self.count),
            gpcc_sim: Vec::with_capacity(self.count),
        };
        for c in 0..self.count {
            let o = c * OUT_STRIDE;
            dots.dm_abs.push(raw[o]);
            dots.padic_dot.push(raw[o + 1]);
            dots.raw_fit.push(raw[o + 2]);
            dots.bridge_sim.push(raw[o + 3]);
            dots.neg_dot.push(raw[o + 4]);
            dots.neg_padic_dot.push(raw[o + 5]);
            dots.gpcc_sim.push(raw[o + 6]);
        }
        Ok(dots)
    }

    /// Switches the scalar accumulators to compensated (Neumaier) summation.
    ///
    /// The flag selects a pipeline; the batch, the buffers and the bind groups
    /// are shared, so it can be toggled between runs and costs nothing to set.
    /// Both pipelines are built in [`GpuScorer::new`].
    ///
    /// In this mode every product keeps its exact residual (Dekker `two_prod`,
    /// mask split - WGSL `fma` is not fused on the Polaris driver) and every
    /// accumulator carries a `(sum, comp)` pair through the 64-lane reduction,
    /// so the seven scalars track the `f64` reference to ~1e-7 relative instead
    /// of ~6e-6. It is the mode to run when the argmax must not drift from the
    /// CPU path.
    ///
    /// On an adapter whose workgroup storage cannot hold the wider reduction
    /// (26624 B instead of 13312 B) the compensated pipeline is not built; the
    /// flag then stays off, [`GpuScorer::precise`] reports `false`, and
    /// [`GpuScorer::run`] returns [`GpuError::Unsupported`] rather than scoring
    /// in f32 while claiming to be precise.
    pub fn set_precise(&mut self, precise: bool) {
        self.want_precise = precise;
    }

    /// Whether [`GpuScorer::run`] currently dispatches the compensated kernel.
    pub fn precise(&self) -> bool {
        self.want_precise && self.precise_pipeline.is_some()
    }

    /// The pipeline `run` must dispatch for the current mode.
    fn active_pipeline(&self) -> Result<&wgpu::ComputePipeline, GpuError> {
        if !self.want_precise {
            return Ok(&self.pipeline);
        }
        self.precise_pipeline
            .as_ref()
            .ok_or_else(|| GpuError::Unsupported {
                detail: format!(
                    "compensated mode needs {PRECISE_REDUCTION_BYTES} B of workgroup storage, \
                     this adapter offers less than that"
                ),
            })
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

    /// Candidates in this batch.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Elements per candidate vector.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Dispatches a `run` needs; above 1 means the grid was split.
    pub fn dispatch_count(&self) -> usize {
        self.chunks.len()
    }
}

fn expect_len(what: &'static str, got: usize, expected: usize) -> Result<(), GpuError> {
    if got == expected {
        Ok(())
    } else {
        Err(GpuError::Shape {
            what,
            expected,
            got,
        })
    }
}

/// Picks the adapter both compute kernels run on: Vulkan before DX12, a discrete
/// GPU before an integrated one, and a software adapter only if nothing else
/// exists. `DZETA_GPU_BACKEND=dx12|vulkan` restricts the search to one backend.
fn pick_adapter() -> Result<wgpu::Adapter, GpuError> {
    let backends = backends_from_env();
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    desc.flags = wgpu::InstanceFlags::from_build_config().with_env();
    let instance = wgpu::Instance::new(desc);

    let mut adapters = pollster::block_on(instance.enumerate_adapters(backends));
    if adapters.is_empty() {
        return Err(GpuError::NoAdapter {
            backends: backend_names(backends),
            detail: "the instance reported no adapter for the requested backends".to_string(),
        });
    }
    // Software adapters only if nothing else exists, then Vulkan before DX12,
    // then a discrete GPU before an integrated one.
    if adapters
        .iter()
        .any(|a| a.get_info().device_type != wgpu::DeviceType::Cpu)
    {
        adapters.retain(|a| a.get_info().device_type != wgpu::DeviceType::Cpu);
    }
    adapters.sort_by_key(|a| {
        let info = a.get_info();
        let backend_rank = match info.backend {
            wgpu::Backend::Vulkan => 0u8,
            wgpu::Backend::Dx12 => 1,
            _ => 2,
        };
        let type_rank = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 0u8,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Cpu => 3,
            wgpu::DeviceType::Other => 4,
        };
        (backend_rank, type_rank)
    });
    Ok(adapters.remove(0))
}

/// Opens a device and queue on `adapter` with the adapter's own limits.
///
/// `label` names the caller in device errors and in the uncaptured-error hook, so
/// two compute objects on one machine stay distinguishable in the log.
fn open_device(
    adapter: &wgpu::Adapter,
    label: &str,
) -> Result<(wgpu::Device, wgpu::Queue), GpuError> {
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some(label),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .map_err(|e| GpuError::Device {
        stage: "request_device",
        detail: e.to_string(),
    })?;

    let tag = label.to_string();
    device.on_uncaptured_error(std::sync::Arc::new(move |e: wgpu::Error| {
        eprintln!("[{tag}] uncaptured GPU error: {e}");
    }));
    Ok((device, queue))
}

fn backends_from_env() -> wgpu::Backends {
    match std::env::var("DZETA_GPU_BACKEND") {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            "dx12" | "d3d12" => wgpu::Backends::DX12,
            "vulkan" | "vk" => wgpu::Backends::VULKAN,
            other => {
                eprintln!(
                    "[dzeta-gpu] unknown DZETA_GPU_BACKEND={other:?}, using Vulkan then DX12"
                );
                wgpu::Backends::VULKAN | wgpu::Backends::DX12
            }
        },
        Err(_) => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
    }
}

fn backend_names(backends: wgpu::Backends) -> &'static str {
    if backends == wgpu::Backends::VULKAN {
        "vulkan"
    } else if backends == wgpu::Backends::DX12 {
        "dx12"
    } else {
        "vulkan+dx12"
    }
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry_rw(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests;

pub mod keys;
pub mod weyl;

pub use keys::GpuKeys;
pub use weyl::{GpuWeyl, WeylConstants, WeylOutput};
