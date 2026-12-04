//! GP concept scan: one alpha per oscillator against a shared state vector.
//!
//! For `count` oscillators and `dim` complex elements:
//!
//! ```text
//! sim[c] = max(0, Re(sum_j conj(keys[c][j]) * state[j]))
//! ```
//!
//! This is the `gpcc_sim` scalar of the fused scorer without the six other
//! tensors, so it streams one key vector per candidate instead of five. Same
//! device setup, same kernel shape, same reduction rule as [`crate::GpuScorer`]:
//! 4 candidates per 256-thread workgroup, 64 threads (one wave) per candidate,
//! a fixed-order tree reduction inside a 64-slot workgroup segment, and the
//! dispatch grid passed explicitly in a uniform with at most 8192 workgroups per
//! dispatch.
//!
//! ```no_run
//! use dzeta_gpu::GpuKeys;
//! # fn demo() -> Result<(), Box<dyn std::error::Error>> {
//! let (count, dim) = (4305usize, 2048usize);
//! let mut gpu = GpuKeys::new(count, dim)?;
//! gpu.upload(&vec![0.0f32; count * dim * 2])?;   // once per model
//! let state = vec![0.0f32; dim * 2];
//! let sim = gpu.run(&state)?;                     // once per state
//! assert_eq!(sim.len(), count);
//! # Ok(())
//! # }
//! ```
//!
//! Every buffer is allocated once in [`GpuKeys::new`] and reused by every
//! [`GpuKeys::run`], so a pass costs one 16 KB state upload, one dispatch per
//! 32768 candidates, and one readback of `count` floats.
//!
//! [`GpuKeys::accumulate`] is the other half of the GPCC update:
//!
//! ```text
//! out[j] = sum_i weight[i] * keys[i][j]        (complex, `dim * 2` floats out)
//! ```
//!
//! It parallelises over `j` instead: one thread owns one complex output element
//! and reduces over every active candidate itself, so there is no cross-thread
//! reduction, no workgroup memory and no atomics. That makes it bit-reproducible
//! and independent of grid size, and it reads each key element exactly once.
//! Zero weights are dropped on the host before the dispatch, so a sparse weight
//! vector costs proportionally fewer bytes.

use crate::{
    expect_len, open_device, pick_adapter, storage_entry, storage_entry_rw, uniform_entry, GpuError,
    CANDIDATES_PER_WORKGROUP, MAX_GRID, WORKGROUP_SIZE,
};

const KEYS_WGSL: &str = include_str!("keys.wgsl");
const ACCUM_WGSL: &str = include_str!("keys_accum.wgsl");
const KEYS_ACC_PLAIN: &str = include_str!("keys_acc_plain.wgsl");
const KEYS_ACC_PRECISE: &str = include_str!("keys_acc_precise.wgsl");

/// The scan body with one of the two accumulator blocks substituted.
///
/// `keys.wgsl` holds the loop and the reduction tree once; only the accumulator
/// arithmetic differs between the plain and the compensated pipeline.
fn keys_source(precise: bool) -> String {
    let acc = if precise {
        KEYS_ACC_PRECISE
    } else {
        KEYS_ACC_PLAIN
    };
    assert_eq!(
        KEYS_WGSL.matches("//@@ACC@@").count(),
        1,
        "keys.wgsl must contain exactly one accumulator marker"
    );
    KEYS_WGSL.replace("//@@ACC@@", acc)
}

/// Threads per workgroup in `keys_accum.wgsl`: one complex element per thread.
///
/// 64 rather than 256 on purpose. With one thread per output element the whole
/// pass is only `dim` threads wide (2048 for the production shape), so 256-thread
/// workgroups would leave 8 of the card's 36 CUs with all the work while
/// 64-thread workgroups spread it over all of them.
const ACC_WORKGROUP: u32 = 64;

/// `keys.wgsl` hardcodes these two numbers; failing here is better than a kernel
/// that quietly scores the wrong candidate.
const _: () = assert!(
    WORKGROUP_SIZE == 256 && CANDIDATES_PER_WORKGROUP == 4,
    "keys.wgsl assumes @workgroup_size(256) and 4 candidates per workgroup"
);

/// `keys_accum.wgsl` hardcodes its workgroup size too.
const _: () = assert!(
    ACC_WORKGROUP == 64,
    "keys_accum.wgsl assumes @workgroup_size(64)"
);

/// Candidates one dispatch covers: `MAX_GRID * CANDIDATES_PER_WORKGROUP`.
fn candidates_per_dispatch() -> usize {
    MAX_GRID as usize * CANDIDATES_PER_WORKGROUP as usize
}

/// Bytes of workgroup memory the reduction needs: one `f32` per thread.
const REDUCTION_BYTES: u32 = 4 * WORKGROUP_SIZE;

/// Bytes the compensated reduction needs: one `(s, c)` pair per thread.
const PRECISE_REDUCTION_BYTES: u32 = 8 * WORKGROUP_SIZE;

/// Uniform block shared with `keys.wgsl`.
///
/// `grid` and `grid_offset` change per dispatch chunk, `count` and `dim` never
/// change for a given batch; the four pads keep the struct 32 B.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    count: u32,
    dim: u32,
    grid: u32,
    grid_offset: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}

struct Chunk {
    bind_group: wgpu::BindGroup,
    grid: u32,
}

/// Uniform block of `keys_accum.wgsl`.
///
/// `dim`, `grid` and `grid_offset` are fixed for a batch, but `active` changes
/// with every weight vector, so it is rewritten at offset 4 on each call.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AccParams {
    dim: u32,
    active: u32,
    grid: u32,
    grid_offset: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}

/// Byte offset of `active` inside [`AccParams`].
const ACC_ACTIVE_OFFSET: u64 = 4;

struct AccChunk {
    params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    grid: u32,
}

/// A GP concept scan bound to one `count x dim` key set.
///
/// Construction picks the same adapter, in the same order, as
/// [`crate::GpuScorer::new`] (see [`pick_adapter`]), so both objects on one
/// machine land on the same device.
pub struct GpuKeys {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    count: usize,
    dim: usize,
    /// `count * dim * 2`: floats in the key buffer.
    keys_len: usize,
    /// `dim * 2`: floats in the state buffer.
    state_len: usize,
    keys: wgpu::Buffer,
    state: wgpu::Buffer,
    out: wgpu::Buffer,
    out_bytes: u64,
    staging: wgpu::Buffer,
    chunks: Vec<Chunk>,
    pipeline: wgpu::ComputePipeline,
    /// Compensated variant of the scan; `None` when the adapter cannot hold the
    /// wider workgroup reduction.
    precise_pipeline: Option<wgpu::ComputePipeline>,
    /// Whether `run` dispatches the compensated scan.
    want_precise: bool,
    /// `count` (index, weight bits) pairs: the compacted weight vector.
    table: wgpu::Buffer,
    table_scratch: Vec<u32>,
    /// `dim * 2` floats, the complex accumulator for [`GpuKeys::accumulate`].
    acc_out: wgpu::Buffer,
    acc_bytes: u64,
    acc_staging: wgpu::Buffer,
    acc_chunks: Vec<AccChunk>,
    acc_pipeline: wgpu::ComputePipeline,
}

impl GpuKeys {
    /// Builds the device, the pipeline and every buffer for a `count x dim` key set.
    ///
    /// Returns [`GpuError::NoAdapter`] when no Vulkan or DX12 adapter is usable,
    /// so a caller can fall back to the CPU scan.
    pub fn new(count: usize, dim: usize) -> Result<Self, GpuError> {
        if count == 0 || dim == 0 {
            return Err(GpuError::Unsupported {
                detail: format!("count and dim must be non-zero (count={count}, dim={dim})"),
            });
        }
        let real_len = count.checked_mul(dim).ok_or_else(|| GpuError::Unsupported {
            detail: format!("count * dim overflows usize (count={count}, dim={dim})"),
        })?;
        let keys_len = real_len.checked_mul(2).ok_or_else(|| GpuError::Unsupported {
            detail: format!("count * dim * 2 overflows usize (count={count}, dim={dim})"),
        })?;
        let state_len = dim.checked_mul(2).ok_or_else(|| GpuError::Unsupported {
            detail: format!("dim * 2 overflows usize (dim={dim})"),
        })?;
        // Every element is addressed as a vec2 index and every candidate offset
        // is a u32 multiply in the shader: `c * dim` has to fit.
        if real_len > u32::MAX as usize {
            return Err(GpuError::Unsupported {
                detail: format!(
                    "count * dim = {real_len} is too large: the kernel indexes keys with a u32"
                ),
            });
        }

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
        if limits.max_storage_buffers_per_shader_stage < 3 {
            return Err(GpuError::Unsupported {
                detail: format!(
                    "adapter allows {} storage buffers per stage, the kernel binds 3",
                    limits.max_storage_buffers_per_shader_stage
                ),
            });
        }

        let (device, queue) = open_device(&adapter, "dzeta-keys")?;

        // Buffer sizes, checked against what the device actually accepts.
        let keys_bytes = keys_len as u64 * 4;
        let state_bytes = state_len as u64 * 4;
        let out_bytes = count as u64 * 4;
        // The accumulator of `accumulate` is `dim * 2` floats, i.e. the same size
        // as the state vector; its compacted weight table is one (u32, f32) pair
        // per candidate.
        let acc_bytes = state_bytes;
        let table_bytes = count as u64 * 8;
        let cap = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if keys_bytes > cap {
            return Err(GpuError::Unsupported {
                detail: format!(
                    "the key buffer is {keys_bytes} B, above the {cap} B binding limit"
                ),
            });
        }
        if state_bytes > cap
            || out_bytes > limits.max_buffer_size
            || table_bytes > cap
            || acc_bytes > limits.max_buffer_size
        {
            return Err(GpuError::Unsupported {
                detail: format!(
                    "state ({state_bytes} B), output ({out_bytes} B), weight table ({table_bytes} B) \
                     or accumulator ({acc_bytes} B) exceeds the device limit {cap} B"
                ),
            });
        }

        // Pipeline. A broken shader comes back as an error instead of a panic.
        let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let plain_source = keys_source(false);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dzeta-keys module"),
            source: wgpu::ShaderSource::Wgsl(plain_source.as_str().into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dzeta-keys bgl"),
            entries: &[
                storage_entry(0),
                storage_entry(1),
                storage_entry_rw(2),
                uniform_entry(3),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dzeta-keys layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("dzeta-keys scan"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("scan_keys"),
            compilation_options: Default::default(),
            cache: None,
        });
        let precise_pipeline = if limits.max_compute_workgroup_storage_size
            >= PRECISE_REDUCTION_BYTES
        {
            let precise_source = keys_source(true);
            let precise_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("dzeta-keys module precise"),
                source: wgpu::ShaderSource::Wgsl(precise_source.as_str().into()),
            });
            Some(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("dzeta-keys scan precise"),
                layout: Some(&pipeline_layout),
                module: &precise_module,
                entry_point: Some("scan_keys"),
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

        let keys = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-keys keys"),
            size: keys_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-keys state"),
            size: state_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-keys out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-keys readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // ---- accumulate: pipeline, weight table, accumulator, readback ----
        let acc_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let acc_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dzeta-keys accum module"),
            source: wgpu::ShaderSource::Wgsl(ACCUM_WGSL.into()),
        });
        let acc_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dzeta-keys accum bgl"),
            entries: &[
                storage_entry(0),
                storage_entry(1),
                storage_entry_rw(2),
                uniform_entry(3),
            ],
        });
        let acc_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("dzeta-keys accum layout"),
                bind_group_layouts: &[Some(&acc_bgl)],
                immediate_size: 0,
            });
        let acc_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("dzeta-keys accumulate"),
            layout: Some(&acc_pipeline_layout),
            module: &acc_module,
            entry_point: Some("accumulate_keys"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(err) = pollster::block_on(acc_scope.pop()) {
            return Err(GpuError::Device {
                stage: "accumulate pipeline creation",
                detail: err.to_string(),
            });
        }

        let table = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-keys table"),
            size: table_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let acc_out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-keys acc out"),
            size: acc_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let acc_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dzeta-keys acc readback"),
            size: acc_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Workgroups tile `dim`: one complex element per thread, `grid` fixed per
        // chunk. Only `active` changes between calls.
        let acc_per_chunk = MAX_GRID as usize * ACC_WORKGROUP as usize;
        let acc_chunk_count = dim.div_ceil(acc_per_chunk);
        let mut acc_chunks = Vec::with_capacity(acc_chunk_count);
        for i in 0..acc_chunk_count {
            let start = i * acc_per_chunk;
            let in_chunk = (dim - start).min(acc_per_chunk);
            let grid = in_chunk.div_ceil(ACC_WORKGROUP as usize) as u32;
            let params = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dzeta-keys accum params"),
                size: std::mem::size_of::<AccParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(
                &params,
                0,
                bytemuck::bytes_of(&AccParams {
                    dim: dim as u32,
                    // Rewritten by every `accumulate`; zero until then.
                    active: 0,
                    grid,
                    grid_offset: start as u32,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                    pad3: 0,
                }),
            );
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dzeta-keys accum bg"),
                layout: &acc_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: keys.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: table.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: acc_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: params.as_entire_binding(),
                    },
                ],
            });
            acc_chunks.push(AccChunk {
                params,
                bind_group,
                grid,
            });
        }

        // One bind group per dispatch chunk: the grid never changes for a given
        // batch, so the uniform is written once here.
        let per_chunk = candidates_per_dispatch();
        let chunk_count = count.div_ceil(per_chunk);
        let mut chunks = Vec::with_capacity(chunk_count);
        for i in 0..chunk_count {
            let start = i * per_chunk;
            let in_chunk = (count - start).min(per_chunk);
            let grid = in_chunk.div_ceil(CANDIDATES_PER_WORKGROUP as usize) as u32;
            let params = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dzeta-keys params"),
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
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                    pad3: 0,
                }),
            );
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dzeta-keys bg"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: keys.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: state.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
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
            keys_len,
            state_len,
            keys,
            state,
            out,
            out_bytes,
            staging,
            chunks,
            pipeline,
            precise_pipeline,
            want_precise: false,
            table,
            table_scratch: vec![0u32; count * 2],
            acc_out,
            acc_bytes,
            acc_staging,
            acc_chunks,
            acc_pipeline,
        })
    }

    /// Uploads the key set, `count * dim * 2` interleaved floats. Called once per
    /// model; the length is validated, never assumed.
    ///
    /// Until this runs the key buffer is zero, and every `sim` comes back zero.
    pub fn upload(&mut self, keys: &[f32]) -> Result<(), GpuError> {
        expect_len("keys", keys.len(), self.keys_len)?;
        self.queue
            .write_buffer(&self.keys, 0, bytemuck::cast_slice(keys));
        Ok(())
    }

    /// Scans every oscillator against one state vector, `dim * 2` interleaved
    /// floats, and returns `count` similarities.
    ///
    /// Allocates only the result vector: the key buffer stays resident, the state
    /// buffer is rewritten in place, and the readback goes through one reused
    /// staging buffer.
    pub fn run(&mut self, state: &[f32]) -> Result<Vec<f32>, GpuError> {
        expect_len("state", state.len(), self.state_len)?;
        self.queue
            .write_buffer(&self.state, 0, bytemuck::cast_slice(state));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dzeta-keys run"),
            });
        let pipeline = self.active_scan_pipeline()?;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dzeta-keys scan"),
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

        // No `poll` before `map_async`: the map request is sequenced after the
        // submission, so the single wait below is enough. Each extra poll is a
        // full driver round trip, and on this driver it costs ~0.2 ms, which is
        // half the kernel's own time for a 70.5 MB pass.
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

        let sim: Vec<f32> = {
            let view = match slice.get_mapped_range() {
                Ok(view) => view,
                Err(e) => {
                    self.staging.unmap();
                    return Err(GpuError::Readback {
                        detail: format!("get_mapped_range: {e}"),
                    });
                }
            };
            let floats: &[f32] = bytemuck::cast_slice(&view);
            floats.to_vec()
        };
        self.staging.unmap();

        if sim.len() != self.count {
            return Err(GpuError::Readback {
                detail: format!("mapped {} f32, expected {}", sim.len(), self.count),
            });
        }
        Ok(sim)
    }

    /// Accumulates `weight[i] * keys[i][j]` over all candidates, for every complex
    /// element `j`, and returns `dim * 2` interleaved floats.
    ///
    /// Zero weights are dropped on the host before the dispatch: the compacted
    /// `(index, weight)` table is rebuilt here, so a zero entry is never read from
    /// the key buffer and a sparse weight vector costs proportionally fewer bytes.
    /// Host-side compaction is the cheaper of the two options for every shape this
    /// crate can hold: the scan is `count` comparisons and the upload is 8 B per
    /// active candidate (34 KB at 4305), both negligible next to the ~0.25 ms
    /// submit/poll/map round trip a call already pays, while reading the zeros on
    /// the device would cost a whole 16 KB key row per zero weight.
    ///
    /// An all-zero weight vector returns zeros without touching the GPU.
    ///
    /// Allocates only the result vector; the key buffer and the output buffers are
    /// reused across calls.
    pub fn accumulate(&mut self, weights: &[f32]) -> Result<Vec<f32>, GpuError> {
        expect_len("weights", weights.len(), self.count)?;

        // Compact: (candidate index, weight bits) per non-zero weight.
        let mut active = 0usize;
        for (i, w) in weights.iter().enumerate() {
            // `-0.0 == 0.0`, so a negative zero is dropped as well: adding it
            // cannot change a sum.
            if *w == 0.0 {
                continue;
            }
            self.table_scratch[2 * active] = i as u32;
            self.table_scratch[2 * active + 1] = w.to_bits();
            active += 1;
        }

        if active == 0 {
            return Ok(vec![0.0; self.dim * 2]);
        }

        self.queue.write_buffer(
            &self.table,
            0,
            bytemuck::cast_slice(&self.table_scratch[..2 * active]),
        );
        let active_u32 = active as u32;
        for chunk in &self.acc_chunks {
            self.queue.write_buffer(
                &chunk.params,
                ACC_ACTIVE_OFFSET,
                &active_u32.to_le_bytes(),
            );
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dzeta-keys accumulate"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dzeta-keys accumulate"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.acc_pipeline);
            for chunk in &self.acc_chunks {
                pass.set_bind_group(0, &chunk.bind_group, &[]);
                pass.dispatch_workgroups(chunk.grid, 1, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&self.acc_out, 0, &self.acc_staging, 0, self.acc_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = self.acc_staging.slice(..);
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

        let out: Vec<f32> = {
            let view = match slice.get_mapped_range() {
                Ok(view) => view,
                Err(e) => {
                    self.acc_staging.unmap();
                    return Err(GpuError::Readback {
                        detail: format!("get_mapped_range: {e}"),
                    });
                }
            };
            let floats: &[f32] = bytemuck::cast_slice(&view);
            floats.to_vec()
        };
        self.acc_staging.unmap();

        if out.len() != self.dim * 2 {
            return Err(GpuError::Readback {
                detail: format!("mapped {} f32, expected {}", out.len(), self.dim * 2),
            });
        }
        Ok(out)
    }

    /// Switches the scan's accumulator to compensated (Neumaier) summation.
    ///
    /// The flag selects a pipeline; the key buffer, the state buffer and the
    /// bind groups are shared, so it can be toggled between calls. The scan's
    /// output is `max(0, Re(sum conj(keys[c]) * state))`, so a plain f32 sum
    /// (~5e-6 relative on dim 2048) can both move a similarity across the clamp
    /// and reorder the oscillators the sampler picks; this mode keeps it to
    /// ~6e-8, i.e. one rounding.
    ///
    /// [`GpuKeys::accumulate`] is not affected: it is a different kernel, it
    /// reduces over candidates rather than dimensions, and its error is
    /// dominated by the f32 weight vector it is given.
    ///
    /// On an adapter whose workgroup storage cannot hold the wider reduction the
    /// compensated pipeline is not built; the flag then stays off,
    /// [`GpuKeys::precise`] reports `false`, and [`GpuKeys::run`] returns
    /// [`GpuError::Unsupported`] instead of silently scanning in f32.
    pub fn set_precise(&mut self, precise: bool) {
        self.want_precise = precise;
    }

    /// Whether [`GpuKeys::run`] currently dispatches the compensated scan.
    pub fn precise(&self) -> bool {
        self.want_precise && self.precise_pipeline.is_some()
    }

    /// The scan pipeline `run` must dispatch for the current mode.
    fn active_scan_pipeline(&self) -> Result<&wgpu::ComputePipeline, GpuError> {
        if !self.want_precise {
            return Ok(&self.pipeline);
        }
        self.precise_pipeline
            .as_ref()
            .ok_or_else(|| GpuError::Unsupported {
                detail: format!(
                    "compensated scan needs {PRECISE_REDUCTION_BYTES} B of workgroup storage, \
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

    /// Oscillators in this batch.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Complex elements per key and per state vector.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Dispatches a `run` needs; above 1 means the grid was split.
    pub fn dispatch_count(&self) -> usize {
        self.chunks.len()
    }

    /// Dispatches an `accumulate` needs; above 1 means the dim axis was split.
    pub fn accumulate_dispatch_count(&self) -> usize {
        self.acc_chunks.len()
    }

    /// Bytes the key buffer streams per `run`, for throughput accounting.
    pub fn key_bytes(&self) -> u64 {
        self.keys_len as u64 * 4
    }
}
