use crate::sparse::{
    MappedMatrix, MappedQ4Matrix, MappedQ8Matrix, SchurRunReport, SparseExpert, SparseModel,
};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
    PinnedHostSlice, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

struct SvdGpuWeights {
    u1: CudaSlice<f32>,
    v1: CudaSlice<f32>,
    u2: CudaSlice<f32>,
    v2: CudaSlice<f32>,
    u3: Option<CudaSlice<f32>>,
    v3: Option<CudaSlice<f32>>,
}

enum GpuWeightPayload {
    F32 {
        w1: CudaSlice<f32>,
        w2: CudaSlice<f32>,
        w3: Option<CudaSlice<f32>>,
    },
    Q8 {
        w1: CudaSlice<u8>,
        w2: CudaSlice<u8>,
        w3: Option<CudaSlice<u8>>,
    },
    Q4 {
        w1: CudaSlice<u8>,
        w2: CudaSlice<u8>,
        w3: Option<CudaSlice<u8>>,
    },
    Svd(Box<SvdGpuWeights>),
}

impl GpuWeightPayload {
    fn byte_size(&self) -> usize {
        match self {
            Self::F32 { w1, w2, w3 } => {
                (w1.len() + w2.len() + w3.as_ref().map_or(0, |w| w.len())) * 4
            }
            Self::Q8 { w1, w2, w3 } | Self::Q4 { w1, w2, w3 } => {
                w1.len() + w2.len() + w3.as_ref().map_or(0, |w| w.len())
            }
            Self::Svd(svd) => {
                (svd.u1.len()
                    + svd.v1.len()
                    + svd.u2.len()
                    + svd.v2.len()
                    + svd.u3.as_ref().map_or(0, |w| w.len())
                    + svd.v3.as_ref().map_or(0, |w| w.len()))
                    * 4
            }
        }
    }
}

pub struct FusedSwigluIq2Args<'a> {
    pub w2_weights: &'a CudaSlice<u8>,
    pub gate: &'a CudaSlice<f32>,
    pub up: &'a CudaSlice<f32>,
    pub codebook: &'a CudaSlice<f32>,
    pub rows: usize,
    pub cols: usize,
    pub canary: Option<&'a mut CudaSlice<f32>>,
}

pub struct FusedSwigluOlmoeArgs<'a> {
    pub w1_weights: &'a CudaSlice<u8>,
    pub w3_weights: &'a CudaSlice<u8>,
    pub w2_weights: &'a CudaSlice<u8>,
    pub input: &'a CudaSlice<f32>,
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub w2_is_q6k: bool,
}

struct GpuExpert {
    payload: GpuWeightPayload,
}

#[derive(Clone, Debug, Serialize)]
pub struct HybridResult {
    pub output: Vec<f32>,
    pub gpu_experts: Vec<usize>,
    pub cpu_experts: Vec<usize>,
    pub prefetched_experts: Vec<usize>,
    pub vram_weight_bytes: usize,
    pub elapsed_us: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TierHitStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub ssd_misses: u64,
    pub bytes_streamed: u64,
}

pub struct CudaSparseExecutor {
    context: Arc<CudaContext>,
    compute: Arc<CudaStream>,
    transfer: Arc<CudaStream>,
    module: Arc<CudaModule>,
    attention: CudaSlice<f32>,
    base_w1: Option<CudaSlice<f32>>,
    base_w2: Option<CudaSlice<f32>>,
    base_w3: Option<CudaSlice<f32>>,
    schur_compass_gpu: Option<CudaSlice<f32>>,
    cpu_contrib_staging: Option<PinnedHostSlice<f32>>,
    cache: HashMap<usize, GpuExpert>,
    lru: VecDeque<usize>,
    max_resident: usize,
    pub tier_stats: TierHitStats,
}

impl CudaSparseExecutor {
    pub fn new(model: &SparseModel, max_resident: usize) -> Result<Self, String> {
        if max_resident == 0 {
            return Err("VRAM cache capacity must be positive".into());
        }
        let context = CudaContext::new(0).map_err(|e| e.to_string())?;
        let compute = context.new_stream().map_err(|e| e.to_string())?;
        let transfer = context.new_stream().map_err(|e| e.to_string())?;
        let module = context
            .load_module(Ptx::from_src(include_str!("kernels.ptx")))
            .map_err(|e| e.to_string())?;
        let attention = transfer
            .clone_htod(&model.attention.values())
            .map_err(|e| e.to_string())?;

        // Concept 2: Shared-Base matrices are permanently pinned in GPU VRAM
        let base_w1 = if let Some(m) = &model.base_w1 {
            Some(transfer.clone_htod(&m.values()).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let base_w2 = if let Some(m) = &model.base_w2 {
            Some(transfer.clone_htod(&m.values()).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let base_w3 = if let Some(m) = &model.base_w3 {
            Some(transfer.clone_htod(&m.values()).map_err(|e| e.to_string())?)
        } else {
            None
        };

        // Persistent GPU Emotional Compass upload (Step 2)
        let schur_compass_gpu = if let Some(compass) = &model.schur_compass {
            Some(transfer.clone_htod(compass).map_err(|e| e.to_string())?)
        } else {
            None
        };

        let cpu_contrib_staging = if model.manifest.dim > 0 {
            Some(
                unsafe { context.alloc_pinned::<f32>(model.manifest.dim) }
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };

        Ok(Self {
            context,
            compute,
            transfer,
            module,
            attention,
            base_w1,
            base_w2,
            base_w3,
            schur_compass_gpu,
            cpu_contrib_staging,
            cache: HashMap::new(),
            lru: VecDeque::new(),
            max_resident,
            tier_stats: TierHitStats::default(),
        })
    }

    fn pinned_copy_slice<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits + Copy>(
        &self,
        data: &[T],
    ) -> Result<CudaSlice<T>, String> {
        if data.is_empty() {
            return Err("cannot transfer empty weight slice to device".into());
        }
        let mut pinned =
            unsafe { self.context.alloc_pinned::<T>(data.len()) }.map_err(|e| e.to_string())?;
        pinned
            .as_mut_slice()
            .map_err(|e| e.to_string())?
            .copy_from_slice(data);
        let device = self
            .transfer
            .clone_htod(&pinned)
            .map_err(|e| e.to_string())?;
        self.transfer.synchronize().map_err(|e| e.to_string())?;
        Ok(device)
    }

    fn pinned_copy_f32(&self, matrix: &MappedMatrix) -> Result<CudaSlice<f32>, String> {
        let values = matrix.values();
        self.pinned_copy_slice(&values)
    }

    fn pinned_copy_u8(&self, matrix: &MappedQ8Matrix) -> Result<CudaSlice<u8>, String> {
        self.pinned_copy_slice(matrix.raw_bytes())
    }

    fn pinned_copy_u8_q4(&self, matrix: &MappedQ4Matrix) -> Result<CudaSlice<u8>, String> {
        self.pinned_copy_slice(matrix.raw_bytes())
    }

    pub fn prefetch(&mut self, expert: &SparseExpert) -> Result<bool, String> {
        if self.cache.contains_key(&expert.id) {
            self.tier_stats.vram_hits += 1;
            return Ok(false);
        }
        self.tier_stats.ssd_misses += 1;
        if self.cache.len() >= self.max_resident {
            if let Some(evicted) = self.lru.pop_front() {
                self.cache.remove(&evicted);
            }
        }

        let payload = if let (Some(u1), Some(v1), Some(u2), Some(v2)) =
            (&expert.u1, &expert.v1, &expert.u2, &expert.v2)
        {
            let du1 = self.pinned_copy_f32(u1)?;
            let dv1 = self.pinned_copy_f32(v1)?;
            let du2 = self.pinned_copy_f32(u2)?;
            let dv2 = self.pinned_copy_f32(v2)?;
            let (du3, dv3) = if let (Some(u3), Some(v3)) = (&expert.u3, &expert.v3) {
                (
                    Some(self.pinned_copy_f32(u3)?),
                    Some(self.pinned_copy_f32(v3)?),
                )
            } else {
                (None, None)
            };
            GpuWeightPayload::Svd(Box::new(SvdGpuWeights {
                u1: du1,
                v1: dv1,
                u2: du2,
                v2: dv2,
                u3: du3,
                v3: dv3,
            }))
        } else if let (Some(q1), Some(q2)) = (&expert.q4_w1, &expert.q4_w2) {
            let w1 = self.pinned_copy_u8_q4(q1)?;
            let w2 = self.pinned_copy_u8_q4(q2)?;
            let w3 = expert
                .q4_w3
                .as_ref()
                .map(|m| self.pinned_copy_u8_q4(m))
                .transpose()?;
            GpuWeightPayload::Q4 { w1, w2, w3 }
        } else if let (Some(q1), Some(q2)) = (&expert.q8_w1, &expert.q8_w2) {
            let w1 = self.pinned_copy_u8(q1)?;
            let w2 = self.pinned_copy_u8(q2)?;
            let w3 = expert
                .q8_w3
                .as_ref()
                .map(|m| self.pinned_copy_u8(m))
                .transpose()?;
            GpuWeightPayload::Q8 { w1, w2, w3 }
        } else if let (Some(f1), Some(f2)) = (&expert.w1, &expert.w2) {
            let w1 = self.pinned_copy_f32(f1)?;
            let w2 = self.pinned_copy_f32(f2)?;
            let w3 = expert
                .w3
                .as_ref()
                .map(|m| self.pinned_copy_f32(m))
                .transpose()?;
            GpuWeightPayload::F32 { w1, w2, w3 }
        } else {
            return Err("expert has no recognized weight format".into());
        };

        let streamed_bytes = payload.byte_size();
        self.tier_stats.bytes_streamed += streamed_bytes as u64;

        self.cache.insert(expert.id, GpuExpert { payload });
        self.lru.push_back(expert.id);
        Ok(true)
    }

    /// Concept 3: Residual-Lookahead Speculative Gate Prefetching.
    /// Multiplies next_layer_gate * current_hidden on the CPU while the GPU Compute Stream
    /// is busy, predicts top-k cold experts for upcoming layers, and asynchronously
    /// launches H2D transfers onto the Transfer Stream.
    pub fn speculative_prefetch_next_layer(
        &mut self,
        current_hidden: &[f32],
        next_layer_gate: &MappedMatrix,
        next_layer_experts: &[SparseExpert],
        top_k: usize,
    ) -> Result<Vec<usize>, String> {
        let scores = next_layer_gate.mul(current_hidden)?;
        let mut ranked: Vec<_> = scores.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut prefetched = Vec::new();
        for &(id, _) in ranked.iter().take(top_k) {
            if !self.cache.contains_key(&id) {
                if let Some(expert) = next_layer_experts.iter().find(|e| e.id == id) {
                    if self.prefetch(expert)? {
                        prefetched.push(id);
                    }
                }
            }
        }
        Ok(prefetched)
    }

    fn matvec_function(&self) -> Result<CudaFunction, String> {
        self.module
            .load_function("matvec")
            .map_err(|e| e.to_string())
    }

    fn matvec_q8_function(&self) -> Result<CudaFunction, String> {
        self.module
            .load_function("matvec_q8_0")
            .map_err(|e| e.to_string())
    }

    fn add_function(&self) -> Result<CudaFunction, String> {
        self.module
            .load_function("weighted_add")
            .map_err(|e| e.to_string())
    }

    fn swiglu(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        count: usize,
    ) -> Result<CudaSlice<f32>, String> {
        let mut out = self
            .compute
            .alloc_zeros::<f32>(count)
            .map_err(|e| e.to_string())?;
        let count = count as u32;
        let function = self
            .module
            .load_function("swiglu")
            .map_err(|e| e.to_string())?;
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(&mut out)
                .arg(gate)
                .arg(up)
                .arg(&count)
                .launch(LaunchConfig::for_num_elems(count))
        }
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn matvec(
        &self,
        weights: &CudaSlice<f32>,
        input: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
        relu: bool,
    ) -> Result<CudaSlice<f32>, String> {
        let mut out = self
            .compute
            .alloc_zeros::<f32>(rows)
            .map_err(|e| e.to_string())?;
        let rows = rows as u32;
        let cols = cols as u32;
        let relu = u32::from(relu);
        let function = self.matvec_function()?;
        let config = LaunchConfig::for_num_elems(rows);
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(&mut out)
                .arg(weights)
                .arg(input)
                .arg(&rows)
                .arg(&cols)
                .arg(&relu)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn matvec_q8(
        &self,
        weights: &CudaSlice<u8>,
        input: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
        relu: bool,
    ) -> Result<CudaSlice<f32>, String> {
        let mut out = self
            .compute
            .alloc_zeros::<f32>(rows)
            .map_err(|e| e.to_string())?;
        let rows = rows as u32;
        let cols = cols as u32;
        let relu = u32::from(relu);
        let function = self.matvec_q8_function()?;
        let config = LaunchConfig::for_num_elems(rows);
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(&mut out)
                .arg(weights)
                .arg(input)
                .arg(&rows)
                .arg(&cols)
                .arg(&relu)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn matvec_q4_function(&self) -> Result<CudaFunction, String> {
        self.module
            .load_function("matvec_q4_0")
            .map_err(|e| e.to_string())
    }

    pub fn matvec_q4(
        &self,
        weights: &CudaSlice<u8>,
        input: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
        relu: bool,
        canary: Option<&mut CudaSlice<f32>>,
    ) -> Result<CudaSlice<f32>, String> {
        let mut out = self
            .compute
            .alloc_zeros::<f32>(rows)
            .map_err(|e| e.to_string())?;
        let rows = rows as u32;
        let cols = cols as u32;
        let relu = u32::from(relu);
        let canary_ptr: u64 = if let Some(c) = canary {
            c.device_ptr(&self.compute).0
        } else {
            0u64
        };
        let function = self.matvec_q4_function()?;
        let config = LaunchConfig::for_num_elems(rows);
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(&mut out)
                .arg(weights)
                .arg(input)
                .arg(&rows)
                .arg(&cols)
                .arg(&relu)
                .arg(&canary_ptr)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn matvec_q4_indirect_function(&self) -> Result<CudaFunction, String> {
        self.module
            .load_function("matvec_q4_indirect")
            .map_err(|e| e.to_string())
    }

    pub fn matvec_q4_indirect(
        &self,
        desc_ptr: u64,
        rows: usize,
    ) -> Result<(), String> {
        let function = self.matvec_q4_indirect_function()?;
        let config = LaunchConfig::for_num_elems(rows as u32);
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(&desc_ptr)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn matvec_q4_k_ggml(
        &self,
        weights: &CudaSlice<u8>,
        input: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, String> {
        let mut out = self
            .compute
            .alloc_zeros::<f32>(rows)
            .map_err(|e| e.to_string())?;
        let rows_u32 = rows as u32;
        let cols_u32 = cols as u32;
        let function = self
            .module
            .load_function("matvec_q4_k_ggml")
            .map_err(|e| e.to_string())?;
        let config = LaunchConfig::for_num_elems(rows_u32);
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(&mut out)
                .arg(weights)
                .arg(input)
                .arg(&rows_u32)
                .arg(&cols_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    pub fn matvec_q6_k_ggml(
        &self,
        weights: &CudaSlice<u8>,
        input: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, String> {
        let mut out = self
            .compute
            .alloc_zeros::<f32>(rows)
            .map_err(|e| e.to_string())?;
        let rows_u32 = rows as u32;
        let cols_u32 = cols as u32;
        let function = self
            .module
            .load_function("matvec_q6_k_ggml")
            .map_err(|e| e.to_string())?;
        let config = LaunchConfig::for_num_elems(rows_u32);
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(&mut out)
                .arg(weights)
                .arg(input)
                .arg(&rows_u32)
                .arg(&cols_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    pub fn fused_swiglu_olmoe_q4k_q6k(
        &self,
        args: FusedSwigluOlmoeArgs<'_>,
    ) -> Result<CudaSlice<f32>, String> {
        let mut out = self
            .compute
            .alloc_zeros::<f32>(args.hidden_dim)
            .map_err(|e| e.to_string())?;
        let mut inter_buf = self
            .compute
            .alloc_zeros::<f32>(args.inter_dim)
            .map_err(|e| e.to_string())?;
        let hidden_u32 = args.hidden_dim as u32;
        let inter_u32 = args.inter_dim as u32;
        let w2_flag_u32: u32 = u32::from(args.w2_is_q6k);
        let function = self
            .module
            .load_function("fused_swiglu_olmoe_q4k_q6k")
            .map_err(|e| e.to_string())?;
        let config = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(&mut out)
                .arg(args.w1_weights)
                .arg(args.w3_weights)
                .arg(args.w2_weights)
                .arg(args.input)
                .arg(&mut inter_buf)
                .arg(&hidden_u32)
                .arg(&inter_u32)
                .arg(&w2_flag_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn fused_swiglu_matvec_q4_function(&self) -> Result<CudaFunction, String> {
        self.module
            .load_function("fused_swiglu_matvec_q4")
            .map_err(|e| e.to_string())
    }

    pub fn fused_swiglu_matvec_q4(
        &self,
        w2_weights: &CudaSlice<u8>,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
        canary: Option<&mut CudaSlice<f32>>,
    ) -> Result<CudaSlice<f32>, String> {
        let mut out = self
            .compute
            .alloc_zeros::<f32>(rows)
            .map_err(|e| e.to_string())?;
        let rows_u32 = rows as u32;
        let cols_u32 = cols as u32;
        let canary_ptr: u64 = if let Some(c) = canary {
            c.device_ptr(&self.compute).0
        } else {
            0u64
        };
        let function = self.fused_swiglu_matvec_q4_function()?;
        let config = LaunchConfig::for_num_elems(rows_u32);
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(&mut out)
                .arg(w2_weights)
                .arg(gate)
                .arg(up)
                .arg(&rows_u32)
                .arg(&cols_u32)
                .arg(&canary_ptr)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn fused_swiglu_matvec_iq2_tefq_function(&self) -> Result<CudaFunction, String> {
        self.module
            .load_function("fused_swiglu_matvec_iq2_tefq")
            .map_err(|e| e.to_string())
    }

    pub fn fused_swiglu_matvec_iq2_tefq(
        &self,
        args: FusedSwigluIq2Args<'_>,
    ) -> Result<CudaSlice<f32>, String> {
        let mut out = self
            .compute
            .alloc_zeros::<f32>(args.rows)
            .map_err(|e| e.to_string())?;
        let rows_u32 = args.rows as u32;
        let cols_u32 = args.cols as u32;
        let canary_ptr: u64 = if let Some(c) = args.canary {
            c.device_ptr(&self.compute).0
        } else {
            0u64
        };
        let function = self.fused_swiglu_matvec_iq2_tefq_function()?;
        let config = LaunchConfig::for_num_elems(rows_u32);
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(&mut out)
                .arg(args.w2_weights)
                .arg(args.gate)
                .arg(args.up)
                .arg(&rows_u32)
                .arg(&cols_u32)
                .arg(&canary_ptr)
                .arg(args.codebook)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn weighted_add(
        &self,
        output: &mut CudaSlice<f32>,
        input: &CudaSlice<f32>,
        weight: f32,
        count: usize,
    ) -> Result<(), String> {
        let count = count as u32;
        let function = self.add_function()?;
        let config = LaunchConfig::for_num_elems(count);
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(output)
                .arg(input)
                .arg(&weight)
                .arg(&count)
                .launch(config)
        }
        .map(|_| ())
        .map_err(|e| e.to_string())
    }

    pub fn is_resident(&self, expert_id: usize) -> bool {
        self.cache.contains_key(&expert_id)
    }

    pub fn resident_expert_ids(&self) -> Vec<usize> {
        self.cache.keys().copied().collect()
    }

    pub fn vram_weight_bytes(&self) -> usize {
        let base_bytes = self
            .base_w1
            .as_ref()
            .map_or(0, |w| w.len() * 4)
            + self
                .base_w2
                .as_ref()
                .map_or(0, |w| w.len() * 4)
            + self
                .base_w3
                .as_ref()
                .map_or(0, |w| w.len() * 4);

        self.attention.len() * 4
            + base_bytes
            + self.cache.values().map(|e| e.payload.byte_size()).sum::<usize>()
    }

    pub fn forward_hybrid(
        &mut self,
        model: &SparseModel,
        input: &[f32],
        selected: &[(usize, f32)],
    ) -> Result<HybridResult, String> {
        let started = Instant::now();
        if input.len() != model.manifest.dim || selected.is_empty() {
            return Err("invalid sparse input or empty selection".into());
        }
        if selected.iter().any(|(_, w)| !w.is_finite()) {
            return Err("non-finite gate weight".into());
        }

        let first = model
            .experts
            .iter()
            .find(|e| e.id == selected[0].0)
            .ok_or("unknown expert id")?;
        let mut prefetched = Vec::new();
        if self.prefetch(first)? {
            prefetched.push(first.id);
        }

        self.transfer.synchronize().map_err(|e| e.to_string())?;
        let input_gpu = self.compute.clone_htod(input).map_err(|e| e.to_string())?;
        let activation_gpu = self.matvec(
            &self.attention,
            &input_gpu,
            model.manifest.dim,
            model.manifest.dim,
            false,
        )?;

        let mut merged = self
            .compute
            .alloc_zeros::<f32>(model.manifest.dim)
            .map_err(|e| e.to_string())?;
        let mut gpu_experts = Vec::new();
        let mut cpu_experts = Vec::new();
        let mut cpu_contributions = Vec::new();
        let mut cpu_activation = None;

        for &(id, weight) in selected {
            let expert = model
                .experts
                .iter()
                .find(|e| e.id == id)
                .ok_or("unknown expert id")?;

            if let Some(cached) = self.cache.get(&id) {
                match &cached.payload {
                    GpuWeightPayload::F32 { w1, w2, w3, .. } => {
                        let gate = self.matvec(
                            w1,
                            &activation_gpu,
                            model.manifest.hidden,
                            model.manifest.dim,
                            w3.is_none(),
                        )?;
                        let hidden = if let Some(w3) = w3 {
                            let up = self.matvec(
                                w3,
                                &activation_gpu,
                                model.manifest.hidden,
                                model.manifest.dim,
                                false,
                            )?;
                            self.swiglu(&gate, &up, model.manifest.hidden)?
                        } else {
                            gate
                        };
                        let output = self.matvec(
                            w2,
                            &hidden,
                            model.manifest.dim,
                            model.manifest.hidden,
                            false,
                        )?;
                        self.weighted_add(&mut merged, &output, weight, model.manifest.dim)?;
                        gpu_experts.push(id);
                    }
                    GpuWeightPayload::Q4 { w1, w2, w3, .. } => {
                        let gate = self.matvec_q4(
                            w1,
                            &activation_gpu,
                            model.manifest.hidden,
                            model.manifest.dim,
                            w3.is_none(),
                            None,
                        )?;
                        let hidden = if let Some(w3) = w3 {
                            let up = self.matvec_q4(
                                w3,
                                &activation_gpu,
                                model.manifest.hidden,
                                model.manifest.dim,
                                false,
                                None,
                            )?;
                            self.swiglu(&gate, &up, model.manifest.hidden)?
                        } else {
                            gate
                        };
                        let output = self.matvec_q4(
                            w2,
                            &hidden,
                            model.manifest.dim,
                            model.manifest.hidden,
                            false,
                            None,
                        )?;
                        self.weighted_add(&mut merged, &output, weight, model.manifest.dim)?;
                        gpu_experts.push(id);
                    }
                    GpuWeightPayload::Q8 { w1, w2, w3, .. } => {
                        let gate = self.matvec_q8(
                            w1,
                            &activation_gpu,
                            model.manifest.hidden,
                            model.manifest.dim,
                            w3.is_none(),
                        )?;
                        let hidden = if let Some(w3) = w3 {
                            let up = self.matvec_q8(
                                w3,
                                &activation_gpu,
                                model.manifest.hidden,
                                model.manifest.dim,
                                false,
                            )?;
                            self.swiglu(&gate, &up, model.manifest.hidden)?
                        } else {
                            gate
                        };
                        let output = self.matvec_q8(
                            w2,
                            &hidden,
                            model.manifest.dim,
                            model.manifest.hidden,
                            false,
                        )?;
                        self.weighted_add(&mut merged, &output, weight, model.manifest.dim)?;
                        gpu_experts.push(id);
                    }
                    GpuWeightPayload::Svd(svd) => {
                        let base_w1 = self.base_w1.as_ref().ok_or("missing gpu base_w1")?;
                        let base_w2 = self.base_w2.as_ref().ok_or("missing gpu base_w2")?;
                        let svd_rank = model.manifest.svd_rank.unwrap_or(16);

                        let mut gate = self.matvec(
                            base_w1,
                            &activation_gpu,
                            model.manifest.hidden,
                            model.manifest.dim,
                            false,
                        )?;
                        let v1_x = self.matvec(
                            &svd.v1,
                            &activation_gpu,
                            svd_rank,
                            model.manifest.dim,
                            false,
                        )?;
                        let u1_v1_x = self.matvec(
                            &svd.u1,
                            &v1_x,
                            model.manifest.hidden,
                            svd_rank,
                            false,
                        )?;
                        self.weighted_add(&mut gate, &u1_v1_x, 1.0, model.manifest.hidden)?;

                        let hidden = if let (Some(u3), Some(v3), Some(base_w3)) =
                            (&svd.u3, &svd.v3, &self.base_w3)
                        {
                            let mut up = self.matvec(
                                base_w3,
                                &activation_gpu,
                                model.manifest.hidden,
                                model.manifest.dim,
                               false,
                            )?;
                            let v3_x = self.matvec(
                                v3,
                                &activation_gpu,
                                svd_rank,
                                model.manifest.dim,
                                false,
                            )?;
                            let u3_v3_x = self.matvec(
                                u3,
                                &v3_x,
                                model.manifest.hidden,
                                svd_rank,
                                false,
                            )?;
                            self.weighted_add(&mut up, &u3_v3_x, 1.0, model.manifest.hidden)?;
                            self.swiglu(&gate, &up, model.manifest.hidden)?
                        } else {
                            gate
                        };

                        let mut output = self.matvec(
                            base_w2,
                            &hidden,
                            model.manifest.dim,
                            model.manifest.hidden,
                            false,
                        )?;
                        let v2_h = self.matvec(
                            &svd.v2,
                            &hidden,
                            svd_rank,
                            model.manifest.hidden,
                            false,
                        )?;
                        let u2_v2_h = self.matvec(
                            &svd.u2,
                            &v2_h,
                            model.manifest.dim,
                            svd_rank,
                            false,
                        )?;
                        self.weighted_add(&mut output, &u2_v2_h, 1.0, model.manifest.dim)?;
                        self.weighted_add(&mut merged, &output, weight, model.manifest.dim)?;
                        gpu_experts.push(id);
                    }
                }
            } else {
                let activation = match &cpu_activation {
                    Some(values) => values,
                    None => cpu_activation.insert(model.attention.mul(input)?),
                };
                let res = expert.cpu_forward_with_context(
                    activation,
                    model.sparsity_threshold,
                    model.base_w1.as_ref(),
                    model.base_w2.as_ref(),
                    model.base_w3.as_ref(),
                )?;
                cpu_contributions.push((res, weight));
                cpu_experts.push(id);
                if self.prefetch(expert)? {
                    prefetched.push(id);
                }
            }
        }

        for (values, weight) in cpu_contributions {
            let gpu_values = if let Some(staging) = self
                .cpu_contrib_staging
                .as_mut()
                .filter(|s| s.len() == values.len())
            {
                staging
                    .as_mut_slice()
                    .map_err(|e| e.to_string())?
                    .copy_from_slice(&values);
                let dev = self
                    .compute
                    .clone_htod(staging)
                    .map_err(|e| e.to_string())?;
                self.compute.synchronize().map_err(|e| e.to_string())?;
                dev
            } else {
                self.compute.clone_htod(&values).map_err(|e| e.to_string())?
            };
            self.weighted_add(&mut merged, &gpu_values, weight, model.manifest.dim)?;
        }

        let output = self
            .compute
            .clone_dtoh(&merged)
            .map_err(|e| e.to_string())?;

        Ok(HybridResult {
            output,
            gpu_experts,
            cpu_experts,
            prefetched_experts: prefetched,
            vram_weight_bytes: self.vram_weight_bytes(),
            elapsed_us: started.elapsed().as_micros() as u64,
        })
    }

    pub fn matblock_f32(
        &self,
        weights: &CudaSlice<f32>,
        input: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
        batch_size: usize,
        relu: bool,
    ) -> Result<CudaSlice<f32>, String> {
        let count = rows * batch_size;
        let mut out = self
            .compute
            .alloc_zeros::<f32>(count)
            .map_err(|e| e.to_string())?;
        let rows_u32 = rows as u32;
        let cols_u32 = cols as u32;
        let batch_u32 = batch_size as u32;
        let relu_u32 = u32::from(relu);
        let function = self
            .module
            .load_function("matblock_f32")
            .map_err(|e| e.to_string())?;
        let config = LaunchConfig::for_num_elems(count as u32);
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(&mut out)
                .arg(weights)
                .arg(input)
                .arg(&rows_u32)
                .arg(&cols_u32)
                .arg(&batch_u32)
                .arg(&relu_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    pub fn matblock_q8(
        &self,
        weights: &CudaSlice<u8>,
        input: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
        batch_size: usize,
        relu: bool,
    ) -> Result<CudaSlice<f32>, String> {
        let count = rows * batch_size;
        let mut out = self
            .compute
            .alloc_zeros::<f32>(count)
            .map_err(|e| e.to_string())?;
        let rows_u32 = rows as u32;
        let cols_u32 = cols as u32;
        let batch_u32 = batch_size as u32;
        let relu_u32 = u32::from(relu);
        let function = self
            .module
            .load_function("matblock_q8")
            .map_err(|e| e.to_string())?;
        let config = LaunchConfig::for_num_elems(count as u32);
        unsafe {
            self.compute
                .launch_builder(&function)
                .arg(&mut out)
                .arg(weights)
                .arg(input)
                .arg(&rows_u32)
                .arg(&cols_u32)
                .arg(&batch_u32)
                .arg(&relu_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    /// Evaluates Level k using the batched block kernel.
    /// If next_level_experts is provided, asynchronously prefetches upcoming fine micro-experts
    /// onto the Transfer Stream while Compute Stream is busy executing Level k!
    pub fn forward_ncm_level_hybrid(
        &mut self,
        model: &SparseModel,
        level_input: &[f32],
        seq_len: usize,
        is_coarse: bool,
        next_level_experts: Option<&[usize]>,
    ) -> Result<Vec<f32>, String> {
        if level_input.len() != seq_len * model.manifest.dim {
            return Err("NCM level input length does not match seq_len * dim".into());
        }

        // Asynchronously prefetch upcoming Level k+1 experts on the Transfer Stream
        if let Some(next_experts) = next_level_experts {
            for &id in next_experts {
                if !self.cache.contains_key(&id) {
                    if let Some(expert) = model.experts.iter().find(|e| e.id == id) {
                        let _ = self.prefetch(expert)?;
                    }
                }
            }
        }

        let input_gpu = self
            .compute
            .clone_htod(level_input)
            .map_err(|e| e.to_string())?;
        let act_gpu = self.matblock_f32(
            &self.attention,
            &input_gpu,
            model.manifest.dim,
            model.manifest.dim,
            seq_len,
            false,
        )?;

        let base_w1 = self.base_w1.as_ref().ok_or("ncm executor requires base_w1")?;
        let base_w2 = self.base_w2.as_ref().ok_or("ncm executor requires base_w2")?;

        let coarse_gate = self.matblock_f32(
            base_w1,
            &act_gpu,
            model.manifest.hidden,
            model.manifest.dim,
            seq_len,
            self.base_w3.is_none(),
        )?;

        let coarse_hidden = if let Some(base_w3) = &self.base_w3 {
            let up = self.matblock_f32(
                base_w3,
                &act_gpu,
                model.manifest.hidden,
                model.manifest.dim,
                seq_len,
                false,
            )?;
            self.swiglu(&coarse_gate, &up, seq_len * model.manifest.hidden)?
        } else {
            coarse_gate
        };

        let output_gpu = self.matblock_f32(
            base_w2,
            &coarse_hidden,
            model.manifest.dim,
            model.manifest.hidden,
            seq_len,
            false,
        )?;

        if is_coarse {
            return self
                .compute
                .clone_dtoh(&output_gpu)
                .map_err(|e| e.to_string());
        }

        self.transfer.synchronize().map_err(|e| e.to_string())?;
        let act_cpu = self.compute.clone_dtoh(&act_gpu).map_err(|e| e.to_string())?;
        let mut output_cpu = self
            .compute
            .clone_dtoh(&output_gpu)
            .map_err(|e| e.to_string())?;

        if let Some(gate) = &model.gate {
            for b in 0..seq_len {
                let act_b = &act_cpu[b * model.manifest.dim..(b + 1) * model.manifest.dim];
                let scores = gate.mul(act_b)?;
                let mut ranked: Vec<_> = scores.into_iter().enumerate().collect();
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                ranked.truncate(model.manifest.top_k);
                let max = ranked[0].1;
                let sum: f32 = ranked.iter().map(|(_, s)| (s - max).exp()).sum();

                for (id, score) in ranked {
                    let weight = (score - max).exp() / sum;
                    if let Some(expert) = model.experts.iter().find(|e| e.id == id) {
                        let res = expert.cpu_forward_with_context(
                            act_b,
                            model.sparsity_threshold,
                            None,
                            None,
                            None,
                        )?;
                        let out_b = &mut output_cpu
                            [b * model.manifest.dim..(b + 1) * model.manifest.dim];
                        for (o, r) in out_b.iter_mut().zip(res) {
                            *o += weight * r;
                        }
                    }
                }
            }
        }

        Ok(output_cpu)
    }

    /// Evaluates the Schur emotional probe on GPU with warp-per-expert butterfly reduction.
    pub fn evaluate_schur_probe(
        &mut self,
        model: &SparseModel,
        activation: &[f32],
    ) -> Result<Vec<f32>, String> {
        let compass_gpu = self
            .schur_compass_gpu
            .as_ref()
            .ok_or("model has no GPU schur compass uploaded")?;
        let num_experts = model.manifest.experts.len();
        let dim = model.manifest.dim;
        let p_pairs = model.manifest.num_compass_pairs.unwrap_or(1);

        let func = self
            .module
            .load_function("schur_emotional_probe")
            .map_err(|e| e.to_string())?;

        let mut psi_out_gpu = self
            .compute
            .alloc_zeros::<f32>(num_experts)
            .map_err(|e| e.to_string())?;
        let act_gpu = self
            .compute
            .clone_htod(activation)
            .map_err(|e| e.to_string())?;

        // 1 warp (32 threads) per expert
        let config = LaunchConfig {
            grid_dim: (num_experts as u32, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let dim_u32 = dim as u32;
        let p_u32 = p_pairs as u32;
        let num_exp_u32 = num_experts as u32;

        unsafe {
            self.compute
                .launch_builder(&func)
                .arg(&mut psi_out_gpu)
                .arg(compass_gpu)
                .arg(&act_gpu)
                .arg(&dim_u32)
                .arg(&p_u32)
                .arg(&num_exp_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;

        self.compute.synchronize().map_err(|e| e.to_string())?;

        let psi_scores = self.compute.clone_dtoh(&psi_out_gpu).map_err(|e| e.to_string())?;

        Ok(psi_scores)
    }

    /// Executes the Real-Schur Complex Emotional Compass probe and progressive
    /// block-diagonal builder on GPU/Hybrid pipeline.
    pub fn forward_schur_hybrid(
        &mut self,
        model: &SparseModel,
        input: &[f32],
        top_k: usize,
        tau_stop: f32,
    ) -> Result<SchurRunReport, String> {
        let activation = model.attention.mul(input)?;
        let gpu_psi = if self.schur_compass_gpu.is_some() {
            Some(self.evaluate_schur_probe(model, &activation)?)
        } else {
            None
        };

        model.look_around_and_route_with_activation(
            input,
            Some(&activation),
            gpu_psi.as_deref(),
            top_k,
            tau_stop,
        )
    }
}

/// Standalone CUDA compute/transfer runtime for native `OLMoE-1B-7B` `Q4_K`/`Q6_K` inference.
///
/// Caches compiled PTX kernel handles (`matvec_q4_k_ggml_warp`, `matvec_q6_k_ggml_warp`,
/// `fused_swiglu_olmoe_p1_q4k_warp`, `axpy_f32_inplace`) and reuses caller-provided device scratch buffers.
pub struct OlmoeGpuRuntime {
    context: Arc<CudaContext>,
    compute: Arc<CudaStream>,
    transfer: Arc<CudaStream>,
    fn_matvec_q4k_warp: CudaFunction,
    fn_matvec_q6k_warp: CudaFunction,
    fn_fused_swiglu_olmoe_p1_warp: CudaFunction,
    fn_axpy_f32_inplace: CudaFunction,
}

impl OlmoeGpuRuntime {
    pub fn new() -> Result<Self, String> {
        let context = CudaContext::new(0).map_err(|e| e.to_string())?;
        let compute = context.new_stream().map_err(|e| e.to_string())?;
        let transfer = context.new_stream().map_err(|e| e.to_string())?;
        let module = context
            .load_module(Ptx::from_src(include_str!("kernels.ptx")))
            .map_err(|e| e.to_string())?;
        let fn_matvec_q4k_warp = module
            .load_function("matvec_q4_k_ggml_warp")
            .map_err(|e| e.to_string())?;
        let fn_matvec_q6k_warp = module
            .load_function("matvec_q6_k_ggml_warp")
            .map_err(|e| e.to_string())?;
        let fn_fused_swiglu_olmoe_p1_warp = module
            .load_function("fused_swiglu_olmoe_p1_q4k_warp")
            .map_err(|e| e.to_string())?;
        let fn_axpy_f32_inplace = module
            .load_function("axpy_f32_inplace")
            .map_err(|e| e.to_string())?;
        Ok(Self {
            context,
            compute,
            transfer,
            fn_matvec_q4k_warp,
            fn_matvec_q6k_warp,
            fn_fused_swiglu_olmoe_p1_warp,
            fn_axpy_f32_inplace,
        })
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    pub fn upload_u8(&self, data: &[u8]) -> Result<CudaSlice<u8>, String> {
        self.transfer.clone_htod(data).map_err(|e| e.to_string())
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<CudaSlice<f32>, String> {
        self.compute.clone_htod(data).map_err(|e| e.to_string())
    }

    pub fn upload_f32_into(&self, data: &[f32], dst: &mut CudaSlice<f32>) -> Result<(), String> {
        self.compute
            .memcpy_htod(data, dst)
            .map_err(|e| e.to_string())
    }

    pub fn alloc_f32(&self, len: usize) -> Result<CudaSlice<f32>, String> {
        self.compute.alloc_zeros::<f32>(len).map_err(|e| e.to_string())
    }

    pub fn download_f32(&self, buf: &CudaSlice<f32>) -> Result<Vec<f32>, String> {
        self.compute.clone_dtoh(buf).map_err(|e| e.to_string())
    }

    pub fn download_f32_into(&self, src: &CudaSlice<f32>, dst: &mut [f32]) -> Result<(), String> {
        self.compute
            .memcpy_dtoh(src, dst)
            .map_err(|e| e.to_string())
    }

    pub fn synchronize_transfer(&self) -> Result<(), String> {
        self.transfer.synchronize().map_err(|e| e.to_string())
    }

    pub fn zero_f32(&self, buf: &mut CudaSlice<f32>) -> Result<(), String> {
        self.compute.memset_zeros(buf).map_err(|e| e.to_string())
    }

    pub fn axpy_f32_inplace(
        &self,
        accum: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        alpha: f32,
        len: usize,
    ) -> Result<(), String> {
        let len_u32 = len as u32;
        let config = LaunchConfig::for_num_elems(len_u32);
        unsafe {
            self.compute
                .launch_builder(&self.fn_axpy_f32_inplace)
                .arg(accum)
                .arg(x)
                .arg(&alpha)
                .arg(&len_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn matvec_q4_k_into(
        &self,
        weights: &CudaSlice<u8>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        let rows_u32 = rows as u32;
        let cols_u32 = cols as u32;
        let config = LaunchConfig {
            grid_dim: (rows_u32.div_ceil(8).max(1), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.compute
                .launch_builder(&self.fn_matvec_q4k_warp)
                .arg(out)
                .arg(weights)
                .arg(input)
                .arg(&rows_u32)
                .arg(&cols_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn matvec_q6_k_into(
        &self,
        weights: &CudaSlice<u8>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        let rows_u32 = rows as u32;
        let cols_u32 = cols as u32;
        let config = LaunchConfig {
            grid_dim: (rows_u32.div_ceil(8).max(1), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.compute
                .launch_builder(&self.fn_matvec_q6k_warp)
                .arg(out)
                .arg(weights)
                .arg(input)
                .arg(&rows_u32)
                .arg(&cols_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn fused_swiglu_olmoe_into(
        &self,
        args: FusedSwigluOlmoeArgs<'_>,
        out: &mut CudaSlice<f32>,
        inter_buf: &mut CudaSlice<f32>,
    ) -> Result<(), String> {
        let hidden_u32 = args.hidden_dim as u32;
        let inter_u32 = args.inter_dim as u32;
        let config = LaunchConfig {
            grid_dim: (inter_u32.div_ceil(8).max(1), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.compute
                .launch_builder(&self.fn_fused_swiglu_olmoe_p1_warp)
                .arg(&mut *inter_buf)
                .arg(args.w1_weights)
                .arg(args.w3_weights)
                .arg(args.input)
                .arg(&hidden_u32)
                .arg(&inter_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;

        if args.w2_is_q6k {
            self.matvec_q6_k_into(args.w2_weights, inter_buf, out, args.hidden_dim, args.inter_dim)
        } else {
            self.matvec_q4_k_into(args.w2_weights, inter_buf, out, args.hidden_dim, args.inter_dim)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::build_schur_layer;
    use crate::sparse::create_demo_v2;

    #[test]
    fn test_schur_probe_cpu_gpu_parity() {
        let test_dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("schur-probe-parity-{}", std::process::id()));
        let v2_dir = test_dir.join("v2");
        let schur_dir = test_dir.join("schur");

        let v2_manifest = match create_demo_v2(&v2_dir) {
            Ok(m) => m,
            Err(e) => panic!("create_demo_v2 failed: {e}"),
        };
        let _ = SparseModel::load(&v2_manifest).unwrap();

        let schur_manifest = match build_schur_layer(&v2_dir, &schur_dir, 1, 2) {
            Ok(m) => m,
            Err(e) => panic!("build_schur_layer failed: {e}"),
        };
        let model = SparseModel::load(&schur_manifest).unwrap();
        let p_pairs = model.manifest.num_compass_pairs.unwrap_or(1);

        let input = vec![1.0f32, 0.5, -0.25, 0.75];
        let activation = model.attention.mul(&input).unwrap();

        // 1. Evaluate on CPU
        let (cpu_psi, _, _) = model.evaluate_schur_compass(&activation, p_pairs).unwrap();

        // 2. Evaluate on GPU (if CUDA context can be acquired)
        let mut gpu = match CudaSparseExecutor::new(&model, 2) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("Skipping test_schur_probe_cpu_gpu_parity: CUDA unavailable ({e})");
                return;
            }
        };

        let gpu_psi = gpu.evaluate_schur_probe(&model, &activation).unwrap();

        assert_eq!(cpu_psi.len(), gpu_psi.len());
        for (i, (&cpu_val, &gpu_val)) in cpu_psi.iter().zip(&gpu_psi).enumerate() {
            let denom = cpu_val.abs().max(1e-5);
            let rel_err = (cpu_val - gpu_val).abs() / denom;
            assert!(
                rel_err < 1e-4,
                "Schur probe CPU/GPU parity mismatch for expert {i}: CPU={cpu_val}, GPU={gpu_val}, rel_err={rel_err:e}"
            );
        }
    }
}

