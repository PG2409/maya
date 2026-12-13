//! `sri-hal`: Generalized Hardware Abstraction Layer, Phase-0 Micro-Profiler & Patched Runtime Contracts.
//!
//! Enforces:
//! - Interior mutability (`&self`) on shared HAL registries (`StorageBackend`, `ModelOrchestrator`)
//! - Dynamic `Vec<usize>` layer topology (`KvStrategy::Csa2CrossLayer`) with zero static leaks
//! - RAII page-aligned heap allocations (`AlignedPageBuffer`) and owned GPU staging handles (`PinnedStagingBuffer`)
//! - 64-byte `#[repr(C, align(16))]` `IndirectDeviceDescriptor` with opaque `DeviceBufHandle` + byte offsets
//! - Lock-free `ArcSwap` `TelemetryBus` snapshots (zero blocking callbacks)
//! - Tightened `AP-04` pinned memory cap (`min(512 MiB, 0.08 * free_ram)`, `<= 256 MiB` when `free_ram <= 6 GiB`)

pub mod phase0_bench;
#[cfg(target_os = "windows")]
pub mod windows_hal;

use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

pub const STORAGE_PAGE_ALIGN: usize = 4096;
pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * 1024 * 1024;

/// Dynamic OS/WDDM VRAM reserve: `clamp(0.19 * total_vram, 768 MiB, 2048 MiB)`.
pub fn os_reserve_vram_bytes(total_vram_bytes: u64) -> u64 {
    const MIN_BYTES: u64 = 768 * MIB;
    const MAX_BYTES: u64 = 2048 * MIB;
    ((total_vram_bytes as f64) * 0.19)
        .round()
        .clamp(MIN_BYTES as f64, MAX_BYTES as f64) as u64
}

/// Dynamic OS RAM reserve: `clamp(0.28 * total_ram, 2048 MiB, 8192 MiB)`.
pub fn os_reserve_ram_bytes(total_ram_bytes: u64) -> u64 {
    const MIN_BYTES: u64 = 2048 * MIB;
    const MAX_BYTES: u64 = 8192 * MIB;
    ((total_ram_bytes as f64) * 0.28)
        .round()
        .clamp(MIN_BYTES as f64, MAX_BYTES as f64) as u64
}

// ============================================================================
// LAYER 1: HARDWARE PROBE, LOCK-FREE TELEMETRY BUS & GOVERNOR
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryTopology {
    DiscretePcie { gen: u8, lanes: u8 },
    Unified { shared_pool: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GovernorState {
    MaxPushIdle,
    ForegroundYield,
    ThermalThrottle,
    EmergencyShed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimdIsa {
    Scalar,
    Avx2Fma,
    Avx512,
    Neon,
    Amx,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub os_vram_reserve_bytes: u64,
    pub total_ram_bytes: u64,
    pub free_ram_bytes: u64,
    pub topology: MemoryTopology,
    pub p_core_physical_ids: Vec<usize>,
    pub p_core_smt_ids: Vec<usize>,
    pub e_core_ids: Vec<usize>,
    pub simd: SimdIsa,
    pub numa_nodes: usize,
    pub pcie_lspm_warning: bool,
    pub ioring_max_sq: u32,
    pub ioring_max_cq: u32,
    pub top_ram_consumers: Vec<(String, u64)>,
}

impl HardwareProfile {
    /// Enforce AP-04: `min(512 MiB, 0.08 * free_ram)`, clamped to `<= 256 MiB` when `free_ram <= 6 GiB`.
    pub fn max_pinned_stage_bytes(&self) -> usize {
        if matches!(self.topology, MemoryTopology::Unified { .. }) {
            return 0;
        }
        let eight_pct = ((self.free_ram_bytes as f64) * 0.08) as u64;
        let hard_cap = if self.free_ram_bytes <= 6 * 1024 * 1024 * 1024 {
            256 * 1024 * 1024
        } else {
            512 * 1024 * 1024
        };
        let bytes = eight_pct.min(hard_cap) as usize;
        (bytes / STORAGE_PAGE_ALIGN) * STORAGE_PAGE_ALIGN
    }

    pub fn vram_ceiling_bytes(&self) -> u64 {
        self.total_vram_bytes.saturating_sub(self.os_vram_reserve_bytes)
    }

    pub fn effective_vram_bytes(&self) -> u64 {
        self.free_vram_bytes.min(self.vram_ceiling_bytes())
    }

    pub fn os_ram_reserve_bytes(&self) -> u64 {
        os_reserve_ram_bytes(self.total_ram_bytes)
    }

    pub fn ram_ceiling_bytes(&self) -> u64 {
        self.total_ram_bytes.saturating_sub(self.os_ram_reserve_bytes())
    }

    pub fn effective_ram_bytes(&self) -> u64 {
        self.free_ram_bytes.min(self.ram_ceiling_bytes())
    }

    /// Enforce AP-01 floor: >= 6 GiB effective VRAM and >= 4 GiB free system RAM.
    pub fn passes_minimum_floor(&self) -> Result<(), String> {
        let usable_vram = self.effective_vram_bytes();
        let min_vram = 6 * GIB;
        let min_ram = 4 * GIB;
        if usable_vram < min_vram {
            return Err(format!(
                "AP-01 FLOOR_BREACH: usable VRAM {:.2} GiB < 6.00 GiB floor",
                usable_vram as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }
        if self.free_ram_bytes < min_ram {
            return Err(format!(
                "AP-01 FLOOR_BREACH: free RAM {:.2} GiB < 4.00 GiB floor",
                self.free_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }
        Ok(())
    }
}

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantKind {
    F32,
    Bf16,
    Fp16,
    Q8_0,
    Q6_K,
    Q5_K,
    Q4_K,
    Iq4Nl,
    Iq2Xxs,
    Iq2Xs,
    Iq1M,
    NvFp4,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PayloadBenchmark {
    pub label: String,
    pub payload_bytes: usize,
    pub quant_tag: QuantKind,
    pub h2d_idle_gbps: f64,
    pub h2d_idle_p50_ms: f64,
    pub h2d_idle_p95_ms: f64,
    pub h2d_under_nvme_gbps: f64,
    pub h2d_under_nvme_p50_ms: f64,
    pub nvme_cold_ioring_gbps: f64,
    pub nvme_cold_ioring_p50_ms: f64,
    pub cpu_physical_8t_ms: f64,
    pub cpu_physical_8t_min_ms: f64,
    pub cpu_smt_16t_ms: f64,
    pub cpu_smt_16t_min_ms: f64,
    pub cpu_ddr5_8t_ms: f64,
    pub cpu_ddr5_8t_min_ms: f64,
    pub cpu_ddr5_16t_ms: f64,
    pub cpu_ddr5_16t_min_ms: f64,
    pub gpu_single_expert_ms: f64,
    pub gpu_effective_gbps: f64,
    pub pcie_plus_gpu_ms: f64,
    pub prefer_physical_cores_over_smt: bool,
    pub prefer_cpu_cold_rescue: bool,
}

impl PayloadBenchmark {
    /// Evaluates multi-miss total layer latency comparing serialized CPU threadpool rescue
    /// vs concurrent PCIe DMA streaming overlapped with resident GPU compute.
    ///
    /// - `num_resident`: count of active experts already resident in VRAM.
    /// - `num_missed`: count of cold/warm experts needing evaluation outside VRAM.
    ///
    /// Returns `(t_dma_plus_gpu_ms, t_cpu_rescue_ms, prefer_cpu)`.
    pub fn evaluate_multi_miss_layer_latency(
        &self,
        num_resident: usize,
        num_missed: usize,
    ) -> (f64, f64, bool) {
        if num_missed == 0 {
            let t_gpu = num_resident as f64 * self.gpu_single_expert_ms;
            return (t_gpu, t_gpu, false);
        }
        let best_cpu_ms = self.cpu_ddr5_8t_ms.min(self.cpu_ddr5_16t_ms);
        let t_gpu_resident = num_resident as f64 * self.gpu_single_expert_ms;
        let t_gpu_missed = num_missed as f64 * self.gpu_single_expert_ms;

        // PCIe DMA streams all missed experts concurrently over PCIe Gen 5 x8 (~24 GB/s)
        let total_miss_bytes = num_missed * self.payload_bytes;
        let pcie_gbps = self.h2d_under_nvme_gbps.max(1.0);
        let t_dma_ms = (total_miss_bytes as f64 / 1e9) / pcie_gbps * 1000.0;

        // PCIe transfer overlaps with resident GPU compute; missed experts then execute on GPU
        let t_dma_plus_gpu = t_gpu_resident.max(t_dma_ms) + t_gpu_missed;

        // Host CPU evaluates cold misses in parallel with resident GPU compute
        let t_cpu_miss = num_missed as f64 * best_cpu_ms;
        let t_cpu_rescue = t_gpu_resident.max(t_cpu_miss);

        let prefer_cpu = t_cpu_rescue < t_dma_plus_gpu;
        (t_dma_plus_gpu, t_cpu_rescue, prefer_cpu)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SingleLayerNvrtcResult {
    pub expert_shape: String,
    pub active_topk: usize,
    pub total_experts: usize,
    pub avg_single_layer_ms: f64,
    pub effective_bandwidth_gbps: f64,
    pub extrapolated_16layer_tg_tps: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Phase0Calibration {
    pub profile: HardwareProfile,
    pub payload_benchmarks: Vec<PayloadBenchmark>,
    pub nvme_4k_rand_iops: Vec<(u32, f64, f64)>, // (QD, IOPS, p50_us)
    pub nvrtc_olmoe_layer: Option<SingleLayerNvrtcResult>,
    pub p_core_physical_beats_smt: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TelemetrySample {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub free_vram_bytes: u64,
    pub free_ram_bytes: u64,
    pub gpu_util_pct: f32,
    pub cpu_util_pct: f32,
    pub nvme_util_pct: f32,
    pub gpu_temp_c: Option<f32>,
    pub cpu_temp_c: Option<f32>,
    pub nvme_temp_c: Option<f32>,
    pub non_ai_foreground_active: bool,
    pub top_ram_consumers: Vec<(String, u64)>,
}

pub trait HardwareProbe: Send + Sync {
    fn probe_live(&self) -> Result<HardwareProfile, String>;
}

/// Lock-free telemetry snapshot bus (no blocking callbacks).
pub struct LockFreeTelemetryBus {
    latest: ArcSwap<TelemetrySample>,
    seq: AtomicU64,
}

impl LockFreeTelemetryBus {
    pub fn new(initial: TelemetrySample) -> Self {
        Self {
            latest: ArcSwap::from_pointee(initial),
            seq: AtomicU64::new(0),
        }
    }

    pub fn publish(&self, sample: TelemetrySample) {
        let mut published_seq = 0u64;
        self.latest.rcu(|cur| {
            published_seq = cur.seq.saturating_add(1);
            let mut next = sample.clone();
            next.seq = published_seq;
            Arc::new(next)
        });
        self.seq.fetch_max(published_seq, Ordering::Release);
    }
}

pub trait TelemetryBus: Send + Sync {
    fn snapshot(&self) -> Arc<TelemetrySample>;
    fn seq(&self) -> u64;
}

impl TelemetryBus for LockFreeTelemetryBus {
    fn snapshot(&self) -> Arc<TelemetrySample> {
        self.latest.load_full()
    }
    fn seq(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }
}

/// Sense-reversing atomic spin barrier with bounded backoff yield and panic-poison recovery.
pub struct SpinBarrier {
    count: AtomicUsize,
    sense: AtomicBool,
    poisoned: AtomicBool,
    total: usize,
}

impl SpinBarrier {
    pub fn new(total: usize) -> Self {
        let total = total.max(1);
        Self {
            count: AtomicUsize::new(total),
            sense: AtomicBool::new(false),
            poisoned: AtomicBool::new(false),
            total,
        }
    }

    pub fn poison(&self) {
        self.poisoned.store(true, Ordering::Release);
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    #[inline]
    pub fn wait(&self, local_sense: &mut bool) -> bool {
        if self.poisoned.load(Ordering::Acquire) {
            return false;
        }
        let target = !*local_sense;
        *local_sense = target;
        if self.count.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.count.store(self.total, Ordering::Release);
            self.sense.store(target, Ordering::Release);
            !self.poisoned.load(Ordering::Acquire)
        } else {
            let mut spins = 0u32;
            while self.sense.load(Ordering::Acquire) != target {
                if self.poisoned.load(Ordering::Acquire) {
                    return false;
                }
                spins = spins.wrapping_add(1);
                if spins.is_multiple_of(1024) {
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
            !self.poisoned.load(Ordering::Acquire)
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryBudgets {
    pub hot_vram_bytes: u64,
    pub stage_pinned_bytes: usize,
    pub warm_unpinned_ram_bytes: u64,
}

pub trait HardwareGovernor: Send + Sync {
    fn current_state(&self) -> GovernorState;
    fn evaluate(&self, sample: &TelemetrySample, profile: &HardwareProfile) -> GovernorState;
    fn effective_budgets(&self, profile: &HardwareProfile) -> MemoryBudgets;
}

// ============================================================================
// LAYER 2 & 3: ARCHITECTURE ADAPTER, RAII BUFFERS & BATCH STORAGE HAL
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoutingFunc {
    SoftmaxTopK,
    SigmoidNoAuxBias,
    SqrtSoftplusNoAuxBias,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvStrategy {
    StandardGqa,
    MlaLatent { kv_rank: usize },
    Csa2CrossLayer { source_layers: Vec<usize> },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelSpec {
    pub model_id: String,
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub expert_ffn_dim: usize,
    pub vocab_size: usize,
    pub native_context_len: usize,
    pub prefill_encoder_layers: usize,
    pub sparse_layer_mask: Vec<bool>,
    pub num_routed_experts: usize,
    pub top_k: usize,
    pub routing_func: RoutingFunc,
    pub pre_rope_qk_norm: bool,
    pub swiglu_clamp: Option<f32>,
    pub rms_norm_eps: f32,
    pub hyper_connection_streams: usize,
    pub kv_strategy: KvStrategy,
    pub has_engram_ple: bool,
    pub head_dim: usize,
    pub norm_topk_prob: bool,
}

impl ModelSpec {
    /// Preset `ModelSpec` for `OLMoE-1B-7B-0924-Instruct` (16 layers, 64 experts, top-8).
    pub fn olmoe_1b_7b() -> Self {
        Self {
            model_id: "olmoe-1b-7b".to_string(),
            num_layers: 16,
            hidden_dim: 2048,
            expert_ffn_dim: 1024,
            vocab_size: 50304,
            native_context_len: 4096,
            prefill_encoder_layers: 0,
            sparse_layer_mask: vec![true; 16],
            num_routed_experts: 64,
            top_k: 8,
            routing_func: RoutingFunc::SoftmaxTopK,
            pre_rope_qk_norm: true,
            swiglu_clamp: None,
            rms_norm_eps: 1e-5,
            hyper_connection_streams: 1,
            kv_strategy: KvStrategy::StandardGqa,
            has_engram_ple: false,
            head_dim: 128,
            norm_topk_prob: false,
        }
    }

    /// Preset `ModelSpec` for `Qwen3-30B-A3B` (48 layers, 128 experts, top-8, GQA 32/4, head_dim=128).
    pub fn qwen3_30b_a3b() -> Self {
        Self {
            model_id: "qwen3-30b-a3b".to_string(),
            num_layers: 48,
            hidden_dim: 2048,
            expert_ffn_dim: 768,
            vocab_size: 151936,
            native_context_len: 262144,
            prefill_encoder_layers: 0,
            sparse_layer_mask: vec![true; 48],
            num_routed_experts: 128,
            top_k: 8,
            routing_func: RoutingFunc::SoftmaxTopK,
            pre_rope_qk_norm: true,
            swiglu_clamp: None,
            rms_norm_eps: 1e-6,
            hyper_connection_streams: 1,
            kv_strategy: KvStrategy::StandardGqa,
            has_engram_ple: false,
            head_dim: 128,
            norm_topk_prob: true,
        }
    }
}

/// Owned RAII 4096-byte page-aligned heap buffer (normal struct alignment; heap backing aligned to 4096).
pub struct AlignedPageBuffer {
    ptr: *mut u8,
    layout: Layout,
    len: usize,
}

unsafe impl Send for AlignedPageBuffer {}
unsafe impl Sync for AlignedPageBuffer {}

impl AlignedPageBuffer {
    pub fn try_new(requested_bytes: usize) -> Result<Self, String> {
        let clamped_req = requested_bytes.max(1);
        let padded = clamped_req
            .checked_add(STORAGE_PAGE_ALIGN - 1)
            .ok_or_else(|| format!("AlignedPageBuffer size overflow for {requested_bytes} bytes"))?;
        let aligned_len = (padded / STORAGE_PAGE_ALIGN) * STORAGE_PAGE_ALIGN;
        let layout = Layout::from_size_align(aligned_len, STORAGE_PAGE_ALIGN)
            .map_err(|e| format!("invalid 4096-byte Layout for {aligned_len} bytes: {e}"))?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(format!("AlignedPageBuffer allocation failed for {aligned_len} bytes"));
        }
        Ok(Self {
            ptr,
            layout,
            len: aligned_len,
        })
    }

    pub fn new(requested_bytes: usize) -> Self {
        Self::try_new(requested_bytes).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
}

impl Deref for AlignedPageBuffer {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl DerefMut for AlignedPageBuffer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedPageBuffer {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

/// Descriptor slice referencing a pre-allocated RAII buffer for batch IoRing registration.
#[derive(Clone, Copy, Debug)]
pub struct PinnedBufferSlice<'a> {
    pub ptr: *mut u8,
    pub len: usize,
    _marker: PhantomData<&'a mut [u8]>,
}

impl<'a> PinnedBufferSlice<'a> {
    pub fn from_aligned_page_buf(buf: &'a mut AlignedPageBuffer) -> Self {
        Self {
            ptr: buf.as_mut_ptr(),
            len: buf.len(),
            _marker: PhantomData,
        }
    }

    /// Construct a slice descriptor from raw parts bound to lifetime `'a`.
    ///
    /// # Safety
    /// If `ptr` is non-null and passed to a backend that succeeds, it must remain valid and
    /// unaliased for the duration `'a` and any pending registered I/O operations.
    pub unsafe fn from_raw_parts(ptr: *mut u8, len: usize) -> Self {
        Self {
            ptr,
            len,
            _marker: PhantomData,
        }
    }
}

unsafe impl Send for PinnedBufferSlice<'_> {}
unsafe impl Sync for PinnedBufferSlice<'_> {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RegisteredFileHandle(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RegisteredBufferId(pub u32);

#[derive(Clone, Copy, Debug)]
pub struct IoReadRequest {
    pub file: RegisteredFileHandle,
    pub file_offset: u64,
    pub dst_buf: RegisteredBufferId,
    pub dst_offset: u32,
    pub len: u32,
    pub user_tag: u64,
}

/// Storage HAL with interior mutability (`&self`) and batch registration for Windows IoRing / Linux io_uring.
pub trait StorageBackend: Send + Sync {
    fn query_max_queue_depth(&self) -> Result<u32, String>;
    fn register_files_batch(&self, paths: &[&Path]) -> Result<Vec<RegisteredFileHandle>, String>;
    fn register_buffers_batch(
        &self,
        bufs: &[PinnedBufferSlice<'_>],
    ) -> Result<Vec<RegisteredBufferId>, String>;
    fn submit_batch(&self, reqs: &[IoReadRequest]) -> Result<usize, String>;
    fn poll_completions(&self, out_tags: &mut Vec<(u64, i32)>, min_complete: usize) -> Result<(), String>;
}

// ============================================================================
// LAYER 4 & 5: COMPUTE HAL, 64-BYTE DESCRIPTORS, ROOFLINE & SUB-CHUNKING
// ============================================================================

/// Opaque cross-backend device buffer handle (portable across CUDA, Vulkan VkBuffer, Metal MTLBuffer).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DeviceBufHandle(pub u64);

/// Explicit 64-byte coalesced GPU indirect descriptor (`#[repr(C, align(16))]`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndirectDeviceDescriptor {
    pub w1_handle: DeviceBufHandle,
    pub w1_offset: u64,
    pub w2_handle: DeviceBufHandle,
    pub w2_offset: u64,
    pub w3_handle: DeviceBufHandle,
    pub w3_offset: u64,
    pub rows: u32,
    pub cols: u32,
    pub quant_id: u32,
    pub batch_m: u32,
}

impl IndirectDeviceDescriptor {
    pub const BYTE_SIZE: usize = 64;

    pub fn to_bytes(&self) -> [u8; Self::BYTE_SIZE] {
        let mut bytes = [0u8; Self::BYTE_SIZE];
        bytes[0..8].copy_from_slice(&self.w1_handle.0.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.w1_offset.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.w2_handle.0.to_le_bytes());
        bytes[24..32].copy_from_slice(&self.w2_offset.to_le_bytes());
        bytes[32..40].copy_from_slice(&self.w3_handle.0.to_le_bytes());
        bytes[40..48].copy_from_slice(&self.w3_offset.to_le_bytes());
        bytes[48..52].copy_from_slice(&self.rows.to_le_bytes());
        bytes[52..56].copy_from_slice(&self.cols.to_le_bytes());
        bytes[56..60].copy_from_slice(&self.quant_id.to_le_bytes());
        bytes[60..64].copy_from_slice(&self.batch_m.to_le_bytes());
        bytes
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < Self::BYTE_SIZE {
            return Err(format!(
                "descriptor buffer too small: {} < {}",
                bytes.len(),
                Self::BYTE_SIZE
            ));
        }
        let read_u64 = |off: usize| -> Result<u64, String> {
            let slice: [u8; 8] = bytes
                .get(off..off + 8)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| "descriptor buffer too small".to_string())?;
            Ok(u64::from_le_bytes(slice))
        };
        let read_u32 = |off: usize| -> Result<u32, String> {
            let slice: [u8; 4] = bytes
                .get(off..off + 4)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| "descriptor buffer too small".to_string())?;
            Ok(u32::from_le_bytes(slice))
        };
        Ok(Self {
            w1_handle: DeviceBufHandle(read_u64(0)?),
            w1_offset: read_u64(8)?,
            w2_handle: DeviceBufHandle(read_u64(16)?),
            w2_offset: read_u64(24)?,
            w3_handle: DeviceBufHandle(read_u64(32)?),
            w3_offset: read_u64(40)?,
            rows: read_u32(48)?,
            cols: read_u32(52)?,
            quant_id: read_u32(56)?,
            batch_m: read_u32(60)?,
        })
    }
}

type StagingDropHook = Box<dyn FnOnce(*mut u8, usize) + Send + Sync>;

/// RAII wrapper for bounded host DMA memory backed by compute backend or 4096-aligned allocator.
pub struct PinnedStagingBuffer {
    pub buf: AlignedPageBuffer,
    drop_hook: Option<StagingDropHook>,
}

impl PinnedStagingBuffer {
    pub fn from_aligned(buf: AlignedPageBuffer) -> Self {
        Self {
            buf,
            drop_hook: None,
        }
    }

    pub fn with_drop_hook(buf: AlignedPageBuffer, hook: StagingDropHook) -> Self {
        Self {
            buf,
            drop_hook: Some(hook),
        }
    }
}

impl Drop for PinnedStagingBuffer {
    fn drop(&mut self) {
        if let Some(hook) = self.drop_hook.take() {
            hook(self.buf.as_mut_ptr(), self.buf.len());
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EfpeMode {
    ExactModeE,
    ApproximateModeA { top_p_skip_thresh: f32 },
}

pub trait ModelAdapter: Send + Sync {
    fn inspect_dir(&self, path: &Path) -> Result<ModelSpec, String>;
    fn stream_convert_to_tefq(
        &self,
        src_path: &Path,
        out_tefq_dir: &Path,
        storage: &dyn StorageBackend,
        calib_prompts: &[&str],
        quant_policy: &[QuantKind],
    ) -> Result<(), String>;
}

pub trait MoEStreamer: Send + Sync {
    fn warm_prefill(&mut self, tokens: &[u32]) -> Result<(), String>;
    fn forward_batch_union(
        &mut self,
        tokens: &[u32],
        mode: EfpeMode,
        layer_lock_mode_e: &[bool],
    ) -> Result<Vec<f32>, String>;
    fn shed_resources(&mut self, target_free_vram: u64, target_free_ram: u64);
}

pub trait SpeculativeDrafter: Send + Sync {
    fn target_vocab_size(&self) -> usize;
    fn draft_burst(
        &mut self,
        prefix: &[u32],
        max_k: usize,
        cached_experts: &[u32],
        lambda_cache: f32,
    ) -> Vec<(u32, f32)>;
    fn on_rejection(&mut self, accepted_count: usize);
}

// ============================================================================
// LAYER 7: INTERIOR-MUTABILITY ORCHESTRATOR, PERMISSIONS & SANDBOX
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ActionTier {
    Tier0ReadOnly,
    Tier1ReversibleLocalEdit,
    Tier2MajorSideEffect,
}

#[derive(Clone, Debug)]
pub struct ActionRequest {
    pub bot_id: String,
    pub tier: ActionTier,
    pub capability: String,
    pub target_scope: String,
    pub summary: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateDecision {
    Allow,
    RequireUserApproval,
    Deny,
}

pub trait ModelOrchestrator: Send + Sync {
    fn on_governor_transition(&self, state: GovernorState);
    fn acquire_utility_slot(&self, role: &str, est_ram: u64, est_vram: u64) -> Result<(), String>;
    fn release_or_hibernate(&self, role: &str);
}

pub trait PermissionGate: Send + Sync {
    fn authorize(&self, req: &ActionRequest) -> GateDecision;
    fn trigger_global_kill_switch(&self);
    fn is_killed(&self) -> bool;
}

pub struct CompiledSkill {
    pub name: String,
    pub wasm_bytes: Vec<u8>,
}

pub struct SkillReport {
    pub steps_executed: usize,
    pub aborted: bool,
}

pub trait SkillSandbox: Send + Sync {
    fn execute(&self, skill: &CompiledSkill, gate: &dyn PermissionGate) -> Result<SkillReport, String>;
}

pub trait AgentRuntime: Send + Sync {
    fn dispatch_task(
        &self,
        goal: &str,
        orchestrator: &dyn ModelOrchestrator,
        gate: &dyn PermissionGate,
    ) -> Result<String, String>;
}

pub trait SensoryBridge: Send + Sync {
    fn poll_vad_speech(&self) -> Option<Vec<f32>>;
    fn speak_async(&self, text: &str) -> Result<(), String>;
    fn read_accessibility_tree(&self) -> Result<String, String>;
    fn capture_screen_on_change(&self, threshold: f32) -> Option<Vec<u8>>;
}

/// Deterministic rule-based permission gate with global atomic kill switch.
pub struct DeterministicPermissionGate {
    killed: AtomicBool,
    allow_tier1_auto: bool,
}

impl DeterministicPermissionGate {
    pub fn new(allow_tier1_auto: bool) -> Self {
        Self {
            killed: AtomicBool::new(false),
            allow_tier1_auto,
        }
    }
}

impl PermissionGate for DeterministicPermissionGate {
    fn authorize(&self, req: &ActionRequest) -> GateDecision {
        if self.killed.load(Ordering::Acquire) {
            return GateDecision::Deny;
        }
        match req.tier {
            ActionTier::Tier0ReadOnly => GateDecision::Allow,
            ActionTier::Tier1ReversibleLocalEdit => {
                if self.allow_tier1_auto {
                    GateDecision::Allow
                } else {
                    GateDecision::RequireUserApproval
                }
            }
            ActionTier::Tier2MajorSideEffect => GateDecision::RequireUserApproval,
        }
    }

    fn trigger_global_kill_switch(&self) {
        self.killed.store(true, Ordering::Release);
    }

    fn is_killed(&self) -> bool {
        self.killed.load(Ordering::Acquire)
    }
}

// ============================================================================
// ROOFLINE, USEFUL AMORTIZATION & STAGE HALF-BUFFER SUB-CHUNKING HELPERS
// ============================================================================

/// Pipelined layer latency accounting for COLD `NVMe -> STAGE -> PCIe` two-hop transfer.
pub fn pipelined_layer_time_ms(
    t_comp_ms: f64,
    cold_bytes: usize,
    warm_bytes: usize,
    nvme_gbps: f64,
    pcie_gbps: f64,
    t_sync_ms: f64,
) -> f64 {
    let t_nvme_cold_ms = if nvme_gbps > 0.0 {
        (cold_bytes as f64 / (nvme_gbps * 1e9)) * 1000.0
    } else {
        0.0
    };
    let t_pcie_warm_plus_cold_ms = if pcie_gbps > 0.0 {
        ((warm_bytes + cold_bytes) as f64 / (pcie_gbps * 1e9)) * 1000.0
    } else {
        0.0
    };
    t_comp_ms
        .max(t_nvme_cold_ms)
        .max(t_pcie_warm_plus_cold_ms)
        + t_sync_ms
}

/// Acceptance-weighted useful amortization (`(k_eff / k) * (sum_misses / |U_k \ C_HOT|)`).
pub fn useful_amortization_ratio(
    k_draft: usize,
    k_eff_accepted: f64,
    total_token_misses: f64,
    unique_cold_experts_in_union: usize,
) -> f64 {
    if k_draft == 0 || unique_cold_experts_in_union == 0 {
        return 1.0;
    }
    (k_eff_accepted / k_draft as f64) * (total_token_misses / unique_cold_experts_in_union as f64)
}

/// Sub-chunk a layer's unique cold/warm expert union so each ping-pong burst fits `stage_ring_bytes / 2`.
pub fn stage_sub_chunks(
    union_experts: &[u32],
    expert_size_bytes: usize,
    stage_ring_bytes: usize,
) -> Vec<&[u32]> {
    let half_stage = stage_ring_bytes / 2;
    let max_experts_per_chunk = (half_stage / expert_size_bytes.max(1)).max(1);
    union_experts.chunks(max_experts_per_chunk).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_descriptor_exact_64_bytes_and_align16() {
        assert_eq!(std::mem::size_of::<IndirectDeviceDescriptor>(), 64);
        assert_eq!(std::mem::align_of::<IndirectDeviceDescriptor>(), 16);
    }

    #[test]
    fn test_aligned_page_buffer_struct_is_small_and_heap_is_4096_aligned() {
        assert!(std::mem::size_of::<AlignedPageBuffer>() <= 64);
        let buf = AlignedPageBuffer::new(3_565_568);
        assert_eq!(buf.as_ptr() as usize % STORAGE_PAGE_ALIGN, 0);
        assert_eq!(buf.len() % STORAGE_PAGE_ALIGN, 0);
    }

    #[test]
    fn test_ap04_tightened_pinned_cap() {
        let low_ram = HardwareProfile {
            total_vram_bytes: 8 * GIB,
            free_vram_bytes: 7 * GIB,
            os_vram_reserve_bytes: os_reserve_vram_bytes(8 * GIB),
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            free_ram_bytes: 4 * 1024 * 1024 * 1024, // 4 GiB floor
            topology: MemoryTopology::DiscretePcie { gen: 5, lanes: 8 },
            p_core_physical_ids: vec![0, 2, 4, 6, 8, 10, 12, 14],
            p_core_smt_ids: vec![1, 3, 5, 7, 9, 11, 13, 15],
            e_core_ids: (16..28).collect(),
            simd: SimdIsa::Avx2Fma,
            numa_nodes: 1,
            pcie_lspm_warning: true,
            ioring_max_sq: 1024,
            ioring_max_cq: 1024,
            top_ram_consumers: vec![],
        };
        assert_eq!(low_ram.max_pinned_stage_bytes(), 256 * 1024 * 1024);
    }

    #[test]
    fn test_stage_sub_chunking_prevents_half_buffer_overflow() {
        let experts: Vec<u32> = (0..18).collect(); // 18 * 10 MB = 180 MB > 128 MB half
        let chunks = stage_sub_chunks(&experts, 10 * 1024 * 1024, 256 * 1024 * 1024);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), 12); // 120 MB <= 128 MB
        assert_eq!(chunks[1].len(), 6);  // 60 MB <= 128 MB
    }

    #[test]
    fn test_useful_amortization_and_pipelined_ceiling() {
        let ratio = useful_amortization_ratio(5, 1.5, 25.0, 20);
        assert!(ratio < 1.0); // drop k -> 1
        let t = pipelined_layer_time_ms(0.5, 20_000_000, 10_000_000, 5.0, 15.0, 0.05);
        assert!((t - 4.05).abs() < 1e-6); // max(0.5, 4.0, 2.0) + 0.05 = 4.05 ms
    }

    #[test]
    fn test_payload_benchmark_multi_miss_evaluation() {
        let b = PayloadBenchmark {
            label: "OLMoE Q4_K".into(),
            payload_bytes: 3_565_568,
            quant_tag: QuantKind::Q4_K,
            h2d_idle_gbps: 24.0,
            h2d_idle_p50_ms: 0.148,
            h2d_idle_p95_ms: 0.150,
            h2d_under_nvme_gbps: 23.0,
            h2d_under_nvme_p50_ms: 0.155,
            nvme_cold_ioring_gbps: 3.5,
            nvme_cold_ioring_p50_ms: 1.0,
            cpu_physical_8t_ms: 0.108,
            cpu_physical_8t_min_ms: 0.100,
            cpu_smt_16t_ms: 0.080,
            cpu_smt_16t_min_ms: 0.075,
            cpu_ddr5_8t_ms: 0.108,
            cpu_ddr5_8t_min_ms: 0.100,
            cpu_ddr5_16t_ms: 0.080,
            cpu_ddr5_16t_min_ms: 0.075,
            gpu_single_expert_ms: 0.038,
            gpu_effective_gbps: 93.8,
            pcie_plus_gpu_ms: 0.186,
            prefer_physical_cores_over_smt: false,
            prefer_cpu_cold_rescue: true,
        };

        // Single miss: CPU rescue is faster than H2D + GPU
        let (t_dma_1, t_cpu_1, prefer_1) = b.evaluate_multi_miss_layer_latency(7, 1);
        assert!(prefer_1);
        assert!(t_cpu_1 < t_dma_1);

        // Zero miss: identical latency, prefer_cpu is false
        let (t_dma_0, t_cpu_0, prefer_0) = b.evaluate_multi_miss_layer_latency(8, 0);
        assert!(!prefer_0);
        assert_eq!(t_dma_0, t_cpu_0);
    }

    #[test]
    fn test_os_reserve_vram_and_ram_clamps() {
        assert_eq!(os_reserve_vram_bytes(4 * GIB), 778 * MIB + 251_658); // round(0.19 * 4 GiB)
        assert!(os_reserve_vram_bytes(2 * GIB) == 768 * MIB);
        assert!(os_reserve_vram_bytes(16 * GIB) == 2048 * MIB);
        assert!(os_reserve_vram_bytes(24 * GIB) == 2048 * MIB);

        assert!(os_reserve_ram_bytes(4 * GIB) == 2048 * MIB);
        assert!(os_reserve_ram_bytes(32 * GIB) == 8192 * MIB);
        assert!(os_reserve_ram_bytes(64 * GIB) == 8192 * MIB);
    }

    #[test]
    fn test_hardware_profile_ceilings_and_effective_bytes() {
        let total_vram = 8120 * MIB;
        let total_ram = 16087 * MIB;
        let hw = HardwareProfile {
            total_vram_bytes: total_vram,
            free_vram_bytes: 7045 * MIB,
            os_vram_reserve_bytes: os_reserve_vram_bytes(total_vram),
            total_ram_bytes: total_ram,
            free_ram_bytes: 12000 * MIB,
            topology: MemoryTopology::DiscretePcie { gen: 5, lanes: 8 },
            p_core_physical_ids: vec![0, 2, 4, 6, 8, 10, 12, 14],
            p_core_smt_ids: vec![1, 3, 5, 7, 9, 11, 13, 15],
            e_core_ids: (16..28).collect(),
            simd: SimdIsa::Avx2Fma,
            numa_nodes: 1,
            pcie_lspm_warning: false,
            ioring_max_sq: 1024,
            ioring_max_cq: 1024,
            top_ram_consumers: vec![],
        };
        assert_eq!(hw.vram_ceiling_bytes(), total_vram - hw.os_vram_reserve_bytes);
        assert_eq!(hw.effective_vram_bytes(), hw.vram_ceiling_bytes());
        assert_eq!(hw.ram_ceiling_bytes(), total_ram - hw.os_ram_reserve_bytes());
        assert_eq!(hw.effective_ram_bytes(), hw.ram_ceiling_bytes());
        assert!(hw.passes_minimum_floor().is_ok());

        let low_free = HardwareProfile {
            free_vram_bytes: 5500 * MIB,
            free_ram_bytes: 3500 * MIB,
            ..hw
        };
        assert_eq!(low_free.effective_vram_bytes(), 5500 * MIB);
        assert_eq!(low_free.effective_ram_bytes(), 3500 * MIB);
        assert!(low_free.passes_minimum_floor().is_err());
    }
}
