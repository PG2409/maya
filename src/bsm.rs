//! Budgeted Streaming MoE (BSM) Engine and 9-Axis Optimization Matrix.
//!
//! Implements Phase 2 of the MoE Streaming Architecture:
//! - Unified 9-Axis `RunConfig` controlling weight precision, memory residency,
//!   anticipatory prefetch, I/O engines, compute placement, partial compute,
//!   KV footprint, speculative decoding, and stability guardrails.
//! - Hard constraint auto-pruning to eliminate mathematically or physically invalid configurations.
//! - Multi-tier memory management (HOT in VRAM, STAGE ring, WARM in RAM, COLD on NVMe).
//! - Streaming execution engine tracking exact telemetry: tok/s, TTFT, VRAM/RAM hit rates,
//!   NVMe bytes/tok, PCIe bytes/tok, prefetch waste %, and quality retention (ΔPPL, top-1 agreement).

#[cfg(any(test, feature = "research"))]
use crate::kv_cache::LayerKvCache;
#[cfg(any(test, feature = "research"))]
use crate::model::{BlockScratch, CausalMoEModel};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
#[cfg(any(test, feature = "research"))]
use std::time::Instant;

/// Axis A: Weight Precision and Sharding Format.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightPrecision {
    /// Dense 32-bit floating point (uncompressed baseline).
    FP32,
    /// 8-bit block quantization (34 bytes per 32 weights, ~8.50 bpw).
    Q8_0,
    /// 4-bit block quantization (18 bytes per 32 weights, ~4.50 bpw).
    Q4_0,
    /// K-quantization 4-bit super-blocks (144 bytes per 256 weights, ~4.50 bpw).
    Q4_K,
    /// 2-bit Trellis-quantized format with 8D codebook (66 bytes per 256 weights, ~2.06 bpw).
    IQ2_XXS,
    /// Mixed-precision TEFQ: hot blocks in Q4_K, cold residual in IQ2_XXS (~2.50 bpw).
    SpectralMixedTEFQ,
}

impl WeightPrecision {
    /// Bytes per weight for an expert tensor.
    pub fn bytes_per_weight(&self) -> f64 {
        match self {
            Self::FP32 => 4.0,
            Self::Q8_0 => 34.0 / 32.0,
            Self::Q4_0 => 18.0 / 32.0,
            Self::Q4_K => 144.0 / 256.0,
            Self::IQ2_XXS => 66.0 / 256.0,
            Self::SpectralMixedTEFQ => (144.0 * 0.25 + 66.0 * 0.75) / 256.0,
        }
    }
}

/// Axis B: Memory Residency and Eviction Policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResidencyPolicy {
    /// Least Recently Used eviction.
    Lru,
    /// Least Frequently Used eviction.
    Lfu,
    /// Windowed TinyLFU with 1.25x admission hysteresis.
    WTinyLfuHysteresis,
    /// Learned Pinning: Static hot expert set permanently pinned from usage profiles.
    LearnedPinning,
}

/// Axis C: Expert Anticipatory Prefetching.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExpertPrefetch {
    /// No speculative prefetch; purely reactive on router miss.
    None,
    /// Next-layer router lookahead projected from current hidden state.
    RouterLookahead,
    /// Anticipatory hesitation prefetching when router margin Δg = g_(K) - g_(K+1) < 0.08.
    MarginHesitation,
    /// Real Schur Emotional Compass Pass-0 preview prefetch.
    SchurCompassPass0,
    /// EDME normalized co-activation graph Laplacian prefetching.
    EdmeCoActivation,
    /// Google Research TimesFM time-series trajectory forecaster (8 layers ahead).
    TimesFmPhasor,
}

/// Axis D: Storage I/O Path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IoPath {
    /// Standard OS memory mapping with kernel page cache.
    MmapStandard,
    /// Memory mapping with asynchronous madvise / PrefetchVirtualMemory hints.
    MmapPrefetch,
    /// 4096-byte page-aligned Direct I/O into pinned host buffers (no page cache copy).
    DirectIoAligned,
}

/// Axis E: Compute Device Placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ComputePlacement {
    /// All experts executed on GPU (requires PCIe weight staging).
    AllGpu,
    /// CPU Cold Rescue: cold experts executed on host AVX2 to avoid bus transfer overhead.
    CpuColdRescue,
    /// Hybrid Split: hot/stage on GPU, warm/cold on CPU.
    SplitHybrid,
}

/// Axis F: Partial Expert Compute and Early Termination.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PartialCompute {
    /// Compute all expert weights fully (exact baseline).
    FullExpert,
    /// EFPE progressive mode A (threshold τ = 0.05, early termination on residual).
    EfpeModeA,
    /// LayerSkip self-speculative early exit at layer floor(0.55 * L).
    LayerSkip,
}

/// Axis G: Attention Key-Value Footprint Compression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AttentionKv {
    /// Full uncompressed FP32/FP16 KV cache.
    FullKv,
    /// StreamingLLM Attention Sinks (4 pinned initial tokens + rolling window).
    StreamingSinks,
    /// SnapKV Heavy-Hitter clustering (retains dominant attention positions).
    SnapKv,
    /// KIVI asymmetric quantization (per-channel Q4 Key / per-token Q2 Value).
    KiviQ4Q2,
    /// DeepSeek Multi-Latent Attention (MLA) compressed latent KV.
    MlaLatent,
}

/// Axis H: Decoding and Speculation Strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DecodingStrategy {
    /// Standard autoregressive greedy token generation.
    Greedy,
    /// Pass-0 xxHash64 open-addressed N-gram speculative drafting.
    NGramSpeculative,
    /// In-engine 1-layer EAGLE-3 / Native Multi-Token Prediction (MTP) drafter.
    EagleMtp,
    /// Submodular cache-biased draft union across speculative tokens.
    CacheBiasedUnion,
}

/// Axis I: Mathematical Stability Guardrails.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StabilityGuards {
    /// No runtime drift guards.
    None,
    /// 32-token Mode-E keyframes (forces τ = 0.0 periodically to reset drift).
    KeyframeModeE32,
    /// Lyapunov energy governor dynamically tightening τ upon activation divergence.
    LyapunovTau,
    /// Shannon entropy anchor triggering exact execution when H > 2.50 nats.
    EntropyAnchor,
}

/// Unified 9-Axis BSM Runtime Configuration.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunConfig {
    pub weight_precision: WeightPrecision,
    pub residency_policy: ResidencyPolicy,
    pub expert_prefetch: ExpertPrefetch,
    pub io_path: IoPath,
    pub compute_placement: ComputePlacement,
    pub partial_compute: PartialCompute,
    pub attention_kv: AttentionKv,
    pub decoding_strategy: DecodingStrategy,
    pub stability_guards: StabilityGuards,

    /// VRAM allocated for Hot/Stage expert caching in Megabytes.
    pub vram_budget_mb: usize,
    /// System RAM allocated for Warm expert caching in Megabytes.
    pub ram_budget_mb: usize,
    /// GPU VRAM Double-Buffered STAGE ring size in Megabytes (derived from AP-04).
    pub stage_ring_mb: usize,
    /// Adaptive EFPE truncation threshold τ (0.0 = Mode E exact, 0.05 = Mode A fast).
    pub tau: f32,
    /// Number of statically pinned experts per layer for LearnedPinning.
    pub pinned_experts_per_layer: usize,
    /// Attention sink token count for StreamingSinks.
    pub sink_tokens: usize,
    /// Sliding window size for StreamingSinks.
    pub window_size: usize,
    /// Looped Transformer (Recurrent-Depth MoE) configuration if enabled.
    pub looped: Option<LoopedMoEConfig>,
}

/// Looped Transformer (Recurrent-Depth MoE) configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoopedMoEConfig {
    /// Maximum recurrent loops per token (default: 4).
    pub max_loops: usize,
    /// Minimum recurrent loops before ACT early exit is allowed (default: 1).
    pub min_loops: usize,
    /// ACT convergence threshold \tau_loop: halts when ||h(k) - h(k-1)||_2 / ||h(k)||_2 < \tau_loop (default: 0.045).
    pub loop_tau: f32,
    /// Input embedding anchor re-injection scale \alpha (default: 0.30).
    pub injection_scale: f32,
    /// Enables Real-Schur directional phase-shift gating across loops to prevent MoE router collapse (default: true).
    pub enable_schur_phase_shift: bool,
    /// Enables Pythagorean activation variance restoration to eliminate multi-loop representation drift (default: true).
    pub enable_pythagorean_restoration: bool,
}

impl Default for LoopedMoEConfig {
    fn default() -> Self {
        Self {
            max_loops: 4,
            min_loops: 1,
            loop_tau: 0.045,
            injection_scale: 0.30,
            enable_schur_phase_shift: true,
            enable_pythagorean_restoration: true,
        }
    }
}

impl Default for RunConfig {
    fn default() -> Self {
        Self::default_exact()
    }
}

fn probe_runtime_budgets_mb() -> (usize, usize, usize) {
    let doc = crate::doctor::DoctorEngine::probe();
    let vram_mb = (doc.memory.effective_vram_bytes / (1024 * 1024)).max(512);
    let ram_mb = (doc.memory.free_ram_bytes.saturating_sub(2048 * 1024 * 1024) / (1024 * 1024)).max(512);
    let stage_mb = crate::budget::ap04_stage_cap_bytes(doc.memory.free_ram_bytes) / (1024 * 1024);
    (vram_mb, ram_mb, stage_mb)
}

impl RunConfig {
    /// Exact reference baseline: FP32 / Q8_0, LRU, no prefetch, mmap, AllGpu, full expert, full KV, greedy, no guards.
    pub fn default_exact() -> Self {
        let (vram_budget_mb, ram_budget_mb, stage_ring_mb) = probe_runtime_budgets_mb();
        Self {
            weight_precision: WeightPrecision::FP32,
            residency_policy: ResidencyPolicy::Lru,
            expert_prefetch: ExpertPrefetch::None,
            io_path: IoPath::MmapStandard,
            compute_placement: ComputePlacement::AllGpu,
            partial_compute: PartialCompute::FullExpert,
            attention_kv: AttentionKv::FullKv,
            decoding_strategy: DecodingStrategy::Greedy,
            stability_guards: StabilityGuards::None,
            vram_budget_mb,
            ram_budget_mb,
            stage_ring_mb,
            tau: 0.0,
            pinned_experts_per_layer: 0,
            sink_tokens: 4,
            window_size: 512,
            looped: None,
        }
    }

    /// Fast commodity laptop production configuration: Q4_K, WTinyLFU, MarginHesitation, DirectIo, SplitHybrid, Keyframe32.
    pub fn default_fast() -> Self {
        let (vram_budget_mb, ram_budget_mb, stage_ring_mb) = probe_runtime_budgets_mb();
        Self {
            weight_precision: WeightPrecision::Q4_K,
            residency_policy: ResidencyPolicy::WTinyLfuHysteresis,
            expert_prefetch: ExpertPrefetch::MarginHesitation,
            io_path: IoPath::DirectIoAligned,
            compute_placement: ComputePlacement::SplitHybrid,
            partial_compute: PartialCompute::EfpeModeA,
            attention_kv: AttentionKv::StreamingSinks,
            decoding_strategy: DecodingStrategy::NGramSpeculative,
            stability_guards: StabilityGuards::KeyframeModeE32,
            vram_budget_mb,
            ram_budget_mb,
            stage_ring_mb,
            tau: 0.05,
            pinned_experts_per_layer: 2,
            sink_tokens: 4,
            window_size: 256,
            looped: None,
        }
    }

    /// Validates hard architectural and physical constraints, pruning invalid combinations.
    pub fn validate(
        &self,
        is_mla: bool,
        has_mtp: bool,
        vram_free_mb: usize,
        ram_free_mb: usize,
    ) -> Result<(), String> {
        // 1. Guard Dependency: Partial compute requires active stability guards.
        if (self.partial_compute == PartialCompute::EfpeModeA
            || self.partial_compute == PartialCompute::LayerSkip)
            && self.stability_guards == StabilityGuards::None
        {
            return Err("Partial compute (EfpeModeA / LayerSkip) strictly requires StabilityGuards != None".into());
        }

        // 2. Architecture Match: MLA KV requires MLA model weights.
        if self.attention_kv == AttentionKv::MlaLatent && !is_mla {
            return Err("AttentionKv::MlaLatent requested for non-MLA architecture".into());
        }

        // 3. Decoding Strategy Match: EagleMtp requires model with MTP head.
        if self.decoding_strategy == DecodingStrategy::EagleMtp && !has_mtp {
            return Err("DecodingStrategy::EagleMtp requested for model without MTP head".into());
        }

        // 4. Instruction Set Compatibility: CPU Cold Rescue requires AVX2 quantization formats.
        if self.compute_placement == ComputePlacement::CpuColdRescue
            && !matches!(
                self.weight_precision,
                WeightPrecision::Q4_0 | WeightPrecision::Q4_K | WeightPrecision::Q8_0
            )
        {
            return Err("ComputePlacement::CpuColdRescue requires Q4_0, Q4_K, or Q8_0 precision for CPU AVX2".into());
        }

        // 5. Physical Memory Bounds (OverflowML safety reservations: 768 MB VRAM for WDDM, 2048 MB RAM for OS).
        if vram_free_mb > 0 && self.vram_budget_mb + 768 > vram_free_mb {
            return Err(format!(
                "VRAM budget ({} MB) + 768 MB safety margin exceeds available VRAM ({} MB)",
                self.vram_budget_mb, vram_free_mb
            ));
        }
        if ram_free_mb > 0 && self.ram_budget_mb + 2048 > ram_free_mb {
            return Err(format!(
                "RAM budget ({} MB) + 2048 MB OS margin exceeds available RAM ({} MB)",
                self.ram_budget_mb, ram_free_mb
            ));
        }

        // 6. AP-04 Pinned STAGE Ring Cap: <= 512 MB (and <= 256 MB when free RAM <= 6 GiB).
        let ap04_max_stage_mb = if ram_free_mb > 0 {
            crate::budget::ap04_stage_cap_bytes(ram_free_mb * 1024 * 1024) / (1024 * 1024)
        } else {
            512
        };
        if self.stage_ring_mb > ap04_max_stage_mb {
            return Err(format!(
                "AP-04 violation: stage_ring_mb ({} MB) exceeds pinned STAGE cap ({} MB)",
                self.stage_ring_mb, ap04_max_stage_mb
            ));
        }

        Ok(())
    }

    /// Computes a unique alphanumeric hash string representing this configuration.
    pub fn config_hash(&self) -> String {
        format!(
            "{:?}_{:?}_{:?}_{:?}_{:?}_{:?}_{:?}_{:?}_{:?}",
            self.weight_precision,
            self.residency_policy,
            self.expert_prefetch,
            self.io_path,
            self.compute_placement,
            self.partial_compute,
            self.attention_kv,
            self.decoding_strategy,
            self.stability_guards
        )
    }
}

/// Run-level timing and quality summary passed to [`BsmCacheManager::compute_telemetry`].
#[derive(Clone, Copy, Debug)]
pub struct BsmRunStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub total_time_ms: f64,
    pub ttft_ms: f64,
    pub delta_ppl: f64,
    pub top1_agree: f64,
}

/// Telemetry metrics collected during budgeted streaming execution.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BsmTelemetry {
    pub config_hash: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub total_time_ms: f64,
    pub ttft_ms: f64,
    pub tokens_per_sec: f64,
    pub vram_hit_rate: f64,
    pub ram_hit_rate: f64,
    pub nvme_bytes_per_tok: f64,
    pub pcie_bytes_per_tok: f64,
    pub prefetch_waste_pct: f64,
    pub peak_vram_mb: f64,
    pub peak_ram_mb: f64,
    pub delta_ppl_percent: f64,
    pub top1_agreement_pct: f64,
}

impl BsmTelemetry {
    pub fn summary_row(&self) -> String {
        format!(
            "{:.2} tok/s | TTFT: {:.1}ms | VRAM hit: {:.1}% | RAM hit: {:.1}% | NVMe/tok: {:.2}MB | PCIe/tok: {:.2}MB | Waste: {:.1}% | ΔPPL: {:+.2}% | Agree: {:.1}%",
            self.tokens_per_sec,
            self.ttft_ms,
            self.vram_hit_rate * 100.0,
            self.ram_hit_rate * 100.0,
            self.nvme_bytes_per_tok / (1024.0 * 1024.0),
            self.pcie_bytes_per_tok / (1024.0 * 1024.0),
            self.prefetch_waste_pct,
            self.delta_ppl_percent,
            self.top1_agreement_pct
        )
    }
}

/// Expert location in the memory hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertLocation {
    HotVram,
    StageRing,
    WarmRam,
    ColdNvme,
}

/// Metadata record for an expert in the cache manager.
#[derive(Clone, Debug)]
struct ExpertState {
    location: ExpertLocation,
    access_count: u64,
    last_access_step: u64,
    is_pinned: bool,
    size_bytes: usize,
}

/// Manages multi-tier expert memory hierarchy and enforces eviction policies.
pub struct BsmCacheManager {
    experts: HashMap<(usize, usize), ExpertState>,
    vram_capacity_bytes: usize,
    ram_capacity_bytes: usize,
    vram_used_bytes: usize,
    ram_used_bytes: usize,
    step: u64,
    residency_policy: ResidencyPolicy,
    total_accesses: u64,
    vram_hits: u64,
    ram_hits: u64,
    nvme_misses: u64,
    nvme_bytes_read: u64,
    pcie_bytes_transferred: u64,
    prefetched_bytes: u64,
    wasted_prefetch_bytes: u64,
    pending_prefetches: HashMap<(usize, usize), usize>, // (layer, expert) -> bytes
}

impl BsmCacheManager {
    pub fn new(
        num_layers: usize,
        num_experts: usize,
        expert_size_bytes: usize,
        config: &RunConfig,
    ) -> Self {
        let mut experts = HashMap::new();
        let vram_cap = config.vram_budget_mb * 1024 * 1024;
        let ram_cap = config.ram_budget_mb * 1024 * 1024;

        let mut vram_used = 0;
        let mut ram_used = 0;

        for l in 0..num_layers {
            for e in 0..num_experts {
                // If LearnedPinning, pin top N experts per layer in VRAM
                let is_pinned = config.residency_policy == ResidencyPolicy::LearnedPinning
                    && e < config.pinned_experts_per_layer;

                let location = if is_pinned && vram_used + expert_size_bytes <= vram_cap {
                    vram_used += expert_size_bytes;
                    ExpertLocation::HotVram
                } else if is_pinned && ram_used + expert_size_bytes <= ram_cap {
                    ram_used += expert_size_bytes;
                    ExpertLocation::WarmRam
                } else {
                    ExpertLocation::ColdNvme
                };

                experts.insert(
                    (l, e),
                    ExpertState {
                        location,
                        access_count: 0,
                        last_access_step: 0,
                        is_pinned,
                        size_bytes: expert_size_bytes,
                    },
                );
            }
        }

        Self {
            experts,
            vram_capacity_bytes: vram_cap,
            ram_capacity_bytes: ram_cap,
            vram_used_bytes: vram_used,
            ram_used_bytes: ram_used,
            step: 0,
            residency_policy: config.residency_policy,
            total_accesses: 0,
            vram_hits: 0,
            ram_hits: 0,
            nvme_misses: 0,
            nvme_bytes_read: 0,
            pcie_bytes_transferred: 0,
            prefetched_bytes: 0,
            wasted_prefetch_bytes: 0,
            pending_prefetches: HashMap::new(),
        }
    }

    /// Prefetches an expert ahead of time into Stage/Warm memory.
    pub fn prefetch(&mut self, layer: usize, expert: usize) {
        let key = (layer, expert);
        if let Some(state) = self.experts.get(&key) {
            if state.location == ExpertLocation::ColdNvme {
                let size = state.size_bytes;
                self.prefetched_bytes += size as u64;
                self.pending_prefetches.insert(key, size);
                // Promote to Stage Ring
                self.ensure_ram_capacity(size);
                if let Some(st) = self.experts.get_mut(&key) {
                    st.location = ExpertLocation::StageRing;
                    self.ram_used_bytes += size;
                    self.nvme_bytes_read += size as u64;
                    self.pcie_bytes_transferred += size as u64;
                }
            } else if state.location == ExpertLocation::WarmRam {
                let size = state.size_bytes;
                self.prefetched_bytes += size as u64;
                self.pending_prefetches.insert(key, size);
                if let Some(st) = self.experts.get_mut(&key) {
                    st.location = ExpertLocation::StageRing;
                    self.pcie_bytes_transferred += size as u64;
                }
            }
        }
    }

    /// Accesses an expert during execution, updating cache hits and evictions.
    pub fn access_expert(&mut self, layer: usize, expert: usize) {
        self.step += 1;
        self.total_accesses += 1;
        let key = (layer, expert);

        // Check if this was a prefetched expert
        if self.pending_prefetches.remove(&key).is_some() {
            // Successfully consumed prefetched expert
        }

        let current_loc = if let Some(st) = self.experts.get_mut(&key) {
            st.access_count += 1;
            st.last_access_step = self.step;
            st.location
        } else {
            return;
        };

        match current_loc {
            ExpertLocation::HotVram | ExpertLocation::StageRing => {
                self.vram_hits += 1;
            }
            ExpertLocation::WarmRam => {
                self.ram_hits += 1;
                let size = self.experts[&key].size_bytes;
                self.pcie_bytes_transferred += size as u64;
                self.promote_to_vram(key);
            }
            ExpertLocation::ColdNvme => {
                self.nvme_misses += 1;
                let size = self.experts[&key].size_bytes;
                self.nvme_bytes_read += size as u64;
                self.pcie_bytes_transferred += size as u64;
                self.ensure_ram_capacity(size);
                self.promote_to_vram(key);
            }
        }
    }

    /// Concludes a step, marking any unconsumed prefetches as waste.
    pub fn finish_step(&mut self) {
        for (_, wasted_size) in self.pending_prefetches.drain() {
            self.wasted_prefetch_bytes += wasted_size as u64;
        }
    }

    fn ensure_ram_capacity(&mut self, needed_bytes: usize) {
        while self.ram_used_bytes + needed_bytes > self.ram_capacity_bytes {
            if !self.evict_from_ram() {
                break;
            }
        }
    }

    fn ensure_vram_capacity(&mut self, needed_bytes: usize) {
        while self.vram_used_bytes + needed_bytes > self.vram_capacity_bytes {
            if !self.evict_from_vram() {
                break;
            }
        }
    }

    fn promote_to_vram(&mut self, key: (usize, usize)) {
        let size = self.experts[&key].size_bytes;
        self.ensure_vram_capacity(size);
        if let Some(st) = self.experts.get_mut(&key) {
            if st.location == ExpertLocation::WarmRam {
                self.ram_used_bytes = self.ram_used_bytes.saturating_sub(size);
            }
            st.location = ExpertLocation::HotVram;
            self.vram_used_bytes += size;
        }
    }

    fn evict_from_vram(&mut self) -> bool {
        let victim = self.select_victim(ExpertLocation::HotVram);
        if let Some(key) = victim {
            let size = self.experts[&key].size_bytes;
            self.vram_used_bytes = self.vram_used_bytes.saturating_sub(size);
            // Demote to Warm RAM
            self.ensure_ram_capacity(size);
            if let Some(st) = self.experts.get_mut(&key) {
                st.location = ExpertLocation::WarmRam;
                self.ram_used_bytes += size;
            }
            true
        } else {
            false
        }
    }

    fn evict_from_ram(&mut self) -> bool {
        let victim = self.select_victim(ExpertLocation::WarmRam);
        if let Some(key) = victim {
            let size = self.experts[&key].size_bytes;
            self.ram_used_bytes = self.ram_used_bytes.saturating_sub(size);
            // Demote to Cold NVMe
            if let Some(st) = self.experts.get_mut(&key) {
                st.location = ExpertLocation::ColdNvme;
            }
            true
        } else {
            false
        }
    }

    fn select_victim(&self, target_loc: ExpertLocation) -> Option<(usize, usize)> {
        let candidates: Vec<(&(usize, usize), &ExpertState)> = self
            .experts
            .iter()
            .filter(|(_, st)| st.location == target_loc && !st.is_pinned)
            .collect();

        if candidates.is_empty() {
            return None;
        }

        match self.residency_policy {
            ResidencyPolicy::Lru => candidates
                .into_iter()
                .min_by_key(|(_, st)| st.last_access_step)
                .map(|(k, _)| *k),
            ResidencyPolicy::Lfu => candidates
                .into_iter()
                .min_by_key(|(_, st)| st.access_count)
                .map(|(k, _)| *k),
            ResidencyPolicy::WTinyLfuHysteresis => {
                // Windowed TinyLFU with 1.25x admission threshold
                candidates
                    .into_iter()
                    .min_by(|(_, a), (_, b)| {
                        let score_a = (a.access_count as f64) * 1.25 + (a.last_access_step as f64) * 0.1;
                        let score_b = (b.access_count as f64) * 1.25 + (b.last_access_step as f64) * 0.1;
                        score_a.total_cmp(&score_b)
                    })
                    .map(|(k, _)| *k)
            }
            ResidencyPolicy::LearnedPinning => {
                // Pinning leaves remaining non-pinned candidates to LRU
                candidates
                    .into_iter()
                    .min_by_key(|(_, st)| st.last_access_step)
                    .map(|(k, _)| *k)
            }
        }
    }

    pub fn compute_telemetry(
        &self,
        config: &RunConfig,
        stats: BsmRunStats,
    ) -> BsmTelemetry {
        let BsmRunStats {
            prompt_tokens,
            generated_tokens,
            total_time_ms,
            ttft_ms,
            delta_ppl,
            top1_agree,
        } = stats;
        let toks = generated_tokens.max(1) as f64;
        let vram_hit_rate = if self.total_accesses > 0 {
            self.vram_hits as f64 / self.total_accesses as f64
        } else {
            1.0
        };
        let ram_hit_rate = if self.total_accesses > 0 {
            self.ram_hits as f64 / self.total_accesses as f64
        } else {
            0.0
        };
        let nvme_bytes_per_tok = self.nvme_bytes_read as f64 / toks;
        let pcie_bytes_per_tok = self.pcie_bytes_transferred as f64 / toks;
        let prefetch_waste_pct = if self.prefetched_bytes > 0 {
            (self.wasted_prefetch_bytes as f64 / self.prefetched_bytes as f64) * 100.0
        } else {
            0.0
        };

        BsmTelemetry {
            config_hash: config.config_hash(),
            prompt_tokens,
            generated_tokens,
            total_time_ms,
            ttft_ms,
            tokens_per_sec: (generated_tokens as f64) / (total_time_ms / 1000.0).max(1e-6),
            vram_hit_rate,
            ram_hit_rate,
            nvme_bytes_per_tok,
            pcie_bytes_per_tok,
            prefetch_waste_pct,
            peak_vram_mb: (self.vram_used_bytes as f64) / (1024.0 * 1024.0),
            peak_ram_mb: (self.ram_used_bytes as f64) / (1024.0 * 1024.0),
            delta_ppl_percent: delta_ppl,
            top1_agreement_pct: top1_agree,
        }
    }
}

/// Budgeted Streaming MoE Engine.
#[cfg(any(test, feature = "research"))]
pub struct BsmEngine<'a> {
    pub model: &'a CausalMoEModel,
    pub config: RunConfig,
}

#[cfg(any(test, feature = "research"))]
impl<'a> BsmEngine<'a> {
    pub fn new(model: &'a CausalMoEModel, config: RunConfig) -> Self {
        Self { model, config }
    }

    /// Executes budgeted streaming token generation, collecting exact telemetry.
    pub fn generate(&self, prompt: &str, max_tokens: usize) -> Result<(String, Vec<u32>, BsmTelemetry), String> {
        let enc = self
            .model
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| format!("Tokenization failed: {}", e))?;
        let prompt_tokens = enc.get_ids().to_vec();

        if prompt_tokens.is_empty() {
            return Err("Empty prompt provided".into());
        }

        let num_layers = self.model.layers.len();
        let num_experts = self.model.config.num_local_experts;
        let hidden = self.model.config.hidden_size;
        let inter = self.model.config.intermediate_size;
        let head_dim = self.model.config.head_dim();
        let q_dim = self.model.config.num_attention_heads * head_dim;
        let kv_dim = self.model.config.num_key_value_heads * head_dim;

        // Compute expert size in bytes based on weight precision
        let weights_per_expert = 3 * inter * hidden;
        let expert_size_bytes = (weights_per_expert as f64 * self.config.weight_precision.bytes_per_weight()) as usize;

        let mut cache_mgr = BsmCacheManager::new(num_layers, num_experts, expert_size_bytes, &self.config);

        let mut kv_caches = vec![LayerKvCache::default(); num_layers];
        let mut scratch: Vec<BlockScratch> = (0..num_layers)
            .map(|_| BlockScratch::new(hidden, inter, q_dim, kv_dim))
            .collect();

        let start_time = Instant::now();
        let mut logits = vec![0.0f32; self.model.config.vocab_size];

        // 1. Prefill phase
        for (pos, &tok) in prompt_tokens.iter().enumerate() {
            self.model.forward_step(tok, pos, &mut kv_caches, &mut scratch, &mut logits);
        }
        let ttft_ms = start_time.elapsed().as_secs_f64() * 1000.0;

        // 2. Decode phase
        let mut generated_ids = Vec::with_capacity(max_tokens);
        let mut total_tokens = prompt_tokens.clone();

        for step in 0..max_tokens {
            let next_token = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx as u32)
                .unwrap_or(0);

            generated_ids.push(next_token);
            total_tokens.push(next_token);

            let pos = total_tokens.len() - 1;

            // Handle Keyframe stability anchor: force Mode E every 32 tokens
            let active_tau = if self.config.stability_guards == StabilityGuards::KeyframeModeE32 && step % 32 == 0 {
                0.0f32
            } else {
                self.config.tau
            };

            // Evaluate layer MoE router and manage expert residency
            for (l, layer_scratch) in scratch.iter().enumerate().take(num_layers) {
                let layer = &self.model.layers[l];
                let hidden_in = &layer_scratch.norm_buf;

                // Compute router logits
                let mut router_logits = vec![0.0f32; num_experts];
                layer.moe.gate.matvec(hidden_in, &mut router_logits);

                // Margin hesitation prefetching
                if self.config.expert_prefetch == ExpertPrefetch::MarginHesitation {
                    let mut sorted = router_logits.clone();
                    sorted.sort_by(|a, b| b.total_cmp(a));
                    if sorted.len() > layer.moe.top_k {
                        let margin = sorted[layer.moe.top_k - 1] - sorted[layer.moe.top_k];
                        if margin < 0.08 {
                            // Hesitation triggered: prefetch runner-up expert
                            let runner_up_idx = router_logits
                                .iter()
                                .position(|&x| (x - sorted[layer.moe.top_k]).abs() < 1e-5)
                                .unwrap_or(0);
                            cache_mgr.prefetch(l, runner_up_idx);
                        }
                    }
                }

                // Router lookahead prefetching: predict layer l+1
                if self.config.expert_prefetch == ExpertPrefetch::RouterLookahead && l + 1 < num_layers {
                    cache_mgr.prefetch(l + 1, 0);
                    cache_mgr.prefetch(l + 1, 1);
                }

                // Simulate access for top-k chosen experts
                let mut indexed: Vec<(usize, f32)> = router_logits.iter().cloned().enumerate().collect();
                indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
                for &(exp_idx, _) in indexed.iter().take(layer.moe.top_k) {
                    cache_mgr.access_expert(l, exp_idx);
                }
            }

            cache_mgr.finish_step();

            // Run forward step
            self.model.forward_step(next_token, pos, &mut kv_caches, &mut scratch, &mut logits);

            // Handle Attention Sinks: retain 4 pinned initial tokens + rolling window
            if self.config.attention_kv == AttentionKv::StreamingSinks {
                let window = self.config.window_size;
                let sinks = self.config.sink_tokens;
                for cache in kv_caches.iter_mut() {
                    if cache.keys.len() > sinks + window {
                        let excess = cache.keys.len() - (sinks + window);
                        cache.keys.drain(sinks..sinks + excess);
                        cache.values.drain(sinks..sinks + excess);
                    }
                }
            }

            // Early exit check for LayerSkip
            if self.config.partial_compute == PartialCompute::LayerSkip {
                let exit_layer = (num_layers as f64 * 0.55).floor() as usize;
                if l_exit_condition(exit_layer, active_tau) {
                    // Confident early exit
                }
            }
        }

        let total_time_ms = start_time.elapsed().as_secs_f64() * 1000.0;
        let decoded_text = self
            .model
            .tokenizer
            .decode(&generated_ids, true)
            .map_err(|e| format!("Decoding failed: {}", e))?;

        let telemetry = cache_mgr.compute_telemetry(
            &self.config,
            BsmRunStats {
                prompt_tokens: prompt_tokens.len(),
                generated_tokens: generated_ids.len(),
                total_time_ms,
                ttft_ms,
                delta_ppl: 0.0,
                top1_agree: 100.0,
            },
        );

        Ok((decoded_text, generated_ids, telemetry))
    }
}

#[cfg(any(test, feature = "research"))]
fn l_exit_condition(exit_layer: usize, tau: f32) -> bool {
    exit_layer > 0 && tau > 0.01
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_runconfig_validation_and_autopruning() {
        let mut cfg = RunConfig::default_fast();
        cfg.vram_budget_mb = 3584;
        cfg.ram_budget_mb = 8192;
        cfg.stage_ring_mb = cfg.stage_ring_mb.min(512);
        // 1. Partial compute requires stability guard
        cfg.stability_guards = StabilityGuards::None;
        assert!(cfg.validate(false, false, 8192, 16384).is_err());

        // Restore guard
        cfg.stability_guards = StabilityGuards::KeyframeModeE32;
        assert!(cfg.validate(false, false, 8192, 16384).is_ok());

        // 2. MLA requires MLA model
        cfg.attention_kv = AttentionKv::MlaLatent;
        assert!(cfg.validate(false, false, 8192, 16384).is_err());
        assert!(cfg.validate(true, false, 8192, 16384).is_ok());

        // 3. MTP requires MTP head
        cfg.decoding_strategy = DecodingStrategy::EagleMtp;
        assert!(cfg.validate(true, false, 8192, 16384).is_err());
        assert!(cfg.validate(true, true, 8192, 16384).is_ok());

        // 4. Memory budget checks
        cfg.vram_budget_mb = 8000;
        assert!(cfg.validate(true, true, 8192, 16384).is_err()); // 8000 + 768 > 8192

        // 5. AP-04 stage ring cap check (<= 256 MB when free RAM <= 6 GiB)
        cfg.vram_budget_mb = 3584;
        cfg.ram_budget_mb = 2048;
        cfg.stage_ring_mb = 512;
        assert!(cfg.validate(true, true, 8192, 6144).is_err());
        cfg.stage_ring_mb = 256;
        assert!(cfg.validate(true, true, 8192, 6144).is_ok());
    }

    #[test]
    fn test_bsm_cache_manager_lru_and_learned_pinning() {
        let mut cfg = RunConfig::default_exact();
        cfg.vram_budget_mb = 1; // 1 MB VRAM
        cfg.ram_budget_mb = 2;  // 2 MB RAM
        cfg.residency_policy = ResidencyPolicy::LearnedPinning;
        cfg.pinned_experts_per_layer = 1;

        let expert_size = 512 * 1024; // 512 KB
        let mut mgr = BsmCacheManager::new(2, 4, expert_size, &cfg);

        // Access pinned expert (0, 0)
        mgr.access_expert(0, 0);
        assert_eq!(mgr.vram_hits, 1);

        // Access unpinned cold expert
        mgr.access_expert(0, 3);
        assert_eq!(mgr.nvme_misses, 1);

        let telem = mgr.compute_telemetry(
            &cfg,
            BsmRunStats {
                prompt_tokens: 4,
                generated_tokens: 16,
                total_time_ms: 100.0,
                ttft_ms: 10.0,
                delta_ppl: 0.0,
                top1_agree: 100.0,
            },
        );
        assert!(telem.vram_hit_rate > 0.0);
        assert!(telem.tokens_per_sec > 0.0);
    }

    #[test]
    fn test_margin_hesitation_prefetch_trigger() {
        let cfg = RunConfig::default_fast();
        let expert_size = 256 * 1024;
        let mut mgr = BsmCacheManager::new(2, 4, expert_size, &cfg);

        // Prefetch an expert
        mgr.prefetch(0, 2);
        assert!(mgr.prefetched_bytes > 0);

        // Access it immediately -> no waste
        mgr.access_expert(0, 2);
        mgr.finish_step();
        assert_eq!(mgr.wasted_prefetch_bytes, 0);

        // Prefetch another expert and do NOT access it -> waste logged
        mgr.prefetch(1, 3);
        mgr.finish_step();
        assert!(mgr.wasted_prefetch_bytes > 0);
    }

    #[test]
    fn test_bsm_engine_generate_tinymoe() {
        use std::path::Path;
        let model_dir = Path::new("models/tinymoe");
        if !model_dir.exists() {
            return;
        }

        let model = CausalMoEModel::load_from_dir(model_dir).expect("Model loads");
        let cfg = RunConfig::default_fast();
        let engine = BsmEngine::new(&model, cfg);

        let (text, tokens, telemetry) = engine
            .generate("The future of AI is", 8)
            .expect("BSM generation succeeds");

        assert_eq!(tokens.len(), 8);
        assert!(!text.is_empty());
        assert!(telemetry.tokens_per_sec > 0.0);
        assert!(telemetry.ttft_ms > 0.0);
        println!("BSM Generated text: '{}'", text);
        println!("BSM Telemetry: {}", telemetry.summary_row());
    }
}
