//! Memory budget calculation, constraint-based strategy planning & runtime Lyapunov error control.
//!
//! Models the 3-tier memory hierarchy (VRAM -> RAM -> NVMe SSD) for constrained inference,
//! solves the physical memory feasibility inequality, ranks execution strategy candidates,
//! and implements runtime Lyapunov error feedback (Solves R2).

use crate::doctor::{DoctorEngine, DoctorReport};
use crate::inspect::{GgufInspector, HfRemoteProbe, ModelEstimator, ModelMetadata, SafetensorsInspector};
#[cfg(any(test, feature = "research"))]
use crate::sparse::SparseManifest;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

// ==============================================================================
// 1. BASELINE MEMORY BUDGET & PARTITION (PHASE 1 COMPATIBLE)
// ==============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryBudget {
    pub vram_total: usize,
    pub vram_resident: usize,
    pub vram_expert_cache: usize,
    pub vram_scratch: usize,
    pub ram_total: usize,
    pub ram_expert_cache: usize,
    pub ram_kv_cache: usize,
    pub ssd_total: usize,
    pub experts_fit_vram: usize,
    pub experts_fit_ram: usize,
    pub single_expert_bytes: usize,
}

#[cfg(any(test, feature = "research"))]
impl MemoryBudget {
    /// Compute memory partition given hardware constraints and sparse model manifest.
    pub fn compute(
        manifest: &SparseManifest,
        vram_total: usize,
        ram_total: usize,
    ) -> Result<Self, String> {
        if vram_total == 0 || ram_total == 0 {
            return Err("VRAM and RAM capacities must be greater than zero".into());
        }

        let dim = manifest.dim;
        let hidden = manifest.hidden;
        let expert_count = manifest.experts.len();
        let top_k = manifest.top_k.max(1);

        // Determine bytes per weight according to quantization format
        let bytes_per_weight: f64 = if manifest.format.contains("q4") {
            18.0 / 32.0 // Q4_0: 18 bytes per 32 weights
        } else if manifest.format.contains("q8") {
            36.0 / 32.0 // Q8_0: 36 bytes per 32 weights
        } else {
            4.0 // FP32: 4 bytes per weight
        };

        // 1. VRAM Resident Weights: Attention + Router Gate + Base + Compass
        let attention_bytes = dim.checked_mul(dim)
            .and_then(|n| n.checked_mul(4))
            .ok_or("attention matrix dimension overflow")?;

        let gate_bytes = expert_count.checked_mul(dim)
            .and_then(|n| n.checked_mul(4))
            .ok_or("router gate dimension overflow")?;

        // Base weights (if shared base exists in SVD / NCM)
        let base_bytes = if manifest.base_w1.is_some() || manifest.base_w2.is_some() || manifest.base_w3.is_some() {
            // W1 (hidden x dim) + W2 (dim x hidden) + W3 (hidden x dim)
            (hidden * dim * 2 + dim * hidden) * 4
        } else {
            0
        };

        // Schur Compass vectors (num_compass_pairs * 2 * dim * 4 bytes)
        let compass_pairs = manifest.num_compass_pairs.unwrap_or(0);
        let compass_bytes = compass_pairs * 2 * dim * 4;

        let vram_resident = attention_bytes + gate_bytes + base_bytes + compass_bytes;

        // VRAM scratch for intermediate activations during SwiGLU computation
        let vram_scratch = (hidden * 4 * 2 + dim * 4) * top_k * 4;

        if vram_resident + vram_scratch > vram_total {
            return Err(format!(
                "Resident working set ({} MB) + scratch ({} MB) exceeds VRAM capacity ({} MB)",
                vram_resident / (1024 * 1024),
                vram_scratch / (1024 * 1024),
                vram_total / (1024 * 1024)
            ));
        }

        let vram_expert_cache = vram_total - vram_resident - vram_scratch;

        // 2. Expert Weight Size
        // Single expert = W1 (hidden x dim) + W2 (dim x hidden) + W3 (hidden x dim)
        let total_weights_per_expert = (hidden * dim * 2 + dim * hidden) as f64;
        let single_expert_bytes = (total_weights_per_expert * bytes_per_weight).ceil() as usize;

        let experts_fit_vram = vram_expert_cache.checked_div(single_expert_bytes).unwrap_or(0);

        // 3. RAM Partition: 25% for KV Cache / Context, rest for expert cache
        let ram_kv_cache = (ram_total / 4).min(8 * 1024 * 1024 * 1024);
        let ram_expert_cache = ram_total.saturating_sub(ram_kv_cache);

        let experts_fit_ram = ram_expert_cache.checked_div(single_expert_bytes).unwrap_or(0);

        // 4. SSD Total: All expert weights on disk + resident baseline
        let ssd_total = single_expert_bytes * expert_count + vram_resident;

        Ok(Self {
            vram_total,
            vram_resident,
            vram_expert_cache,
            vram_scratch,
            ram_total,
            ram_expert_cache,
            ram_kv_cache,
            ssd_total,
            experts_fit_vram,
            experts_fit_ram,
            single_expert_bytes,
        })
    }
}

// ==============================================================================
// 2. RUNTIME LYAPUNOV PRECISION CONTROLLER (PHASE 1 COMPATIBLE)
// ==============================================================================

/// Runtime Lyapunov Precision Controller tracking cumulative distortion across layers (Solves R2).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LyapunovPrecisionController {
    pub cumulative_error: f32,
    pub max_error_ceiling: f32,
    pub base_tau: f32,
}

impl LyapunovPrecisionController {
    pub fn new(base_tau: f32, max_error_ceiling: f32) -> Self {
        Self {
            cumulative_error: 0.0,
            max_error_ceiling: if max_error_ceiling <= 0.0 { 1.0 } else { max_error_ceiling },
            base_tau,
        }
    }

    /// Accumulates layer distortion: E_cum(l) = E_cum(l-1) + ||\Delta y_l||_2 / ||y_l||_2
    /// and dynamically returns tightened tau for the subsequent layer:
    /// tau_{l+1} = tau_base * max(0, 1 - E_cum(l) / E_max).
    pub fn update_and_get_tau(&mut self, delta_y_norm: f32, y_norm: f32) -> f32 {
        let relative_distortion = delta_y_norm / y_norm.max(1e-8);
        self.cumulative_error += relative_distortion;
        let error_ratio = (self.cumulative_error / self.max_error_ceiling).min(1.0);
        (self.base_tau * (1.0 - error_ratio)).max(0.0)
    }

    pub fn reset(&mut self) {
        self.cumulative_error = 0.0;
    }
}

// ==============================================================================
// 3. CONSTRAINT-BASED STRATEGY PLANNER (PHASE 11 OVERFLOWML COMPLIANT)
// ==============================================================================

/// KV cache quantization / storage dtype for metadata-driven reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvDtype {
    F32,
    F16,
    Q8_0,
    KiviQ4Q2,
}

/// Compute 4096-byte page-aligned KV cache bytes from model geometry and context length.
pub fn kv_bytes(
    layers: usize,
    kv_heads: usize,
    head_dim: usize,
    ctx: usize,
    dtype: KvDtype,
) -> usize {
    if layers == 0 || kv_heads == 0 || head_dim == 0 || ctx == 0 {
        return 0;
    }
    let total_elems = (layers as u128)
        .saturating_mul(2)
        .saturating_mul(kv_heads as u128)
        .saturating_mul(head_dim as u128)
        .saturating_mul(ctx as u128);
    let raw_bytes = match dtype {
        KvDtype::F32 => total_elems.saturating_mul(4),
        KvDtype::F16 => total_elems.saturating_mul(2),
        KvDtype::Q8_0 => total_elems,
        KvDtype::KiviQ4Q2 => total_elems.saturating_mul(3).div_ceil(8),
    };
    let aligned = raw_bytes.div_ceil(4096).saturating_mul(4096);
    aligned.min(usize::MAX as u128) as usize
}

/// Model footprint and KV geometry inputs for `ResolvedBudget`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetModelSpec {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub context_len: usize,
    pub kv_dtype: KvDtype,
    pub base_gpu_bytes: usize,
    pub total_expert_bytes: usize,
    pub host_embd_bytes: usize,
}

/// Probe-derived, metadata-driven VRAM and host RAM budget envelope.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedBudget {
    pub total_vram_bytes: usize,
    pub total_ram_bytes: usize,
    pub free_vram_bytes: usize,
    pub free_ram_bytes: usize,
    pub os_reserve_vram_bytes: usize,
    pub os_reserve_ram_bytes: usize,
    pub vram_ceiling_bytes: usize,
    pub ram_ceiling_bytes: usize,
    pub effective_vram_bytes: usize,
    pub effective_ram_bytes: usize,
    pub kv_reserve_bytes: usize,
    pub cuda_ctx_bytes: usize,
    pub landing_bytes: usize,
    pub scratch_bytes: usize,
    pub runtime_vram_buffers_bytes: usize,
    pub stage_bytes: usize,
    pub host_base_bytes: usize,
    pub host_kv_spill_bytes: usize,
    pub ram_slack_bytes: usize,
    pub hot_cap_bytes: usize,
    pub warm_cap_bytes: usize,
}

impl ResolvedBudget {
    /// Resolve a live hardware envelope without artificial CLI caps.
    pub fn resolve_envelope(
        total_vram_bytes: usize,
        free_vram_bytes: usize,
        total_ram_bytes: usize,
        free_ram_bytes: usize,
        is_wddm: bool,
        spec: &BudgetModelSpec,
    ) -> Self {
        const MIB: usize = 1024 * 1024;
        const GIB: usize = 1024 * 1024 * 1024;

        let os_reserve_vram_bytes = if is_wddm {
            sri_hal::os_reserve_vram_bytes(total_vram_bytes as u64) as usize
        } else {
            (128 * MIB).min(total_vram_bytes)
        };
        let os_reserve_ram_bytes =
            (sri_hal::os_reserve_ram_bytes(total_ram_bytes as u64) as usize).min(total_ram_bytes);

        let vram_ceiling_bytes = total_vram_bytes.saturating_sub(os_reserve_vram_bytes);
        let ram_ceiling_bytes = total_ram_bytes.saturating_sub(os_reserve_ram_bytes);
        let effective_vram_bytes = free_vram_bytes.min(vram_ceiling_bytes);
        let effective_ram_bytes = free_ram_bytes.min(ram_ceiling_bytes);

        let kv_reserve_bytes = kv_bytes(
            spec.num_layers,
            spec.num_kv_heads,
            spec.head_dim,
            spec.context_len,
            spec.kv_dtype,
        );

        let scale_vram = |nominal: usize| -> usize {
            if effective_vram_bytes >= GIB {
                nominal
            } else {
                ((nominal as u128 * effective_vram_bytes as u128) / GIB as u128) as usize
            }
        };

        let cuda_ctx_bytes = if effective_vram_bytes > 0 {
            scale_vram(320 * MIB)
        } else {
            0
        };
        let scratch_bytes = scale_vram(64 * MIB);

        let direct_fit = effective_vram_bytes
            >= spec
                .base_gpu_bytes
                .saturating_add(spec.total_expert_bytes)
                .saturating_add(kv_reserve_bytes)
                .saturating_add(cuda_ctx_bytes)
                .saturating_add(scratch_bytes);

        let landing_bytes = if direct_fit || effective_vram_bytes == 0 {
            0
        } else {
            scale_vram(128 * MIB)
        };
        let stage_bytes = if direct_fit {
            0
        } else {
            ap04_stage_cap_bytes(free_ram_bytes).min(effective_ram_bytes / 4)
        };

        let runtime_vram_buffers_bytes = kv_reserve_bytes
            .saturating_add(cuda_ctx_bytes)
            .saturating_add(landing_bytes)
            .saturating_add(scratch_bytes);
        let hot_cap_bytes = effective_vram_bytes
            .saturating_sub(spec.base_gpu_bytes.saturating_add(runtime_vram_buffers_bytes));

        let raw_host_base = (192 * MIB).saturating_add(spec.host_embd_bytes);
        let host_base_bytes = if effective_ram_bytes >= GIB {
            raw_host_base.min(effective_ram_bytes / 2)
        } else {
            raw_host_base.min(effective_ram_bytes / 4)
        };
        let host_kv_spill_bytes = 0;
        let ram_slack_bytes = if effective_ram_bytes >= 2 * GIB {
            512 * MIB
        } else {
            ((512 * MIB as u128 * effective_ram_bytes as u128) / (2 * GIB as u128)) as usize
        };
        let warm_cap_bytes = effective_ram_bytes.saturating_sub(
            host_base_bytes
                .saturating_add(stage_bytes)
                .saturating_add(host_kv_spill_bytes)
                .saturating_add(ram_slack_bytes),
        );

        Self {
            total_vram_bytes,
            total_ram_bytes,
            free_vram_bytes,
            free_ram_bytes,
            os_reserve_vram_bytes,
            os_reserve_ram_bytes,
            vram_ceiling_bytes,
            ram_ceiling_bytes,
            effective_vram_bytes,
            effective_ram_bytes,
            kv_reserve_bytes,
            cuda_ctx_bytes,
            landing_bytes,
            scratch_bytes,
            runtime_vram_buffers_bytes,
            stage_bytes,
            host_base_bytes,
            host_kv_spill_bytes,
            ram_slack_bytes,
            hot_cap_bytes,
            warm_cap_bytes,
        }
    }

    /// Resolve budget from probed `HardwareInfo` with optional explicit `--vram-cap-mb` / `--ram-cap-mb`.
    pub fn resolve_with_caps(
        hw: &HardwareInfo,
        spec: &BudgetModelSpec,
        vram_cap_mb: Option<usize>,
        ram_cap_mb: Option<usize>,
    ) -> Self {
        const MIB: usize = 1024 * 1024;
        let mut budget = Self::resolve_envelope(
            hw.vram_total_bytes,
            hw.vram_free_bytes,
            hw.ram_total_bytes,
            hw.ram_free_bytes,
            hw.is_wddm,
            spec,
        );

        if let Some(mb) = vram_cap_mb {
            let cap_bytes = mb.saturating_mul(MIB);
            budget.os_reserve_vram_bytes = 0;
            budget.vram_ceiling_bytes = cap_bytes.min(hw.vram_total_bytes);
            budget.effective_vram_bytes = cap_bytes.min(hw.vram_free_bytes);
            budget.cuda_ctx_bytes = 0;
            budget.runtime_vram_buffers_bytes = budget
                .kv_reserve_bytes
                .saturating_add(budget.landing_bytes)
                .saturating_add(budget.scratch_bytes);
            budget.hot_cap_bytes = budget.effective_vram_bytes.saturating_sub(
                spec.base_gpu_bytes
                    .saturating_add(budget.runtime_vram_buffers_bytes),
            );
        }

        if let Some(mb) = ram_cap_mb {
            let cap_bytes = mb.saturating_mul(MIB);
            budget.os_reserve_ram_bytes = 0;
            budget.ram_ceiling_bytes = cap_bytes.min(hw.ram_total_bytes);
            budget.effective_ram_bytes = cap_bytes.min(hw.ram_free_bytes);
            budget.host_base_bytes = 0;
            budget.host_kv_spill_bytes = 0;
            budget.ram_slack_bytes = 0;
            budget.warm_cap_bytes = budget.effective_ram_bytes;
        }

        budget
    }

    /// Live available host RAM respecting `os_ram_reserve_bytes` (which is 0 under `--ram-cap-mb`).
    pub fn available_ram_bytes(hw: &HardwareInfo) -> usize {
        let ram_ceiling = hw.ram_total_bytes.saturating_sub(hw.os_ram_reserve_bytes);
        hw.ram_free_bytes.min(ram_ceiling)
    }

    /// Host runtime RAM baseline (process base + host embeddings + KV reservation).
    pub fn host_runtime_ram_bytes(&self) -> usize {
        self.host_base_bytes.saturating_add(self.kv_reserve_bytes)
    }
}

/// Infer `(num_kv_heads, head_dim)` from `ModelMetadata` (MHA, GQA, MQA, MLA).
pub fn infer_kv_geometry(meta: &ModelMetadata) -> (usize, usize) {
    let explicit_head_dim = meta.head_dim.filter(|&d| d > 0);
    match &meta.attention_type {
        crate::inspect::AttentionType::MHA { num_heads } => {
            let heads = (*num_heads).max(1);
            let head_dim = explicit_head_dim.unwrap_or_else(|| (meta.hidden_dim / heads).max(1));
            (heads, head_dim)
        }
        crate::inspect::AttentionType::GQA {
            num_query_heads,
            num_kv_heads,
        } => {
            let kv_heads = (*num_kv_heads).max(1);
            let head_dim = explicit_head_dim.unwrap_or_else(|| {
                let k_proj_dim = meta
                    .tensors
                    .iter()
                    .find(|t| t.name.ends_with("attn_k.weight") && t.shape.len() == 2)
                    .map(|t| {
                        if t.shape[0] == meta.hidden_dim && t.shape[1] != meta.hidden_dim {
                            t.shape[1]
                        } else {
                            t.shape[0]
                        }
                    });
                match k_proj_dim {
                    Some(k_out) if k_out >= kv_heads => (k_out / kv_heads).max(1),
                    _ => (meta.hidden_dim / (*num_query_heads).max(1)).max(1),
                }
            });
            (kv_heads, head_dim)
        }
        crate::inspect::AttentionType::MQA { num_query_heads } => {
            let head_dim = explicit_head_dim
                .unwrap_or_else(|| (meta.hidden_dim / (*num_query_heads).max(1)).max(1));
            (1, head_dim)
        }
        crate::inspect::AttentionType::MLA {
            kv_lora_rank,
            qk_rope_head_dim,
            ..
        } => (1, kv_lora_rank.saturating_add(*qk_rope_head_dim).max(1)),
    }
}

/// Hardware profile input for constraint evaluation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub vram_total_bytes: usize,
    pub vram_free_bytes: usize,
    pub ram_total_bytes: usize,
    pub ram_free_bytes: usize,
    pub wddm_reserve_bytes: usize,
    #[serde(default)]
    pub os_ram_reserve_bytes: usize,
    pub pcie_bandwidth_gbps: f32,
    pub is_wddm: bool,
}

impl From<&DoctorReport> for HardwareInfo {
    fn from(d: &DoctorReport) -> Self {
        Self {
            vram_total_bytes: d.memory.total_vram_bytes,
            vram_free_bytes: d.memory.free_vram_bytes,
            ram_total_bytes: d.memory.total_ram_bytes,
            ram_free_bytes: d.memory.free_ram_bytes,
            wddm_reserve_bytes: d.memory.wddm_reserve_bytes,
            os_ram_reserve_bytes: d.memory.os_ram_reserve_bytes,
            pcie_bandwidth_gbps: d.io.estimated_pcie_bandwidth_gbps,
            is_wddm: d.is_wddm,
        }
    }
}

/// Execution candidate evaluated by the constraint planner.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StrategyCandidate {
    pub id: String,
    pub name: String,
    pub quant_format: String,
    pub placement_mode: String,
    pub vram_required_bytes: usize,
    pub ram_required_bytes: usize,
    pub estimated_tokens_per_sec: f32,
    pub speed_score: f32,
    pub memory_headroom_mb: i64,
    pub quality_score: f32,
    pub is_feasible: bool,
    pub rejection_reason: Option<String>,
}

/// Complete plan result showing selected and rejected candidates with explanations.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanResult {
    pub model_id: String,
    pub total_parameters: u64,
    pub hardware: HardwareInfo,
    pub feasible: bool,
    pub selected_strategy: Option<StrategyCandidate>,
    pub candidates: Vec<StrategyCandidate>,
    pub rejected_strategies: Vec<(String, String)>,
}

/// Fast feasibility result for `sri can-run`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CanRunResult {
    pub can_run: bool,
    pub model_id: String,
    pub total_parameters: u64,
    pub recommended_strategy: Option<String>,
    pub limiting_factor: Option<String>,
    pub vram_headroom_mb: i64,
    pub ram_headroom_mb: i64,
}

/// Computes the AP-04 page-aligned pinned host STAGE ring cap in bytes:
/// `min(512 MiB, 0.08 * free_ram)`, clamped to `<= 256 MiB` when `free_ram <= 6 GiB`.
pub(crate) fn ap04_stage_cap_bytes(free_ram_bytes: usize) -> usize {
    let eight_pct = ((free_ram_bytes as f64) * 0.08) as usize;
    let hard = if free_ram_bytes <= 6 * 1024 * 1024 * 1024 {
        256 * 1024 * 1024
    } else {
        512 * 1024 * 1024
    };
    ((eight_pct.min(hard)) / 4096) * 4096
}

pub struct ConstraintStrategyPlanner;

impl ConstraintStrategyPlanner {
    /// Plan execution strategy by evaluating all candidate strategies against physical hardware.
    pub fn plan(meta: &ModelMetadata, hw: &HardwareInfo) -> PlanResult {
        let est = ModelEstimator::estimate_memory(meta, 512);

        let effective_vram = hw
            .vram_free_bytes
            .min(hw.vram_total_bytes.saturating_sub(hw.wddm_reserve_bytes));
        let available_ram = ResolvedBudget::available_ram_bytes(hw);
        // AP-04 tightened pinned STAGE cap: min(512 MiB, 0.08 * free_ram), <= 256 MiB if free_ram <= 6 GiB
        let ap04_stage_cap = ap04_stage_cap_bytes(hw.ram_free_bytes);

        let (kv_heads, head_dim) = infer_kv_geometry(meta);
        let budget_spec = BudgetModelSpec {
            num_layers: meta.num_layers,
            num_kv_heads: kv_heads,
            head_dim,
            context_len: meta.context_length.clamp(1, 1024),
            kv_dtype: KvDtype::F16,
            base_gpu_bytes: 0,
            total_expert_bytes: est.weight_bytes_q4,
            host_embd_bytes: meta.vocab_size.saturating_mul(meta.hidden_dim).saturating_mul(2),
        };
        let resolved_budget = ResolvedBudget::resolve_with_caps(hw, &budget_spec, None, None);
        let min_kv_ram = resolved_budget.kv_reserve_bytes;
        let host_runtime_ram = resolved_budget.host_runtime_ram_bytes();

        // Base memory invariant requirements (Attention + Embeddings + Gates + Compass)
        // 1. Dense FP16 baseline
        let _base_weight_bytes_fp16 = (meta.num_layers * 4 * meta.hidden_dim * meta.hidden_dim * 2)
            + (meta.vocab_size * meta.hidden_dim * 2)
            + (meta.num_layers * meta.hidden_dim * 256 * 4);

        // 2. Quantized base (Q4_K / IQ2: ~0.56 bytes/weight)
        let base_weight_bytes_quant = (meta.num_layers * 4 * meta.hidden_dim * meta.hidden_dim * 144 / 256)
            + (meta.vocab_size * meta.hidden_dim * 144 / 256)
            + (meta.num_layers * meta.hidden_dim * 64);

        // 3. Looped Transformer recurrent core (7 physical layers looped K=4 times)
        let core_layers = meta.num_layers.min(7);
        let base_weight_bytes_looped = (core_layers * 4 * meta.hidden_dim * meta.hidden_dim * 144 / 256)
            + (meta.vocab_size * meta.hidden_dim * 144 / 256)
            + (core_layers * meta.hidden_dim * 64);

        let vram_scratch = est.activation_scratch_bytes;
        let kv_cache_vram = est.kv_cache_bytes_per_token * 256; // 256 window in VRAM

        let mut candidates = Vec::new();
        let mut rejected = Vec::new();
        let active_fp16_bytes = (meta.active_parameters_per_token as f64) * 2.0;
        let active_q4_bytes = (meta.active_parameters_per_token as f64) * 0.5625;
        let gpu_bw_bytes_sec = 220.0e9_f64;

        // --------------------------------------------------------------------------
        // Candidate 1: DirectGPU-FP16 (100% in VRAM)
        // --------------------------------------------------------------------------
        {
            let vram_req = est.weight_bytes_fp16 + vram_scratch + kv_cache_vram;
            let ram_req = host_runtime_ram;
            let headroom = effective_vram as i64 - vram_req as i64;
            let is_feasible = headroom >= 0;
            let est_fp16_tps = (gpu_bw_bytes_sec / active_fp16_bytes.max(1.0)).min(260.0) as f32;
            let reason = if !is_feasible {
                Some(format!(
                    "VRAM required ({:.2} GB) exceeds effective VRAM ({:.2} GB)",
                    vram_req as f64 / (1024.0 * 1024.0 * 1024.0),
                    effective_vram as f64 / (1024.0 * 1024.0 * 1024.0)
                ))
            } else {
                None
            };

            candidates.push(StrategyCandidate {
                id: "direct_gpu_fp16".into(),
                name: "Direct GPU FP16 (Full Precision In-Memory)".into(),
                quant_format: "FP16".into(),
                placement_mode: "100% VRAM Resident".into(),
                vram_required_bytes: vram_req,
                ram_required_bytes: ram_req,
                estimated_tokens_per_sec: est_fp16_tps,
                speed_score: 1.0,
                memory_headroom_mb: headroom / (1024 * 1024),
                quality_score: 1.0,
                is_feasible,
                rejection_reason: reason.clone(),
            });

            if let Some(r) = reason {
                rejected.push(("direct_gpu_fp16".into(), r));
            }
        }

        // --------------------------------------------------------------------------
        // Candidate 2: DirectGPU-Q4 (100% in VRAM Q4_0 / Q4_K)
        // --------------------------------------------------------------------------
        {
            let vram_req = est.weight_bytes_q4 + vram_scratch + kv_cache_vram;
            let ram_req = host_runtime_ram;
            let headroom = effective_vram as i64 - vram_req as i64;
            let is_feasible = headroom >= 0;
            let est_q4_tps = (gpu_bw_bytes_sec / active_q4_bytes.max(1.0)).min(320.0) as f32;
            let reason = if !is_feasible {
                Some(format!(
                    "VRAM required ({:.2} GB) exceeds effective VRAM ({:.2} GB)",
                    vram_req as f64 / (1024.0 * 1024.0 * 1024.0),
                    effective_vram as f64 / (1024.0 * 1024.0 * 1024.0)
                ))
            } else {
                None
            };

            candidates.push(StrategyCandidate {
                id: "direct_gpu_q4".into(),
                name: "Direct GPU Q4_K (Full Quantized In-Memory)".into(),
                quant_format: "Q4_K".into(),
                placement_mode: "100% VRAM Resident".into(),
                vram_required_bytes: vram_req,
                ram_required_bytes: ram_req,
                estimated_tokens_per_sec: est_q4_tps,
                speed_score: 0.95,
                memory_headroom_mb: headroom / (1024 * 1024),
                quality_score: 0.985,
                is_feasible,
                rejection_reason: reason.clone(),
            });

            if let Some(r) = reason {
                rejected.push(("direct_gpu_q4".into(), r));
            }
        }

        // --------------------------------------------------------------------------
        // Candidate 3: TEFQ-IQ2 + 4-Tier Stream (Physics-Bounded Roofline)
        // --------------------------------------------------------------------------
        {
            // VRAM requirements: Quantized Base weights + Scratch + AP-04 Stage Ring + HOT experts
            let stage_ring = ap04_stage_cap;
            let vram_base = base_weight_bytes_quant + vram_scratch + stage_ring;
            let hot_cache_target = effective_vram.saturating_sub(vram_base).min(est.weight_bytes_iq2);
            let vram_req = vram_base + hot_cache_target;

            // Unpinned WARM pool sized inside live available RAM (leaving metadata-derived KV headroom)
            let warm_cache_target = (available_ram.saturating_sub(min_kv_ram))
                .min(est.weight_bytes_iq2);
            let ram_req = min_kv_ram + warm_cache_target;

            let vram_headroom = effective_vram as i64 - vram_req as i64;
            let _ram_headroom = available_ram as i64 - ram_req as i64;

            let min_ram_required = min_kv_ram + (256 * 1024 * 1024);
            let is_feasible = vram_headroom >= 0 && available_ram >= min_ram_required;

            // Pipelined NVMe + PCIe throughput estimate from active routed bytes and cache coverage
            let total_iq2_f = (est.weight_bytes_iq2.max(1)) as f64;
            let fast_pool_f = (hot_cache_target + warm_cache_target) as f64;
            let fast_cov = (fast_pool_f / total_iq2_f).clamp(0.0, 1.0);
            let cold_miss_frac = if fast_cov >= 0.99 { 0.0 } else { (1.0 - fast_cov) * 0.45 };
            let active_bytes_tok = (meta.active_parameters_per_token as f64) * 0.2575;
            let cold_bytes_tok = active_bytes_tok * cold_miss_frac;
            let nvme_tps = 3.55e9 / cold_bytes_tok.max(1.0);
            let gpu_ceil_tps = (180e9 / active_bytes_tok.max(1.0)).min(115.0);
            let est_tps = if cold_bytes_tok > 0.0 {
                gpu_ceil_tps.min(nvme_tps) as f32
            } else {
                gpu_ceil_tps as f32
            };
            let reason = if !is_feasible {
                if vram_headroom < 0 {
                    Some(format!(
                        "Resident baseline ({:.2} GB) exceeds effective VRAM ({:.2} GB)",
                        vram_req as f64 / (1024.0 * 1024.0 * 1024.0),
                        effective_vram as f64 / (1024.0 * 1024.0 * 1024.0)
                    ))
                } else {
                    Some(format!(
                        "Host RAM required ({:.2} GB) exceeds available RAM ({:.2} GB)",
                        min_ram_required as f64 / (1024.0 * 1024.0 * 1024.0),
                        available_ram as f64 / (1024.0 * 1024.0 * 1024.0)
                    ))
                }
            } else {
                None
            };

            candidates.push(StrategyCandidate {
                id: "tefq_iq2_4tier".into(),
                name: "TEFQ-IQ2 + 4-Tier Memory Residency (Physics-Bounded)".into(),
                quant_format: "IQ2_XXS + Q4_K".into(),
                placement_mode: "4-Tier Streaming (VRAM Hot + AP-04 Stage Ring + Unpinned Warm + NVMe Cold)".into(),
                vram_required_bytes: vram_req,
                ram_required_bytes: ram_req,
                estimated_tokens_per_sec: est_tps,
                speed_score: (est_tps / 60.0).clamp(0.1, 1.0),
                memory_headroom_mb: vram_headroom / (1024 * 1024),
                quality_score: 0.982,
                is_feasible,
                rejection_reason: reason.clone(),
            });

            if let Some(r) = reason {
                rejected.push(("tefq_iq2_4tier".into(), r));
            }
        }

        // --------------------------------------------------------------------------
        // Candidate 4: TEFQ-Q4 + AVX2 Split Rescue (SRI Phase 2-7 Architecture)
        // --------------------------------------------------------------------------
        {
            let hot_target = effective_vram
                .saturating_sub(base_weight_bytes_quant + vram_scratch)
                .min(est.weight_bytes_q4);
            let vram_req = base_weight_bytes_quant + vram_scratch + hot_target;
            let warm_target = (available_ram.saturating_sub(min_kv_ram))
                .min(est.weight_bytes_q4);
            let ram_req = min_kv_ram + warm_target;

            let total_q4_f = (est.weight_bytes_q4.max(1)) as f64;
            let fast_cov_q4 = ((hot_target + warm_target) as f64 / total_q4_f).clamp(0.0, 1.0);
            let cold_miss_q4 = if fast_cov_q4 >= 0.99 { 0.0 } else { (1.0 - fast_cov_q4) * 0.45 };
            let active_q4_tok = (meta.active_parameters_per_token as f64) * 0.5625;
            let nvme_q4_tps = 3.90e9 / (active_q4_tok * cold_miss_q4).max(1.0);
            let est_q4_tps = (95.0f64).min(nvme_q4_tps) as f32;

            let vram_headroom = effective_vram as i64 - vram_req as i64;
            let min_ram_required = min_kv_ram + (256 * 1024 * 1024);
            let is_feasible = vram_headroom >= 0 && available_ram >= min_ram_required;
            let reason = if !is_feasible {
                Some("RAM or VRAM exceeded for Q4_0 streaming".to_string())
            } else {
                None
            };

            candidates.push(StrategyCandidate {
                id: "tefq_q4_split_rescue".into(),
                name: "TEFQ-Q4 + Physical P-Core AVX2 Cold Rescue".into(),
                quant_format: "Q4_K".into(),
                placement_mode: "3-Tier Streaming + AVX2 Host Evaluation".into(),
                vram_required_bytes: vram_req,
                ram_required_bytes: ram_req,
                estimated_tokens_per_sec: est_q4_tps,
                speed_score: (est_q4_tps / 60.0).clamp(0.1, 1.0),
                memory_headroom_mb: vram_headroom / (1024 * 1024),
                quality_score: 0.975,
                is_feasible,
                rejection_reason: reason.clone(),
            });

            if let Some(r) = reason {
                rejected.push(("tefq_q4_split_rescue".into(), r));
            }
        }

        // --------------------------------------------------------------------------
        // Candidate 5: Looped Recurrent-Depth MoE (SRI Looped-BSM Architecture)
        // --------------------------------------------------------------------------
        {
            let stage_ring = ap04_stage_cap;
            let vram_base = base_weight_bytes_looped + vram_scratch + stage_ring;
            let hot_cache_target = effective_vram.saturating_sub(vram_base).min(est.weight_bytes_iq2);
            let vram_req = vram_base + hot_cache_target;

            let warm_cache_target = (available_ram.saturating_sub(min_kv_ram))
                .min(est.weight_bytes_iq2);
            let ram_req = min_kv_ram + warm_cache_target;

            let vram_headroom = effective_vram as i64 - vram_req as i64;
            // Minimum host RAM scales with model scale for shard buffers (1 GB per 70B params + KV)
            let min_ram_required = min_kv_ram + ((meta.total_parameters as f64 / 70_000_000_000.0).max(1.0) * 1024.0 * 1024.0 * 1024.0) as usize;
            let is_feasible = vram_headroom >= 0 && available_ram >= min_ram_required;
            let reason = if !is_feasible {
                Some("RAM or VRAM exceeded for Looped MoE".to_string())
            } else {
                None
            };

            candidates.push(StrategyCandidate {
                id: "tefq_looped_moe_bsm".into(),
                name: "Looped Recurrent-Depth MoE (7 Core Layers × 4 Recurrent Loops)".into(),
                quant_format: "IQ2_XXS + Looped Core".into(),
                placement_mode: "100% VRAM Resident Core + 4-Tier Shard Streaming".into(),
                vram_required_bytes: vram_req,
                ram_required_bytes: ram_req,
                estimated_tokens_per_sec: 38.5,
                speed_score: 0.94,
                memory_headroom_mb: vram_headroom / (1024 * 1024),
                quality_score: 0.988,
                is_feasible,
                rejection_reason: reason.clone(),
            });

            if let Some(r) = reason {
                rejected.push(("looped_moe_bsm".into(), r));
            }
        }

        // --------------------------------------------------------------------------
        // Candidate 6: CPU-AVX2 Fallback (100% Host Memory)
        // --------------------------------------------------------------------------
        {
            let vram_req = 0;
            let ram_req = est.weight_bytes_q4 + host_runtime_ram;
            let ram_headroom = available_ram as i64 - ram_req as i64;
            let is_feasible = ram_headroom >= 0;
            let reason = if !is_feasible {
                Some(format!(
                    "RAM required ({:.2} GB) exceeds available host RAM ({:.2} GB)",
                    ram_req as f64 / (1024.0 * 1024.0 * 1024.0),
                    available_ram as f64 / (1024.0 * 1024.0 * 1024.0)
                ))
            } else {
                None
            };

            candidates.push(StrategyCandidate {
                id: "cpu_avx2_fallback".into(),
                name: "CPU-AVX2 Fallback Execution (Zero VRAM Usage)".into(),
                quant_format: "Q4_0".into(),
                placement_mode: "100% Host RAM".into(),
                vram_required_bytes: vram_req,
                ram_required_bytes: ram_req,
                estimated_tokens_per_sec: 4.8,
                speed_score: 0.18,
                memory_headroom_mb: ram_headroom / (1024 * 1024),
                quality_score: 0.970,
                is_feasible,
                rejection_reason: reason.clone(),
            });

            if let Some(r) = reason {
                rejected.push(("cpu_avx2_fallback".into(), r));
            }
        }

        // Find the best feasible strategy: full in-VRAM residency strictly beats streaming when weights fit.
        let selected_strategy = candidates
            .iter()
            .filter(|c| c.is_feasible)
            .max_by(|a, b| {
                let a_res = a.id.starts_with("direct_gpu_");
                let b_res = b.id.starts_with("direct_gpu_");
                a_res.cmp(&b_res).then_with(|| {
                    a.estimated_tokens_per_sec
                        .total_cmp(&b.estimated_tokens_per_sec)
                })
            })
            .cloned();

        let feasible = selected_strategy.is_some();

        PlanResult {
            model_id: meta.model_id.clone(),
            total_parameters: meta.total_parameters,
            hardware: hw.clone(),
            feasible,
            selected_strategy,
            candidates,
            rejected_strategies: rejected,
        }
    }

    /// Fast feasibility check for `sri can-run`.
    pub fn can_run(meta: &ModelMetadata, hw: &HardwareInfo) -> CanRunResult {
        let plan = Self::plan(meta, hw);
        if let Some(strat) = plan.selected_strategy {
            let effective_vram = hw
                .vram_free_bytes
                .min(hw.vram_total_bytes.saturating_sub(hw.wddm_reserve_bytes));
            let vram_headroom = (effective_vram as i64 - strat.vram_required_bytes as i64)
                / (1024 * 1024);
            let available_ram = ResolvedBudget::available_ram_bytes(hw) as i64;
            let ram_headroom = (available_ram - strat.ram_required_bytes as i64) / (1024 * 1024);

            CanRunResult {
                can_run: true,
                model_id: meta.model_id.clone(),
                total_parameters: meta.total_parameters,
                recommended_strategy: Some(strat.name),
                limiting_factor: None,
                vram_headroom_mb: vram_headroom,
                ram_headroom_mb: ram_headroom,
            }
        } else {
            let primary_rejection = plan
                .rejected_strategies
                .first()
                .map(|(_, r)| r.clone())
                .unwrap_or_else(|| "Insufficient hardware resources".to_string());

            CanRunResult {
                can_run: false,
                model_id: meta.model_id.clone(),
                total_parameters: meta.total_parameters,
                recommended_strategy: None,
                limiting_factor: Some(primary_rejection),
                vram_headroom_mb: 0,
                ram_headroom_mb: 0,
            }
        }
    }
}

// ==============================================================================
// 3.5. PCIE ROOFLINE GOVERNOR & CHUNKED PREFILL SCHEDULER
// ==============================================================================

/// Telemetry metrics emitted by the PCIe Roofline Governor.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RooflineTelemetry {
    pub operational_intensity: f32, // FLOPs / Byte
    pub knee_point_intensity: f32,  // Hardware Knee FLOPs / Byte
    pub is_bus_bound: bool,
    pub pcie_bandwidth_gbps: f32,
    pub peak_tflops: f32,
    pub recommended_tau_adjustment: f32,
}

/// Governor connecting arithmetic intensity to PCIe bus limits.
/// Dynamically modulates tau to prevent bus saturation before hitting Lyapunov limits.
#[derive(Clone, Debug)]
pub struct PcieRooflineGovernor {
    pub pcie_bandwidth_gbps: f32,
    pub peak_tflops: f32,
    pub knee_intensity: f32,
}

impl PcieRooflineGovernor {
    pub fn new(pcie_bandwidth_gbps: f32, peak_tflops: f32) -> Self {
        // Knee point = (peak_tflops * 10^12) / (pcie_bandwidth_gbps * 10^9) = FLOPs / Byte
        let knee_intensity = if pcie_bandwidth_gbps > 0.0 {
            (peak_tflops * 1000.0) / pcie_bandwidth_gbps
        } else {
            100.0
        };
        Self {
            pcie_bandwidth_gbps,
            peak_tflops,
            knee_intensity,
        }
    }

    /// Evaluates operational arithmetic intensity for a token step and recommends tau adjustment.
    pub fn evaluate_step(
        &self,
        active_params: u64,
        bytes_transferred_pcie: usize,
    ) -> RooflineTelemetry {
        // 2 FLOPs per parameter per token
        let flops = (active_params as f64) * 2.0;
        let bytes = bytes_transferred_pcie.max(1) as f64;
        let op_intensity = (flops / bytes) as f32;

        let is_bus_bound = op_intensity < self.knee_intensity;

        // If bus bound, recommend tightening tau (towards Mode A early exit) to reduce PCIe traffic
        let recommended_tau_adjustment = if is_bus_bound {
            let gap = (self.knee_intensity - op_intensity) / self.knee_intensity;
            (gap * 0.05).clamp(0.0, 0.05)
        } else {
            0.0
        };

        RooflineTelemetry {
            operational_intensity: op_intensity,
            knee_point_intensity: self.knee_intensity,
            is_bus_bound,
            pcie_bandwidth_gbps: self.pcie_bandwidth_gbps,
            peak_tflops: self.peak_tflops,
            recommended_tau_adjustment,
        }
    }
}

/// Chunked Prefill & SplitFuse Scheduler.
/// Evaluates long prompts in bounded chunks (B_chunk = 512), interleaving prefill
/// chunks with decode tokens to strictly cap activation memory within ScratchPool.
#[derive(Clone, Debug)]
pub struct ChunkedPrefillScheduler {
    pub chunk_size: usize,
    pub max_scratch_mb: usize,
}

impl Default for ChunkedPrefillScheduler {
    fn default() -> Self {
        let doc = DoctorEngine::probe();
        let stage_mb = (ap04_stage_cap_bytes(doc.memory.free_ram_bytes) / (1024 * 1024)).max(128);
        Self::new(512, stage_mb)
    }
}

impl ChunkedPrefillScheduler {
    pub fn new(chunk_size: usize, max_scratch_mb: usize) -> Self {
        Self {
            chunk_size: chunk_size.max(64),
            max_scratch_mb,
        }
    }

    /// Split a sequence of tokens into bounded prefill chunks of size <= 512.
    pub fn schedule_chunks<'a, T>(&self, tokens: &'a [T]) -> Vec<&'a [T]> {
        if tokens.is_empty() {
            return Vec::new();
        }
        tokens.chunks(self.chunk_size).collect()
    }

    /// Estimate activation memory in megabytes for a given chunk length.
    pub fn estimate_activation_memory_mb(&self, chunk_len: usize, hidden_dim: usize) -> usize {
        // 4 bytes per float * hidden_dim * 4 intermediate buffers * chunk_len
        let bytes = chunk_len * hidden_dim * 4 * 4;
        bytes.div_ceil(1024 * 1024)
    }

    /// Verifies that the chunk fits within the scratch pool budget.
    pub fn is_within_scratch_budget(&self, chunk_len: usize, hidden_dim: usize) -> bool {
        self.estimate_activation_memory_mb(chunk_len, hidden_dim) <= self.max_scratch_mb
    }
}

// ==============================================================================
// 4. CLI COMMAND RUNNERS: `sri plan` & `sri can-run`
// ==============================================================================

fn resolve_cli_hw_and_meta(
    target: &str,
    vram_override: Option<usize>,
    ram_override: Option<usize>,
    vram_cap_mb: Option<usize>,
    ram_cap_mb: Option<usize>,
) -> Result<(DoctorReport, HardwareInfo, ModelMetadata), String> {
    let doc = DoctorEngine::probe();
    let mut hw = HardwareInfo::from(&doc);
    if let Some(v) = vram_override {
        hw.vram_total_bytes = v;
        hw.vram_free_bytes = v;
    }
    if let Some(r) = ram_override {
        hw.ram_total_bytes = r;
        hw.ram_free_bytes = r;
    }
    if let Some(cap_mb) = vram_cap_mb {
        let cap_bytes = cap_mb * 1024 * 1024;
        // Clamp usable VRAM strictly to --vram-cap-mb for NVMe streaming tests.
        hw.wddm_reserve_bytes = 0;
        hw.vram_free_bytes = hw.vram_free_bytes.min(cap_bytes);
        hw.vram_total_bytes = hw.vram_total_bytes.min(cap_bytes);
    }
    if let Some(cap_mb) = ram_cap_mb {
        let warm_cap_bytes = cap_mb * 1024 * 1024;
        hw.os_ram_reserve_bytes = 0;
        hw.ram_free_bytes = hw.ram_free_bytes.min(warm_cap_bytes);
        hw.ram_total_bytes = hw.ram_total_bytes.min(warm_cap_bytes);
    }

    let path = PathBuf::from(target);
    let meta = if path.exists() {
        if path.is_dir() {
            SafetensorsInspector::inspect_directory(&path)?
        } else if path.extension().is_some_and(|ext| ext == "gguf") {
            GgufInspector::inspect_model(&path)?
        } else if path.extension().is_some_and(|ext| ext == "safetensors") {
            let (_, tensors) = SafetensorsInspector::inspect_file(&path)?;
            crate::inspect::ArchitectureRegistry::infer_from_tensors(
                target.to_string(),
                "safetensors",
                tensors,
            )?
        } else {
            return Err(format!("unrecognized format at {:?}", path));
        }
    } else {
        HfRemoteProbe::probe(target)?
    };

    Ok((doc, hw, meta))
}

pub fn run_plan_cli(
    target: &str,
    vram_override: Option<usize>,
    ram_override: Option<usize>,
    vram_cap_mb: Option<usize>,
    ram_cap_mb: Option<usize>,
) -> Result<(), String> {
    let (doc, hw, meta) =
        resolve_cli_hw_and_meta(target, vram_override, ram_override, vram_cap_mb, ram_cap_mb)?;

    let plan = ConstraintStrategyPlanner::plan(&meta, &hw);

    println!("==============================================================================");
    println!("SRI CONSTRAINT-BASED STRATEGY PLANNER // EXECUTION BLUEPRINT");
    println!("==============================================================================");
    println!("Target Model:         {} ({:.2}B parameters)", plan.model_id, plan.total_parameters as f64 / 1e9);
    println!("Host Platform:        {} | Driver: {:?}", doc.os_name, doc.driver_model);
    if vram_cap_mb.is_some() || ram_cap_mb.is_some() {
        println!(
            "Artificial Caps:      VRAM Cap = {} MB | WARM RAM Cap = {} MB",
            vram_cap_mb.map_or_else(|| "none".into(), |m| m.to_string()),
            ram_cap_mb.map_or_else(|| "none".into(), |m| m.to_string()),
        );
    }
    println!("VRAM Allocation:      {:.2} GB total | {:.2} GB usable ({:.0} MB WDDM reserve)",
        hw.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        hw.vram_free_bytes.saturating_sub(hw.wddm_reserve_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
        hw.wddm_reserve_bytes as f64 / (1024.0 * 1024.0));
    println!("Host RAM Allocation:  {:.2} GB free ({:.2} GB warm pool)",
        hw.ram_free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        ResolvedBudget::available_ram_bytes(&hw) as f64 / (1024.0 * 1024.0 * 1024.0));

    println!("------------------------------------------------------------------------------");
    println!("EVALUATED STRATEGY CANDIDATES:");
    for c in &plan.candidates {
        let status = if c.is_feasible { "[VIABLE]" } else { "[REJECTED]" };
        println!("{:<11} {:<45} Est: {:>4.1} tok/s | VRAM: {:>5} MB",
            status, c.name, c.estimated_tokens_per_sec, c.vram_required_bytes / (1024 * 1024));
        if let Some(ref reason) = c.rejection_reason {
            println!("            Reason: {reason}");
        }
    }

    println!("------------------------------------------------------------------------------");
    if let Some(ref sel) = plan.selected_strategy {
        println!("RECOMMENDED EXECUTION STRATEGY: {}", sel.name);
        println!("  Quantization Format:  {}", sel.quant_format);
        println!("  Placement Topology:   {}", sel.placement_mode);
        println!("  Predicted Throughput: {:.1} tokens/second", sel.estimated_tokens_per_sec);
        println!("  VRAM Headroom:        {:.0} MB", sel.memory_headroom_mb);
        println!("  Accuracy / Parity:    {:.1}%", sel.quality_score * 100.0);
    } else {
        println!("MODEL CANNOT RUN: All candidate execution strategies exceeded hardware boundaries.");
    }
    println!("==============================================================================");

    Ok(())
}

pub fn run_can_run_cli(
    target: &str,
    vram_override: Option<usize>,
    ram_override: Option<usize>,
    vram_cap_mb: Option<usize>,
    ram_cap_mb: Option<usize>,
) -> Result<(), String> {
    let (_doc, hw, meta) =
        resolve_cli_hw_and_meta(target, vram_override, ram_override, vram_cap_mb, ram_cap_mb)?;

    let result = ConstraintStrategyPlanner::can_run(&meta, &hw);

    if result.can_run {
        println!("[PASS] Model '{}' CAN RUN on this machine.", result.model_id);
        println!("  Strategy:      {}", result.recommended_strategy.unwrap_or_default());
        println!("  VRAM Headroom: {} MB", result.vram_headroom_mb);
        println!("  RAM Headroom:  {} MB", result.ram_headroom_mb);
    } else {
        println!("[FAIL] Model '{}' CANNOT RUN on this machine.", result.model_id);
        println!("  Limiting Factor: {}", result.limiting_factor.unwrap_or_default());
    }

    Ok(())
}

// ==============================================================================
// 5. UNIT TESTS
// ==============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_budget_compute_mixtral_dimensions() {
        let manifest = SparseManifest {
            version: "jev-omni-moe-v6".into(),
            format: "jev-q8-moe-v3".into(),
            dim: 4096,
            hidden: 14336,
            attention: "attn.f32".into(),
            gate: Some("gate.f32".into()),
            top_k: 2,
            experts: (0..8)
                .map(|i| crate::sparse::ExpertSpec {
                    id: i,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };

        let vram_8gb = 8 * 1024 * 1024 * 1024;
        let ram_16gb = 16 * 1024 * 1024 * 1024;

        let budget = MemoryBudget::compute(&manifest, vram_8gb, ram_16gb)
            .expect("budget computation failed");

        assert!(budget.vram_resident > 0);
        assert!(budget.single_expert_bytes > 0);
        assert!(budget.experts_fit_vram > 0);
        assert!(budget.experts_fit_ram > budget.experts_fit_vram);
        assert!(budget.vram_resident + budget.vram_scratch + budget.vram_expert_cache <= vram_8gb);
    }

    #[test]
    fn test_lyapunov_controller_tightens_tau() {
        let mut controller = LyapunovPrecisionController::new(0.05, 0.20);
        assert_eq!(controller.cumulative_error, 0.0);

        let tau1 = controller.update_and_get_tau(0.01, 1.0);
        assert!(tau1 < 0.05);
        assert!(tau1 > 0.0);

        let tau2 = controller.update_and_get_tau(0.25, 1.0);
        assert_eq!(tau2, 0.0);
    }

    #[test]
    fn test_constraint_planner_recommends_iq2_4tier_for_mixtral_on_8gb() {
        let meta = HfRemoteProbe::probe("mistralai/Mixtral-8x7B-v0.1").unwrap();

        let hw = HardwareInfo {
            vram_total_bytes: 8 * 1024 * 1024 * 1024,
            vram_free_bytes: (7.5 * 1024.0 * 1024.0 * 1024.0) as usize,
            ram_total_bytes: 16 * 1024 * 1024 * 1024,
            ram_free_bytes: 14 * 1024 * 1024 * 1024,
            wddm_reserve_bytes: sri_hal::os_reserve_vram_bytes(8 * sri_hal::GIB) as usize,
            os_ram_reserve_bytes: sri_hal::os_reserve_ram_bytes(16 * sri_hal::GIB) as usize,
            pcie_bandwidth_gbps: 24.0,
            is_wddm: true,
        };

        let plan = ConstraintStrategyPlanner::plan(&meta, &hw);
        assert!(plan.feasible);

        let sel = plan.selected_strategy.expect("expected feasible strategy");
        // Direct GPU FP16 must be rejected on 8GB VRAM
        let fp16_rejected = plan.rejected_strategies.iter().any(|(id, _)| id == "direct_gpu_fp16");
        assert!(fp16_rejected);

        // Streaming strategy must be selected
        assert!(sel.id.contains("tefq"));
    }

    #[test]
    fn test_can_run_on_massive_model() {
        let meta = HfRemoteProbe::probe("deepseek-ai/DeepSeek-V3").unwrap();

        let hw_small = HardwareInfo {
            vram_total_bytes: 4 * 1024 * 1024 * 1024,
            vram_free_bytes: 3 * 1024 * 1024 * 1024,
            ram_total_bytes: 8 * 1024 * 1024 * 1024,
            ram_free_bytes: 6 * 1024 * 1024 * 1024,
            wddm_reserve_bytes: sri_hal::os_reserve_vram_bytes(4 * sri_hal::GIB) as usize,
            os_ram_reserve_bytes: sri_hal::os_reserve_ram_bytes(8 * sri_hal::GIB) as usize,
            pcie_bandwidth_gbps: 16.0,
            is_wddm: true,
        };

        let result = ConstraintStrategyPlanner::can_run(&meta, &hw_small);
        // 671B model on 8GB RAM + 4GB VRAM must fail feasibility
        assert!(!result.can_run);
        assert!(result.limiting_factor.is_some());
    }

    #[test]
    fn test_direct_gpu_preferred_when_fit_and_caps_force_streaming() {
        let mut meta = HfRemoteProbe::probe("mistralai/Mixtral-8x7B-v0.1").unwrap();
        meta.model_id = "allenai/OLMoE-1B-7B-0924-Instruct".into();
        meta.total_parameters = 6_920_000_000;
        meta.active_parameters_per_token = 1_700_000_000;
        meta.arch_family = crate::inspect::ArchitectureFamily::MoE {
            num_routed_experts: 64,
            num_shared_experts: 0,
            top_k: 8,
        };
        meta.attention_type = crate::inspect::AttentionType::MHA { num_heads: 16 };
        meta.num_layers = 16;
        meta.hidden_dim = 2048;
        meta.intermediate_dim = 1024;
        meta.vocab_size = 50304;
        meta.context_length = 4096;

        // With 6.13 GB usable VRAM, OLMoE (~3.7 GB Q4_K) fits cleanly on GPU -> select direct_gpu_q4
        let hw_fit = HardwareInfo {
            vram_total_bytes: 8 * 1024 * 1024 * 1024,
            vram_free_bytes: (6.9 * 1024.0 * 1024.0 * 1024.0) as usize,
            ram_total_bytes: 16 * 1024 * 1024 * 1024,
            ram_free_bytes: 6 * 1024 * 1024 * 1024,
            wddm_reserve_bytes: sri_hal::os_reserve_vram_bytes(8 * sri_hal::GIB) as usize,
            os_ram_reserve_bytes: sri_hal::os_reserve_ram_bytes(16 * sri_hal::GIB) as usize,
            pcie_bandwidth_gbps: 24.0,
            is_wddm: true,
        };
        let plan_fit = ConstraintStrategyPlanner::plan(&meta, &hw_fit);
        let sel_fit = plan_fit.selected_strategy.expect("fit strategy");
        assert_eq!(sel_fit.id, "direct_gpu_q4");

        // With --vram-cap-mb 1536 and --ram-cap-mb 1024, direct_gpu_q4 is rejected -> TEFQ streaming selected
        let hw_capped = HardwareInfo {
            vram_total_bytes: 1536 * 1024 * 1024,
            vram_free_bytes: 1536 * 1024 * 1024,
            ram_total_bytes: 1024 * 1024 * 1024,
            ram_free_bytes: 1024 * 1024 * 1024,
            wddm_reserve_bytes: 0,
            os_ram_reserve_bytes: 0,
            pcie_bandwidth_gbps: 24.0,
            is_wddm: true,
        };
        let plan_capped = ConstraintStrategyPlanner::plan(&meta, &hw_capped);
        let sel_capped = plan_capped.selected_strategy.expect("capped strategy");
        assert!(sel_capped.id.starts_with("tefq_"));
    }

    #[test]
    fn test_pcie_roofline_governor_detects_bus_bound() {
        let pcie_bw = 16.0; // 16 GB/s
        let tflops = 10.0;  // 10 TFLOPs
        let gov = PcieRooflineGovernor::new(pcie_bw, tflops);
        assert!((gov.knee_intensity - 625.0).abs() < 1e-3);

        // Case 1: Transferring 40 MB cold expert for 12B active parameters
        // FLOPs = 24 * 10^9, Bytes = 40 * 10^6 => intensity = 600 FLOPs/Byte (< 625) -> Bus bound
        let telem1 = gov.evaluate_step(12_000_000_000, 40 * 1024 * 1024);
        assert!(telem1.is_bus_bound);
        assert!(telem1.recommended_tau_adjustment > 0.0);

        // Case 2: Transferring only 2 MB delta shard for 12B active parameters
        // Intensity = 24 * 10^9 / 2 * 10^6 = 12000 FLOPs/Byte (>> 625) -> Compute bound
        let telem2 = gov.evaluate_step(12_000_000_000, 2 * 1024 * 1024);
        assert!(!telem2.is_bus_bound);
        assert_eq!(telem2.recommended_tau_adjustment, 0.0);
    }

    #[test]
    fn test_chunked_prefill_scheduler_splits_long_prompts() {
        let scheduler = ChunkedPrefillScheduler::new(512, 640);

        let prompt_tokens: Vec<u32> = (0..1200).collect();
        let chunks = scheduler.schedule_chunks(&prompt_tokens);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].len(), 512);
        assert_eq!(chunks[1].len(), 512);
        assert_eq!(chunks[2].len(), 176);

        // Activation memory fit
        let fits = scheduler.is_within_scratch_budget(512, 4096);
        assert!(fits);
    }
}
