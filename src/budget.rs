//! Memory budgets, and the planner that says whether and how a model fits this computer.

use crate::doctor::{DoctorEngine, DoctorReport};
use crate::inspect::{GgufInspector, HfRemoteProbe, ModelEstimator, ModelMetadata, SafetensorsInspector};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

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
            let looped = crate::inspect::loops_by_design(meta);
            // A looped model's weights have to be held by the card and RAM together.
            let fits = est.weight_bytes_iq2 <= effective_vram + available_ram;
            let is_feasible = looped && fits && vram_headroom >= 0 && available_ram >= min_ram_required;
            let reason = if !looped {
                Some("This model was not built to run a few layers again and again: it runs all of its own layers.".to_string())
            } else if !fits {
                Some("The model is bigger than the graphics card and RAM together.".to_string())
            } else if !is_feasible {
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
        let cap_bytes = cap_mb.saturating_mul(1024 * 1024);
        // Clamp usable VRAM strictly to --vram-cap-mb for NVMe streaming tests.
        hw.wddm_reserve_bytes = 0;
        hw.vram_free_bytes = hw.vram_free_bytes.min(cap_bytes);
        hw.vram_total_bytes = hw.vram_total_bytes.min(cap_bytes);
    }
    if let Some(cap_mb) = ram_cap_mb {
        let warm_cap_bytes = cap_mb.saturating_mul(1024 * 1024);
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
    fn test_the_looped_plan_is_rejected_with_a_plain_reason_for_a_model_not_built_to_loop() {
        let mut meta = crate::inspect::ModelMetadata {
            model_id: "Qwen/Qwen3-30B-A3B".into(),
            format: "safetensors".into(),
            architecture_name: "Qwen3MoeForCausalLM".into(),
            arch_family: crate::inspect::ArchitectureFamily::MoE { num_routed_experts: 8, num_shared_experts: 0, top_k: 2 },
            attention_type: crate::inspect::AttentionType::GQA { num_query_heads: 16, num_kv_heads: 4 },
            num_layers: 8,
            hidden_dim: 512,
            intermediate_dim: 1024,
            vocab_size: 8192,
            context_length: 4096,
            total_parameters: 600_000_000,
            active_parameters_per_token: 150_000_000,
            is_tied_embeddings: false,
            head_dim: None,
            lora_ranks: vec![],
            tensors: vec![],
        };
        let hw = HardwareInfo {
            vram_total_bytes: 8 << 30,
            vram_free_bytes: 8 << 30,
            ram_total_bytes: 16 << 30,
            ram_free_bytes: 14 << 30,
            wddm_reserve_bytes: 0,
            os_ram_reserve_bytes: 0,
            pcie_bandwidth_gbps: 24.0,
            is_wddm: true,
        };
        let plan = ConstraintStrategyPlanner::plan(&meta, &hw);
        let looped = plan.candidates.iter().find(|c| c.id == "tefq_looped_moe_bsm").unwrap();
        assert!(!looped.is_feasible);
        assert!(looped.rejection_reason.as_deref().unwrap().contains("runs all of its own layers"));
        assert!(plan.rejected_strategies.iter().any(|(id, why)| id == "looped_moe_bsm" && why.contains("all of its own layers")));
        // Built to loop and small enough: allowed. Too big for card plus RAM: refused, with its reason.
        meta.architecture_name = "LoopedMoeForCausalLM".into();
        assert!(ConstraintStrategyPlanner::plan(&meta, &hw).candidates.iter().find(|c| c.id == "tefq_looped_moe_bsm").unwrap().is_feasible);
        let tiny = HardwareInfo { vram_total_bytes: 64 << 20, vram_free_bytes: 64 << 20, ram_total_bytes: 64 << 20, ram_free_bytes: 64 << 20, ..hw };
        let plan = ConstraintStrategyPlanner::plan(&meta, &tiny);
        let c = plan.candidates.iter().find(|c| c.id == "tefq_looped_moe_bsm").unwrap();
        assert!(!c.is_feasible);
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
}

// ---------- the biggest model for this computer, in plain words ----------

/// Kept free on the card for the screen and other programs. llama.cpp is started with the same number.
const CARD_RESERVE: u64 = 1536 << 20;
/// Kept free in memory for Windows and the person's own programs.
const RAM_RESERVE: u64 = (11 << 30) / 2;
/// Below this much free memory, Windows starts moving programs to the disk.
const RAM_LOW: u64 = (9 << 30) / 2;
/// Working space beside the weights and the chat's memory.
const BUFFERS: u64 = 512 << 20;
/// Weights and chat memory of a small chat: what a model needs beside its file.
const BESIDE: u64 = 1 << 30;
/// A picture reader on the card, with its working space.
const READER: u64 = 1_200_000_000;
const DISK_RESERVE: u64 = 50_000_000_000;

/// Size classes: name, bytes of a Q4_K_M file, bytes of chat memory per token.
/// The 9B row was measured here (Qwen3.5-9B); the others are usual sizes, so they are a guide and no promise.
const CLASSES: [(&str, u64, u64); 6] = [
    ("4B", 2_740_000_000, 32 << 10),
    ("9B", 5_680_000_000, 32 << 10),
    ("14B", 9_000_000_000, 160 << 10),
    ("24B", 14_300_000_000, 160 << 10),
    ("32B", 19_850_000_000, 256 << 10),
    ("70B", 42_500_000_000, 320 << 10),
];

/// What a computer has, in bytes.
#[derive(Clone, Debug, Default)]
pub struct Machine {
    pub gpu: Option<String>,
    pub vram_total: u64,
    pub vram_free: u64,
    pub ram_total: u64,
    pub ram_free: u64,
    pub cores: usize,
    pub disk_free: u64,
    /// Maya holds a model now, so a part of what is taken is her own.
    pub model_loaded: bool,
}

/// One kind of memory: all of it, what is free now, what models may use, and how much of that is free now.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Room {
    pub total: u64,
    pub free: u64,
    pub usable: u64,
    pub headroom: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Tier {
    /// The biggest model file, in bytes; 0 when this way does not work here.
    pub max_bytes: u64,
    pub recommended: String,
    pub max_context: u64,
    pub speed: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct Capacity {
    pub gpu: Option<String>,
    pub vram: Room,
    pub ram: Room,
    pub cores: usize,
    pub disk_free: u64,
    pub fast_gpu_only: Tier,
    pub hybrid_gpu_ram: Tier,
    pub ssd_stream_offline: Tier,
    pub warnings: Vec<String>,
}

/// How a model fits this computer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Fits {
    FitsGpu,
    SpillsRam,
    SsdSlow,
    TooLarge,
}

/// Works out the biggest models for a computer. Sizes are upper limits: a real start also depends on what is free then.
pub fn capacity(m: &Machine) -> Capacity {
    let room = |total: u64, free: u64, reserve: u64| {
        let usable = total.saturating_sub(reserve);
        Room { total, free, usable, headroom: free.saturating_sub(reserve).min(usable) }
    };
    let (vram, ram) = (room(m.vram_total, m.vram_free, CARD_RESERVE), room(m.ram_total, m.ram_free, RAM_RESERVE));
    let both = vram.usable + ram.usable;

    let text = best(vram.usable, 0);
    let sees = best(vram.usable, READER);
    let class = |(name, _): (&str, u64)| format!("{name} Q4_K_M");
    let at = |(_, ctx): (&str, u64)| format!("@ {}K", ctx >> 10);
    let fast = match (text, sees) {
        _ if m.vram_total == 0 => "No graphics card that Maya can use was found".to_string(),
        (None, _) => "No size in this list fits on this card alone".to_string(),
        (Some(t), Some(s)) if s.0 == t.0 => format!("{} + GPU vision {}", class(s), at(s)),
        (Some(t), Some(s)) => format!("{} text {}, or {} + GPU vision", class(t), at(t), class(s)),
        (Some(t), None) => format!("{} text {}", class(t), at(t)),
    };
    let mixed = best(both, 0);
    let on_disk = m.disk_free.saturating_sub(DISK_RESERVE);

    let gb = |b: u64| format!("{:.1} GB", b as f64 / (1u64 << 30) as f64);
    let mut warnings = Vec::new();
    if m.ram_total > 0 && m.ram_free < RAM_LOW {
        warnings.push(format!("Only {} of memory is free. Below 4.5 GB the whole computer slows down: close programs you don't need.", gb(m.ram_free)));
    }
    let taken = m.vram_total.saturating_sub(m.vram_free);
    if !m.model_loaded && taken > 1 << 30 {
        warnings.push(format!("Other programs use {} of the graphics card, so less of a model fits on it now.", gb(taken)));
    } else if m.model_loaded && m.vram_free < CARD_RESERVE {
        warnings.push(format!("The graphics card is almost full: {} is free. Close other programs that use it.", gb(m.vram_free)));
    }
    Capacity {
        gpu: m.gpu.clone(),
        cores: m.cores,
        disk_free: m.disk_free,
        fast_gpu_only: Tier { max_bytes: vram.usable.saturating_sub(BESIDE), recommended: fast, max_context: text.map_or(0, |t| t.1), speed: "Fast: a 9B model writes about 50 tokens a second (measured on an 8 GB laptop card)" },
        hybrid_gpu_ram: Tier {
            max_bytes: both.saturating_sub(BESIDE),
            recommended: mixed.map_or("No size in this list fits in this memory".to_string(), |t| format!("{} text {}", class(t), at(t))),
            max_context: mixed.map_or(0, |t| t.1),
            speed: "Slower: about 2 to 10 tokens a second, more for mixture-of-experts models (estimate)",
        },
        ssd_stream_offline: Tier {
            max_bytes: on_disk,
            recommended: if on_disk > 0 { "Mixture-of-experts files only, for a question you can leave alone" } else { "Not enough free disk space: 50 GB stays free" }.to_string(),
            max_context: if on_disk > 0 { 8_192 } else { 0 },
            speed: "Under 1 token a second",
        },
        vram,
        ram,
        warnings,
    }
}

/// The biggest size class that fits in `room` beside `extra`, with the longest chat that still fits.
fn best(room: u64, extra: u64) -> Option<(&'static str, u64)> {
    let fits = |weights: u64, per_token: u64, ctx: u64| weights + per_token * ctx + BUFFERS + extra <= room;
    CLASSES.iter().rev().find_map(|&(name, weights, per_token)| [32_768, 16_384, 8_192].into_iter().find(|&ctx| fits(weights, per_token, ctx)).map(|ctx| (name, ctx)))
}

/// This computer, now. `disk` is a folder on the drive that holds the models.
pub fn this_machine(disk: &std::path::Path, model_loaded: bool) -> Machine {
    let d = DoctorEngine::probe();
    #[cfg(windows)]
    let (gpu, free_now) = (sri_hal::windows_hal::cuda_card_name(), sri_hal::windows_hal::card_free_for_all());
    #[cfg(not(windows))]
    let (gpu, free_now) = (None, None);
    Machine {
        gpu,
        vram_total: d.memory.total_vram_bytes as u64,
        vram_free: free_now.filter(|_| d.memory.total_vram_bytes > 0).unwrap_or(d.memory.free_vram_bytes as u64),
        ram_total: d.memory.total_ram_bytes as u64,
        ram_free: d.memory.free_ram_bytes as u64,
        cores: d.cpu.logical_cores,
        disk_free: crate::maya::download::free_bytes(disk),
        model_loaded,
    }
}

impl Capacity {
    /// `bytes`: what of the model has to be in memory.
    pub fn fits(&self, bytes: u64) -> Fits {
        if bytes <= self.fast_gpu_only.max_bytes {
            Fits::FitsGpu
        } else if bytes <= self.hybrid_gpu_ram.max_bytes {
            Fits::SpillsRam
        } else if bytes <= self.ssd_stream_offline.max_bytes {
            Fits::SsdSlow
        } else {
            Fits::TooLarge
        }
    }
}

#[cfg(test)]
mod capacity_tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn machine(vram: u64, ram: u64) -> Machine {
        Machine { gpu: (vram > 0).then(|| "Card".into()), vram_total: vram * GIB, vram_free: vram * GIB, ram_total: ram * GIB, ram_free: ram * GIB, cores: 16, disk_free: 200_000_000_000, model_loaded: false }
    }

    #[test]
    fn test_what_four_computers_can_run() {
        let c = capacity(&machine(8, 16));
        assert_eq!((c.vram.usable, c.ram.usable), (8 * GIB - (1536 << 20), 16 * GIB - 11 * GIB / 2));
        assert_eq!(c.fast_gpu_only.recommended, "9B Q4_K_M text @ 16K, or 4B Q4_K_M + GPU vision");
        assert_eq!((c.fast_gpu_only.max_context, c.fast_gpu_only.max_bytes), (16_384, 8 * GIB - (1536 << 20) - GIB));
        assert_eq!(c.hybrid_gpu_ram.recommended, "24B Q4_K_M text @ 16K");
        assert_eq!(c.hybrid_gpu_ram.max_bytes, c.vram.usable + c.ram.usable - GIB);
        assert_eq!(c.ssd_stream_offline.max_bytes, 150_000_000_000);
        assert!(c.ssd_stream_offline.speed.contains("Under 1 token a second"));
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);

        let c = capacity(&machine(12, 32));
        assert_eq!(c.fast_gpu_only.recommended, "14B Q4_K_M text @ 8K, or 9B Q4_K_M + GPU vision");
        assert_eq!(c.hybrid_gpu_ram.recommended, "32B Q4_K_M text @ 32K");
        let c = capacity(&machine(24, 64));
        assert_eq!(c.fast_gpu_only.recommended, "32B Q4_K_M + GPU vision @ 8K");
        assert_eq!(c.hybrid_gpu_ram.recommended, "70B Q4_K_M text @ 32K");

        let c = capacity(&machine(0, 16));
        assert_eq!((c.fast_gpu_only.max_bytes, c.fast_gpu_only.max_context, c.vram.usable), (0, 0, 0));
        assert!(c.fast_gpu_only.recommended.contains("No graphics card"));
        assert_eq!(c.hybrid_gpu_ram.recommended, "14B Q4_K_M text @ 8K", "the memory alone");
    }

    #[test]
    fn test_a_tiny_or_full_computer_gives_no_nonsense() {
        let c = capacity(&Machine { disk_free: 20_000_000_000, ..machine(1, 4) });
        assert_eq!((c.vram.usable, c.ram.usable, c.fast_gpu_only.max_bytes, c.hybrid_gpu_ram.max_bytes, c.ssd_stream_offline.max_bytes), (0, 0, 0, 0, 0));
        assert!(c.hybrid_gpu_ram.recommended.contains("No size"), "{:?}", c.hybrid_gpu_ram);
        capacity(&Machine::default());
    }

    #[test]
    fn test_warnings_when_memory_is_taken_now() {
        let m = machine(8, 16);
        let c = capacity(&Machine { ram_free: 4 * GIB, ..m.clone() });
        assert!(c.warnings.len() == 1 && c.warnings[0].contains("4.0 GB") && c.warnings[0].contains("memory"), "{:?}", c.warnings);
        assert_eq!(c.ram.headroom, 0);
        let c = capacity(&Machine { vram_free: 5 * GIB, ..m.clone() });
        assert!(c.warnings.len() == 1 && c.warnings[0].contains("Other programs") && c.warnings[0].contains("3.0 GB"), "{:?}", c.warnings);
        assert_eq!(c.vram.headroom, 5 * GIB - (1536 << 20));
        assert!(capacity(&Machine { vram_free: 2 * GIB, model_loaded: true, ..m.clone() }).warnings.is_empty(), "Maya's own model is no other program");
        assert_eq!(capacity(&Machine { vram_free: GIB, model_loaded: true, ..m }).warnings.len(), 1, "less than the reserve is left");
    }

    #[test]
    fn test_how_a_model_fits() {
        let c = capacity(&machine(8, 16));
        let class = |gb: f64| c.fits((gb * 1e9) as u64);
        assert_eq!([4.2, 5.68, 6.04, 17.0, 72.0, 160.0].map(class), [Fits::FitsGpu, Fits::FitsGpu, Fits::SpillsRam, Fits::SpillsRam, Fits::SsdSlow, Fits::TooLarge]);
        assert_eq!(capacity(&machine(0, 16)).fits(4_200_000_000), Fits::SpillsRam, "no card: the memory holds it");
    }
}
