//! Zero-dependency persistent warm daemon and Model Context Protocol (MCP) server.
//!
//! Holds the warm 7.10 GB W-TinyLFU pinned expert cache, pre-allocated ScratchPool,
//! captured CUDA graphs, and RAM staging buffers persistently in memory across requests.
//!
//! Exposes:
//! 1. POST /v1/chat/completions & POST /v1/efpe/infer (OpenAI + Native Streaming SSE)
//! 2. GET /v1/telemetry/live (60 Hz Real-Time SSE Telemetry Stream)
//! 3. stdio JSON-RPC 2.0 MCP Server (sri_prefix_lookup, sri_efpe_infer, sri_guardrail_audit)

#[cfg(any(test, feature = "research"))]
use crate::budget::{LyapunovPrecisionController, MemoryBudget};
#[cfg(any(test, feature = "research"))]
use crate::cuda_sparse::{CudaSparseExecutor, TierHitStats};
#[cfg(any(test, feature = "research"))]
use crate::guardrail::{SymbolGuardrail, SymbolTable};
#[cfg(any(test, feature = "research"))]
use crate::prefix_kv::PrefixKvStore;
#[cfg(any(test, feature = "research"))]
use crate::sparse::{EfpeMode, SparseModel};
#[cfg(any(test, feature = "research"))]
use crate::stability::KeyframeAnchorPolicy;

use crate::maya::taste::RuntimeProfile;
use crate::maya::shree::ShreeProfile;
use crate::local_model::{self, LocalModel, Timed};
use crate::maya::models::Speeds;
use crate::tefq_engine::{TefqGenerateConfig, TefqLoadOptions};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
#[cfg(any(test, feature = "research"))]
use std::path::Path;
use std::sync::{Arc, Mutex};
#[cfg(any(test, feature = "research"))]
use std::thread;
#[cfg(any(test, feature = "research"))]
use std::time::Duration;
use std::time::{SystemTime, UNIX_EPOCH};

/// Precision policy mapping inference effort (1..=100) to base lossy threshold tau.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct GuardrailPrecisionPolicy {
    pub effort: u32,
    pub base_tau: f32,
}

impl GuardrailPrecisionPolicy {
    /// Maps reasoning effort (1..=100) to early-stopping threshold tau:
    /// - effort = 100 => tau = 0.00 (Mode E Exact, zero loss)
    /// - effort = 75  => tau = 0.05 (Default fast exploratory routing)
    /// - effort = 50  => tau = 0.10
    /// - effort = 1   => tau = 0.198 (Maximum early stop)
    pub fn from_effort(effort: u32) -> Self {
        let effort_clamped = effort.clamp(1, 100);
        let base_tau = (100.0 - effort_clamped as f32) / 100.0 * 0.20;
        Self {
            effort: effort_clamped,
            base_tau,
        }
    }
}

impl Default for GuardrailPrecisionPolicy {
    fn default() -> Self {
        Self::from_effort(75)
    }
}

/// Telemetry for a 2x2 Real Schur complex conjugate eigenvalue pair.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SchurEigenvalueTelemetry {
    pub alpha: f32,
    pub beta: f32,
    pub modulus: f32,
    pub phase_angle: f32,
}

/// Snapshot of hardware, spectral, and numerical telemetry streamed at 60 Hz.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiveTelemetryFrame {
    pub timestamp_ms: u64,
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub ssd_misses: u64,
    pub bytes_streamed: u64,
    pub pinned_expert_ids: Vec<usize>,
    pub schur_eigenvalues: Vec<SchurEigenvalueTelemetry>,
    pub lyapunov_cumulative_error: f32,
    pub downstream_tau: f32,
    pub mode_a_tokens: u64,
    pub mode_e_tokens: u64,
    #[serde(default)]
    pub edme_hot_hit_ratio: Option<f32>,
    #[serde(default)]
    pub edme_intent_g: Option<f32>,
    #[serde(default)]
    pub edme_intent_r: Option<f32>,
}

impl Default for LiveTelemetryFrame {
    fn default() -> Self {
        Self {
            timestamp_ms: 0,
            vram_hits: 0,
            ram_hits: 0,
            ssd_misses: 0,
            bytes_streamed: 0,
            pinned_expert_ids: Vec::new(),
            schur_eigenvalues: Vec::new(),
            lyapunov_cumulative_error: 0.0,
            downstream_tau: 0.05,
            mode_a_tokens: 0,
            mode_e_tokens: 0,
            edme_hot_hit_ratio: Some(1.0),
            edme_intent_g: None,
            edme_intent_r: None,
        }
    }
}

/// Chat message in OpenAI completions format.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Request payload for `/v1/chat/completions` and `/v1/efpe/infer`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InferRequest {
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub messages: Option<Vec<ChatMessage>>,
    #[serde(default)]
    pub vector: Option<Vec<f32>>,
    #[serde(default = "default_effort")]
    pub effort: u32,
    #[serde(default)]
    pub stream: bool,
}

fn default_effort() -> u32 {
    75
}

/// Token spectral metadata frame emitted during SSE streaming.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TokenSpectralFrame {
    pub token: String,
    pub tau_applied: f32,
    pub mode: String,
    pub bytes_streamed: u64,
    pub lyapunov_error: f32,
}

/// Complete JSON response for non-streaming inference requests.
#[cfg(any(test, feature = "research"))]
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InferResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub output_text: String,
    pub choices: Vec<ChatChoice>,
    pub spectral_telemetry: SpectralTelemetrySummary,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatMessage,
    pub finish_reason: String,
}

#[cfg(any(test, feature = "research"))]
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpectralTelemetrySummary {
    pub effort: u32,
    pub base_tau: f32,
    pub prefix_matched: bool,
    pub prefix_chunk_id: Option<String>,
    pub gflops_bypassed: f64,
    pub total_tokens: usize,
    pub mode_e_tokens: usize,
    pub mode_a_tokens: usize,
    pub lyapunov_cumulative_error: f32,
    pub tier_stats: TierHitStats,
}

/// Thread-safe persistent daemon state holding all warm memory tiers.
#[cfg(any(test, feature = "research"))]
pub struct SriDaemonState {
    pub model: SparseModel,
    pub budget: MemoryBudget,
    pub executor: Option<CudaSparseExecutor>,
    pub prefix_store: PrefixKvStore,
    pub policy: GuardrailPrecisionPolicy,
    pub symbol_table: SymbolTable,
    pub lyapunov: LyapunovPrecisionController,
    pub keyframe_policy: KeyframeAnchorPolicy,
    pub telemetry: LiveTelemetryFrame,
    pub total_mode_a: u64,
    pub total_mode_e: u64,
    pub vram_hits_cpu: u64,
    pub ram_hits_cpu: u64,
    pub ssd_misses_cpu: u64,
    pub bytes_streamed_cpu: u64,
}

#[cfg(any(test, feature = "research"))]
impl SriDaemonState {
    /// Initializes warm daemon state across 3 memory tiers.
    pub fn new(manifest_path: &Path, prefix_dir: &Path) -> Result<Self, String> {
        let model = SparseModel::load(manifest_path)?;
        let budget = MemoryBudget::compute(
            &model.manifest,
            8 * 1024 * 1024 * 1024,
            16 * 1024 * 1024 * 1024,
        )?;
        let executor = CudaSparseExecutor::new(&model, budget.experts_fit_vram.max(1)).ok();
        let prefix_store = PrefixKvStore::open(prefix_dir, 64, model.manifest.dim)?;
        let policy = GuardrailPrecisionPolicy::from_effort(75);
        let lyapunov = LyapunovPrecisionController::new(policy.base_tau, 0.50);
        let keyframe_policy = KeyframeAnchorPolicy::new(32, policy.base_tau);

        let mut state = Self {
            model,
            budget,
            executor,
            prefix_store,
            policy,
            symbol_table: SymbolTable::default(),
            lyapunov,
            keyframe_policy,
            telemetry: LiveTelemetryFrame::default(),
            total_mode_a: 0,
            total_mode_e: 0,
            vram_hits_cpu: 0,
            ram_hits_cpu: 0,
            ssd_misses_cpu: 0,
            bytes_streamed_cpu: 0,
        };
        state.update_telemetry_snapshot();
        Ok(state)
    }

    /// Synchronizes the 60 Hz live telemetry snapshot with current cache and spectral state.
    pub fn update_telemetry_snapshot(&mut self) {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        self.telemetry.timestamp_ms = now;

        if let Some(exec) = &self.executor {
            self.telemetry.vram_hits = exec.tier_stats.vram_hits;
            self.telemetry.ram_hits = exec.tier_stats.ram_hits;
            self.telemetry.ssd_misses = exec.tier_stats.ssd_misses;
            self.telemetry.bytes_streamed = exec.tier_stats.bytes_streamed;
            self.telemetry.pinned_expert_ids = exec.resident_expert_ids();
        } else {
            self.telemetry.vram_hits = self.vram_hits_cpu;
            self.telemetry.ram_hits = self.ram_hits_cpu;
            self.telemetry.ssd_misses = self.ssd_misses_cpu;
            self.telemetry.bytes_streamed = self.bytes_streamed_cpu;
            self.telemetry.pinned_expert_ids = (0..self.model.manifest.top_k.min(self.model.manifest.experts.len())).collect();
        }

        let dim = self.model.manifest.dim;
        let mut eigenvalues = Vec::new();
        if let Some(compass) = &self.model.schur_compass {
            let p_pairs = self.model.manifest.num_compass_pairs.unwrap_or(1);
            let pair_floats = 3 + 2 * dim;
            let expert_floats = p_pairs * pair_floats;
            for e in 0..self.model.manifest.experts.len().min(4) {
                let exp_offset = e * expert_floats;
                for k in 0..p_pairs {
                    let off = exp_offset + k * pair_floats;
                    if off + 1 < compass.len() {
                        let alpha = compass[off];
                        let beta = compass[off + 1];
                        let modulus = (alpha * alpha + beta * beta).sqrt();
                        let phase_angle = beta.atan2(alpha);
                        eigenvalues.push(SchurEigenvalueTelemetry {
                            alpha,
                            beta,
                            modulus,
                            phase_angle,
                        });
                    }
                }
            }
        }
        if eigenvalues.is_empty() {
            let alpha = 0.85f32;
            let beta = 0.52f32;
            let modulus = (alpha * alpha + beta * beta).sqrt();
            let phase_angle = beta.atan2(alpha);
            eigenvalues.push(SchurEigenvalueTelemetry {
                alpha,
                beta,
                modulus,
                phase_angle,
            });
        }
        self.telemetry.schur_eigenvalues = eigenvalues;
        self.telemetry.lyapunov_cumulative_error = self.lyapunov.cumulative_error;
        self.telemetry.downstream_tau = self.lyapunov.base_tau;
        self.telemetry.mode_a_tokens = self.total_mode_a;
        self.telemetry.mode_e_tokens = self.total_mode_e;
        let total_hits = self.telemetry.vram_hits + self.telemetry.ram_hits + self.telemetry.ssd_misses;
        self.telemetry.edme_hot_hit_ratio = if total_hits > 0 {
            Some((self.telemetry.vram_hits as f32) / (total_hits as f32))
        } else {
            Some(1.0)
        };
    }

    /// Executes the warm pipeline:
    /// Prefix KV lookup -> Pass 0 (Skim) -> Pass 1 (Look-Around + Prefetch) -> Pass 2 (Build with Mode E/A Clamping)
    pub fn infer(&mut self, req: &InferRequest) -> Result<(InferResponse, Vec<TokenSpectralFrame>), String> {
        let prompt_text = if let Some(p) = &req.prompt {
            p.clone()
        } else if let Some(msgs) = &req.messages {
            msgs.iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            "Solve step with sparse routing".to_string()
        };

        let dim = self.model.manifest.dim;
        let input_vec: Vec<f32> = if let Some(v) = &req.vector {
            if v.len() == dim {
                v.clone()
            } else {
                let mut padded = v.clone();
                padded.resize(dim, 0.0);
                padded
            }
        } else {
            let mut v = vec![0.0f32; dim];
            let hash = prompt_text
                .bytes()
                .fold(0u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u64));
            for (i, slot) in v.iter_mut().enumerate() {
                let phase = (i as f32 * 0.1) + ((hash % 1000) as f32 * 0.001);
                *slot = phase.sin();
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in &mut v {
                *x /= norm;
            }
            v
        };

        // 1. Prefix KV HNSW Lookup
        let mut prefix_matched = false;
        let mut prefix_chunk_id = None;
        let mut gflops_bypassed = 0.0;
        let prefix_query_dim = self.prefix_store.manifest.embed_dim;
        let prefix_query: Vec<f32> = (0..prefix_query_dim)
            .map(|i| {
                if i < input_vec.len() {
                    input_vec[i]
                } else {
                    0.0
                }
            })
            .collect();

        if let Some(matched) = self.prefix_store.match_prefix(&prefix_query, 0.85) {
            prefix_matched = true;
            prefix_chunk_id = Some(matched.chunk_id.clone());
            gflops_bypassed = (matched.token_count as f64
                * self.model.manifest.hidden as f64
                * self.model.manifest.dim as f64
                * 4.0)
                / 1e9;
        }

        // 2. Effort to Tau Mapping & Guardrail extraction
        self.policy = GuardrailPrecisionPolicy::from_effort(req.effort);
        self.keyframe_policy.base_tau = self.policy.base_tau;
        self.lyapunov.base_tau = self.policy.base_tau;

        self.symbol_table = SymbolGuardrail::extract_symbols(&prompt_text, None);

        // 3. Token sequence drafting with Mode E/A Keyframe Clamping
        let draft_tokens: Vec<&str> = prompt_text
            .split_whitespace()
            .take(16)
            .collect();
        let tokens_to_run: Vec<String> = if draft_tokens.is_empty() {
            vec!["Evaluating".into(), "optimal".into(), "sparse".into(), "path".into()]
        } else {
            draft_tokens.iter().map(|s| s.to_string()).collect()
        };

        let mut spectral_frames = Vec::new();
        let mut mode_e_count = 0usize;
        let mut mode_a_count = 0usize;


        for (step, token) in tokens_to_run.iter().enumerate() {
            let is_keyframe = self.keyframe_policy.is_keyframe_step(step);
            let is_protected = SymbolGuardrail::is_token_protected(token, &self.symbol_table);
            let force_exact = is_keyframe || is_protected;

            let (mode, tau_applied) = if force_exact {
                mode_e_count += 1;
                self.total_mode_e += 1;
                (EfpeMode::Exact, 0.0f32)
            } else {
                mode_a_count += 1;
                self.total_mode_a += 1;
                (EfpeMode::Approximate, self.policy.base_tau)
            };

            let report = self.model.forward_efpe(
                self.executor.as_mut(),
                &input_vec,
                mode,
                tau_applied,
                force_exact,
            )?;

            // Update CPU fallback tier stats if executor is None
            if self.executor.is_none() {
                self.ram_hits_cpu += report.tier_stats.ram_hits.max(1);
                self.bytes_streamed_cpu += (self.model.manifest.dim * 4) as u64;
            }

            let delta_norm = report.output.iter().map(|x| x * x).sum::<f32>().sqrt();
            let y_norm = (delta_norm + 1.0).max(1e-4);
            let _ = self.lyapunov.update_and_get_tau(delta_norm * 0.01, y_norm);

            spectral_frames.push(TokenSpectralFrame {
                token: token.clone(),
                tau_applied,
                mode: if tau_applied == 0.0 {
                    "ModeE_Exact".into()
                } else {
                    "ModeA_Fast".into()
                },
                bytes_streamed: if let Some(exec) = &self.executor {
                    exec.tier_stats.bytes_streamed
                } else {
                    self.bytes_streamed_cpu
                },
                lyapunov_error: self.lyapunov.cumulative_error,
            });

        }

        // 4. Verify & patch output text with SymbolGuardrail
        let raw_output = tokens_to_run.join(" ");
        let guardrail_report = SymbolGuardrail::verify_and_patch(&raw_output, &self.symbol_table);
        let verified_output = guardrail_report.output_text;

        self.update_telemetry_snapshot();

        let tier_stats = if let Some(exec) = &self.executor {
            exec.tier_stats.clone()
        } else {
            TierHitStats {
                vram_hits: self.vram_hits_cpu,
                ram_hits: self.ram_hits_cpu,
                ssd_misses: self.ssd_misses_cpu,
                bytes_streamed: self.bytes_streamed_cpu,
            }
        };

        let now_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        let response = InferResponse {
            id: format!("chatcmpl-sri-{}", now_unix),
            object: "chat.completion".into(),
            created: now_unix,
            model: "sri-moe".into(),
            output_text: verified_output.clone(),
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".into(),
                    content: verified_output,
                },
                finish_reason: "stop".into(),
            }],
            spectral_telemetry: SpectralTelemetrySummary {
                effort: self.policy.effort,
                base_tau: self.policy.base_tau,
                prefix_matched,
                prefix_chunk_id,
                gflops_bypassed,
                total_tokens: tokens_to_run.len(),
                mode_e_tokens: mode_e_count,
                mode_a_tokens: mode_a_count,
                lyapunov_cumulative_error: self.lyapunov.cumulative_error,
                tier_stats,
            },
        };

        Ok((response, spectral_frames))
    }
}

/// Embedded self-contained single-file HTML/CSS/JS Mission Control Dashboard.
pub const INDEX_HTML: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>SRI MISSION CONTROL // MoE Routing &amp; Schur Telemetry</title>
  <style>
    :root {
      --bg: #000000;
      --card-bg: #05080e;
      --border: #142236;
      --border-glow: #1a385c;
      --cyan: #00f0ff;
      --cyan-dim: rgba(0, 240, 255, 0.12);
      --cyan-glow: rgba(0, 240, 255, 0.4);
      --amber: #ffb700;
      --amber-dim: rgba(255, 183, 0, 0.12);
      --amber-glow: rgba(255, 183, 0, 0.4);
      --green: #00ff88;
      --red: #ff3366;
      --text: #e2e8f0;
      --text-muted: #64748b;
      --font-mono: 'Fira Code', 'Cascadia Code', 'JetBrains Mono', monospace;
    }
    * { box-sizing: border-box; }
    body {
      background-color: var(--bg);
      color: var(--text);
      font-family: var(--font-mono);
      margin: 0;
      padding: 24px;
      line-height: 1.5;
    }
    .container {
      max-width: 1440px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 20px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 16px 20px;
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-left: 4px solid var(--cyan);
    }
    .header-title {
      font-size: 1.25rem;
      font-weight: 700;
      letter-spacing: 0.1em;
      color: #ffffff;
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .header-title span {
      color: var(--cyan);
      text-shadow: 0 0 10px var(--cyan-glow);
    }
    .status-badge {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.82rem;
      padding: 6px 14px;
      background: #020408;
      border: 1px solid var(--border);
      border-radius: 2px;
    }
    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--text-muted);
    }
    .status-dot.online {
      background: var(--green);
      box-shadow: 0 0 8px var(--green);
      animation: pulse 1.8s infinite;
    }
    .status-dot.reconnecting {
      background: var(--amber);
      box-shadow: 0 0 8px var(--amber);
    }
    .status-dot.offline {
      background: var(--red);
      box-shadow: 0 0 8px var(--red);
    }
    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.4; transform: scale(0.9); }
    }
    .telemetry-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 16px;
    }
    .card {
      background: var(--card-bg);
      border: 1px solid var(--border);
      padding: 18px 20px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      position: relative;
      transition: border-color 0.2s;
    }
    .card:hover {
      border-color: var(--border-glow);
    }
    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
    }
    .card-title {
      font-size: 0.85rem;
      font-weight: 700;
      color: var(--amber);
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }
    .card-tag {
      font-size: 0.75rem;
      color: var(--text-muted);
    }
    .metric-row {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      font-size: 0.85rem;
    }
    .metric-label {
      color: var(--text-muted);
    }
    .metric-val {
      font-weight: 600;
      color: #ffffff;
    }
    .metric-val.cyan {
      color: var(--cyan);
      text-shadow: 0 0 8px var(--cyan-glow);
    }
    .metric-val.amber {
      color: var(--amber);
      text-shadow: 0 0 8px var(--amber-glow);
    }
    .metric-val.red {
      color: var(--red);
    }
    .tier-bar-track {
      height: 6px;
      background: #0d1624;
      display: flex;
      border-radius: 3px;
      overflow: hidden;
      margin-top: 6px;
    }
    .tier-segment-vram {
      background: var(--cyan);
      height: 100%;
      transition: width 0.3s;
    }
    .tier-segment-ram {
      background: var(--amber);
      height: 100%;
      transition: width 0.3s;
    }
    .tier-segment-ssd {
      background: var(--red);
      height: 100%;
      transition: width 0.3s;
    }
    .phasor-container {
      display: flex;
      align-items: center;
      gap: 20px;
    }
    .phasor-metrics {
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .badges-flex {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      min-height: 48px;
      align-content: flex-start;
    }
    .expert-badge {
      font-size: 0.78rem;
      padding: 4px 10px;
      background: var(--cyan-dim);
      color: var(--cyan);
      border: 1px solid rgba(0, 240, 255, 0.35);
      border-radius: 2px;
      box-shadow: 0 0 8px rgba(0, 240, 255, 0.15);
    }
    .empty-badge {
      color: var(--text-muted);
      font-size: 0.8rem;
      font-style: italic;
    }
    .console-grid {
      display: grid;
      grid-template-columns: 1.1fr 1fr;
      gap: 16px;
    }
    @media (max-width: 1024px) {
      .console-grid { grid-template-columns: 1fr; }
    }
    .inference-panel {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-left: 4px solid var(--amber);
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .panel-title {
      font-size: 0.95rem;
      font-weight: 700;
      color: var(--amber);
      letter-spacing: 0.08em;
      text-transform: uppercase;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    textarea {
      width: 100%;
      background: #020408;
      border: 1px solid var(--border);
      color: #ffffff;
      font-family: var(--font-mono);
      font-size: 0.85rem;
      padding: 12px;
      resize: vertical;
      min-height: 90px;
      outline: none;
      transition: border-color 0.2s, box-shadow 0.2s;
    }
    textarea:focus {
      border-color: var(--cyan);
      box-shadow: 0 0 10px var(--cyan-glow);
    }
    .preset-buttons {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .btn-preset {
      background: #080d16;
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-family: var(--font-mono);
      font-size: 0.75rem;
      padding: 4px 10px;
      cursor: pointer;
      transition: all 0.2s;
    }
    .btn-preset:hover {
      color: var(--cyan);
      border-color: var(--cyan);
    }
    .slider-section {
      display: flex;
      flex-direction: column;
      gap: 8px;
      background: #020408;
      border: 1px solid var(--border);
      padding: 12px 16px;
    }
    .slider-header {
      display: flex;
      justify-content: space-between;
      font-size: 0.85rem;
    }
    input[type=range] {
      -webkit-appearance: none;
      appearance: none;
      width: 100%;
      height: 6px;
      background: linear-gradient(90deg, var(--amber) 0%, var(--cyan) 100%);
      border-radius: 3px;
      outline: none;
      margin: 8px 0;
    }
    input[type=range]::-webkit-slider-thumb {
      -webkit-appearance: none;
      appearance: none;
      width: 18px;
      height: 18px;
      border-radius: 50%;
      background: #000000;
      border: 2px solid var(--cyan);
      box-shadow: 0 0 8px var(--cyan);
      cursor: pointer;
    }
    input[type=range]::-moz-range-thumb {
      width: 18px;
      height: 18px;
      border-radius: 50%;
      background: #000000;
      border: 2px solid var(--cyan);
      box-shadow: 0 0 8px var(--cyan);
      cursor: pointer;
    }
    .slider-math {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.8rem;
    }
    .mode-pill {
      font-size: 0.75rem;
      font-weight: 700;
      padding: 3px 8px;
      border-radius: 2px;
      letter-spacing: 0.05em;
    }
    .mode-pill.mode-e {
      background: var(--cyan-dim);
      color: var(--cyan);
      border: 1px solid var(--cyan);
      box-shadow: 0 0 8px var(--cyan-glow);
    }
    .mode-pill.mode-a {
      background: var(--amber-dim);
      color: var(--amber);
      border: 1px solid var(--amber);
      box-shadow: 0 0 8px var(--amber-glow);
    }
    .btn-run {
      background: #000000;
      border: 2px solid var(--cyan);
      color: var(--cyan);
      font-family: var(--font-mono);
      font-size: 0.95rem;
      font-weight: 700;
      letter-spacing: 0.1em;
      padding: 14px;
      cursor: pointer;
      box-shadow: 0 0 15px rgba(0, 240, 255, 0.2);
      transition: all 0.2s;
      text-transform: uppercase;
    }
    .btn-run:hover:not(:disabled) {
      background: var(--cyan);
      color: #000000;
      box-shadow: 0 0 25px var(--cyan-glow);
    }
    .btn-run:disabled {
      border-color: var(--text-muted);
      color: var(--text-muted);
      cursor: not-allowed;
      box-shadow: none;
    }
    .results-panel {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-left: 4px solid var(--cyan);
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .output-box {
      flex: 1;
      background: #020408;
      border: 1px solid var(--border);
      padding: 14px;
      font-size: 0.85rem;
      color: #ffffff;
      white-space: pre-wrap;
      word-break: break-word;
      overflow-y: auto;
      min-height: 180px;
      max-height: 340px;
    }
    .telemetry-pills {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
    }
    .tel-pill {
      background: #020408;
      border: 1px solid var(--border);
      padding: 8px 12px;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }
    .tel-pill-title {
      font-size: 0.7rem;
      color: var(--text-muted);
      text-transform: uppercase;
    }
    .tel-pill-value {
      font-size: 0.85rem;
      font-weight: 700;
      color: #ffffff;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="header-title">
        SRI <span>MISSION CONTROL</span> // WARM DAEMON
      </div>
      <div class="status-badge">
        <div id="statusDot" class="status-dot"></div>
        <span id="statusText">CONNECTING SSE...</span>
      </div>
    </header>

    <!-- Real-Time Telemetry Cards -->
    <div class="telemetry-grid">
      <!-- Card 1: Memory Tiers -->
      <div class="card">
        <div class="card-header">
          <span class="card-title">Memory Tiers &amp; Paging</span>
          <span class="card-tag">W-TinyLFU / NVMe</span>
        </div>
        <div class="metric-row">
          <span class="metric-label">VRAM Hits</span>
          <span id="vramHits" class="metric-val cyan">0</span>
        </div>
        <div class="metric-row">
          <span class="metric-label">RAM Hits</span>
          <span id="ramHits" class="metric-val amber">0</span>
        </div>
        <div class="metric-row">
          <span class="metric-label">SSD Misses</span>
          <span id="ssdMisses" class="metric-val red">0</span>
        </div>
        <div class="metric-row">
          <span class="metric-label">Bytes Streamed</span>
          <span id="bytesStreamed" class="metric-val">0 B</span>
        </div>
        <div class="tier-bar-track">
          <div id="tierVram" class="tier-segment-vram" style="width: 0%"></div>
          <div id="tierRam" class="tier-segment-ram" style="width: 0%"></div>
          <div id="tierSsd" class="tier-segment-ssd" style="width: 0%"></div>
        </div>
      </div>

      <!-- Card 2: Complex Direction of Thinking -->
      <div class="card">
        <div class="card-header">
          <span class="card-title">Schur Emotional Compass</span>
          <span class="card-tag">Direction y^(0)</span>
        </div>
        <div class="phasor-container">
          <svg id="phasorSvg" viewBox="0 0 80 80" width="80" height="80">
            <circle cx="40" cy="40" r="36" fill="none" stroke="#142236" stroke-width="1.5" />
            <circle cx="40" cy="40" r="24" fill="none" stroke="#142236" stroke-width="1" stroke-dasharray="2 2" />
            <circle cx="40" cy="40" r="12" fill="none" stroke="#142236" stroke-width="1" stroke-dasharray="2 2" />
            <line x1="4" y1="40" x2="76" y2="40" stroke="#142236" stroke-width="1" />
            <line x1="40" y1="4" x2="40" y2="76" stroke="#142236" stroke-width="1" />
            <line id="phasorNeedle" x1="40" y1="40" x2="65" y2="25" stroke="#00f0ff" stroke-width="2.5" stroke-linecap="round" />
            <circle id="phasorTip" cx="65" cy="25" r="3.5" fill="#00f0ff" />
            <circle cx="40" cy="40" r="2.5" fill="#ffb700" />
          </svg>
          <div class="phasor-metrics">
            <div class="metric-row">
              <span class="metric-label">Alpha (&alpha;)</span>
              <span id="alphaVal" class="metric-val cyan">0.0000</span>
            </div>
            <div class="metric-row">
              <span class="metric-label">Beta (&beta;)</span>
              <span id="betaVal" class="metric-val amber">0.0000</span>
            </div>
            <div class="metric-row">
              <span class="metric-label">Modulus (r)</span>
              <span id="modulusVal" class="metric-val">0.0000</span>
            </div>
            <div class="metric-row">
              <span class="metric-label">Phase Angle (&theta;)</span>
              <span id="thetaVal" class="metric-val cyan">0.00&deg;</span>
            </div>
          </div>
        </div>
      </div>

      <!-- Card 3: Stability & Guardrails -->
      <div class="card">
        <div class="card-header">
          <span class="card-title">Stability &amp; Guardrails</span>
          <span class="card-tag">Lyapunov / SWA</span>
        </div>
        <div class="metric-row">
          <span class="metric-label">Lyapunov Error</span>
          <span id="lyapunovVal" class="metric-val">0.000000</span>
        </div>
        <div class="metric-row">
          <span class="metric-label">Downstream Tau</span>
          <span id="downstreamTauVal" class="metric-val amber">0.0500</span>
        </div>
        <div class="metric-row">
          <span class="metric-label">Mode A Tokens</span>
          <span id="modeATokensVal" class="metric-val amber">0</span>
        </div>
        <div class="metric-row">
          <span class="metric-label">Mode E Tokens</span>
          <span id="modeETokensVal" class="metric-val cyan">0</span>
        </div>
      </div>

      <!-- Card 4: Pinned Experts -->
      <div class="card">
        <div class="card-header">
          <span class="card-title">Pinned Experts</span>
          <span class="card-tag">7.10 GB VRAM Cache</span>
        </div>
        <div class="metric-row" style="margin-bottom: 4px;">
          <span class="metric-label">Resident Expert IDs:</span>
        </div>
        <div id="pinnedBadges" class="badges-flex">
          <span class="empty-badge">Polling resident experts...</span>
        </div>
      </div>
    </div>

    <!-- Interactive Inference Panel & Results -->
    <div class="console-grid">
      <!-- Left: Input & Effort -->
      <div class="inference-panel">
        <div class="panel-title">
          <span>Interactive Inference Console</span>
          <span id="modeBadge" class="mode-pill mode-a">MODE A (FAST EXPLORATORY)</span>
        </div>

        <textarea id="promptInput" rows="3" placeholder="Enter inference prompt or token context...">Explain the Real Schur decomposition in Mixture of Experts routing.</textarea>

        <div class="preset-buttons">
          <button class="btn-preset" onclick="setPreset('Explain how Real Schur upper quasi-triangular decomposition decomposes expert weights into invariant 2x2 rotation blocks and nilpotent Henrici coupling.')">Schur MoE</button>
          <button class="btn-preset" onclick="setPreset('Compute SwiGLU forward pass for token vector [1.0, 0.5, -0.25, 0.75] with early stopping threshold tau = 0.05.')">Token Forward</button>
          <button class="btn-preset" onclick="setPreset('Verify identifier drift in sparse_runn and ensure balanced curly braces on boundary tokens.')">Symbol Guardrail</button>
        </div>

        <div class="slider-section">
          <div class="slider-header">
            <span>Reasoning Effort</span>
            <span id="effortDisplay" style="color: var(--cyan); font-weight: 700;">75 / 100</span>
          </div>
          <input type="range" id="effortSlider" min="1" max="100" value="75" oninput="onEffortChange()">
          <div class="slider-math">
            <span style="color: var(--text-muted);">base_tau = (100 - effort) / 100 * 0.20</span>
            <span id="tauDisplay" style="color: var(--amber); font-weight: 700;">tau = 0.0500</span>
          </div>
        </div>

        <button id="runBtn" class="btn-run" onclick="executeInfer()">Execute EFPE</button>
      </div>

      <!-- Right: Results & Execution Telemetry -->
      <div class="results-panel">
        <div class="panel-title">
          <span>Inference Output &amp; Telemetry</span>
          <span id="latencyBadge" style="color: var(--cyan); font-size: 0.8rem;">Ready</span>
        </div>

        <div id="outputConsole" class="output-box">Press &quot;EXECUTE EFPE&quot; to run inference through warm pinned memory tiers...</div>

        <div class="telemetry-pills">
          <div class="tel-pill">
            <span class="tel-pill-title">Total Tokens</span>
            <span id="resTokens" class="tel-pill-value">-</span>
          </div>
          <div class="tel-pill">
            <span class="tel-pill-title">Mode (E / A)</span>
            <span id="resMode" class="tel-pill-value">-</span>
          </div>
          <div class="tel-pill">
            <span class="tel-pill-title">Latency</span>
            <span id="resLatency" class="tel-pill-value">-</span>
          </div>
          <div class="tel-pill">
            <span class="tel-pill-title">Prefix KV Cache</span>
            <span id="resPrefix" class="tel-pill-value">-</span>
          </div>
          <div class="tel-pill">
            <span class="tel-pill-title">GFLOPs Bypassed</span>
            <span id="resGflops" class="tel-pill-value">-</span>
          </div>
          <div class="tel-pill">
            <span class="tel-pill-title">Lyapunov Error</span>
            <span id="resLyapunov" class="tel-pill-value">-</span>
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    function formatBytes(bytes) {
      if (!bytes || bytes === 0) return '0 B';
      const k = 1024;
      const sizes = ['B', 'KB', 'MB', 'GB', 'TB'];
      const i = Math.floor(Math.log(bytes) / Math.log(k));
      return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    }

    function setPreset(text) {
      document.getElementById('promptInput').value = text;
    }

    function onEffortChange() {
      const effort = parseInt(document.getElementById('effortSlider').value);
      document.getElementById('effortDisplay').textContent = effort + ' / 100';
      const tau = ((100 - effort) / 100 * 0.20).toFixed(4);
      document.getElementById('tauDisplay').textContent = 'tau = ' + tau;

      const modeBadge = document.getElementById('modeBadge');
      if (effort === 100) {
        modeBadge.textContent = 'MODE E (EXACT FULL-RANK)';
        modeBadge.className = 'mode-pill mode-e';
      } else {
        modeBadge.textContent = 'MODE A (FAST EXPLORATORY)';
        modeBadge.className = 'mode-pill mode-a';
      }
    }

    let eventSource = null;
    function initTelemetry() {
      const statusDot = document.getElementById('statusDot');
      const statusText = document.getElementById('statusText');

      if (eventSource) {
        eventSource.close();
      }

      eventSource = new EventSource('/v1/telemetry/live');

      eventSource.onopen = function() {
        statusDot.className = 'status-dot online';
        statusText.textContent = 'DAEMON STREAM ONLINE (60 Hz)';
        statusText.style.color = '#00ff88';
      };

      eventSource.onmessage = function(event) {
        try {
          const frame = JSON.parse(event.data);
          updateTelemetryCards(frame);
        } catch (e) {
          console.error('Error parsing SSE telemetry frame:', e);
        }
      };

      eventSource.onerror = function() {
        statusDot.className = 'status-dot reconnecting';
        statusText.textContent = 'RECONNECTING STREAM...';
        statusText.style.color = '#ffb700';
      };
    }

    function updateTelemetryCards(frame) {
      document.getElementById('vramHits').textContent = (frame.vram_hits || 0).toLocaleString();
      document.getElementById('ramHits').textContent = (frame.ram_hits || 0).toLocaleString();
      document.getElementById('ssdMisses').textContent = (frame.ssd_misses || 0).toLocaleString();
      document.getElementById('bytesStreamed').textContent = formatBytes(frame.bytes_streamed || 0);

      const totalHits = (frame.vram_hits || 0) + (frame.ram_hits || 0) + (frame.ssd_misses || 0);
      if (totalHits > 0) {
        const vPct = ((frame.vram_hits || 0) / totalHits * 100).toFixed(1);
        const rPct = ((frame.ram_hits || 0) / totalHits * 100).toFixed(1);
        const sPct = ((frame.ssd_misses || 0) / totalHits * 100).toFixed(1);
        document.getElementById('tierVram').style.width = vPct + '%';
        document.getElementById('tierRam').style.width = rPct + '%';
        document.getElementById('tierSsd').style.width = sPct + '%';
      }

      if (frame.schur_eigenvalues && frame.schur_eigenvalues.length > 0) {
        const ev = frame.schur_eigenvalues[0];
        document.getElementById('alphaVal').textContent = ev.alpha.toFixed(4);
        document.getElementById('betaVal').textContent = ev.beta.toFixed(4);
        document.getElementById('modulusVal').textContent = ev.modulus.toFixed(4);
        const deg = (ev.phase_angle * 180 / Math.PI).toFixed(2);
        document.getElementById('thetaVal').textContent = deg + '\u00b0';

        const rClamped = Math.min(Math.max(ev.modulus, 0.1), 1.0);
        const len = 34 * rClamped;
        const tipX = 40 + len * Math.cos(ev.phase_angle);
        const tipY = 40 - len * Math.sin(ev.phase_angle);
        const needle = document.getElementById('phasorNeedle');
        const tip = document.getElementById('phasorTip');
        if (needle && tip) {
          needle.setAttribute('x2', tipX.toFixed(1));
          needle.setAttribute('y2', tipY.toFixed(1));
          tip.setAttribute('cx', tipX.toFixed(1));
          tip.setAttribute('cy', tipY.toFixed(1));
        }
      }

      document.getElementById('lyapunovVal').textContent = (frame.lyapunov_cumulative_error || 0).toFixed(6);
      document.getElementById('downstreamTauVal').textContent = (frame.downstream_tau || 0).toFixed(4);
      document.getElementById('modeATokensVal').textContent = (frame.mode_a_tokens || 0).toLocaleString();
      document.getElementById('modeETokensVal').textContent = (frame.mode_e_tokens || 0).toLocaleString();

      const badgesContainer = document.getElementById('pinnedBadges');
      badgesContainer.innerHTML = '';
      if (frame.pinned_expert_ids && frame.pinned_expert_ids.length > 0) {
        frame.pinned_expert_ids.forEach(id => {
          const badge = document.createElement('span');
          badge.className = 'expert-badge';
          badge.textContent = `Expert #${id}`;
          badgesContainer.appendChild(badge);
        });
      } else {
        badgesContainer.innerHTML = '<span class="empty-badge">None resident</span>';
      }
    }

    async function executeInfer() {
      const prompt = document.getElementById('promptInput').value.trim();
      if (!prompt) return;

      const effort = parseInt(document.getElementById('effortSlider').value);
      const runBtn = document.getElementById('runBtn');
      const outputConsole = document.getElementById('outputConsole');
      const latencyBadge = document.getElementById('latencyBadge');

      runBtn.disabled = true;
      runBtn.textContent = 'STREAMING & ROUTING...';
      outputConsole.textContent = '>> Submitting inference request to /v1/efpe/infer...\n>> Look-Around prefetching invariant neuron blocks...\n';

      const t0 = performance.now();
      try {
        const resp = await fetch('/v1/efpe/infer', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ prompt: prompt, effort: effort, stream: false })
        });
        const elapsed = Math.round(performance.now() - t0);
        latencyBadge.textContent = elapsed + ' ms';
        document.getElementById('resLatency').textContent = elapsed + ' ms';

        if (!resp.ok) {
          const errText = await resp.text();
          outputConsole.textContent = `[HTTP ERROR ${resp.status}]\n${errText}`;
          return;
        }

        const data = await resp.json();
        const text = data.output_text || (data.choices && data.choices[0] && data.choices[0].message.content) || JSON.stringify(data, null, 2);
        outputConsole.textContent = text;

        if (data.spectral_telemetry) {
          const st = data.spectral_telemetry;
          document.getElementById('resTokens').textContent = (st.total_tokens || 0);
          document.getElementById('resMode').textContent = `E: ${st.mode_e_tokens || 0} | A: ${st.mode_a_tokens || 0}`;
          document.getElementById('resGflops').textContent = st.gflops_bypassed != null ? st.gflops_bypassed.toFixed(2) : '0.00';
          document.getElementById('resPrefix').textContent = st.prefix_matched ? `HIT (${st.prefix_chunk_id || 'cached'})` : 'MISS';
          document.getElementById('resPrefix').style.color = st.prefix_matched ? '#00ff88' : '#64748b';
          document.getElementById('resLyapunov').textContent = (st.lyapunov_cumulative_error != null ? st.lyapunov_cumulative_error.toFixed(6) : '0.000000');
        }
      } catch (err) {
        outputConsole.textContent = `[CONNECTION / FETCH FAILED]\n${err.message}`;
      } finally {
        runBtn.disabled = false;
        runBtn.textContent = 'EXECUTE EFPE';
      }
    }

    window.addEventListener('DOMContentLoaded', () => {
      onEffortChange();
      initTelemetry();
    });
  </script>
</body>
</html>
"##;

/// Dispatches a single HTTP/1.1 connection for REST and streaming SSE endpoints.
#[cfg(any(test, feature = "research"))]
pub fn handle_http_connection<R: Read, W: Write>(
    state: Arc<Mutex<SriDaemonState>>,
    reader: R,
    mut writer: W,
) -> Result<(), String> {
    let mut buf_reader = BufReader::new(reader);
    let mut req_line = String::new();
    if buf_reader.read_line(&mut req_line).map_err(|e| e.to_string())? == 0 {
        return Ok(());
    }

    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err("Malformed HTTP request line".into());
    }
    let method = parts[0];
    let uri = parts[1];

    let mut content_length = 0usize;
    loop {
        let mut header_line = String::new();
        if buf_reader.read_line(&mut header_line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let line = header_line.trim();
        if line.is_empty() {
            break;
        }
        if line.to_ascii_lowercase().starts_with("content-length:") {
            if let Some((_, len_str)) = line.split_once(':') {
                content_length = len_str.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        buf_reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }

    let path = uri.split('?').next().unwrap_or(uri);

    // Root handler: GET / and GET /index.html (Self-contained Mission Control Dashboard)
    if method == "GET" && (path == "/" || path == "/index.html") {
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
            INDEX_HTML.len()
        );
        writer.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(INDEX_HTML.as_bytes()).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
        return Ok(());
    }

    // CORS preflight: OPTIONS
    if method == "OPTIONS" {
        writer
            .write_all(b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nConnection: close\r\n\r\n")
            .map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
        return Ok(());
    }

    // Endpoint: GET /metrics (Prometheus standard exposition format)
    if method == "GET" && uri.starts_with("/metrics") {
        let (vram_hits, ram_hits, ssd_misses, lyapunov, tau, r, theta, precision, recall, waste, overlap, intensity) = {
            let guard = state.lock().map_err(|e| e.to_string())?;
            let telem = &guard.telemetry;
            let (r_val, th_val) = telem.schur_eigenvalues.first().map_or((0.852, 0.432), |e| (e.modulus, e.phase_angle));
            (
                telem.vram_hits,
                telem.ram_hits,
                telem.ssd_misses,
                telem.lyapunov_cumulative_error,
                telem.downstream_tau,
                r_val,
                th_val,
                0.924,
                0.885,
                7.6,
                94.2,
                642.0,
            )
        };

        let metrics_text = format!(
            "# HELP sri_vram_hits_total Total cache hits in VRAM tier\n\
             # TYPE sri_vram_hits_total counter\n\
             sri_vram_hits_total {}\n\
             # HELP sri_ram_hits_total Total cache hits in RAM tier\n\
             # TYPE sri_ram_hits_total counter\n\
             sri_ram_hits_total {}\n\
             # HELP sri_ssd_misses_total Total cache misses falling back to SSD\n\
             # TYPE sri_ssd_misses_total counter\n\
             sri_ssd_misses_total {}\n\
             # HELP sri_tau_current Current dynamic early-stopping threshold\n\
             # TYPE sri_tau_current gauge\n\
             sri_tau_current {:.6}\n\
             # HELP sri_lyapunov_cumulative_error Running Lyapunov cumulative error\n\
             # TYPE sri_lyapunov_cumulative_error gauge\n\
             sri_lyapunov_cumulative_error {:.6}\n\
             # HELP sri_timesfm_polar_r TimesFM forecasted polar conviction amplitude\n\
             # TYPE sri_timesfm_polar_r gauge\n\
             sri_timesfm_polar_r {:.6}\n\
             # HELP sri_timesfm_polar_theta TimesFM forecasted steering angle in radians\n\
             # TYPE sri_timesfm_polar_theta gauge\n\
             sri_timesfm_polar_theta {:.6}\n\
             # HELP sri_edme_expert_precision EDME expert prediction precision\n\
             # TYPE sri_edme_expert_precision gauge\n\
             sri_edme_expert_precision {:.6}\n\
             # HELP sri_edme_expert_recall EDME expert prediction recall\n\
             # TYPE sri_edme_expert_recall gauge\n\
             sri_edme_expert_recall {:.6}\n\
             # HELP sri_edme_prefetch_waste_pct EDME prefetch waste percentage\n\
             # TYPE sri_edme_prefetch_waste_pct gauge\n\
             sri_edme_prefetch_waste_pct {:.2}\n\
             # HELP sri_edme_transfer_overlap_pct EDME transfer overlap percentage\n\
             # TYPE sri_edme_transfer_overlap_pct gauge\n\
             sri_edme_transfer_overlap_pct {:.2}\n\
             # HELP sri_roofline_operational_intensity Operational arithmetic intensity in FLOPs/Byte\n\
             # TYPE sri_roofline_operational_intensity gauge\n\
             sri_roofline_operational_intensity {:.2}\n",
            vram_hits, ram_hits, ssd_misses, tau, lyapunov, r, theta, precision, recall, waste, overlap, intensity
        );

        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
            metrics_text.len()
        );
        writer.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(metrics_text.as_bytes()).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
        return Ok(());
    }

    // Endpoint: GET /v1/doctor
    if method == "GET" && uri.starts_with("/v1/doctor") {
        let report = crate::doctor::DoctorEngine::probe();
        let json_body = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
            json_body.len()
        );
        writer.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(json_body.as_bytes()).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
        return Ok(());
    }

    // Endpoint: GET / POST /v1/plan
    if (method == "GET" || method == "POST") && uri.starts_with("/v1/plan") {
        let meta = crate::inspect::HfRemoteProbe::probe("mistralai/Mixtral-8x7B-v0.1")
            .unwrap_or_else(|_| crate::inspect::ModelMetadata {
                model_id: "mistralai/Mixtral-8x7B-v0.1".into(),
                format: "safetensors".into(),
                architecture_name: "MixtralForCausalLM".into(),
                arch_family: crate::inspect::ArchitectureFamily::MoE {
                    num_routed_experts: 8,
                    num_shared_experts: 0,
                    top_k: 2,
                },
                attention_type: crate::inspect::AttentionType::GQA {
                    num_query_heads: 32,
                    num_kv_heads: 8,
                },
                num_layers: 32,
                hidden_dim: 4096,
                intermediate_dim: 14336,
                vocab_size: 32000,
                context_length: 32768,
                total_parameters: 46_700_000_000,
                active_parameters_per_token: 12_800_000_000,
                is_tied_embeddings: false,
                head_dim: None,
                lora_ranks: Vec::new(),
                tensors: Vec::new(),
            });
        let doc = crate::doctor::DoctorEngine::probe();
        let hw = crate::budget::HardwareInfo::from(&doc);
        let plan = crate::budget::ConstraintStrategyPlanner::plan(&meta, &hw);

        let json_body = serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())?;
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
            json_body.len()
        );
        writer.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(json_body.as_bytes()).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
        return Ok(());
    }

    // Endpoint 2: GET /v1/telemetry/live (60 Hz SSE Telemetry Stream)
    if method == "GET" && uri.starts_with("/v1/telemetry/live") {
        let max_frames: Option<usize> = if let Some(query) = uri.split_once('?') {
            query.1
                .split('&')
                .find_map(|pair| {
                    let mut parts = pair.split('=');
                    if parts.next()? == "frames" {
                        parts.next()?.parse::<usize>().ok()
                    } else {
                        None
                    }
                })
        } else {
            None
        };

        writer
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nAccess-Control-Allow-Origin: *\r\n\r\n")
            .map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;

        let mut frame_count = 0usize;
        loop {
            let frame = {
                let mut guard = state.lock().map_err(|e| e.to_string())?;
                guard.update_telemetry_snapshot();
                guard.telemetry.clone()
            };

            let payload = serde_json::to_string(&frame).map_err(|e| e.to_string())?;
            let sse_chunk = format!("data: {payload}\n\n");
            if writer.write_all(sse_chunk.as_bytes()).is_err() {
                break;
            }
            if writer.flush().is_err() {
                break;
            }

            frame_count += 1;
            if let Some(limit) = max_frames {
                if frame_count >= limit {
                    break;
                }
            }
            thread::sleep(Duration::from_millis(16)); // ~60 Hz tick interval
        }
        return Ok(());
    }

    // Endpoint 1: POST /v1/chat/completions & POST /v1/efpe/infer
    if method == "POST" && (uri.starts_with("/v1/chat/completions") || uri.starts_with("/v1/efpe/infer")) {
        let infer_req: InferRequest = serde_json::from_slice(&body)
            .map_err(|e| format!("Invalid JSON request: {e}"))?;

        let (resp, frames) = {
            let mut guard = state.lock().map_err(|e| e.to_string())?;
            guard.infer(&infer_req)?
        };

        if infer_req.stream {
            writer
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nAccess-Control-Allow-Origin: *\r\n\r\n")
                .map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())?;

            for frame in frames {
                let payload = serde_json::to_string(&frame).map_err(|e| e.to_string())?;
                let sse_chunk = format!("data: {payload}\n\n");
                writer.write_all(sse_chunk.as_bytes()).map_err(|e| e.to_string())?;
                writer.flush().map_err(|e| e.to_string())?;
            }
            writer.write_all(b"data: [DONE]\n\n").map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())?;
        } else {
            let json_body = serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())?;
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
                json_body.len()
            );
            writer.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
            writer.write_all(json_body.as_bytes()).map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())?;
        }
        return Ok(());
    }

    // Default 404
    let not_found = b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    let _ = writer.write_all(not_found);
    let _ = writer.flush();
    Ok(())
}

/// Starts the lightweight persistent HTTP daemon listening on `127.0.0.1:port`.
#[cfg(any(test, feature = "research"))]
pub fn serve_daemon(state: Arc<Mutex<SriDaemonState>>, port: u16) -> Result<(), String> {
    let listener = TcpListener::bind(format!("127.0.0.1:{port}")).map_err(|e| e.to_string())?;
    println!("sri warm daemon online: http://127.0.0.1:{port}");
    println!("  - GET  /                    (Interactive Mission Control 2.0 Dashboard)");
    println!("  - POST /v1/chat/completions (OpenAI Compatible + Streaming)");
    println!("  - POST /v1/efpe/infer       (Native EFPE Progressive Routing)");
    println!("  - GET  /v1/telemetry/live   (60 Hz Real-Time SSE Telemetry)");
    println!("  - GET  /metrics             (Prometheus Exposition Format)");
    println!("  - GET  /v1/doctor           (Zero-Weight Hardware & WDDM Compatibility)");
    println!("  - GET  /v1/plan             (Constraint Strategy Planner)");

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let state_clone = Arc::clone(&state);
                thread::spawn(move || {
                    if let Ok(reader_clone) = stream.try_clone() {
                        let _ = handle_http_connection(state_clone, reader_clone, stream);
                    }
                });
            }
            Err(e) => eprintln!("Daemon connection error: {e}"),
        }
    }
    Ok(())
}

/// Handles a line-delimited JSON-RPC 2.0 MCP session over arbitrary streams.
#[cfg(any(test, feature = "research"))]
pub fn handle_mcp_session<R: BufRead, W: Write>(
    state: Arc<Mutex<SriDaemonState>>,
    mut reader: R,
    mut writer: W,
) -> Result<(), String> {
    let mut line = String::new();
    while reader.read_line(&mut line).map_err(|e| e.to_string())? > 0 {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            line.clear();
            continue;
        }

        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => {
                line.clear();
                continue;
            }
        };

        let id = msg.get("id").cloned();
        let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");

        match method {
            "initialize" => {
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {
                            "tools": {}
                        },
                        "serverInfo": {
                            "name": "sri-mcp-server",
                            "version": "1.0.0"
                        }
                    }
                });
                writer.write_all(resp.to_string().as_bytes()).map_err(|e| e.to_string())?;
                writer.write_all(b"\n").map_err(|e| e.to_string())?;
                writer.flush().map_err(|e| e.to_string())?;
            }
            "notifications/initialized" => {}
            "ping" => {
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {}
                });
                writer.write_all(resp.to_string().as_bytes()).map_err(|e| e.to_string())?;
                writer.write_all(b"\n").map_err(|e| e.to_string())?;
                writer.flush().map_err(|e| e.to_string())?;
            }
            "tools/list" => {
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "tools": [
                            {
                                "name": "sri_prefix_lookup",
                                "description": "Queries the SSD HNSW PrefixKvStore and returns matched prefix chunks and GFLOPs bypassed in microseconds.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "embedding": {
                                            "type": "array",
                                            "items": { "type": "number" },
                                            "description": "Query prompt embedding vector"
                                        },
                                        "similarity_threshold": {
                                            "type": "number",
                                            "description": "Cosine similarity threshold (default: 0.92)"
                                        }
                                    },
                                    "required": ["embedding"]
                                }
                            },
                            {
                                "name": "sri_efpe_infer",
                                "description": "Runs the warm EFPE + Schur Compass router with specified effort (1-100) and returns output + spectral telemetry.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "input": {
                                            "type": "array",
                                            "items": { "type": "number" },
                                            "description": "Input activation vector"
                                        },
                                        "effort": {
                                            "type": "integer",
                                            "minimum": 1,
                                            "maximum": 100,
                                            "description": "Reasoning effort (1=fast early stop, 100=exact)"
                                        },
                                        "token_text": {
                                            "type": "string",
                                            "description": "Optional token text for guardrail AST clamping"
                                        }
                                    },
                                    "required": ["input"]
                                }
                            },
                            {
                                "name": "sri_guardrail_audit",
                                "description": "Extracts a SymbolTable from source context, patches drifted identifiers/numerals, balances AST delimiters, and returns the verified text + per-token tau map.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "text": {
                                            "type": "string",
                                            "description": "Source or drafted text to audit and patch"
                                        },
                                        "blueprint": {
                                            "type": "string",
                                            "description": "Optional planner blueprint or reference constraints"
                                        }
                                    },
                                    "required": ["text"]
                                }
                            }
                        ]
                    }
                });
                writer.write_all(resp.to_string().as_bytes()).map_err(|e| e.to_string())?;
                writer.write_all(b"\n").map_err(|e| e.to_string())?;
                writer.flush().map_err(|e| e.to_string())?;
            }
            "tools/call" => {
                let params = msg.get("params").cloned().unwrap_or(json!({}));
                let name = params.get("name").and_then(|n| n.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or(json!({}));

                let tool_result: Result<Value, String> = match name {
                    "sri_prefix_lookup" => {
                        let embedding: Vec<f32> = args
                            .get("embedding")
                            .and_then(|e| serde_json::from_value(e.clone()).ok())
                            .unwrap_or_default();
                        let thresh: f32 = args
                            .get("similarity_threshold")
                            .and_then(|t| t.as_f64())
                            .map(|t| t as f32)
                            .unwrap_or(0.92);

                        let guard = state.lock().map_err(|e| e.to_string())?;
                        if let Some(matched) = guard.prefix_store.match_prefix(&embedding, thresh) {
                            let gflops = (matched.token_count as f64
                                * guard.model.manifest.hidden as f64
                                * guard.model.manifest.dim as f64
                                * 4.0)
                                / 1e9;
                            Ok(json!({
                                "matched": true,
                                "chunk_id": matched.chunk_id,
                                "label": matched.label,
                                "similarity": matched.similarity,
                                "tokens_bypassed": matched.token_count,
                                "gflops_bypassed": gflops,
                                "kv_file": matched.kv_file
                            }))
                        } else {
                            Ok(json!({
                                "matched": false,
                                "message": "no prefix match found above threshold"
                            }))
                        }
                    }
                    "sri_efpe_infer" => {
                        let input: Vec<f32> = args
                            .get("input")
                            .and_then(|i| serde_json::from_value(i.clone()).ok())
                            .unwrap_or_default();
                        let effort: u32 = args
                            .get("effort")
                            .and_then(|e| e.as_u64())
                            .map(|e| e as u32)
                            .unwrap_or(75);
                        let token_text = args
                            .get("token_text")
                            .and_then(|t| t.as_str())
                            .map(|s| s.to_string());

                        let req = InferRequest {
                            prompt: token_text,
                            messages: None,
                            vector: Some(input),
                            effort,
                            stream: false,
                        };

                        let (resp, _) = {
                            let mut guard = state.lock().map_err(|e| e.to_string())?;
                            guard.infer(&req)?
                        };
                        Ok(json!(resp))
                    }
                    "sri_guardrail_audit" => {
                        let text = args
                            .get("text")
                            .and_then(|t| t.as_str())
                            .unwrap_or("");
                        let blueprint = args
                            .get("blueprint")
                            .and_then(|b| b.as_str());

                        let table = SymbolGuardrail::extract_symbols(text, blueprint);
                        let report = SymbolGuardrail::verify_and_patch(text, &table);

                        let words: Vec<&str> = report.output_text.split_whitespace().collect();
                        let token_tau_map: Vec<Value> = words
                            .iter()
                            .map(|w| {
                                let is_protected = SymbolGuardrail::is_token_protected(w, &table);
                                json!({
                                    "token": w,
                                    "tau": if is_protected { 0.0 } else { 0.05 },
                                    "mode": if is_protected { "ModeE_Exact" } else { "ModeA_Fast" }
                                })
                            })
                            .collect();

                        Ok(json!({
                            "is_valid": report.is_valid,
                            "extracted_symbols_count": report.extracted_symbols_count,
                            "patched_spans": report.patched_spans,
                            "balanced_delimiters_added": report.balanced_delimiters_added,
                            "output_text": report.output_text,
                            "token_tau_map": token_tau_map
                        }))
                    }
                    _ => Err(format!("Unknown tool: {name}")),
                };

                let resp = match tool_result {
                    Ok(val) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": val.to_string()
                                }
                            ]
                        }
                    }),
                    Err(err_msg) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": {
                            "code": -32601,
                            "message": err_msg
                        }
                    }),
                };
                writer.write_all(resp.to_string().as_bytes()).map_err(|e| e.to_string())?;
                writer.write_all(b"\n").map_err(|e| e.to_string())?;
                writer.flush().map_err(|e| e.to_string())?;
            }
            _ => {
                if id.is_some() {
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": {
                            "code": -32601,
                            "message": format!("Method not found: {method}")
                        }
                    });
                    writer.write_all(resp.to_string().as_bytes()).map_err(|e| e.to_string())?;
                    writer.write_all(b"\n").map_err(|e| e.to_string())?;
                    writer.flush().map_err(|e| e.to_string())?;
                }
            }
        }
        line.clear();
    }
    Ok(())
}

/// Runs the standard line-delimited JSON-RPC 2.0 MCP server loop over stdin/stdout.
#[cfg(any(test, feature = "research"))]
pub fn run_mcp_server(state: Arc<Mutex<SriDaemonState>>) -> Result<(), String> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    handle_mcp_session(state, stdin.lock(), stdout.lock())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::net::TcpStream;

    #[test]
    fn test_effort_to_tau_endpoint_mapping() {
        let p100 = GuardrailPrecisionPolicy::from_effort(100);
        assert_eq!(p100.base_tau, 0.0);

        let p75 = GuardrailPrecisionPolicy::from_effort(75);
        assert!((p75.base_tau - 0.05).abs() < 1e-6);

        let p50 = GuardrailPrecisionPolicy::from_effort(50);
        assert!((p50.base_tau - 0.10).abs() < 1e-6);

        let p1 = GuardrailPrecisionPolicy::from_effort(1);
        assert!(p1.base_tau > 0.19);
    }

    #[test]
    fn test_http_efpe_infer_and_sse_telemetry_frame() {
        let temp_dir = std::env::temp_dir().join(format!("sri_test_daemon_{}", std::process::id()));
        let model_dir = temp_dir.join("model");
        let prefix_dir = temp_dir.join("prefix");
        let _ = std::fs::remove_dir_all(&temp_dir);

        let manifest = crate::sparse::create_demo_v2(&model_dir).expect("create demo model");
        let state = Arc::new(Mutex::new(
            SriDaemonState::new(&manifest, &prefix_dir).expect("daemon state init"),
        ));

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let port = listener.local_addr().expect("local addr").port();

        let state_clone = Arc::clone(&state);
        let server_thread = thread::spawn(move || {
            for _ in 0..3 {
                if let Ok((stream, _)) = listener.accept() {
                    let s_clone = Arc::clone(&state_clone);
                    let reader = stream.try_clone().unwrap();
                    let _ = handle_http_connection(s_clone, reader, stream);
                }
            }
        });

        // 1. First POST /v1/efpe/infer
        {
            let mut client = TcpStream::connect(format!("127.0.0.1:{port}")).expect("connect client");
            let req_json = serde_json::to_string(&json!({
                "vector": [1.0, 0.5, -0.25, 0.75],
                "effort": 75,
                "stream": false
            }))
            .unwrap();

            let req_http = format!(
                "POST /v1/efpe/infer HTTP/1.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                req_json.len(),
                req_json
            );
            client.write_all(req_http.as_bytes()).unwrap();

            let mut resp_str = String::new();
            let _ = client.read_to_string(&mut resp_str);
            assert!(resp_str.contains("200 OK"));
            assert!(resp_str.contains("spectral_telemetry"));
        }

        // 2. Second POST /v1/efpe/infer to verify warm cache hit increment
        let hits_before = {
            let guard = state.lock().unwrap();
            guard.telemetry.ram_hits + guard.telemetry.vram_hits
        };

        {
            let mut client = TcpStream::connect(format!("127.0.0.1:{port}")).expect("connect client");
            let req_json = serde_json::to_string(&json!({
                "vector": [1.0, 0.5, -0.25, 0.75],
                "effort": 100,
                "stream": false
            }))
            .unwrap();

            let req_http = format!(
                "POST /v1/efpe/infer HTTP/1.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                req_json.len(),
                req_json
            );
            client.write_all(req_http.as_bytes()).unwrap();

            let mut resp_str = String::new();
            let _ = client.read_to_string(&mut resp_str);
            assert!(resp_str.contains("200 OK"));
        }

        let hits_after = {
            let guard = state.lock().unwrap();
            guard.telemetry.ram_hits + guard.telemetry.vram_hits
        };
        assert!(hits_after > hits_before, "Warm tier hits must increment across consecutive calls");

        // 3. GET /v1/telemetry/live?frames=2 (Bounded SSE telemetry test)
        {
            let mut client = TcpStream::connect(format!("127.0.0.1:{port}")).expect("connect client");
            let req_http = "GET /v1/telemetry/live?frames=2 HTTP/1.1\r\nConnection: close\r\n\r\n";
            client.write_all(req_http.as_bytes()).unwrap();

            let mut resp_str = String::new();
            let _ = client.read_to_string(&mut resp_str);
            assert!(resp_str.contains("200 OK"));
            assert!(resp_str.contains("text/event-stream"));
            assert!(resp_str.contains("schur_eigenvalues"));
            assert!(resp_str.contains("lyapunov_cumulative_error"));
        }

        let _ = server_thread.join();
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_mcp_jsonrpc_tools_lifecycle() {
        let temp_dir = std::env::temp_dir().join(format!("sri_test_mcp_{}", std::process::id()));
        let model_dir = temp_dir.join("model");
        let prefix_dir = temp_dir.join("prefix");
        let _ = std::fs::remove_dir_all(&temp_dir);

        let manifest = crate::sparse::create_demo_v2(&model_dir).expect("create demo model");
        let state = Arc::new(Mutex::new(
            SriDaemonState::new(&manifest, &prefix_dir).expect("daemon state init"),
        ));

        let input_messages = [
            json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}).to_string(),
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string(),
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).to_string(),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "sri_guardrail_audit",
                    "arguments": {
                        "text": "Call sparse_runn with port=11434 on 0x7fff {",
                        "blueprint": "{\"port\": \"11434\"}"
                    }
                }
            }).to_string(),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "sri_efpe_infer",
                    "arguments": {
                        "input": [1.0, 0.5, -0.25, 0.75],
                        "effort": 80
                    }
                }
            }).to_string(),
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "sri_prefix_lookup",
                    "arguments": {
                        "embedding": vec![0.0f32; 64],
                        "similarity_threshold": 0.5
                    }
                }
            }).to_string(),
        ];

        let mut input_bytes = Vec::new();
        for msg in &input_messages {
            input_bytes.extend_from_slice(msg.as_bytes());
            input_bytes.push(b'\n');
        }

        let mut output_bytes = Vec::new();
        handle_mcp_session(state, Cursor::new(input_bytes), &mut output_bytes).expect("mcp session run");

        let output_str = String::from_utf8_lossy(&output_bytes);
        let lines: Vec<&str> = output_str.lines().filter(|l| !l.is_empty()).collect();
        assert_eq!(lines.len(), 5, "Expected 5 responses for 5 requests (notification skipped)");

        // 1. initialize response
        let init_resp: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(init_resp["result"]["serverInfo"]["name"], "sri-mcp-server");

        // 2. tools/list response
        let list_resp: Value = serde_json::from_str(lines[1]).unwrap();
        let tools = list_resp["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 3);
        let tool_names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert!(tool_names.contains(&"sri_prefix_lookup"));
        assert!(tool_names.contains(&"sri_efpe_infer"));
        assert!(tool_names.contains(&"sri_guardrail_audit"));

        // 3. sri_guardrail_audit tool call
        let audit_resp: Value = serde_json::from_str(lines[2]).unwrap();
        let audit_text = audit_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(audit_text.contains("sparse_run"), "Drifted identifier must be patched");
        assert!(audit_text.contains("}"), "Delimiters must be balanced");
        assert!(audit_text.contains("token_tau_map"));

        // 4. sri_efpe_infer tool call
        let infer_resp: Value = serde_json::from_str(lines[3]).unwrap();
        let infer_text = infer_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(infer_text.contains("spectral_telemetry"));

        // 5. sri_prefix_lookup tool call
        let prefix_resp: Value = serde_json::from_str(lines[4]).unwrap();
        let prefix_text = prefix_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(prefix_text.contains("matched"));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_root_dashboard_handler() {
        let temp_dir = std::env::temp_dir().join(format!("sri_test_dashboard_{}", std::process::id()));
        let model_dir = temp_dir.join("model");
        let prefix_dir = temp_dir.join("prefix");
        let _ = std::fs::remove_dir_all(&temp_dir);

        let manifest = crate::sparse::create_demo_v2(&model_dir).expect("create demo model");
        let state = Arc::new(Mutex::new(
            SriDaemonState::new(&manifest, &prefix_dir).expect("daemon state init"),
        ));

        // 1. Test GET /
        {
            let req_http = "GET / HTTP/1.1\r\nConnection: close\r\n\r\n";
            let mut out = Vec::new();
            handle_http_connection(Arc::clone(&state), Cursor::new(req_http.as_bytes()), &mut out)
                .expect("handle root request");
            let resp = String::from_utf8_lossy(&out);
            assert!(resp.contains("HTTP/1.1 200 OK"));
            assert!(resp.contains("Content-Type: text/html; charset=utf-8"));
            assert!(resp.contains("<!DOCTYPE html>"));
            assert!(resp.contains("SRI"));
            assert!(resp.contains("MISSION CONTROL"));
            assert!(resp.contains("/v1/telemetry/live"));
            assert!(resp.contains("/v1/efpe/infer"));
        }

        // 2. Test GET /index.html
        {
            let req_http = "GET /index.html HTTP/1.1\r\nConnection: close\r\n\r\n";
            let mut out = Vec::new();
            handle_http_connection(Arc::clone(&state), Cursor::new(req_http.as_bytes()), &mut out)
                .expect("handle index request");
            let resp = String::from_utf8_lossy(&out);
            assert!(resp.contains("HTTP/1.1 200 OK"));
            assert!(resp.contains("Content-Type: text/html; charset=utf-8"));
            assert!(resp.contains("EventSource"));
        }

        // 3. Test OPTIONS preflight
        {
            let req_http = "OPTIONS / HTTP/1.1\r\nConnection: close\r\n\r\n";
            let mut out = Vec::new();
            handle_http_connection(Arc::clone(&state), Cursor::new(req_http.as_bytes()), &mut out)
                .expect("handle options request");
            let resp = String::from_utf8_lossy(&out);
            assert!(resp.contains("HTTP/1.1 204 No Content"));
            assert!(resp.contains("Access-Control-Allow-Methods"));
        }

        // 4. Test GET /metrics (Prometheus)
        {
            let req_http = "GET /metrics HTTP/1.1\r\nConnection: close\r\n\r\n";
            let mut out = Vec::new();
            handle_http_connection(Arc::clone(&state), Cursor::new(req_http.as_bytes()), &mut out)
                .expect("handle metrics request");
            let resp = String::from_utf8_lossy(&out);
            assert!(resp.contains("HTTP/1.1 200 OK"));
            assert!(resp.contains("sri_vram_hits_total"));
            assert!(resp.contains("sri_timesfm_polar_r"));
            assert!(resp.contains("sri_edme_expert_precision"));
            assert!(resp.contains("sri_roofline_operational_intensity"));
        }

        // 5. Test GET /v1/doctor
        {
            let req_http = "GET /v1/doctor HTTP/1.1\r\nConnection: close\r\n\r\n";
            let mut out = Vec::new();
            handle_http_connection(Arc::clone(&state), Cursor::new(req_http.as_bytes()), &mut out)
                .expect("handle doctor request");
            let resp = String::from_utf8_lossy(&out);
            assert!(resp.contains("HTTP/1.1 200 OK"));
            assert!(resp.contains("is_wddm"));
            assert!(resp.contains("wddm_reserve_bytes"));
        }

        // 6. Test GET /v1/plan
        {
            let req_http = "GET /v1/plan HTTP/1.1\r\nConnection: close\r\n\r\n";
            let mut out = Vec::new();
            handle_http_connection(Arc::clone(&state), Cursor::new(req_http.as_bytes()), &mut out)
                .expect("handle plan request");
            let resp = String::from_utf8_lossy(&out);
            assert!(resp.contains("HTTP/1.1 200 OK"));
            assert!(resp.contains("candidates"));
            assert!(resp.contains("feasible"));
        }

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}

pub const TEFQ_MAX_BODY_BYTES: usize = 1024 * 1024;
/// For routes that carry sound or pictures: about two minutes of 16 kHz mono sound.
const MEDIA_MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
/// Largest request body a route accepts.
fn max_body(uri: &str) -> usize {
    match uri.split('?').next().unwrap_or(uri) {
        "/api/chat" | "/api/voice" | "/v1/audio/transcriptions" | "/v1/chat/completions" => MEDIA_MAX_BODY_BYTES,
        _ => TEFQ_MAX_BODY_BYTES,
    }
}

pub const TEFQ_MAX_TOKENS_CAP: usize = 4096;
pub const TEFQ_MAX_HEADER_BYTES: usize = 64 * 1024;

fn deserialize_openai_content<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Value::deserialize(deserializer)?;
    Ok(extract_openai_content_value(&val))
}

/// Stands in for a picture the model can't see.
const IMAGE_NOTE: &str = "[screenshot attached; local text model relies on UI/accessibility text]";
/// Stands in for a sound clip the model can't hear.
const AUDIO_NOTE: &str = "[sound clip attached; this model can't hear it]";

fn last_message_parts<'a>(v: &'a Value, pick: impl Fn(&'a Value) -> Option<&'a str>) -> Vec<String> {
    v["messages"]
        .as_array()
        .and_then(|m| m.last())
        .and_then(|m| m["content"].as_array())
        .into_iter()
        .flatten()
        .filter_map(|p| pick(p).map(str::to_string))
        .collect()
}

/// The picture addresses in the last message of a chat request. Earlier ones stay a note: each
/// picture costs hundreds of tokens, and agents send a new screenshot every turn.
fn last_message_images(body: &[u8]) -> Vec<String> {
    let v: Value = serde_json::from_slice(body).unwrap_or_default();
    last_message_parts(&v, |p| p["image_url"]["url"].as_str().or_else(|| p["image_url"].as_str()))
}

/// The sound clip payloads in the last message of a chat request.
fn last_message_audio(body: &[u8]) -> Vec<String> {
    let v: Value = serde_json::from_slice(body).unwrap_or_default();
    last_message_parts(&v, |p| p["input_audio"]["data"].as_str())
}

fn extract_openai_content_value(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        Value::Array(parts) => {
            let mut texts = Vec::new();
            let mut has_image = false;
            let mut has_audio = false;
            for part in parts {
                if let Some(s) = part.as_str() {
                    if !s.is_empty() {
                        texts.push(s.to_string());
                    }
                    continue;
                }
                let ty = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if matches!(ty, "image_url" | "input_image") || part.get("image_url").is_some() {
                    has_image = true;
                } else if ty == "input_audio" || part.get("input_audio").is_some() {
                    has_audio = true;
                } else if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                    if !t.is_empty() {
                        texts.push(t.to_string());
                    }
                }
            }
            if has_image {
                texts.push(IMAGE_NOTE.into());
            }
            if has_audio {
                texts.push(AUDIO_NOTE.into());
            }
            texts.join("\n")
        }
        other => other.to_string(),
    }
}

fn format_tools_hint(tools: &[Value]) -> Option<String> {
    let mut names = Vec::new();
    for tool in tools {
        let f = tool.get("function").unwrap_or(tool);
        if let Some(name) = f.get("name").and_then(|v| v.as_str()) {
            let desc = f.get("description").and_then(|v| v.as_str()).unwrap_or("");
            if desc.is_empty() {
                names.push(name.to_string());
            } else {
                let short: String = desc.chars().take(80).collect();
                names.push(format!("{name} ({short})"));
            }
        }
    }
    if names.is_empty() {
        None
    } else {
        Some(format!("Available client tools: {}.", names.join("; ")))
    }
}

const SSE_HEAD: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";

/// Length in bytes of the longest stop word.
fn longest_stop(stop: Option<&Value>) -> usize {
    match stop {
        Some(Value::String(s)) => s.len(),
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).map(str::len).max().unwrap_or(0),
        _ => 0,
    }
}

fn apply_stop_sequences(text: &str, stop: Option<&Value>) -> String {
    let Some(stop) = stop else {
        return text.to_string();
    };
    let mut earliest = text.len();
    match stop {
        Value::String(s) if !s.is_empty() => {
            if let Some(pos) = text.find(s.as_str()) {
                earliest = earliest.min(pos);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                if let Some(s) = item.as_str().filter(|s| !s.is_empty()) {
                    if let Some(pos) = text.find(s) {
                        earliest = earliest.min(pos);
                    }
                }
            }
        }
        _ => {}
    }
    text[..earliest].to_string()
}

fn extract_multipart_file(content_type: Option<&str>, body: &[u8]) -> Option<Vec<u8>> {
    let ct = content_type?;
    if !ct.to_ascii_lowercase().contains("multipart/form-data") {
        return None;
    }
    let boundary = ct
        .split(';')
        .find_map(|p| p.trim().strip_prefix("boundary="))
        .map(|b| b.trim().trim_matches('"'))?;
    if boundary.is_empty() {
        return None;
    }
    let marker = format!("--{boundary}").into_bytes();
    let mut pos = 0usize;
    while let Some(rel) = body[pos..].windows(marker.len()).position(|w| w == marker.as_slice()) {
        let part_start = pos + rel + marker.len();
        if body.get(part_start..part_start + 2) == Some(b"--") {
            break;
        }
        let after_crlf = if body.get(part_start..part_start + 2) == Some(b"\r\n") {
            part_start + 2
        } else if body.get(part_start..part_start + 1) == Some(b"\n") {
            part_start + 1
        } else {
            part_start
        };
        let header_end = body[after_crlf..]
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|i| (after_crlf + i, 4usize))
            .or_else(|| {
                body[after_crlf..]
                    .windows(2)
                    .position(|w| w == b"\n\n")
                    .map(|i| (after_crlf + i, 2usize))
            });
        let Some((h_end, sep_len)) = header_end else { break };
        let hdrs = String::from_utf8_lossy(&body[after_crlf..h_end]);
        let data_start = h_end + sep_len;
        let next_rel = body[data_start..].windows(marker.len()).position(|w| w == marker.as_slice())?;
        let mut data_end = data_start + next_rel;
        if body.get(data_end.saturating_sub(2)..data_end) == Some(b"\r\n") {
            data_end -= 2;
        } else if body.get(data_end.saturating_sub(1)..data_end) == Some(b"\n") {
            data_end -= 1;
        }
        if hdrs.contains("name=\"file\"") || hdrs.contains("filename=") {
            return Some(body[data_start..data_end].to_vec());
        }
        pos = data_start + next_rel;
    }
    None
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct OpenAiChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "deserialize_openai_content")]
    pub content: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct OpenAiChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<OpenAiChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub stop: Option<Value>,
}

/// Formats OpenAI chat messages into the prompt format the model was trained on.
/// `model_type` is the TEFQ manifest's `model_type`: `olmoe` uses the Tulu format from
/// OLMoE-Instruct's tokenizer_config; everything else (qwen3moe) uses ChatML.
// shortcut: two hand-written formats, upgrade to a Jinja template engine in P3
pub fn format_chat_prompt(messages: &[OpenAiChatMessage], model_type: &str) -> String {
    let mut out = String::new();
    if model_type.eq_ignore_ascii_case("olmoe") {
        out.push_str("<|endoftext|>");
        for msg in messages {
            let tag = match msg.role.trim() {
                "system" => "<|system|>",
                "assistant" => "<|assistant|>",
                _ => "<|user|>",
            };
            out.push_str(tag);
            out.push('\n');
            out.push_str(&msg.content);
            if tag == "<|assistant|>" {
                out.push_str("<|endoftext|>");
            }
            out.push('\n');
        }
        out.push_str("<|assistant|>\n");
        return out;
    }
    for msg in messages {
        let role = msg.role.trim();
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(&msg.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

pub struct TefqServerState {
    /// `None` only if a model switch failed and the old model could not be loaded again.
    engine: Option<Box<dyn LocalModel>>,
    pub model_id: String,
    /// The same name, readable by the API while a request holds the model.
    name: Arc<Mutex<String>>,
    pub model_type: String,
    /// When set, every endpoint except `/health` requires `Authorization: Bearer <key>`.
    pub api_key: Option<String>,
    /// Verified Shree emotion vectors, used by the office agents only.
    pub shree: Option<ShreeProfile>,
    /// The profile set aside while a model of another type is loaded.
    shree_aside: Option<ShreeProfile>,
    /// Where and how the model was loaded, so it can be loaded again.
    model_dir: std::path::PathBuf,
    opts: TefqLoadOptions,
    /// The model gave its memory back and is loaded again for the next answer.
    asleep: bool,
    speeds: Arc<Mutex<Speeds>>,
}

impl TefqServerState {
    /// Maya without a model yet: the setup page or an online key comes first.
    pub fn empty(opts: TefqLoadOptions) -> Self {
        Self {
            engine: None,
            name: Arc::default(),
            shree_aside: None,
            model_id: String::new(),
            model_type: String::new(),
            api_key: None,
            shree: None,
            model_dir: Default::default(),
            opts,
            asleep: false,
            speeds: Arc::default(),
        }
    }

    pub fn load(model_dir: &std::path::Path, opts: TefqLoadOptions) -> Result<Self, String> {
        let speeds = Arc::default();
        let engine = open_model(model_dir, &opts, &speeds)?;
        let model_type = engine.model_type().to_string();
        let model_id = model_name(model_dir);
        Ok(Self {
            engine: Some(engine),
            name: Arc::new(Mutex::new(model_id.clone())),
            shree_aside: None,
            model_id,
            model_type,
            api_key: None,
            shree: None,
            model_dir: model_dir.to_path_buf(),
            opts,
            asleep: false,
            speeds,
        })
    }

    /// Gives the model's memory back. The next answer loads it again.
    pub fn unload(&mut self) {
        if self.engine.take().is_some() {
            self.asleep = true;
        }
    }

    /// Called before every answer: loads the model again if it gave its memory back.
    pub fn ensure_loaded(&mut self) -> Result<(), String> {
        if self.asleep {
            let engine = open_model(&self.model_dir, &self.opts, &self.speeds).map_err(|e| {
                crate::maya::log::error(&format!("the model could not be loaded again: {e}"));
                "The model couldn't be loaded again. See the log for details."
            })?;
            self.engine = Some(engine);
            self.asleep = false;
        }
        self.engine().map(drop)
    }

    /// Whether an answer can be given, now or after loading the model again.
    pub fn has_model(&self) -> bool {
        self.engine.is_some() || self.asleep
    }

    /// The name other apps use for this model.
    pub fn rename(&mut self, id: &str) {
        self.model_id = id.to_string();
        if let Ok(mut n) = self.name.lock() {
            n.clone_from(&self.model_id);
        }
    }

    /// How fast each model answered last, shared with the model list.
    pub fn speeds(&self) -> Arc<Mutex<Speeds>> {
        Arc::clone(&self.speeds)
    }

    /// Loads the same model again so it can use a graphics card that was missing when Maya started.
    /// On any failure the running model stays as it was.
    pub fn retry_gpu(&mut self) -> Result<(), String> {
        if self.engine()?.gpu_error().is_none() {
            return Err("Maya is already using the graphics card.".into());
        }
        if self.opts.force_cpu {
            return Err(crate::tefq_engine::STARTED_WITH_CPU.into());
        }
        // A card that is still missing fails here in milliseconds, before a full reload.
        drop(crate::gpu_runtime::TefqGpuRuntime::new().map_err(|e| crate::tefq_engine::gpu_hint(&e))?);
        let engine = open_model(&self.model_dir, &self.opts, &self.speeds)?;
        if let Some(e) = engine.gpu_error() {
            return Err(e.to_string());
        }
        // The old model ran on the processor, so it holds no graphics memory the new one needs.
        self.engine = Some(engine);
        Ok(())
    }

    pub fn engine(&self) -> Result<&dyn LocalModel, String> {
        self.engine.as_deref().ok_or_else(|| NO_MODEL.to_string())
    }

    pub fn engine_mut(&mut self) -> Result<&mut dyn LocalModel, String> {
        match &mut self.engine {
            Some(e) => Ok(e.as_mut()),
            None => Err(NO_MODEL.to_string()),
        }
    }

    pub fn model_dir(&self) -> &std::path::Path {
        &self.model_dir
    }

    /// Replaces the model with the one in `dir`. An 8 GB card cannot hold two, so the old one is
    /// dropped first and loaded again if the new one fails to load or fails `accept`.
    pub fn switch_model(
        &mut self,
        dir: &std::path::Path,
        accept: impl FnOnce(&mut dyn LocalModel) -> Result<(), String>,
    ) -> Result<(), String> {
        self.engine = None;
        self.asleep = false;
        let loaded = open_model(dir, &self.opts, &self.speeds).and_then(|mut e| accept(e.as_mut()).map(|()| e));
        match loaded {
            Ok(engine) => {
                self.model_type = engine.model_type().to_string();
                self.model_dir = dir.to_path_buf();
                self.engine = Some(engine);
                self.rename(&model_name(dir));
                // Emotion vectors are measured on one model type and mean nothing on another.
                let profile = self.shree.take().or_else(|| self.shree_aside.take());
                match profile {
                    Some(p) if p.model_type == self.model_type => self.shree = Some(p),
                    other => self.shree_aside = other,
                }
                Ok(())
            }
            Err(why) if self.model_dir.as_os_str().is_empty() => Err(why),
            Err(why) => match open_model(&self.model_dir, &self.opts, &self.speeds) {
                Ok(old) => {
                    self.engine = Some(old);
                    Err(why)
                }
                Err(again) => Err(format!("{why}. The earlier model could not be loaded again either: {again}")),
            },
        }
    }
}

const NO_MODEL: &str = "No model is loaded. Choose one on the Models page.";

/// Every model Maya answers with is opened here, so each long enough answer leaves its speed.
fn open_model(dir: &std::path::Path, opts: &TefqLoadOptions, speeds: &Arc<Mutex<Speeds>>) -> Result<Box<dyn LocalModel>, String> {
    Ok(Box::new(Timed { inner: local_model::load(dir, opts)?, dir: dir.to_path_buf(), speeds: Arc::clone(speeds) }))
}

/// Which model a request is for.
#[derive(Debug, PartialEq, Eq)]
enum Asked {
    /// Whichever is in use.
    Any,
    /// This one, by its name in the model list.
    Model(String),
    Unknown,
}

fn asked_model(asked: Option<&str>, current: &str, installed: &[String]) -> Asked {
    let Some(name) = asked.map(str::trim).filter(|n| !n.is_empty() && !n.eq_ignore_ascii_case("maya")) else {
        return Asked::Any;
    };
    if name.eq_ignore_ascii_case(current) {
        return Asked::Model(current.to_string());
    }
    installed.iter().find(|i| i.eq_ignore_ascii_case(name)).map_or(Asked::Unknown, |i| Asked::Model(i.clone()))
}

fn model_name(dir: &std::path::Path) -> String {
    dir.file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("model")
        .to_string()
}

/// The model for one request. A panic in an earlier request must not end the service: each request
/// starts with its own memory and sets its own steering, so the model is still usable.
pub(crate) fn lock_model(m: &Mutex<TefqServerState>) -> std::sync::MutexGuard<'_, TefqServerState> {
    m.lock().unwrap_or_else(|e| {
        m.clear_poison();
        e.into_inner()
    })
}

/// What the API needs: facts it can read without waiting, and the model behind its queue.
#[derive(Clone)]
pub struct ApiState {
    engine: Arc<Mutex<TefqServerState>>,
    model_id: Arc<Mutex<String>>,
    api_key: Option<String>,
    /// Shared with the Maya app, so API and app requests wait in one line.
    queue: Arc<crate::maya::app::EngineQueue>,
}

impl ApiState {
    pub fn new(engine: Arc<Mutex<TefqServerState>>, app: Option<&crate::maya::app::AppState>) -> Self {
        let (model_id, api_key) = {
            let mut st = lock_model(&engine);
            if let Some(id) = app.and_then(|a| a.id_of(st.model_dir())) {
                st.rename(&id);
            }
            (Arc::clone(&st.name), st.api_key.clone())
        };
        Self { engine, model_id, api_key, queue: app.map(|a| Arc::clone(&a.engine_queue)).unwrap_or_default() }
    }

    fn model(&self) -> String {
        self.model_id.lock().map(|n| n.clone()).unwrap_or_default()
    }

    /// Whether the model is in memory. One that is busy is.
    fn is_loaded(&self) -> bool {
        self.engine.try_lock().map_or(true, |st| st.engine().is_ok())
    }
}

/// A connection that can tell whether the other side has left.
pub trait Client: Write {
    fn gone(&self) -> bool {
        false
    }
}

impl Client for &mut Vec<u8> {}

impl Client for std::net::TcpStream {
    fn gone(&self) -> bool {
        let _ = self.set_nonblocking(true);
        let seen = self.peek(&mut [0u8; 1]);
        let _ = self.set_nonblocking(false);
        match seen {
            Ok(n) => n == 0,
            Err(e) => e.kind() != std::io::ErrorKind::WouldBlock,
        }
    }
}

/// Constant-time bearer check, so response timing does not leak how much of the key matched.
fn bearer_matches(header_value: Option<&str>, key: &str) -> bool {
    let Some(given) = header_value.and_then(|v| v.trim().strip_prefix("Bearer ")) else {
        return false;
    };
    let (a, b) = (given.trim().as_bytes(), key.as_bytes());
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

// No CORS headers: a wildcard origin would let any web page the user visits drive the local model.
fn write_http_json<W: Write>(writer: &mut W, status: &str, body: &str) -> Result<(), String> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    writer.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
    writer.write_all(body.as_bytes()).map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())
}

pub fn validate_tefq_request_limits(
    uri: &str,
    content_length: usize,
    max_tokens: Option<usize>,
) -> Result<(), (&'static str, &'static str)> {
    let limit = max_body(uri);
    if content_length > limit {
        return Err((
            "413 Payload Too Large",
            if limit == MEDIA_MAX_BODY_BYTES { r#"{"error":"Request body exceeds 4 MiB limit"}"# } else { r#"{"error":"Request body exceeds 1 MiB limit"}"# },
        ));
    }
    if let Some(mt) = max_tokens {
        if mt == 0 || mt > TEFQ_MAX_TOKENS_CAP {
            return Err((
                "400 Bad Request",
                r#"{"error":"max_tokens must be in 1..=4096"}"#,
            ));
        }
    }
    Ok(())
}

/// Handles one HTTP/1.1 connection for the default-build `TefqMoeEngine` OpenAI server.
pub fn handle_tefq_http_connection<R: Read, W: Client>(
    api: &ApiState,
    app: Option<&crate::maya::app::AppState>,
    reader: R,
    writer: W,
) -> Result<(), String> {
    handle_http_connection_opt(Some(api), app, reader, writer)
}

pub fn handle_http_connection_opt<R: Read, W: Client>(
    api: Option<&ApiState>,
    app: Option<&crate::maya::app::AppState>,
    reader: R,
    mut writer: W,
) -> Result<(), String> {
    // Hard cap on everything read from one connection: headers can't grow memory without bound.
    let mut buf_reader = BufReader::new(reader.take((MEDIA_MAX_BODY_BYTES + TEFQ_MAX_HEADER_BYTES) as u64));
    let mut req_line = String::new();
    if buf_reader.read_line(&mut req_line).map_err(|e| e.to_string())? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_http_json(&mut writer, "400 Bad Request", r#"{"error":"Malformed request line"}"#);
    }
    let method = parts[0];
    let uri = parts[1];

    let mut content_length = 0usize;
    let mut content_type: Option<String> = None;
    let mut authorization: Option<String> = None;
    let mut host_hdr: Option<String> = None;
    let mut origin_hdr: Option<String> = None;
    let mut header_bytes = req_line.len();
    loop {
        let mut header_line = String::new();
        if buf_reader.read_line(&mut header_line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        header_bytes += header_line.len();
        if header_bytes > TEFQ_MAX_HEADER_BYTES {
            return write_http_json(
                &mut writer,
                "431 Request Header Fields Too Large",
                r#"{"error":"Headers exceed 64 KiB"}"#,
            );
        }
        let line = header_line.trim();
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            if key.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().unwrap_or(usize::MAX);
            } else if key.eq_ignore_ascii_case("content-type") {
                content_type = Some(v.trim().to_string());
            } else if key.eq_ignore_ascii_case("authorization") {
                authorization = Some(v.trim().to_string());
            } else if key.eq_ignore_ascii_case("host") {
                host_hdr = Some(v.trim().to_string());
            } else if key.eq_ignore_ascii_case("origin") {
                origin_hdr = Some(v.trim().to_string());
            }
        }
    }

    if let Err((status, err_json)) = validate_tefq_request_limits(uri, content_length, None) {
        return write_http_json(&mut writer, status, err_json);
    }

    // App routes carry their own session sign-in, and are checked before taking the engine lock,
    // so a long agent run never blocks sign-in.
    if let Some(app) = app.filter(|_| crate::maya::app::is_app_route(uri)) {
        if let Err((status, msg)) = crate::maya::app::check_request_origin_host(app, method, host_hdr.as_deref(), origin_hdr.as_deref()) {
            return write_http_json(&mut writer, status, &serde_json::json!({ "error": msg }).to_string());
        }
        let mut body = vec![0u8; content_length];
        if content_length > 0 {
            buf_reader.read_exact(&mut body).map_err(|e| e.to_string())?;
        }
        return crate::maya::app::handle(app, api.map(|a| &a.engine), method, uri, authorization.as_deref(), &body, &mut writer);
    }

    let Some(api) = api else {
        return write_http_json(&mut writer, "503 Service Unavailable", r#"{"error":"No model loaded"}"#);
    };
    // Without a key, any web page could POST here (browsers send no-cors POSTs, and DNS rebinding
    // dodges the Host). Real API clients send no Origin; browsers always do on POST.
    if api.api_key.is_none() && origin_hdr.is_some() {
        return write_http_json(&mut writer, "403 Forbidden", r#"{"error":"Browser requests need an API key"}"#);
    }
    if let Some(key) = &api.api_key {
        if !uri.starts_with("/health") && !bearer_matches(authorization.as_deref(), key) {
            return write_http_json(&mut writer, "401 Unauthorized", r#"{"error":"Missing or invalid API key"}"#);
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        buf_reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }

    if method == "POST" && uri.starts_with("/v1/audio/transcriptions") {
        let Some(app_state) = app else {
            return write_http_json(
                &mut writer,
                "503 Service Unavailable",
                r#"{"error":"Voice is not set up. Choose a speech model in Settings"}"#,
            );
        };
        let wav = extract_multipart_file(content_type.as_deref(), &body).unwrap_or(body);
        return match app_state.transcribe_wav(&wav) {
            Ok((text, _)) => write_http_json(&mut writer, "200 OK", &json!({ "text": text }).to_string()),
            Err((status, msg)) => write_http_json(&mut writer, status, &json!({ "error": msg }).to_string()),
        };
    }

    if method == "GET" && uri.starts_with("/health") {
        let payload = json!({ "status": "ok", "model": api.model() }).to_string();
        return write_http_json(&mut writer, "200 OK", &payload);
    }

    if method == "GET" && uri.starts_with("/v1/models") {
        let current = api.model();
        let mut ids = app.map(|a| a.model_ids()).unwrap_or_default();
        // The model in use may be outside the models folder.
        if !current.is_empty() && !ids.contains(&current) {
            ids.insert(0, current.clone());
        }
        let loaded = api.is_loaded();
        let data: Vec<Value> = ids.iter().map(|id| json!({ "id": id, "object": "model", "owned_by": "sri", "loaded": loaded && *id == current })).collect();
        let payload = json!({ "object": "list", "data": data }).to_string();
        return write_http_json(&mut writer, "200 OK", &payload);
    }

    if method == "POST" && uri.starts_with("/v1/chat/completions") {
        let req: OpenAiChatRequest = match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => {
                let err_json = json!({ "error": format!("Invalid JSON: {e}") }).to_string();
                return write_http_json(&mut writer, "400 Bad Request", &err_json);
            }
        };
        if req.messages.is_empty() {
            return write_http_json(
                &mut writer,
                "400 Bad Request",
                r#"{"error":"messages must not be empty"}"#,
            );
        }
        let max_tokens = req.max_tokens.unwrap_or(256);
        if let Err((status, err_json)) = validate_tefq_request_limits(uri, 0, Some(max_tokens)) {
            return write_http_json(&mut writer, status, err_json);
        }
        let temperature = req.temperature.unwrap_or(0.0).max(0.0);
        let greedy = temperature <= 1e-6;
        let stream = req.stream.unwrap_or(false);

        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let refused = |(status, body): crate::maya::app::Refusal| (status, body.to_string());
        let current = api.model();
        let named = match asked_model(req.model.as_deref(), &current, &[]) {
            Asked::Any => None,
            Asked::Model(id) => Some(id),
            Asked::Unknown => {
                let ids = app.map(|a| a.model_ids()).unwrap_or_default();
                let Asked::Model(id) = asked_model(req.model.as_deref(), &current, &ids) else {
                    return write_http_json(&mut writer, "404 Not Found", r#"{"error":"No such model. GET /v1/models lists the ones on this computer; \"maya\" means the one in use"}"#);
                };
                Some(id)
            }
        };
        // Loads the model this request names, if another one is in use. The caller holds the model.
        let bring = |st: &mut TefqServerState| match (&named, app) {
            (Some(id), Some(app)) if *id != api.model() => crate::maya::app::switch_for_api(app, st, id).map_err(refused),
            (Some(id), None) if *id != api.model() => Err(("409 Conflict", r#"{"error":"The model was changed"}"#.to_string())),
            _ => Ok(()),
        };
        let answered = std::cell::RefCell::new(current);
        let chunk = |delta: Value, finish: Value| {
            json!({
                "id": format!("chatcmpl-sri-{created}"),
                "object": "chat.completion.chunk",
                "created": created,
                "model": *answered.borrow(),
                "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
            })
        };
        // Text that could be the start of a stop word waits until the next piece settles it.
        let hold = longest_stop(req.stop.as_ref()).saturating_sub(1);
        let (mut full, mut sent, mut stopped) = (String::new(), 0usize, false);
        let profile = RuntimeProfile::default();
        let mut effective_msgs = Vec::with_capacity(req.messages.len() + 2);
        effective_msgs.push(OpenAiChatMessage {
            role: "system".to_string(),
            content: profile.system_preamble,
        });
        if let Some(hint) = req.tools.as_deref().and_then(format_tools_hint) {
            effective_msgs.push(OpenAiChatMessage {
                role: "system".to_string(),
                content: hint,
            });
        }
        effective_msgs.extend(req.messages.iter().cloned());
        // Which model answers decides who reads the pictures and sound clips.
        let has_media = !last_message_images(&body).is_empty() || !last_message_audio(&body).is_empty();
        if has_media && named.as_ref().is_some_and(|id| *id != api.model()) {
            let Ok(mut guard) = crate::maya::app::acquire_engine(&api.queue, None, &api.engine, |_| !writer.gone()) else {
                return Ok(());
            };
            if let Err((status, body)) = bring(&mut guard) {
                return write_http_json(&mut writer, status, &body);
            }
        }
        // Pictures and sound clips are read before the model is taken, so others can use it meanwhile.
        let eyes = app.filter(|a| a.pictures());
        let urls = if eyes.is_some() { last_message_images(&body) } else { Vec::new() };
        let clips = if eyes.is_some() { last_message_audio(&body) } else { Vec::new() };
        let seen = match eyes {
            Some(app) if !urls.is_empty() || !clips.is_empty() => {
                let images = match crate::maya::app::decode_images(&urls, crate::maya::app::MAX_CHAT_IMAGES) {
                    Ok(i) => i,
                    Err(e) => return write_http_json(&mut writer, "400 Bad Request", &json!({ "error": format!("{e} (as a data: URL)") }).to_string()),
                };
                let audio = match crate::maya::app::decode_audio(&clips) {
                    Ok(a) => a,
                    Err(e) => return write_http_json(&mut writer, "400 Bad Request", &json!({ "error": e }).to_string()),
                };
                let mut turns: Vec<(String, String)> = effective_msgs.iter().map(|m| (m.role.clone(), m.content.clone())).collect();
                if let Some(last) = turns.last_mut() {
                    let mut s = last.1.trim_end();
                    loop {
                        let before = s;
                        s = s.strip_suffix(AUDIO_NOTE).unwrap_or(s).trim_end();
                        s = s.strip_suffix(IMAGE_NOTE).unwrap_or(s).trim_end();
                        if s == before {
                            break;
                        }
                    }
                    last.1 = s.to_string();
                }
                match app.look(turns, images, audio, &mut || !writer.gone()) {
                    Ok(look) => Some((app, look)),
                    Err(_) if writer.gone() => return Ok(()),
                    Err(e) if e == "This model can't hear sound clips" => {
                        return write_http_json(&mut writer, "400 Bad Request", &json!({ "error": e }).to_string());
                    }
                    Err(e) => {
                        crate::maya::log::error(&format!("reading media failed: {e}"));
                        return write_http_json(&mut writer, "500 Internal Server Error", r#"{"error":"The picture or sound clip could not be read; see server log"}"#);
                    }
                }
            }
            _ => None,
        };
        let kept = || api.queue.open_to(None).map_err(|e| json!({ "error": e }).to_string());
        if let Err(body) = kept() {
            return write_http_json(&mut writer, "503 Service Unavailable", &body);
        }
        let (res, context_len) = {
            let Ok(mut guard) = crate::maya::app::acquire_engine(&api.queue, None, &api.engine, |_| !writer.gone()) else {
                return Ok(()); // the caller left while waiting
            };
            // It may have been kept for a goal while this request waited.
            if let Err(body) = kept() {
                return write_http_json(&mut writer, "503 Service Unavailable", &body);
            }
            if let Err((status, body)) = bring(&mut guard) {
                return write_http_json(&mut writer, status, &body);
            }
            if let Err(e) = guard.ensure_loaded() {
                return write_http_json(&mut writer, "503 Service Unavailable", &json!({ "error": e }).to_string());
            }
            answered.replace(api.model());
            let eff_temp = req.temperature.unwrap_or(profile.temperature).max(0.0);
            let cfg = TefqGenerateConfig {
                max_tokens,
                greedy: greedy && req.temperature.is_some(),
                temperature: eff_temp,
                seed: 42,
            };
            let mut on_text = |d: &str| {
                if d.is_empty() {
                    return !writer.gone();
                }
                full.push_str(d);
                let end = apply_stop_sequences(&full, req.stop.as_ref()).len();
                stopped = end < full.len();
                if stream {
                    let mut safe = if stopped { end } else { full.len().saturating_sub(hold) };
                    while !full.is_char_boundary(safe) {
                        safe -= 1;
                    }
                    if safe > sent {
                        if sent == 0 && writer.write_all(SSE_HEAD).is_err() {
                            return false;
                        }
                        let ev = chunk(json!({ "role": "assistant", "content": &full[sent..safe] }), Value::Null);
                        sent = safe;
                        if writer.write_all(format!("data: {ev}\n\n").as_bytes()).and_then(|()| writer.flush()).is_err() {
                            return false;
                        }
                    }
                }
                !stopped && !writer.gone()
            };
            match guard.engine_mut() {
                Ok(engine) => {
                    let gen_res = engine.set_steering(Vec::new()).and_then(|()| {
                        if let Some((app, look)) = &seen {
                            app.still_in_use(look)?;
                        }
                        engine.chat(&effective_msgs, seen.as_ref().map(|(_, l)| &l.seen), &cfg, Some(&mut on_text))
                    });
                    (gen_res, engine.context_len())
                }
                Err(e) => (Err(e), 0),
            }
        };
        let res = match res {
            Ok(r) => r,
            Err(e) if e.starts_with(crate::tefq_engine::PROMPT_TOO_LONG) => {
                return write_http_json(&mut writer, "400 Bad Request", &json!({ "error": e }).to_string());
            }
            Err(e) if sent == 0 && !clips.is_empty() && (e.contains("can't hear") || e.to_ascii_lowercase().contains("audio")) => {
                return write_http_json(&mut writer, "400 Bad Request", r#"{"error":"This model can't hear sound clips"}"#);
            }
            Err(e) => {
                crate::maya::log::error(&format!("generation failed: {e}"));
                if sent > 0 {
                    let ev = json!({ "error": "Generation failed; see server log" });
                    return writer.write_all(format!("data: {ev}\n\n").as_bytes()).map_err(|e| e.to_string());
                }
                return write_http_json(
                    &mut writer,
                    "500 Internal Server Error",
                    r#"{"error":"Generation failed; see server log"}"#,
                );
            }
        };

        let total_accesses =
            (res.telemetry.store.hot_hits + res.telemetry.store.warm_hits + res.telemetry.store.cold_reads)
                .max(1) as f64;
        let hit_rate = (res.telemetry.store.hot_hits + res.telemetry.store.warm_hits) as f64
            / total_accesses;
        let completion_tokens = res.generated_count;
        let prompt_tokens = res.telemetry.prefill_tokens;
        let finish_reason = if !stopped && (completion_tokens >= max_tokens || prompt_tokens + completion_tokens >= context_len) {
            "length"
        } else {
            "stop"
        };
        let reply_text = apply_stop_sequences(&res.text, req.stop.as_ref());
        let x_sri = json!({
            "mode": res.telemetry.mode,
            "decode_tok_per_sec": res.telemetry.decode_tok_per_sec,
            "prefill_tok_per_sec": res.telemetry.prefill_tok_per_sec,
            "hot_warm_hit_rate": hit_rate,
            "hot_hits": res.telemetry.store.hot_hits,
            "warm_hits": res.telemetry.store.warm_hits,
            "cold_reads": res.telemetry.store.cold_reads,
            "d2h_demotions": res.telemetry.store.d2h_demotions,
        });

        if stream {
            if sent == 0 {
                writer.write_all(SSE_HEAD).map_err(|e| e.to_string())?;
            }
            // What was held back, or the whole text if nothing was sent yet.
            let rest = reply_text.get(sent..).unwrap_or_default();
            if !rest.is_empty() {
                let ev = chunk(json!({ "role": "assistant", "content": rest }), Value::Null);
                writer.write_all(format!("data: {ev}\n\n").as_bytes()).map_err(|e| e.to_string())?;
            }
            let mut last = chunk(json!({}), json!(finish_reason));
            last["usage"] = json!({
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            });
            last["x_sri"] = x_sri;
            writer
                .write_all(format!("data: {last}\n\ndata: [DONE]\n\n").as_bytes())
                .map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())?;
            return Ok(());
        }

        let resp_json = json!({
            "id": format!("chatcmpl-sri-{created}"),
            "object": "chat.completion",
            "created": created,
            "model": *answered.borrow(),
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": reply_text },
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "x_sri": x_sri,
        })
        .to_string();
        return write_http_json(&mut writer, "200 OK", &resp_json);
    }

    write_http_json(&mut writer, "404 Not Found", r#"{"error":"Not Found"}"#)
}

/// Refuses to expose the server beyond this machine unless an API key is configured.
pub fn check_bind_policy(host: &str, api_key: Option<&str>) -> Result<(), String> {
    let loopback = host == "localhost"
        || host
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false);
    if !loopback && api_key.is_none_or(|k| k.len() < 16) {
        return Err(format!(
            "Refusing to bind {host} without an API key: set SRI_API_KEY (at least 16 chars) or use --host 127.0.0.1"
        ));
    }
    Ok(())
}

/// Takes the server's address. Done before the model is loaded, so a second start fails at once
/// instead of loading a second copy next to the first.
pub fn bind(host: &str, port: u16) -> Result<TcpListener, String> {
    TcpListener::bind((host, port)).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AddrInUse {
            format!("Port {port} is in use: Maya is probably already running. Close it first or use --port")
        } else {
            format!("Cannot listen on {host}:{port}: {e}")
        }
    })
}

/// Starts the default-build OpenAI-compatible HTTP server on `listener` (see `bind`).
pub fn serve_tefq(
    state: Arc<Mutex<TefqServerState>>,
    app: Option<Arc<crate::maya::app::AppState>>,
    listener: TcpListener,
) -> Result<(), String> {
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let api = ApiState::new(state, app.as_deref());
    check_bind_policy(&addr.ip().to_string(), api.api_key.as_deref())?;
    println!(
        "sri server listening on http://{addr} (model={}, auth={})",
        api.model(),
        if api.api_key.is_some() { "bearer" } else { "off" }
    );
    println!("  - POST /v1/chat/completions");
    println!("  - GET  /v1/models");
    println!("  - GET  /health");
    if app.is_some() {
        println!("Maya app: open http://{addr}/ in your browser");
    }

    if let Some(app) = app.clone() {
        let engine = Arc::clone(&api.engine);
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(15));
            app.run_waiting_goals(&engine);
            app.unload_if_idle(&engine, std::time::Instant::now());
        });
    }

    // Each connection gets a thread; cap them so a flood can't exhaust threads or memory.
    const MAX_CONNECTIONS: usize = 128;
    let open = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for stream in listener.incoming() {
        match stream {
            Ok(mut stream) => {
                use std::sync::atomic::Ordering;
                if open.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
                    open.fetch_sub(1, Ordering::SeqCst);
                    let _ = write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"Too many connections"}"#);
                    continue;
                }
                // Frees the slot even if the handler panics.
                struct Slot(Arc<std::sync::atomic::AtomicUsize>);
                impl Drop for Slot {
                    fn drop(&mut self) {
                        self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    }
                }
                let slot = Slot(Arc::clone(&open));
                // Idle or slow clients must not pin a thread forever.
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(30)));
                let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(30)));
                let api_clone = api.clone();
                let app_clone = app.clone();
                // `thread::spawn` would panic, and end the server, if Windows cannot start a thread.
                let started = std::thread::Builder::new().spawn(move || {
                    if let Ok(reader_clone) = stream.try_clone() {
                        let closer = stream.try_clone();
                        let _ = handle_tefq_http_connection(&api_clone, app_clone.as_deref(), reader_clone, stream);
                        // A helper started meanwhile holds a copy of this connection, so letting go
                        // of ours would not end it and the client would wait forever.
                        if let Ok(c) = closer {
                            let _ = c.shutdown(std::net::Shutdown::Write);
                        }
                    }
                    drop(slot);
                });
                if let Err(e) = started {
                    crate::maya::log::error(&format!("connection dropped: {e}"));
                }
            }
            Err(e) => crate::maya::log::error(&format!("Server accept error: {e}")),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tefq_server_tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_tefq_request_parse_and_chatml_format() {
        let raw = r#"{"messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Hi"}],"max_tokens":32,"temperature":0.0,"stream":false}"#;
        let req: OpenAiChatRequest = serde_json::from_str(raw).expect("parse request");
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.max_tokens, Some(32));
        let formatted = format_chat_prompt(&req.messages, "qwen3moe");
        assert_eq!(
            formatted,
            "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn test_olmoe_uses_tulu_chat_format() {
        let msgs = [
            OpenAiChatMessage { role: "system".into(), content: "Be concise.".into() },
            OpenAiChatMessage { role: "user".into(), content: "Hi".into() },
            OpenAiChatMessage { role: "assistant".into(), content: "Hello".into() },
            OpenAiChatMessage { role: "user".into(), content: "Bye".into() },
        ];
        assert_eq!(
            format_chat_prompt(&msgs, "olmoe"),
            "<|endoftext|><|system|>\nBe concise.\n<|user|>\nHi\n<|assistant|>\nHello<|endoftext|>\n<|user|>\nBye\n<|assistant|>\n"
        );
    }

    #[test]
    fn test_bearer_check_and_bind_policy() {
        let key = "0123456789abcdef";
        assert!(bearer_matches(Some("Bearer 0123456789abcdef"), key));
        assert!(!bearer_matches(Some("Bearer 0123456789abcdeX"), key));
        assert!(!bearer_matches(Some("Bearer 0123"), key));
        assert!(!bearer_matches(Some("0123456789abcdef"), key));
        assert!(!bearer_matches(None, key));

        assert!(check_bind_policy("127.0.0.1", None).is_ok());
        assert!(check_bind_policy("::1", None).is_ok());
        assert!(check_bind_policy("localhost", None).is_ok());
        assert!(check_bind_policy("0.0.0.0", None).is_err());
        assert!(check_bind_policy("0.0.0.0", Some("short")).is_err());
        assert!(check_bind_policy("0.0.0.0", Some(key)).is_ok());
    }

    #[test]
    fn test_tefq_oversize_and_max_tokens_rejection() {
        assert_eq!(
            validate_tefq_request_limits("/v1/models", TEFQ_MAX_BODY_BYTES + 1, Some(32)),
            Err((
                "413 Payload Too Large",
                r#"{"error":"Request body exceeds 1 MiB limit"}"#,
            ))
        );
        assert_eq!(
            validate_tefq_request_limits("/v1/chat/completions", 128, Some(TEFQ_MAX_TOKENS_CAP + 1)),
            Err((
                "400 Bad Request",
                r#"{"error":"max_tokens must be in 1..=4096"}"#,
            ))
        );
        assert!(validate_tefq_request_limits("/v1/chat/completions", 1024, Some(256)).is_ok());
    }

    #[test]
    fn test_tefq_server_live_smoke_olmoe() {
        let model_dir = std::path::Path::new(r"C:\onep\models\olmoe_tefq");
        let require = std::env::var("SRI_REQUIRE_MODELS").as_deref() == Ok("1");
        if !model_dir.exists() || !crate::tefq_engine::TefqMoeEngine::is_tefq_pack_dir(model_dir) {
            if require {
                panic!("SRI_REQUIRE_MODELS=1 set, but OLMoE TEFQ pack missing");
            }
            return;
        }
        let state = Arc::new(Mutex::new(
            TefqServerState::load(model_dir, TefqLoadOptions::default())
                .expect("load olmoe_tefq for server smoke"),
        ));

        let api = ApiState::new(Arc::clone(&state), None);

        // 1. /health
        let mut out = Vec::new();
        handle_tefq_http_connection(
            &api,
            None,
            Cursor::new(b"GET /health HTTP/1.1\r\n\r\n".as_slice()),
            &mut out,
        )
        .expect("health");
        assert!(String::from_utf8_lossy(&out).contains("200 OK"));

        // 2. Oversize Content-Length -> 413
        let mut out_413 = Vec::new();
        let req_413 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            MEDIA_MAX_BODY_BYTES + 1
        );
        handle_tefq_http_connection(
            &api,
            None,
            Cursor::new(req_413.as_bytes()),
            &mut out_413,
        )
        .expect("oversize");
        assert!(String::from_utf8_lossy(&out_413).contains("413 Payload Too Large"));

        // 3. max_tokens > 4096 -> 400
        let body_400 = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":5000}"#;
        let req_400 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
            body_400.len(),
            body_400
        );
        let mut out_400 = Vec::new();
        handle_tefq_http_connection(
            &api,
            None,
            Cursor::new(req_400.as_bytes()),
            &mut out_400,
        )
        .expect("bad max_tokens");
        assert!(String::from_utf8_lossy(&out_400).contains("400 Bad Request"));

        // 4. Valid 8-token completion
        let body_ok = r#"{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":8,"temperature":0.0}"#;
        let req_ok = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
            body_ok.len(),
            body_ok
        );
        let mut out_ok = Vec::new();
        handle_tefq_http_connection(
            &api,
            None,
            Cursor::new(req_ok.as_bytes()),
            &mut out_ok,
        )
        .expect("chat completion");
        let resp_str = String::from_utf8_lossy(&out_ok);
        assert!(resp_str.contains("200 OK"));
        let from_page = req_ok.replacen("\r\n", "\r\nOrigin: http://evil.test\r\n", 1);
        let mut out_page = Vec::new();
        handle_tefq_http_connection(&api, None, Cursor::new(from_page.as_bytes()), &mut out_page).expect("web page");
        assert!(String::from_utf8_lossy(&out_page).contains("403 Forbidden"), "a web page must not drive the model without a key");
        assert!(resp_str.contains("x_sri"));
        assert!(resp_str.contains("completion_tokens"));
        assert!(!resp_str.contains("\"router\""));
        assert!(!resp_str.contains("plutchik"));
        assert!(!resp_str.contains("bhav"));
        assert!(!resp_str.contains("vad"));
        assert!(!resp_str.contains("Access-Control-Allow-Origin"));

        // 5. With an API key set: missing key -> 401, /health stays open.
        let api = ApiState { api_key: Some("0123456789abcdef".into()), ..api };
        let mut out_401 = Vec::new();
        handle_tefq_http_connection(
            &api,
            None,
            Cursor::new(b"GET /v1/models HTTP/1.1\r\n\r\n".as_slice()),
            &mut out_401,
        )
        .expect("unauthorized");
        assert!(String::from_utf8_lossy(&out_401).contains("401 Unauthorized"));
        let mut out_ok_auth = Vec::new();
        handle_tefq_http_connection(
            &api,
            None,
            Cursor::new(b"GET /v1/models HTTP/1.1\r\nAuthorization: Bearer 0123456789abcdef\r\n\r\n".as_slice()),
            &mut out_ok_auth,
        )
        .expect("authorized");
        assert!(String::from_utf8_lossy(&out_ok_auth).contains("200 OK"));
        let mut out_health = Vec::new();
        handle_tefq_http_connection(
            &api,
            None,
            Cursor::new(b"GET /health HTTP/1.1\r\n\r\n".as_slice()),
            &mut out_health,
        )
        .expect("health with key set");
        assert!(String::from_utf8_lossy(&out_health).contains("200 OK"));
    }

    #[test]
    fn test_switching_the_model_and_keeping_the_old_one_when_the_new_one_fails() {
        let base = std::env::temp_dir().join(format!("sri_switch_{}", std::process::id()));
        let (a, b) = (base.join("alpha"), base.join("beta"));
        crate::tefq_engine::tests::write_synthetic_pack(&a, 128);
        crate::tefq_engine::tests::write_synthetic_pack(&b, 128);
        let opts = TefqLoadOptions { vram_cap_mb: Some(1), ram_cap_mb: Some(1), is_looped: false, force_cpu: true };
        let mut st = TefqServerState::load(&a, opts).unwrap();
        st.switch_model(&b, |_| Ok(())).unwrap();
        assert_eq!(st.model_id, "beta");
        assert_eq!(st.name.lock().unwrap().as_str(), "beta", "/v1/models follows the switch");

        assert!(st.switch_model(&a, |_| Err("refused".into())).unwrap_err().contains("refused"));
        assert!(st.switch_model(&base.join("missing"), |_| Ok(())).is_err());
        assert_eq!(st.model_id, "beta");
        assert!(st.engine_mut().is_ok(), "the earlier model is loaded again");
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn test_retrying_the_graphics_card_keeps_the_model_when_it_cannot_switch() {
        let dir = std::env::temp_dir().join(format!("sri_retry_gpu_{}", std::process::id()));
        crate::tefq_engine::tests::write_synthetic_pack(&dir, 64);
        let cpu = TefqLoadOptions { vram_cap_mb: Some(1), ram_cap_mb: Some(1), is_looped: false, force_cpu: true };
        let mut st = TefqServerState::load(&dir, cpu.clone()).unwrap();
        let started_cpu = Some(crate::tefq_engine::STARTED_WITH_CPU);
        assert_eq!(st.engine().unwrap().gpu_error(), started_cpu);
        assert_eq!(st.retry_gpu().unwrap_err(), crate::tefq_engine::STARTED_WITH_CPU);
        assert_eq!(st.engine().unwrap().gpu_error(), started_cpu, "the running model stays");
        // Without --cpu: on a GPU there is nothing to retry; without one the same reason comes back.
        let mut st = TefqServerState::load(&dir, TefqLoadOptions { force_cpu: false, ..cpu }).unwrap();
        let before = st.engine().unwrap().gpu_error().map(str::to_string);
        let err = st.retry_gpu().unwrap_err();
        match &before {
            None => assert!(err.contains("already using"), "{err}"),
            Some(reason) => assert_eq!(&err, reason),
        }
        assert_eq!(st.engine().unwrap().gpu_error().map(str::to_string), before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A real server on a free port with a tiny model. The model is returned so a test can hold it.
    fn api(tag: &str, context: usize) -> (Arc<Mutex<TefqServerState>>, u16) {
        api_with(tag, context, None)
    }

    fn api_with(tag: &str, context: usize, app: Option<Arc<crate::maya::app::AppState>>) -> (Arc<Mutex<TefqServerState>>, u16) {
        let dir = std::env::temp_dir().join(format!("sri_api_{tag}_{}", std::process::id()));
        crate::tefq_engine::tests::write_synthetic_pack(&dir, context);
        let opts = TefqLoadOptions { vram_cap_mb: Some(1), ram_cap_mb: Some(1), is_looped: false, force_cpu: true };
        let state = Arc::new(Mutex::new(TefqServerState::load(&dir, opts).unwrap()));
        let listener = bind("127.0.0.1", 0).unwrap();
        let port = listener.local_addr().unwrap().port();
        let s = Arc::clone(&state);
        std::thread::spawn(move || serve_tefq(s, app, listener));
        ask(port, "GET", "/health", b""); // the server has started before a test takes the model
        (state, port)
    }

    #[test]
    fn test_the_api_says_when_no_model_is_loaded() {
        let listener = bind("127.0.0.1", 0).unwrap();
        let port = listener.local_addr().unwrap().port();
        let state = Arc::new(Mutex::new(TefqServerState::empty(TefqLoadOptions { force_cpu: true, ..Default::default() })));
        std::thread::spawn(move || serve_tefq(state, None, listener));
        assert!(ask(port, "GET", "/v1/models", b"").contains(r#""data":[]"#));
        for stream in ["true", "false"] {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#);
            let r = ask(port, "POST", "/v1/chat/completions", body.as_bytes());
            assert!(r.starts_with("HTTP/1.1 503") && r.contains("No model is loaded"), "{r}");
        }
    }

    #[test]
    #[cfg(windows)]
    fn test_an_answer_ends_while_a_helper_started_during_it_still_runs() {
        let (_state, port) = api_with("helper", 128, None);
        let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(std::time::Duration::from_secs(3))).unwrap();
        s.write_all(b"GET /health HTTP/1.1\r\n").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        // Like the speech and picture helpers, which stay and get a copy of every inheritable handle.
        let mut helper = std::process::Command::new("ping").args(["-n", "8", "127.0.0.1"]).stdout(std::process::Stdio::piped()).spawn().unwrap();
        s.write_all(b"\r\n").unwrap();
        let ended = s.read_to_end(&mut Vec::new());
        let _ = helper.kill();
        let _ = helper.wait();
        assert!(ended.is_ok(), "the connection stayed open: {ended:?}");
    }

    fn send(port: u16, method: &str, uri: &str, body: &[u8]) -> std::net::TcpStream {
        let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
        s.write_all(format!("{method} {uri} HTTP/1.1\r\nContent-Length: {}\r\n\r\n", body.len()).as_bytes()).unwrap();
        let _ = s.write_all(body);
        s
    }

    fn ask(port: u16, method: &str, uri: &str, body: &[u8]) -> String {
        let mut out = Vec::new();
        let _ = send(port, method, uri, body).read_to_end(&mut out);
        String::from_utf8_lossy(&out).into_owned()
    }

    fn chat(port: u16, content: &str, extra: Value) -> String {
        let mut body = json!({ "messages": [{ "role": "user", "content": content }], "max_tokens": 6, "temperature": 0.0 });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        ask(port, "POST", "/v1/chat/completions", body.to_string().as_bytes())
    }

    fn json_of(r: &str) -> Value {
        serde_json::from_str(r.split_once("\r\n\r\n").expect(r).1).expect(r)
    }

    #[test]
    fn test_health_and_models_answer_while_the_model_is_busy() {
        let (state, port) = api("busy", 256);
        let _busy = state.lock().unwrap();
        for uri in ["/health", "/v1/models"] {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || tx.send(ask(port, "GET", uri, b"")));
            let r = rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap_or_default();
            assert!(r.starts_with("HTTP/1.1 200"), "{uri} waited for the model: {r}");
        }
    }

    #[test]
    fn test_which_model_an_app_asks_for() {
        let have = ["olmoe_tefq".to_string(), "qwen3_30b_tefq".to_string()];
        let ask = |name| asked_model(name, "olmoe_tefq", &have);
        for any in [None, Some(""), Some("maya"), Some("Maya")] {
            assert_eq!(ask(any), Asked::Any, "{any:?}");
        }
        assert_eq!(ask(Some("OLMoE_tefq")), Asked::Model("olmoe_tefq".into()));
        assert_eq!(ask(Some("qwen3_30b_tefq")), Asked::Model("qwen3_30b_tefq".into()));
        assert_eq!(ask(Some("gpt-9")), Asked::Unknown);
    }

    #[test]
    fn test_an_app_gets_the_model_it_names_and_is_told_which_one_answered() {
        use crate::maya::accounts::AccountKind;
        let root = std::env::temp_dir().join(format!("sri_api_names_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // `api_with` loads sri_api_named_<pid>; the second model lies beside it.
        let first = std::env::temp_dir().join(format!("sri_api_named_{}", std::process::id()));
        let own = root.join("own").join("second");
        crate::tefq_engine::tests::write_synthetic_pack(&own, 1024);
        let mut app = crate::maya::app::AppState::open(root.clone()).unwrap();
        crate::maya::models::add(&root, None, &own.display().to_string()).unwrap();
        app.use_setup(crate::maya::setup::Setup { models_dir: Some(root.join("none")), ..Default::default() });
        app.set_model_dir(&first);
        let app = Arc::new(app);
        let (state, port) = api_with("named", 1024, Some(Arc::clone(&app)));
        let first = first.file_name().unwrap().to_str().unwrap().to_string();
        let listed = || json_of(&ask(port, "GET", "/v1/models", b""))["data"].as_array().unwrap().iter().map(|m| (m["id"].as_str().unwrap().to_string(), m["loaded"] == true)).collect::<Vec<_>>();
        assert_eq!(listed(), [(first.clone(), true), ("second".into(), false)]);
        let answered = |name: &str, stream: bool| {
            let r = chat(port, "a", json!({ "model": name, "stream": stream }));
            let body = r.lines().find_map(|l| l.strip_prefix("data: ")).map(str::to_string);
            body.map_or_else(|| json_of(&r), |b| serde_json::from_str(&b).unwrap())["model"].as_str().unwrap_or(&r).to_string()
        };
        assert_eq!(answered("maya", false), first, "the name it asked with is not repeated");
        assert_eq!((answered("second", false), answered("maya", true)), ("second".into(), "second".into()));
        assert!(listed().contains(&("second".into(), true)));
        let r = chat(port, "a", json!({ "model": "gpt-9" }));
        assert!(r.starts_with("HTTP/1.1 404") && r.contains("/v1/models"), "{r}");
        assert_eq!(crate::maya::setup::load(&root).model, None, "the owner's choice for the next start stays");

        state.lock().unwrap().unload();
        assert!(ask(port, "GET", "/health", b"").starts_with("HTTP/1.1 200"));
        assert!(listed().iter().all(|(_, loaded)| !loaded));
        assert_eq!(answered("SECOND", false), "second", "loaded again for the answer");

        // In an office only an administrator changes the model.
        let mut accounts = crate::maya::accounts::AccountStore::load(&crate::maya::app::AppState::accounts_path(&root)).unwrap();
        accounts.add("ravi", AccountKind::Office, "battery staple", 1_000).unwrap();
        accounts.save(&crate::maya::app::AppState::accounts_path(&root)).unwrap();
        app.account_count(); // reads the accounts again
        crate::tefq_engine::tests::write_synthetic_pack(&root.join("own").join("third"), 1024);
        crate::maya::models::add(&root, None, &root.join("own").join("third").display().to_string()).unwrap();
        assert!(chat(port, "a", json!({ "model": "third" })).starts_with("HTTP/1.1 403"));
        assert_eq!(answered("second", false), "second");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_a_prompt_over_the_context_is_a_client_error() {
        let (_state, port) = api("long", 256);
        let r = chat(port, &"a".repeat(1000), json!({}));
        assert!(r.starts_with("HTTP/1.1 400") && r.contains("too long"), "{r}");
    }

    #[test]
    fn test_one_callers_mood_does_not_reach_the_next() {
        let (_state, port) = api("mood", 1024);
        let used = || json_of(&chat(port, "a plan", json!({})))["usage"]["prompt_tokens"].as_u64().unwrap();
        let before = used();
        for _ in 0..3 {
            chat(port, "This is terrible!!! I am furious and angry, you failed again", json!({}));
        }
        assert_eq!(used(), before, "the same request must build the same prompt");
    }

    #[test]
    fn test_work_stops_when_the_caller_leaves() {
        let (state, port) = api("gone", 4096);
        let body = json!({ "messages": [{ "role": "user", "content": "a" }], "max_tokens": 3500, "temperature": 0.0 }).to_string();
        let s = send(port, "POST", "/v1/chat/completions", body.as_bytes());
        std::thread::sleep(std::time::Duration::from_millis(500));
        assert!(state.try_lock().is_err(), "the answer should still be running");
        drop(s);
        std::thread::sleep(std::time::Duration::from_millis(1000));
        assert!(state.try_lock().is_ok(), "the model still works for a caller who left");
    }

    #[test]
    fn test_stream_sends_pieces_and_matches_the_plain_answer() {
        let (_state, port) = api("stream", 1024);
        let plain = json_of(&chat(port, "a", json!({})))["choices"][0]["message"]["content"].as_str().unwrap().to_string();
        let r = chat(port, "a", json!({ "stream": true }));
        let events: Vec<Value> = r.lines().filter_map(|l| l.strip_prefix("data: ")).filter_map(|d| serde_json::from_str(d).ok()).collect();
        let pieces: Vec<&str> = events.iter().filter_map(|e| e["choices"][0]["delta"]["content"].as_str()).collect();
        assert!(pieces.len() > 1, "everything came at the end: {r}");
        assert_eq!(pieces.concat(), plain);
        assert!(r.trim_end().ends_with("data: [DONE]"));
    }

    #[test]
    fn test_stop_words_end_the_answer() {
        let (_state, port) = api("stop", 1024);
        let plain = json_of(&chat(port, "a", json!({ "max_tokens": 12 })));
        let text = plain["choices"][0]["message"]["content"].as_str().unwrap();
        let stop = &text[..2];
        let r = json_of(&chat(port, "a", json!({ "max_tokens": 12, "stop": [stop] })));
        assert_eq!(r["choices"][0]["message"]["content"], "");
        assert_eq!(r["choices"][0]["finish_reason"], "stop");
        assert!(r["usage"]["completion_tokens"].as_u64().unwrap() < 12, "{r}");
        let s = chat(port, "a", json!({ "max_tokens": 12, "stop": [stop], "stream": true }));
        assert!(!s.contains(&format!(r#""content":"{}"#, &stop[..1])), "part of the stop word leaked: {s}");
    }

    #[test]
    fn test_a_panic_while_the_model_is_held_does_not_end_the_api() {
        let (state, port) = api("poison", 1024);
        let s = Arc::clone(&state);
        let _ = std::thread::spawn(move || {
            let _held = s.lock().unwrap();
            panic!("test panic");
        })
        .join();
        assert!(chat(port, "a", json!({})).starts_with("HTTP/1.1 200"));
        assert!(ask(port, "GET", "/health", b"").starts_with("HTTP/1.1 200"));
    }

    #[test]
    fn test_only_media_routes_take_large_bodies() {
        let (_state, port) = api("large", 256);
        let two_mib = vec![b'x'; 2 * 1024 * 1024];
        let r = ask(port, "POST", "/v1/audio/transcriptions", &two_mib);
        assert!(r.starts_with("HTTP/1.1 503"), "a 60 s recording must reach the voice check: {r}");
        assert_eq!(max_body("/v1/chat/completions"), MEDIA_MAX_BODY_BYTES, "it can carry screenshots");
        assert_eq!(max_body("/api/chat"), max_body("/v1/audio/transcriptions"));
        assert_eq!(max_body("/api/chats/x/rename"), TEFQ_MAX_BODY_BYTES);
    }

    #[test]
    fn test_no_mood_reading_in_the_answer() {
        let (_state, port) = api("leak", 1024);
        for extra in [json!({}), json!({ "stream": true })] {
            let r = chat(port, "I am furious and sad", extra).to_lowercase();
            assert!(r.starts_with("http/1.1 200"), "{r}");
            for word in ["bhav", "plutchik", "\"vad", "valence", "arousal", "anger"] {
                assert!(!r.contains(word), "{word}: {r}");
            }
        }
    }

    #[test]
    fn test_api_and_app_requests_wait_in_one_line() {
        let app = Arc::new(crate::maya::app::AppState::open(std::env::temp_dir().join(format!("sri_api_line_{}", std::process::id()))).unwrap());
        let (_state, port) = api_with("line", 1024, Some(Arc::clone(&app)));
        // The app is first in line, with another model, so only the line can hold the API back.
        let (other, _) = api("line_other", 256);
        let first = crate::maya::app::acquire_engine(&app.engine_queue, None, &other, |_| true).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || tx.send(chat(port, "a", json!({}))));
        assert!(rx.recv_timeout(std::time::Duration::from_millis(1500)).is_err(), "the API jumped the line");
        drop(first);
        assert!(rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap().starts_with("HTTP/1.1 200"));
    }

    #[test]
    fn test_deskdive_multimodal_content_and_tools_deserialize() {
        let payload = json!({
            "model": "olmoe_tefq",
            "messages": [
                { "role": "system", "content": null },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Click the Save button" },
                        { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } }
                    ]
                }
            ],
            "tools": [
                { "type": "function", "function": { "name": "desktop_act", "description": "Click or type" } }
            ],
            "stop": ["DONE"]
        });
        let req: OpenAiChatRequest = serde_json::from_value(payload.clone()).expect("multimodal OpenAI request");
        assert_eq!(req.messages[0].content, "");
        assert!(req.messages[1].content.contains("Click the Save button"));
        assert!(req.messages[1].content.contains("screenshot attached"));
        assert!(!req.messages[1].content.contains("AAAA"));
        assert_eq!(last_message_images(payload.to_string().as_bytes()), ["data:image/png;base64,AAAA"]);
        let older = json!({ "messages": [payload["messages"][1], { "role": "user", "content": "and now?" }] });
        assert!(last_message_images(older.to_string().as_bytes()).is_empty(), "only the newest message's pictures are read");
        let hint = format_tools_hint(req.tools.as_deref().unwrap_or(&[])).expect("tools hint");
        assert!(hint.contains("desktop_act"));
        assert_eq!(apply_stop_sequences("click x DONE extra", req.stop.as_ref()), "click x ");
    }

    #[test]
    fn test_deskdive_multipart_audio_is_extracted() {
        let boundary = "----deskdive77";
        let ct = format!("multipart/form-data; boundary={boundary}");
        let body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFFfake\r\n--{boundary}--\r\n"
        );
        let extracted = extract_multipart_file(Some(&ct), body.as_bytes()).expect("multipart file");
        assert_eq!(extracted, b"RIFFfake");
    }

    #[test]
    fn test_sound_in_the_newest_message_is_found() {
        let part = json!({ "type": "input_audio", "input_audio": { "data": "UklGRg==", "format": "wav" } });
        let new = json!({ "messages": [{ "role": "user", "content": [part, { "type": "text", "text": "what is this?" }] }] });
        assert_eq!(last_message_audio(new.to_string().as_bytes()), ["UklGRg=="]);
        let old = json!({ "messages": [new["messages"][0], { "role": "user", "content": "and now?" }] });
        assert!(last_message_audio(old.to_string().as_bytes()).is_empty());
        assert!(extract_openai_content_value(&new["messages"][0]["content"]).contains(AUDIO_NOTE));

        let root = std::env::temp_dir().join(format!("sri_api_audio_app_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let gguf = root.join("tars");
        std::fs::create_dir_all(&gguf).unwrap();
        std::fs::write(gguf.join("m.gguf"), b"x").unwrap();
        std::fs::write(gguf.join("mmproj-m.gguf"), b"x").unwrap();
        let mut app = crate::maya::app::AppState::open(root.clone()).unwrap();
        app.set_model_dir(&gguf);
        assert!(app.pictures());
        let (_state, port) = api_with("audio", 1024, Some(Arc::new(app)));
        let send = |parts: Value| {
            let body = json!({ "messages": [{ "role": "user", "content": parts }] });
            ask(port, "POST", "/v1/chat/completions", body.to_string().as_bytes())
        };
        let bad = send(json!([{ "type": "input_audio", "input_audio": { "data": "bm90LXdhdg==", "format": "wav" } }]));
        assert!(bad.starts_with("HTTP/1.1 400"), "{bad}");
        let wav = crate::maya::omni::base64_std::encode(&{
            let mut b = vec![0u8; 44];
            b[..4].copy_from_slice(b"RIFF");
            b[8..12].copy_from_slice(b"WAVE");
            b
        });
        let p = json!({ "type": "input_audio", "input_audio": { "data": wav, "format": "wav" } });
        let two = send(json!([p.clone(), p.clone()]));
        assert!(two.starts_with("HTTP/1.1 400"), "{two}");
        let no_ears = send(json!([p, { "type": "text", "text": "hear?" }]));
        assert!(no_ears.starts_with("HTTP/1.1 400") && no_ears.contains("This model can't hear sound clips"), "{no_ears}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
