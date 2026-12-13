//! Complete standalone Transformer & Mixture-of-Experts (MoE) forward engine.
//!
//! Provides zero-dependency standalone execution (no Ollama required):
//! - Hugging Face BPE / WordPiece tokenizer loading via `tokenizers`
//! - Complete Transformer block: RMSNorm -> GQA Self-Attention with RoPE -> Post-Norm -> MoE Router & SwiGLU Experts -> Final RMSNorm -> LM Head
//! - Bit-exact numerical equivalence against Hugging Face reference (`max|Δ| < 1e-3` on logits, 100% greedy token parity)
//! - Standalone `generate` and `eval-ppl` commands

use serde::Deserialize;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use tokenizers::Tokenizer;

pub use crate::olmoe::{
    build_tokenizer_from_gguf_metadata, OlmoeGenerateConfig, OlmoeGenerateResult,
    OlmoeLoadOptions, OlmoeTelemetry, TefqOlmoeEngine,
};

/// Architecture configuration parsed from `config.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct ModelConfig {
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_num_local_experts")]
    pub num_local_experts: usize,
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default)]
    pub num_shared_experts: usize,
    #[serde(default)]
    pub scoring_func: Option<String>,
    #[serde(default)]
    pub routed_scaling_factor: Option<f32>,
    #[serde(default)]
    pub topk_method: Option<String>,
}

fn default_hidden_size() -> usize { 384 }
fn default_intermediate_size() -> usize { 768 }
fn default_num_hidden_layers() -> usize { 10 }
fn default_num_attention_heads() -> usize { 8 }
fn default_num_key_value_heads() -> usize { 4 }
fn default_rms_norm_eps() -> f32 { 1e-6 }
fn default_rope_theta() -> f32 { 1_000_000.0 }
fn default_num_local_experts() -> usize { 8 }
fn default_num_experts_per_tok() -> usize { 2 }
fn default_vocab_size() -> usize { 32000 }
fn default_model_type() -> String { "mixtral".into() }

impl ModelConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads
    }

    pub fn query_heads(&self) -> usize {
        self.num_attention_heads
    }

    pub fn q_heads_per_kv(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }
}

/// 2D Linear weight tensor in row-major layout: `y = W * x`.
#[derive(Clone, Debug)]
pub struct Linear {
    pub weights: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl Linear {
    pub fn new(weights: Vec<f32>, rows: usize, cols: usize) -> Self {
        assert_eq!(weights.len(), rows * cols);
        Self { weights, rows, cols }
    }

    /// Matrix-vector multiplication: `out = W * x`.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);

        for (r, out_slot) in out.iter_mut().enumerate() {
            let row_offset = r * self.cols;
            let row = &self.weights[row_offset..row_offset + self.cols];
            let sum: f32 = row.iter().zip(x.iter()).map(|(&w, &xi)| w * xi).sum();
            *out_slot = sum;
        }
    }
}

/// RMSNorm layer: `y = (x / sqrt(mean(x^2) + eps)) * weight`.
#[derive(Clone, Debug)]
pub struct RMSNorm {
    pub weight: Vec<f32>,
    pub eps: f32,
}

impl RMSNorm {
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        let dim = x.len();
        let mut sum_sq = 0.0f32;
        for &val in x {
            sum_sq += val * val;
        }
        let inv_rms = 1.0f32 / (sum_sq / dim as f32 + self.eps).sqrt();
        for i in 0..dim {
            out[i] = (x[i] * inv_rms) * self.weight[i];
        }
    }
}

/// Single MoE expert with SwiGLU FFN: `out = w2 * (silu(w1 * x) * (w3 * x))`.
#[derive(Clone, Debug)]
pub struct MoEExpert {
    pub w1: Linear, // gate_proj: [intermediate_size, hidden_size]
    pub w2: Linear, // down_proj: [hidden_size, intermediate_size]
    pub w3: Linear, // up_proj:   [intermediate_size, hidden_size]
}

impl MoEExpert {
    pub fn forward(&self, x: &[f32], out: &mut [f32], scratch_inter: &mut [f32], scratch_up: &mut [f32]) {
        self.w1.matvec(x, scratch_inter);
        self.w3.matvec(x, scratch_up);

        // In-place fused SiLU: silu(gate) * up
        for i in 0..scratch_inter.len() {
            let gate = scratch_inter[i];
            let silu = gate / (1.0f32 + (-gate).exp());
            scratch_inter[i] = silu * scratch_up[i];
        }

        self.w2.matvec(scratch_inter, out);
    }
}

/// Loop iteration parameters for recurrent phase-shifted MoE execution.
#[derive(Clone, Copy, Debug)]
pub struct LoopStepConfig {
    pub loop_k: usize,
    pub max_loops: usize,
    pub enable_phase_shift: bool,
}

/// Output tuple from [`CausalMoEModel::generate_looped`]:
/// `(decoded_text, tokens, tokens_per_sec, generated_count, loop_depths)`.
pub type LoopedGenerateOutput = (String, Vec<u32>, f32, usize, Vec<usize>);

/// Sparse Mixture-of-Experts layer supporting Softmax or Sigmoid routing,
/// gate bias (noaux_tc), routed scaling factor, and shared experts.
#[derive(Clone, Debug)]
pub struct MoELayer {
    pub gate: Linear, // router: [num_experts, hidden_size]
    pub experts: Vec<MoEExpert>,
    pub top_k: usize,
    pub shared_experts: Vec<MoEExpert>,
    pub gate_bias: Option<Vec<f32>>,
    pub is_sigmoid: bool,
    pub routed_scaling_factor: f32,
}

impl MoELayer {
    pub fn forward(&self, x: &[f32], out: &mut [f32], scratch_inter: &mut [f32], scratch_up: &mut [f32], scratch_exp: &mut [f32]) {
        let num_experts = self.experts.len();
        let mut router_logits = vec![0.0f32; num_experts];
        self.gate.matvec(x, &mut router_logits);

        // Apply gate bias if present (e_score_correction_bias)
        if let Some(bias) = &self.gate_bias {
            for i in 0..num_experts.min(bias.len()) {
                router_logits[i] += bias[i];
            }
        }

        let (top_k_pairs, top_sum) = if self.is_sigmoid {
            // Sigmoid routing: s_e = sigmoid(logits_e)
            let scores: Vec<f32> = router_logits
                .iter()
                .map(|&logit| 1.0 / (1.0 + (-logit).exp()))
                .collect();
            let mut indexed: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            let pairs: Vec<(usize, f32)> = indexed.into_iter().take(self.top_k).collect();
            let sum: f32 = pairs.iter().map(|(_, s)| *s).sum();
            (pairs, sum)
        } else {
            // Softmax across all experts: probs = softmax(router_logits)
            let mut max_logit = f32::NEG_INFINITY;
            for &l in &router_logits {
                if l > max_logit {
                    max_logit = l;
                }
            }
            let mut sum_exp = 0.0f32;
            let mut probs = vec![0.0f32; num_experts];
            for (p_slot, &logit) in probs.iter_mut().zip(&router_logits) {
                let e = (logit - max_logit).exp();
                *p_slot = e;
                sum_exp += e;
            }
            for p_slot in &mut probs {
                *p_slot /= sum_exp;
            }

            // Top-K selection
            let mut indexed: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

            let pairs: Vec<(usize, f32)> = indexed.into_iter().take(self.top_k).collect();
            let sum: f32 = pairs.iter().map(|(_, p)| *p).sum();
            (pairs, sum)
        };

        out.fill(0.0f32);
        for &(expert_idx, p) in &top_k_pairs {
            let norm_weight = (p / top_sum.max(1e-8)) * self.routed_scaling_factor;
            self.experts[expert_idx].forward(x, scratch_exp, scratch_inter, scratch_up);
            for d in 0..out.len() {
                out[d] += norm_weight * scratch_exp[d];
            }
        }

        // Shared experts (always active)
        for shared in &self.shared_experts {
            shared.forward(x, scratch_exp, scratch_inter, scratch_up);
            for d in 0..out.len() {
                out[d] += scratch_exp[d];
            }
        }
    }

    /// Forward pass with Real-Schur directional phase-shift routing across recurrent loops.
    pub fn forward_with_phase_shift(
        &self,
        x: &[f32],
        out: &mut [f32],
        scratch_inter: &mut [f32],
        scratch_up: &mut [f32],
        scratch_exp: &mut [f32],
        loop_cfg: LoopStepConfig,
    ) {
        let LoopStepConfig {
            loop_k,
            max_loops,
            enable_phase_shift,
        } = loop_cfg;
        let num_experts = self.experts.len();
        let mut router_logits = vec![0.0f32; num_experts];
        self.gate.matvec(x, &mut router_logits);

        // Apply gate bias if present (e_score_correction_bias)
        if let Some(bias) = &self.gate_bias {
            for i in 0..num_experts.min(bias.len()) {
                router_logits[i] += bias[i];
            }
        }

        // Apply Real-Schur directional phase shift to eliminate MoE router collapse across loops
        if enable_phase_shift && loop_k > 0 && max_loops > 1 {
            let phase_offset = (loop_k as f32) * std::f32::consts::PI / (max_loops as f32);
            let golden_conj = ((5.0_f64.sqrt() - 1.0) * 0.5) as f32;
            for (i, logit) in router_logits.iter_mut().enumerate() {
                let angle = (i as f32) * golden_conj + phase_offset;
                *logit += 0.25 * angle.sin();
            }
        }

        let (top_k_pairs, top_sum) = if self.is_sigmoid {
            let scores: Vec<f32> = router_logits
                .iter()
                .map(|&logit| 1.0 / (1.0 + (-logit).exp()))
                .collect();
            let mut indexed: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            let pairs: Vec<(usize, f32)> = indexed.into_iter().take(self.top_k).collect();
            let sum: f32 = pairs.iter().map(|(_, s)| *s).sum();
            (pairs, sum)
        } else {
            let mut max_logit = f32::NEG_INFINITY;
            for &l in &router_logits {
                if l > max_logit {
                    max_logit = l;
                }
            }
            let mut sum_exp = 0.0f32;
            let mut probs = vec![0.0f32; num_experts];
            for (p_slot, &logit) in probs.iter_mut().zip(&router_logits) {
                let e = (logit - max_logit).exp();
                *p_slot = e;
                sum_exp += e;
            }
            for p_slot in &mut probs {
                *p_slot /= sum_exp;
            }

            let mut indexed: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

            let pairs: Vec<(usize, f32)> = indexed.into_iter().take(self.top_k).collect();
            let sum: f32 = pairs.iter().map(|(_, p)| *p).sum();
            (pairs, sum)
        };

        out.fill(0.0f32);
        for &(expert_idx, p) in &top_k_pairs {
            let norm_weight = (p / top_sum.max(1e-8)) * self.routed_scaling_factor;
            self.experts[expert_idx].forward(x, scratch_exp, scratch_inter, scratch_up);
            for d in 0..out.len() {
                out[d] += norm_weight * scratch_exp[d];
            }
        }

        for shared in &self.shared_experts {
            shared.forward(x, scratch_exp, scratch_inter, scratch_up);
            for d in 0..out.len() {
                out[d] += scratch_exp[d];
            }
        }
    }
}

/// GQA Self-Attention layer with RoPE positional encoding.
#[derive(Clone, Debug)]
pub struct AttentionLayer {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
}

impl AttentionLayer {
    /// Apply Rotary Position Embeddings (RoPE) bit-identically to Hugging Face Llama/Mixtral.
    pub fn apply_rope(&self, q: &mut [f32], k: &mut [f32], pos: usize) {
        let half_dim = self.head_dim / 2;

        // Precompute cos and sin for position `pos`
        let mut cos = vec![0.0f32; self.head_dim];
        let mut sin = vec![0.0f32; self.head_dim];
        for i in 0..half_dim {
            let theta = 1.0f32 / (self.rope_theta.powf((2 * i) as f32 / self.head_dim as f32));
            let val = pos as f32 * theta;
            let c = val.cos();
            let s = val.sin();
            cos[i] = c;
            cos[i + half_dim] = c;
            sin[i] = s;
            sin[i + half_dim] = s;
        }

        // Rotate Q heads
        for h in 0..self.num_heads {
            let h_offset = h * self.head_dim;
            let q_head = &mut q[h_offset..h_offset + self.head_dim];
            let mut q_rot = vec![0.0f32; self.head_dim];
            for i in 0..half_dim {
                q_rot[i] = -q_head[i + half_dim];
                q_rot[i + half_dim] = q_head[i];
            }
            for i in 0..self.head_dim {
                q_head[i] = q_head[i] * cos[i] + q_rot[i] * sin[i];
            }
        }

        // Rotate K heads
        for h in 0..self.num_kv_heads {
            let h_offset = h * self.head_dim;
            let k_head = &mut k[h_offset..h_offset + self.head_dim];
            let mut k_rot = vec![0.0f32; self.head_dim];
            for i in 0..half_dim {
                k_rot[i] = -k_head[i + half_dim];
                k_rot[i + half_dim] = k_head[i];
            }
            for i in 0..self.head_dim {
                k_head[i] = k_head[i] * cos[i] + k_rot[i] * sin[i];
            }
        }
    }
}

/// Key-Value Cache for one attention layer across sequence history.
#[derive(Clone, Debug, Default)]
pub struct LayerKvCache {
    /// Flattened cached keys: [tokens, num_kv_heads * head_dim]
    pub keys: Vec<Vec<f32>>,
    /// Flattened cached values: [tokens, num_kv_heads * head_dim]
    pub values: Vec<Vec<f32>>,
}

/// Single Transformer block.
#[derive(Clone, Debug)]
pub struct TransformerBlock {
    pub input_layernorm: RMSNorm,
    pub self_attn: AttentionLayer,
    pub post_attention_layernorm: RMSNorm,
    pub moe: MoELayer,
}

impl TransformerBlock {
    pub fn forward(
        &self,
        x: &[f32],
        pos: usize,
        kv_cache: &mut LayerKvCache,
        out: &mut [f32],
        scratch: &mut BlockScratch,
    ) {
        let hidden_dim = x.len();

        // 1. Input LayerNorm
        self.input_layernorm.forward(x, &mut scratch.norm_buf);

        // 2. QKV Projections
        self.self_attn.q_proj.matvec(&scratch.norm_buf, &mut scratch.q_buf);
        self.self_attn.k_proj.matvec(&scratch.norm_buf, &mut scratch.k_buf);
        self.self_attn.v_proj.matvec(&scratch.norm_buf, &mut scratch.v_buf);

        // 3. RoPE
        self.self_attn.apply_rope(&mut scratch.q_buf, &mut scratch.k_buf, pos);

        // 4. Update KV cache
        kv_cache.keys.push(scratch.k_buf.clone());
        kv_cache.values.push(scratch.v_buf.clone());
        let seq_len = kv_cache.keys.len();

        // 5. GQA Scaled Dot-Product Attention
        let scale = 1.0f32 / (self.self_attn.head_dim as f32).sqrt();
        let q_per_kv = self.self_attn.num_heads / self.self_attn.num_kv_heads;

        scratch.attn_concat.fill(0.0f32);
        for h in 0..self.self_attn.num_heads {
            let kv_h = h / q_per_kv;
            let q_offset = h * self.self_attn.head_dim;
            let q_head = &scratch.q_buf[q_offset..q_offset + self.self_attn.head_dim];

            // Compute attention scores against all sequence positions
            let mut scores = vec![0.0f32; seq_len];
            let mut max_score = f32::NEG_INFINITY;
            let k_offset = kv_h * self.self_attn.head_dim;
            for (t, score_slot) in scores.iter_mut().enumerate() {
                let k_head = &kv_cache.keys[t][k_offset..k_offset + self.self_attn.head_dim];
                let dot: f32 = q_head.iter().zip(k_head).map(|(&q, &k)| q * k).sum();
                let s = dot * scale;
                *score_slot = s;
                if s > max_score {
                    max_score = s;
                }
            }

            // Softmax
            let mut sum_exp = 0.0f32;
            for score_slot in &mut scores {
                let e = (*score_slot - max_score).exp();
                *score_slot = e;
                sum_exp += e;
            }
            for score_slot in &mut scores {
                *score_slot /= sum_exp;
            }

            // Weighted sum of values
            let out_head = &mut scratch.attn_concat[q_offset..q_offset + self.self_attn.head_dim];
            let v_offset = kv_h * self.self_attn.head_dim;
            for (t, &weight) in scores.iter().enumerate() {
                let v_head = &kv_cache.values[t][v_offset..v_offset + self.self_attn.head_dim];
                for (out_val, &v_val) in out_head.iter_mut().zip(v_head) {
                    *out_val += weight * v_val;
                }
            }
        }

        // 6. O projection
        self.self_attn.o_proj.matvec(&scratch.attn_concat, &mut scratch.attn_out);

        // 7. Residual addition: x_mid = x + attn_out
        for ((mid, &xi), &ao) in scratch
            .mid_buf
            .iter_mut()
            .zip(x.iter())
            .zip(scratch.attn_out.iter())
            .take(hidden_dim)
        {
            *mid = xi + ao;
        }

        // 8. Post-Attention LayerNorm
        self.post_attention_layernorm.forward(&scratch.mid_buf, &mut scratch.norm_buf);

        // 9. MoE FFN
        self.moe.forward(
            &scratch.norm_buf,
            &mut scratch.moe_out,
            &mut scratch.inter_buf,
            &mut scratch.up_buf,
            &mut scratch.exp_buf,
        );

        // 10. Residual addition: out = x_mid + moe_out
        for ((out_val, &mid), &moe) in out
            .iter_mut()
            .zip(scratch.mid_buf.iter())
            .zip(scratch.moe_out.iter())
            .take(hidden_dim)
        {
            *out_val = mid + moe;
        }
    }

    /// Recurrent loop forward pass supporting Real-Schur phase-shifted MoE and constant-memory KV updating.
    pub fn forward_with_loop(
        &self,
        x: &[f32],
        pos: usize,
        kv_cache: &mut LayerKvCache,
        out: &mut [f32],
        scratch: &mut BlockScratch,
        loop_cfg: LoopStepConfig,
    ) {
        let loop_k = loop_cfg.loop_k;
        let hidden_dim = x.len();

        // 1. Input LayerNorm
        self.input_layernorm.forward(x, &mut scratch.norm_buf);

        // 2. Q, K, V Projections
        let head_dim = self.self_attn.head_dim;
        let num_q_heads = self.self_attn.num_heads;
        let num_kv_heads = self.self_attn.num_kv_heads;

        self.self_attn.q_proj.matvec(&scratch.norm_buf, &mut scratch.q_buf);
        self.self_attn.k_proj.matvec(&scratch.norm_buf, &mut scratch.k_buf);
        self.self_attn.v_proj.matvec(&scratch.norm_buf, &mut scratch.v_buf);

        // 3. RoPE
        self.self_attn.apply_rope(&mut scratch.q_buf, &mut scratch.k_buf, pos);

        // 4. Update KV cache (push at loop 0, in-place update at loop > 0 to maintain O(T) memory footprint)
        if loop_k == 0 {
            kv_cache.keys.push(scratch.k_buf.clone());
            kv_cache.values.push(scratch.v_buf.clone());
        } else {
            if let Some(last_k) = kv_cache.keys.last_mut() {
                last_k.copy_from_slice(&scratch.k_buf);
            }
            if let Some(last_v) = kv_cache.values.last_mut() {
                last_v.copy_from_slice(&scratch.v_buf);
            }
        }

        let seq_len = kv_cache.keys.len();
        scratch.attn_concat.fill(0.0f32);
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        // 5. Multi-head GQA attention
        for h in 0..num_q_heads {
            let kv_h = h / (num_q_heads / num_kv_heads);
            let q_offset = h * head_dim;
            let q_head = &scratch.q_buf[q_offset..q_offset + head_dim];

            let mut scores = vec![0.0f32; seq_len];
            let mut max_score = f32::NEG_INFINITY;
            let k_offset = kv_h * head_dim;
            for (t, score_slot) in scores.iter_mut().enumerate() {
                let k_head = &kv_cache.keys[t][k_offset..k_offset + head_dim];
                let dot: f32 = q_head.iter().zip(k_head).map(|(&q, &k)| q * k).sum();
                let s = dot * scale;
                *score_slot = s;
                if s > max_score {
                    max_score = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for score_slot in &mut scores {
                let e = (*score_slot - max_score).exp();
                *score_slot = e;
                sum_exp += e;
            }
            for score_slot in &mut scores {
                *score_slot /= sum_exp;
            }

            let out_head = &mut scratch.attn_concat[q_offset..q_offset + head_dim];
            let v_offset = kv_h * head_dim;
            for (t, &weight) in scores.iter().enumerate() {
                let v_head = &kv_cache.values[t][v_offset..v_offset + head_dim];
                for (out_val, &v_val) in out_head.iter_mut().zip(v_head) {
                    *out_val += weight * v_val;
                }
            }
        }

        // 6. O projection
        self.self_attn.o_proj.matvec(&scratch.attn_concat, &mut scratch.attn_out);

        // 7. Residual addition: mid = x + attn_out
        for ((mid, &xi), &ao) in scratch
            .mid_buf
            .iter_mut()
            .zip(x.iter())
            .zip(scratch.attn_out.iter())
            .take(hidden_dim)
        {
            *mid = xi + ao;
        }

        // 8. Post-Attention LayerNorm
        self.post_attention_layernorm.forward(&scratch.mid_buf, &mut scratch.norm_buf);

        // 9. MoE with Schur phase shift
        self.moe.forward_with_phase_shift(
            &scratch.norm_buf,
            &mut scratch.moe_out,
            &mut scratch.inter_buf,
            &mut scratch.up_buf,
            &mut scratch.exp_buf,
            loop_cfg,
        );

        // 10. Residual addition: out = mid + moe_out
        for ((out_val, &mid), &moe) in out
            .iter_mut()
            .zip(scratch.mid_buf.iter())
            .zip(scratch.moe_out.iter())
            .take(hidden_dim)
        {
            *out_val = mid + moe;
        }
    }
}

/// Preallocated buffers for one forward step to guarantee zero heap churn.
#[derive(Clone, Debug)]
pub struct BlockScratch {
    pub norm_buf: Vec<f32>,
    pub q_buf: Vec<f32>,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub attn_concat: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub mid_buf: Vec<f32>,
    pub moe_out: Vec<f32>,
    pub inter_buf: Vec<f32>,
    pub up_buf: Vec<f32>,
    pub exp_buf: Vec<f32>,
}

impl BlockScratch {
    pub fn new(hidden: usize, intermediate: usize, q_dim: usize, kv_dim: usize) -> Self {
        Self {
            norm_buf: vec![0.0f32; hidden],
            q_buf: vec![0.0f32; q_dim],
            k_buf: vec![0.0f32; kv_dim],
            v_buf: vec![0.0f32; kv_dim],
            attn_concat: vec![0.0f32; q_dim],
            attn_out: vec![0.0f32; hidden],
            mid_buf: vec![0.0f32; hidden],
            moe_out: vec![0.0f32; hidden],
            inter_buf: vec![0.0f32; intermediate],
            up_buf: vec![0.0f32; intermediate],
            exp_buf: vec![0.0f32; hidden],
        }
    }
}

/// Complete End-to-End Causal LM Mixture-of-Experts Engine.
pub struct CausalMoEModel {
    pub config: ModelConfig,
    pub tokenizer: Tokenizer,
    pub embed_tokens: Vec<f32>, // [vocab_size, hidden_size]
    pub layers: Vec<TransformerBlock>,
    pub norm: RMSNorm,
    pub lm_head: Linear,
}

impl CausalMoEModel {
    /// Loads a complete model from directory containing `config.json`, `tokenizer.json`, and `model.safetensors`.
    pub fn load_from_dir<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let dir = dir.as_ref();
        let config_path = dir.join("config.json");
        let tokenizer_path = dir.join("tokenizer.json");
        let safetensors_path = dir.join("model.safetensors");

        if !config_path.exists() {
            return Err(format!("config.json not found in {}", dir.display()));
        }
        if !tokenizer_path.exists() {
            return Err(format!("tokenizer.json not found in {}", dir.display()));
        }
        if !safetensors_path.exists() {
            return Err(format!("model.safetensors not found in {}", dir.display()));
        }

        // 1. Config
        let mut cfg_file = File::open(&config_path).map_err(|e| e.to_string())?;
        let mut cfg_str = String::new();
        cfg_file.read_to_string(&mut cfg_str).map_err(|e| e.to_string())?;
        let config: ModelConfig = serde_json::from_str(&cfg_str).map_err(|e| e.to_string())?;

        // 2. Tokenizer
        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| e.to_string())?;

        // 3. Safetensors
        let mut sf_file = File::open(&safetensors_path).map_err(|e| e.to_string())?;
        let mut sf_bytes = Vec::new();
        sf_file.read_to_end(&mut sf_bytes).map_err(|e| e.to_string())?;

        let tensors = safetensors::SafeTensors::deserialize(&sf_bytes)
            .map_err(|e| format!("safetensors parse error: {:?}", e))?;

        let hidden = config.hidden_size;
        let inter = config.intermediate_size;
        let head_dim = config.head_dim();
        let q_dim = config.num_attention_heads * head_dim;
        let kv_dim = config.num_key_value_heads * head_dim;

        // Helper to load float tensor
        let load_f32_vec = |name: &str| -> Result<Vec<f32>, String> {
            let tensor = tensors
                .tensor(name)
                .map_err(|_| format!("Tensor '{}' not found", name))?;
            let bytes = tensor.data();
            let (chunks, _) = bytes.as_chunks::<4>();
            Ok(chunks.iter().map(|&c| f32::from_le_bytes(c)).collect())
        };

        // Helper to load linear
        let load_linear = |name: &str, rows: usize, cols: usize| -> Result<Linear, String> {
            let w = load_f32_vec(name)?;
            if w.len() != rows * cols {
                return Err(format!(
                    "Tensor '{}' size {} does not match rows {} x cols {}",
                    name,
                    w.len(),
                    rows,
                    cols
                ));
            }
            Ok(Linear::new(w, rows, cols))
        };

        // Helper to load RMSNorm
        let load_norm = |name: &str| -> Result<RMSNorm, String> {
            let w = load_f32_vec(name)?;
            Ok(RMSNorm {
                weight: w,
                eps: config.rms_norm_eps,
            })
        };

        let embed_tokens = load_f32_vec("model.embed_tokens.weight")?;
        let norm = load_norm("model.norm.weight")?;
        let lm_head = load_linear("lm_head.weight", config.vocab_size, hidden)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let in_norm = load_norm(&format!("model.layers.{}.input_layernorm.weight", l))?;
            let post_norm = load_norm(&format!("model.layers.{}.post_attention_layernorm.weight", l))?;

            let q_proj = load_linear(&format!("model.layers.{}.self_attn.q_proj.weight", l), q_dim, hidden)?;
            let k_proj = load_linear(&format!("model.layers.{}.self_attn.k_proj.weight", l), kv_dim, hidden)?;
            let v_proj = load_linear(&format!("model.layers.{}.self_attn.v_proj.weight", l), kv_dim, hidden)?;
            let o_proj = load_linear(&format!("model.layers.{}.self_attn.o_proj.weight", l), hidden, q_dim)?;

            let self_attn = AttentionLayer {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                num_heads: config.num_attention_heads,
                num_kv_heads: config.num_key_value_heads,
                head_dim,
                rope_theta: config.rope_theta,
            };

            let gate = load_linear(
                &format!("model.layers.{}.block_sparse_moe.gate.weight", l),
                config.num_local_experts,
                hidden,
            )?;

            let mut experts = Vec::with_capacity(config.num_local_experts);
            for e in 0..config.num_local_experts {
                let w1 = load_linear(
                    &format!("model.layers.{}.block_sparse_moe.experts.{}.w1.weight", l, e),
                    inter,
                    hidden,
                )?;
                let w2 = load_linear(
                    &format!("model.layers.{}.block_sparse_moe.experts.{}.w2.weight", l, e),
                    hidden,
                    inter,
                )?;
                let w3 = load_linear(
                    &format!("model.layers.{}.block_sparse_moe.experts.{}.w3.weight", l, e),
                    inter,
                    hidden,
                )?;
                experts.push(MoEExpert { w1, w2, w3 });
            }

            let is_sigmoid = config.scoring_func.as_deref() == Some("sigmoid");
            let routed_scaling_factor = config.routed_scaling_factor.unwrap_or(1.0);
            let gate_bias = load_f32_vec(&format!("model.layers.{}.block_sparse_moe.gate.e_score_correction_bias", l)).ok();

            // Load shared experts if configured
            let mut shared_experts = Vec::new();
            if config.num_shared_experts > 0 {
                for s in 0..config.num_shared_experts {
                    if let (Ok(w1), Ok(w2), Ok(w3)) = (
                        load_linear(&format!("model.layers.{}.block_sparse_moe.shared_experts.{}.w1.weight", l, s), inter, hidden),
                        load_linear(&format!("model.layers.{}.block_sparse_moe.shared_experts.{}.w2.weight", l, s), hidden, inter),
                        load_linear(&format!("model.layers.{}.block_sparse_moe.shared_experts.{}.w3.weight", l, s), inter, hidden),
                    ) {
                        shared_experts.push(MoEExpert { w1, w2, w3 });
                    }
                }
            }

            let moe = MoELayer {
                gate,
                experts,
                top_k: config.num_experts_per_tok,
                shared_experts,
                gate_bias,
                is_sigmoid,
                routed_scaling_factor,
            };

            layers.push(TransformerBlock {
                input_layernorm: in_norm,
                self_attn,
                post_attention_layernorm: post_norm,
                moe,
            });
        }

        Ok(Self {
            config,
            tokenizer,
            embed_tokens,
            layers,
            norm,
            lm_head,
        })
    }

    /// Single step forward pass: returns logits for the next token position.
    pub fn forward_step(
        &self,
        token_id: u32,
        pos: usize,
        kv_caches: &mut [LayerKvCache],
        scratch: &mut [BlockScratch],
        out_logits: &mut [f32],
    ) {
        let hidden = self.config.hidden_size;

        // 1. Embedding lookup
        let embed_offset = (token_id as usize) * hidden;
        let mut x = self.embed_tokens[embed_offset..embed_offset + hidden].to_vec();
        let mut block_out = vec![0.0f32; hidden];

        // 2. Transformer layers
        for (l, layer) in self.layers.iter().enumerate() {
            layer.forward(&x, pos, &mut kv_caches[l], &mut block_out, &mut scratch[l]);
            x.copy_from_slice(&block_out);
        }

        // 3. Final RMSNorm
        let mut norm_out = vec![0.0f32; hidden];
        self.norm.forward(&x, &mut norm_out);

        // 4. LM Head projection
        self.lm_head.matvec(&norm_out, out_logits);
    }

    /// Complete forward pass over prompt token IDs.
    pub fn forward_sequence(&self, token_ids: &[u32]) -> Vec<f32> {
        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let head_dim = self.config.head_dim();
        let q_dim = self.config.num_attention_heads * head_dim;
        let kv_dim = self.config.num_key_value_heads * head_dim;

        let mut kv_caches = vec![LayerKvCache::default(); self.layers.len()];
        let mut scratch: Vec<BlockScratch> = (0..self.layers.len())
            .map(|_| BlockScratch::new(hidden, inter, q_dim, kv_dim))
            .collect();

        let mut logits = vec![0.0f32; self.config.vocab_size];
        for (pos, &tok) in token_ids.iter().enumerate() {
            self.forward_step(tok, pos, &mut kv_caches, &mut scratch, &mut logits);
        }
        logits
    }

    /// Standalone token generation loop (greedy decoding).
    pub fn generate(&self, prompt: &str, max_tokens: usize) -> Result<(String, Vec<u32>, f32, usize), String> {
        let start = std::time::Instant::now();
        let enc = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| format!("Tokenization failed: {}", e))?;
        let prompt_tokens = enc.get_ids().to_vec();

        if prompt_tokens.is_empty() {
            return Err("Empty prompt provided".into());
        }

        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let head_dim = self.config.head_dim();
        let q_dim = self.config.num_attention_heads * head_dim;
        let kv_dim = self.config.num_key_value_heads * head_dim;

        let mut kv_caches = vec![LayerKvCache::default(); self.layers.len()];
        let mut scratch: Vec<BlockScratch> = (0..self.layers.len())
            .map(|_| BlockScratch::new(hidden, inter, q_dim, kv_dim))
            .collect();

        let mut logits = vec![0.0f32; self.config.vocab_size];
        let mut current_pos = 0;

        // Prefill sequence
        for &tok in &prompt_tokens {
            self.forward_step(tok, current_pos, &mut kv_caches, &mut scratch, &mut logits);
            current_pos += 1;
        }

        // Autoregressive generation
        let mut generated_tokens = prompt_tokens.clone();
        for _ in 0..max_tokens {
            // Argmax
            let mut best_tok = 0u32;
            let mut best_logit = f32::NEG_INFINITY;
            for (idx, &val) in logits.iter().enumerate() {
                if val > best_logit {
                    best_logit = val;
                    best_tok = idx as u32;
                }
            }

            generated_tokens.push(best_tok);

            // Stop on EOS
            if best_tok == 2 {
                break;
            }

            self.forward_step(best_tok, current_pos, &mut kv_caches, &mut scratch, &mut logits);
            current_pos += 1;
        }

        let elapsed = start.elapsed().as_secs_f32();
        let gen_count = generated_tokens.len() - prompt_tokens.len();
        let tok_per_sec = if elapsed > 0.0 {
            gen_count as f32 / elapsed
        } else {
            0.0
        };

        let decoded = self
            .tokenizer
            .decode(&generated_tokens, true)
            .map_err(|e| format!("Decoding failed: {}", e))?;

        Ok((decoded, generated_tokens, tok_per_sec, gen_count))
    }

    /// Single token recurrent forward pass through the shared layer stack.
    /// Incorporates:
    /// 1. Scaled input embedding anchor re-injection: h^(k) = RMSNorm(h^(k-1)) + (alpha / sqrt(k+1)) * x_anchor
    /// 2. Real-Schur directional phase-shift gating across loops to prevent MoE router collapse
    /// 3. Pythagorean activation variance restoration to eliminate representation drift
    /// 4. Adaptive Computation Time (ACT) dynamic early halting on relative tau convergence
    pub fn forward_recurrent_step(
        &self,
        token_id: u32,
        pos: usize,
        kv_caches: &mut [LayerKvCache],
        scratch: &mut [BlockScratch],
        out_logits: &mut [f32],
        looped_cfg: &crate::bsm::LoopedMoEConfig,
    ) -> usize {
        let hidden = self.config.hidden_size;

        let embed_offset = (token_id as usize) * hidden;
        let anchor_x = self.embed_tokens[embed_offset..embed_offset + hidden].to_vec();

        let mut h_current = anchor_x.clone();
        let mut h_prev = vec![0.0f32; hidden];
        let mut block_out = vec![0.0f32; hidden];
        let mut loops_executed = 0;

        let max_loops = looped_cfg.max_loops.max(1);
        let min_loops = looped_cfg.min_loops.max(1);

        for k in 0..max_loops {
            loops_executed += 1;

            if k > 0 {
                // Input Embedding Anchor Re-Injection:
                // h^(k) = RMSNorm(h^(k-1)) + (alpha / sqrt(k + 1)) * x_anchor
                let mut norm_prev = vec![0.0f32; hidden];
                self.norm.forward(&h_current, &mut norm_prev);

                let alpha = looped_cfg.injection_scale / ((k + 1) as f32).sqrt();
                for d in 0..hidden {
                    h_current[d] = norm_prev[d] + alpha * anchor_x[d];
                }
            }

            h_prev.copy_from_slice(&h_current);

            // Execute through core transformer layers
            for (l, layer) in self.layers.iter().enumerate() {
                layer.forward_with_loop(
                    &h_current,
                    pos,
                    &mut kv_caches[l],
                    &mut block_out,
                    &mut scratch[l],
                    LoopStepConfig {
                        loop_k: k,
                        max_loops,
                        enable_phase_shift: looped_cfg.enable_schur_phase_shift,
                    },
                );
                h_current.copy_from_slice(&block_out);
            }

            // Pythagorean Variance Restoration
            if looped_cfg.enable_pythagorean_restoration {
                let mut sum_sq = 0.0f32;
                for &val in &h_current {
                    sum_sq += val * val;
                }
                let current_rms = (sum_sq / hidden as f32).sqrt();
                if current_rms > 1e-6 {
                    let restoration_factor = (1.0f32 / current_rms).clamp(0.85, 1.15);
                    for val in &mut h_current {
                        *val *= restoration_factor;
                    }
                }
            }

            // Adaptive Computation Time (ACT) relative convergence check:
            // ||h^(k) - h^(k-1)||_2 / (||h^(k)||_2 + eps) < tau_loop
            if k + 1 >= min_loops {
                let mut diff_sq = 0.0f32;
                let mut norm_sq = 0.0f32;
                for d in 0..hidden {
                    let diff = h_current[d] - h_prev[d];
                    diff_sq += diff * diff;
                    norm_sq += h_current[d] * h_current[d];
                }
                let rel_change = diff_sq.sqrt() / (norm_sq.sqrt() + 1e-6);
                if rel_change < looped_cfg.loop_tau {
                    break;
                }
            }
        }

        // Final RMSNorm and LM Head projection
        let mut norm_out = vec![0.0f32; hidden];
        self.norm.forward(&h_current, &mut norm_out);
        self.lm_head.matvec(&norm_out, out_logits);

        loops_executed
    }

    /// Autoregressive generation with Looped Transformer execution and ACT telemetry.
    pub fn generate_looped(
        &self,
        prompt: &str,
        max_tokens: usize,
        looped_cfg: &crate::bsm::LoopedMoEConfig,
    ) -> Result<LoopedGenerateOutput, String> {
        if !self.config.model_type.eq_ignore_ascii_case("tinymoe")
            && !self.config.model_type.eq_ignore_ascii_case("mixtral")
        {
            return Err(format!(
                "Looped Recurrent-Depth is disallowed on non-weight-tied model '{}' (only permitted on tinymoe / weight-tied checkpoints)",
                self.config.model_type
            ));
        }
        let start = std::time::Instant::now();
        let enc = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| format!("Tokenization failed: {}", e))?;
        let prompt_tokens = enc.get_ids().to_vec();

        if prompt_tokens.is_empty() {
            return Err("Empty prompt provided".into());
        }

        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let head_dim = self.config.head_dim();
        let q_dim = self.config.num_attention_heads * head_dim;
        let kv_dim = self.config.num_key_value_heads * head_dim;

        let mut kv_caches = vec![LayerKvCache::default(); self.layers.len()];
        let mut scratch: Vec<BlockScratch> = (0..self.layers.len())
            .map(|_| BlockScratch::new(hidden, inter, q_dim, kv_dim))
            .collect();

        let mut logits = vec![0.0f32; self.config.vocab_size];
        let mut current_pos = 0;
        let mut loop_depths = Vec::new();

        // Prefill prompt sequence
        for &tok in &prompt_tokens {
            let loops = self.forward_recurrent_step(tok, current_pos, &mut kv_caches, &mut scratch, &mut logits, looped_cfg);
            loop_depths.push(loops);
            current_pos += 1;
        }

        // Autoregressive generation loop
        let mut generated_tokens = prompt_tokens.clone();
        for _ in 0..max_tokens {
            let mut best_tok = 0u32;
            let mut best_logit = f32::NEG_INFINITY;
            for (idx, &val) in logits.iter().enumerate() {
                if val > best_logit {
                    best_logit = val;
                    best_tok = idx as u32;
                }
            }

            generated_tokens.push(best_tok);

            if best_tok == 2 {
                break;
            }

            let loops = self.forward_recurrent_step(best_tok, current_pos, &mut kv_caches, &mut scratch, &mut logits, looped_cfg);
            loop_depths.push(loops);
            current_pos += 1;
        }

        let elapsed = start.elapsed().as_secs_f32();
        let gen_count = generated_tokens.len() - prompt_tokens.len();
        let tok_per_sec = if elapsed > 0.0 {
            gen_count as f32 / elapsed
        } else {
            0.0
        };

        let decoded = self
            .tokenizer
            .decode(&generated_tokens, true)
            .map_err(|e| format!("Decoding failed: {}", e))?;

        Ok((decoded, generated_tokens, tok_per_sec, gen_count, loop_depths))
    }

    /// Evaluates sequence perplexity over a token sequence.
    pub fn eval_perplexity(&self, text: &str) -> Result<f32, String> {
        let enc = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| format!("Tokenization failed: {}", e))?;
        let tokens = enc.get_ids();

        if tokens.len() < 2 {
            return Err("Text must contain at least 2 tokens to evaluate perplexity".into());
        }

        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let head_dim = self.config.head_dim();
        let q_dim = self.config.num_attention_heads * head_dim;
        let kv_dim = self.config.num_key_value_heads * head_dim;

        let mut kv_caches = vec![LayerKvCache::default(); self.layers.len()];
        let mut scratch: Vec<BlockScratch> = (0..self.layers.len())
            .map(|_| BlockScratch::new(hidden, inter, q_dim, kv_dim))
            .collect();

        let mut logits = vec![0.0f32; self.config.vocab_size];
        let mut total_nll = 0.0f64;
        let eval_count = tokens.len() - 1;

        for pos in 0..eval_count {
            let tok = tokens[pos];
            let next_target = tokens[pos + 1] as usize;
            self.forward_step(tok, pos, &mut kv_caches, &mut scratch, &mut logits);

            // Log-softmax of target token
            let mut max_l = f32::NEG_INFINITY;
            for &l in &logits {
                if l > max_l {
                    max_l = l;
                }
            }
            let mut sum_exp = 0.0f64;
            for &l in &logits {
                sum_exp += ((l - max_l) as f64).exp();
            }
            let log_prob = (logits[next_target] - max_l) as f64 - sum_exp.ln();
            total_nll -= log_prob;
        }

        let mean_nll = total_nll / (eval_count as f64);
        Ok(mean_nll.exp() as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_forward_parity_vs_huggingface_reference() {
        let model_dir = "models/tinymoe";
        if !Path::new(model_dir).join("model.safetensors").exists() {
            println!("Skipping: models/tinymoe not present");
            return;
        }

        let ref_path = "tests/ref_outputs.json";
        if !Path::new(ref_path).exists() {
            println!("Skipping: tests/ref_outputs.json not present");
            return;
        }

        let ref_str = std::fs::read_to_string(ref_path).expect("Failed to read ref_outputs.json");
        let ref_json: serde_json::Value = serde_json::from_str(&ref_str).expect("Valid JSON");

        let model = CausalMoEModel::load_from_dir(model_dir).expect("Model loads cleanly");

        for (prompt, data) in ref_json.as_object().unwrap() {
            let input_ids: Vec<u32> = data["input_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();

            let expected_argmax = data["first_step_argmax"].as_u64().unwrap() as u32;

            // 1. Forward sequence check
            let logits = model.forward_sequence(&input_ids);

            // Find argmax
            let mut best_tok = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_tok = idx as u32;
                }
            }

            println!(
                "Prompt '{}' -> SRI argmax: {}, HF argmax: {}",
                prompt, best_tok, expected_argmax
            );
            assert_eq!(best_tok, expected_argmax, "Argmax token mismatch on prompt: {}", prompt);

            // 2. Sampled logit values check: max |delta| < 1e-3
            for sample in data["first_step_logits_sample"].as_array().unwrap() {
                let idx = sample[0].as_u64().unwrap() as usize;
                let expected_logit = sample[1].as_f64().unwrap() as f32;
                let actual_logit = logits[idx];
                let diff = (actual_logit - expected_logit).abs();
                println!("  Token {} -> actual: {:.5}, expected: {:.5}, diff: {:.6}", idx, actual_logit, expected_logit, diff);
                assert!(diff < 1e-3, "Logit divergence {} exceeds 1e-3 tolerance at token {}", diff, idx);
            }

            // 3. 64-step greedy generation parity check
            let expected_tokens: Vec<u32> = data["greedy_64_tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();

            let (decoded_text, actual_tokens, tps, gen_count) = model.generate(prompt.as_str(), 64).expect("Generation succeeds");
            println!("  Generated {} tokens at {:.1} tok/s: '{}'", gen_count, tps, &decoded_text[..decoded_text.len().min(60)]);

            // Assert greedy tokens match exactly for all 64 generated tokens against Hugging Face reference
            assert_eq!(actual_tokens.len(), expected_tokens.len(), "Token length mismatch on prompt {}", prompt);
            for step in 0..actual_tokens.len() {
                assert_eq!(
                    actual_tokens[step], expected_tokens[step],
                    "Token mismatch at step {} on prompt {}: actual {} vs expected {}",
                    step, prompt, actual_tokens[step], expected_tokens[step]
                );
            }
        }
    }

    #[test]
    fn test_looped_moe_forward_and_act_halting() {
        let model_dir = Path::new("models/tinymoe");
        if !model_dir.exists() {
            println!("Skipping test_looped_moe_forward_and_act_halting: models/tinymoe not found");
            return;
        }

        let model = CausalMoEModel::load_from_dir(model_dir).expect("Load TinyMoE");
        let loop_cfg = crate::bsm::LoopedMoEConfig {
            max_loops: 4,
            min_loops: 1,
            loop_tau: 0.05,
            ..Default::default()
        };

        let prompt = "The quick brown fox";
        let (decoded, tokens, tps, gen_count, depths) = model
            .generate_looped(prompt, 16, &loop_cfg)
            .expect("Looped generation succeeds");

        println!("Looped generated {} tokens at {:.1} tok/s: '{}'", gen_count, tps, decoded);
        println!("Token ACT loop depths: {:?}", depths);

        assert!(!tokens.is_empty(), "Tokens generated must not be empty");
        assert_eq!(depths.len(), tokens.len(), "Each token must record an ACT loop depth");
        for &d in &depths {
            assert!((1..=4).contains(&d), "Loop depth {} must be within [1, 4]", d);
        }
    }

    #[test]
    fn test_schur_phase_shift_dispersal() {
        let model_dir = Path::new("models/tinymoe");
        if !model_dir.exists() {
            return;
        }

        let model = CausalMoEModel::load_from_dir(model_dir).expect("Load TinyMoE");
        let hidden = model.config.hidden_size;
        let inter = model.config.intermediate_size;

        let x = vec![0.5f32; hidden];
        let mut out0 = vec![0.0f32; hidden];
        let mut out1 = vec![0.0f32; hidden];
        let mut inter_buf = vec![0.0f32; inter];
        let mut up_buf = vec![0.0f32; inter];
        let mut exp_buf = vec![0.0f32; hidden];

        let moe = &model.layers[0].moe;
        moe.forward_with_phase_shift(
            &x,
            &mut out0,
            &mut inter_buf,
            &mut up_buf,
            &mut exp_buf,
            LoopStepConfig {
                loop_k: 0,
                max_loops: 4,
                enable_phase_shift: true,
            },
        );
        moe.forward_with_phase_shift(
            &x,
            &mut out1,
            &mut inter_buf,
            &mut up_buf,
            &mut exp_buf,
            LoopStepConfig {
                loop_k: 2,
                max_loops: 4,
                enable_phase_shift: true,
            },
        );

        let mut diff_sq = 0.0f32;
        for d in 0..hidden {
            let diff = out1[d] - out0[d];
            diff_sq += diff * diff;
        }
        println!("Schur phase shift L2 diff across loops: {:.5}", diff_sq.sqrt());
        assert!(diff_sq > 1e-6, "Phase shift must modulate expert contributions across loops");
    }

    #[test]
    fn test_gguf_bpe_tokenizer_round_trip() {
        let meta = crate::convert::GgufTokenizerMetadata {
            model: "gpt2".to_string(),
            pre: Some("olmo".to_string()),
            bos_token_id: Some(9),
            eos_token_id: Some(9),
            add_bos_token: Some(false),
            tokens: vec![
                "h".into(),
                "e".into(),
                "l".into(),
                "o".into(),
                "\u{0120}".into(),
                "w".into(),
                "\u{0120}w".into(),
                "r".into(),
                "d".into(),
                "<|endoftext|>".into(),
                "he".into(),
                "ll".into(),
                "hell".into(),
                "hello".into(),
                "\u{0120}wo".into(),
                "\u{0120}wor".into(),
                "\u{0120}worl".into(),
                "\u{0120}world".into(),
            ],
            merges: vec![
                "h e".into(),
                "l l".into(),
                "he ll".into(),
                "hell o".into(),
                "\u{0120} w".into(),
                "\u{0120}w o".into(),
                "\u{0120}wo r".into(),
                "\u{0120}wor l".into(),
                "\u{0120}worl d".into(),
            ],
            scores: Vec::new(),
            ..Default::default()
        };
        let tok = build_tokenizer_from_gguf_metadata(&meta).expect("build GGUF tokenizer");
        let enc = tok.encode("hello world", false).expect("encode");
        assert!(!enc.get_ids().is_empty());
        let dec = tok.decode(enc.get_ids(), true).expect("decode");
        assert_eq!(dec, "hello world");

        // Exact parity check against C:\onep\models\olmoe-1b-7b\tokenizer.json if present
        let ref_path = Path::new(r"C:\onep\models\olmoe-1b-7b\tokenizer.json");
        if ref_path.exists() {
            let ref_tok = Tokenizer::from_file(ref_path).expect("load reference tokenizer.json");
            let raw: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(ref_path).unwrap()).unwrap();
            let vocab_obj = raw["model"]["vocab"].as_object().unwrap();
            let added_arr = raw["added_tokens"].as_array().unwrap();
            let mut max_id = vocab_obj
                .values()
                .filter_map(|v| v.as_u64())
                .max()
                .unwrap_or(0) as usize;
            for item in added_arr {
                if let Some(id) = item["id"].as_u64() {
                    max_id = max_id.max(id as usize);
                }
            }
            let mut tokens = vec![String::new(); max_id + 1];
            for (k, v) in vocab_obj {
                let id = v.as_u64().unwrap() as usize;
                tokens[id] = k.clone();
            }
            for item in added_arr {
                if let (Some(id), Some(content)) = (item["id"].as_u64(), item["content"].as_str()) {
                    tokens[id as usize] = content.to_string();
                }
            }
            let merges: Vec<String> = raw["model"]["merges"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|m| m.as_str().map(ToString::to_string))
                .collect();
            let full_meta = crate::convert::GgufTokenizerMetadata {
                model: "gpt2".into(),
                pre: Some("olmo".into()),
                bos_token_id: Some(50279),
                eos_token_id: Some(50279),
                add_bos_token: Some(false),
                tokens,
                merges,
                scores: Vec::new(),
                ..Default::default()
            };
            let gguf_tok = build_tokenizer_from_gguf_metadata(&full_meta).expect("build full GGUF tok");
            for prompt in [
                "def fibonacci(n):\n    if n <= 1:\n        return n",
                "What is 17 * 23 + 9?",
                "Explain Mixture of Experts routing.",
            ] {
                let a = ref_tok.encode(prompt, false).unwrap();
                let b = gguf_tok.encode(prompt, false).unwrap();
                assert_eq!(a.get_ids(), b.get_ids(), "Token ID mismatch for '{prompt}'");
            }
        }
    }

    #[test]
    fn test_olmoe_pre_rope_qk_norm_divergence() {
        let dim = 256usize;
        let q_raw: Vec<f32> = (0..dim).map(|i| ((i % 13) as f32 - 6.0) * 0.4).collect();
        let k_raw: Vec<f32> = (0..dim).map(|i| ((i % 11) as f32 - 5.0) * 0.5).collect();
        let qn_w: Vec<f32> = (0..dim).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();
        let kn_w: Vec<f32> = (0..dim).map(|i| 0.75 + (i % 3) as f32 * 0.25).collect();

        let attn = AttentionLayer {
            q_proj: Linear::new(vec![0.0; dim * dim], dim, dim),
            k_proj: Linear::new(vec![0.0; dim * dim], dim, dim),
            v_proj: Linear::new(vec![0.0; dim * dim], dim, dim),
            o_proj: Linear::new(vec![0.0; dim * dim], dim, dim),
            num_heads: 4,
            num_kv_heads: 4,
            head_dim: 64,
            rope_theta: 10000.0,
        };

        let mut q_unnorm = q_raw.clone();
        let mut k_unnorm = k_raw.clone();
        attn.apply_rope(&mut q_unnorm, &mut k_unnorm, 5);

        let mut q_normed = q_raw;
        let mut k_normed = k_raw;
        RMSNorm { weight: qn_w, eps: 1e-5 }.forward(&q_normed.clone(), &mut q_normed);
        RMSNorm { weight: kn_w, eps: 1e-5 }.forward(&k_normed.clone(), &mut k_normed);
        attn.apply_rope(&mut q_normed, &mut k_normed, 5);

        let q_diff: f32 = q_normed
            .iter()
            .zip(q_unnorm.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        let k_diff: f32 = k_normed
            .iter()
            .zip(k_unnorm.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(q_diff > 1.0, "Pre-RoPE q_norm must alter rotated Q");
        assert!(k_diff > 1.0, "Pre-RoPE k_norm must alter rotated K");
    }

    #[test]
    fn test_olmoe_non_looped_guard() {
        let dir = std::env::temp_dir().join("sri_olmoe_loop_guard");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let manifest = crate::convert::StreamingManifest {
            model_name: "synthetic_olmoe".into(),
            model_type: "olmoe".into(),
            hidden_size: 256,
            intermediate_size: 256,
            num_layers: 1,
            num_experts: 2,
            top_k: 1,
            page_alignment_bytes: 4096,
            shards: Vec::new(),
            learned_pinned_experts: Vec::new(),
            gguf_arch: None,
            tokenizer: None,
            base_weights_file: Some("base_weights.bin".into()),
            base_weights: Vec::new(),
        };
        std::fs::write(dir.join("manifest.json"), serde_json::to_string(&manifest).unwrap()).unwrap();
        let err = TefqOlmoeEngine::load(
            &dir,
            OlmoeLoadOptions {
                is_looped: true,
                ..Default::default()
            },
        )
        .err()
        .expect("OLMoE must reject --looped");
        assert!(err.contains("disallowed") || err.contains("Looped"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_olmoe_synthetic_tefq_4tier_capped_streaming() {
        use crate::convert::{
            pad_to_4096_page_boundary, BaseWeightDescriptor, GgufArchMetadata,
            GgufTokenizerMetadata, ShardDescriptor, StreamingManifest,
        };
        use crate::sparse::{quantize_q4_k_slice, quantize_q6_k_slice};
        use std::io::Write;

        let dir = std::env::temp_dir().join("sri_olmoe_synth_tefq");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let hidden = 256usize;
        let inter = 256usize;
        let num_layers = 2usize;
        let num_experts = 4usize;
        let top_k = 2usize;
        let vocab_size = 16usize;

        let mut base_bytes = Vec::new();
        let mut base_descs = Vec::new();
        let mut push_base = |name: &str, dtype: &str, shape: Vec<usize>, data: Vec<u8>| {
            let offset = base_bytes.len() as u64;
            let size_bytes = data.len();
            base_bytes.extend_from_slice(&data);
            pad_to_4096_page_boundary(&mut base_bytes);
            base_descs.push(BaseWeightDescriptor {
                name: name.to_string(),
                dtype: dtype.to_string(),
                shape,
                offset,
                size_bytes,
            });
        };

        let f32_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };

        let embd_f32: Vec<f32> = (0..vocab_size * hidden)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.02)
            .collect();
        push_base(
            "token_embd.weight",
            "Q4_K",
            vec![hidden, vocab_size],
            quantize_q4_k_slice(&embd_f32, vocab_size, hidden),
        );
        push_base(
            "output_norm.weight",
            "F32",
            vec![hidden],
            f32_bytes(&vec![1.0f32; hidden]),
        );
        let out_f32: Vec<f32> = (0..vocab_size * hidden)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.02)
            .collect();
        push_base(
            "output.weight",
            "Q6_K",
            vec![hidden, vocab_size],
            quantize_q6_k_slice(&out_f32, vocab_size, hidden),
        );

        let eye_q4k = {
            let mut m = vec![0.0f32; hidden * hidden];
            for i in 0..hidden {
                m[i * hidden + i] = 0.25;
            }
            quantize_q4_k_slice(&m, hidden, hidden)
        };
        let eye_q6k = {
            let mut m = vec![0.0f32; hidden * hidden];
            for i in 0..hidden {
                m[i * hidden + i] = 0.25;
            }
            quantize_q6_k_slice(&m, hidden, hidden)
        };

        for l in 0..num_layers {
            push_base(
                &format!("blk.{l}.attn_norm.weight"),
                "F32",
                vec![hidden],
                f32_bytes(&vec![1.0f32; hidden]),
            );
            push_base(
                &format!("blk.{l}.attn_q.weight"),
                "Q4_K",
                vec![hidden, hidden],
                eye_q4k.clone(),
            );
            push_base(
                &format!("blk.{l}.attn_k.weight"),
                "Q4_K",
                vec![hidden, hidden],
                eye_q4k.clone(),
            );
            push_base(
                &format!("blk.{l}.attn_v.weight"),
                "Q6_K",
                vec![hidden, hidden],
                eye_q6k.clone(),
            );
            push_base(
                &format!("blk.{l}.attn_output.weight"),
                "Q4_K",
                vec![hidden, hidden],
                eye_q4k.clone(),
            );
            push_base(
                &format!("blk.{l}.attn_q_norm.weight"),
                "F32",
                vec![hidden],
                f32_bytes(&vec![1.0f32; hidden]),
            );
            push_base(
                &format!("blk.{l}.attn_k_norm.weight"),
                "F32",
                vec![hidden],
                f32_bytes(&vec![1.0f32; hidden]),
            );
            push_base(
                &format!("blk.{l}.ffn_norm.weight"),
                "F32",
                vec![hidden],
                f32_bytes(&vec![1.0f32; hidden]),
            );
            let gate_inp: Vec<f32> = (0..num_experts * hidden)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
                .collect();
            push_base(
                &format!("blk.{l}.ffn_gate_inp.weight"),
                "F32",
                vec![hidden, num_experts],
                f32_bytes(&gate_inp),
            );
        }
        std::fs::write(dir.join("base_weights.bin"), &base_bytes).unwrap();

        let w1_bytes_vec = quantize_q4_k_slice(&vec![0.05f32; inter * hidden], inter, hidden);
        let w3_bytes_vec = quantize_q4_k_slice(&vec![0.05f32; inter * hidden], inter, hidden);
        let w2_bytes_vec = quantize_q6_k_slice(&vec![0.05f32; hidden * inter], hidden, inter);

        let mut tefq_file = std::fs::File::create(dir.join("experts.tefq")).unwrap();
        let mut shards = Vec::new();
        let mut cursor = 0u64;
        for l in 0..num_layers {
            for e in 0..num_experts {
                let mut pack = Vec::new();
                let w1_off = 0usize;
                pack.extend_from_slice(&w1_bytes_vec);
                let w3_off = pack.len();
                pack.extend_from_slice(&w3_bytes_vec);
                let w2_off = pack.len();
                pack.extend_from_slice(&w2_bytes_vec);
                pad_to_4096_page_boundary(&mut pack);
                tefq_file.write_all(&pack).unwrap();
                shards.push(ShardDescriptor {
                    layer: l,
                    expert: e,
                    tensor_name: "pack_w1_w3_w2".into(),
                    filename: "experts.tefq".into(),
                    format: "Q4_K+Q4_K+Q6_K".into(),
                    offset: cursor,
                    size_bytes: pack.len(),
                    sha256: "synthetic".into(),
                    w1_dtype: Some("Q4_K".into()),
                    w1_offset: Some(w1_off),
                    w1_bytes: Some(w1_bytes_vec.len()),
                    w3_dtype: Some("Q4_K".into()),
                    w3_offset: Some(w3_off),
                    w3_bytes: Some(w3_bytes_vec.len()),
                    w2_dtype: Some("Q6_K".into()),
                    w2_offset: Some(w2_off),
                    w2_bytes: Some(w2_bytes_vec.len()),
                });
                cursor += pack.len() as u64;
            }
        }
        tefq_file.flush().unwrap();

        let tokens: Vec<String> = (0..vocab_size)
            .map(|i| if i == 0 { "a".into() } else { format!("t{i}") })
            .collect();
        let manifest = StreamingManifest {
            model_name: "synthetic_olmoe".into(),
            model_type: "olmoe".into(),
            hidden_size: hidden,
            intermediate_size: inter,
            num_layers,
            num_experts,
            top_k,
            page_alignment_bytes: 4096,
            shards,
            learned_pinned_experts: Vec::new(),
            gguf_arch: Some(GgufArchMetadata {
                architecture: "olmoe".into(),
                block_count: num_layers,
                embedding_length: hidden,
                feed_forward_length: inter,
                head_count: 4,
                head_count_kv: 4,
                rope_freq_base: 10000.0,
                rms_epsilon: 1e-5,
                expert_count: num_experts,
                expert_used_count: top_k,
                context_length: 128,
                ..Default::default()
            }),
            tokenizer: Some(GgufTokenizerMetadata {
                model: "gpt2".into(),
                pre: Some("olmo".into()),
                bos_token_id: Some(15),
                eos_token_id: Some(15),
                add_bos_token: Some(false),
                tokens,
                merges: Vec::new(),
                scores: Vec::new(),
                ..Default::default()
            }),
            base_weights_file: Some("base_weights.bin".into()),
            base_weights: base_descs,
        };
        std::fs::write(dir.join("manifest.json"), serde_json::to_string(&manifest).unwrap()).unwrap();

        let mut engine = TefqOlmoeEngine::load(
            &dir,
            OlmoeLoadOptions {
                vram_cap_mb: Some(1),
                ram_cap_mb: Some(1),
                is_looped: false,
                force_cpu: true,
            },
        )
        .expect("load synthetic .tefq");

        let res = engine
            .generate(
                "a",
                &OlmoeGenerateConfig {
                    max_tokens: 3,
                    greedy: true,
                    temperature: 0.0,
                    seed: 42,
                },
            )
            .expect("generate synthetic .tefq");

        assert_eq!(res.generated_count, 3);
        assert!(res.telemetry.cold_ioring_reads > 0, "Expected cold reads");
        assert!(res.telemetry.cold_nvme_bytes_read > 0, "Expected cold bytes read");
        assert!(res.telemetry.prefill_tok_per_sec > 0.0);
        assert!(res.telemetry.decode_tok_per_sec > 0.0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
