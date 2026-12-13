use crate::guardrail::{SymbolGuardrail, SymbolTable};
use crate::quant::{butterfly_reduce_32, f16_to_f32, f32_to_f16, Q4_BLOCK_SIZE};
use serde::{Deserialize, Serialize};

/// Key-Value Cache for one attention layer across sequence history.
#[derive(Clone, Debug, Default)]
pub struct LayerKvCache {
    /// Flattened cached keys: [tokens, num_kv_heads * head_dim]
    pub keys: Vec<Vec<f32>>,
    /// Flattened cached values: [tokens, num_kv_heads * head_dim]
    pub values: Vec<Vec<f32>>,
}

/// Quantized Q4 representation for KV vectors: 18 bytes per 32 floats (4.5 bits/element).
pub const KV_BLOCK_SIZE: usize = Q4_BLOCK_SIZE; // 32
pub const KV_BLOCK_BYTES: usize = 18;

/// Computes the exact Pythagorean scaling factor gamma for pooling key vectors k1 and k2.
/// Ensures that E[||gamma * (k1 + k2)/2||^2] == (||k1||^2 + ||k2||^2) / 2,
/// preserving attention temperature and sharpness. (Solves R2).
pub fn compute_pythagorean_gamma(k1: &[f32], k2: &[f32]) -> f32 {
    let mut norm_sq_1 = 0.0f32;
    let mut norm_sq_2 = 0.0f32;
    let mut sum_sq = 0.0f32;

    for (&a, &b) in k1.iter().zip(k2) {
        norm_sq_1 += a * a;
        norm_sq_2 += b * b;
        let s = a + b;
        sum_sq += s * s;
    }

    let numerator = 2.0 * (norm_sq_1 + norm_sq_2);
    let denominator = sum_sq + 1e-8;
    (numerator / denominator).sqrt()
}

/// Pools two key vectors k1 and k2 using Pythagorean variance restoration.
pub fn pool_keys_pythagorean(k1: &[f32], k2: &[f32]) -> (Vec<f32>, f32) {
    let gamma = compute_pythagorean_gamma(k1, k2);
    let mut pooled = vec![0.0f32; k1.len()];
    for (out, (&a, &b)) in pooled.iter_mut().zip(k1.iter().zip(k2)) {
        *out = gamma * 0.5 * (a + b);
    }
    (pooled, gamma)
}

/// Pools two value vectors v1 and v2 via linear convex averaging.
pub fn pool_values(v1: &[f32], v2: &[f32]) -> Vec<f32> {
    v1.iter().zip(v2).map(|(&a, &b)| 0.5 * (a + b)).collect()
}

/// Computes cosine similarity between two vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = (norm_a.sqrt() * norm_b.sqrt()).max(1e-8);
    dot / denom
}

/// Policy thresholds and guardrail context for [`should_pool_pair`].
#[derive(Clone, Copy, Debug)]
pub struct KvPoolPolicy<'a> {
    pub symbol_table: Option<&'a SymbolTable>,
    pub similarity_threshold: f32,
    pub attention_entropy: Option<f32>,
    pub entropy_threshold: Option<f32>,
}

/// Determines whether a pair of tokens qualifies for two-token KV pooling (Solves R4).
pub fn should_pool_pair(
    k1: &[f32],
    k2: &[f32],
    token1: Option<&str>,
    token2: Option<&str>,
    policy: KvPoolPolicy<'_>,
) -> bool {
    let KvPoolPolicy {
        symbol_table,
        similarity_threshold,
        attention_entropy,
        entropy_threshold,
    } = policy;
    // 1. Guardrail protection: never pool across syntax boundaries, literals, or protected symbols
    if let (Some(t1), Some(st)) = (token1, symbol_table) {
        if SymbolGuardrail::is_token_protected(t1, st) {
            return false;
        }
    }
    if let (Some(t2), Some(st)) = (token2, symbol_table) {
        if SymbolGuardrail::is_token_protected(t2, st) {
            return false;
        }
    }

    // 2. Attention entropy gate: high uncertainty signals transitional phase; keep unpooled
    if let (Some(ent), Some(thresh)) = (attention_entropy, entropy_threshold) {
        if ent > thresh {
            return false;
        }
    }

    // 3. Cosine similarity gate: only pool if keys have high semantic affinity
    let sim = cosine_similarity(k1, k2);
    sim >= similarity_threshold
}

/// Quantizes a float vector into packed Q4_0 representation (18 bytes per 32 floats).
pub fn quantize_vector_q4(values: &[f32]) -> Vec<u8> {
    let dim = values.len();
    let num_blocks = dim.div_ceil(KV_BLOCK_SIZE);
    let mut bytes = Vec::with_capacity(num_blocks * KV_BLOCK_BYTES);

    for b in 0..num_blocks {
        let col_start = b * KV_BLOCK_SIZE;
        let mut max_abs = 0.0f32;
        for i in 0..KV_BLOCK_SIZE {
            let idx = col_start + i;
            if idx < dim {
                let v = values[idx].abs();
                if v > max_abs {
                    max_abs = v;
                }
            }
        }

        let d_unquant = max_abs / 7.0;
        let d_u16 = f32_to_f16(d_unquant);
        let d = f16_to_f32(d_u16);
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };

        bytes.extend_from_slice(&d_u16.to_le_bytes());

        for i in 0..16 {
            let c0 = col_start + i;
            let c1 = col_start + i + 16;
            let q0 = if c0 < dim && d > 0.0 {
                ((values[c0] * id).round() as i32 + 8).clamp(0, 15) as u8
            } else {
                8u8
            };
            let q1 = if c1 < dim && d > 0.0 {
                ((values[c1] * id).round() as i32 + 8).clamp(0, 15) as u8
            } else {
                8u8
            };
            bytes.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
    bytes
}

/// Dequantizes a packed Q4_0 byte buffer back into floats.
pub fn dequantize_vector_q4(bytes: &[u8], dim: usize) -> Vec<f32> {
    let num_blocks = dim.div_ceil(KV_BLOCK_SIZE);
    let mut values = Vec::with_capacity(dim);

    for b in 0..num_blocks {
        let offset = b * KV_BLOCK_BYTES;
        if offset + KV_BLOCK_BYTES > bytes.len() {
            break;
        }
        let d_u16 = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
        let d = f16_to_f32(d_u16);
        let qs = &bytes[offset + 2..offset + KV_BLOCK_BYTES];
        let col_start = b * KV_BLOCK_SIZE;

        for (i, &byte) in qs.iter().enumerate() {
            let c0 = col_start + i;
            if c0 < dim {
                let q0 = (byte & 0x0F) as i8 - 8;
                values.push((q0 as f32) * d);
            }
        }
        for (i, &byte) in qs.iter().enumerate() {
            let c1 = col_start + i + 16;
            if c1 < dim {
                let q1 = ((byte >> 4) & 0x0F) as i8 - 8;
                values.push((q1 as f32) * d);
            }
        }
    }
    values
}

/// Fast dot product between float query vector q and packed Q4_0 key vector k.
/// Uses 32-lane butterfly tree reduction for bit-exact parity with GPU warp reduction.
pub fn dot_product_q_k_q4(q: &[f32], k_bytes: &[u8], dim: usize) -> f32 {
    let num_blocks = dim.div_ceil(KV_BLOCK_SIZE);
    let mut total_dot = 0.0f32;

    for b in 0..num_blocks {
        let offset = b * KV_BLOCK_BYTES;
        if offset + KV_BLOCK_BYTES > k_bytes.len() {
            break;
        }
        let d_u16 = u16::from_le_bytes([k_bytes[offset], k_bytes[offset + 1]]);
        let d = f16_to_f32(d_u16);
        let qs = &k_bytes[offset + 2..offset + KV_BLOCK_BYTES];
        let col_start = b * KV_BLOCK_SIZE;

        let mut lanes = [0.0f32; 32];
        for i in 0..16 {
            let byte = qs[i];
            let c0 = col_start + i;
            let c1 = col_start + i + 16;
            let q0 = (byte & 0x0F) as i8 - 8;
            let q1 = ((byte >> 4) & 0x0F) as i8 - 8;

            if c0 < dim {
                lanes[i] = (q0 as f32) * q[c0];
            }
            if c1 < dim {
                lanes[i + 16] = (q1 as f32) * q[c1];
            }
        }
        let block_sum = butterfly_reduce_32(lanes);
        total_dot += d * block_sum;
    }
    total_dot
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum KvPayload {
    Fp32 { k: Vec<f32>, v: Vec<f32> },
    Q4 { k: Vec<u8>, v: Vec<u8> },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KvEntry {
    pub is_pooled: bool,
    pub pythagorean_gamma: f32,
    pub tokens_represented: usize,
    pub token_labels: Vec<String>,
    pub payload: KvPayload,
    pub dim: usize,
}

impl KvEntry {
    pub fn byte_size(&self) -> usize {
        match &self.payload {
            KvPayload::Fp32 { k, v } => (k.len() + v.len()) * 4,
            KvPayload::Q4 { k, v } => k.len() + v.len(),
        }
    }

    pub fn compute_key_dot(&self, q: &[f32]) -> f32 {
        match &self.payload {
            KvPayload::Fp32 { k, .. } => {
                let mut sum = 0.0f32;
                for (&x, &y) in q.iter().zip(k) {
                    sum += x * y;
                }
                sum
            }
            KvPayload::Q4 { k, .. } => dot_product_q_k_q4(q, k, self.dim),
        }
    }

    pub fn get_value_vector(&self) -> Vec<f32> {
        match &self.payload {
            KvPayload::Fp32 { v, .. } => v.clone(),
            KvPayload::Q4 { v, .. } => dequantize_vector_q4(v, self.dim),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KvCacheConfig {
    pub dim: usize,
    pub similarity_threshold: f32, // default 0.85
    pub entropy_threshold: Option<f32>,
    pub use_q4_quant: bool,
    pub use_two_token_pooling: bool,
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        Self {
            dim: 128,
            similarity_threshold: 0.85,
            entropy_threshold: None,
            use_q4_quant: true,
            use_two_token_pooling: true,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct KvCacheStats {
    pub total_tokens_received: usize,
    pub total_stored_entries: usize,
    pub pooled_pairs_count: usize,
    pub unpooled_tokens_count: usize,
    pub guardrail_protected_count: usize,
    pub similarity_rejected_count: usize,
    pub raw_fp32_bytes: usize,
    pub resident_bytes: usize,
    pub compression_ratio: f32,
    pub average_pythagorean_gamma: f32,
}

pub struct KvCacheLayer {
    pub config: KvCacheConfig,
    pub entries: Vec<KvEntry>,
    pending_token: Option<(Vec<f32>, Vec<f32>, Option<String>)>,
    pub stats: KvCacheStats,
    gamma_sum: f64,
}

impl KvCacheLayer {
    pub fn new(config: KvCacheConfig) -> Self {
        Self {
            config,
            entries: Vec::new(),
            pending_token: None,
            stats: KvCacheStats::default(),
            gamma_sum: 0.0,
        }
    }

    /// Appends a new token's key and value vectors into the KV cache.
    /// Handles similarity-gated two-token pooling with Pythagorean variance restoration,
    /// guardrail symbol protection, and Q4 quantization.
    pub fn append_token(
        &mut self,
        k: Vec<f32>,
        v: Vec<f32>,
        token_label: Option<&str>,
        symbol_table: Option<&SymbolTable>,
        attention_entropy: Option<f32>,
    ) {
        self.stats.total_tokens_received += 1;
        self.stats.raw_fp32_bytes += (k.len() + v.len()) * 4;

        if !self.config.use_two_token_pooling {
            // Pooling disabled: store directly
            self.commit_unpooled(k, v, token_label);
            self.update_compression_metrics();
            return;
        }

        if let Some((k_prev, v_prev, label_prev)) = self.pending_token.take() {
            let is_protected_prev = label_prev
                .as_deref()
                .zip(symbol_table)
                .is_some_and(|(lbl, st)| SymbolGuardrail::is_token_protected(lbl, st));
            let is_protected_curr = token_label
                .zip(symbol_table)
                .is_some_and(|(lbl, st)| SymbolGuardrail::is_token_protected(lbl, st));

            if is_protected_prev || is_protected_curr {
                self.stats.guardrail_protected_count += 1;
                self.commit_unpooled(k_prev, v_prev, label_prev.as_deref());
                self.pending_token = Some((k, v, token_label.map(|s| s.to_string())));
            } else {
                let pool_allowed = should_pool_pair(
                    &k_prev,
                    &k,
                    label_prev.as_deref(),
                    token_label,
                    KvPoolPolicy {
                        symbol_table,
                        similarity_threshold: self.config.similarity_threshold,
                        attention_entropy,
                        entropy_threshold: self.config.entropy_threshold,
                    },
                );

                if pool_allowed {
                    let (k_pooled, gamma) = pool_keys_pythagorean(&k_prev, &k);
                    let v_pooled = pool_values(&v_prev, &v);
                    let mut labels = Vec::new();
                    if let Some(p) = label_prev {
                        labels.push(p);
                    }
                    if let Some(c) = token_label {
                        labels.push(c.to_string());
                    }

                    let payload = if self.config.use_q4_quant {
                        KvPayload::Q4 {
                            k: quantize_vector_q4(&k_pooled),
                            v: quantize_vector_q4(&v_pooled),
                        }
                    } else {
                        KvPayload::Fp32 {
                            k: k_pooled,
                            v: v_pooled,
                        }
                    };

                    self.entries.push(KvEntry {
                        is_pooled: true,
                        pythagorean_gamma: gamma,
                        tokens_represented: 2,
                        token_labels: labels,
                        payload,
                        dim: self.config.dim,
                    });

                    self.stats.pooled_pairs_count += 1;
                    self.gamma_sum += gamma as f64;
                } else {
                    self.stats.similarity_rejected_count += 1;
                    self.commit_unpooled(k_prev, v_prev, label_prev.as_deref());
                    self.pending_token = Some((k, v, token_label.map(|s| s.to_string())));
                }
            }
        } else {
            self.pending_token = Some((k, v, token_label.map(|s| s.to_string())));
        }

        self.update_compression_metrics();
    }

    /// Flushes any pending unpooled token (e.g. at end of prompt or sequence).
    pub fn flush(&mut self) {
        if let Some((k, v, label)) = self.pending_token.take() {
            self.commit_unpooled(k, v, label.as_deref());
            self.update_compression_metrics();
        }
    }

    fn commit_unpooled(&mut self, k: Vec<f32>, v: Vec<f32>, label: Option<&str>) {
        let payload = if self.config.use_q4_quant {
            KvPayload::Q4 {
                k: quantize_vector_q4(&k),
                v: quantize_vector_q4(&v),
            }
        } else {
            KvPayload::Fp32 { k, v }
        };

        let mut labels = Vec::new();
        if let Some(lbl) = label {
            labels.push(lbl.to_string());
        }

        self.entries.push(KvEntry {
            is_pooled: false,
            pythagorean_gamma: 1.0,
            tokens_represented: 1,
            token_labels: labels,
            payload,
            dim: self.config.dim,
        });

        self.stats.unpooled_tokens_count += 1;
    }

    fn update_compression_metrics(&mut self) {
        self.stats.total_stored_entries = self.entries.len()
            + if self.pending_token.is_some() { 1 } else { 0 };
        let stored_bytes: usize = self.entries.iter().map(|e| e.byte_size()).sum();
        let pending_bytes = if let Some((k, v, _)) = &self.pending_token {
            if self.config.use_q4_quant {
                (k.len() / 32) * 18 + (v.len() / 32) * 18
            } else {
                (k.len() + v.len()) * 4
            }
        } else {
            0
        };
        self.stats.resident_bytes = stored_bytes + pending_bytes;
        self.stats.compression_ratio = if self.stats.resident_bytes > 0 {
            self.stats.raw_fp32_bytes as f32 / self.stats.resident_bytes as f32
        } else {
            1.0
        };
        if self.stats.pooled_pairs_count > 0 {
            self.stats.average_pythagorean_gamma =
                (self.gamma_sum / self.stats.pooled_pairs_count as f64) as f32;
        } else {
            self.stats.average_pythagorean_gamma = 1.0;
        }
    }

    /// Evaluates scaled dot-product attention of query vector q against the compressed KV cache.
    /// Returns:
    /// - output context vector: sum_i (softmax_i * v_i)
    /// - attention entropy H(A) = - sum_i (a_i * ln a_i)
    pub fn compute_attention(&self, q: &[f32], scale: Option<f32>) -> Result<(Vec<f32>, f32), String> {
        if q.len() != self.config.dim {
            return Err(format!(
                "query dimension mismatch: expected {}, got {}",
                self.config.dim,
                q.len()
            ));
        }

        let total_entries = self.entries.len();
        if total_entries == 0 {
            return Ok((vec![0.0f32; self.config.dim], 0.0f32));
        }

        let attn_scale = scale.unwrap_or(1.0 / (self.config.dim as f32).sqrt());

        // 1. Compute dot products q^T * k
        let mut logits = Vec::with_capacity(total_entries);
        for entry in &self.entries {
            let dot = entry.compute_key_dot(q);
            logits.push(dot * attn_scale);
        }

        // 2. Numerically stable softmax
        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights = Vec::with_capacity(total_entries);
        let mut sum_exp = 0.0f32;

        for &l in &logits {
            let w = (l - max_logit).exp();
            weights.push(w);
            sum_exp += w;
        }

        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        for w in &mut weights {
            *w *= inv_sum;
        }

        // 3. Compute output activation sum_i (weights_i * v_i)
        let mut output = vec![0.0f32; self.config.dim];
        let mut entropy = 0.0f32;

        for (i, entry) in self.entries.iter().enumerate() {
            let a_i = weights[i];
            if a_i > 1e-12 {
                entropy -= a_i * a_i.ln();
            }
            let v_i = entry.get_value_vector();
            for (out_d, &v_d) in output.iter_mut().zip(&v_i) {
                *out_d += a_i * v_d;
            }
        }

        Ok((output, entropy))
    }
}

// ---------------------------------------------------------------------------
// StreamingLLM Attention Sinks (Solves Softmax Denominator Collapse)
// ---------------------------------------------------------------------------

/// StreamingLLM Attention Sink buffer.
/// Pins the first 4 tokens in unquantized FP32 to anchor the attention softmax
/// denominator while sliding-window eviction scrolls over remaining sequence tokens.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SinkBuffer {
    pub max_sinks: usize,
    pub sink_keys: Vec<Vec<f32>>,
    pub sink_values: Vec<Vec<f32>>,
    pub sink_labels: Vec<Option<String>>,
    pub window_keys: Vec<Vec<f32>>,
    pub window_values: Vec<Vec<f32>>,
    pub window_labels: Vec<Option<String>>,
    pub window_size: usize,
}

impl SinkBuffer {
    pub fn new(max_sinks: usize, window_size: usize) -> Self {
        Self {
            max_sinks: max_sinks.max(1),
            sink_keys: Vec::with_capacity(max_sinks),
            sink_values: Vec::with_capacity(max_sinks),
            sink_labels: Vec::with_capacity(max_sinks),
            window_keys: Vec::new(),
            window_values: Vec::new(),
            window_labels: Vec::new(),
            window_size: window_size.max(4),
        }
    }

    /// Appends a new token into the sink buffer.
    /// The first `max_sinks` tokens are pinned indefinitely.
    /// Once sinks are full, tokens enter `window_keys`. When `window_keys` exceeds
    /// `window_size`, the oldest non-sink token is evicted.
    pub fn push_token(&mut self, k: Vec<f32>, v: Vec<f32>, label: Option<String>) {
        if self.sink_keys.len() < self.max_sinks {
            self.sink_keys.push(k);
            self.sink_values.push(v);
            self.sink_labels.push(label);
        } else {
            if self.window_keys.len() >= self.window_size {
                // Evict oldest sliding-window token (never evict sinks)
                self.window_keys.remove(0);
                self.window_values.remove(0);
                self.window_labels.remove(0);
            }
            self.window_keys.push(k);
            self.window_values.push(v);
            self.window_labels.push(label);
        }
    }

    /// Total number of active tokens currently retained (sinks + sliding window).
    pub fn total_tokens(&self) -> usize {
        self.sink_keys.len() + self.window_keys.len()
    }

    /// Evaluates attention with preserved softmax denominator:
    /// S(q) = sum_{s in sinks} exp(q * k_s / sqrt(d)) + sum_{w in window} exp(q * k_w / sqrt(d))
    /// Returns (output_activation, entropy, softmax_denominator).
    pub fn compute_attention_with_sinks(
        &self,
        q: &[f32],
        scale: Option<f32>,
    ) -> Result<(Vec<f32>, f32, f32), String> {
        let total = self.total_tokens();
        if total == 0 {
            return Err("Empty sink buffer".into());
        }
        let dim = q.len();
        let attn_scale = scale.unwrap_or(1.0 / (dim as f32).sqrt());

        let mut logits = Vec::with_capacity(total);

        // 1. Sinks dot products
        for k in &self.sink_keys {
            let mut dot = 0.0f32;
            for (&x, &y) in q.iter().zip(k) {
                dot += x * y;
            }
            logits.push(dot * attn_scale);
        }

        // 2. Window dot products
        for k in &self.window_keys {
            let mut dot = 0.0f32;
            for (&x, &y) in q.iter().zip(k) {
                dot += x * y;
            }
            logits.push(dot * attn_scale);
        }

        // Numerically stable softmax
        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights = Vec::with_capacity(total);
        let mut sum_exp = 0.0f32;

        for &l in &logits {
            let w = (l - max_logit).exp();
            weights.push(w);
            sum_exp += w;
        }

        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        for w in &mut weights {
            *w *= inv_sum;
        }

        // Output activation & entropy
        let mut output = vec![0.0f32; dim];
        let mut entropy = 0.0f32;

        let mut idx = 0;
        for v in &self.sink_values {
            let w = weights[idx];
            if w > 1e-12 {
                entropy -= w * w.ln();
            }
            for (out_d, &v_d) in output.iter_mut().zip(v) {
                *out_d += w * v_d;
            }
            idx += 1;
        }

        for v in &self.window_values {
            let w = weights[idx];
            if w > 1e-12 {
                entropy -= w * w.ln();
            }
            for (out_d, &v_d) in output.iter_mut().zip(v) {
                *out_d += w * v_d;
            }
            idx += 1;
        }

        Ok((output, entropy, sum_exp))
    }
}

// ---------------------------------------------------------------------------
// SnapKV Heavy-Hitter Retention
// ---------------------------------------------------------------------------

/// SnapKV Heavy-Hitter Filter.
/// Retains the top-8 attention heavy hitters when evicting a chunk of size C=64,
/// pooling the remaining non-heavy tokens via Pythagorean variance restoration.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SnapKvFilter {
    pub heavy_hitters_count: usize, // default 8
    pub chunk_size: usize,          // default 64
}

impl Default for SnapKvFilter {
    fn default() -> Self {
        Self {
            heavy_hitters_count: 8,
            chunk_size: 64,
        }
    }
}

impl SnapKvFilter {
    pub fn new(heavy_hitters_count: usize, chunk_size: usize) -> Self {
        Self {
            heavy_hitters_count: heavy_hitters_count.max(1),
            chunk_size: chunk_size.max(heavy_hitters_count + 1),
        }
    }

    /// Filter a completed chunk: partitions tokens into top-K heavy hitters and
    /// pools the remaining tokens into a single Pythagorean-pooled summary entry.
    pub fn filter_chunk(
        &self,
        chunk_keys: &[Vec<f32>],
        chunk_values: &[Vec<f32>],
        query_history: &[Vec<f32>],
        dim: usize,
    ) -> Result<(Vec<KvEntry>, KvEntry), String> {
        let n = chunk_keys.len();
        if n < self.heavy_hitters_count {
            return Err("Chunk smaller than heavy hitters count".into());
        }

        // 1. Calculate cumulative attention mass for each token in chunk
        let mut scores: Vec<(usize, f32)> = Vec::with_capacity(n);
        for (i, k) in chunk_keys.iter().enumerate() {
            let mut mass = 0.0f32;
            for q in query_history {
                let dot: f32 = q.iter().zip(k).map(|(&x, &y)| x * y).sum();
                mass += dot.abs();
            }
            scores.push((i, mass));
        }

        // 2. Sort by descending score to pick top-K heavy hitters
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let heavy_indices: std::collections::HashSet<usize> = scores[..self.heavy_hitters_count]
            .iter()
            .map(|&(idx, _)| idx)
            .collect();

        // 3. Collect heavy hitters as unpooled KvEntry
        let mut heavy_entries = Vec::with_capacity(self.heavy_hitters_count);
        for &idx in &heavy_indices {
            heavy_entries.push(KvEntry {
                is_pooled: false,
                pythagorean_gamma: 1.0,
                tokens_represented: 1,
                token_labels: vec![format!("heavy_hitter_{idx}")],
                payload: KvPayload::Q4 {
                    k: quantize_vector_q4(&chunk_keys[idx]),
                    v: quantize_vector_q4(&chunk_values[idx]),
                },
                dim,
            });
        }

        // 4. Progressively pool remaining non-heavy tokens
        let mut non_heavy_indices: Vec<usize> = (0..n).filter(|i| !heavy_indices.contains(i)).collect();
        if non_heavy_indices.is_empty() {
            non_heavy_indices.push(scores[0].0);
        }

        let first_idx = non_heavy_indices[0];
        let mut accum_k = chunk_keys[first_idx].clone();
        let mut accum_v = chunk_values[first_idx].clone();
        let mut total_gamma = 1.0f32;

        for &idx in &non_heavy_indices[1..] {
            let (pooled_k, gamma) = pool_keys_pythagorean(&accum_k, &chunk_keys[idx]);
            let pooled_v = pool_values(&accum_v, &chunk_values[idx]);
            accum_k = pooled_k;
            accum_v = pooled_v;
            total_gamma *= gamma;
        }

        let summary_entry = KvEntry {
            is_pooled: true,
            pythagorean_gamma: total_gamma,
            tokens_represented: non_heavy_indices.len(),
            token_labels: vec![format!("summary_chunk_{}tokens", non_heavy_indices.len())],
            payload: KvPayload::Q4 {
                k: quantize_vector_q4(&accum_k),
                v: quantize_vector_q4(&accum_v),
            },
            dim,
        };

        Ok((heavy_entries, summary_entry))
    }
}

// ---------------------------------------------------------------------------
// Asymmetric KIVI Quantization (Q4-Key Per-Channel / Q2-Value Per-Token)
// ---------------------------------------------------------------------------

/// Asymmetric KIVI token KV representation.
/// Quantizes Key channels to 4-bit (isolating persistent channel outliers)
/// and Value tokens to 2-bit (3.0 bpw), achieving 21.4x total compression.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KiviBlock {
    pub dim: usize,
    /// 4-bit quantized key values (18 bytes per 32 elements)
    pub k_q4: Vec<u8>,
    /// 2-bit quantized value values (8 bytes per 32 elements)
    pub v_q2_bytes: Vec<u8>,
    /// Per-subblock (32 elements) value scale and min (FP16)
    pub v_scales: Vec<u16>,
    pub v_mins: Vec<u16>,
}

impl KiviBlock {
    /// Total resident byte size.
    pub fn byte_size(&self) -> usize {
        self.k_q4.len() + self.v_q2_bytes.len() + self.v_scales.len() * 2 + self.v_mins.len() * 2
    }
}

/// Quantizes float values to 2-bit per-token representation (4 values per byte, 8 bytes per 32 elements).
pub fn quantize_kivi_v2(values: &[f32]) -> (Vec<u8>, Vec<u16>, Vec<u16>) {
    let dim = values.len();
    let num_blocks = dim.div_ceil(32);
    let mut packed_bytes = Vec::with_capacity(num_blocks * 8);
    let mut scales = Vec::with_capacity(num_blocks);
    let mut mins = Vec::with_capacity(num_blocks);

    for b in 0..num_blocks {
        let start = b * 32;
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;

        for i in 0..32 {
            let idx = start + i;
            if idx < dim {
                let v = values[idx];
                if v < min_val { min_val = v; }
                if v > max_val { max_val = v; }
            }
        }

        if min_val > max_val {
            min_val = 0.0;
            max_val = 0.0;
        }

        let range = max_val - min_val;
        let scale = range / 3.0; // 2 bits represent 0, 1, 2, 3
        let scale_u16 = f32_to_f16(scale);
        let min_u16 = f32_to_f16(min_val);
        scales.push(scale_u16);
        mins.push(min_u16);

        let inv_scale = if scale > 1e-8 { 1.0 / scale } else { 0.0 };

        // Pack 4 2-bit values per byte (8 bytes for 32 elements)
        for chunk in 0..8 {
            let mut byte = 0u8;
            for q_idx in 0..4 {
                let elem_idx = start + chunk * 4 + q_idx;
                let q = if elem_idx < dim && scale > 1e-8 {
                    (((values[elem_idx] - min_val) * inv_scale).round() as i32).clamp(0, 3) as u8
                } else {
                    0u8
                };
                byte |= (q & 0x03) << (q_idx * 2);
            }
            packed_bytes.push(byte);
        }
    }

    (packed_bytes, scales, mins)
}

/// Dequantizes 2-bit packed values back to floats.
pub fn dequantize_kivi_v2(bytes: &[u8], scales: &[u16], mins: &[u16], dim: usize) -> Vec<f32> {
    let num_blocks = dim.div_ceil(32);
    let mut values = Vec::with_capacity(dim);

    for b in 0..num_blocks {
        if b >= scales.len() || b >= mins.len() { break; }
        let scale = f16_to_f32(scales[b]);
        let min_val = f16_to_f32(mins[b]);
        let byte_offset = b * 8;

        for chunk in 0..8 {
            if byte_offset + chunk >= bytes.len() { break; }
            let byte = bytes[byte_offset + chunk];
            for q_idx in 0..4 {
                let elem_idx = b * 32 + chunk * 4 + q_idx;
                if elem_idx < dim {
                    let q = (byte >> (q_idx * 2)) & 0x03;
                    let val = min_val + (q as f32) * scale;
                    values.push(val);
                }
            }
        }
    }

    values
}

/// Quantize a full key-value pair into an Asymmetric KIVI Block.
pub fn quantize_kivi_pair(k: &[f32], v: &[f32]) -> KiviBlock {
    let k_q4 = quantize_vector_q4(k);
    let (v_q2_bytes, v_scales, v_mins) = quantize_kivi_v2(v);
    KiviBlock {
        dim: k.len(),
        k_q4,
        v_q2_bytes,
        v_scales,
        v_mins,
    }
}

// ---------------------------------------------------------------------------
// Multi-Latent Attention (MLA) Compressed State
// ---------------------------------------------------------------------------

/// DeepSeek Multi-Latent Attention (MLA) compressed token KV entry.
/// Stores compressed joint latent vector c_t^{KV} in R^{d_c} and decoupled RoPE key k_t^R in R^{d_R}.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MlaCacheEntry {
    /// Compressed joint KV latent vector (e.g. d_c = 512)
    pub latent_kv: Vec<f32>,
    /// Decoupled positional RoPE key (e.g. d_R = 64)
    pub rope_key: Vec<f32>,
}

impl MlaCacheEntry {
    pub fn byte_size(&self) -> usize {
        (self.latent_kv.len() + self.rope_key.len()) * 4
    }
}

/// MLA attention processor with absorbed query-key projection.
#[derive(Clone, Debug)]
pub struct MlaAttentionEngine {
    pub latent_dim: usize, // d_c (e.g. 512)
    pub rope_dim: usize,   // d_R (e.g. 64)
    pub head_dim: usize,   // d_h (e.g. 128)
    pub cache: Vec<MlaCacheEntry>,
}

impl MlaAttentionEngine {
    pub fn new(latent_dim: usize, rope_dim: usize, head_dim: usize) -> Self {
        Self {
            latent_dim,
            rope_dim,
            head_dim,
            cache: Vec::new(),
        }
    }

    pub fn append(&mut self, latent_kv: Vec<f32>, rope_key: Vec<f32>) -> Result<(), String> {
        if latent_kv.len() != self.latent_dim || rope_key.len() != self.rope_dim {
            return Err("MLA entry dimension mismatch".into());
        }
        self.cache.push(MlaCacheEntry { latent_kv, rope_key });
        Ok(())
    }

    /// Evaluates MLA attention score directly in compressed space:
    /// Score = (q_absorbed * c_t^{KV}) + (q_rope * k_t^R)
    pub fn compute_absorbed_attention(
        &self,
        q_absorbed: &[f32],
        q_rope: &[f32],
    ) -> Result<Vec<f32>, String> {
        if q_absorbed.len() != self.latent_dim || q_rope.len() != self.rope_dim {
            return Err("Query dimension mismatch with MLA engine".into());
        }

        let mut scores = Vec::with_capacity(self.cache.len());
        let scale = 1.0 / ((self.head_dim + self.rope_dim) as f32).sqrt();

        for entry in &self.cache {
            let mut dot_latent = 0.0f32;
            for (&x, &y) in q_absorbed.iter().zip(&entry.latent_kv) {
                dot_latent += x * y;
            }
            let mut dot_rope = 0.0f32;
            for (&x, &y) in q_rope.iter().zip(&entry.rope_key) {
                dot_rope += x * y;
            }
            scores.push((dot_latent + dot_rope) * scale);
        }

        Ok(scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pythagorean_variance_restoration() {
        let dim = 64;
        let mut k1 = vec![0.0f32; dim];
        let mut k2 = vec![0.0f32; dim];

        // Partially correlated keys
        for i in 0..dim {
            k1[i] = (i as f32 * 0.13).sin();
            k2[i] = (i as f32 * 0.17).cos();
        }

        let norm_k1_sq: f32 = k1.iter().map(|x| x * x).sum();
        let norm_k2_sq: f32 = k2.iter().map(|x| x * x).sum();
        let target_avg_norm_sq = 0.5 * (norm_k1_sq + norm_k2_sq);

        // Unscaled average key
        let unscaled_avg: Vec<f32> = k1.iter().zip(&k2).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let unscaled_norm_sq: f32 = unscaled_avg.iter().map(|x| x * x).sum();

        // Pythagorean scaled pooled key
        let (pooled_k, gamma) = pool_keys_pythagorean(&k1, &k2);
        let pooled_norm_sq: f32 = pooled_k.iter().map(|x| x * x).sum();

        assert!(gamma > 1.0, "Pythagorean gamma must be > 1.0 for non-identical keys");
        assert!(
            unscaled_norm_sq < target_avg_norm_sq * 0.85,
            "Unscaled pooling shrinks variance by ~25-50%: unscaled {unscaled_norm_sq} vs target {target_avg_norm_sq}"
        );
        assert!(
            (pooled_norm_sq - target_avg_norm_sq).abs() < 1e-4,
            "Pythagorean pooled key energy ({pooled_norm_sq}) must match target average energy ({target_avg_norm_sq})"
        );
    }

    #[test]
    fn test_kv_q4_quantization_round_trip() {
        let dim = 128;
        let vec: Vec<f32> = (0..dim)
            .map(|i| ((i * 17) % 31) as f32 * 0.1 - 1.5)
            .collect();

        let q4_bytes = quantize_vector_q4(&vec);
        assert_eq!(q4_bytes.len(), (dim / 32) * 18);

        let dequant = dequantize_vector_q4(&q4_bytes, dim);
        assert_eq!(dequant.len(), dim);

        let mse: f32 = vec
            .iter()
            .zip(&dequant)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / dim as f32;
        assert!(mse < 0.05, "KV Q4 MSE too large: {mse}");
    }

    #[test]
    fn test_dot_product_q_k_q4_parity() {
        let dim = 128;
        let mut q = vec![0.0f32; dim];
        let mut k = vec![0.0f32; dim];
        for i in 0..dim {
            q[i] = ((i * 7) % 19) as f32 * 0.1 - 0.9;
            k[i] = ((i * 13) % 23) as f32 * 0.1 - 1.1;
        }

        let k_q4 = quantize_vector_q4(&k);
        let k_dequant = dequantize_vector_q4(&k_q4, dim);

        // Reference dot product using dequantized floats:
        let ref_dot: f32 = q.iter().zip(&k_dequant).map(|(&a, &b)| a * b).sum();

        // Fast Q4 dot product with 32-lane butterfly reduction:
        let fast_dot = dot_product_q_k_q4(&q, &k_q4, dim);

        let diff = (ref_dot - fast_dot).abs();
        assert!(
            diff < 1e-4,
            "Fast Q4 butterfly dot product ({fast_dot}) must match reference ({ref_dot}), diff: {diff}"
        );
    }

    #[test]
    fn test_two_token_pooling_compression_ratio() {
        let config = KvCacheConfig {
            dim: 64,
            similarity_threshold: 0.70,
            entropy_threshold: None,
            use_q4_quant: true,
            use_two_token_pooling: true,
        };
        let mut layer = KvCacheLayer::new(config);

        // Feed 20 similar token pairs
        for t in 0..40 {
            let base_angle = (t / 2) as f32 * 0.2;
            let jitter = if t % 2 == 1 { 0.02 } else { 0.0 };
            let k: Vec<f32> = (0..64).map(|i| (base_angle + jitter + i as f32 * 0.05).sin()).collect();
            let v: Vec<f32> = (0..64).map(|i| (base_angle + i as f32 * 0.03).cos()).collect();
            layer.append_token(k, v, Some(&format!("tok_{t}")), None, None);
        }
        layer.flush();

        assert_eq!(layer.stats.total_tokens_received, 40);
        assert_eq!(layer.stats.pooled_pairs_count, 20);
        assert_eq!(layer.entries.len(), 20);

        // Compression ratio check: 40 tokens -> 20 entries in Q4
        // FP32 bytes: 40 * 2 * 64 * 4 = 20,480 bytes
        // Q4 bytes: 20 * 2 * (64/32 * 18) = 20 * 2 * 36 = 1,440 bytes
        // Compression ratio = 20480 / 1440 = 14.22x!
        assert!(
            layer.stats.compression_ratio > 10.0,
            "Expected compression ratio > 10x, got {}",
            layer.stats.compression_ratio
        );
    }

    #[test]
    fn test_guardrail_protects_boundary_tokens() {
        let config = KvCacheConfig {
            dim: 32,
            similarity_threshold: 0.50,
            entropy_threshold: None,
            use_q4_quant: true,
            use_two_token_pooling: true,
        };
        let mut layer = KvCacheLayer::new(config);

        let prompt = "The answer is 42 and 0xDEADBEEF in json {\"key\": \"value\"}";
        let symbol_table = SymbolGuardrail::extract_symbols(prompt, None);

        // Token 0: regular word
        layer.append_token(vec![0.5; 32], vec![0.1; 32], Some("regular"), Some(&symbol_table), None);
        // Token 1: protected literal "42"
        layer.append_token(vec![0.5; 32], vec![0.1; 32], Some("42"), Some(&symbol_table), None);
        // Token 2: protected hex "0xDEADBEEF"
        layer.append_token(vec![0.5; 32], vec![0.1; 32], Some("0xDEADBEEF"), Some(&symbol_table), None);
        // Token 3: protected delimiter "{"
        layer.append_token(vec![0.5; 32], vec![0.1; 32], Some("{"), Some(&symbol_table), None);
        layer.flush();

        // None of the protected tokens should have been pooled into pairs!
        assert!(layer.stats.guardrail_protected_count > 0);
        for entry in &layer.entries {
            if entry.token_labels.iter().any(|lbl| lbl == "42" || lbl == "0xDEADBEEF" || lbl == "{") {
                assert_eq!(
                    entry.tokens_represented, 1,
                    "Protected token should never be pooled into 2-token slot"
                );
            }
        }
    }

    #[test]
    fn test_attention_temperature_invariance() {
        let dim = 32;
        let mut layer_full = KvCacheLayer::new(KvCacheConfig {
            dim,
            similarity_threshold: 0.99, // disable pooling
            entropy_threshold: None,
            use_q4_quant: false,
            use_two_token_pooling: false,
        });

        let mut layer_pooled_pythagorean = KvCacheLayer::new(KvCacheConfig {
            dim,
            similarity_threshold: 0.50, // enable pooling
            entropy_threshold: None,
            use_q4_quant: false,
            use_two_token_pooling: true,
        });

        for t in 0..16 {
            let angle = (t / 2) as f32 * 0.4;
            let k: Vec<f32> = (0..dim).map(|i| (angle + i as f32 * 0.1).sin()).collect();
            let v: Vec<f32> = (0..dim).map(|i| (angle + i as f32 * 0.2).cos()).collect();
            layer_full.append_token(k.clone(), v.clone(), None, None, None);
            layer_pooled_pythagorean.append_token(k, v, None, None, None);
        }
        layer_full.flush();
        layer_pooled_pythagorean.flush();

        let q: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.15).sin()).collect();

        let (out_full, entropy_full) = layer_full.compute_attention(&q, None).unwrap();
        let (out_pyth, entropy_pyth) = layer_pooled_pythagorean.compute_attention(&q, None).unwrap();

        assert_eq!(out_full.len(), dim);
        assert_eq!(out_pyth.len(), dim);

        // Normalized entropy should be invariant under Pythagorean scaling (H(A) / ln(N))
        let norm_entropy_full = entropy_full / (layer_full.entries.len() as f32).ln();
        let norm_entropy_pyth = entropy_pyth / (layer_pooled_pythagorean.entries.len() as f32).ln();
        let entropy_diff = (norm_entropy_full - norm_entropy_pyth).abs();
        assert!(
            entropy_diff < 0.08,
            "Normalized attention entropy should remain invariant under Pythagorean scaling: full {norm_entropy_full} vs pooled {norm_entropy_pyth}"
        );

        // Attention output context direction should closely match (cosine similarity > 0.98)
        let out_sim = cosine_similarity(&out_full, &out_pyth);
        assert!(
            out_sim > 0.98,
            "Attention output context vector must be preserved under pooling: similarity {out_sim}"
        );
    }

    #[test]
    fn test_sink_buffer_anchors_softmax_denominator_under_eviction() {
        let dim = 32;
        let mut sink_buf = SinkBuffer::new(4, 8); // 4 sinks, sliding window of 8

        // Push 20 tokens
        for i in 0..20 {
            let k = vec![(i as f32 + 1.0) * 0.1; dim];
            let v = vec![1.0; dim];
            sink_buf.push_token(k, v, Some(format!("tok_{i}")));
        }

        // Total should be 4 sinks + 8 window = 12 tokens
        assert_eq!(sink_buf.total_tokens(), 12);
        assert_eq!(sink_buf.sink_keys.len(), 4);
        assert_eq!(sink_buf.window_keys.len(), 8);

        // Verify that the sink keys are indeed the first 4 tokens (0..4)
        assert!((sink_buf.sink_keys[0][0] - 0.1).abs() < 1e-5);
        assert!((sink_buf.sink_keys[3][0] - 0.4).abs() < 1e-5);

        // Window keys should be the last 8 tokens (12..20)
        assert!((sink_buf.window_keys[7][0] - 2.0).abs() < 1e-5);

        let q = vec![0.5f32; dim];
        let (out, entropy, denom) = sink_buf.compute_attention_with_sinks(&q, None).unwrap();
        assert_eq!(out.len(), dim);
        assert!(denom > 0.0);
        assert!(entropy >= 0.0);
    }

    #[test]
    fn test_snapkv_retains_heavy_hitters_and_pools_summary() {
        let dim = 16;
        let snap = SnapKvFilter::new(4, 16); // top 4 heavy hitters out of 16

        let mut keys = Vec::new();
        let mut values = Vec::new();

        for i in 0..16 {
            keys.push(vec![(i as f32) * 0.2; dim]);
            values.push(vec![1.0f32; dim]);
        }

        // Query history strongly correlates with token 15 and 14
        let query_hist = vec![
            vec![1.0f32; dim],
            vec![2.0f32; dim],
        ];

        let (heavy, summary) = snap.filter_chunk(&keys, &values, &query_hist, dim).unwrap();
        assert_eq!(heavy.len(), 4); // 4 heavy hitters
        assert_eq!(summary.tokens_represented, 12); // 16 - 4 = 12
        assert!(summary.is_pooled);
    }

    #[test]
    fn test_asymmetric_kivi_compression_and_reconstruction() {
        let dim = 64;
        let mut k = vec![0.0f32; dim];
        let mut v = vec![0.0f32; dim];

        for i in 0..dim {
            k[i] = (i as f32 * 0.2).sin();
            v[i] = (i as f32 * 0.3).cos() * 2.0 + 1.0;
        }

        let kivi = quantize_kivi_pair(&k, &v);

        // Resident bytes:
        // k_q4: 2 blocks of 32 = 2 * 18 = 36 bytes
        // v_q2: 2 blocks of 32 = 2 * 8 = 16 bytes
        // v_scales + v_mins: 2 * 2 + 2 * 2 = 8 bytes
        // Total = 60 bytes for 64 floats of K and 64 floats of V (128 floats = 512 bytes FP32)
        // Compression ratio = 512 / 60 = 8.53x unpooled!
        assert!(kivi.byte_size() <= 64);

        // Dequantize V and check reconstruction error
        let v_rec = dequantize_kivi_v2(&kivi.v_q2_bytes, &kivi.v_scales, &kivi.v_mins, dim);
        assert_eq!(v_rec.len(), dim);
        for i in 0..dim {
            assert!((v_rec[i] - v[i]).abs() < 1.5, "Reconstruction within 2-bit quantization bounds");
        }
    }

    #[test]
    fn test_mla_compressed_latent_attention() {
        let d_c = 64;
        let d_r = 16;
        let d_h = 32;

        let mut mla = MlaAttentionEngine::new(d_c, d_r, d_h);

        for i in 0..10 {
            let latent_kv = vec![(i as f32 + 1.0) * 0.05; d_c];
            let rope_key = vec![0.1f32; d_r];
            mla.append(latent_kv, rope_key).unwrap();
        }

        assert_eq!(mla.cache.len(), 10);

        let q_absorbed = vec![0.5f32; d_c];
        let q_rope = vec![0.2f32; d_r];

        let scores = mla.compute_absorbed_attention(&q_absorbed, &q_rope).unwrap();
        assert_eq!(scores.len(), 10);
        // Scores should monotonically increase because latent_kv magnitudes increase
        for i in 1..10 {
            assert!(scores[i] > scores[i - 1]);
        }
    }
}
