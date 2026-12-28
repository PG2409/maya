//! Generalized TEFQ Sparse MoE Inference Engine (`OLMoE`, `Qwen3-30B-A3B`, etc.),
//! Embedded GGUF BPE Tokenizer (`olmo` + `qwen2`/`qwen3`), Pre-RoPE `q_norm`/`k_norm`,
//! and Dual Direct-GPU / Capped 4-Tier `WindowsIoRingStorage` Streaming Runtime.

use crate::convert::{
    resolve_expert_intermediate_size, spec_from_manifest, GgufTokenizerMetadata,
    ShardDescriptor, StreamingManifest,
};
use crate::gpu_runtime::{FusedSwigluArgs, TefqGpuRuntime};
use crate::kv_cache::LayerKvCache;
use crate::quant::{
    dequantize_bf16_slice, dequantize_f16_slice, dequantize_ggml_q8_0_slice,
    dequantize_q4_k_slice, dequantize_q5_k_slice, dequantize_q6_k_slice, f16_to_f32, f32_to_f16,
    matvec_bf16_cpu, matvec_f16_cpu, matvec_ggml_q8_0_cpu, matvec_q4_k_cpu, matvec_q5_k_cpu,
    matvec_q6_k_cpu,
};
use crate::tefq_store::{
    CachedExpert, ColdIoRingReader, ExpertCatalogEntry, ExpertLocation, FourTierExpertStore,
    StoreStats, TierCaps, WeightDtype,
};
use cudarc::driver::CudaSlice;
use serde::{Deserialize, Serialize};
use sri_hal::{ModelSpec, STORAGE_PAGE_ALIGN};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::{AddedToken, Tokenizer};

/// Prompt tokens run together per layer on the GPU (see `prefill_gpu`). Large, because each chunk
/// loads every expert it uses once per layer: 64 meant ~10x more expert loads (README prompt:
/// 50.7k vs 5.4k) and no speedup. Host memory is ~24 KiB per chunk token.
const PREFILL_CHUNK: usize = 1024;
/// Tokens whose attention runs in one go during prefill; bounds the size of `TokenBufs`.
const ATTENTION_BATCH: usize = 256;
/// Experts streamed from RAM wait in this many graphics memory buffers.
const STAGE_SLOTS: usize = 8;
const INITIAL_GPU_KV_TOKENS: usize = 256;
/// Element type the budget reserves for `GpuKvCache`.
const GPU_KV_DTYPE: crate::budget::KvDtype = crate::budget::KvDtype::F16;
/// The chat memory grows as it is needed, taking graphics memory from the experts: at this length
/// Qwen3-30B holds about 3 GB of it in F16.
const MAX_CONTEXT: usize = 32_768;
const ENCODER_BYTES: usize = 3_500 << 20;
/// Start of the error for a prompt that fills the whole context.
pub const PROMPT_TOO_LONG: &str = "Prompt is too long";

/// Build a `tokenizers::Tokenizer` directly from GGUF KV tokenizer metadata.
///
/// Dispatches between the `qwen2`/`qwen3` regex `Split` + `ByteLevel(use_regex=false)`
/// pipeline (with `CONTROL`/`USER_DEFINED` token_types) and the legacy `olmo`
/// `ByteLevel(use_regex=true)` pipeline.
pub fn build_tokenizer_from_gguf_metadata(meta: &GgufTokenizerMetadata) -> Result<Tokenizer, String> {
    if meta.tokens.is_empty() {
        return Err("GGUF tokenizer metadata has empty token vocabulary".into());
    }

    let mut vocab_map = serde_json::Map::with_capacity(meta.tokens.len());
    for (idx, tok) in meta.tokens.iter().enumerate() {
        vocab_map.insert(tok.clone(), serde_json::Value::from(idx as u64));
    }

    let merges_list: Vec<serde_json::Value> = meta
        .merges
        .iter()
        .filter(|m| m.contains(' '))
        .map(|m| serde_json::Value::from(m.as_str()))
        .collect();

    let pre_lower = meta
        .pre
        .as_deref()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let is_qwen_style = matches!(pre_lower.as_str(), "qwen2" | "qwen3" | "qwen2.5")
        || (!meta.token_types.is_empty() && pre_lower != "olmo");

    let (pre_tokenizer_json, decoder_json) = if is_qwen_style {
        (
            serde_json::json!({
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {
                            "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                        },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            }),
            serde_json::json!({
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            }),
        )
    } else {
        (
            serde_json::json!({
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            }),
            serde_json::json!({
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            }),
        )
    };

    let tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": serde_json::Value::Null,
        "padding": serde_json::Value::Null,
        "added_tokens": [],
        "normalizer": { "type": "NFC" },
        "pre_tokenizer": pre_tokenizer_json,
        "post_processor": serde_json::Value::Null,
        "decoder": decoder_json,
        "model": {
            "type": "BPE",
            "dropout": serde_json::Value::Null,
            "unk_token": serde_json::Value::Null,
            "continuing_subword_prefix": serde_json::Value::Null,
            "end_of_word_suffix": serde_json::Value::Null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab_map,
            "merges": merges_list
        }
    });

    let bytes = serde_json::to_vec(&tok_json)
        .map_err(|e| format!("Failed to serialize GGUF tokenizer JSON: {e}"))?;
    let mut tokenizer = Tokenizer::from_bytes(&bytes)
        .map_err(|e| format!("Failed to build GGUF BPE tokenizer: {e}"))?;

    if is_qwen_style {
        let mut seen_special = HashSet::new();
        let mut special_tokens = Vec::new();
        let mut user_defined_tokens = Vec::new();

        for (idx, &tt) in meta.token_types.iter().enumerate() {
            if let Some(tok) = meta.tokens.get(idx) {
                if tok.is_empty() {
                    continue;
                }
                if tt == 3 && seen_special.insert(tok.clone()) {
                    special_tokens.push(AddedToken::from(tok.clone(), true));
                } else if tt == 4 && !seen_special.contains(tok) {
                    user_defined_tokens.push(AddedToken::from(tok.clone(), false));
                }
            }
        }

        for id in [meta.bos_token_id, meta.eos_token_id, meta.padding_token_id]
            .into_iter()
            .flatten()
        {
            if let Some(tok) = meta.tokens.get(id as usize) {
                if !tok.is_empty() && seen_special.insert(tok.clone()) {
                    special_tokens.push(AddedToken::from(tok.clone(), true));
                }
            }
        }

        if !special_tokens.is_empty() {
            tokenizer.add_special_tokens(&special_tokens);
        }
        if !user_defined_tokens.is_empty() {
            tokenizer.add_tokens(&user_defined_tokens);
        }
    } else {
        let mut special_tokens = Vec::new();
        for id in [meta.bos_token_id, meta.eos_token_id].into_iter().flatten() {
            if let Some(tok) = meta.tokens.get(id as usize) {
                special_tokens.push(AddedToken::from(tok.clone(), true));
            }
        }
        if !special_tokens.is_empty() {
            tokenizer.add_special_tokens(&special_tokens);
        }

        // Register multi-space indentation tokens and PII placeholders as non-special added tokens
        // to match OLMoE's HuggingFace `tokenizer.json` `added_tokens` pre-matching behavior.
        let added_normal: Vec<AddedToken> = meta
            .tokens
            .iter()
            .filter(|tok| {
                (tok.len() >= 2 && tok.bytes().all(|b| b == b' '))
                    || (tok.starts_with("|||") && tok.ends_with("|||"))
            })
            .map(|tok| AddedToken::from(tok.clone(), false).normalized(true))
            .collect();
        if !added_normal.is_empty() {
            tokenizer.add_tokens(&added_normal);
        }
    }

    Ok(tokenizer)
}

/// Applies Pre-RoPE QK-norm in-place, supporting both full-vector (`OLMoE`) and
/// per-head (`Qwen3`) RMSNorm weight shapes. Returns `Err` on incompatible shapes.
pub fn apply_pre_rope_qk_norm(
    v: &mut [f32],
    w: &[f32],
    head_dim: usize,
    eps: f32,
) -> Result<(), String> {
    if w.len() == v.len() {
        rms_norm_inplace(v, w, eps);
        Ok(())
    } else if head_dim > 0 && v.len().is_multiple_of(head_dim) && w.len() == head_dim {
        for chunk in v.chunks_exact_mut(head_dim) {
            rms_norm_inplace(chunk, w, eps);
        }
        Ok(())
    } else {
        Err(format!(
            "Pre-RoPE QK-norm weight length {} incompatible with vector length {} and head_dim {}",
            w.len(),
            v.len(),
            head_dim
        ))
    }
}

/// Renormalizes selected `top_k` routing probabilities when `norm_topk_prob` is enabled.
pub fn renormalize_topk_probs(ranked: &mut [(usize, f32)], norm_topk_prob: bool) {
    if !norm_topk_prob || ranked.is_empty() {
        return;
    }
    let sum_topk: f32 = ranked.iter().map(|&(_, p)| p).sum();
    let denom = sum_topk.max(1e-12);
    for (_, p) in ranked.iter_mut() {
        *p /= denom;
    }
}

/// Dequantizes a single embedding row of `hidden_size` elements in any supported `WeightDtype`.
pub fn dequantize_embedding_row(
    bytes: &[u8],
    dtype: WeightDtype,
    hidden_size: usize,
) -> Result<Vec<f32>, String> {
    match dtype {
        WeightDtype::F32 => bytes_to_f32_vec(bytes),
        WeightDtype::F16 => Ok(dequantize_f16_slice(bytes, 1, hidden_size)),
        WeightDtype::BF16 => Ok(dequantize_bf16_slice(bytes, 1, hidden_size)),
        WeightDtype::Q4K => Ok(dequantize_q4_k_slice(bytes, 1, hidden_size)),
        WeightDtype::Q5K => Ok(dequantize_q5_k_slice(bytes, 1, hidden_size)),
        WeightDtype::Q6K => Ok(dequantize_q6_k_slice(bytes, 1, hidden_size)),
        WeightDtype::Q8_0 => Ok(dequantize_ggml_q8_0_slice(bytes, 1, hidden_size)),
    }
}

/// Options controlling `TefqMoeEngine` loading, caps, and execution mode.
#[derive(Clone, Debug, Default)]
pub struct TefqLoadOptions {
    pub vram_cap_mb: Option<usize>,
    pub ram_cap_mb: Option<usize>,
    pub force_cpu: bool,
}

/// Sampling and generation parameters for `TefqMoeEngine`.
#[derive(Clone, Copy, Debug)]
pub struct TefqGenerateConfig {
    pub max_tokens: usize,
    pub greedy: bool,
    pub temperature: f32,
    pub seed: u64,
}

impl Default for TefqGenerateConfig {
    fn default() -> Self {
        Self {
            max_tokens: 64,
            greedy: true,
            temperature: 0.0,
            seed: 42,
        }
    }
}

/// Execution telemetry emitted by `TefqMoeEngine::generate`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TefqTelemetry {
    pub mode: String,
    pub store: StoreStats,
    pub hot_capacity_experts: usize,
    pub warm_capacity_experts: usize,
    pub prefill_tokens: usize,
    /// Speed over the prompt tokens actually read, without the `reused_tokens`.
    pub prefill_tok_per_sec: f64,
    /// Prompt tokens still in graphics memory from the last request.
    #[serde(default)]
    pub reused_tokens: usize,
    pub decode_tokens: usize,
    pub decode_tok_per_sec: f64,
}

/// Result returned by `TefqMoeEngine::generate`.
#[derive(Clone, Debug)]
pub struct TefqGenerateResult {
    pub text: String,
    pub tokens: Vec<u32>,
    pub generated_count: usize,
    pub telemetry: TefqTelemetry,
}

enum MatrixWeight {
    Cpu {
        bytes: Vec<u8>,
        dtype: WeightDtype,
        rows: usize,
        cols: usize,
    },
    GpuBytes {
        slice: CudaSlice<u8>,
        dtype: WeightDtype,
        rows: usize,
        cols: usize,
    },
    GpuF32 {
        slice: CudaSlice<f32>,
        rows: usize,
        cols: usize,
    },
}

impl MatrixWeight {
    fn byte_len(&self) -> usize {
        match self {
            Self::Cpu { bytes, .. } => bytes.len(),
            Self::GpuBytes { slice, .. } => slice.len(),
            Self::GpuF32 { slice, .. } => slice.len() * std::mem::size_of::<f32>(),
        }
    }
}

struct TefqLayerWeights {
    attn_norm_cpu: Vec<f32>,
    attn_norm_gpu: Option<CudaSlice<f32>>,
    attn_q: MatrixWeight,
    attn_k: MatrixWeight,
    attn_v: MatrixWeight,
    attn_output: MatrixWeight,
    attn_q_norm_cpu: Option<Vec<f32>>,
    attn_q_norm_gpu: Option<CudaSlice<f32>>,
    attn_q_norm_per_head: bool,
    attn_k_norm_cpu: Option<Vec<f32>>,
    attn_k_norm_gpu: Option<CudaSlice<f32>>,
    attn_k_norm_per_head: bool,
    ffn_norm_cpu: Vec<f32>,
    ffn_norm_gpu: Option<CudaSlice<f32>>,
    ffn_gate_inp_cpu: Vec<f32>,
    ffn_gate_inp_gpu: Option<CudaSlice<f32>>,
}

/// What a layer computes for up to `cap` tokens lying back to back.
struct TokenBufs {
    d_h: CudaSlice<f32>,
    d_in_hidden: CudaSlice<f32>,
    d_attn_out: CudaSlice<f32>,
    d_q: CudaSlice<f32>,
    d_k: CudaSlice<f32>,
    d_v: CudaSlice<f32>,
    d_o: CudaSlice<f32>,
    d_router_logits: CudaSlice<f32>,
}

impl TokenBufs {
    fn new(rt: &TefqGpuRuntime, d: &ScratchDims, cap: usize) -> Result<Self, String> {
        Ok(Self {
            d_h: rt.alloc_f32(cap * d.hidden_size)?,
            d_in_hidden: rt.alloc_f32(cap * d.hidden_size)?,
            d_attn_out: rt.alloc_f32(cap * d.q_dim)?,
            d_q: rt.alloc_f32(cap * d.q_dim)?,
            d_k: rt.alloc_f32(cap * d.kv_dim)?,
            d_v: rt.alloc_f32(cap * d.kv_dim)?,
            d_o: rt.alloc_f32(cap * d.hidden_size)?,
            d_router_logits: rt.alloc_f32(cap * d.num_experts.max(1))?,
        })
    }
}

/// A prefill chunk's state, kept on the card so tokens never travel to the CPU and back.
struct PrefillBufs {
    many: TokenBufs,
    /// One row per token: residual, FFN input, sum of the experts, router logits.
    hs: CudaSlice<f32>,
    xs: CudaSlice<f32>,
    acc: CudaSlice<f32>,
    routes: CudaSlice<f32>,
    inter: CudaSlice<f32>,
    /// Token rows and weights of every expert, one expert after the other.
    ids: CudaSlice<u32>,
    alphas: CudaSlice<f32>,
}

impl PrefillBufs {
    fn new(rt: &TefqGpuRuntime, d: &ScratchDims, tokens: usize, top_k: usize) -> Result<Self, String> {
        Ok(Self {
            many: TokenBufs::new(rt, d, tokens.min(ATTENTION_BATCH))?,
            hs: rt.alloc_f32(tokens * d.hidden_size)?,
            xs: rt.alloc_f32(tokens * d.hidden_size)?,
            acc: rt.alloc_f32(tokens * d.hidden_size)?,
            routes: rt.alloc_f32(tokens * d.num_experts.max(1))?,
            inter: rt.alloc_f32(tokens * d.intermediate_size)?,
            ids: rt.compute_stream().alloc_zeros(tokens * top_k.max(1)).map_err(|e| e.to_string())?,
            alphas: rt.alloc_f32(tokens * top_k.max(1))?,
        })
    }

    fn bytes(d: &ScratchDims, tokens: usize, top_k: usize) -> usize {
        let wide = 3 * d.hidden_size + 2 * d.q_dim + 2 * d.kv_dim + d.num_experts.max(1);
        4 * (tokens.min(ATTENTION_BATCH) * wide + tokens * (3 * d.hidden_size + d.num_experts.max(1) + 2 * top_k.max(1) + d.intermediate_size))
    }
}

/// Where reading a prompt spends its time (`SRI_PROFILE`). The card works on its own, so its time
/// shows up where the processor waits for it, mostly in `dense`.
#[derive(Default)]
struct PrefillTimes {
    dense_ns: u64,
    stage_ns: u64,
    expert_ns: u64,
    logits_ns: u64,
}

struct TefqGpuScratch {
    one: TokenBufs,
    d_inter: CudaSlice<f32>,
    d_inter_up: CudaSlice<f32>,
    d_exp_out: CudaSlice<f32>,
    d_ffn_accum: CudaSlice<f32>,
    d_logits_vocab: CudaSlice<f32>,
    d_stage_slots: Vec<CudaSlice<u8>>,
}

type StepProfTuple<'a> = (
    &'a mut HashMap<(usize, usize), usize>,
    &'a mut u64,
    &'a mut u64,
    &'a mut u64,
    &'a mut u64,
);

struct ScratchDims {
    hidden_size: usize,
    q_dim: usize,
    kv_dim: usize,
    intermediate_size: usize,
    num_experts: usize,
    vocab_size: usize,
    max_expert_bytes: usize,
}

impl TefqGpuScratch {
    fn new(rt: &TefqGpuRuntime, d: ScratchDims) -> Result<Self, String> {
        let mut d_stage_slots = Vec::with_capacity(STAGE_SLOTS);
        for _ in 0..STAGE_SLOTS {
            d_stage_slots.push(rt.alloc_u8(d.max_expert_bytes.max(1))?);
        }
        Ok(Self {
            one: TokenBufs::new(rt, &d, 1)?,
            d_inter: rt.alloc_f32(d.intermediate_size)?,
            d_inter_up: rt.alloc_f32(d.intermediate_size)?,
            d_exp_out: rt.alloc_f32(d.hidden_size)?,
            d_ffn_accum: rt.alloc_f32(d.hidden_size)?,
            d_logits_vocab: rt.alloc_f32(d.vocab_size)?,
            d_stage_slots,
        })
    }
}

/// The conversation still in graphics memory: `kv` holds exactly `tokens`.
struct KvMemory {
    tokens: Vec<u32>,
    kv: Vec<GpuKvCache>,
}

/// Per-layer GPU KV cache with `[num_kv_heads, stride_tokens, head_dim]` F16 layout
/// matching `attn_decode_gqa_f16`. It grows to what the chat needs, because the experts lose what it takes.
struct GpuKvCache {
    k: CudaSlice<u16>,
    v: CudaSlice<u16>,
    len: usize,
    cap: usize,
    /// Tokens known to be coming (the whole prompt), so a long one is not copied step by step.
    want: usize,
    num_kv_heads: usize,
    head_dim: usize,
    max_context_len: usize,
}

/// Tokens to make room for when `need` must fit and `want` are coming: whole steps, never past the model's limit.
fn kv_cap_for(need: usize, want: usize, max_context_len: usize) -> usize {
    need.max(want).next_multiple_of(INITIAL_GPU_KV_TOKENS).min(max_context_len).max(need)
}

impl GpuKvCache {
    fn new(
        rt: &TefqGpuRuntime,
        num_kv_heads: usize,
        head_dim: usize,
        max_context_len: usize,
    ) -> Result<Self, String> {
        let cap = INITIAL_GPU_KV_TOKENS.min(max_context_len.max(1)).max(1);
        let elems = num_kv_heads * cap * head_dim;
        Ok(Self {
            k: rt.alloc_u16(elems)?,
            v: rt.alloc_u16(elems)?,
            len: 0,
            cap,
            want: 0,
            num_kv_heads,
            head_dim,
            max_context_len: max_context_len.max(1),
        })
    }

    /// The first `n` tokens' keys then values, head by head, as the file keeps them.
    fn read_prefix(&self, rt: &TefqGpuRuntime, n: usize) -> Result<Vec<u16>, String> {
        let mut out = vec![0u16; 2 * self.num_kv_heads * n * self.head_dim];
        let per = n * self.head_dim;
        for (i, part) in out.chunks_mut(per.max(1)).enumerate() {
            let (src, h) = if i < self.num_kv_heads { (&self.k, i) } else { (&self.v, i - self.num_kv_heads) };
            let at = h * self.cap * self.head_dim;
            rt.compute_stream().memcpy_dtoh(&src.slice(at..at + per), part).map_err(|e| e.to_string())?;
        }
        Ok(out)
    }

    /// A cache already holding `n` tokens read from the file.
    fn from_prefix(rt: &TefqGpuRuntime, num_kv_heads: usize, head_dim: usize, max_context_len: usize, n: usize, values: &[u16]) -> Result<Self, String> {
        let mut c = Self::new(rt, num_kv_heads, head_dim, max_context_len)?;
        if n > c.cap {
            c.cap = n;
            c.k = rt.alloc_u16(num_kv_heads * n * head_dim)?;
            c.v = rt.alloc_u16(num_kv_heads * n * head_dim)?;
        }
        let per = n * head_dim;
        if values.len() != 2 * num_kv_heads * per {
            return Err("prompt memory has the wrong size".into());
        }
        for (i, part) in values.chunks(per.max(1)).enumerate() {
            let (dst, h) = if i < num_kv_heads { (&mut c.k, i) } else { (&mut c.v, i - num_kv_heads) };
            let at = h * c.cap * head_dim;
            rt.compute_stream().memcpy_htod(part, &mut dst.slice_mut(at..at + per)).map_err(|e| e.to_string())?;
        }
        c.len = n;
        Ok(c)
    }

    /// Tokens the cache must hold to take `n` more.
    fn grown_cap(&self, n: usize) -> usize {
        kv_cap_for(self.len + n, self.want, self.max_context_len)
    }

    /// Bytes both buffers of one layer take for `cap` tokens.
    fn bytes(num_kv_heads: usize, head_dim: usize, cap: usize) -> usize {
        2 * num_kv_heads * cap * head_dim * std::mem::size_of::<u16>()
    }

    /// Bytes both buffers take after growing for `n` more tokens.
    fn growth_bytes(&self, n: usize) -> usize {
        Self::bytes(self.num_kv_heads, self.head_dim, self.grown_cap(n))
    }

    /// Adds the keys and values of `n` tokens, lying back to back in `d_k` and `d_v`.
    fn append(
        &mut self,
        rt: &TefqGpuRuntime,
        d_k: &CudaSlice<f32>,
        d_v: &CudaSlice<f32>,
        n: usize,
    ) -> Result<(), String> {
        if self.len + n > self.cap {
            let new_cap = self.grown_cap(n);
            let new_elems = self.num_kv_heads * new_cap * self.head_dim;
            let mut new_k = rt.alloc_u16(new_elems)?;
            let mut new_v = rt.alloc_u16(new_elems)?;
            let copy_len = self.len * self.head_dim;
            if copy_len > 0 {
                let stream = rt.compute_stream();
                for h in 0..self.num_kv_heads {
                    let old_off = h * self.cap * self.head_dim;
                    let new_off = h * new_cap * self.head_dim;
                    for (old, new) in [(&self.k, &mut new_k), (&self.v, &mut new_v)] {
                        stream
                            .memcpy_dtod(
                                &old.slice(old_off..old_off + copy_len),
                                &mut new.slice_mut(new_off..new_off + copy_len),
                            )
                            .map_err(|e| e.to_string())?;
                    }
                }
            }
            self.k = new_k;
            self.v = new_v;
            self.cap = new_cap;
        }
        rt.kv_append_f16(&mut self.k, d_k, self.num_kv_heads, self.head_dim, self.cap, self.len, n)?;
        rt.kv_append_f16(&mut self.v, d_v, self.num_kv_heads, self.head_dim, self.cap, self.len, n)?;
        self.len += n;
        Ok(())
    }
}

/// Copies rows between tables on the card (`from` and `to` are element offsets).
fn copy_rows(rt: &TefqGpuRuntime, src: &CudaSlice<f32>, from: usize, dst: &mut CudaSlice<f32>, to: usize, len: usize) -> Result<(), String> {
    rt.compute_stream()
        .memcpy_dtod(&src.slice(from..from + len), &mut dst.slice_mut(to..to + len))
        .map_err(|e| e.to_string())
}

pub const STARTED_WITH_CPU: &str = "Maya was started with --cpu, so it uses the processor only.";

/// Turns a graphics card start-up error into a reason the user can act on.
pub fn gpu_hint(err: &str) -> String {
    let e = err.to_ascii_uppercase();
    if e.contains("NO_DEVICE") {
        "Windows doesn't see the graphics card right now. Restart the laptop; if it keeps happening, check the laptop's graphics mode (hybrid or dedicated GPU).".into()
    } else if e.contains("INSUFFICIENT_DRIVER") || e.contains("NVCUDA") {
        "The NVIDIA driver is missing or too old. Install the latest driver for the graphics card.".into()
    } else if e.contains("OUT_OF_MEMORY") {
        "The graphics card's memory is full. Close other programs that use it, then try again.".into()
    } else {
        format!("The graphics card couldn't start ({}).", err.chars().take(120).collect::<String>())
    }
}

/// The one log line that says why the card is missing: the error, the driver, whether `nvcuda.dll` loads, and the power source.
pub fn gpu_diagnosis(err: &str, driver: Option<&str>, nvcuda_loads: bool, on_battery: Option<bool>) -> String {
    format!(
        "the graphics card can't be used, answers come from the processor: {} | driver version: {} | nvcuda.dll loads: {} | on battery: {}",
        err.chars().take(300).collect::<String>(),
        driver.unwrap_or("unknown"),
        if nvcuda_loads { "yes" } else { "no" },
        on_battery.map_or("unknown", |b| if b { "yes" } else { "no" }),
    )
}

/// Reads what `gpu_diagnosis` needs from this computer; each part is "unknown" when it can't be read.
fn gpu_diagnosis_here(err: &str) -> String {
    let driver = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=driver_version", "--format=csv,noheader"])
        .stdin(std::process::Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.lines().next().map(|l| l.trim().to_string()))
        .filter(|s| !s.is_empty());
    #[cfg(windows)]
    let (nvcuda, battery) = {
        use windows_sys::Win32::Foundation::FreeLibrary;
        use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
        use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
        let name: Vec<u16> = "nvcuda.dll\0".encode_utf16().collect();
        // SAFETY: the name is NUL-ended; a library that loaded is released at once.
        let loads = unsafe {
            let h = LoadLibraryW(name.as_ptr());
            if !h.is_null() {
                FreeLibrary(h);
            }
            !h.is_null()
        };
        // SAFETY: plain data filled in by the call.
        let power = unsafe {
            let mut s: SYSTEM_POWER_STATUS = std::mem::zeroed();
            (GetSystemPowerStatus(&mut s) != 0 && s.ACLineStatus != 255).then_some(s.ACLineStatus == 0)
        };
        (loads, power)
    };
    #[cfg(not(windows))]
    let (nvcuda, battery) = (false, None);
    gpu_diagnosis(err, driver.as_deref(), nvcuda, battery)
}

/// Graphics memory left for cached experts. The staging ring is not in this sum: it lives in RAM.
fn hot_budget_bytes(vram: usize, resident: usize, largest: usize, kv: usize, ctx: usize, scratch: usize) -> usize {
    vram.saturating_sub(resident + STAGE_SLOTS * largest + kv + ctx + scratch)
}

/// How many experts a tier of `budget` bytes may hold.
fn experts_that_fit(budget: usize, largest: usize) -> usize {
    budget / largest.max(1)
}

/// Native TEFQ MoE execution engine supporting Direct GPU residency and
/// bounded exclusive 4-tier `WindowsIoRingStorage` NVMe streaming.
pub struct TefqMoeEngine {
    pub spec: ModelSpec,
    pub manifest: StreamingManifest,
    pub tokenizer: Tokenizer,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    add_bos_token: bool,
    hidden_size: usize,
    intermediate_size: usize,
    num_layers: usize,
    num_experts: usize,
    top_k: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    context_len: usize,
    rope_theta: f32,
    rms_eps: f32,
    vocab_size: usize,
    token_embd_bytes: Vec<u8>,
    token_embd_dtype: WeightDtype,
    token_embd_row_bytes: usize,
    output_norm_cpu: Vec<f32>,
    output_norm_gpu: Option<CudaSlice<f32>>,
    output_weight: MatrixWeight,
    layers: Vec<TefqLayerWeights>,
    store: FourTierExpertStore,
    gpu: Option<TefqGpuRuntime>,
    /// Why answers come from the processor, in plain words; `None` when the graphics card is used.
    pub gpu_error: Option<String>,
    gpu_scratch: Option<TefqGpuScratch>,
    mode_name: String,
    /// Shree steering: `delta` (= alpha * unit vector) is added to the residual stream after `layer`.
    steering: Vec<SteeringDelta>,
    /// When set, each forward step adds the post-layer residual of every layer here (`[layer][dim]`).
    capture: Option<Vec<Vec<f32>>>,
    /// The last text conversation, so the next request only reads what is new in its prompt.
    kv_memory: Option<KvMemory>,
    /// Where `prompt_memory.bin` lives and what the manifest hashed to when this model was loaded.
    dir: PathBuf,
    manifest_hash: u64,
    /// The fixed opening words' tokens, and whether their memory is already on file (or can't be).
    fixed: Option<Vec<u32>>,
    fixed_done: bool,
    /// Where the use counts of the experts are kept, and when that was last done.
    uses_file: PathBuf,
    uses_saved: Option<Instant>,
    /// Graphics memory the chat may take now without squeezing the experts, and the same at the start.
    kv_room: usize,
    kv_room_at_start: usize,
    /// Set by `generate_multimodal` before each forward step, taken by that step.
    step: Option<StepInput>,
}

/// An image, audio or video position: the encoder's embedding replaces the token lookup, and each
/// `deepstack[i]` row is added to the residual after decoder layer `i` (Qwen3-VL / Omni DeepStack).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MmSlot {
    pub embed: Vec<f32>,
    pub deepstack: Vec<Vec<f32>>,
}

/// A prompt prepared by the multimodal encoder: token ids, one `[t, h, w]` M-RoPE position per
/// token, the M-RoPE section sizes, and the encoder slots keyed by prompt index.
#[derive(Clone, Debug, Default)]
pub struct MmPrompt {
    pub ids: Vec<u32>,
    pub pos: Vec<[usize; 3]>,
    pub sections: [usize; 3],
    pub slots: HashMap<usize, MmSlot>,
}

impl MmPrompt {
    /// Checks a prompt that came from outside the engine (the encoder sidecar).
    pub fn validate(&self, hidden: usize, num_layers: usize, vocab: usize) -> Result<(), String> {
        if self.ids.is_empty() || self.ids.len() != self.pos.len() {
            return Err(format!("multimodal prompt has {} ids and {} positions", self.ids.len(), self.pos.len()));
        }
        if let Some(bad) = self.ids.iter().find(|&&t| t as usize >= vocab) {
            return Err(format!("token id {bad} is outside the vocabulary ({vocab})"));
        }
        if self.sections.iter().sum::<usize>() * 2 > 4096 {
            return Err("M-RoPE sections are too large".into());
        }
        // Video timestamps make positions larger than the token count, but never this large.
        if self.pos.iter().flatten().any(|&p| p > MM_MAX_POSITION) {
            return Err("multimodal position out of range".into());
        }
        for (&i, slot) in &self.slots {
            let rows_ok = slot.embed.len() == hidden && slot.deepstack.iter().all(|r| r.len() == hidden);
            if i >= self.ids.len() || !rows_ok || slot.deepstack.len() > num_layers {
                return Err(format!("multimodal slot {i} does not fit the model"));
            }
            if !slot.embed.iter().chain(slot.deepstack.iter().flatten()).all(|x| x.is_finite()) {
                return Err(format!("multimodal slot {i} has non-finite values"));
            }
        }
        Ok(())
    }

    /// The input for step `p`: the prompt's own entry, or a text position after the prompt
    /// (decoding continues from the largest prompt position + 1, as the reference model does).
    fn step_at(&self, p: usize) -> StepInput {
        if p < self.ids.len() {
            let slot = self.slots.get(&p);
            return StepInput {
                embed: slot.map(|s| s.embed.clone()),
                rope: self.pos[p],
                sections: self.sections,
                deepstack: slot.map(|s| s.deepstack.clone()).unwrap_or_default(),
            };
        }
        let next = self.pos.iter().flatten().max().map_or(0, |m| m + 1) + (p - self.ids.len());
        StepInput { embed: None, rope: [next; 3], sections: self.sections, deepstack: Vec::new() }
    }
}

const MM_MAX_POSITION: usize = 1 << 24;

/// What one forward step uses in place of the plain token lookup and scalar RoPE position.
#[derive(Clone, Debug, Default)]
struct StepInput {
    embed: Option<Vec<f32>>,
    rope: [usize; 3],
    sections: [usize; 3],
    deepstack: Vec<Vec<f32>>,
}

/// One activation-steering term at the output of decoder layer `layer`.
///
/// - `floor: None` (additive): `h += delta` on every token.
/// - `floor: Some(t)` (self-limiting clamp): `delta` is a unit direction `u` and the residual is
///   pushed only as far as needed so that `hÂ·u â‰¥ t`: `h += max(0, t âˆ’ hÂ·u)Â·u`. Tokens already past
///   the target get no push, so the steering cannot overshoot.
#[derive(Clone, Debug, PartialEq)]
pub struct SteeringDelta {
    pub layer: usize,
    pub delta: Vec<f32>,
    pub floor: Option<f32>,
}

impl SteeringDelta {
    pub fn add(layer: usize, delta: Vec<f32>) -> Self {
        Self { layer, delta, floor: None }
    }

    /// Self-limiting term: keep the projection on unit direction `dir` at or above `target`.
    pub fn floor(layer: usize, dir: Vec<f32>, target: f32) -> Self {
        Self { layer, delta: dir, floor: Some(target) }
    }

    /// The push for one token's residual `h` (CPU reference, also used by the GPU path).
    pub fn push_scale(&self, h: &[f32]) -> f32 {
        match self.floor {
            None => 1.0,
            Some(t) => {
                let c: f32 = h.iter().zip(&self.delta).map(|(a, b)| a * b).sum();
                (t - c).max(0.0)
            }
        }
    }
}

/// Result of [`TefqMoeEngine::analyze_text`]: what the model represents while reading a text.
#[derive(Clone, Debug)]
pub struct TextAnalysis {
    /// Mean post-layer residual per layer, `[num_layers][hidden_size]`, averaged over the text's tokens.
    pub mean_hidden: Vec<Vec<f32>>,
    /// Mean next-token negative log-likelihood over the text (lower = the model finds it more natural).
    pub mean_nll: f32,
    pub tokens: usize,
}

fn read_bytes_at(file: &mut File, offset: u64, size: usize) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; size];
    file.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
    file.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("F32 tensor byte length {} not divisible by 4", bytes.len()));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn f32_tensor_to_vec(bytes: &[u8], dtype: WeightDtype, expected_len: usize) -> Result<Vec<f32>, String> {
    match dtype {
        WeightDtype::F32 => bytes_to_f32_vec(bytes),
        WeightDtype::F16 => Ok(dequantize_f16_slice(bytes, 1, expected_len)),
        WeightDtype::BF16 => Ok(dequantize_bf16_slice(bytes, 1, expected_len)),
        other => Err(format!("Expected F32/F16/BF16 norm/router tensor, got {other:?}")),
    }
}

fn rms_norm_slice(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv_rms = 1.0f32 / (sum_sq / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] * inv_rms) * weight[i];
    }
}

fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let mut sum_sq = 0.0f32;
    for &v in x.iter() {
        sum_sq += v * v;
    }
    let inv_rms = 1.0f32 / (sum_sq / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        x[i] = (x[i] * inv_rms) * weight[i];
    }
}

/// Which of a token's three positions (time, height, width) turns rotary pair `i`.
fn mrope_axis(i: usize, sections: [usize; 3]) -> usize {
    match i % 3 {
        a @ (1 | 2) if i < 3 * sections[a] => a,
        _ => 0,
    }
}

/// The position that turns each rotary pair of each token, as the rotation kernel reads it.
pub fn mrope_table(rope: &[[usize; 3]], sections: [usize; 3], head_dim: usize) -> Vec<u32> {
    rope.iter().flat_map(|p| (0..head_dim / 2).map(|i| p[mrope_axis(i, sections)] as u32)).collect()
}

/// NeoX RoPE with interleaved multimodal positions (Qwen3-VL / Qwen3-Omni M-RoPE): rotary pair `i`
/// turns by the height position when `i % 3 == 1` and by the width position when `i % 3 == 2`
/// (inside `3 * sections[1]` / `3 * sections[2]`), otherwise by the time position. Equal
/// positions, or zero sections, give plain RoPE.
#[allow(clippy::too_many_arguments)]
pub fn apply_mrope(
    q: &mut [f32],
    k: &mut [f32],
    pos: [usize; 3],
    sections: [usize; 3],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
) {
    let half_dim = head_dim / 2;
    let mut cos = vec![0.0f32; half_dim];
    let mut sin = vec![0.0f32; half_dim];
    for i in 0..half_dim {
        let axis = mrope_axis(i, sections);
        let freq = 1.0f32 / rope_theta.powf((2 * i) as f32 / head_dim as f32);
        let angle = (pos[axis] as f32) * freq;
        cos[i] = angle.cos();
        sin[i] = angle.sin();
    }
    for (x, heads) in [(q, num_heads), (k, num_kv_heads)] {
        for h in 0..heads {
            let base = h * head_dim;
            for i in 0..half_dim {
                let x0 = x[base + i];
                let x1 = x[base + i + half_dim];
                x[base + i] = x0 * cos[i] - x1 * sin[i];
                x[base + i + half_dim] = x0 * sin[i] + x1 * cos[i];
            }
        }
    }
}

fn matvec_f32_cpu(weights: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    for (r, slot) in out.iter_mut().take(rows).enumerate() {
        let row = &weights[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for (&w, &xi) in row.iter().zip(x.iter()) {
            acc += w * xi;
        }
        *slot = acc;
    }
}

fn matvec_cpu_by_dtype(
    bytes: &[u8],
    dtype: WeightDtype,
    input: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, String> {
    match dtype {
        WeightDtype::Q4K => Ok(matvec_q4_k_cpu(bytes, input, rows, cols)),
        WeightDtype::Q5K => Ok(matvec_q5_k_cpu(bytes, input, rows, cols)),
        WeightDtype::Q6K => Ok(matvec_q6_k_cpu(bytes, input, rows, cols)),
        WeightDtype::Q8_0 => Ok(matvec_ggml_q8_0_cpu(bytes, input, rows, cols)),
        WeightDtype::F16 => Ok(matvec_f16_cpu(bytes, input, rows, cols)),
        WeightDtype::BF16 => Ok(matvec_bf16_cpu(bytes, input, rows, cols)),
        WeightDtype::F32 => {
            let f = bytes_to_f32_vec(bytes)?;
            let mut out = vec![0.0f32; rows];
            matvec_f32_cpu(&f, input, rows, cols, &mut out);
            Ok(out)
        }
    }
}

fn expected_matrix_bytes(rows: usize, cols: usize, dtype: WeightDtype) -> Result<usize, String> {
    let (block_elems, block_bytes) = match dtype {
        WeightDtype::F32 => (1usize, 4usize),
        WeightDtype::F16 | WeightDtype::BF16 => (1usize, 2usize),
        WeightDtype::Q4K => (256usize, 144usize),
        WeightDtype::Q5K => (256usize, 176usize),
        WeightDtype::Q6K => (256usize, 210usize),
        WeightDtype::Q8_0 => (32usize, 34usize),
    };
    let row_bytes = cols
        .div_ceil(block_elems)
        .checked_mul(block_bytes)
        .ok_or_else(|| format!("Matrix row byte size overflow for cols={cols}, dtype={dtype:?}"))?;
    rows.checked_mul(row_bytes)
        .ok_or_else(|| format!("Matrix total byte size overflow for rows={rows}, cols={cols}, dtype={dtype:?}"))
}

fn sample_next_token(logits: &[f32], cfg: &TefqGenerateConfig, rng_state: &mut u64) -> u32 {
    if cfg.greedy || cfg.temperature <= 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }

    let inv_t = 1.0f32 / cfg.temperature.max(1e-5);
    let mut max_l = f32::NEG_INFINITY;
    for &l in logits {
        let scaled = l * inv_t;
        if scaled > max_l {
            max_l = scaled;
        }
    }
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &l in logits {
        let p = ((l * inv_t - max_l) as f64).exp();
        probs.push(p);
        sum += p;
    }
    *rng_state ^= *rng_state << 13;
    *rng_state ^= *rng_state >> 7;
    *rng_state ^= *rng_state << 17;
    let u = ((*rng_state as f64) / (u64::MAX as f64)) * sum;
    let mut cdf = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p;
        if cdf >= u {
            return i as u32;
        }
    }
    (logits.len().saturating_sub(1)) as u32
}

impl TefqMoeEngine {
    /// Returns `true` if `dir` contains a `.tefq` GGUF-converted manifest (`base_weights.bin`).
    pub fn is_tefq_pack_dir<P: AsRef<Path>>(dir: P) -> bool {
        let dir = dir.as_ref();
        let manifest_path = dir.join("manifest.json");
        if !manifest_path.exists() {
            return false;
        }
        if let Ok(raw) = std::fs::read_to_string(&manifest_path) {
            if let Ok(m) = serde_json::from_str::<StreamingManifest>(&raw) {
                return m.base_weights_file.is_some() && !m.base_weights.is_empty();
            }
        }
        false
    }

    pub fn load<P: AsRef<Path>>(dir: P, opts: TefqLoadOptions) -> Result<Self, String> {
        let dir = dir.as_ref();
        let manifest_raw = std::fs::read_to_string(dir.join("manifest.json"))
            .map_err(|e| format!("Failed to read manifest.json: {e}"))?;
        let manifest: StreamingManifest = serde_json::from_str(&manifest_raw)
            .map_err(|e| format!("Failed to parse manifest.json: {e}"))?;

        let spec = spec_from_manifest(&manifest);

        let tok_meta = manifest
            .tokenizer
            .as_ref()
            .ok_or_else(|| "manifest.json is missing embedded GGUF tokenizer metadata".to_string())?;
        let tokenizer = build_tokenizer_from_gguf_metadata(tok_meta)?;
        let bos_token_id = tok_meta.bos_token_id;
        let eos_token_id = tok_meta.eos_token_id;
        let add_bos_token = tok_meta.add_bos_token.unwrap_or(false);

        let arch = manifest.gguf_arch.as_ref();
        let hidden_size = manifest.hidden_size;
        let intermediate_size = resolve_expert_intermediate_size(&manifest);
        let num_layers = manifest.num_layers;
        let num_experts = manifest.num_experts;
        let top_k = manifest.top_k;
        let num_heads = arch.map_or(16, |a| a.head_count.max(1));
        let num_kv_heads = arch.map_or(num_heads, |a| a.head_count_kv.max(1));
        if hidden_size == 0 || num_layers == 0 || num_experts == 0 || top_k == 0 {
            return Err(format!(
                "Invalid manifest dimensions: hidden={hidden_size}, layers={num_layers}, experts={num_experts}, top_k={top_k}"
            ));
        }
        if !num_heads.is_multiple_of(num_kv_heads) {
            return Err(format!(
                "Invalid attention heads: num_heads={num_heads} is not divisible by num_kv_heads={num_kv_heads}"
            ));
        }
        let head_dim = arch
            .and_then(|a| a.attention_key_length)
            .filter(|&d| d > 0)
            .unwrap_or_else(|| hidden_size / num_heads);
        if head_dim == 0 {
            return Err(format!("Invalid head_dim=0 for hidden_size={hidden_size}, num_heads={num_heads}"));
        }
        let context_len = arch.map_or(4096, |a| a.context_length.clamp(1, MAX_CONTEXT));
        let rope_theta = arch.map_or(10000.0, |a| a.rope_freq_base);
        let rms_eps = arch.map_or(1e-5, |a| a.rms_epsilon);

        let base_filename = manifest
            .base_weights_file
            .as_deref()
            .ok_or_else(|| "manifest.json missing base_weights_file".to_string())?;
        let mut base_file = File::open(dir.join(base_filename))
            .map_err(|e| format!("Failed to open {base_filename}: {e}"))?;

        let base_map: HashMap<&str, &crate::convert::BaseWeightDescriptor> = manifest
            .base_weights
            .iter()
            .map(|b| (b.name.as_str(), b))
            .collect();

        let embd_desc = base_map
            .get("token_embd.weight")
            .ok_or_else(|| "Missing token_embd.weight in base_weights".to_string())?;
        let token_embd_dtype = WeightDtype::parse(&embd_desc.dtype)?;
        let vocab_size = embd_desc
            .shape
            .get(1)
            .copied()
            .unwrap_or(tok_meta.tokens.len().max(1));
        if vocab_size == 0 {
            return Err("Invalid vocab_size=0 in token_embd.weight".into());
        }
        let token_embd_bytes = read_bytes_at(&mut base_file, embd_desc.offset, embd_desc.size_bytes)?;
        let min_embd_bytes = expected_matrix_bytes(vocab_size, hidden_size, token_embd_dtype)?;
        if token_embd_bytes.len() < min_embd_bytes {
            return Err(format!(
                "token_embd.weight byte size {} is smaller than expected {min_embd_bytes} for [{vocab_size}, {hidden_size}] {token_embd_dtype:?}",
                token_embd_bytes.len()
            ));
        }
        let token_embd_row_bytes = token_embd_bytes.len() / vocab_size.max(1);

        let out_norm_desc = base_map
            .get("output_norm.weight")
            .ok_or_else(|| "Missing output_norm.weight in base_weights".to_string())?;
        let out_norm_dtype = WeightDtype::parse(&out_norm_desc.dtype)?;
        let output_norm_cpu = f32_tensor_to_vec(
            &read_bytes_at(&mut base_file, out_norm_desc.offset, out_norm_desc.size_bytes)?,
            out_norm_dtype,
            hidden_size,
        )?;
        if output_norm_cpu.len() != hidden_size {
            return Err(format!("output_norm.weight length {} != hidden_size {hidden_size}", output_norm_cpu.len()));
        }

        let has_explicit_output = base_map.contains_key("output.weight");
        let tie_word_embeddings = arch.is_some_and(|a| a.tie_word_embeddings);
        if !has_explicit_output && !tie_word_embeddings {
            return Err("Missing output.weight in base_weights and tie_word_embeddings is false".into());
        }

        let est_total_expert_bytes: usize = manifest.shards.iter().map(|s| s.size_bytes).sum();
        let est_base_gpu_bytes: usize = if opts.force_cpu {
            0
        } else {
            let mut sum = base_map
                .get("output.weight")
                .map_or_else(|| embd_desc.size_bytes, |d| d.size_bytes);
            sum = sum.saturating_add(out_norm_desc.size_bytes);
            for l in 0..num_layers {
                for suffix in [
                    "attn_norm",
                    "attn_q",
                    "attn_k",
                    "attn_v",
                    "attn_output",
                    "attn_q_norm",
                    "attn_k_norm",
                    "ffn_norm",
                    "ffn_gate_inp",
                ] {
                    let key = format!("blk.{l}.{suffix}.weight");
                    if let Some(d) = base_map.get(key.as_str()) {
                        sum = sum.saturating_add(d.size_bytes);
                    }
                }
            }
            sum
        };

        #[cfg(target_os = "windows")]
        let hw_info = {
            use sri_hal::HardwareProbe;
            if let Ok(hw) = sri_hal::windows_hal::WindowsHardwareProbe.probe_live() {
                crate::budget::HardwareInfo {
                    vram_total_bytes: hw.total_vram_bytes as usize,
                    vram_free_bytes: hw.free_vram_bytes as usize,
                    ram_total_bytes: hw.total_ram_bytes as usize,
                    ram_free_bytes: hw.free_ram_bytes as usize,
                    wddm_reserve_bytes: hw.os_vram_reserve_bytes as usize,
                    os_ram_reserve_bytes: hw.os_ram_reserve_bytes() as usize,
                    pcie_bandwidth_gbps: match hw.topology {
                        sri_hal::MemoryTopology::DiscretePcie { gen, lanes } => {
                            let per_lane = match gen {
                                5 => 3.938 * 0.80,
                                4 => 1.969 * 0.80,
                                _ => 0.985 * 0.80,
                            };
                            per_lane * (lanes.max(1) as f32)
                        }
                        sri_hal::MemoryTopology::Unified { .. } => 24.0,
                    },
                    is_wddm: true,
                }
            } else {
                crate::budget::HardwareInfo::from(&crate::doctor::DoctorEngine::probe())
            }
        };
        #[cfg(not(target_os = "windows"))]
        let hw_info = crate::budget::HardwareInfo::from(&crate::doctor::DoctorEngine::probe());

        let budget_spec = crate::budget::BudgetModelSpec {
            num_layers,
            num_kv_heads,
            head_dim,
            context_len,
            kv_dtype: GPU_KV_DTYPE,
            base_gpu_bytes: est_base_gpu_bytes,
            total_expert_bytes: est_total_expert_bytes,
            host_embd_bytes: token_embd_bytes.len(),
        };
        let budget = crate::budget::ResolvedBudget::resolve_with_caps(
            &hw_info,
            &budget_spec,
            opts.vram_cap_mb,
            opts.ram_cap_mb,
        );

        let (gpu, gpu_error) = if opts.force_cpu {
            (None, Some(STARTED_WITH_CPU.to_string()))
        } else {
            match TefqGpuRuntime::new() {
                Ok(rt) => (Some(rt), None),
                Err(e) => {
                    crate::maya::log::error(&gpu_diagnosis_here(&e));
                    (None, Some(gpu_hint(&e)))
                }
            }
        };

        let upload_matrix_bytes = |bytes: Vec<u8>,
                                   dtype: WeightDtype,
                                   rows: usize,
                                   cols: usize,
                                   gpu_rt: Option<&TefqGpuRuntime>|
         -> Result<MatrixWeight, String> {
            if let Some(rt) = gpu_rt {
                match dtype {
                    WeightDtype::Q4K | WeightDtype::Q5K | WeightDtype::Q6K | WeightDtype::Q8_0 => {
                        let slice = rt.upload_u8(&bytes)?;
                        rt.synchronize_transfer()?;
                        Ok(MatrixWeight::GpuBytes {
                            slice,
                            dtype,
                            rows,
                            cols,
                        })
                    }
                    WeightDtype::F32 | WeightDtype::F16 | WeightDtype::BF16 => {
                        let f32_vals = f32_tensor_to_vec(&bytes, dtype, rows * cols)?;
                        let slice = rt.upload_f32(&f32_vals)?;
                        Ok(MatrixWeight::GpuF32 { slice, rows, cols })
                    }
                }
            } else {
                Ok(MatrixWeight::Cpu {
                    bytes,
                    dtype,
                    rows,
                    cols,
                })
            }
        };

        let load_matrix = |file: &mut File,
                           name: &str,
                           rows: usize,
                           cols: usize,
                           gpu_rt: Option<&TefqGpuRuntime>|
         -> Result<MatrixWeight, String> {
            let desc = base_map
                .get(name)
                .ok_or_else(|| format!("Missing {name} in base_weights"))?;
            let dtype = WeightDtype::parse(&desc.dtype)?;
            let min_bytes = expected_matrix_bytes(rows, cols, dtype)?;
            if desc.size_bytes < min_bytes {
                return Err(format!(
                    "Tensor {name} byte size {} is smaller than expected {min_bytes} for [{rows}, {cols}] {dtype:?}",
                    desc.size_bytes
                ));
            }
            let bytes = read_bytes_at(file, desc.offset, desc.size_bytes)?;
            upload_matrix_bytes(bytes, dtype, rows, cols, gpu_rt)
        };

        let output_weight = if has_explicit_output {
            load_matrix(
                &mut base_file,
                "output.weight",
                vocab_size,
                hidden_size,
                gpu.as_ref(),
            )?
        } else {
            upload_matrix_bytes(
                token_embd_bytes.clone(),
                token_embd_dtype,
                vocab_size,
                hidden_size,
                gpu.as_ref(),
            )?
        };

        let output_norm_gpu = match gpu.as_ref() {
            Some(rt) => Some(rt.upload_f32(&output_norm_cpu)?),
            None => None,
        };

        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let mut layers = Vec::with_capacity(num_layers);
        let mut resident_gpu_bytes = output_weight.byte_len()
            + output_norm_gpu
                .as_ref()
                .map_or(0, |s| s.len() * std::mem::size_of::<f32>());

        for l in 0..num_layers {
            let attn_norm_desc = base_map
                .get(format!("blk.{l}.attn_norm.weight").as_str())
                .ok_or_else(|| format!("Missing blk.{l}.attn_norm.weight"))?;
            let attn_norm_dtype = WeightDtype::parse(&attn_norm_desc.dtype)?;
            let attn_norm_cpu = f32_tensor_to_vec(
                &read_bytes_at(
                    &mut base_file,
                    attn_norm_desc.offset,
                    attn_norm_desc.size_bytes,
                )?,
                attn_norm_dtype,
                hidden_size,
            )?;
            if attn_norm_cpu.len() != hidden_size {
                return Err(format!("blk.{l}.attn_norm.weight length {} != hidden_size {hidden_size}", attn_norm_cpu.len()));
            }
            let attn_norm_gpu = match gpu.as_ref() {
                Some(rt) => Some(rt.upload_f32(&attn_norm_cpu)?),
                None => None,
            };

            let attn_q = load_matrix(
                &mut base_file,
                &format!("blk.{l}.attn_q.weight"),
                q_dim,
                hidden_size,
                gpu.as_ref(),
            )?;
            let attn_k = load_matrix(
                &mut base_file,
                &format!("blk.{l}.attn_k.weight"),
                kv_dim,
                hidden_size,
                gpu.as_ref(),
            )?;
            let attn_v = load_matrix(
                &mut base_file,
                &format!("blk.{l}.attn_v.weight"),
                kv_dim,
                hidden_size,
                gpu.as_ref(),
            )?;
            let attn_output = load_matrix(
                &mut base_file,
                &format!("blk.{l}.attn_output.weight"),
                hidden_size,
                q_dim,
                gpu.as_ref(),
            )?;

            let attn_q_norm_cpu = match base_map.get(format!("blk.{l}.attn_q_norm.weight").as_str()) {
                Some(d) => {
                    let dt = WeightDtype::parse(&d.dtype)?;
                    let raw = read_bytes_at(&mut base_file, d.offset, d.size_bytes)?;
                    let v = f32_tensor_to_vec(&raw, dt, d.shape.iter().product::<usize>().max(head_dim))?;
                    if v.len() != q_dim && v.len() != head_dim {
                        return Err(format!(
                            "blk.{l}.attn_q_norm.weight length {} matches neither q_dim ({q_dim}) nor head_dim ({head_dim})",
                            v.len()
                        ));
                    }
                    Some(v)
                }
                None => None,
            };
            let attn_q_norm_per_head = attn_q_norm_cpu
                .as_ref()
                .is_some_and(|v| v.len() == head_dim && v.len() != q_dim);
            let attn_q_norm_gpu = match (gpu.as_ref(), attn_q_norm_cpu.as_ref()) {
                (Some(rt), Some(v)) => Some(rt.upload_f32(v)?),
                _ => None,
            };

            let attn_k_norm_cpu = match base_map.get(format!("blk.{l}.attn_k_norm.weight").as_str()) {
                Some(d) => {
                    let dt = WeightDtype::parse(&d.dtype)?;
                    let raw = read_bytes_at(&mut base_file, d.offset, d.size_bytes)?;
                    let v = f32_tensor_to_vec(&raw, dt, d.shape.iter().product::<usize>().max(head_dim))?;
                    if v.len() != kv_dim && v.len() != head_dim {
                        return Err(format!(
                            "blk.{l}.attn_k_norm.weight length {} matches neither kv_dim ({kv_dim}) nor head_dim ({head_dim})",
                            v.len()
                        ));
                    }
                    Some(v)
                }
                None => None,
            };
            let attn_k_norm_per_head = attn_k_norm_cpu
                .as_ref()
                .is_some_and(|v| v.len() == head_dim && v.len() != kv_dim);
            let attn_k_norm_gpu = match (gpu.as_ref(), attn_k_norm_cpu.as_ref()) {
                (Some(rt), Some(v)) => Some(rt.upload_f32(v)?),
                _ => None,
            };

            let ffn_norm_desc = base_map
                .get(format!("blk.{l}.ffn_norm.weight").as_str())
                .ok_or_else(|| format!("Missing blk.{l}.ffn_norm.weight"))?;
            let ffn_norm_dtype = WeightDtype::parse(&ffn_norm_desc.dtype)?;
            let ffn_norm_cpu = f32_tensor_to_vec(
                &read_bytes_at(
                    &mut base_file,
                    ffn_norm_desc.offset,
                    ffn_norm_desc.size_bytes,
                )?,
                ffn_norm_dtype,
                hidden_size,
            )?;
            if ffn_norm_cpu.len() != hidden_size {
                return Err(format!("blk.{l}.ffn_norm.weight length {} != hidden_size {hidden_size}", ffn_norm_cpu.len()));
            }
            let ffn_norm_gpu = match gpu.as_ref() {
                Some(rt) => Some(rt.upload_f32(&ffn_norm_cpu)?),
                None => None,
            };

            let gate_desc = base_map
                .get(format!("blk.{l}.ffn_gate_inp.weight").as_str())
                .ok_or_else(|| format!("Missing blk.{l}.ffn_gate_inp.weight"))?;
            let gate_dtype = WeightDtype::parse(&gate_desc.dtype)?;
            let min_gate_bytes = expected_matrix_bytes(num_experts, hidden_size, gate_dtype)?;
            if gate_desc.size_bytes < min_gate_bytes {
                return Err(format!(
                    "blk.{l}.ffn_gate_inp.weight byte size {} is smaller than expected {min_gate_bytes} for [{num_experts}, {hidden_size}] {gate_dtype:?}",
                    gate_desc.size_bytes
                ));
            }
            let ffn_gate_inp_cpu = f32_tensor_to_vec(
                &read_bytes_at(&mut base_file, gate_desc.offset, gate_desc.size_bytes)?,
                gate_dtype,
                num_experts * hidden_size,
            )?;
            let ffn_gate_inp_gpu = match gpu.as_ref() {
                Some(rt) => Some(rt.upload_f32(&ffn_gate_inp_cpu)?),
                None => None,
            };

            resident_gpu_bytes += attn_q.byte_len()
                + attn_k.byte_len()
                + attn_v.byte_len()
                + attn_output.byte_len()
                + attn_norm_gpu
                    .as_ref()
                    .map_or(0, |s| s.len() * std::mem::size_of::<f32>())
                + attn_q_norm_gpu
                    .as_ref()
                    .map_or(0, |s| s.len() * std::mem::size_of::<f32>())
                + attn_k_norm_gpu
                    .as_ref()
                    .map_or(0, |s| s.len() * std::mem::size_of::<f32>())
                + ffn_norm_gpu
                    .as_ref()
                    .map_or(0, |s| s.len() * std::mem::size_of::<f32>())
                + ffn_gate_inp_gpu
                    .as_ref()
                    .map_or(0, |s| s.len() * std::mem::size_of::<f32>());

            layers.push(TefqLayerWeights {
                attn_norm_cpu,
                attn_norm_gpu,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_q_norm_cpu,
                attn_q_norm_gpu,
                attn_q_norm_per_head,
                attn_k_norm_cpu,
                attn_k_norm_gpu,
                attn_k_norm_per_head,
                ffn_norm_cpu,
                ffn_norm_gpu,
                ffn_gate_inp_cpu,
                ffn_gate_inp_gpu,
            });
        }

        // Build [layer][expert] catalog from manifest.shards
        let mut catalog: Vec<Vec<Option<ExpertCatalogEntry>>> =
            vec![vec![None; num_experts]; num_layers];
        let mut total_expert_bytes = 0usize;
        let mut max_expert_bytes = 0usize;

        for s in &manifest.shards {
            let entry = Self::shard_to_catalog_entry(s)?;
            if entry.w1_offset.checked_add(entry.w1_bytes).is_none_or(|end| end > entry.size_bytes)
                || entry.w3_offset.checked_add(entry.w3_bytes).is_none_or(|end| end > entry.size_bytes)
                || entry.w2_offset.checked_add(entry.w2_bytes).is_none_or(|end| end > entry.size_bytes)
            {
                return Err(format!(
                    "Expert ({}, {}) slice offsets exceed pack size_bytes {}",
                    s.layer, s.expert, entry.size_bytes
                ));
            }
            let min_w1 = expected_matrix_bytes(intermediate_size, hidden_size, entry.w1_dtype)?;
            let min_w3 = expected_matrix_bytes(intermediate_size, hidden_size, entry.w3_dtype)?;
            let min_w2 = expected_matrix_bytes(hidden_size, intermediate_size, entry.w2_dtype)?;
            if entry.w1_bytes < min_w1 || entry.w3_bytes < min_w3 || entry.w2_bytes < min_w2 {
                return Err(format!(
                    "Expert ({}, {}) matrix byte sizes (w1={}, w3={}, w2={}) smaller than expected ({min_w1}, {min_w3}, {min_w2}) for hidden={hidden_size}, inter={intermediate_size}",
                    s.layer, s.expert, entry.w1_bytes, entry.w3_bytes, entry.w2_bytes
                ));
            }
            total_expert_bytes += entry.size_bytes;
            max_expert_bytes = max_expert_bytes.max(entry.size_bytes);
            if s.layer < num_layers && s.expert < num_experts {
                catalog[s.layer][s.expert] = Some(entry);
            }
        }

        let catalog: Vec<Vec<ExpertCatalogEntry>> = catalog
            .into_iter()
            .enumerate()
            .map(|(l, row)| {
                row.into_iter()
                    .enumerate()
                    .map(|(e, opt)| {
                        opt.ok_or_else(|| format!("Missing expert shard ({l}, {e}) in manifest"))
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;

        let total_experts = num_layers * num_experts;
        let tefq_path = dir.join("experts.tefq");
        // Direct reads past the end of a cut-off file come back short, without an error.
        let need = catalog
            .iter()
            .flatten()
            .try_fold(0u64, |acc, e| {
                let end = e
                    .offset
                    .checked_add(e.size_bytes as u64)
                    .ok_or_else(|| format!("Expert shard offset overflow at offset {}", e.offset))?;
                Ok::<u64, String>(acc.max(end))
            })?;
        let have = std::fs::metadata(&tefq_path).map_err(|e| format!("Failed to open experts.tefq: {e}"))?.len();
        if have < need {
            return Err(format!("experts.tefq is incomplete: {have} of {need} bytes. Copy or convert the model again."));
        }

        let initial_kv_tokens = INITIAL_GPU_KV_TOKENS.min(context_len.max(1));
        let initial_kv_bytes = crate::budget::kv_bytes(
            num_layers,
            num_kv_heads,
            head_dim,
            initial_kv_tokens,
            crate::budget::KvDtype::F32,
        );
        let host_resident_bytes = token_embd_bytes.len();
        let ap04_cap = crate::budget::ap04_stage_cap_bytes(hw_info.ram_free_bytes);

        let is_direct_gpu = gpu.is_some()
            && opts.vram_cap_mb.is_none()
            && opts.ram_cap_mb.is_none()
            && budget.effective_vram_bytes
                >= resident_gpu_bytes
                    + total_expert_bytes
                    + budget.kv_reserve_bytes
                    + budget.cuda_ctx_bytes
                    + budget.scratch_bytes;

        // Every token of chat memory costs the experts room, so only a short chat's is left aside; a longer
        // one borrows from them as it grows (`gpu_attention`).
        let (hot_capacity, warm_capacity, mode_name, stage_bytes, kv_room) = if is_direct_gpu {
            (total_experts, 0usize, "DirectGPU".to_string(), 0usize, budget.kv_reserve_bytes)
        } else {
            let base_stage = if budget.stage_bytes > 0 {
                budget.stage_bytes
            } else {
                ap04_cap
            };
            let stage_bytes = base_stage
                .min((budget.effective_vram_bytes / 8).max(STORAGE_PAGE_ALIGN * 2))
                .min((budget.effective_ram_bytes / 8).max(STORAGE_PAGE_ALIGN * 2))
                .max(max_expert_bytes * 2);

            let hot_budget = hot_budget_bytes(
                budget.effective_vram_bytes,
                resident_gpu_bytes,
                max_expert_bytes,
                initial_kv_bytes,
                budget.cuda_ctx_bytes,
                budget.scratch_bytes,
            );
            let hot_cap = experts_that_fit(hot_budget, max_expert_bytes).clamp(1, total_experts);

            let warm_budget = if opts.ram_cap_mb.is_some() {
                budget
                    .warm_cap_bytes
                    .saturating_sub(host_resident_bytes + stage_bytes)
            } else {
                budget.warm_cap_bytes
            };
            // Qwen3-Omni's picture and sound encoders run beside the engine; without room for them the
            // computer swaps to disk and one picture takes minutes.
            let beside = if opts.ram_cap_mb.is_none() && manifest.model_name.to_ascii_lowercase().contains("omni") { ENCODER_BYTES } else { 0 };
            let warm_cap = experts_that_fit(warm_budget.saturating_sub(beside), max_expert_bytes);

            let mode = if gpu.is_some() {
                "Capped4TierIoRing".to_string()
            } else {
                "CpuCapped4TierIoRing".to_string()
            };
            (hot_cap, warm_cap, mode, stage_bytes, initial_kv_bytes + hot_budget.saturating_sub(hot_cap * max_expert_bytes))
        };

        let ioring = if is_direct_gpu {
            None
        } else {
            let stage_ring = stage_bytes
                .min(max_expert_bytes * (top_k.max(1) * 2).max(2))
                .max(max_expert_bytes * 2)
                .max(STORAGE_PAGE_ALIGN * 2);
            ColdIoRingReader::open(&tefq_path, stage_ring)
                .map_err(|e| crate::maya::log::error(&format!("fast disk reads are off, the model will be slower: {e}")))
                .ok()
        };
        let caps = TierCaps {
            hot_bytes: (hot_capacity * max_expert_bytes) as u64,
            warm_bytes: (warm_capacity * max_expert_bytes) as u64,
            stage_bytes: stage_bytes as u64,
        };
        let fallback_file = if is_direct_gpu || ioring.is_none() {
            Some(File::open(&tefq_path).map_err(|e| format!("Failed to open experts.tefq: {e}"))?)
        } else {
            None
        };
        let mut store = FourTierExpertStore::from_reader(catalog, caps, ioring, fallback_file);

        if is_direct_gpu {
            for l in 0..num_layers {
                for e in 0..num_experts {
                    store.ensure_expert_hot(l, e, gpu.as_ref())?;
                }
            }
        }

        let uses_file = dir.join("uses.json");
        if !is_direct_gpu {
            // Only a head start: a missing or damaged file, or a full card, changes nothing else.
            if let Some(uses) = std::fs::read(&uses_file).ok().and_then(|b| serde_json::from_slice(&b).ok()) {
                if let Err(e) = store.preload(uses, gpu.as_ref()) {
                    crate::maya::log::error(&format!("the model starts without its usual experts in memory: {e}"));
                }
            }
        }

        let gpu_scratch = match gpu.as_ref() {
            Some(rt) => Some(TefqGpuScratch::new(
                rt,
                ScratchDims {
                    hidden_size,
                    q_dim,
                    kv_dim,
                    intermediate_size,
                    num_experts,
                    vocab_size,
                    max_expert_bytes,
                },
            )?),
            None => None,
        };

        Ok(Self {
            spec,
            manifest,
            tokenizer,
            bos_token_id,
            eos_token_id,
            add_bos_token,
            hidden_size,
            intermediate_size,
            num_layers,
            num_experts,
            top_k,
            num_heads,
            num_kv_heads,
            head_dim,
            context_len,
            rope_theta,
            rms_eps,
            vocab_size,
            token_embd_bytes,
            token_embd_dtype,
            token_embd_row_bytes,
            output_norm_cpu,
            output_norm_gpu,
            output_weight,
            layers,
            store,
            gpu,
            gpu_error,
            gpu_scratch,
            mode_name,
            steering: Vec::new(),
            capture: None,
            kv_memory: None,
            dir: dir.to_path_buf(),
            manifest_hash: crate::kv_file::fnv64(manifest_raw.as_bytes()),
            fixed: None,
            fixed_done: false,
            uses_file,
            uses_saved: None,
            kv_room,
            kv_room_at_start: kv_room,
            step: None,
        })
    }

    pub fn store(&self) -> &FourTierExpertStore {
        &self.store
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Sets the activation-steering terms used by every following forward pass (empty = off).
    pub fn set_steering(&mut self, steering: Vec<SteeringDelta>) -> Result<(), String> {
        for s in &steering {
            if s.layer >= self.num_layers || s.delta.len() != self.hidden_size {
                return Err(format!(
                    "steering term for layer {} has dim {}; model has {} layers Ã— {} dims",
                    s.layer,
                    s.delta.len(),
                    self.num_layers,
                    self.hidden_size
                ));
            }
            if s.delta.iter().any(|x| !x.is_finite()) || s.floor.is_some_and(|f| !f.is_finite()) {
                return Err("steering vector contains non-finite values".into());
            }
            if s.floor.is_some() {
                let n: f32 = s.delta.iter().map(|x| x * x).sum::<f32>().sqrt();
                if (n - 1.0).abs() > 1e-2 {
                    return Err(format!("clamp steering at layer {} needs a unit direction (norm {n})", s.layer));
                }
            }
        }
        if self.steering != steering {
            self.kv_memory = None; // it was computed under the old steering
        }
        self.steering = steering;
        Ok(())
    }

    pub fn steering(&self) -> &[SteeringDelta] {
        &self.steering
    }

    /// Reads `text` with teacher forcing (no generation): returns the mean residual per layer and the
    /// mean next-token NLL. Shree uses the first to extract/read emotion vectors and the second as the
    /// capability-damage meter. Current steering applies, so steered NLL can be compared with unsteered.
    pub fn analyze_text(&mut self, text: &str) -> Result<TextAnalysis, String> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| format!("Tokenization failed: {e}"))?;
        let mut tokens = enc.get_ids().to_vec();
        if self.add_bos_token {
            if let Some(bos) = self.bos_token_id {
                if tokens.first().copied() != Some(bos) {
                    tokens.insert(0, bos);
                }
            }
        }
        if tokens.is_empty() {
            return Err("Text produced zero tokens".into());
        }
        self.kv_memory = None; // frees its graphics memory for this pass
        self.capture = Some(vec![vec![0.0f32; self.hidden_size]; self.num_layers]);
        let result = self.analyze_tokens(&tokens);
        let sums = self.capture.take().unwrap_or_default();
        let nll = result?;
        let n = tokens.len() as f32;
        Ok(TextAnalysis {
            mean_hidden: sums
                .into_iter()
                .map(|layer| layer.into_iter().map(|x| x / n).collect())
                .collect(),
            mean_nll: nll,
            tokens: tokens.len(),
        })
    }

    fn analyze_tokens(&mut self, tokens: &[u32]) -> Result<f32, String> {
        let mut logits = vec![0.0f32; self.vocab_size];
        let mut nll_sum = 0.0f64;
        let mut nll_n = 0usize;
        let mut score_next = |logits: &[f32], next: u32| {
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max + logits.iter().map(|&x| (x - max).exp()).sum::<f32>().ln();
            let Some(&target) = logits.get(next as usize) else {
                return;
            };
            nll_sum += f64::from(lse - target);
            nll_n += 1;
        };
        if let Some(rt) = self.gpu.as_ref() {
            let mut kv = (0..self.num_layers)
                .map(|_| GpuKvCache::new(rt, self.num_kv_heads, self.head_dim, self.context_len))
                .collect::<Result<Vec<_>, _>>()?;
            for (pos, &tok) in tokens.iter().enumerate() {
                self.forward_step_gpu_prof(tok, pos, &mut kv, &mut logits, None)?;
                if let Some(&next) = tokens.get(pos + 1) {
                    score_next(&logits, next);
                }
            }
        } else {
            let mut kv = vec![LayerKvCache::default(); self.num_layers];
            for (pos, &tok) in tokens.iter().enumerate() {
                self.forward_step_cpu(tok, pos, &mut kv, &mut logits)?;
                if let Some(&next) = tokens.get(pos + 1) {
                    score_next(&logits, next);
                }
            }
        }
        Ok(if nll_n == 0 { 0.0 } else { (nll_sum / nll_n as f64) as f32 })
    }

    fn shard_to_catalog_entry(s: &ShardDescriptor) -> Result<ExpertCatalogEntry, String> {
        let w1_offset = s.w1_offset.unwrap_or(0);
        let w1_bytes = s
            .w1_bytes
            .ok_or_else(|| format!("Shard ({}, {}) missing w1_bytes", s.layer, s.expert))?;
        let w3_offset = s.w3_offset.unwrap_or(w1_offset + w1_bytes);
        let w3_bytes = s
            .w3_bytes
            .ok_or_else(|| format!("Shard ({}, {}) missing w3_bytes", s.layer, s.expert))?;
        let w2_offset = s.w2_offset.unwrap_or(w3_offset + w3_bytes);
        let w2_bytes = s
            .w2_bytes
            .ok_or_else(|| format!("Shard ({}, {}) missing w2_bytes", s.layer, s.expert))?;
        let w1_dtype = s
            .w1_dtype
            .as_deref()
            .map(WeightDtype::parse)
            .transpose()?
            .unwrap_or(WeightDtype::Q4K);
        let w3_dtype = s
            .w3_dtype
            .as_deref()
            .map(WeightDtype::parse)
            .transpose()?
            .unwrap_or(WeightDtype::Q4K);
        let w2_dtype = s
            .w2_dtype
            .as_deref()
            .map(WeightDtype::parse)
            .transpose()?
            .unwrap_or(WeightDtype::Q4K);
        Ok(ExpertCatalogEntry {
            offset: s.offset,
            size_bytes: s.size_bytes,
            w1_offset,
            w1_bytes,
            w1_dtype,
            w3_offset,
            w3_bytes,
            w3_dtype,
            w2_offset,
            w2_bytes,
            w2_dtype,
        })
    }

    fn run_matvec_cpu(w: &MatrixWeight, input_host: &[f32], out_host: &mut [f32]) -> Result<(), String> {
        match w {
            MatrixWeight::Cpu {
                bytes,
                dtype,
                rows,
                cols,
            } => {
                let res = matvec_cpu_by_dtype(bytes, *dtype, input_host, *rows, *cols)?;
                out_host[..*rows].copy_from_slice(&res[..*rows]);
                Ok(())
            }
            MatrixWeight::GpuBytes { .. } | MatrixWeight::GpuF32 { .. } => {
                Err("CPU matvec called on GPU-resident MatrixWeight".into())
            }
        }
    }

    fn run_matvec_gpu(
        rt: &TefqGpuRuntime,
        w: &MatrixWeight,
        d_in: &CudaSlice<f32>,
        d_out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), String> {
        match w {
            MatrixWeight::GpuBytes {
                slice,
                dtype,
                rows,
                cols,
            } => rt.matvec_packed_batch(*dtype, slice.as_view(), d_in, d_out, *rows, *cols, n),
            MatrixWeight::GpuF32 { slice, rows, cols } => {
                rt.matvec_f32_into(slice, d_in, d_out, *rows, *cols, n)
            }
            MatrixWeight::Cpu { .. } => Err("GPU matvec called on CPU-resident MatrixWeight".into()),
        }
    }

    fn run_gpu_pack_accum(
        rt: &TefqGpuRuntime,
        scratch: &mut TefqGpuScratch,
        entry: &ExpertCatalogEntry,
        pack: Option<&CudaSlice<u8>>,
        stage_slot: usize,
        prob: f32,
        dims: (usize, usize),
    ) -> Result<(), String> {
        let (hidden_size, intermediate_size) = dims;
        let pack_ref = pack.unwrap_or(&scratch.d_stage_slots[stage_slot]);
        let w1_view = pack_ref.slice(entry.w1_offset..entry.w1_offset + entry.w1_bytes);
        let w3_view = pack_ref.slice(entry.w3_offset..entry.w3_offset + entry.w3_bytes);
        let w2_view = pack_ref.slice(entry.w2_offset..entry.w2_offset + entry.w2_bytes);

        if entry.has_fused_kernel() {
            rt.fused_swiglu_into_accum(
                FusedSwigluArgs {
                    w1_weights: w1_view,
                    w3_weights: w3_view,
                    w2_weights: w2_view,
                    input: &scratch.one.d_in_hidden,
                    hidden_dim: hidden_size,
                    inter_dim: intermediate_size,
                    w2_is_q6k: entry.w2_dtype == WeightDtype::Q6K,
                },
                &mut scratch.d_ffn_accum,
                &mut scratch.d_inter,
                prob,
            )
        } else {
            rt.matvec_packed_batch(
                entry.w1_dtype,
                w1_view,
                &scratch.one.d_in_hidden,
                &mut scratch.d_inter,
                intermediate_size,
                hidden_size,
                1,
            )?;
            rt.matvec_packed_batch(
                entry.w3_dtype,
                w3_view,
                &scratch.one.d_in_hidden,
                &mut scratch.d_inter_up,
                intermediate_size,
                hidden_size,
                1,
            )?;
            rt.silu_mul_f32_inplace(
                &mut scratch.d_inter,
                &scratch.d_inter_up,
                intermediate_size,
            )?;
            rt.matvec_packed_batch(
                entry.w2_dtype,
                w2_view,
                &scratch.d_inter,
                &mut scratch.d_exp_out,
                hidden_size,
                intermediate_size,
                1,
            )?;
            rt.axpy_f32_inplace(
                &mut scratch.d_ffn_accum,
                &scratch.d_exp_out,
                prob,
                hidden_size,
            )
        }
    }

    fn run_cpu_pack_accum(
        pack: &[u8],
        entry: &ExpertCatalogEntry,
        host_in: &[f32],
        prob: f32,
        hidden_size: usize,
        intermediate_size: usize,
        ffn_cpu_accum: &mut [f32],
    ) -> Result<(), String> {
        let w1_slice = &pack[entry.w1_offset..entry.w1_offset + entry.w1_bytes];
        let w3_slice = &pack[entry.w3_offset..entry.w3_offset + entry.w3_bytes];
        let w2_slice = &pack[entry.w2_offset..entry.w2_offset + entry.w2_bytes];
        let mut gate = matvec_cpu_by_dtype(
            w1_slice,
            entry.w1_dtype,
            host_in,
            intermediate_size,
            hidden_size,
        )?;
        let up = matvec_cpu_by_dtype(
            w3_slice,
            entry.w3_dtype,
            host_in,
            intermediate_size,
            hidden_size,
        )?;
        for (g, u) in gate.iter_mut().zip(up.iter()) {
            let silu = *g / (1.0f32 + (-*g).exp());
            *g = silu * *u;
        }
        let exp_out = matvec_cpu_by_dtype(
            w2_slice,
            entry.w2_dtype,
            &gate,
            hidden_size,
            intermediate_size,
        )?;
        for d in 0..hidden_size {
            ffn_cpu_accum[d] += prob * exp_out[d];
        }
        Ok(())
    }

    fn run_expert_accum(
        &mut self,
        layer: usize,
        expert: usize,
        prob: f32,
        input_host: Option<&[f32]>,
        ffn_cpu_accum: &mut [f32],
    ) -> Result<bool, String> {
        let entry = self
            .store
            .catalog_entry(layer, expert)
            .ok_or_else(|| format!("Expert ({layer}, {expert}) missing from catalog"))?
            .clone();

        if self.gpu.is_some() {
            let loc = self
                .store
                .prepare_expert_for_gpu(layer, expert, self.gpu.as_ref())?;
            let rt = self
                .gpu
                .as_ref()
                .ok_or_else(|| "GPU runtime missing".to_string())?;
            let scratch = self
                .gpu_scratch
                .as_mut()
                .ok_or_else(|| "GPU scratch missing".to_string())?;
            match loc {
                ExpertLocation::Hot => {
                    let cached = self
                        .store
                        .hot_expert(layer, expert)
                        .ok_or_else(|| format!("Expert ({layer}, {expert}) missing from HOT cache"))?;
                    let CachedExpert::Gpu { pack, .. } = cached else {
                        return Err("Expected GPU CachedExpert in HOT cache".into());
                    };
                    Self::run_gpu_pack_accum(
                        rt,
                        scratch,
                        &entry,
                        Some(pack),
                        0,
                        prob,
                        (self.hidden_size, self.intermediate_size),
                    )?;
                }
                ExpertLocation::Warm => {
                    let warm_bytes = self
                        .store
                        .warm_pack(layer, expert)
                        .ok_or_else(|| format!("Expert ({layer}, {expert}) missing from WARM cache"))?;
                    rt.upload_u8_into(warm_bytes, &mut scratch.d_stage_slots[0])?;
                    Self::run_gpu_pack_accum(
                        rt,
                        scratch,
                        &entry,
                        None,
                        0,
                        prob,
                        (self.hidden_size, self.intermediate_size),
                    )?;
                }
            }
            return Ok(true);
        }

        self.store
            .ensure_expert_hot(layer, expert, None)?;
        let cached = self
            .store
            .hot_expert(layer, expert)
            .ok_or_else(|| format!("Expert ({layer}, {expert}) missing from HOT cache"))?;

        match cached {
            CachedExpert::Gpu { .. } => Err("Unexpected GPU CachedExpert on CPU path".into()),
            CachedExpert::CpuPack(pack) => {
                let host_in = match input_host {
                    Some(slice) => slice,
                    None => {
                        return Err("CPU expert pack encountered without host input slice".into());
                    }
                };
                Self::run_cpu_pack_accum(
                    pack,
                    &entry,
                    host_in,
                    prob,
                    self.hidden_size,
                    self.intermediate_size,
                    ffn_cpu_accum,
                )?;
                Ok(false)
            }
        }
    }

    fn embed_token(&self, token_id: u32) -> Result<Vec<f32>, String> {
        let tok_idx = token_id as usize;
        if tok_idx >= self.vocab_size {
            return Err(format!("Token ID {tok_idx} out of vocab range {}", self.vocab_size));
        }
        let embd_start = tok_idx * self.token_embd_row_bytes;
        let embd_end = embd_start + self.token_embd_row_bytes;
        dequantize_embedding_row(
            &self.token_embd_bytes[embd_start..embd_end],
            self.token_embd_dtype,
            self.hidden_size,
        )
    }

    fn select_top_k_into(
        &self,
        router_logits: &[f32],
        probs: &mut Vec<f32>,
        ranked: &mut Vec<(usize, f32)>,
    ) {
        let mut max_r = f32::NEG_INFINITY;
        for &r in router_logits {
            if r > max_r {
                max_r = r;
            }
        }
        let mut sum_r = 0.0f32;
        probs.resize(self.num_experts, 0.0);
        for (p, &r) in probs.iter_mut().zip(router_logits.iter()) {
            let e = (r - max_r).exp();
            *p = e;
            sum_r += e;
        }
        let denom = sum_r.max(1e-9);
        ranked.clear();
        for (idx, p) in probs.iter_mut().enumerate() {
            *p /= denom;
            ranked.push((idx, *p));
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(self.top_k);
        renormalize_topk_probs(ranked, self.spec.norm_topk_prob);
    }

    fn select_top_k(&self, router_logits: &[f32]) -> Vec<(usize, f32)> {
        let mut probs = Vec::with_capacity(self.num_experts);
        let mut ranked = Vec::with_capacity(self.num_experts);
        self.select_top_k_into(router_logits, &mut probs, &mut ranked);
        ranked
    }

    fn scratch_dims(&self) -> ScratchDims {
        ScratchDims {
            hidden_size: self.hidden_size,
            q_dim: self.num_heads * self.head_dim,
            kv_dim: self.num_kv_heads * self.head_dim,
            intermediate_size: self.intermediate_size,
            num_experts: self.num_experts,
            vocab_size: self.vocab_size,
            max_expert_bytes: 0,
        }
    }

    /// One layer's attention for the tokens in `d_h`, one per entry of `rope` (its position), with the
    /// residual add; then the FFN norm (left in `d_in_hidden`) and the router logits. Works on `many`,
    /// or on the single-token buffers.
    fn gpu_attention(&mut self, l: usize, kv_cache: &mut GpuKvCache, rope: &[[usize; 3]], sections: [usize; 3], many: Option<&mut TokenBufs>) -> Result<(), String> {
        let n = rope.len();
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let rt = self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?;
        let b = match many {
            Some(b) => b,
            None => &mut self.gpu_scratch.as_mut().ok_or_else(|| "GPU scratch missing".to_string())?.one,
        };
        if b.d_h.len() < n * self.hidden_size {
            return Err(format!("{n} tokens do not fit the attention buffers"));
        }
        let layer = &self.layers[l];
        let on_gpu = |w: &'static str| move || format!("Layer {l} missing GPU {w}");
        let d_attn_norm = layer.attn_norm_gpu.as_ref().ok_or_else(on_gpu("attn_norm"))?;
        let d_ffn_norm = layer.ffn_norm_gpu.as_ref().ok_or_else(on_gpu("ffn_norm"))?;
        let d_gate_inp = layer.ffn_gate_inp_gpu.as_ref().ok_or_else(on_gpu("ffn_gate_inp"))?;

        rt.rms_norm_f32_into(&mut b.d_in_hidden, &b.d_h, d_attn_norm, n, self.hidden_size, self.rms_eps)?;
        Self::run_matvec_gpu(rt, &layer.attn_q, &b.d_in_hidden, &mut b.d_q, n)?;
        Self::run_matvec_gpu(rt, &layer.attn_k, &b.d_in_hidden, &mut b.d_k, n)?;
        Self::run_matvec_gpu(rt, &layer.attn_v, &b.d_in_hidden, &mut b.d_v, n)?;

        if let Some(d_qn) = layer.attn_q_norm_gpu.as_ref() {
            let (vecs, dim) = if layer.attn_q_norm_per_head { (self.num_heads, self.head_dim) } else { (1, q_dim) };
            rt.rms_norm_f32_inplace(&mut b.d_q, d_qn, n * vecs, dim, self.rms_eps)?;
        }
        if let Some(d_kn) = layer.attn_k_norm_gpu.as_ref() {
            let (vecs, dim) = if layer.attn_k_norm_per_head { (self.num_kv_heads, self.head_dim) } else { (1, kv_dim) };
            rt.rms_norm_f32_inplace(&mut b.d_k, d_kn, n * vecs, dim, self.rms_eps)?;
        }

        let first = rope[0][0];
        if rope.iter().enumerate().all(|(i, &p)| p == [first + i; 3]) {
            rt.rope_neox_f32_batch(&mut b.d_q, self.num_heads, self.head_dim, first, None, self.rope_theta, n)?;
            rt.rope_neox_f32_batch(&mut b.d_k, self.num_kv_heads, self.head_dim, first, None, self.rope_theta, n)?;
        } else {
            let table = rt.compute_stream().clone_htod(&mrope_table(rope, sections, self.head_dim)).map_err(|e| e.to_string())?;
            rt.rope_neox_f32_batch(&mut b.d_q, self.num_heads, self.head_dim, 0, Some(&table), self.rope_theta, n)?;
            rt.rope_neox_f32_batch(&mut b.d_k, self.num_kv_heads, self.head_dim, 0, Some(&table), self.rope_theta, n)?;
        }

        if kv_cache.len + n > kv_cache.cap {
            // All layers grow alike. Windows may move memory to slow RAM instead of saying the card is
            // full, so the experts make room before that.
            let need = kv_cache.growth_bytes(n) * self.num_layers;
            if need > self.kv_room {
                self.store.lend_gpu_memory(need - self.kv_room, rt)?;
                self.kv_room = need;
            }
        }
        if let Err(e) = kv_cache.append(rt, &b.d_k, &b.d_v, n) {
            // Another program took graphics memory since the start: give up some cached experts, try once more.
            if !e.contains("OUT_OF_MEMORY") {
                return Err(e);
            }
            self.store.free_gpu_memory(kv_cache.growth_bytes(n) * self.num_layers, rt)?;
            kv_cache.append(rt, &b.d_k, &b.d_v, n)?;
        }
        rt.attn_gqa_f16_batch(
            &mut b.d_attn_out,
            &b.d_q,
            &kv_cache.k,
            &kv_cache.v,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            kv_cache.len - n + 1,
            kv_cache.cap,
            scale,
            n,
        )?;

        Self::run_matvec_gpu(rt, &layer.attn_output, &b.d_attn_out, &mut b.d_o, n)?;
        rt.axpy_f32_inplace(&mut b.d_h, &b.d_o, 1.0, n * self.hidden_size)?;
        rt.rms_norm_f32_into(&mut b.d_in_hidden, &b.d_h, d_ffn_norm, n, self.hidden_size, self.rms_eps)?;
        rt.matvec_f32_into(d_gate_inp, &b.d_in_hidden, &mut b.d_router_logits, self.num_experts, self.hidden_size, n)
    }

    /// Adds the experts' sum (`d_ffn_accum`) to `d_h`, then the DeepStack row, steering and capture.
    fn gpu_finish_layer(&mut self, l: usize, deepstack: Option<&Vec<f32>>) -> Result<(), String> {
        let rt = self
            .gpu
            .as_ref()
            .ok_or_else(|| "GPU runtime missing".to_string())?;
        let scratch = self
            .gpu_scratch
            .as_mut()
            .ok_or_else(|| "GPU scratch missing".to_string())?;
        rt.axpy_f32_inplace(&mut scratch.one.d_h, &scratch.d_ffn_accum, 1.0, self.hidden_size)?;
        if let Some(row) = deepstack {
            rt.upload_f32_into(row, &mut scratch.one.d_o)?;
            rt.axpy_f32_inplace(&mut scratch.one.d_h, &scratch.one.d_o, 1.0, self.hidden_size)?;
        }
        // Shree steering: d_o is free again here (attention output was already added).
        for s in self.steering.iter().filter(|s| s.layer == l) {
            let scale = if s.floor.is_some() {
                let mut h_host = vec![0.0f32; self.hidden_size];
                rt.download_f32_into(&scratch.one.d_h, &mut h_host)?;
                s.push_scale(&h_host)
            } else {
                1.0
            };
            if scale > 0.0 {
                rt.upload_f32_into(&s.delta, &mut scratch.one.d_o)?;
                rt.axpy_f32_inplace(&mut scratch.one.d_h, &scratch.one.d_o, scale, self.hidden_size)?;
            }
        }
        if let Some(capture) = self.capture.as_mut() {
            let mut h_host = vec![0.0f32; self.hidden_size];
            rt.download_f32_into(&scratch.one.d_h, &mut h_host)?;
            for (acc, x) in capture[l].iter_mut().zip(&h_host) {
                *acc += x;
            }
        }
        Ok(())
    }

    /// Output norm and LM head for the token in `d_h`.
    fn gpu_logits(&mut self, logits_out: &mut [f32]) -> Result<(), String> {
        let rt = self
            .gpu
            .as_ref()
            .ok_or_else(|| "GPU runtime missing".to_string())?;
        let scratch = self
            .gpu_scratch
            .as_mut()
            .ok_or_else(|| "GPU scratch missing".to_string())?;
        let d_out_norm = self
            .output_norm_gpu
            .as_ref()
            .ok_or_else(|| "Missing GPU output_norm".to_string())?;
        rt.rms_norm_f32_into(
            &mut scratch.one.d_in_hidden,
            &scratch.one.d_h,
            d_out_norm,
            1,
            self.hidden_size,
            self.rms_eps,
        )?;
        Self::run_matvec_gpu(
            rt,
            &self.output_weight,
            &scratch.one.d_in_hidden,
            &mut scratch.d_logits_vocab,
            1,
        )?;
        rt.download_f32_into(&scratch.d_logits_vocab, &mut logits_out[..self.vocab_size])
    }

    fn upload_h(&mut self, h: &[f32]) -> Result<(), String> {
        let rt = self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?;
        let scratch = self.gpu_scratch.as_mut().ok_or_else(|| "GPU scratch missing".to_string())?;
        rt.upload_f32_into(h, &mut scratch.one.d_h)
    }

    fn forward_step_gpu_prof(
        &mut self,
        token_id: u32,
        pos: usize,
        kv_caches: &mut [GpuKvCache],
        logits_out: &mut [f32],
        mut prof: Option<StepProfTuple<'_>>,
    ) -> Result<(), String> {
        let step = self.step.take();
        let h_init = match step.as_ref().and_then(|s| s.embed.clone()) {
            Some(e) => e,
            None => self.embed_token(token_id)?,
        };
        let rope = step.as_ref().map_or([pos; 3], |s| s.rope);
        let sections = step.as_ref().map_or([0; 3], |s| s.sections);
        let mut router_logits = vec![0.0f32; self.num_experts];
        let mut router_probs = Vec::with_capacity(self.num_experts);
        let mut ranked = Vec::with_capacity(self.num_experts);
        let mut cold_ids = Vec::with_capacity(self.top_k);
        let mut expert_locs: Vec<Option<usize>> = Vec::with_capacity(self.top_k);
        let mut staged: Vec<(usize, f32, usize)> = Vec::with_capacity(self.top_k);
        self.upload_h(&h_init)?;

        for (l, kv_cache) in kv_caches.iter_mut().enumerate().take(self.num_layers) {
            let t_d = Instant::now();
            self.gpu_attention(l, kv_cache, &[rope], sections, None)?;
            {
                let rt = self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?;
                let scratch = self.gpu_scratch.as_mut().ok_or_else(|| "GPU scratch missing".to_string())?;
                rt.download_f32_into(&scratch.one.d_router_logits, &mut router_logits)?;
                rt.zero_f32(&mut scratch.d_ffn_accum)?;
            }
            if let Some(ref mut p) = prof {
                *p.1 += t_d.elapsed().as_nanos() as u64;
            }

            let t_s = Instant::now();
            self.select_top_k_into(&router_logits, &mut router_probs, &mut ranked);
            if let Some(ref mut p) = prof {
                for &(eid, _) in &ranked {
                    *p.0.entry((l, eid)).or_insert(0) += 1;
                }
            }
            cold_ids.clear();
            for &(eid, _) in &ranked {
                if !self.store.contains_hot(l, eid) && !self.store.contains_warm(l, eid) {
                    cold_ids.push(eid as u32);
                }
            }
            if !cold_ids.is_empty() {
                self.store.prefetch_to_warm(l, &cold_ids)?;
            }
            if let Some(ref mut p) = prof {
                *p.2 += t_s.elapsed().as_nanos() as u64;
            }

            let t_e = Instant::now();
            // The card works on the experts at hand while the disk reads the others.
            ranked.sort_by_key(|&(eid, _)| cold_ids.contains(&(eid as u32)));
            let mut warm_slot = 0usize;
            let at_hand = ranked.len() - cold_ids.len();
            for (part, from_disk) in [(&ranked[..at_hand], false), (&ranked[at_hand..], true)] {
                if from_disk {
                    self.store.finish_prefetch()?;
                }
                expert_locs.clear();
                for &(eid, _) in part {
                    let loc = self.store.prepare_expert_for_gpu(l, eid, self.gpu.as_ref())?;
                    match loc {
                        ExpertLocation::Hot => expert_locs.push(None),
                        ExpertLocation::Warm => {
                            let slot = warm_slot;
                            warm_slot += 1;
                            if slot < STAGE_SLOTS {
                                let rt = self
                                    .gpu
                                    .as_ref()
                                    .ok_or_else(|| "GPU runtime missing".to_string())?;
                                let scratch = self
                                    .gpu_scratch
                                    .as_mut()
                                    .ok_or_else(|| "GPU scratch missing".to_string())?;
                                let warm_bytes = self
                                    .store
                                    .warm_pack(l, eid)
                                    .ok_or_else(|| format!("Expert ({l}, {eid}) missing from WARM cache"))?;
                                rt.upload_u8_into_slot_async(
                                    warm_bytes,
                                    &mut scratch.d_stage_slots[slot],
                                    slot,
                                )?;
                                expert_locs.push(Some(slot));
                            } else {
                                expert_locs.push(Some(usize::MAX));
                            }
                        }
                    }
                }

                // Execute all HOT experts first on `compute` so they overlap with `transfer` H2D DMAs.
                for (&(eid, prob), &slot_opt) in part.iter().zip(expert_locs.iter()) {
                    if let Some(slot) = slot_opt {
                        staged.push((eid, prob, slot));
                        continue;
                    }
                    // Placing a later expert of this step may have pushed this one out of a small HOT tier.
                    if !self.store.contains_hot(l, eid) {
                        self.store.ensure_expert_hot(l, eid, self.gpu.as_ref())?;
                    }
                    let entry = self
                        .store
                        .catalog_entry(l, eid)
                        .ok_or_else(|| format!("Expert ({l}, {eid}) missing from catalog"))?
                        .clone();
                    let rt = self
                        .gpu
                        .as_ref()
                        .ok_or_else(|| "GPU runtime missing".to_string())?;
                    let scratch = self
                        .gpu_scratch
                        .as_mut()
                        .ok_or_else(|| "GPU scratch missing".to_string())?;
                    let cached = self
                        .store
                        .hot_expert(l, eid)
                        .ok_or_else(|| format!("Expert ({l}, {eid}) missing from HOT cache"))?;
                    let CachedExpert::Gpu { pack, .. } = cached else {
                        return Err("Expected GPU CachedExpert in HOT cache".into());
                    };
                    Self::run_gpu_pack_accum(
                        rt,
                        scratch,
                        &entry,
                        Some(pack),
                        0,
                        prob,
                        (self.hidden_size, self.intermediate_size),
                    )?;
                }
            }

            if warm_slot > 0 {
                let rt = self
                    .gpu
                    .as_ref()
                    .ok_or_else(|| "GPU runtime missing".to_string())?;
                rt.synchronize_transfer()?;
                for (eid, prob, slot) in staged.drain(..) {
                    let entry = self
                        .store
                        .catalog_entry(l, eid)
                        .ok_or_else(|| format!("Expert ({l}, {eid}) missing from catalog"))?
                        .clone();
                    let scratch = self
                        .gpu_scratch
                        .as_mut()
                        .ok_or_else(|| "GPU scratch missing".to_string())?;
                    if slot < STAGE_SLOTS {
                        Self::run_gpu_pack_accum(
                            rt,
                            scratch,
                            &entry,
                            None,
                            slot,
                            prob,
                            (self.hidden_size, self.intermediate_size),
                        )?;
                    } else {
                        let warm_bytes = self
                            .store
                            .warm_pack(l, eid)
                            .ok_or_else(|| format!("Expert ({l}, {eid}) missing from WARM cache"))?;
                        rt.upload_u8_into(warm_bytes, &mut scratch.d_stage_slots[0])?;
                        Self::run_gpu_pack_accum(
                            rt,
                            scratch,
                            &entry,
                            None,
                            0,
                            prob,
                            (self.hidden_size, self.intermediate_size),
                        )?;
                    }
                }
            }

            self.gpu_finish_layer(l, step.as_ref().and_then(|s| s.deepstack.get(l)))?;
            if let Some(ref mut p) = prof {
                *p.3 += t_e.elapsed().as_nanos() as u64;
            }
        }

        let t_l = Instant::now();
        let r = self.gpu_logits(logits_out);
        if let Some(ref mut p) = prof {
            *p.4 += t_l.elapsed().as_nanos() as u64;
        }
        r
    }

    /// Reads the part of `tokens` that `kv` does not hold yet, in chunks, layer by layer. A chunk's
    /// attention runs for many tokens at once (each sees only earlier ones); then every expert the
    /// chunk routed to is loaded once and run for all of its tokens. Everything but the routing stays
    /// on the card. Logits come from the last prompt token only.
    #[allow(clippy::too_many_arguments)]
    fn prefill_gpu(
        &mut self,
        tokens: &[u32],
        mm: Option<&MmPrompt>,
        kv: &mut [GpuKvCache],
        logits_out: &mut [f32],
        chunk_len: usize,
        keep_going: &mut dyn FnMut() -> bool,
        times: &mut PrefillTimes,
    ) -> Result<(), String> {
        let hidden = self.hidden_size;
        let done = kv.first().map_or(0, |c| c.len);
        let todo = tokens.get(done..).filter(|t| !t.is_empty()).ok_or("nothing to read in the prompt")?;
        let cap = chunk_len.min(todo.len());
        let dims = self.scratch_dims();
        let rt = self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?;
        let mut bufs = match PrefillBufs::new(rt, &dims, cap, self.top_k) {
            Err(e) if e.contains("OUT_OF_MEMORY") => {
                self.store.free_gpu_memory(PrefillBufs::bytes(&dims, cap, self.top_k), rt)?;
                PrefillBufs::new(rt, &dims, cap, self.top_k)?
            }
            b => b?,
        };
        let mut routes = vec![0.0f32; bufs.routes.len()];
        let (mut probs, mut ranked) = (Vec::with_capacity(self.num_experts), Vec::with_capacity(self.num_experts));
        for (c, chunk) in todo.chunks(chunk_len).enumerate() {
            let first = done + c * chunk_len;
            let n = chunk.len();
            let steps: Vec<Option<StepInput>> = (0..n).map(|i| mm.map(|m| m.step_at(first + i))).collect();
            let rope: Vec<[usize; 3]> = (0..n).map(|i| steps[i].as_ref().map_or([first + i; 3], |s| s.rope)).collect();
            let sections = mm.map_or([0; 3], |m| m.sections);
            let mut hs = Vec::with_capacity(n * hidden);
            for (&tok, s) in chunk.iter().zip(&steps) {
                match s.as_ref().and_then(|s| s.embed.as_ref()) {
                    Some(e) => hs.extend_from_slice(e),
                    None => hs.extend(self.embed_token(tok)?),
                }
            }
            self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?.upload_f32_into(&hs, &mut bufs.hs)?;

            for (l, kv_cache) in kv.iter_mut().enumerate().take(self.num_layers) {
                if !keep_going() {
                    return Err("Generation cancelled by client".into());
                }
                let t = Instant::now();
                for (b, pos) in rope.chunks(ATTENTION_BATCH).enumerate() {
                    let (row, len) = (b * ATTENTION_BATCH, pos.len());
                    let rt = self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?;
                    copy_rows(rt, &bufs.hs, row * hidden, &mut bufs.many.d_h, 0, len * hidden)?;
                    self.gpu_attention(l, kv_cache, pos, sections, Some(&mut bufs.many))?;
                    let rt = self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?;
                    copy_rows(rt, &bufs.many.d_h, 0, &mut bufs.hs, row * hidden, len * hidden)?;
                    copy_rows(rt, &bufs.many.d_in_hidden, 0, &mut bufs.xs, row * hidden, len * hidden)?;
                    copy_rows(rt, &bufs.many.d_router_logits, 0, &mut bufs.routes, row * self.num_experts, len * self.num_experts)?;
                }
                let rt = self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?;
                rt.download_f32_into(&bufs.routes, &mut routes)?;
                times.dense_ns += t.elapsed().as_nanos() as u64;
                rt.zero_f32(&mut bufs.acc)?;

                // Each expert with the tokens (and weights) that chose it.
                let mut users: std::collections::BTreeMap<usize, Vec<(u32, f32)>> = std::collections::BTreeMap::new();
                for (t, logits) in routes.chunks_exact(self.num_experts).take(n).enumerate() {
                    self.select_top_k_into(logits, &mut probs, &mut ranked);
                    for &(e, p) in &ranked {
                        users.entry(e).or_default().push((t as u32, p));
                    }
                }
                let ids: Vec<u32> = users.values().flatten().map(|u| u.0).collect();
                let alphas: Vec<f32> = users.values().flatten().map(|u| u.1).collect();
                rt.compute_stream().memcpy_htod(&ids, &mut bufs.ids).map_err(|e| e.to_string())?;
                rt.upload_f32_into(&alphas, &mut bufs.alphas)?;

                let experts: Vec<(usize, usize)> = users.iter().map(|(&e, u)| (e, u.len())).collect();
                let mut at = 0usize;
                let mut hot_runs: Vec<(usize, std::ops::Range<usize>)> = Vec::with_capacity(STAGE_SLOTS);
                let mut staged_runs: Vec<(usize, usize, std::ops::Range<usize>)> = Vec::with_capacity(STAGE_SLOTS);
                for (g, group) in experts.chunks(STAGE_SLOTS).enumerate() {
                    // The last group's uploads must be over before their staging memory is written again.
                    self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?.synchronize_transfer()?;
                    let t = Instant::now();
                    self.store.finish_prefetch()?;
                    let cold = |s: &FourTierExpertStore, group: &[(usize, usize)]| -> Vec<u32> {
                        group.iter().filter(|&&(e, _)| !s.contains_hot(l, e) && !s.contains_warm(l, e)).map(|&(e, _)| e as u32).collect()
                    };
                    let missing = cold(&self.store, group);
                    self.store.stage_cold_experts_to_warm_batch(l, &missing)?;
                    // The disk fetches the next group while the card works on this one.
                    if let Some(next) = experts.chunks(STAGE_SLOTS).nth(g + 1) {
                        let missing = cold(&self.store, next);
                        self.store.prefetch_to_warm(l, &missing)?;
                    }
                    times.stage_ns += t.elapsed().as_nanos() as u64;
                    let t = Instant::now();
                    hot_runs.clear();
                    staged_runs.clear();
                    for (slot, &(eid, uses)) in group.iter().enumerate() {
                        let range = at..at + uses;
                        at += uses;
                        self.store.record_uses(l, eid, range.len() - 1);
                        match self.store.prepare_expert_for_gpu(l, eid, self.gpu.as_ref())? {
                            ExpertLocation::Hot => hot_runs.push((eid, range)),
                            ExpertLocation::Warm => {
                                let rt = self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?;
                                let scratch = self.gpu_scratch.as_mut().ok_or_else(|| "GPU scratch missing".to_string())?;
                                let bytes = self.store.warm_pack(l, eid).ok_or_else(|| format!("Expert ({l}, {eid}) missing from WARM cache"))?;
                                rt.upload_u8_into_slot_async(bytes, &mut scratch.d_stage_slots[slot], slot)?;
                                staged_runs.push((eid, slot, range));
                            }
                        }
                    }
                    // Execute HOT experts on `compute` first to overlap with queued `transfer` H2D DMAs.
                    for (eid, range) in hot_runs.drain(..) {
                        if !self.store.contains_hot(l, eid) {
                            self.store.ensure_expert_hot(l, eid, self.gpu.as_ref())?;
                        }
                        self.run_prepared_expert_for_tokens(l, eid, true, 0, range, &ids, &alphas, &mut bufs)?;
                    }
                    if !staged_runs.is_empty() {
                        // `transfer` H2D writes to `d_stage_slots` must finish before `compute` kernels read them.
                        self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?.synchronize_transfer()?;
                        for (eid, slot, range) in staged_runs.drain(..) {
                            self.run_prepared_expert_for_tokens(l, eid, false, slot, range, &ids, &alphas, &mut bufs)?;
                        }
                    }
                    times.expert_ns += t.elapsed().as_nanos() as u64;
                }

                // Steering, capture and DeepStack work token by token; plain text adds everything at once.
                let by_token = self.capture.is_some()
                    || self.steering.iter().any(|s| s.layer == l)
                    || steps.iter().flatten().any(|s| s.deepstack.get(l).is_some());
                if by_token {
                    for (t, step) in steps.iter().enumerate() {
                        {
                            let rt = self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?;
                            let scratch = self.gpu_scratch.as_mut().ok_or_else(|| "GPU scratch missing".to_string())?;
                            copy_rows(rt, &bufs.hs, t * hidden, &mut scratch.one.d_h, 0, hidden)?;
                            copy_rows(rt, &bufs.acc, t * hidden, &mut scratch.d_ffn_accum, 0, hidden)?;
                        }
                        self.gpu_finish_layer(l, step.as_ref().and_then(|s| s.deepstack.get(l)))?;
                        let rt = self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?;
                        let scratch = self.gpu_scratch.as_ref().ok_or_else(|| "GPU scratch missing".to_string())?;
                        copy_rows(rt, &scratch.one.d_h, 0, &mut bufs.hs, t * hidden, hidden)?;
                    }
                } else {
                    let rt = self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?;
                    rt.axpy_f32_inplace(&mut bufs.hs, &bufs.acc, 1.0, n * hidden)?;
                }
            }
            if first + n == tokens.len() {
                {
                    let rt = self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?;
                    let scratch = self.gpu_scratch.as_mut().ok_or_else(|| "GPU scratch missing".to_string())?;
                    copy_rows(rt, &bufs.hs, (n - 1) * hidden, &mut scratch.one.d_h, 0, hidden)?;
                }
                let t = Instant::now();
                self.gpu_logits(logits_out)?;
                times.logits_ns += t.elapsed().as_nanos() as u64;
            }
        }
        Ok(())
    }

    /// Adds one prepared expert's output to `bufs.acc` for the tokens at `range` of `ids`/`alphas`.
    #[allow(clippy::too_many_arguments)]
    fn run_prepared_expert_for_tokens(
        &mut self,
        l: usize,
        eid: usize,
        is_hot: bool,
        slot: usize,
        range: std::ops::Range<usize>,
        ids: &[u32],
        alphas: &[f32],
        bufs: &mut PrefillBufs,
    ) -> Result<(), String> {
        let hidden = self.hidden_size;
        let entry = self.store.catalog_entry(l, eid).ok_or_else(|| format!("Expert ({l}, {eid}) missing from catalog"))?.clone();
        let rt = self.gpu.as_ref().ok_or_else(|| "GPU runtime missing".to_string())?;
        let scratch = self.gpu_scratch.as_mut().ok_or_else(|| "GPU scratch missing".to_string())?;
        let hot = if is_hot {
            match self.store.hot_expert(l, eid) {
                Some(CachedExpert::Gpu { pack, .. }) => Some(pack),
                _ => return Err(format!("Expert ({l}, {eid}) missing from HOT cache")),
            }
        } else {
            None
        };
        if entry.has_fused_kernel() {
            let pack = hot.unwrap_or(&scratch.d_stage_slots[slot]);
            return rt.fused_swiglu_batch_accum(
                FusedSwigluArgs {
                    w1_weights: pack.slice(entry.w1_offset..entry.w1_offset + entry.w1_bytes),
                    w3_weights: pack.slice(entry.w3_offset..entry.w3_offset + entry.w3_bytes),
                    w2_weights: pack.slice(entry.w2_offset..entry.w2_offset + entry.w2_bytes),
                    input: &bufs.xs,
                    hidden_dim: hidden,
                    inter_dim: self.intermediate_size,
                    w2_is_q6k: entry.w2_dtype == WeightDtype::Q6K,
                },
                bufs.ids.slice(range.clone()),
                bufs.alphas.slice(range),
                &mut bufs.acc,
                &mut bufs.inter,
            );
        }
        for i in range {
            let row = ids[i] as usize * hidden;
            copy_rows(rt, &bufs.xs, row, &mut scratch.one.d_in_hidden, 0, hidden)?;
            copy_rows(rt, &bufs.acc, row, &mut scratch.d_ffn_accum, 0, hidden)?;
            Self::run_gpu_pack_accum(rt, scratch, &entry, hot, slot, alphas[i], (hidden, self.intermediate_size))?;
            copy_rows(rt, &scratch.d_ffn_accum, 0, &mut bufs.acc, row, hidden)?;
        }
        Ok(())
    }

    fn forward_step_cpu(
        &mut self,
        token_id: u32,
        pos: usize,
        kv_caches: &mut [LayerKvCache],
        logits_out: &mut [f32],
    ) -> Result<(), String> {
        let step = self.step.take();
        let mut h = match step.as_ref().and_then(|s| s.embed.clone()) {
            Some(e) => e,
            None => self.embed_token(token_id)?,
        };
        let rope = step.as_ref().map_or([pos; 3], |s| s.rope);
        let sections = step.as_ref().map_or([0; 3], |s| s.sections);
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let mut h_norm = vec![0.0f32; self.hidden_size];
        let mut router_logits = vec![0.0f32; self.num_experts];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut o_proj = vec![0.0f32; self.hidden_size];
        let mut ffn_out = vec![0.0f32; self.hidden_size];
        let mut scores = Vec::new();
        let q_heads_per_kv = self.num_heads / self.num_kv_heads.max(1);
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        for (l, kv_cache) in kv_caches.iter_mut().enumerate().take(self.num_layers) {
            rms_norm_slice(&h, &self.layers[l].attn_norm_cpu, self.rms_eps, &mut h_norm);

            Self::run_matvec_cpu(&self.layers[l].attn_q, &h_norm, &mut q)?;
            Self::run_matvec_cpu(&self.layers[l].attn_k, &h_norm, &mut k)?;
            Self::run_matvec_cpu(&self.layers[l].attn_v, &h_norm, &mut v)?;

            if let Some(qn) = &self.layers[l].attn_q_norm_cpu {
                apply_pre_rope_qk_norm(&mut q, qn, self.head_dim, self.rms_eps)?;
            }
            if let Some(kn) = &self.layers[l].attn_k_norm_cpu {
                apply_pre_rope_qk_norm(&mut k, kn, self.head_dim, self.rms_eps)?;
            }

            apply_mrope(&mut q, &mut k, rope, sections, self.num_heads, self.num_kv_heads, self.head_dim, self.rope_theta);

            kv_cache.keys.push(k.clone());
            kv_cache.values.push(v.clone());

            let seq_len = kv_cache.keys.len();
            attn_out.fill(0.0);
            scores.resize(seq_len, 0.0);

            for head in 0..self.num_heads {
                let kv_head = head / q_heads_per_kv;
                let q_head = &q[head * self.head_dim..(head + 1) * self.head_dim];
                let mut max_score = f32::NEG_INFINITY;
                for (t, cached_k) in kv_cache.keys.iter().enumerate() {
                    let k_head = &cached_k[kv_head * self.head_dim..(kv_head + 1) * self.head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..self.head_dim {
                        dot += q_head[d] * k_head[d];
                    }
                    let s = dot * scale;
                    scores[t] = s;
                    if s > max_score {
                        max_score = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    let e = (*s - max_score).exp();
                    *s = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0f32 / sum_exp.max(1e-9);
                let out_head = &mut attn_out[head * self.head_dim..(head + 1) * self.head_dim];
                for (t, &w_t) in scores.iter().enumerate() {
                    let w = w_t * inv_sum;
                    let v_head =
                        &kv_cache.values[t][kv_head * self.head_dim..(kv_head + 1) * self.head_dim];
                    for d in 0..self.head_dim {
                        out_head[d] += w * v_head[d];
                    }
                }
            }

            Self::run_matvec_cpu(&self.layers[l].attn_output, &attn_out, &mut o_proj)?;
            for i in 0..self.hidden_size {
                h[i] += o_proj[i];
            }

            rms_norm_slice(&h, &self.layers[l].ffn_norm_cpu, self.rms_eps, &mut h_norm);
            matvec_f32_cpu(
                &self.layers[l].ffn_gate_inp_cpu,
                &h_norm,
                self.num_experts,
                self.hidden_size,
                &mut router_logits,
            );

            let ranked = self.select_top_k(&router_logits);
            let cold_ids: Vec<u32> = ranked
                .iter()
                .filter(|&&(eid, _)| {
                    !self.store.contains_hot(l, eid) && !self.store.contains_warm(l, eid)
                })
                .map(|&(eid, _)| eid as u32)
                .collect();
            self.store.stage_cold_experts_batch(l, &cold_ids, None)?;

            ffn_out.fill(0.0);
            for &(eid, prob) in &ranked {
                self.run_expert_accum(l, eid, prob, Some(&h_norm), &mut ffn_out)?;
            }
            for d in 0..self.hidden_size {
                h[d] += ffn_out[d];
            }
            if let Some(row) = step.as_ref().and_then(|s| s.deepstack.get(l)) {
                for (x, d) in h.iter_mut().zip(row) {
                    *x += d;
                }
            }
            for s in self.steering.iter().filter(|s| s.layer == l) {
                let scale = s.push_scale(&h);
                for (x, d) in h.iter_mut().zip(&s.delta) {
                    *x += scale * d;
                }
            }
            if let Some(capture) = self.capture.as_mut() {
                for (acc, x) in capture[l].iter_mut().zip(&h) {
                    *acc += x;
                }
            }
        }

        rms_norm_slice(&h, &self.output_norm_cpu, self.rms_eps, &mut h_norm);
        Self::run_matvec_cpu(&self.output_weight, &h_norm, &mut logits_out[..self.vocab_size])
    }

    /// Most tokens one request can use, prompt and answer together.
    pub fn context_len(&self) -> usize {
        self.context_len
    }

    /// Notes once a minute at most which experts this computer's questions use, for the next start.
    fn save_uses(&mut self) {
        let direct = self.store.caps().warm_bytes == 0;
        if direct || self.uses_saved.is_some_and(|t| t.elapsed().as_secs() < 60) {
            return;
        }
        self.uses_saved = Some(Instant::now());
        // A folder that can't be written only costs the head start.
        if let Ok(bytes) = serde_json::to_vec(self.store.uses()) {
            let _ = std::fs::write(&self.uses_file, bytes);
        }
    }

    pub fn generate(
        &mut self,
        prompt: &str,
        cfg: &TefqGenerateConfig,
    ) -> Result<TefqGenerateResult, String> {
        self.generate_streaming(prompt, cfg, None)
    }

    /// Like `generate`, but calls `on_text` with each new piece of decoded text; returning
    /// `false` stops generation (e.g. the client went away).
    pub fn generate_streaming(
        &mut self,
        prompt: &str,
        cfg: &TefqGenerateConfig,
        on_text: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<TefqGenerateResult, String> {
        let enc = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| format!("Tokenization failed: {e}"))?;
        let mut prompt_tokens = enc.get_ids().to_vec();
        if self.add_bos_token {
            if let Some(bos) = self.bos_token_id {
                if prompt_tokens.first().copied() != Some(bos) {
                    prompt_tokens.insert(0, bos);
                }
            }
        }
        if prompt_tokens.is_empty() {
            return Err("Empty prompt produced zero tokens".into());
        }
        self.generate_tokens(prompt_tokens, None, cfg, on_text)
    }

    /// Generates from a prompt prepared by the multimodal encoder (images, audio, video).
    pub fn generate_multimodal(
        &mut self,
        mm: &MmPrompt,
        cfg: &TefqGenerateConfig,
        on_text: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<TefqGenerateResult, String> {
        mm.validate(self.hidden_size, self.num_layers, self.vocab_size)?;
        self.generate_tokens(mm.ids.clone(), Some(mm), cfg, on_text)
    }

    /// The tokens of the fixed opening words, less the last one: the words that follow may join with it into one token.
    fn fixed_tokens(&mut self) -> Option<&[u32]> {
        if self.fixed.is_none() {
            let text = crate::kv_file::identity()?;
            let sys = crate::server::OpenAiChatMessage { role: "system".into(), content: text.to_string() };
            let head = crate::server::format_chat_prompt(&[sys], &self.manifest.model_type);
            let head = &head[..head.find(text)? + text.len()];
            let mut ids = self.tokenizer.encode(head, false).ok()?.get_ids().to_vec();
            if let (true, Some(bos)) = (self.add_bos_token, self.bos_token_id) {
                if ids.first() != Some(&bos) {
                    ids.insert(0, bos);
                }
            }
            ids.pop();
            self.fixed = Some(ids);
        }
        self.fixed.as_deref().filter(|f| !f.is_empty())
    }

    /// The saved memory of the fixed opening words when this prompt starts with them: how many tokens, and their values.
    fn fixed_prefix_memory(&mut self, prompt: &[u32], have: usize) -> Option<(usize, Vec<u16>)> {
        if self.fixed_done {
            return None;
        }
        let fixed = self.fixed_tokens()?.to_vec();
        if have >= fixed.len() || fixed.len() >= prompt.len() || !prompt.starts_with(&fixed) {
            return None;
        }
        let (tokens, values) = crate::kv_file::read(&self.dir, self.manifest_hash)?;
        let expected = self
            .num_layers
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.num_kv_heads))
            .and_then(|v| v.checked_mul(fixed.len()))
            .and_then(|v| v.checked_mul(self.head_dim));
        // A changed `IDENTITY`, tokenizer, or truncated/corrupt file is of no use any more.
        if tokens != fixed || expected != Some(values.len()) {
            let _ = std::fs::remove_file(self.dir.join(crate::kv_file::FILE_NAME));
            return None;
        }
        self.fixed_done = true;
        Some((fixed.len(), values))
    }

    /// Writes the memory of the fixed opening words, once, after a first prompt that began with them.
    fn save_fixed_prefix(&mut self, prompt: &[u32], kv: &[GpuKvCache], reused: usize) {
        if self.fixed_done {
            return;
        }
        let Some(fixed) = self.fixed_tokens().map(<[u32]>::to_vec) else { return };
        if reused >= fixed.len() || !prompt.starts_with(&fixed) || kv.iter().any(|c| c.len < fixed.len()) {
            return;
        }
        self.fixed_done = true;
        let Some(rt) = self.gpu.as_ref() else { return };
        let mut all = Vec::new();
        for c in kv {
            match c.read_prefix(rt, fixed.len()) {
                Ok(v) => all.extend(v),
                Err(_) => return,
            }
        }
        // shortcut: a write that fails is dropped, the next start reads the words again.
        let _ = crate::kv_file::write(&self.dir, self.manifest_hash, &fixed, &all);
    }

    /// Prefill and decode shared by text and multimodal prompts.
    fn generate_tokens(
        &mut self,
        prompt_tokens: Vec<u32>,
        mm: Option<&MmPrompt>,
        cfg: &TefqGenerateConfig,
        mut on_text: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<TefqGenerateResult, String> {
        let room = self.context_len.saturating_sub(prompt_tokens.len());
        if room == 0 {
            return Err(format!("{PROMPT_TOO_LONG}: {} tokens, and the model reads at most {} including its answer", prompt_tokens.len(), self.context_len));
        }
        let max_tokens = cfg.max_tokens.min(room);
        let mut sent = String::new();
        self.store.reset_stats();
        let mut logits = vec![0.0f32; self.vocab_size];
        let mut pos = 0usize;
        let mut rng_state = cfg.seed.max(1);
        let mut generated = Vec::new();
        let (prefill_secs, decode_secs);

        // Taken out before anything else, so an error below never leaves a half-written one behind.
        // A new short chat doesn't keep a long one's memory: the experts get that room back.
        let enough = 4 * prompt_tokens.len().max(INITIAL_GPU_KV_TOKENS);
        let memory = self.kv_memory.take().filter(|m| mm.is_none() && m.kv.iter().all(|c| c.cap <= enough));
        if memory.is_none() {
            self.store.return_gpu_memory();
            self.kv_room = self.kv_room_at_start;
        }
        let mut reused = 0usize;
        // The memory left by the last chat (or the start-up check) only counts for the part it shares with this prompt.
        let have = memory.as_ref().map_or(0, |m| m.tokens.iter().zip(&prompt_tokens).take_while(|(a, b)| a == b).count());
        let from_file = if self.gpu.is_some() && mm.is_none() && self.steering.is_empty() { self.fixed_prefix_memory(&prompt_tokens, have) } else { None };
        let memory = if from_file.is_some() { None } else { memory };
        if let Some(rt) = self.gpu.as_ref() {
            let mut gpu_kv = match memory {
                Some(m) => {
                    // The last prompt token is always read again: its logits start the answer.
                    reused = m.tokens.iter().zip(&prompt_tokens[..prompt_tokens.len() - 1]).take_while(|(a, b)| a == b).count();
                    let mut kv = m.kv;
                    kv.iter_mut().for_each(|c| c.len = reused);
                    kv
                }
                None => match from_file {
                    Some((n, values)) => {
                        // The same rows for every layer's part of the file, in layer order.
                        let per_layer = values.len() / self.num_layers.max(1);
                        reused = n;
                        (0..self.num_layers)
                            .map(|l| GpuKvCache::from_prefix(rt, self.num_kv_heads, self.head_dim, self.context_len, n, &values[l * per_layer..(l + 1) * per_layer]))
                            .collect::<Result<Vec<_>, _>>()?
                    }
                    None => (0..self.num_layers)
                        .map(|_| GpuKvCache::new(rt, self.num_kv_heads, self.head_dim, self.context_len))
                        .collect::<Result<Vec<_>, _>>()?,
                },
            };

            gpu_kv.iter_mut().for_each(|c| c.want = prompt_tokens.len());

            let prefill_start = Instant::now();
            let mut hit_counts: HashMap<(usize, usize), usize> = HashMap::new();
            let mut prof_dense_ns = 0u64;
            let mut prof_stage_ns = 0u64;
            let mut prof_expert_ns = 0u64;
            let mut prof_logits_ns = 0u64;
            let do_prof = std::env::var_os("SRI_PROFILE").is_some();
            if do_prof {
                if let Some(rt) = self.gpu.as_ref() {
                    if let Ok((free_b, total_b)) = rt.context().mem_get_info() {
                        eprintln!(
                            "[PROF:load] total_vram={:.1}MiB free_vram={:.1}MiB used_vram={:.1}MiB hot_cap={} warm_cap={} hot_bytes={:.1}MiB warm_bytes={:.1}MiB",
                            total_b as f64 / 1048576.0,
                            free_b as f64 / 1048576.0,
                            (total_b - free_b) as f64 / 1048576.0,
                            self.store.caps().hot_bytes / (self.store.catalog_entry(0,0).map(|e| e.size_bytes as u64).unwrap_or(1)),
                            self.store.caps().warm_bytes / (self.store.catalog_entry(0,0).map(|e| e.size_bytes as u64).unwrap_or(1)),
                            self.store.caps().hot_bytes as f64 / 1048576.0,
                            self.store.caps().warm_bytes as f64 / 1048576.0,
                        );
                    }
                }
            }
            let mut times = PrefillTimes::default();
            let mut keep_going = || on_text.as_mut().is_none_or(|cb| cb(""));
            self.store.sweeping = true;
            let read = self.prefill_gpu(&prompt_tokens, mm, &mut gpu_kv, &mut logits, PREFILL_CHUNK, &mut keep_going, &mut times);
            self.store.sweeping = false;
            read?;
            if mm.is_none() && self.steering.is_empty() {
                self.save_fixed_prefix(&prompt_tokens, &gpu_kv, reused);
            }
            pos = prompt_tokens.len();
            prefill_secs = prefill_start.elapsed().as_secs_f64().max(1e-6);
            if do_prof {
                let sp = &self.store.profile;
                eprintln!(
                    "[PROF:prefill] tokens={} secs={:.3} dense={:.1}ms stage={:.1}ms (cold_io={:.1}ms/{}) expert={:.1}ms logits={:.1}ms | store_h2d={:.1}ms/{} (alloc={:.1}ms) d2h={:.1}ms/{}",
                    prompt_tokens.len(),
                    prefill_secs,
                    times.dense_ns as f64 / 1e6,
                    times.stage_ns as f64 / 1e6,
                    sp.cold_io_ns as f64 / 1e6,
                    sp.cold_calls,
                    times.expert_ns as f64 / 1e6,
                    times.logits_ns as f64 / 1e6,
                    sp.h2d_ns as f64 / 1e6,
                    sp.h2d_calls,
                    sp.hot_alloc_ns as f64 / 1e6,
                    sp.d2h_ns as f64 / 1e6,
                    sp.d2h_calls,
                );
                self.store.profile = crate::tefq_store::StoreProfile {
                    cold_io_ns: 0, h2d_ns: 0, d2h_ns: 0, hot_alloc_ns: 0, cold_calls: 0, h2d_calls: 0, d2h_calls: 0,
                };
            }

            let decode_start = Instant::now();
            for _ in 0..max_tokens {
                let next_tok = sample_next_token(&logits, cfg, &mut rng_state);
                generated.push(next_tok);
                if Some(next_tok) == self.eos_token_id || !emit_text(&mut on_text, &mut sent, &self.tokenizer, &generated) {
                    break;
                }
                self.step = mm.map(|m| m.step_at(pos));
                self.forward_step_gpu_prof(
                    next_tok,
                    pos,
                    &mut gpu_kv,
                    &mut logits,
                    do_prof.then_some((
                        &mut hit_counts,
                        &mut prof_dense_ns,
                        &mut prof_stage_ns,
                        &mut prof_expert_ns,
                        &mut prof_logits_ns,
                    )),
                )?;
                pos += 1;
            }
            decode_secs = decode_start.elapsed().as_secs_f64().max(1e-6);
            if mm.is_none() {
                let tokens = prompt_tokens.iter().chain(&generated).take(pos).copied().collect();
                self.kv_memory = Some(KvMemory { tokens, kv: gpu_kv });
            }
            if do_prof {
                let sp = &self.store.profile;
                let uniq = hit_counts.len();
                let mut h1 = 0usize;
                let mut h2 = 0usize;
                let mut h3_5 = 0usize;
                let mut h6p = 0usize;
                for &c in hit_counts.values() {
                    if c == 1 { h1 += 1; }
                    else if c == 2 { h2 += 1; }
                    else if c <= 5 { h3_5 += 1; }
                    else { h6p += 1; }
                }
                let vram_used = self.gpu.as_ref().and_then(|rt| rt.context().mem_get_info().ok()).map(|(f, t)| (t - f) as f64 / 1048576.0).unwrap_or(0.0);
                eprintln!(
                    "[PROF:decode] tokens={} secs={:.3} dense={:.1}ms stage={:.1}ms (cold_io={:.1}ms/{}) expert={:.1}ms logits={:.1}ms | store_h2d={:.1}ms/{} (alloc={:.1}ms) d2h={:.1}ms/{} | vram_used={:.1}MiB | uniq_exp={} (1x={}, 2x={}, 3-5x={}, 6+x={})",
                    generated.len(),
                    decode_secs,
                    prof_dense_ns as f64 / 1e6,
                    prof_stage_ns as f64 / 1e6,
                    sp.cold_io_ns as f64 / 1e6,
                    sp.cold_calls,
                    prof_expert_ns as f64 / 1e6,
                    prof_logits_ns as f64 / 1e6,
                    sp.h2d_ns as f64 / 1e6,
                    sp.h2d_calls,
                    sp.hot_alloc_ns as f64 / 1e6,
                    sp.d2h_ns as f64 / 1e6,
                    sp.d2h_calls,
                    vram_used,
                    uniq,
                    h1, h2, h3_5, h6p,
                );
            }
        } else {
            let mut kv_caches = vec![LayerKvCache::default(); self.num_layers];

            let prefill_start = Instant::now();
            for &tok in &prompt_tokens {
                if !emit_text(&mut on_text, &mut sent, &self.tokenizer, &[]) {
                    return Err("Generation cancelled by client".into());
                }
                self.step = mm.map(|m| m.step_at(pos));
                self.forward_step_cpu(tok, pos, &mut kv_caches, &mut logits)?;
                pos += 1;
            }
            prefill_secs = prefill_start.elapsed().as_secs_f64().max(1e-6);

            let decode_start = Instant::now();
            for _ in 0..max_tokens {
                let next_tok = sample_next_token(&logits, cfg, &mut rng_state);
                generated.push(next_tok);
                if Some(next_tok) == self.eos_token_id || !emit_text(&mut on_text, &mut sent, &self.tokenizer, &generated) {
                    break;
                }
                self.step = mm.map(|m| m.step_at(pos));
                self.forward_step_cpu(next_tok, pos, &mut kv_caches, &mut logits)?;
                pos += 1;
            }
            decode_secs = decode_start.elapsed().as_secs_f64().max(1e-6);
        }

        self.save_uses();
        let mut all_tokens = prompt_tokens.clone();
        all_tokens.extend_from_slice(&generated);
        let text = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| format!("Detokenization failed: {e}"))?;

        let avg_exp_bytes = self
            .store
            .catalog_entry(0, 0)
            .map(|e| e.size_bytes.max(1))
            .unwrap_or(1);
        let stats = self.store.stats().clone();
        let caps = self.store.caps();
        let telemetry = TefqTelemetry {
            mode: self.mode_name.clone(),
            store: stats,
            hot_capacity_experts: (caps.hot_bytes as usize) / avg_exp_bytes,
            warm_capacity_experts: (caps.warm_bytes as usize) / avg_exp_bytes,
            prefill_tokens: prompt_tokens.len(),
            prefill_tok_per_sec: (prompt_tokens.len() - reused) as f64 / prefill_secs,
            reused_tokens: reused,
            decode_tokens: generated.len(),
            decode_tok_per_sec: generated.len() as f64 / decode_secs,
        };

        Ok(TefqGenerateResult {
            text,
            tokens: all_tokens,
            generated_count: generated.len(),
            telemetry,
        })
    }
}

/// Sends the text decoded so far (or a keepalive for an empty `generated`); false = cancelled.
fn emit_text(on_text: &mut Option<&mut dyn FnMut(&str) -> bool>, sent: &mut String, tokenizer: &Tokenizer, generated: &[u32]) -> bool {
    let Some(cb) = on_text.as_mut() else { return true };
    if generated.is_empty() {
        return cb("");
    }
    let Ok(full) = tokenizer.decode(generated, true) else { return true };
    match text_delta(sent, &full) {
        Some(d) => cb(&d),
        None => true,
    }
}

/// Text decoded since the last call. Waits while the tail is a partial UTF-8 character (U+FFFD)
/// or while decoding rewrote earlier text; callers get the full final text at the end anyway.
fn text_delta(sent: &mut String, full: &str) -> Option<String> {
    if full.len() > sent.len() && full.starts_with(sent.as_str()) && !full.ends_with('\u{FFFD}') {
        let d = full[sent.len()..].to_string();
        *sent = full.to_string();
        Some(d)
    } else {
        None
    }
}

/// Converts `f32` slice into little-endian `F16` bytes (used by tests and mixed-dtype helpers).
pub fn f32_slice_to_f16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

/// Converts `f32` slice into little-endian `BF16` bytes (used by tests and mixed-dtype helpers).
pub fn f32_slice_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = (v.to_bits() >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

/// Converts `f32` slice into GGML `Q8_0` (`34` B/32: `f16` scale + `32 x i8`) bytes.
pub fn f32_slice_to_ggml_q8_0_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for chunk in vals.as_chunks::<32>().0 {
        let max_abs = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = max_abs / 127.0;
        let d_f16 = f32_to_f16(d);
        let scale = f16_to_f32(d_f16);
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in chunk {
            let q = if scale == 0.0 {
                0i8
            } else {
                (v / scale).round().clamp(-127.0, 127.0) as i8
            };
            out.push(q as u8);
        }
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    #[test]
    fn test_text_delta_streams_pieces_and_waits_on_partial_chars() {
        let mut sent = String::new();
        assert_eq!(super::text_delta(&mut sent, "Hel").as_deref(), Some("Hel"));
        assert_eq!(super::text_delta(&mut sent, "Hello").as_deref(), Some("lo"));
        assert_eq!(super::text_delta(&mut sent, "Hello"), None, "no new text, no event");
        assert_eq!(super::text_delta(&mut sent, "Hello \u{FFFD}"), None, "partial UTF-8 waits");
        assert_eq!(super::text_delta(&mut sent, "Hello \u{e9}t\u{e9}").as_deref(), Some(" \u{e9}t\u{e9}"));
        assert_eq!(sent, "Hello \u{e9}t\u{e9}");
    }

    #[test]
    fn test_floor_steering_never_overshoots() {
        let s = SteeringDelta::floor(0, vec![1.0, 0.0], 2.0);
        assert_eq!(s.push_scale(&[0.5, 9.0]), 1.5, "below target: push exactly to it");
        assert_eq!(s.push_scale(&[3.0, 0.0]), 0.0, "already past target: no push");
        assert_eq!(SteeringDelta::add(0, vec![0.3, 0.0]).push_scale(&[100.0, 0.0]), 1.0);
    }

    use super::*;
    use crate::convert::{
        pad_to_4096_page_boundary, BaseWeightDescriptor, GgufArchMetadata, GgufTokenizerMetadata,
        ShardDescriptor, StreamingManifest,
    };
    use crate::quant::{quantize_q4_k_slice, quantize_q5_k_slice, quantize_q6_k_slice};
    use std::io::Write;

    #[test]
    fn test_mrope_axes_and_plain_rope_equivalence() {
        let (hd, theta) = (128usize, 1_000_000.0f32);
        let base: Vec<f32> = (0..hd).map(|i| (i as f32 * 0.37).sin()).collect();
        let rot = |pos: [usize; 3], sections: [usize; 3]| {
            let (mut q, mut k) = (base.clone(), base.clone());
            apply_mrope(&mut q, &mut k, pos, sections, 1, 1, hd, theta);
            assert_eq!(q, k);
            q
        };
        // Pair i of plain RoPE at position p.
        let pair = |i: usize, p: usize| {
            let a = p as f32 / theta.powf((2 * i) as f32 / hd as f32);
            let (x0, x1) = (base[i], base[i + hd / 2]);
            (x0 * a.cos() - x1 * a.sin(), x0 * a.sin() + x1 * a.cos())
        };
        let got = rot([7, 3, 5], [24, 20, 20]);
        for (i, p) in [(0, 7), (1, 3), (2, 5), (3, 7), (58, 3), (59, 5), (60, 7), (61, 7), (62, 7), (63, 7)] {
            let (a, b) = pair(i, p);
            assert!((got[i] - a).abs() < 1e-5 && (got[i + hd / 2] - b).abs() < 1e-5, "pair {i} should use position {p}");
        }
        assert_eq!(rot([9; 3], [24, 20, 20]), rot([9; 3], [0; 3]), "equal positions are plain RoPE");
    }

    #[test]
    fn test_apply_pre_rope_qk_norm_full_per_head_and_mismatch_err() {
        // 1. Full-vector mode (OLMoE: w.len() == v.len())
        let mut q_full = vec![1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0];
        let w_full = vec![0.5; 8];
        apply_pre_rope_qk_norm(&mut q_full, &w_full, 4, 1e-5).expect("full-vector norm");
        let expected_rms = (30.0f32 / 4.0 + 1e-5).sqrt();
        assert!((q_full[0] - (1.0 / expected_rms) * 0.5).abs() < 1e-5);

        // 2. Per-head mode (Qwen3: w.len() == head_dim, v.len() == num_heads * head_dim)
        let mut q_heads = vec![1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0];
        let w_head = vec![1.0, 2.0, 1.0, 2.0];
        apply_pre_rope_qk_norm(&mut q_heads, &w_head, 4, 1e-5).expect("per-head norm");
        let rms0 = (30.0f32 / 4.0 + 1e-5).sqrt();
        let rms1 = (120.0f32 / 4.0 + 1e-5).sqrt();
        assert!((q_heads[0] - 1.0 / rms0).abs() < 1e-5);
        assert!((q_heads[1] - (2.0 / rms0) * 2.0).abs() < 1e-5);
        assert!((q_heads[4] - 2.0 / rms1).abs() < 1e-5);
        assert!((q_heads[5] - (4.0 / rms1) * 2.0).abs() < 1e-5);

        // 3. Mismatch mode -> must return Err, never truncate
        let mut bad_vec = vec![1.0; 8];
        let bad_w = vec![1.0; 3];
        let err = apply_pre_rope_qk_norm(&mut bad_vec, &bad_w, 4, 1e-5)
            .expect_err("incompatible QK-norm shape must return Err");
        assert!(err.contains("incompatible"));
    }

    #[test]
    fn test_norm_topk_prob_renormalization() {
        let mut ranked = vec![(3, 0.25), (7, 0.15), (1, 0.10)];
        let orig = ranked.clone();

        // Disabled -> unchanged
        renormalize_topk_probs(&mut ranked, false);
        assert_eq!(ranked, orig);

        // Enabled -> sums to 1.0 preserving ratios
        renormalize_topk_probs(&mut ranked, true);
        let sum: f32 = ranked.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!((ranked[0].1 - 0.5).abs() < 1e-6);
        assert!((ranked[1].1 - 0.3).abs() < 1e-6);
        assert!((ranked[2].1 - 0.2).abs() < 1e-6);
    }

    #[test]
    fn test_qwen2_pretokenizer_and_token_types_control_tokens() {
        let tokens = vec![
            "1".into(),
            "2".into(),
            "3".into(),
            "12".into(),
            "123".into(),
            "h".into(),
            "e".into(),
            "l".into(),
            "o".into(),
            "he".into(),
            "ll".into(),
            "hell".into(),
            "hello".into(),
            "<|im_start|>".into(),
            "<|im_end|>".into(),
            "<|custom_user|>".into(),
        ];
        // token_types: 1=NORMAL, 3=CONTROL (special), 4=USER_DEFINED (added non-special)
        let mut token_types = vec![1i32; tokens.len()];
        token_types[13] = 3;
        token_types[14] = 3;
        token_types[15] = 4;

        let meta = GgufTokenizerMetadata {
            model: "gpt2".into(),
            pre: Some("qwen2".into()),
            bos_token_id: Some(13),
            eos_token_id: Some(14),
            add_bos_token: Some(false),
            tokens,
            merges: vec!["h e".into(), "l l".into(), "he ll".into(), "hell o".into()],
            scores: Vec::new(),
            token_types,
            padding_token_id: None,
            chat_template: None,
        };

        let tok = build_tokenizer_from_gguf_metadata(&meta).expect("build qwen2 tokenizer");

        // 1. Control tokens (<|im_start|>, <|im_end|>) must not be fragmented
        let enc_ctrl = tok
            .encode("<|im_start|>hello<|im_end|>", false)
            .expect("encode control");
        assert_eq!(enc_ctrl.get_ids(), &[13, 12, 14]);

        // 2. Qwen2 single-digit \p{N} regex must split "123" into ["1", "2", "3"], NOT ["123"]
        let enc_digits = tok.encode("123", false).expect("encode digits");
        assert_eq!(enc_digits.get_ids(), &[0, 1, 2]);

        // 3. USER_DEFINED token_type == 4 must be matched as single token
        let enc_user = tok.encode("<|custom_user|>", false).expect("encode user_defined");
        assert_eq!(enc_user.get_ids(), &[15]);
    }

    #[test]
    fn test_mixed_dtype_q4km_embedding_lookup() {
        let hidden = 256usize;
        let row: Vec<f32> = (0..hidden).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();

        let cases: Vec<(WeightDtype, Vec<u8>, f32)> = vec![
            (
                WeightDtype::F32,
                row.iter().flat_map(|v| v.to_le_bytes()).collect(),
                1e-6,
            ),
            (WeightDtype::F16, f32_slice_to_f16_bytes(&row), 2e-3),
            (WeightDtype::BF16, f32_slice_to_bf16_bytes(&row), 5e-3),
            (
                WeightDtype::Q4K,
                quantize_q4_k_slice(&row, 1, hidden),
                0.08,
            ),
            (
                WeightDtype::Q5K,
                quantize_q5_k_slice(&row, 1, hidden),
                0.04,
            ),
            (
                WeightDtype::Q6K,
                quantize_q6_k_slice(&row, 1, hidden),
                0.03,
            ),
            (
                WeightDtype::Q8_0,
                f32_slice_to_ggml_q8_0_bytes(&row),
                0.02,
            ),
        ];

        for (dtype, bytes, tol) in cases {
            let decoded = dequantize_embedding_row(&bytes, dtype, hidden)
                .unwrap_or_else(|e| panic!("dequantize {dtype:?} failed: {e}"));
            assert_eq!(decoded.len(), hidden);
            let max_err = decoded
                .iter()
                .zip(row.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "{dtype:?} embedding lookup max_err {max_err} exceeded tol {tol}"
            );
        }
    }

    #[test]
    fn test_gguf_bpe_tokenizer_round_trip() {
        let meta = GgufTokenizerMetadata {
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
            let full_meta = GgufTokenizerMetadata {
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
            let gguf_tok =
                build_tokenizer_from_gguf_metadata(&full_meta).expect("build full GGUF tok");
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
    fn test_gpu_errors_become_reasons_the_user_can_act_on() {
        let line = gpu_diagnosis("CUDA_ERROR_NO_DEVICE", Some("572.16"), true, Some(true));
        assert_eq!(line, "the graphics card can't be used, answers come from the processor: CUDA_ERROR_NO_DEVICE | driver version: 572.16 | nvcuda.dll loads: yes | on battery: yes");
        assert!(gpu_diagnosis("e", None, false, None).ends_with("driver version: unknown | nvcuda.dll loads: no | on battery: unknown"));
        assert!(gpu_diagnosis_here("x").contains("nvcuda.dll loads:"), "reads this computer without failing");
        assert!(gpu_hint(r#"DriverError(CUDA_ERROR_NO_DEVICE, "no CUDA-capable device is detected")"#).contains("Restart the laptop"));
        assert!(gpu_hint(r#"Unable to dynamically load the "cuda" shared library - searched for library names: ["nvcuda.dll"]"#).contains("driver"));
        assert!(gpu_hint("DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")").contains("memory is full"));
        let odd = gpu_hint(&"x".repeat(500));
        assert!(odd.starts_with("The graphics card couldn't start") && odd.len() < 200, "{odd}");
    }

    #[test]
    fn test_prompt_and_answer_stay_inside_the_context() {
        let dir = std::env::temp_dir().join(format!("sri_synth_context_{}", std::process::id()));
        write_synthetic_pack(&dir, 32);
        let opts = TefqLoadOptions { vram_cap_mb: Some(1), ram_cap_mb: Some(1), force_cpu: true };
        let mut g = TefqMoeEngine::load(&dir, opts).unwrap();
        let cfg = TefqGenerateConfig { max_tokens: 50, greedy: true, temperature: 0.0, seed: 1 };
        let err = g.generate(&"a".repeat(32), &cfg).expect_err("a full context leaves no room to answer");
        assert!(err.starts_with(PROMPT_TOO_LONG), "{err}");
        let r = g.generate(&"a".repeat(20), &cfg).unwrap();
        assert!(r.tokens.len() <= 32, "{} tokens in a context of 32", r.tokens.len());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_kv_budget_covers_what_the_gpu_cache_uses() {
        let used = 2 * 4 * 128 * 100 * std::mem::size_of::<u16>(); // GpuKvCache holds two f16 buffers
        assert!(crate::budget::kv_bytes(1, 4, 128, 100, GPU_KV_DTYPE) >= used);
    }

    #[test]
    fn test_chat_memory_grows_to_what_the_chat_needs_not_to_double() {
        // From 256 tokens: one more token, a whole known prompt, and never past the model's limit.
        assert_eq!(kv_cap_for(257, 0, 32_768), 512);
        assert_eq!(kv_cap_for(128, 8_500, 32_768), 8_704);
        assert_eq!(kv_cap_for(8_705, 8_500, 32_768), 8_960);
        assert_eq!(kv_cap_for(1_000, 1_000, 1_010), 1_010);
        assert_eq!(kv_cap_for(300, 5_000, 1_010), 1_010);
    }

    #[test]
    fn test_cache_size_stays_inside_its_budget() {
        // Capacity is reserved at the largest expert's size.
        assert_eq!(experts_that_fit(1000, 200), 5);
        assert_eq!(experts_that_fit(199, 200), 0);
    }

    #[test]
    fn test_the_disk_staging_ring_does_not_use_up_graphics_memory() {
        // 1000 on the card, 100 resident, 8 buffers of 10, 200 KV, 50 context, 20 scratch.
        assert_eq!(hot_budget_bytes(1000, 100, 10, 200, 50, 20), 550);
        assert_eq!(hot_budget_bytes(100, 100, 10, 200, 50, 20), 0);
    }

    #[test]
    fn test_a_cut_off_model_file_is_refused() {
        let dir = std::env::temp_dir().join(format!("sri_synth_cut_{}", std::process::id()));
        write_synthetic_pack(&dir, 32);
        let path = dir.join("experts.tefq");
        let full = std::fs::metadata(&path).unwrap().len();
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(full - 5000).unwrap();
        let opts = TefqLoadOptions { force_cpu: true, ..Default::default() };
        let err = TefqMoeEngine::load(&dir, opts).err().expect("a cut-off file must not load");
        assert!(err.contains("incomplete"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_the_fixed_opening_is_saved_once_and_read_back_after_a_fresh_start_with_the_same_answer() {
        let dir = std::env::temp_dir().join(format!("sri_synth_prompt_memory_{}", std::process::id()));
        write_synthetic_pack(&dir, 1024);
        let opts = || TefqLoadOptions { vram_cap_mb: Some(64), ram_cap_mb: Some(64), ..Default::default() };
        let Ok(mut g) = TefqMoeEngine::load(&dir, opts()) else { return };
        if g.gpu.is_none() {
            return;
        }
        let file = dir.join(crate::kv_file::FILE_NAME);
        let cfg = TefqGenerateConfig { max_tokens: 12, greedy: true, temperature: 0.0, seed: 1 };
        let prompt: Vec<u32> = (0..70u32).map(|i| i * 7 % 15).collect();
        g.fixed = Some(prompt[..40].to_vec());
        let first = g.generate_tokens(prompt.clone(), None, &cfg, None).unwrap();
        assert!(file.is_file(), "written after the first prompt");
        assert_eq!(first.telemetry.reused_tokens, 0);
        // Another user text after the same opening: a fresh start reads the opening from the file.
        let mut other = prompt[..40].to_vec();
        other.extend([3, 1, 4, 1, 5, 9, 2, 6]);
        let plain = g.generate_tokens(other.clone(), None, &cfg, None).unwrap().tokens;
        drop(g);
        let mut g = TefqMoeEngine::load(&dir, opts()).unwrap();
        g.fixed = Some(prompt[..40].to_vec());
        let warm = g.generate_tokens(other.clone(), None, &cfg, None).unwrap();
        assert_eq!(warm.telemetry.reused_tokens, 40);
        assert_eq!(warm.tokens, plain);
        // A changed opening makes the file useless, and it goes.
        drop(g);
        let mut g = TefqMoeEngine::load(&dir, opts()).unwrap();
        g.fixed = Some(prompt[..30].to_vec());
        let cold = g.generate_tokens(other, None, &cfg, None).unwrap();
        assert_eq!(cold.telemetry.reused_tokens, 0);
        assert_eq!(cold.tokens, plain);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_a_second_turn_reads_only_what_is_new() {
        let dir = std::env::temp_dir().join(format!("sri_synth_turns_{}", std::process::id()));
        write_synthetic_pack(&dir, 1024);
        let opts = || TefqLoadOptions { vram_cap_mb: Some(64), ram_cap_mb: Some(64), ..Default::default() };
        let Ok(mut g) = TefqMoeEngine::load(&dir, opts()) else { return };
        if g.gpu.is_none() {
            return;
        }
        let cfg = TefqGenerateConfig { max_tokens: 6, greedy: true, temperature: 0.0, seed: 1 };
        let first = g.generate_tokens((0..300).map(|i| i * 7 % 15).collect(), None, &cfg, None).unwrap();
        assert_eq!(first.telemetry.reused_tokens, 0);
        let mut next = first.tokens.clone();
        next.extend([3, 1, 4]);
        // Continued, repeated in full, and gone back to an earlier point: always what a fresh engine says.
        for prompt in [next.clone(), next.clone(), next[..150].to_vec()] {
            let warm = g.generate_tokens(prompt.clone(), None, &cfg, None).unwrap();
            assert!(warm.telemetry.reused_tokens >= 149, "{} reused", warm.telemetry.reused_tokens);
            let mut fresh = TefqMoeEngine::load(&dir, opts()).unwrap();
            assert_eq!(warm.tokens, fresh.generate_tokens(prompt, None, &cfg, None).unwrap().tokens);
        }
        // Different steering means different keys and values: nothing may be reused.
        g.set_steering(vec![SteeringDelta::add(0, vec![0.5; 256])]).unwrap();
        assert_eq!(g.generate_tokens(next.clone(), None, &cfg, None).unwrap().telemetry.reused_tokens, 0);
        // A cancelled prompt leaves nothing behind.
        g.kv_memory = None;
        assert!(g.generate_tokens(next, None, &cfg, Some(&mut |_| false)).is_err());
        assert!(g.kv_memory.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_a_long_chat_borrows_room_from_the_experts_and_a_new_chat_gives_it_back() {
        let dir = std::env::temp_dir().join(format!("sri_synth_borrow_{}", std::process::id()));
        write_synthetic_pack(&dir, 2048);
        let opts = TefqLoadOptions { vram_cap_mb: Some(512), ram_cap_mb: Some(64), ..Default::default() };
        let Ok(mut g) = TefqMoeEngine::load(&dir, opts) else { return };
        if g.gpu.is_none() {
            return;
        }
        let cfg = TefqGenerateConfig { max_tokens: 4, greedy: true, temperature: 0.0, seed: 1 };
        let say = |g: &mut TefqMoeEngine, n: u32| g.generate_tokens((0..n).map(|i| i * 7 % 15).collect(), None, &cfg, None).unwrap().tokens;
        let start = g.store.caps().hot_bytes;
        // As if the card were full: 1,500 tokens (rounded up to 1,536) need 50,000 bytes more than was left aside.
        let grown = GpuKvCache::bytes(g.num_kv_heads, g.head_dim, 1536) * g.num_layers;
        (g.kv_room, g.kv_room_at_start) = (grown - 50_000, grown - 50_000);
        let short = say(&mut g, 20);
        assert_eq!(g.store.caps().hot_bytes, start, "a short chat fits in what was left aside");
        say(&mut g, 1500);
        assert_eq!(g.store.caps().hot_bytes, start - 50_000);
        assert!(g.store.hot_used_bytes() <= g.store.caps().hot_bytes);
        assert_eq!(say(&mut g, 20), short);
        assert_eq!(g.store.caps().hot_bytes, start, "a new chat gives the room back");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_a_full_graphics_card_reuses_an_experts_place() {
        let dir = std::env::temp_dir().join(format!("sri_synth_oom_expert_{}", std::process::id()));
        write_synthetic_pack(&dir, 1024);
        // With a cap, experts are placed one by one instead of all at the start.
        let opts = TefqLoadOptions { vram_cap_mb: Some(2048), ram_cap_mb: Some(256), ..TefqLoadOptions::default() };
        let Ok(mut g) = TefqMoeEngine::load(&dir, opts) else { return };
        let Some(rt) = g.gpu.as_ref() else { return };
        g.store.ensure_expert_hot(0, 0, Some(rt)).unwrap();
        rt.fail_alloc_after(0);
        g.store.ensure_expert_hot(0, 1, Some(rt)).expect("made room by dropping another expert");
        assert!(g.store.contains_hot(0, 1) && !g.store.contains_hot(0, 0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_a_full_graphics_card_shrinks_the_cache_instead_of_failing() {
        let dir = std::env::temp_dir().join(format!("sri_synth_oom_{}", std::process::id()));
        write_synthetic_pack(&dir, 1024);
        let Ok(mut g) = TefqMoeEngine::load(&dir, TefqLoadOptions::default()) else { return };
        if g.gpu.is_none() {
            return;
        }
        let cfg = TefqGenerateConfig { max_tokens: 4, greedy: true, temperature: 0.0, seed: 1 };
        let prompt = "a".repeat(INITIAL_GPU_KV_TOKENS + 10);
        let want = g.generate(&prompt, &cfg).unwrap().tokens;
        let before = g.store.hot_used_bytes();
        // The two start buffers per layer and the 14 of the prefill succeed; the first growth does not.
        g.kv_memory = None;
        g.gpu.as_ref().unwrap().fail_alloc_after(2 * g.num_layers + 14);
        assert_eq!(g.generate(&prompt, &cfg).expect("retried after making room").tokens, want);
        assert!(g.store.hot_used_bytes() < before, "room was made on the card");
        // The same when the prefill's own buffers do not fit.
        g.kv_memory = None;
        g.gpu.as_ref().unwrap().fail_alloc_after(2 * g.num_layers + 3);
        assert_eq!(g.generate(&prompt, &cfg).expect("prefill retried after making room").tokens, want);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Writes a tiny two-layer model whose only one-letter token is "a".
    pub(crate) fn write_synthetic_pack(dir: &Path, context_length: usize) {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();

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
                context_length,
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
        std::fs::write(
            dir.join("manifest.json"),
            serde_json::to_string(&manifest).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn test_olmoe_synthetic_tefq_4tier_capped_streaming() {
        let dir = std::env::temp_dir().join("sri_olmoe_synth_tefq");
        write_synthetic_pack(&dir, 128);

        let mut engine = TefqMoeEngine::load(
            &dir,
            TefqLoadOptions {
                vram_cap_mb: Some(1),
                ram_cap_mb: Some(1),
                force_cpu: true,
            },
        )
        .expect("load synthetic .tefq");

        let res = engine
            .generate(
                "a",
                &TefqGenerateConfig {
                    max_tokens: 3,
                    greedy: true,
                    temperature: 0.0,
                    seed: 42,
                },
            )
            .expect("generate synthetic .tefq");

        assert_eq!(res.generated_count, 3);

        // A text-only multimodal prompt with sequential positions must decode exactly like text,
        // also when slot 0 carries the token's own embedding.
        let prompt_len = res.tokens.len() - res.generated_count;
        let ids = res.tokens[..prompt_len].to_vec();
        let cfg = TefqGenerateConfig { max_tokens: 3, greedy: true, temperature: 0.0, seed: 42 };
        let mut mm = MmPrompt { pos: (0..ids.len()).map(|p| [p; 3]).collect(), ids: ids.clone(), sections: [24, 20, 20], ..Default::default() };
        assert_eq!(engine.generate_multimodal(&mm, &cfg, None).expect("mm text").tokens, res.tokens);
        mm.slots.insert(0, MmSlot { embed: engine.embed_token(ids[0]).unwrap(), deepstack: Vec::new() });
        assert_eq!(engine.generate_multimodal(&mm, &cfg, None).expect("mm slot").tokens, res.tokens);
        mm.slots.insert(0, MmSlot { embed: vec![0.0; 3], deepstack: Vec::new() });
        assert!(engine.generate_multimodal(&mm, &cfg, None).is_err(), "wrong embedding size is refused");
        mm.slots.clear();
        mm.pos.pop();
        assert!(engine.generate_multimodal(&mm, &cfg, None).is_err(), "positions must match ids");
        mm.pos.push([usize::MAX; 3]);
        assert!(engine.generate_multimodal(&mm, &cfg, None).is_err(), "huge positions are refused");
        assert!(res.telemetry.store.cold_reads > 0, "Expected cold reads");
        assert!(res.telemetry.store.cold_bytes > 0, "Expected cold bytes read");
        assert!(res.telemetry.prefill_tok_per_sec > 0.0);
        assert!(res.telemetry.decode_tok_per_sec > 0.0);
        drop(engine);

        // On a GPU the chunked prefill must give the logits of one-token-at-a-time, across a chunk
        // boundary, with experts on the GPU or streamed, and for a picture-style prompt.
        fn fresh_kv(g: &TefqMoeEngine) -> Vec<GpuKvCache> {
            let rt = g.gpu.as_ref().unwrap();
            (0..g.num_layers).map(|_| GpuKvCache::new(rt, g.num_kv_heads, g.head_dim, g.context_len).unwrap()).collect()
        }
        let tokens: Vec<u32> = (0..70u32).map(|i| i * 7 % 16).collect();
        let mut slots = HashMap::new();
        slots.insert(3, MmSlot { embed: vec![0.01; 256], deepstack: vec![vec![0.02; 256]] });
        let pos = (0..70).map(|i| if (3..5).contains(&i) { [3, 3 + i % 2, 4] } else { [i; 3] }).collect();
        let picture = MmPrompt { ids: tokens.clone(), pos, sections: [4, 2, 2], slots };
        picture.validate(256, 2, 16).expect("valid test prompt");
        for cap in [Some(1), None] {
            let opts = TefqLoadOptions { vram_cap_mb: cap, ram_cap_mb: cap, force_cpu: false };
            let Ok(mut g) = TefqMoeEngine::load(&dir, opts) else { break };
            if g.gpu.is_none() {
                break;
            }
            for (mm, chunk_len, steered) in [(None, 64, false), (None, 7, true), (Some(&picture), 64, false), (Some(&picture), PREFILL_CHUNK, true)] {
                let unit = vec![1.0 / 16.0; 256];
                g.set_steering(if steered { vec![SteeringDelta::add(0, vec![0.3; 256]), SteeringDelta::floor(1, unit, 4.0)] } else { Vec::new() }).unwrap();
                let (mut kv_a, mut la) = (fresh_kv(&g), vec![0.0f32; g.vocab_size]);
                g.prefill_gpu(&tokens, mm, &mut kv_a, &mut la, chunk_len, &mut || true, &mut PrefillTimes::default()).unwrap();
                let (mut kv_b, mut lb) = (fresh_kv(&g), vec![0.0f32; g.vocab_size]);
                for (p, &t) in tokens.iter().enumerate() {
                    g.step = mm.map(|m| m.step_at(p));
                    g.forward_step_gpu_prof(t, p, &mut kv_b, &mut lb, None).unwrap();
                }
                let scale = lb.iter().fold(1.0f32, |m, x| m.max(x.abs()));
                let diff = la.iter().zip(&lb).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(diff <= 1e-3 * scale, "batched prefill logits differ by {diff} (cap {cap:?}, picture {}, chunk {chunk_len})", mm.is_some());
                assert_eq!(kv_a[1].len, tokens.len());
            }
            let mut l = vec![0.0f32; g.vocab_size];
            assert!(g.prefill_gpu(&tokens, None, &mut fresh_kv(&g), &mut l, PREFILL_CHUNK, &mut || false, &mut PrefillTimes::default()).is_err(), "cancelled");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tefq_load_recovers_expert_inter_dim_and_rejects_truncated_shard() {
        let dir = std::env::temp_dir().join(format!(
            "sri_qwen3_inter_recover_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let hidden = 256usize;
        let inter = 256usize;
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

        push_base(
            "token_embd.weight",
            "Q4_K",
            vec![hidden, vocab_size],
            quantize_q4_k_slice(&vec![0.02f32; vocab_size * hidden], vocab_size, hidden),
        );
        push_base("output_norm.weight", "F32", vec![hidden], f32_bytes(&vec![1.0; hidden]));
        push_base(
            "output.weight",
            "Q6_K",
            vec![hidden, vocab_size],
            quantize_q6_k_slice(&vec![0.02f32; vocab_size * hidden], vocab_size, hidden),
        );
        let q4_eye = quantize_q4_k_slice(&vec![0.05f32; hidden * hidden], hidden, hidden);
        let q6_eye = quantize_q6_k_slice(&vec![0.05f32; hidden * hidden], hidden, hidden);
        push_base("blk.0.attn_norm.weight", "F32", vec![hidden], f32_bytes(&vec![1.0; hidden]));
        push_base("blk.0.attn_q.weight", "Q4_K", vec![hidden, hidden], q4_eye.clone());
        push_base("blk.0.attn_k.weight", "Q4_K", vec![hidden, hidden], q4_eye.clone());
        push_base("blk.0.attn_v.weight", "Q6_K", vec![hidden, hidden], q6_eye);
        push_base("blk.0.attn_output.weight", "Q4_K", vec![hidden, hidden], q4_eye);
        push_base("blk.0.ffn_norm.weight", "F32", vec![hidden], f32_bytes(&vec![1.0; hidden]));
        push_base(
            "blk.0.ffn_gate_inp.weight",
            "F32",
            vec![hidden, 1],
            f32_bytes(&vec![0.1; hidden]),
        );
        std::fs::write(dir.join("base_weights.bin"), &base_bytes).unwrap();

        let w1 = quantize_q4_k_slice(&vec![0.05f32; inter * hidden], inter, hidden);
        let w3 = quantize_q4_k_slice(&vec![0.05f32; inter * hidden], inter, hidden);
        let w2 = quantize_q6_k_slice(&vec![0.05f32; hidden * inter], hidden, inter);
        let mut pack = Vec::new();
        pack.extend_from_slice(&w1);
        pack.extend_from_slice(&w3);
        pack.extend_from_slice(&w2);
        pad_to_4096_page_boundary(&mut pack);
        std::fs::write(dir.join("experts.tefq"), &pack).unwrap();

        let tokens: Vec<String> = (0..vocab_size).map(|i| format!("t{i}")).collect();
        let mut manifest = StreamingManifest {
            model_name: "synthetic_qwen3".into(),
            model_type: "qwen3moe".into(),
            hidden_size: hidden,
            intermediate_size: 5472, // simulate dense feed_forward_length leak
            num_layers: 1,
            num_experts: 1,
            top_k: 1,
            page_alignment_bytes: 4096,
            shards: vec![ShardDescriptor {
                layer: 0,
                expert: 0,
                tensor_name: "pack_w1_w3_w2".into(),
                filename: "experts.tefq".into(),
                format: "Q4_K+Q4_K+Q6_K".into(),
                offset: 0,
                size_bytes: pack.len(),
                sha256: "synthetic".into(),
                w1_dtype: Some("Q4_K".into()),
                w1_offset: Some(0),
                w1_bytes: Some(w1.len()),
                w3_dtype: Some("Q4_K".into()),
                w3_offset: Some(w1.len()),
                w3_bytes: Some(w3.len()),
                w2_dtype: Some("Q6_K".into()),
                w2_offset: Some(w1.len() + w3.len()),
                w2_bytes: Some(w2.len()),
            }],
            learned_pinned_experts: Vec::new(),
            gguf_arch: Some(GgufArchMetadata {
                architecture: "qwen3moe".into(),
                block_count: 1,
                embedding_length: hidden,
                feed_forward_length: 5472,
                head_count: 4,
                head_count_kv: 4,
                rope_freq_base: 10000.0,
                rms_epsilon: 1e-6,
                expert_count: 1,
                expert_used_count: 1,
                context_length: 128,
                ..Default::default()
            }),
            tokenizer: Some(GgufTokenizerMetadata {
                model: "gpt2".into(),
                pre: Some("qwen2".into()),
                bos_token_id: Some(0),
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
        std::fs::write(dir.join("manifest.json"), serde_json::to_string(&manifest).unwrap())
            .unwrap();

        let engine = TefqMoeEngine::load(
            &dir,
            TefqLoadOptions {
                force_cpu: true,
                ..Default::default()
            },
        )
        .expect("load must recover intermediate_size=256 from shard dimensions");
        assert_eq!(engine.intermediate_size, 256);
        assert_eq!(engine.spec.expert_ffn_dim, 256);

        // Truncated w1_bytes must fail validation at load time rather than running OOB
        manifest.shards[0].w1_bytes = Some(144);
        std::fs::write(dir.join("manifest.json"), serde_json::to_string(&manifest).unwrap())
            .unwrap();
        let err = TefqMoeEngine::load(
            &dir,
            TefqLoadOptions {
                force_cpu: true,
                ..Default::default()
            },
        )
        .err()
        .expect("truncated shard must be rejected");
        assert!(err.contains("smaller than expected"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
