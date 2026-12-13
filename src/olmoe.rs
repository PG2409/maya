//! Native `OLMoE-1B-7B` Inference Engine, Embedded GGUF BPE Tokenizer,
//! Pre-RoPE `q_norm`/`k_norm`, and Dual Direct-GPU / Capped 4-Tier
//! `WindowsIoRingStorage` Streaming Runtime.

use crate::convert::{GgufTokenizerMetadata, ShardDescriptor, StreamingManifest};
use crate::gpu_runtime::{FusedSwigluArgs, TefqGpuRuntime as OlmoeGpuRuntime};
use crate::model::LayerKvCache;
use crate::sparse::{dequantize_q4_k_slice, matvec_q4_k_cpu, matvec_q6_k_cpu};
use cudarc::driver::CudaSlice;
use sri_hal::{
    stage_sub_chunks, AlignedPageBuffer, IoReadRequest, PinnedBufferSlice, RegisteredBufferId,
    RegisteredFileHandle, StorageBackend, STORAGE_PAGE_ALIGN,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;
use tokenizers::{AddedToken, Tokenizer};

/// Build a `tokenizers::Tokenizer` directly from GGUF KV tokenizer metadata
/// (`tokens`, `merges`, `bos_token_id`, `eos_token_id`, `model = "gpt2"`, `pre = "olmo"`).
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

    let tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": serde_json::Value::Null,
        "padding": serde_json::Value::Null,
        "added_tokens": [],
        "normalizer": { "type": "NFC" },
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "post_processor": serde_json::Value::Null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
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

    Ok(tokenizer)
}

/// Options controlling `TefqOlmoeEngine` loading, caps, and execution mode.
#[derive(Clone, Debug, Default)]
pub struct OlmoeLoadOptions {
    pub vram_cap_mb: Option<usize>,
    pub ram_cap_mb: Option<usize>,
    pub is_looped: bool,
    pub force_cpu: bool,
}

/// Sampling and generation parameters for `TefqOlmoeEngine`.
#[derive(Clone, Copy, Debug)]
pub struct OlmoeGenerateConfig {
    pub max_tokens: usize,
    pub greedy: bool,
    pub temperature: f32,
    pub seed: u64,
}

impl Default for OlmoeGenerateConfig {
    fn default() -> Self {
        Self {
            max_tokens: 64,
            greedy: true,
            temperature: 0.0,
            seed: 42,
        }
    }
}

/// Execution telemetry emitted by `TefqOlmoeEngine::generate`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OlmoeTelemetry {
    pub mode: String,
    pub hot_hits: u64,
    pub warm_hits: u64,
    pub cold_ioring_reads: u64,
    pub cold_nvme_bytes_read: u64,
    pub hot_capacity_experts: usize,
    pub warm_capacity_experts: usize,
    pub prefill_tokens: usize,
    pub prefill_tok_per_sec: f64,
    pub decode_tokens: usize,
    pub decode_tok_per_sec: f64,
}

/// Result returned by `TefqOlmoeEngine::generate`.
#[derive(Clone, Debug)]
pub struct OlmoeGenerateResult {
    pub text: String,
    pub tokens: Vec<u32>,
    pub generated_count: usize,
    pub telemetry: OlmoeTelemetry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WeightDtype {
    F32,
    Q4K,
    Q6K,
}

impl WeightDtype {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_uppercase().as_str() {
            "F32" => Ok(Self::F32),
            "Q4_K" => Ok(Self::Q4K),
            "Q6_K" => Ok(Self::Q6K),
            other => Err(format!("Unsupported OLMoE weight dtype '{other}'")),
        }
    }
}

enum MatrixWeight {
    Cpu {
        bytes: Vec<u8>,
        dtype: WeightDtype,
        rows: usize,
        cols: usize,
    },
    Gpu {
        slice: CudaSlice<u8>,
        dtype: WeightDtype,
        rows: usize,
        cols: usize,
    },
}

impl MatrixWeight {
    fn byte_len(&self) -> usize {
        match self {
            Self::Cpu { bytes, .. } => bytes.len(),
            Self::Gpu { slice, .. } => slice.len(),
        }
    }
}

struct OlmoeLayerWeights {
    attn_norm: Vec<f32>,
    attn_q: MatrixWeight,
    attn_k: MatrixWeight,
    attn_v: MatrixWeight,
    attn_output: MatrixWeight,
    attn_q_norm: Option<Vec<f32>>,
    attn_k_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn_gate_inp: Vec<f32>,
}

#[derive(Clone, Debug)]
struct ExpertCatalogEntry {
    offset: u64,
    size_bytes: usize,
    w1_offset: usize,
    w1_bytes: usize,
    w3_offset: usize,
    w3_bytes: usize,
    w2_offset: usize,
    w2_bytes: usize,
    w2_is_q6k: bool,
}

enum CachedExpert {
    Gpu {
        w1: CudaSlice<u8>,
        w3: CudaSlice<u8>,
        w2: CudaSlice<u8>,
        w2_is_q6k: bool,
    },
    CpuPack(Vec<u8>),
}

struct ColdIoRingReader {
    backend: Box<dyn StorageBackend>,
    file_handle: RegisteredFileHandle,
    stage_buf: AlignedPageBuffer,
    stage_buf_id: RegisteredBufferId,
    stage_ring_bytes: usize,
}

impl ColdIoRingReader {
    #[cfg(target_os = "windows")]
    fn open(tefq_path: &Path, stage_ring_bytes: usize) -> Result<Self, String> {
        let backend = sri_hal::windows_hal::WindowsIoRingStorage::new(16)?;
        let handles = backend.register_files_batch(&[tefq_path])?;
        let file_handle = *handles
            .first()
            .ok_or_else(|| "WindowsIoRingStorage returned empty file handle list".to_string())?;
        let aligned_stage = stage_ring_bytes.max(STORAGE_PAGE_ALIGN * 2);
        let mut stage_buf = AlignedPageBuffer::try_new(aligned_stage)?;
        let slices = [PinnedBufferSlice::from_aligned_page_buf(&mut stage_buf)];
        let buf_ids = backend.register_buffers_batch(&slices)?;
        let stage_buf_id = *buf_ids
            .first()
            .ok_or_else(|| "WindowsIoRingStorage returned empty buffer ID list".to_string())?;
        Ok(Self {
            backend: Box::new(backend),
            file_handle,
            stage_buf,
            stage_buf_id,
            stage_ring_bytes: aligned_stage,
        })
    }

    #[cfg(not(target_os = "windows"))]
    fn open(_tefq_path: &Path, _stage_ring_bytes: usize) -> Result<Self, String> {
        Err("WindowsIoRingStorage is only available on Windows".into())
    }

    fn read_expert_pack(&mut self, offset: u64, size_bytes: usize) -> Result<Vec<u8>, String> {
        let mut out = self.read_expert_packs_batch(&[(offset, size_bytes)])?;
        out.pop()
            .ok_or_else(|| "IoRing single cold read returned empty result".to_string())
    }

    fn read_expert_packs_batch(&mut self, items: &[(u64, usize)]) -> Result<Vec<Vec<u8>>, String> {
        const MAX_IORING_QD: usize = 16;
        if items.is_empty() {
            return Ok(Vec::new());
        }

        let mut results: Vec<Vec<u8>> = Vec::with_capacity(items.len());
        let mut idx = 0usize;

        while idx < items.len() {
            let mut reqs: Vec<IoReadRequest> = Vec::with_capacity(MAX_IORING_QD);
            let mut layout: Vec<(usize, usize)> = Vec::with_capacity(MAX_IORING_QD);
            let mut stage_cursor = 0usize;

            while idx < items.len() && reqs.len() < MAX_IORING_QD {
                let (offset, size_bytes) = items[idx];
                let aligned_len = size_bytes.div_ceil(STORAGE_PAGE_ALIGN) * STORAGE_PAGE_ALIGN;
                if aligned_len > self.stage_buf.len() {
                    return Err(format!(
                        "Expert pack size {aligned_len} exceeds registered STAGE buffer {}",
                        self.stage_buf.len()
                    ));
                }
                if stage_cursor + aligned_len > self.stage_buf.len() {
                    break;
                }
                reqs.push(IoReadRequest {
                    file: self.file_handle,
                    file_offset: offset,
                    dst_buf: self.stage_buf_id,
                    dst_offset: stage_cursor as u32,
                    len: aligned_len as u32,
                    user_tag: reqs.len() as u64,
                });
                layout.push((stage_cursor, size_bytes));
                stage_cursor += aligned_len;
                idx += 1;
            }

            self.backend.submit_batch(&reqs)?;
            let mut completions = Vec::with_capacity(reqs.len());
            self.backend.poll_completions(&mut completions, reqs.len())?;
            for (_, hr) in &completions {
                if *hr < 0 {
                    return Err(format!("IoRing cold read failed: HRESULT 0x{:08x}", *hr as u32));
                }
            }
            for &(dst_off, size_bytes) in &layout {
                results.push(self.stage_buf[dst_off..dst_off + size_bytes].to_vec());
            }
        }

        Ok(results)
    }
}

struct FourTierExpertStore {
    catalog: Vec<Vec<ExpertCatalogEntry>>,
    hot_capacity: usize,
    warm_capacity: usize,
    hot_cache: HashMap<(usize, usize), CachedExpert>,
    hot_lru: VecDeque<(usize, usize)>,
    warm_cache: HashMap<(usize, usize), Vec<u8>>,
    warm_lru: VecDeque<(usize, usize)>,
    ioring: Option<ColdIoRingReader>,
    fallback_file: Option<File>,
    hot_hits: u64,
    warm_hits: u64,
    cold_ioring_reads: u64,
    cold_nvme_bytes_read: u64,
}

impl FourTierExpertStore {
    fn touch_lru(lru: &mut VecDeque<(usize, usize)>, key: (usize, usize)) {
        if let Some(pos) = lru.iter().position(|&k| k == key) {
            lru.remove(pos);
        }
        lru.push_back(key);
    }

    fn insert_warm(&mut self, key: (usize, usize), pack: Vec<u8>) {
        if self.warm_capacity == 0 {
            return;
        }
        if self.warm_cache.contains_key(&key) {
            Self::touch_lru(&mut self.warm_lru, key);
            return;
        }
        while self.warm_cache.len() >= self.warm_capacity {
            if let Some(evicted) = self.warm_lru.pop_front() {
                self.warm_cache.remove(&evicted);
            } else {
                break;
            }
        }
        self.warm_cache.insert(key, pack);
        self.warm_lru.push_back(key);
    }

    fn promote_to_hot(
        &mut self,
        key: (usize, usize),
        pack: &[u8],
        gpu: Option<&OlmoeGpuRuntime>,
    ) -> Result<(), String> {
        if self.hot_capacity == 0 {
            return Err("HOT cache capacity must be >= 1".into());
        }
        let entry = &self.catalog[key.0][key.1];
        let cached = if let Some(rt) = gpu {
            let w1 = rt.upload_u8(&pack[entry.w1_offset..entry.w1_offset + entry.w1_bytes])?;
            let w3 = rt.upload_u8(&pack[entry.w3_offset..entry.w3_offset + entry.w3_bytes])?;
            let w2 = rt.upload_u8(&pack[entry.w2_offset..entry.w2_offset + entry.w2_bytes])?;
            rt.synchronize_transfer()?;
            CachedExpert::Gpu {
                w1,
                w3,
                w2,
                w2_is_q6k: entry.w2_is_q6k,
            }
        } else {
            CachedExpert::CpuPack(pack.to_vec())
        };

        while self.hot_cache.len() >= self.hot_capacity {
            if let Some(evicted) = self.hot_lru.pop_front() {
                if let Some(CachedExpert::CpuPack(ev_pack)) = self.hot_cache.remove(&evicted) {
                    self.insert_warm(evicted, ev_pack);
                }
            } else {
                break;
            }
        }
        self.hot_cache.insert(key, cached);
        self.hot_lru.push_back(key);
        Ok(())
    }

    fn read_cold_pack(&mut self, key: (usize, usize)) -> Result<Vec<u8>, String> {
        let entry = &self.catalog[key.0][key.1];
        let offset = entry.offset;
        let size_bytes = entry.size_bytes;

        let pack = if let Some(ioring) = &mut self.ioring {
            ioring.read_expert_pack(offset, size_bytes)?
        } else if let Some(file) = &mut self.fallback_file {
            let mut buf = vec![0u8; size_bytes];
            file.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
            file.read_exact(&mut buf).map_err(|e| e.to_string())?;
            buf
        } else {
            return Err("No cold storage backend available for experts.tefq".into());
        };

        self.cold_ioring_reads += 1;
        self.cold_nvme_bytes_read += size_bytes as u64;
        Ok(pack)
    }

    fn ensure_expert_hot(
        &mut self,
        layer: usize,
        expert: usize,
        gpu: Option<&OlmoeGpuRuntime>,
    ) -> Result<(), String> {
        let key = (layer, expert);
        if self.hot_cache.contains_key(&key) {
            self.hot_hits += 1;
            Self::touch_lru(&mut self.hot_lru, key);
            return Ok(());
        }

        if let Some(pack) = self.warm_cache.remove(&key) {
            self.warm_hits += 1;
            if let Some(pos) = self.warm_lru.iter().position(|&k| k == key) {
                self.warm_lru.remove(pos);
            }
            self.promote_to_hot(key, &pack, gpu)?;
            return Ok(());
        }

        let pack = self.read_cold_pack(key)?;
        if self.warm_capacity > 0 {
            self.insert_warm(key, pack.clone());
        }
        self.promote_to_hot(key, &pack, gpu)?;
        Ok(())
    }

    fn stage_cold_experts_batch(
        &mut self,
        layer: usize,
        cold_ids: &[u32],
        gpu: Option<&OlmoeGpuRuntime>,
    ) -> Result<(), String> {
        if cold_ids.is_empty() {
            return Ok(());
        }
        let Some(stage_bytes) = self.ioring.as_ref().map(|r| r.stage_ring_bytes) else {
            for &eid in cold_ids {
                self.ensure_expert_hot(layer, eid as usize, gpu)?;
            }
            return Ok(());
        };
        let exp_bytes = self.catalog[layer][0].size_bytes;
        for chunk in stage_sub_chunks(cold_ids, exp_bytes, stage_bytes) {
            let items: Vec<(u64, usize)> = chunk
                .iter()
                .map(|&eid| {
                    let entry = &self.catalog[layer][eid as usize];
                    (entry.offset, entry.size_bytes)
                })
                .collect();
            let packs = self
                .ioring
                .as_mut()
                .ok_or_else(|| "IoRing reader missing during batch stage".to_string())?
                .read_expert_packs_batch(&items)?;
            for (&eid, pack) in chunk.iter().zip(packs) {
                let key = (layer, eid as usize);
                self.cold_ioring_reads += 1;
                self.cold_nvme_bytes_read += pack.len() as u64;
                if self.warm_capacity > 0 {
                    self.insert_warm(key, pack.clone());
                }
                self.promote_to_hot(key, &pack, gpu)?;
            }
        }
        Ok(())
    }
}

struct OlmoeGpuScratch {
    d_in_hidden: CudaSlice<f32>,
    d_attn_out: CudaSlice<f32>,
    d_q: CudaSlice<f32>,
    d_k: CudaSlice<f32>,
    d_v: CudaSlice<f32>,
    d_o: CudaSlice<f32>,
    d_inter: CudaSlice<f32>,
    d_exp_out: CudaSlice<f32>,
    d_ffn_accum: CudaSlice<f32>,
    d_logits_vocab: CudaSlice<f32>,
}

impl OlmoeGpuScratch {
    fn new(
        rt: &OlmoeGpuRuntime,
        hidden_size: usize,
        q_dim: usize,
        kv_dim: usize,
        intermediate_size: usize,
        vocab_size: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            d_in_hidden: rt.alloc_f32(hidden_size)?,
            d_attn_out: rt.alloc_f32(q_dim)?,
            d_q: rt.alloc_f32(q_dim)?,
            d_k: rt.alloc_f32(kv_dim)?,
            d_v: rt.alloc_f32(kv_dim)?,
            d_o: rt.alloc_f32(hidden_size)?,
            d_inter: rt.alloc_f32(intermediate_size)?,
            d_exp_out: rt.alloc_f32(hidden_size)?,
            d_ffn_accum: rt.alloc_f32(hidden_size)?,
            d_logits_vocab: rt.alloc_f32(vocab_size)?,
        })
    }
}

/// Native `OLMoE-1B-7B` execution engine supporting Direct GPU residency and
/// bounded 4-tier `WindowsIoRingStorage` NVMe streaming.
pub struct TefqOlmoeEngine {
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
    rope_theta: f32,
    rms_eps: f32,
    vocab_size: usize,
    token_embd_bytes: Vec<u8>,
    token_embd_row_bytes: usize,
    output_norm: Vec<f32>,
    output_weight: MatrixWeight,
    layers: Vec<OlmoeLayerWeights>,
    experts: FourTierExpertStore,
    gpu: Option<OlmoeGpuRuntime>,
    gpu_scratch: Option<OlmoeGpuScratch>,
    mode_name: String,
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

fn apply_neox_rope(
    q: &mut [f32],
    k: &mut [f32],
    pos: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
) {
    let half_dim = head_dim / 2;
    let mut cos = vec![0.0f32; half_dim];
    let mut sin = vec![0.0f32; half_dim];
    for i in 0..half_dim {
        let freq = 1.0f32 / rope_theta.powf((2 * i) as f32 / head_dim as f32);
        let angle = (pos as f32) * freq;
        cos[i] = angle.cos();
        sin[i] = angle.sin();
    }

    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..half_dim {
            let x0 = q[base + i];
            let x1 = q[base + i + half_dim];
            q[base + i] = x0 * cos[i] - x1 * sin[i];
            q[base + i + half_dim] = x0 * sin[i] + x1 * cos[i];
        }
    }

    for h in 0..num_kv_heads {
        let base = h * head_dim;
        for i in 0..half_dim {
            let x0 = k[base + i];
            let x1 = k[base + i + half_dim];
            k[base + i] = x0 * cos[i] - x1 * sin[i];
            k[base + i + half_dim] = x0 * sin[i] + x1 * cos[i];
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

fn sample_next_token(logits: &[f32], cfg: &OlmoeGenerateConfig, rng_state: &mut u64) -> u32 {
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

impl TefqOlmoeEngine {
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

    pub fn load<P: AsRef<Path>>(dir: P, opts: OlmoeLoadOptions) -> Result<Self, String> {
        let dir = dir.as_ref();
        let manifest_raw = std::fs::read_to_string(dir.join("manifest.json"))
            .map_err(|e| format!("Failed to read manifest.json: {e}"))?;
        let manifest: StreamingManifest = serde_json::from_str(&manifest_raw)
            .map_err(|e| format!("Failed to parse manifest.json: {e}"))?;

        if opts.is_looped {
            return Err(format!(
                "Looped Recurrent-Depth (--looped) is disallowed on '{}' (only permitted on tinymoe / weight-tied checkpoints)",
                manifest.model_type
            ));
        }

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
        let intermediate_size = manifest.intermediate_size;
        let num_layers = manifest.num_layers;
        let num_experts = manifest.num_experts;
        let top_k = manifest.top_k;
        let num_heads = arch.map_or(16, |a| a.head_count.max(1));
        let num_kv_heads = arch.map_or(num_heads, |a| a.head_count_kv.max(1));
        let head_dim = hidden_size / num_heads;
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
        let vocab_size = embd_desc.shape.get(1).copied().unwrap_or(50304);
        let token_embd_bytes = read_bytes_at(&mut base_file, embd_desc.offset, embd_desc.size_bytes)?;
        let token_embd_row_bytes = token_embd_bytes.len() / vocab_size.max(1);

        let out_norm_desc = base_map
            .get("output_norm.weight")
            .ok_or_else(|| "Missing output_norm.weight in base_weights".to_string())?;
        let output_norm = bytes_to_f32_vec(&read_bytes_at(
            &mut base_file,
            out_norm_desc.offset,
            out_norm_desc.size_bytes,
        )?)?;

        let est_total_expert_bytes: usize = manifest.shards.iter().map(|s| s.size_bytes).sum();
        let est_base_gpu_bytes: usize = if opts.force_cpu {
            0
        } else {
            let mut sum = base_map.get("output.weight").map_or(0, |d| d.size_bytes);
            for l in 0..num_layers {
                for suffix in ["attn_q", "attn_k", "attn_v", "attn_output"] {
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
            context_len: arch.map_or(4096, |a| a.context_length.clamp(1, 4096)),
            kv_dtype: crate::budget::KvDtype::F16,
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

        let gpu = if opts.force_cpu {
            None
        } else {
            OlmoeGpuRuntime::new().ok()
        };

        let load_matrix = |file: &mut File,
                           name: &str,
                           rows: usize,
                           cols: usize,
                           gpu_rt: Option<&OlmoeGpuRuntime>|
         -> Result<MatrixWeight, String> {
            let desc = base_map
                .get(name)
                .ok_or_else(|| format!("Missing {name} in base_weights"))?;
            let dtype = WeightDtype::parse(&desc.dtype)?;
            let bytes = read_bytes_at(file, desc.offset, desc.size_bytes)?;
            if let Some(rt) = gpu_rt {
                let slice = rt.upload_u8(&bytes)?;
                rt.synchronize_transfer()?;
                Ok(MatrixWeight::Gpu {
                    slice,
                    dtype,
                    rows,
                    cols,
                })
            } else {
                Ok(MatrixWeight::Cpu {
                    bytes,
                    dtype,
                    rows,
                    cols,
                })
            }
        };

        let output_weight = load_matrix(
            &mut base_file,
            "output.weight",
            vocab_size,
            hidden_size,
            gpu.as_ref(),
        )?;

        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let mut layers = Vec::with_capacity(num_layers);
        let mut resident_gpu_bytes = output_weight.byte_len();

        for l in 0..num_layers {
            let attn_norm_desc = base_map
                .get(format!("blk.{l}.attn_norm.weight").as_str())
                .ok_or_else(|| format!("Missing blk.{l}.attn_norm.weight"))?;
            let attn_norm = bytes_to_f32_vec(&read_bytes_at(
                &mut base_file,
                attn_norm_desc.offset,
                attn_norm_desc.size_bytes,
            )?)?;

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
            resident_gpu_bytes += attn_q.byte_len()
                + attn_k.byte_len()
                + attn_v.byte_len()
                + attn_output.byte_len();

            let attn_q_norm = match base_map.get(format!("blk.{l}.attn_q_norm.weight").as_str()) {
                Some(d) => Some(bytes_to_f32_vec(&read_bytes_at(
                    &mut base_file,
                    d.offset,
                    d.size_bytes,
                )?)?),
                None => None,
            };
            let attn_k_norm = match base_map.get(format!("blk.{l}.attn_k_norm.weight").as_str()) {
                Some(d) => Some(bytes_to_f32_vec(&read_bytes_at(
                    &mut base_file,
                    d.offset,
                    d.size_bytes,
                )?)?),
                None => None,
            };

            let ffn_norm_desc = base_map
                .get(format!("blk.{l}.ffn_norm.weight").as_str())
                .ok_or_else(|| format!("Missing blk.{l}.ffn_norm.weight"))?;
            let ffn_norm = bytes_to_f32_vec(&read_bytes_at(
                &mut base_file,
                ffn_norm_desc.offset,
                ffn_norm_desc.size_bytes,
            )?)?;

            let gate_desc = base_map
                .get(format!("blk.{l}.ffn_gate_inp.weight").as_str())
                .ok_or_else(|| format!("Missing blk.{l}.ffn_gate_inp.weight"))?;
            let ffn_gate_inp = bytes_to_f32_vec(&read_bytes_at(
                &mut base_file,
                gate_desc.offset,
                gate_desc.size_bytes,
            )?)?;

            layers.push(OlmoeLayerWeights {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_q_norm,
                attn_k_norm,
                ffn_norm,
                ffn_gate_inp,
            });
        }

        // Build [layer][expert] catalog from manifest.shards
        let mut catalog: Vec<Vec<Option<ExpertCatalogEntry>>> =
            vec![vec![None; num_experts]; num_layers];
        let mut total_expert_bytes = 0usize;
        let mut max_expert_bytes = 0usize;

        for s in &manifest.shards {
            let entry = Self::shard_to_catalog_entry(s)?;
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
        let avg_expert_bytes = (total_expert_bytes / total_experts.max(1)).max(1);
        let tefq_path = dir.join("experts.tefq");

        let kv_reserve = budget.kv_reserve_bytes;
        let host_resident_bytes = token_embd_bytes.len();
        let ap04_cap = crate::budget::ap04_stage_cap_bytes(hw_info.ram_free_bytes);

        let is_direct_gpu = gpu.is_some()
            && opts.vram_cap_mb.is_none()
            && opts.ram_cap_mb.is_none()
            && budget.effective_vram_bytes
                >= resident_gpu_bytes
                    + total_expert_bytes
                    + kv_reserve
                    + budget.cuda_ctx_bytes
                    + budget.scratch_bytes;

        let (hot_capacity, warm_capacity, mode_name, stage_bytes) = if is_direct_gpu {
            (total_experts, 0usize, "DirectGPU".to_string(), 0usize)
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

            let hot_budget = budget.effective_vram_bytes.saturating_sub(
                resident_gpu_bytes
                    + stage_bytes
                    + kv_reserve
                    + budget.cuda_ctx_bytes
                    + budget.scratch_bytes,
            );
            let hot_cap = (hot_budget / avg_expert_bytes).clamp(1, total_experts);

            let warm_budget = if opts.ram_cap_mb.is_some() {
                budget
                    .warm_cap_bytes
                    .saturating_sub(host_resident_bytes + stage_bytes)
            } else {
                budget.warm_cap_bytes
            };
            let warm_cap = warm_budget / avg_expert_bytes;

            let mode = if gpu.is_some() {
                "Capped4TierIoRing".to_string()
            } else {
                "CpuCapped4TierIoRing".to_string()
            };
            (hot_cap, warm_cap, mode, stage_bytes)
        };

        let ioring = if is_direct_gpu {
            None
        } else {
            let stage_ring = stage_bytes
                .min(max_expert_bytes * (top_k.max(1) * 2).max(2))
                .max(max_expert_bytes * 2)
                .max(STORAGE_PAGE_ALIGN * 2);
            ColdIoRingReader::open(&tefq_path, stage_ring).ok()
        };
        let fallback_file = if !is_direct_gpu && ioring.is_none() {
            Some(File::open(&tefq_path).map_err(|e| format!("Failed to open experts.tefq: {e}"))?)
        } else {
            None
        };

        let mut store = FourTierExpertStore {
            catalog,
            hot_capacity,
            warm_capacity,
            hot_cache: HashMap::with_capacity(hot_capacity),
            hot_lru: VecDeque::with_capacity(hot_capacity),
            warm_cache: HashMap::with_capacity(warm_capacity),
            warm_lru: VecDeque::with_capacity(warm_capacity),
            ioring,
            fallback_file,
            hot_hits: 0,
            warm_hits: 0,
            cold_ioring_reads: 0,
            cold_nvme_bytes_read: 0,
        };

        if is_direct_gpu {
            let mut file =
                File::open(&tefq_path).map_err(|e| format!("Failed to open experts.tefq: {e}"))?;
            for l in 0..num_layers {
                for e in 0..num_experts {
                    let entry = &store.catalog[l][e];
                    let pack = read_bytes_at(&mut file, entry.offset, entry.size_bytes)?;
                    store.promote_to_hot((l, e), &pack, gpu.as_ref())?;
                }
            }
        }

        let gpu_scratch = match gpu.as_ref() {
            Some(rt) => Some(OlmoeGpuScratch::new(
                rt,
                hidden_size,
                q_dim,
                kv_dim,
                intermediate_size,
                vocab_size,
            )?),
            None => None,
        };

        Ok(Self {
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
            rope_theta,
            rms_eps,
            vocab_size,
            token_embd_bytes,
            token_embd_row_bytes,
            output_norm,
            output_weight,
            layers,
            experts: store,
            gpu,
            gpu_scratch,
            mode_name,
        })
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
        let w2_is_q6k = s
            .w2_dtype
            .as_deref()
            .is_some_and(|d| d.eq_ignore_ascii_case("Q6_K"));
        Ok(ExpertCatalogEntry {
            offset: s.offset,
            size_bytes: s.size_bytes,
            w1_offset,
            w1_bytes,
            w3_offset,
            w3_bytes,
            w2_offset,
            w2_bytes,
            w2_is_q6k,
        })
    }

    fn run_matvec_into(
        rt: Option<&OlmoeGpuRuntime>,
        w: &MatrixWeight,
        input_host: &[f32],
        d_in: Option<&CudaSlice<f32>>,
        d_out: Option<&mut CudaSlice<f32>>,
        out_host: &mut [f32],
    ) -> Result<(), String> {
        match w {
            MatrixWeight::Cpu {
                bytes,
                dtype,
                rows,
                cols,
            } => {
                let res = match dtype {
                    WeightDtype::Q4K => matvec_q4_k_cpu(bytes, input_host, *rows, *cols),
                    WeightDtype::Q6K => matvec_q6_k_cpu(bytes, input_host, *rows, *cols),
                    WeightDtype::F32 => {
                        let f = bytes_to_f32_vec(bytes)?;
                        let mut out = vec![0.0f32; *rows];
                        matvec_f32_cpu(&f, input_host, *rows, *cols, &mut out);
                        out
                    }
                };
                out_host[..*rows].copy_from_slice(&res[..*rows]);
                Ok(())
            }
            MatrixWeight::Gpu {
                slice,
                dtype,
                rows,
                cols,
            } => {
                let rt = rt.ok_or_else(|| {
                    "GPU matrix weight present without GPU runtime".to_string()
                })?;
                let d_in = d_in.ok_or_else(|| "Missing persistent d_in scratch".to_string())?;
                let d_out = d_out.ok_or_else(|| "Missing persistent d_out scratch".to_string())?;
                match dtype {
                    WeightDtype::Q4K => rt.matvec_q4_k_into(slice.as_view(), d_in, d_out, *rows, *cols)?,
                    WeightDtype::Q6K => rt.matvec_q6_k_into(slice.as_view(), d_in, d_out, *rows, *cols)?,
                    WeightDtype::F32 => {
                        return Err("F32 GPU matrix matvec not supported; use Q4_K/Q6_K".into())
                    }
                }
                rt.download_f32_into(d_out, &mut out_host[..*rows])
            }
        }
    }

    fn run_expert_accum(
        &mut self,
        layer: usize,
        expert: usize,
        prob: f32,
        input_host: &[f32],
        ffn_cpu_accum: &mut [f32],
    ) -> Result<bool, String> {
        self.experts
            .ensure_expert_hot(layer, expert, self.gpu.as_ref())?;
        let entry = &self.experts.catalog[layer][expert];
        let cached = self
            .experts
            .hot_cache
            .get(&(layer, expert))
            .ok_or_else(|| format!("Expert ({layer}, {expert}) missing from HOT cache"))?;

        match cached {
            CachedExpert::Gpu {
                w1,
                w3,
                w2,
                w2_is_q6k,
            } => {
                let rt = self
                    .gpu
                    .as_ref()
                    .ok_or_else(|| "GPU expert cached without GPU runtime".to_string())?;
                let scratch = self
                    .gpu_scratch
                    .as_mut()
                    .ok_or_else(|| "GPU expert cached without GPU scratch".to_string())?;
                rt.fused_swiglu_into(
                    FusedSwigluArgs {
                        w1_weights: w1.as_view(),
                        w3_weights: w3.as_view(),
                        w2_weights: w2.as_view(),
                        input: &scratch.d_in_hidden,
                        hidden_dim: self.hidden_size,
                        inter_dim: self.intermediate_size,
                        w2_is_q6k: *w2_is_q6k,
                    },
                    &mut scratch.d_exp_out,
                    &mut scratch.d_inter,
                )?;
                rt.axpy_f32_inplace(
                    &mut scratch.d_ffn_accum,
                    &scratch.d_exp_out,
                    prob,
                    self.hidden_size,
                )?;
                Ok(true)
            }
            CachedExpert::CpuPack(pack) => {
                let w1_slice = &pack[entry.w1_offset..entry.w1_offset + entry.w1_bytes];
                let w3_slice = &pack[entry.w3_offset..entry.w3_offset + entry.w3_bytes];
                let w2_slice = &pack[entry.w2_offset..entry.w2_offset + entry.w2_bytes];
                let mut gate =
                    matvec_q4_k_cpu(w1_slice, input_host, self.intermediate_size, self.hidden_size);
                let up =
                    matvec_q4_k_cpu(w3_slice, input_host, self.intermediate_size, self.hidden_size);
                for (g, u) in gate.iter_mut().zip(up.iter()) {
                    let silu = *g / (1.0f32 + (-*g).exp());
                    *g = silu * *u;
                }
                let exp_out = if entry.w2_is_q6k {
                    matvec_q6_k_cpu(w2_slice, &gate, self.hidden_size, self.intermediate_size)
                } else {
                    matvec_q4_k_cpu(w2_slice, &gate, self.hidden_size, self.intermediate_size)
                };
                for d in 0..self.hidden_size {
                    ffn_cpu_accum[d] += prob * exp_out[d];
                }
                Ok(false)
            }
        }
    }

    pub fn forward_step(
        &mut self,
        token_id: u32,
        pos: usize,
        kv_caches: &mut [LayerKvCache],
        logits_out: &mut [f32],
    ) -> Result<(), String> {
        let tok_idx = token_id as usize;
        if tok_idx >= self.vocab_size {
            return Err(format!("Token ID {tok_idx} out of vocab range {}", self.vocab_size));
        }
        let embd_start = tok_idx * self.token_embd_row_bytes;
        let embd_end = embd_start + self.token_embd_row_bytes;
        let mut h = dequantize_q4_k_slice(
            &self.token_embd_bytes[embd_start..embd_end],
            1,
            self.hidden_size,
        );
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
        let mut gpu_ffn_accum = vec![0.0f32; self.hidden_size];
        let mut scores = Vec::new();
        let q_heads_per_kv = self.num_heads / self.num_kv_heads.max(1);
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        for (l, kv_cache) in kv_caches.iter_mut().enumerate().take(self.num_layers) {
            rms_norm_slice(&h, &self.layers[l].attn_norm, self.rms_eps, &mut h_norm);

            if let (Some(rt), Some(scratch)) = (self.gpu.as_ref(), self.gpu_scratch.as_mut()) {
                if matches!(self.layers[l].attn_q, MatrixWeight::Gpu { .. })
                    || matches!(self.layers[l].attn_k, MatrixWeight::Gpu { .. })
                    || matches!(self.layers[l].attn_v, MatrixWeight::Gpu { .. })
                {
                    rt.upload_f32_into(&h_norm, &mut scratch.d_in_hidden)?;
                }
                Self::run_matvec_into(
                    Some(rt),
                    &self.layers[l].attn_q,
                    &h_norm,
                    Some(&scratch.d_in_hidden),
                    Some(&mut scratch.d_q),
                    &mut q,
                )?;
                Self::run_matvec_into(
                    Some(rt),
                    &self.layers[l].attn_k,
                    &h_norm,
                    Some(&scratch.d_in_hidden),
                    Some(&mut scratch.d_k),
                    &mut k,
                )?;
                Self::run_matvec_into(
                    Some(rt),
                    &self.layers[l].attn_v,
                    &h_norm,
                    Some(&scratch.d_in_hidden),
                    Some(&mut scratch.d_v),
                    &mut v,
                )?;
            } else {
                Self::run_matvec_into(None, &self.layers[l].attn_q, &h_norm, None, None, &mut q)?;
                Self::run_matvec_into(None, &self.layers[l].attn_k, &h_norm, None, None, &mut k)?;
                Self::run_matvec_into(None, &self.layers[l].attn_v, &h_norm, None, None, &mut v)?;
            }

            // Pre-RoPE q_norm & k_norm (full hidden_dim RMSNorm before head splitting)
            if let Some(qn) = &self.layers[l].attn_q_norm {
                rms_norm_inplace(&mut q, qn, self.rms_eps);
            }
            if let Some(kn) = &self.layers[l].attn_k_norm {
                rms_norm_inplace(&mut k, kn, self.rms_eps);
            }

            apply_neox_rope(
                &mut q,
                &mut k,
                pos,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.rope_theta,
            );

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

            if let (Some(rt), Some(scratch)) = (self.gpu.as_ref(), self.gpu_scratch.as_mut()) {
                if matches!(self.layers[l].attn_output, MatrixWeight::Gpu { .. }) {
                    rt.upload_f32_into(&attn_out, &mut scratch.d_attn_out)?;
                }
                Self::run_matvec_into(
                    Some(rt),
                    &self.layers[l].attn_output,
                    &attn_out,
                    Some(&scratch.d_attn_out),
                    Some(&mut scratch.d_o),
                    &mut o_proj,
                )?;
            } else {
                Self::run_matvec_into(
                    None,
                    &self.layers[l].attn_output,
                    &attn_out,
                    None,
                    None,
                    &mut o_proj,
                )?;
            }
            for i in 0..self.hidden_size {
                h[i] += o_proj[i];
            }

            // MoE FFN
            rms_norm_slice(&h, &self.layers[l].ffn_norm, self.rms_eps, &mut h_norm);
            matvec_f32_cpu(
                &self.layers[l].ffn_gate_inp,
                &h_norm,
                self.num_experts,
                self.hidden_size,
                &mut router_logits,
            );

            // Softmax over 64 experts, Top-8, NO top-k probability renormalization (norm_topk_prob = false)
            let mut max_r = f32::NEG_INFINITY;
            for &r in &router_logits {
                if r > max_r {
                    max_r = r;
                }
            }
            let mut sum_r = 0.0f32;
            let mut probs = vec![0.0f32; self.num_experts];
            for (p, &r) in probs.iter_mut().zip(router_logits.iter()) {
                let e = (r - max_r).exp();
                *p = e;
                sum_r += e;
            }
            for p in &mut probs {
                *p /= sum_r.max(1e-9);
            }

            let mut ranked: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            ranked.truncate(self.top_k);

            // Stage cold expert union in a single IoRing batch per stage_sub_chunks slice
            let cold_ids: Vec<u32> = ranked
                .iter()
                .filter(|&&(eid, _)| {
                    !self.experts.hot_cache.contains_key(&(l, eid))
                        && !self.experts.warm_cache.contains_key(&(l, eid))
                })
                .map(|&(eid, _)| eid as u32)
                .collect();
            self.experts
                .stage_cold_experts_batch(l, &cold_ids, self.gpu.as_ref())?;

            if let (Some(rt), Some(scratch)) = (self.gpu.as_ref(), self.gpu_scratch.as_mut()) {
                rt.upload_f32_into(&h_norm, &mut scratch.d_in_hidden)?;
                rt.zero_f32(&mut scratch.d_ffn_accum)?;
            }

            ffn_out.fill(0.0);
            let mut any_gpu_expert = false;
            for &(eid, prob) in &ranked {
                if self.run_expert_accum(l, eid, prob, &h_norm, &mut ffn_out)? {
                    any_gpu_expert = true;
                }
            }

            if any_gpu_expert {
                if let (Some(rt), Some(scratch)) = (self.gpu.as_ref(), self.gpu_scratch.as_ref()) {
                    rt.download_f32_into(&scratch.d_ffn_accum, &mut gpu_ffn_accum)?;
                }
                for d in 0..self.hidden_size {
                    h[d] += ffn_out[d] + gpu_ffn_accum[d];
                }
            } else {
                for d in 0..self.hidden_size {
                    h[d] += ffn_out[d];
                }
            }
        }

        rms_norm_slice(&h, &self.output_norm, self.rms_eps, &mut h_norm);
        if let (Some(rt), Some(scratch)) = (self.gpu.as_ref(), self.gpu_scratch.as_mut()) {
            if matches!(self.output_weight, MatrixWeight::Gpu { .. }) {
                rt.upload_f32_into(&h_norm, &mut scratch.d_in_hidden)?;
            }
            Self::run_matvec_into(
                Some(rt),
                &self.output_weight,
                &h_norm,
                Some(&scratch.d_in_hidden),
                Some(&mut scratch.d_logits_vocab),
                &mut logits_out[..self.vocab_size],
            )?;
        } else {
            Self::run_matvec_into(
                None,
                &self.output_weight,
                &h_norm,
                None,
                None,
                &mut logits_out[..self.vocab_size],
            )?;
        }
        Ok(())
    }

    pub fn generate(
        &mut self,
        prompt: &str,
        cfg: &OlmoeGenerateConfig,
    ) -> Result<OlmoeGenerateResult, String> {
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

        self.experts.hot_hits = 0;
        self.experts.warm_hits = 0;
        self.experts.cold_ioring_reads = 0;
        self.experts.cold_nvme_bytes_read = 0;

        let mut kv_caches = vec![LayerKvCache::default(); self.num_layers];
        let mut logits = vec![0.0f32; self.vocab_size];
        let mut pos = 0usize;

        let prefill_start = Instant::now();
        for &tok in &prompt_tokens {
            self.forward_step(tok, pos, &mut kv_caches, &mut logits)?;
            pos += 1;
        }
        let prefill_secs = prefill_start.elapsed().as_secs_f64().max(1e-6);

        let mut rng_state = cfg.seed.max(1);
        let mut generated = Vec::new();
        let decode_start = Instant::now();

        for _ in 0..cfg.max_tokens {
            let next_tok = sample_next_token(&logits, cfg, &mut rng_state);
            generated.push(next_tok);
            if Some(next_tok) == self.eos_token_id {
                break;
            }
            self.forward_step(next_tok, pos, &mut kv_caches, &mut logits)?;
            pos += 1;
        }
        let decode_secs = decode_start.elapsed().as_secs_f64().max(1e-6);

        let mut all_tokens = prompt_tokens.clone();
        all_tokens.extend_from_slice(&generated);
        let text = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| format!("Detokenization failed: {e}"))?;

        let telemetry = OlmoeTelemetry {
            mode: self.mode_name.clone(),
            hot_hits: self.experts.hot_hits,
            warm_hits: self.experts.warm_hits,
            cold_ioring_reads: self.experts.cold_ioring_reads,
            cold_nvme_bytes_read: self.experts.cold_nvme_bytes_read,
            hot_capacity_experts: self.experts.hot_capacity,
            warm_capacity_experts: self.experts.warm_capacity,
            prefill_tokens: prompt_tokens.len(),
            prefill_tok_per_sec: prompt_tokens.len() as f64 / prefill_secs,
            decode_tokens: generated.len(),
            decode_tok_per_sec: generated.len() as f64 / decode_secs,
        };

        Ok(OlmoeGenerateResult {
            text,
            tokens: all_tokens,
            generated_count: generated.len(),
            telemetry,
        })
    }
}
