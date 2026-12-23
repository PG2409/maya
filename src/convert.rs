//! Offline Shard Converter and Learned Pinning Profiler.
//!
//! Implements Safetensors and Direct-I/O GGUF conversion into 4096-byte
//! page-aligned contiguous `.tefq` expert packs (`[W1, W3, W2]`) and
//! `base_weights.bin` + `manifest.json` with zero lossy re-quantization.

#[cfg(any(test, feature = "research"))]
use crate::model::CausalMoEModel;
use crate::os_prefetch::{AlignedBuffer, DirectIoReader, PAGE_SECTOR_ALIGNMENT};
#[cfg(any(test, feature = "research"))]
use crate::quant::{quantize_iq2_xxs_slice, quantize_q4_k_slice};
use serde::{Deserialize, Serialize};
use sri_hal::{KvStrategy, ModelAdapter, ModelSpec, QuantKind, RoutingFunc, StorageBackend};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

/// Zero-dependency standard FIPS 180-4 SHA-256 implementation.
pub fn sha256_digest(data: &[u8]) -> String {
    let mut s = Sha256::new();
    s.update(data);
    s.finish()
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
    0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// SHA-256 fed in pieces, for files too large to hold in memory.
pub struct Sha256 {
    h: [u32; 8],
    /// Bytes waiting for a full 64-byte block.
    pending: Vec<u8>,
    len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            pending: Vec::with_capacity(64),
            len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.len += data.len() as u64;
        if !self.pending.is_empty() {
            let take = data.len().min(64 - self.pending.len());
            self.pending.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.pending.len() < 64 {
                return;
            }
            let block = std::mem::take(&mut self.pending);
            sha256_blocks(&mut self.h, &block);
        }
        let whole = data.len() - data.len() % 64;
        sha256_blocks(&mut self.h, &data[..whole]);
        self.pending.extend_from_slice(&data[whole..]);
    }

    pub fn finish(mut self) -> String {
        let bit_len = self.len * 8;
        let mut msg = std::mem::take(&mut self.pending);
        msg.push(0x80);
        while (msg.len() % 64) != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());
        sha256_blocks(&mut self.h, &msg);
        let mut hex = String::with_capacity(64);
        for val in self.h {
            hex.push_str(&format!("{val:08x}"));
        }
        hex
    }
}

fn sha256_blocks(h: &mut [u32; 8], data: &[u8]) {
    for chunk in data.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        let (word_chunks, _) = chunk.as_chunks::<4>();
        for (slot, &bytes4) in w.iter_mut().take(16).zip(word_chunks) {
            *slot = u32::from_be_bytes(bytes4);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }

        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut h_val = h[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h_val
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h_val = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(h_val);
    }
}

const DIRECT_IO_WINDOW_BYTES: usize = 4 * 1024 * 1024; // 4 MiB page-aligned buffer

/// Expert shard descriptor in the manifest.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardDescriptor {
    pub layer: usize,
    pub expert: usize,
    pub tensor_name: String,
    pub filename: String,
    pub format: String,
    #[serde(default)]
    pub offset: u64,
    pub size_bytes: usize,
    pub sha256: String,
    #[serde(default)]
    pub w1_dtype: Option<String>,
    #[serde(default)]
    pub w1_offset: Option<usize>,
    #[serde(default)]
    pub w1_bytes: Option<usize>,
    #[serde(default)]
    pub w3_dtype: Option<String>,
    #[serde(default)]
    pub w3_offset: Option<usize>,
    #[serde(default)]
    pub w3_bytes: Option<usize>,
    #[serde(default)]
    pub w2_dtype: Option<String>,
    #[serde(default)]
    pub w2_offset: Option<usize>,
    #[serde(default)]
    pub w2_bytes: Option<usize>,
}

/// Resident base weight descriptor stored in `base_weights.bin`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BaseWeightDescriptor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub size_bytes: usize,
}

/// Architecture metadata extracted from GGUF KV headers.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GgufArchMetadata {
    pub architecture: String,
    pub block_count: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub rope_freq_base: f32,
    pub rms_epsilon: f32,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub context_length: usize,
    #[serde(default)]
    pub attention_key_length: Option<usize>,
    #[serde(default)]
    pub attention_value_length: Option<usize>,
    #[serde(default)]
    pub rope_dimension_count: Option<usize>,
    #[serde(default)]
    pub expert_weights_norm: Option<bool>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

/// Embedded tokenizer metadata extracted from GGUF KV headers.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GgufTokenizerMetadata {
    pub model: String,
    pub pre: Option<String>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    #[serde(default)]
    pub add_bos_token: Option<bool>,
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
    pub scores: Vec<f32>,
    #[serde(default)]
    pub token_types: Vec<i32>,
    #[serde(default)]
    pub padding_token_id: Option<u32>,
    #[serde(default)]
    pub chat_template: Option<String>,
}

/// Persistent streaming manifest saved as `manifest.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreamingManifest {
    pub model_name: String,
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub page_alignment_bytes: usize,
    pub shards: Vec<ShardDescriptor>,
    pub learned_pinned_experts: Vec<(usize, usize)>, // (layer, expert)
    #[serde(default)]
    pub gguf_arch: Option<GgufArchMetadata>,
    #[serde(default)]
    pub tokenizer: Option<GgufTokenizerMetadata>,
    #[serde(default)]
    pub base_weights_file: Option<String>,
    #[serde(default)]
    pub base_weights: Vec<BaseWeightDescriptor>,
}

/// Aligns a byte buffer to the nearest 4096-byte page boundary by zero-padding.
pub fn pad_to_4096_page_boundary(data: &mut Vec<u8>) {
    let remainder = data.len() % PAGE_SECTOR_ALIGNMENT;
    if remainder != 0 {
        let padding = PAGE_SECTOR_ALIGNMENT - remainder;
        data.resize(data.len() + padding, 0u8);
    }
}

/// Converts a local Safetensors model directory or `.gguf` file into 4096-byte
/// page-aligned `.tefq` expert packs + `manifest.json`.
// The early `return` is needed when `research` is on (more code follows) but is the tail otherwise.
#[allow(clippy::needless_return)]
pub fn convert_model_to_tefq_shards<P: AsRef<Path>, Q: AsRef<Path>>(
    model_path: P,
    out_dir: Q,
    calibration_prompts: &[&str],
) -> Result<StreamingManifest, String> {
    let model_path = model_path.as_ref();
    let out_dir = out_dir.as_ref();
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create output directory: {}", e))?;

    if model_path.is_file()
        && model_path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return convert_gguf_to_tefq_shards(model_path, out_dir);
    }

    #[cfg(not(any(test, feature = "research")))]
    {
        let _ = calibration_prompts;
        return Err(
            "Safetensors CausalMoEModel conversion requires the 'research' feature; pass a .gguf file"
                .to_string(),
        );
    }

    #[cfg(any(test, feature = "research"))]
    {
        println!("Loading source model from {}...", model_path.display());
        let model = CausalMoEModel::load_from_dir(model_path)?;

    let num_layers = model.layers.len();
    let num_experts = model.config.num_local_experts;
    let mut shards = Vec::new();

    println!(
        "Converting {} layers ({} experts/layer) into page-aligned TEFQ shards...",
        num_layers, num_experts
    );

    for l in 0..num_layers {
        let layer = &model.layers[l];
        for e in 0..num_experts {
            let expert = &layer.moe.experts[e];

            // Shard 0: W1 (Gate/Inter) in Q4_K
            let mut w1_bytes =
                quantize_q4_k_slice(&expert.w1.weights, expert.w1.rows, expert.w1.cols);
            pad_to_4096_page_boundary(&mut w1_bytes);
            let w1_filename = format!("layer_{}_expert_{}_w1_q4k.tefq", l, e);
            let w1_sha256 = write_atomic_shard(out_dir, &w1_filename, &w1_bytes)?;
            shards.push(ShardDescriptor {
                layer: l,
                expert: e,
                tensor_name: "w1".into(),
                filename: w1_filename,
                format: "Q4_K".into(),
                offset: 0,
                size_bytes: w1_bytes.len(),
                sha256: w1_sha256,
                w1_dtype: Some("Q4_K".into()),
                w1_offset: Some(0),
                w1_bytes: Some(w1_bytes.len()),
                w3_dtype: None,
                w3_offset: None,
                w3_bytes: None,
                w2_dtype: None,
                w2_offset: None,
                w2_bytes: None,
            });

            // Shard 1: W2 (Down) in Q4_K
            let mut w2_bytes =
                quantize_q4_k_slice(&expert.w2.weights, expert.w2.rows, expert.w2.cols);
            pad_to_4096_page_boundary(&mut w2_bytes);
            let w2_filename = format!("layer_{}_expert_{}_w2_q4k.tefq", l, e);
            let w2_sha256 = write_atomic_shard(out_dir, &w2_filename, &w2_bytes)?;
            shards.push(ShardDescriptor {
                layer: l,
                expert: e,
                tensor_name: "w2".into(),
                filename: w2_filename,
                format: "Q4_K".into(),
                offset: 0,
                size_bytes: w2_bytes.len(),
                sha256: w2_sha256,
                w1_dtype: None,
                w1_offset: None,
                w1_bytes: None,
                w3_dtype: None,
                w3_offset: None,
                w3_bytes: None,
                w2_dtype: Some("Q4_K".into()),
                w2_offset: Some(0),
                w2_bytes: Some(w2_bytes.len()),
            });

            // Shard 2: W3 (Up) in IQ2_XXS
            let mut w3_bytes =
                quantize_iq2_xxs_slice(&expert.w3.weights, expert.w3.rows, expert.w3.cols);
            pad_to_4096_page_boundary(&mut w3_bytes);
            let w3_filename = format!("layer_{}_expert_{}_w3_iq2.tefq", l, e);
            let w3_sha256 = write_atomic_shard(out_dir, &w3_filename, &w3_bytes)?;
            shards.push(ShardDescriptor {
                layer: l,
                expert: e,
                tensor_name: "w3".into(),
                filename: w3_filename,
                format: "IQ2_XXS".into(),
                offset: 0,
                size_bytes: w3_bytes.len(),
                sha256: w3_sha256,
                w1_dtype: None,
                w1_offset: None,
                w1_bytes: None,
                w3_dtype: Some("IQ2_XXS".into()),
                w3_offset: Some(0),
                w3_bytes: Some(w3_bytes.len()),
                w2_dtype: None,
                w2_offset: None,
                w2_bytes: None,
            });
        }
    }

    // 2. Profile usage over calibration prompts to find learned pin set
    println!(
        "Running calibration profiling over {} prompts...",
        calibration_prompts.len()
    );
    let learned_pinned_experts = profile_expert_usage(&model, calibration_prompts, 2)?;
    println!(
        "Learned pin set (top-2 hot experts per layer): {:?}",
        learned_pinned_experts
    );

    // 3. Write manifest.json
    let manifest = StreamingManifest {
        model_name: model_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("tinymoe")
            .into(),
        model_type: model.config.model_type.clone(),
        hidden_size: model.config.hidden_size,
        intermediate_size: model.config.intermediate_size,
        num_layers,
        num_experts,
        top_k: model.config.num_experts_per_tok,
        page_alignment_bytes: PAGE_SECTOR_ALIGNMENT,
        shards,
        learned_pinned_experts,
        gguf_arch: None,
        tokenizer: None,
        base_weights_file: None,
        base_weights: Vec::new(),
    };

    write_manifest(out_dir, &manifest)?;
        println!(
            "Successfully converted model to streaming TEFQ format at {}",
            out_dir.display()
        );

        Ok(manifest)
    }
}

fn write_manifest(out_dir: &Path, manifest: &StreamingManifest) -> Result<(), String> {
    let manifest_path = out_dir.join("manifest.json");
    let tmp_path = out_dir.join("manifest.json.tmp");
    let manifest_json = serde_json::to_string_pretty(manifest).map_err(|e| e.to_string())?;
    fs::write(&tmp_path, manifest_json)
        .map_err(|e| format!("Failed to write manifest: {}", e))?;
    fs::rename(&tmp_path, &manifest_path)
        .map_err(|e| format!("Failed to finalize manifest: {}", e))?;
    Ok(())
}

// ============================================================================
// Streaming Direct-I/O GGUF -> 4096-Aligned .tefq Converter (Zero memmap2)
// ============================================================================

/// Buffered 4 MiB page-aligned Direct-I/O stream reader (`FILE_FLAG_NO_BUFFERING`).
struct DirectIoStreamReader {
    reader: DirectIoReader,
    buf: AlignedBuffer,
    window_start: u64,
    window_len: usize,
    pos: u64,
}

impl DirectIoStreamReader {
    fn open(path: &Path) -> Result<Self, String> {
        let reader = DirectIoReader::open(path)
            .map_err(|e| format!("DirectIoReader::open({}) failed: {}", path.display(), e))?;
        let buf = AlignedBuffer::try_new(DIRECT_IO_WINDOW_BYTES)?;
        Ok(Self {
            reader,
            buf,
            window_start: 0,
            window_len: 0,
            pos: 0,
        })
    }

    fn position(&self) -> u64 {
        self.pos
    }

    fn seek_abs(&mut self, offset: u64) -> Result<(), String> {
        if offset > self.reader.file_size() {
            return Err(format!(
                "Seek offset {} past EOF {}",
                offset,
                self.reader.file_size()
            ));
        }
        self.pos = offset;
        Ok(())
    }

    fn refill_window(&mut self) -> Result<usize, String> {
        let aligned_start = (self.pos / PAGE_SECTOR_ALIGNMENT as u64) * PAGE_SECTOR_ALIGNMENT as u64;
        let read_bytes = self
            .reader
            .read_aligned(aligned_start, &mut self.buf)
            .map_err(|e| format!("DirectIoReader::read_aligned({}) failed: {}", aligned_start, e))?;
        self.window_start = aligned_start;
        self.window_len = read_bytes;
        Ok(read_bytes)
    }

    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), String> {
        self.seek_abs(offset)?;
        self.read_exact(dst).map_err(|e| e.to_string())
    }
}

impl Read for DirectIoStreamReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() || self.pos >= self.reader.file_size() {
            return Ok(0);
        }
        let window_end = self.window_start + self.window_len as u64;
        if self.pos < self.window_start || self.pos >= window_end {
            self.refill_window()
                .map_err(std::io::Error::other)?;
            if self.window_len == 0 {
                return Ok(0);
            }
        }
        let in_win = (self.pos - self.window_start) as usize;
        if in_win >= self.window_len {
            return Ok(0);
        }
        let avail = self.window_len - in_win;
        let n = avail.min(out.len());
        out[..n].copy_from_slice(&self.buf.as_slice()[in_win..in_win + n]);
        self.pos += n as u64;
        Ok(n)
    }
}

#[derive(Clone, Debug)]
enum GgufKvValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    StrArray(Vec<String>),
    F32Array(Vec<f32>),
    I32Array(Vec<i32>),
    OtherArray,
}

impl GgufKvValue {
    fn as_usize(&self) -> Option<usize> {
        match self {
            Self::U8(v) => Some(*v as usize),
            Self::I8(v) if *v >= 0 => Some(*v as usize),
            Self::U16(v) => Some(*v as usize),
            Self::I16(v) if *v >= 0 => Some(*v as usize),
            Self::U32(v) => Some(*v as usize),
            Self::I32(v) if *v >= 0 => Some(*v as usize),
            Self::U64(v) => usize::try_from(*v).ok(),
            Self::I64(v) if *v >= 0 => usize::try_from(*v).ok(),
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U8(v) => Some(*v as u32),
            Self::U16(v) => Some(*v as u32),
            Self::U32(v) => Some(*v),
            Self::I32(v) if *v >= 0 => Some(*v as u32),
            Self::U64(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
struct GgufTensorInfo {
    name: String,
    shape: Vec<usize>,
    ggml_type: u32,
    dtype_name: String,
    rel_offset: u64,
    size_bytes: usize,
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_str<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u64_le(r)? as usize;
    if len > 16 * 1024 * 1024 {
        return Err(format!("GGUF string too large: {len} bytes"));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    String::from_utf8(buf).map_err(|e| format!("Invalid UTF-8 in GGUF string: {e}"))
}

fn skip_gguf_scalar<R: Read>(r: &mut R, val_type: u32) -> Result<(), String> {
    let mut scratch = [0u8; 8];
    match val_type {
        0 | 1 | 7 => r.read_exact(&mut scratch[..1]).map_err(|e| e.to_string()),
        2 | 3 => r.read_exact(&mut scratch[..2]).map_err(|e| e.to_string()),
        4..=6 => r.read_exact(&mut scratch[..4]).map_err(|e| e.to_string()),
        10..=12 => r.read_exact(&mut scratch[..8]).map_err(|e| e.to_string()),
        8 => {
            let _ = read_gguf_str(r)?;
            Ok(())
        }
        9 => {
            let elem_type = read_u32_le(r)?;
            let count = read_u64_le(r)? as usize;
            for _ in 0..count {
                skip_gguf_scalar(r, elem_type)?;
            }
            Ok(())
        }
        _ => Err(format!("Unknown GGUF value type {val_type}")),
    }
}

fn read_gguf_kv_value<R: Read>(r: &mut R, val_type: u32) -> Result<GgufKvValue, String> {
    let mut b1 = [0u8; 1];
    let mut b2 = [0u8; 2];
    let mut b4 = [0u8; 4];
    let mut b8 = [0u8; 8];
    match val_type {
        0 => {
            r.read_exact(&mut b1).map_err(|e| e.to_string())?;
            Ok(GgufKvValue::U8(b1[0]))
        }
        1 => {
            r.read_exact(&mut b1).map_err(|e| e.to_string())?;
            Ok(GgufKvValue::I8(b1[0] as i8))
        }
        2 => {
            r.read_exact(&mut b2).map_err(|e| e.to_string())?;
            Ok(GgufKvValue::U16(u16::from_le_bytes(b2)))
        }
        3 => {
            r.read_exact(&mut b2).map_err(|e| e.to_string())?;
            Ok(GgufKvValue::I16(i16::from_le_bytes(b2)))
        }
        4 => {
            r.read_exact(&mut b4).map_err(|e| e.to_string())?;
            Ok(GgufKvValue::U32(u32::from_le_bytes(b4)))
        }
        5 => {
            r.read_exact(&mut b4).map_err(|e| e.to_string())?;
            Ok(GgufKvValue::I32(i32::from_le_bytes(b4)))
        }
        6 => {
            r.read_exact(&mut b4).map_err(|e| e.to_string())?;
            Ok(GgufKvValue::F32(f32::from_le_bytes(b4)))
        }
        7 => {
            r.read_exact(&mut b1).map_err(|e| e.to_string())?;
            Ok(GgufKvValue::Bool(b1[0] != 0))
        }
        8 => Ok(GgufKvValue::Str(read_gguf_str(r)?)),
        9 => {
            let elem_type = read_u32_le(r)?;
            let count = read_u64_le(r)? as usize;
            match elem_type {
                8 => {
                    let mut items = Vec::with_capacity(count.min(262_144));
                    for _ in 0..count {
                        items.push(read_gguf_str(r)?);
                    }
                    Ok(GgufKvValue::StrArray(items))
                }
                6 => {
                    let mut items = Vec::with_capacity(count.min(262_144));
                    for _ in 0..count {
                        r.read_exact(&mut b4).map_err(|e| e.to_string())?;
                        items.push(f32::from_le_bytes(b4));
                    }
                    Ok(GgufKvValue::F32Array(items))
                }
                5 => {
                    let mut items = Vec::with_capacity(count.min(262_144));
                    for _ in 0..count {
                        r.read_exact(&mut b4).map_err(|e| e.to_string())?;
                        items.push(i32::from_le_bytes(b4));
                    }
                    Ok(GgufKvValue::I32Array(items))
                }
                _ => {
                    for _ in 0..count {
                        skip_gguf_scalar(r, elem_type)?;
                    }
                    Ok(GgufKvValue::OtherArray)
                }
            }
        }
        10 => {
            r.read_exact(&mut b8).map_err(|e| e.to_string())?;
            Ok(GgufKvValue::U64(u64::from_le_bytes(b8)))
        }
        11 => {
            r.read_exact(&mut b8).map_err(|e| e.to_string())?;
            Ok(GgufKvValue::I64(i64::from_le_bytes(b8)))
        }
        12 => {
            r.read_exact(&mut b8).map_err(|e| e.to_string())?;
            Ok(GgufKvValue::F64(f64::from_le_bytes(b8)))
        }
        _ => Err(format!("Unknown GGUF value type {val_type}")),
    }
}

/// Maps GGML type ID to `(dtype_name, block_elements, block_bytes)`.
fn ggml_type_layout(t_type: u32) -> Result<(&'static str, usize, usize), String> {
    match t_type {
        0 => Ok(("F32", 1, 4)),
        1 => Ok(("F16", 1, 2)),
        2 => Ok(("Q4_0", 32, 18)),
        3 => Ok(("Q4_1", 32, 20)),
        6 => Ok(("Q5_0", 32, 22)),
        7 => Ok(("Q5_1", 32, 24)),
        8 => Ok(("Q8_0", 32, 34)),
        9 => Ok(("Q8_1", 32, 36)),
        10 => Ok(("Q2_K", 256, 84)),
        11 => Ok(("Q3_K", 256, 110)),
        12 => Ok(("Q4_K", 256, 144)),
        13 => Ok(("Q5_K", 256, 176)),
        14 => Ok(("Q6_K", 256, 210)),
        15 => Ok(("Q8_K", 256, 292)),
        16 => Ok(("IQ2_XXS", 256, 66)),
        17 => Ok(("IQ2_XS", 256, 74)),
        20 => Ok(("IQ4_NL", 32, 18)),
        29 => Ok(("IQ1_M", 256, 56)),
        30 => Ok(("BF16", 1, 2)),
        _ => Err(format!("Unsupported GGML tensor type ID: {t_type}")),
    }
}

fn ggml_tensor_bytes(t_type: u32, num_elements: usize) -> Result<usize, String> {
    let (_, block_elems, block_bytes) = ggml_type_layout(t_type)?;
    if !num_elements.is_multiple_of(block_elems) {
        return Err(format!(
            "Element count {num_elements} not divisible by GGML block size {block_elems} for type {t_type}"
        ));
    }
    Ok((num_elements / block_elems) * block_bytes)
}

fn find_arch_kv<'a>(
    kvs: &'a HashMap<String, GgufKvValue>,
    arch: &str,
    suffix: &str,
) -> Option<&'a GgufKvValue> {
    let prefixed = format!("{arch}.{suffix}");
    if let Some(v) = kvs.get(&prefixed) {
        return Some(v);
    }
    kvs.iter()
        .find(|(k, _)| k.ends_with(&format!(".{suffix}")))
        .map(|(_, v)| v)
}

fn parse_stacked_expert_name(name: &str) -> Option<(usize, &'static str)> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    let layer = rest[..dot].parse::<usize>().ok()?;
    let tail = &rest[dot + 1..];
    match tail {
        "ffn_gate_exps.weight" => Some((layer, "gate")),
        "ffn_up_exps.weight" => Some((layer, "up")),
        "ffn_down_exps.weight" => Some((layer, "down")),
        _ => None,
    }
}

fn convert_gguf_to_tefq_shards(gguf_path: &Path, out_dir: &Path) -> Result<StreamingManifest, String> {
    println!(
        "Streaming GGUF via DirectIoReader (4 MiB aligned) from {}...",
        gguf_path.display()
    );
    let mut stream = DirectIoStreamReader::open(gguf_path)?;

    let mut magic = [0u8; 4];
    stream.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != b"GGUF" {
        return Err("Invalid GGUF magic header".into());
    }
    let version = read_u32_le(&mut stream)?;
    if !(2..=3).contains(&version) {
        return Err(format!("Unsupported GGUF version: {version}"));
    }
    let tensor_count = read_u64_le(&mut stream)? as usize;
    let kv_count = read_u64_le(&mut stream)? as usize;

    let mut kvs = HashMap::with_capacity(kv_count.min(4096));
    for _ in 0..kv_count {
        let key = read_gguf_str(&mut stream)?;
        let val_type = read_u32_le(&mut stream)?;
        let val = read_gguf_kv_value(&mut stream, val_type)?;
        kvs.insert(key, val);
    }

    let mut tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = read_gguf_str(&mut stream)?;
        let n_dims = read_u32_le(&mut stream)? as usize;
        let mut shape = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            shape.push(read_u64_le(&mut stream)? as usize);
        }
        let ggml_type = read_u32_le(&mut stream)?;
        let rel_offset = read_u64_le(&mut stream)?;
        let (dtype_name, _, _) = ggml_type_layout(ggml_type)?;
        let num_elements: usize = shape.iter().product();
        let size_bytes = ggml_tensor_bytes(ggml_type, num_elements)?;
        tensors.push(GgufTensorInfo {
            name,
            shape,
            ggml_type,
            dtype_name: dtype_name.to_string(),
            rel_offset,
            size_bytes,
        });
    }

    let alignment = kvs
        .get("general.alignment")
        .and_then(|v| v.as_usize())
        .unwrap_or(32)
        .max(1) as u64;
    let header_end: u64 = stream.position();
    let data_offset: u64 = header_end.div_ceil(alignment) * alignment;

    let arch_name = kvs
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("olmoe")
        .to_string();

    let has_output_weight = tensors.iter().any(|t| t.name == "output.weight");
    let tie_word_embeddings = find_arch_kv(&kvs, &arch_name, "tie_word_embeddings")
        .and_then(|v| match v {
            GgufKvValue::Bool(b) => Some(*b),
            _ => None,
        })
        .unwrap_or(!tensors.is_empty() && !has_output_weight);

    let arch = GgufArchMetadata {
        architecture: arch_name.clone(),
        block_count: find_arch_kv(&kvs, &arch_name, "block_count")
            .and_then(|v| v.as_usize())
            .unwrap_or(0),
        embedding_length: find_arch_kv(&kvs, &arch_name, "embedding_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(0),
        feed_forward_length: find_arch_kv(&kvs, &arch_name, "feed_forward_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(0),
        head_count: find_arch_kv(&kvs, &arch_name, "attention.head_count")
            .and_then(|v| v.as_usize())
            .unwrap_or(0),
        head_count_kv: find_arch_kv(&kvs, &arch_name, "attention.head_count_kv")
            .and_then(|v| v.as_usize())
            .unwrap_or(0),
        rope_freq_base: find_arch_kv(&kvs, &arch_name, "rope.freq_base")
            .and_then(|v| v.as_f32())
            .unwrap_or(10000.0),
        rms_epsilon: find_arch_kv(&kvs, &arch_name, "attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-5),
        expert_count: find_arch_kv(&kvs, &arch_name, "expert_count")
            .and_then(|v| v.as_usize())
            .unwrap_or(0),
        expert_used_count: find_arch_kv(&kvs, &arch_name, "expert_used_count")
            .and_then(|v| v.as_usize())
            .unwrap_or(0),
        context_length: find_arch_kv(&kvs, &arch_name, "context_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(4096),
        attention_key_length: find_arch_kv(&kvs, &arch_name, "attention.key_length")
            .and_then(|v| v.as_usize()),
        attention_value_length: find_arch_kv(&kvs, &arch_name, "attention.value_length")
            .and_then(|v| v.as_usize()),
        rope_dimension_count: find_arch_kv(&kvs, &arch_name, "rope.dimension_count")
            .and_then(|v| v.as_usize()),
        expert_weights_norm: find_arch_kv(&kvs, &arch_name, "expert_weights_norm")
            .and_then(|v| match v {
                GgufKvValue::Bool(b) => Some(*b),
                _ => None,
            }),
        tie_word_embeddings,
    };

    let tokenizer = GgufTokenizerMetadata {
        model: kvs
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("gpt2")
            .to_string(),
        pre: kvs
            .get("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .map(ToString::to_string),
        bos_token_id: kvs
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32()),
        eos_token_id: kvs
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32()),
        add_bos_token: kvs
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| match v {
                GgufKvValue::Bool(b) => Some(*b),
                _ => None,
            }),
        tokens: match kvs.get("tokenizer.ggml.tokens") {
            Some(GgufKvValue::StrArray(v)) => v.clone(),
            _ => Vec::new(),
        },
        merges: match kvs.get("tokenizer.ggml.merges") {
            Some(GgufKvValue::StrArray(v)) => v.clone(),
            _ => Vec::new(),
        },
        scores: match kvs.get("tokenizer.ggml.scores") {
            Some(GgufKvValue::F32Array(v)) => v.clone(),
            _ => Vec::new(),
        },
        token_types: match kvs.get("tokenizer.ggml.token_type") {
            Some(GgufKvValue::I32Array(v)) => v.clone(),
            _ => Vec::new(),
        },
        padding_token_id: kvs
            .get("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_u32()),
        chat_template: kvs
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(ToString::to_string),
    };

    // Group stacked 3D expert tensors per layer: (gate, up, down)
    type LayerExps<'a> = (
        Option<&'a GgufTensorInfo>,
        Option<&'a GgufTensorInfo>,
        Option<&'a GgufTensorInfo>,
    );
    let mut expert_layers: BTreeMap<usize, LayerExps<'_>> = BTreeMap::new();
    let mut base_tensors: Vec<&GgufTensorInfo> = Vec::new();

    for t in &tensors {
        if let Some((layer, kind)) = parse_stacked_expert_name(&t.name) {
            let entry = expert_layers.entry(layer).or_insert((None, None, None));
            match kind {
                "gate" => entry.0 = Some(t),
                "up" => entry.1 = Some(t),
                "down" => entry.2 = Some(t),
                _ => {}
            }
        } else {
            base_tensors.push(t);
        }
    }
    base_tensors.sort_by_key(|t| t.rel_offset);

    // 1. Stream resident base weights sequentially into `base_weights.bin`
    let base_filename = "base_weights.bin";
    let base_tmp = out_dir.join(format!("{base_filename}.tmp"));
    let base_final = out_dir.join(base_filename);
    let mut base_file = File::create(&base_tmp).map_err(|e| e.to_string())?;
    let mut base_weights = Vec::with_capacity(base_tensors.len());
    let mut base_cursor = 0u64;
    let mut copy_scratch = vec![0u8; DIRECT_IO_WINDOW_BYTES];

    for t in &base_tensors {
        let mut remaining = t.size_bytes;
        let mut file_off = data_offset + t.rel_offset;
        while remaining > 0 {
            let chunk = remaining.min(copy_scratch.len());
            stream.read_exact_at(file_off, &mut copy_scratch[..chunk])?;
            base_file
                .write_all(&copy_scratch[..chunk])
                .map_err(|e| e.to_string())?;
            file_off += chunk as u64;
            remaining -= chunk;
        }
        let pad = (PAGE_SECTOR_ALIGNMENT - (t.size_bytes % PAGE_SECTOR_ALIGNMENT))
            % PAGE_SECTOR_ALIGNMENT;
        if pad > 0 {
            base_file
                .write_all(&vec![0u8; pad])
                .map_err(|e| e.to_string())?;
        }
        base_weights.push(BaseWeightDescriptor {
            name: t.name.clone(),
            dtype: t.dtype_name.clone(),
            shape: t.shape.clone(),
            offset: base_cursor,
            size_bytes: t.size_bytes,
        });
        base_cursor += (t.size_bytes + pad) as u64;
    }
    base_file.flush().map_err(|e| e.to_string())?;
    drop(base_file);
    fs::rename(&base_tmp, &base_final).map_err(|e| e.to_string())?;

    // 2. Pack each expert [W1, W3, W2] into a contiguous 4096-aligned `experts.tefq` file
    let pack_filename = "experts.tefq";
    let pack_tmp = out_dir.join(format!("{pack_filename}.tmp"));
    let pack_final = out_dir.join(pack_filename);
    let mut pack_file = File::create(&pack_tmp).map_err(|e| e.to_string())?;
    let mut pack_cursor = 0u64;
    let mut shards = Vec::new();
    let mut pack_buf = Vec::new();

    for (&layer, &(gate_opt, up_opt, down_opt)) in &expert_layers {
        let gate_t = gate_opt
            .ok_or_else(|| format!("Missing blk.{layer}.ffn_gate_exps.weight in GGUF"))?;
        let up_t =
            up_opt.ok_or_else(|| format!("Missing blk.{layer}.ffn_up_exps.weight in GGUF"))?;
        let down_t = down_opt
            .ok_or_else(|| format!("Missing blk.{layer}.ffn_down_exps.weight in GGUF"))?;

        let n_exp = gate_t.shape.get(2).copied().unwrap_or(arch.expert_count).max(1);
        let w1_expert_bytes = ggml_tensor_bytes(
            gate_t.ggml_type,
            gate_t.shape.first().copied().unwrap_or(0) * gate_t.shape.get(1).copied().unwrap_or(0),
        )?;
        let w3_expert_bytes = ggml_tensor_bytes(
            up_t.ggml_type,
            up_t.shape.first().copied().unwrap_or(0) * up_t.shape.get(1).copied().unwrap_or(0),
        )?;
        let w2_expert_bytes = ggml_tensor_bytes(
            down_t.ggml_type,
            down_t.shape.first().copied().unwrap_or(0) * down_t.shape.get(1).copied().unwrap_or(0),
        )?;

        for e in 0..n_exp {
            pack_buf.clear();
            let total_raw = w1_expert_bytes + w3_expert_bytes + w2_expert_bytes;
            pack_buf.resize(total_raw, 0u8);

            let w1_off = 0usize;
            let w3_off = w1_expert_bytes;
            let w2_off = w1_expert_bytes + w3_expert_bytes;

            stream.read_exact_at(
                data_offset + gate_t.rel_offset + (e as u64) * (w1_expert_bytes as u64),
                &mut pack_buf[w1_off..w1_off + w1_expert_bytes],
            )?;
            stream.read_exact_at(
                data_offset + up_t.rel_offset + (e as u64) * (w3_expert_bytes as u64),
                &mut pack_buf[w3_off..w3_off + w3_expert_bytes],
            )?;
            stream.read_exact_at(
                data_offset + down_t.rel_offset + (e as u64) * (w2_expert_bytes as u64),
                &mut pack_buf[w2_off..w2_off + w2_expert_bytes],
            )?;

            pad_to_4096_page_boundary(&mut pack_buf);
            let sha256 = sha256_digest(&pack_buf);
            pack_file.write_all(&pack_buf).map_err(|e| e.to_string())?;

            shards.push(ShardDescriptor {
                layer,
                expert: e,
                tensor_name: "pack_w1_w3_w2".into(),
                filename: pack_filename.into(),
                format: format!(
                    "{}+{}+{}",
                    gate_t.dtype_name, up_t.dtype_name, down_t.dtype_name
                ),
                offset: pack_cursor,
                size_bytes: pack_buf.len(),
                sha256,
                w1_dtype: Some(gate_t.dtype_name.clone()),
                w1_offset: Some(w1_off),
                w1_bytes: Some(w1_expert_bytes),
                w3_dtype: Some(up_t.dtype_name.clone()),
                w3_offset: Some(w3_off),
                w3_bytes: Some(w3_expert_bytes),
                w2_dtype: Some(down_t.dtype_name.clone()),
                w2_offset: Some(w2_off),
                w2_bytes: Some(w2_expert_bytes),
            });
            pack_cursor += pack_buf.len() as u64;
        }
    }

    pack_file.flush().map_err(|e| e.to_string())?;
    drop(pack_file);
    fs::rename(&pack_tmp, &pack_final).map_err(|e| e.to_string())?;

    let num_layers = if arch.block_count > 0 {
        arch.block_count
    } else {
        expert_layers.len()
    };
    let num_experts = arch.expert_count.max(1);
    let mut learned_pinned_experts = Vec::new();
    for l in 0..num_layers {
        for e in 0..num_experts.min(2) {
            learned_pinned_experts.push((l, e));
        }
    }

    let expert_ffn_len = find_arch_kv(&kvs, &arch_name, "expert_feed_forward_length")
        .and_then(|v| v.as_usize())
        .filter(|&n| n > 0)
        .or_else(|| {
            expert_layers
                .values()
                .next()
                .and_then(|(gate_opt, _, _)| gate_opt.and_then(|t| t.shape.get(1).copied()))
                .filter(|&n| n > 0)
        })
        .unwrap_or(arch.feed_forward_length);

    let manifest = StreamingManifest {
        model_name: gguf_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("gguf_model")
            .to_string(),
        model_type: arch.architecture.clone(),
        hidden_size: arch.embedding_length,
        intermediate_size: expert_ffn_len,
        num_layers,
        num_experts: arch.expert_count,
        top_k: arch.expert_used_count,
        page_alignment_bytes: PAGE_SECTOR_ALIGNMENT,
        shards,
        learned_pinned_experts,
        gguf_arch: Some(arch),
        tokenizer: Some(tokenizer),
        base_weights_file: Some(base_filename.into()),
        base_weights,
    };

    write_manifest(out_dir, &manifest)?;
    println!(
        "Successfully converted GGUF -> {} 4096-aligned expert packs + {} base weights at {}",
        manifest.shards.len(),
        manifest.base_weights.len(),
        out_dir.display()
    );
    Ok(manifest)
}

#[cfg(any(test, feature = "research"))]
fn write_atomic_shard(dir: &Path, filename: &str, data: &[u8]) -> Result<String, String> {
    let tmp_path = dir.join(format!("{}.tmp", filename));
    let final_path = dir.join(filename);

    let mut file = File::create(&tmp_path).map_err(|e| e.to_string())?;
    file.write_all(data).map_err(|e| e.to_string())?;
    file.flush().map_err(|e| e.to_string())?;
    drop(file);

    fs::rename(&tmp_path, &final_path).map_err(|e| e.to_string())?;
    Ok(sha256_digest(data))
}

/// Profiles expert activations over calibration prompts and returns top-N experts per layer.
#[cfg(any(test, feature = "research"))]
pub fn profile_expert_usage(
    model: &CausalMoEModel,
    prompts: &[&str],
    top_n_per_layer: usize,
) -> Result<Vec<(usize, usize)>, String> {
    let num_layers = model.layers.len();
    let num_experts = model.config.num_local_experts;
    let mut counts: HashMap<(usize, usize), u64> = HashMap::new();

    for &prompt in prompts {
        let enc = model
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| e.to_string())?;
        let tokens = enc.get_ids();

        for &tok in tokens {
            let embed_offset = (tok as usize) * model.config.hidden_size;
            if embed_offset + model.config.hidden_size > model.embed_tokens.len() {
                continue;
            }
            let x = &model.embed_tokens[embed_offset..embed_offset + model.config.hidden_size];

            for l in 0..num_layers {
                let layer = &model.layers[l];
                let mut logits = vec![0.0f32; num_experts];
                layer.moe.gate.matvec(x, &mut logits);

                let mut indexed: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
                indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

                for &(exp_idx, _) in indexed.iter().take(layer.moe.top_k) {
                    *counts.entry((l, exp_idx)).or_insert(0) += 1;
                }
            }
        }
    }

    let mut pinned = Vec::new();
    for l in 0..num_layers {
        let mut layer_experts: Vec<(usize, u64)> = (0..num_experts)
            .map(|e| (e, *counts.get(&(l, e)).unwrap_or(&0)))
            .collect();
        layer_experts.sort_by_key(|e| std::cmp::Reverse(e.1));

        for &(e, _) in layer_experts.iter().take(top_n_per_layer) {
            pinned.push((l, e));
        }
    }

    Ok(pinned)
}

fn dtype_block_layout(dtype: &str) -> Option<(usize, usize)> {
    match dtype.to_ascii_uppercase().as_str() {
        "F32" => Some((1, 4)),
        "F16" | "BF16" => Some((1, 2)),
        "Q4_K" | "Q4K" => Some((256, 144)),
        "Q5_K" | "Q5K" => Some((256, 176)),
        "Q6_K" | "Q6K" => Some((256, 210)),
        "Q8_0" | "Q8" => Some((32, 34)),
        _ => None,
    }
}

fn matrix_bytes_for_layout(
    rows: usize,
    cols: usize,
    block_elems: usize,
    block_bytes: usize,
) -> Option<usize> {
    if rows == 0 || cols == 0 {
        return None;
    }
    let row_bytes = cols.div_ceil(block_elems).checked_mul(block_bytes)?;
    rows.checked_mul(row_bytes)
}

/// Resolves the true expert FFN intermediate dimension from manifest shard byte sizes
/// when GGUF `feed_forward_length` reflects a dense layer dimension (e.g. `qwen3moe`
/// `5472` vs `expert_feed_forward_length` `768`).
pub(crate) fn resolve_expert_intermediate_size(m: &StreamingManifest) -> usize {
    let hidden = m.hidden_size;
    let declared = m.intermediate_size;
    if m.base_weights_file.is_none() || hidden == 0 {
        return declared;
    }
    let Some(s0) = m.shards.first() else {
        return declared;
    };
    let (Some(w1_bytes), Some(w3_bytes), Some(w2_bytes)) =
        (s0.w1_bytes, s0.w3_bytes, s0.w2_bytes)
    else {
        return declared;
    };
    let w1_dt = s0.w1_dtype.as_deref().unwrap_or("Q4_K");
    let w3_dt = s0.w3_dtype.as_deref().unwrap_or("Q4_K");
    let w2_dt = s0.w2_dtype.as_deref().unwrap_or("Q4_K");
    let (Some((b1_e, b1_b)), Some((b3_e, b3_b)), Some((b2_e, b2_b))) = (
        dtype_block_layout(w1_dt),
        dtype_block_layout(w3_dt),
        dtype_block_layout(w2_dt),
    ) else {
        return declared;
    };
    if matrix_bytes_for_layout(declared, hidden, b1_e, b1_b) == Some(w1_bytes)
        && matrix_bytes_for_layout(declared, hidden, b3_e, b3_b) == Some(w3_bytes)
        && matrix_bytes_for_layout(hidden, declared, b2_e, b2_b) == Some(w2_bytes)
    {
        return declared;
    }
    let Some(w1_row_bytes) = matrix_bytes_for_layout(1, hidden, b1_e, b1_b) else {
        return declared;
    };
    if w1_row_bytes > 0 && w1_bytes.is_multiple_of(w1_row_bytes) {
        let inferred = w1_bytes / w1_row_bytes;
        if inferred > 0
            && matrix_bytes_for_layout(inferred, hidden, b3_e, b3_b) == Some(w3_bytes)
            && matrix_bytes_for_layout(hidden, inferred, b2_e, b2_b) == Some(w2_bytes)
        {
            return inferred;
        }
    }
    declared
}

/// Derive a [`ModelSpec`] from a persisted [`StreamingManifest`].
pub fn spec_from_manifest(m: &StreamingManifest) -> ModelSpec {
    let arch = m.gguf_arch.as_ref();
    let head_dim = arch
        .and_then(|a| a.attention_key_length)
        .filter(|&d| d > 0)
        .unwrap_or_else(|| {
            let hc = arch.map(|a| a.head_count).filter(|&h| h > 0).unwrap_or(16);
            (m.hidden_size / hc).max(1)
        });
    let norm_topk_prob = arch
        .and_then(|a| a.expert_weights_norm)
        .unwrap_or_else(|| m.model_type.to_ascii_lowercase().contains("qwen3"));

    ModelSpec {
        model_id: m.model_name.clone(),
        num_layers: m.num_layers,
        hidden_dim: m.hidden_size,
        expert_ffn_dim: resolve_expert_intermediate_size(m),
        vocab_size: m
            .tokenizer
            .as_ref()
            .map(|t| t.tokens.len())
            .filter(|&n| n > 0)
            .unwrap_or(32000),
        native_context_len: arch
            .map(|a| a.context_length)
            .filter(|&n| n > 0)
            .unwrap_or(4096),
        prefill_encoder_layers: 0,
        sparse_layer_mask: vec![true; m.num_layers],
        num_routed_experts: m.num_experts,
        top_k: m.top_k,
        routing_func: RoutingFunc::SoftmaxTopK,
        pre_rope_qk_norm: true,
        swiglu_clamp: None,
        rms_norm_eps: arch
            .map(|a| a.rms_epsilon)
            .filter(|&e| e > 0.0)
            .unwrap_or(1e-5),
        hyper_connection_streams: 1,
        kv_strategy: KvStrategy::StandardGqa,
        has_engram_ple: false,
        head_dim,
        norm_topk_prob,
    }
}

/// What the fit check needs to know about a converted model, from its manifest.
pub fn metadata_from_manifest(m: &StreamingManifest) -> crate::inspect::ModelMetadata {
    use crate::inspect::{ArchitectureFamily, AttentionType, ModelMetadata};
    let spec = spec_from_manifest(m);
    let arch = m.gguf_arch.as_ref();
    let heads = arch.map_or(16, |a| a.head_count.max(1));
    let per_expert = 3 * (spec.hidden_dim as u64) * (spec.expert_ffn_dim as u64);
    let base: u64 = m.base_weights.iter().map(|b| b.shape.iter().map(|&d| d as u64).product::<u64>()).sum();
    ModelMetadata {
        model_id: m.model_name.clone(),
        format: "tefq".into(),
        architecture_name: m.model_type.clone(),
        arch_family: ArchitectureFamily::MoE { num_routed_experts: m.num_experts, num_shared_experts: 0, top_k: m.top_k },
        attention_type: AttentionType::GQA { num_query_heads: heads, num_kv_heads: arch.map_or(heads, |a| a.head_count_kv.max(1)) },
        num_layers: m.num_layers,
        hidden_dim: spec.hidden_dim,
        intermediate_dim: spec.expert_ffn_dim,
        vocab_size: spec.vocab_size,
        context_length: spec.native_context_len,
        total_parameters: base + per_expert * (m.num_layers * m.num_experts) as u64,
        active_parameters_per_token: base + per_expert * (m.num_layers * m.top_k) as u64,
        is_tied_embeddings: arch.is_some_and(|a| a.tie_word_embeddings),
        head_dim: Some(spec.head_dim),
        lora_ranks: Vec::new(),
        tensors: Vec::new(),
    }
}

/// HAL [`ModelAdapter`] implementation for GGUF-backed MoE models and TEFQ directories.
pub struct GgufMoeAdapter;

impl ModelAdapter for GgufMoeAdapter {
    fn inspect_dir(&self, path: &Path) -> Result<ModelSpec, String> {
        let manifest_path = path.join("manifest.json");
        if manifest_path.is_file() {
            let raw = fs::read_to_string(&manifest_path).map_err(|e| e.to_string())?;
            let manifest: StreamingManifest =
                serde_json::from_str(&raw).map_err(|e| e.to_string())?;
            return Ok(spec_from_manifest(&manifest));
        }

        let gguf_file = if path.is_file() {
            path.to_path_buf()
        } else {
            fs::read_dir(path)
                .map_err(|e| e.to_string())?
                .filter_map(|e| e.ok().map(|ent| ent.path()))
                .find(|p| {
                    p.extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                })
                .ok_or_else(|| format!("No manifest.json or .gguf found in {}", path.display()))?
        };

        let meta = crate::inspect::GgufInspector::inspect_model(&gguf_file)?;
        let (num_routed_experts, top_k) = match meta.arch_family {
            crate::inspect::ArchitectureFamily::MoE {
                num_routed_experts,
                top_k,
                ..
            } => (num_routed_experts, top_k),
            _ => (0, 0),
        };
        let head_dim = meta.head_dim.unwrap_or_else(|| {
            let hc = match meta.attention_type {
                crate::inspect::AttentionType::MHA { num_heads } => num_heads,
                crate::inspect::AttentionType::GQA { num_query_heads, .. } => num_query_heads,
                crate::inspect::AttentionType::MQA { num_query_heads } => num_query_heads,
                crate::inspect::AttentionType::MLA { .. } => 32,
            };
            (meta.hidden_dim / hc.max(1)).max(1)
        });
        let is_qwen3 = meta.architecture_name.to_ascii_lowercase().contains("qwen3");

        Ok(ModelSpec {
            model_id: meta.model_id,
            num_layers: meta.num_layers,
            hidden_dim: meta.hidden_dim,
            expert_ffn_dim: meta.intermediate_dim,
            vocab_size: meta.vocab_size,
            native_context_len: meta.context_length,
            prefill_encoder_layers: 0,
            sparse_layer_mask: vec![true; meta.num_layers],
            num_routed_experts,
            top_k,
            routing_func: RoutingFunc::SoftmaxTopK,
            pre_rope_qk_norm: true,
            swiglu_clamp: None,
            rms_norm_eps: if is_qwen3 { 1e-6 } else { 1e-5 },
            hyper_connection_streams: 1,
            kv_strategy: KvStrategy::StandardGqa,
            has_engram_ple: false,
            head_dim,
            norm_topk_prob: is_qwen3,
        })
    }

    fn stream_convert_to_tefq(
        &self,
        src_path: &Path,
        out_tefq_dir: &Path,
        _storage: &dyn StorageBackend,
        calib_prompts: &[&str],
        _quant_policy: &[QuantKind],
    ) -> Result<(), String> {
        convert_model_to_tefq_shards(src_path, out_tefq_dir, calib_prompts).map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pad_to_4096_page_boundary() {
        let mut buf = vec![1u8; 100];
        pad_to_4096_page_boundary(&mut buf);
        assert_eq!(buf.len(), 4096);
        assert_eq!(buf.len() % 4096, 0);

        let mut buf2 = vec![1u8; 4096];
        pad_to_4096_page_boundary(&mut buf2);
        assert_eq!(buf2.len(), 4096);
    }

    #[test]
    fn test_offline_conversion_tinymoe() {
        let model_dir = Path::new("models/tinymoe");
        if !model_dir.exists() {
            return;
        }

        let out_dir =
            std::env::temp_dir().join(format!("sri-convert-test-{}", std::process::id()));
        let calibration = [
            "Hello world",
            "The future of artificial intelligence is",
            "Rust is a systems programming language",
        ];

        let manifest = convert_model_to_tefq_shards(model_dir, &out_dir, &calibration)
            .expect("Conversion succeeds");

        assert_eq!(manifest.num_layers, 10);
        assert_eq!(manifest.num_experts, 8);
        assert_eq!(manifest.page_alignment_bytes, 4096);
        assert!(!manifest.shards.is_empty());
        assert!(!manifest.learned_pinned_experts.is_empty());

        for shard in &manifest.shards {
            assert_eq!(
                shard.size_bytes % 4096,
                0,
                "Shard {} not page-aligned",
                shard.filename
            );
            assert_eq!(shard.sha256.len(), 64);
        }

        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn test_direct_io_gguf_conversion_synthetic_olmoe() {
        let tmp_dir =
            std::env::temp_dir().join(format!("sri-gguf-convert-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        let gguf_path = tmp_dir.join("synth_olmoe.gguf");
        let out_dir = tmp_dir.join("out_tefq");

        // Build a minimal valid GGUF v3 with OLMoE metadata + Q4_K gate/up + Q6_K down + F32 norm
        let mut buf = Vec::<u8>::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&4u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&7u64.to_le_bytes()); // kv_count

        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let write_kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            write_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            write_str(b, v);
        };
        let write_kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            write_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };

        write_kv_str(&mut buf, "general.architecture", "olmoe");
        write_kv_u32(&mut buf, "olmoe.block_count", 1);
        write_kv_u32(&mut buf, "olmoe.embedding_length", 256);
        write_kv_u32(&mut buf, "olmoe.feed_forward_length", 256);
        write_kv_u32(&mut buf, "olmoe.expert_count", 2);
        write_kv_u32(&mut buf, "olmoe.expert_used_count", 1);
        write_kv_str(&mut buf, "tokenizer.ggml.model", "gpt2");

        // Tensor 0: output_norm.weight F32 [256] -> 1024 bytes
        // Tensor 1: blk.0.ffn_gate_exps.weight Q4_K [256, 2, 2] -> 4 * 144 = 576 bytes (288/exp)
        // Tensor 2: blk.0.ffn_up_exps.weight Q4_K [256, 2, 2] -> 576 bytes (288/exp)
        // Tensor 3: blk.0.ffn_down_exps.weight Q6_K [256, 2, 2] -> 4 * 210 = 840 bytes (420/exp)
        let write_tinfo = |b: &mut Vec<u8>, name: &str, dims: &[u64], ttype: u32, off: u64| {
            write_str(b, name);
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&ttype.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
        };

        write_tinfo(&mut buf, "output_norm.weight", &[256], 0, 0);
        write_tinfo(&mut buf, "blk.0.ffn_gate_exps.weight", &[256, 2, 2], 12, 1024);
        write_tinfo(&mut buf, "blk.0.ffn_up_exps.weight", &[256, 2, 2], 12, 1600);
        write_tinfo(&mut buf, "blk.0.ffn_down_exps.weight", &[256, 2, 2], 14, 2176);

        // Align header to 32 bytes
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        // Append payloads with distinct byte patterns
        buf.extend(vec![0x11u8; 1024]); // output_norm
        buf.extend(vec![0x22u8; 288]); // gate exp 0
        buf.extend(vec![0x33u8; 288]); // gate exp 1
        buf.extend(vec![0x44u8; 288]); // up exp 0
        buf.extend(vec![0x55u8; 288]); // up exp 1
        buf.extend(vec![0x66u8; 420]); // down exp 0
        buf.extend(vec![0x77u8; 420]); // down exp 1

        fs::write(&gguf_path, &buf).unwrap();

        let manifest = convert_model_to_tefq_shards(&gguf_path, &out_dir, &[]).unwrap();
        assert_eq!(manifest.model_type, "olmoe");
        assert_eq!(manifest.num_layers, 1);
        assert_eq!(manifest.num_experts, 2);
        assert_eq!(manifest.shards.len(), 2);
        assert_eq!(manifest.base_weights.len(), 1);
        assert_eq!(manifest.base_weights[0].name, "output_norm.weight");

        for (e, shard) in manifest.shards.iter().enumerate() {
            assert_eq!(shard.layer, 0);
            assert_eq!(shard.expert, e);
            assert_eq!(shard.offset % 4096, 0);
            assert_eq!(shard.size_bytes % 4096, 0);
            assert_eq!(shard.format, "Q4_K+Q4_K+Q6_K");
            assert_eq!(shard.w1_dtype.as_deref(), Some("Q4_K"));
            assert_eq!(shard.w3_dtype.as_deref(), Some("Q4_K"));
            assert_eq!(shard.w2_dtype.as_deref(), Some("Q6_K"));
        }

        // Verify verbatim expert 1 bytes inside experts.tefq
        let pack_bytes = fs::read(out_dir.join("experts.tefq")).unwrap();
        let exp1 = &manifest.shards[1];
        let off = exp1.offset as usize;
        assert_eq!(pack_bytes[off], 0x33);
        assert_eq!(pack_bytes[off + 288], 0x55);
        assert_eq!(pack_bytes[off + 576], 0x77);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_gguf_i32_array_token_type_parse() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&5u32.to_le_bytes()); // elem_type = INT32 (5)
        buf.extend_from_slice(&4u64.to_le_bytes()); // count = 4
        for val in [1i32, 3, 6, -1] {
            buf.extend_from_slice(&val.to_le_bytes());
        }
        let mut cursor = std::io::Cursor::new(buf);
        let parsed = read_gguf_kv_value(&mut cursor, 9).unwrap();
        match parsed {
            GgufKvValue::I32Array(v) => assert_eq!(v, vec![1, 3, 6, -1]),
            other => panic!("expected I32Array, got {other:?}"),
        }
    }

    #[test]
    fn test_u64_offset_roundtrip_above_4gib() {
        use std::io::{Seek, SeekFrom};
        let tmp_dir = std::env::temp_dir().join(format!(
            "sri-u64-offset-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        let path = tmp_dir.join("sparse_5gib.bin");

        let offset: u64 = 5 * 1024 * 1024 * 1024; // 5 GiB > u32::MAX
        let payload = [0xDEu8, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0xBA, 0xBE];
        {
            let mut f = File::create(&path).unwrap();
            f.seek(SeekFrom::Start(offset)).unwrap();
            f.write_all(&payload).unwrap();
            f.flush().unwrap();
        }

        let mut reader = DirectIoStreamReader::open(&path).unwrap();
        let mut read_back = [0u8; 8];
        reader.read_exact_at(offset, &mut read_back).unwrap();
        assert_eq!(read_back, payload);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_gguf_qwen3_expert_feed_forward_length_and_legacy_manifest_resolution() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sri-qwen3-inter-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        let gguf_path = tmp_dir.join("synth_qwen3.gguf");
        let out_dir = tmp_dir.join("out_tefq");

        let mut buf = Vec::<u8>::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&4u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&8u64.to_le_bytes()); // kv_count

        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let write_kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            write_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            write_str(b, v);
        };
        let write_kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            write_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };

        write_kv_str(&mut buf, "general.architecture", "qwen3moe");
        write_kv_u32(&mut buf, "qwen3moe.block_count", 1);
        write_kv_u32(&mut buf, "qwen3moe.embedding_length", 256);
        write_kv_u32(&mut buf, "qwen3moe.feed_forward_length", 5472);
        write_kv_u32(&mut buf, "qwen3moe.expert_feed_forward_length", 256);
        write_kv_u32(&mut buf, "qwen3moe.expert_count", 2);
        write_kv_u32(&mut buf, "qwen3moe.expert_used_count", 1);
        write_kv_str(&mut buf, "tokenizer.ggml.model", "gpt2");

        let write_tinfo = |b: &mut Vec<u8>, name: &str, dims: &[u64], ttype: u32, off: u64| {
            write_str(b, name);
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&ttype.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
        };

        // gate/up: [256, 256, 2] Q4_K -> 256*144 = 36864/exp (73728 total)
        // down: [256, 256, 2] Q6_K -> 256*210 = 53760/exp (107520 total)
        write_tinfo(&mut buf, "output_norm.weight", &[256], 0, 0);
        write_tinfo(&mut buf, "blk.0.ffn_gate_exps.weight", &[256, 256, 2], 12, 1024);
        write_tinfo(&mut buf, "blk.0.ffn_up_exps.weight", &[256, 256, 2], 12, 1024 + 73728);
        write_tinfo(&mut buf, "blk.0.ffn_down_exps.weight", &[256, 256, 2], 14, 1024 + 147456);

        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        buf.extend(vec![0u8; 1024 + 73728 + 73728 + 107520]);
        fs::write(&gguf_path, &buf).unwrap();

        let mut manifest = convert_model_to_tefq_shards(&gguf_path, &out_dir, &[]).unwrap();
        assert_eq!(manifest.intermediate_size, 256);
        assert_eq!(spec_from_manifest(&manifest).expert_ffn_dim, 256);

        // Simulate legacy manifest written with dense feed_forward_length=5472
        manifest.intermediate_size = 5472;
        assert_eq!(resolve_expert_intermediate_size(&manifest), 256);
        assert_eq!(spec_from_manifest(&manifest).expert_ffn_dim, 256);

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
