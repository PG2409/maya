//! Offline Shard Converter and Learned Pinning Profiler.
//!
//! Implements Safetensors and Direct-I/O GGUF conversion into 4096-byte
//! page-aligned contiguous `.tefq` expert packs (`[W1, W3, W2]`) and
//! `base_weights.bin` + `manifest.json` with zero lossy re-quantization.

use crate::import::sha256_digest;
use crate::model::CausalMoEModel;
use crate::os_prefetch::{AlignedBuffer, DirectIoReader, PAGE_SECTOR_ALIGNMENT};
use crate::sparse::{quantize_iq2_xxs_slice, quantize_q4_k_slice};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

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
        .max(1);
    let header_end = stream.position() as usize;
    let data_offset = (header_end.div_ceil(alignment) * alignment) as u64;

    let arch_name = kvs
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("olmoe")
        .to_string();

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
                data_offset + gate_t.rel_offset + (e * w1_expert_bytes) as u64,
                &mut pack_buf[w1_off..w1_off + w1_expert_bytes],
            )?;
            stream.read_exact_at(
                data_offset + up_t.rel_offset + (e * w3_expert_bytes) as u64,
                &mut pack_buf[w3_off..w3_off + w3_expert_bytes],
            )?;
            stream.read_exact_at(
                data_offset + down_t.rel_offset + (e * w2_expert_bytes) as u64,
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

    let manifest = StreamingManifest {
        model_name: gguf_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("gguf_model")
            .to_string(),
        model_type: arch.architecture.clone(),
        hidden_size: arch.embedding_length,
        intermediate_size: arch.feed_forward_length,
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
}
