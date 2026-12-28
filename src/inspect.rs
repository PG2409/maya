//! Zero-weight model metadata and binary header inspector.
//!
//! Inspects Safetensors, GGUF, config.json, and Hugging Face repository metadata
//! without loading tensor weight payloads into host RAM or GPU VRAM.
//! Provides parameter counts, architecture classification, and memory footprint estimation.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::{Path, PathBuf};

/// Architectural family classification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ArchitectureFamily {
    Dense,
    MoE {
        num_routed_experts: usize,
        num_shared_experts: usize,
        top_k: usize,
    },
    HybridSSM {
        num_routed_experts: usize,
        num_ssm_layers: usize,
        state_dim: usize,
    },
}

/// Attention variant classification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AttentionType {
    MHA {
        num_heads: usize,
    },
    GQA {
        num_query_heads: usize,
        num_kv_heads: usize,
    },
    MQA {
        num_query_heads: usize,
    },
    MLA {
        q_lora_rank: Option<usize>,
        kv_lora_rank: usize,
        qk_nope_head_dim: usize,
        qk_rope_head_dim: usize,
        v_head_dim: usize,
    },
}

/// Whether the model was built to run a few core layers again and again. Read from its names only: the architecture, the
/// model id and its tensor names. A converted Qwen3, OLMoE or Mixtral runs all its own layers and is not looped.
pub fn loops_by_design(meta: &ModelMetadata) -> bool {
    let looped = |s: &str| {
        let s = s.to_ascii_lowercase();
        ["looped", "recurrent_depth", "recurrent-depth", "ouro"].iter().any(|w| s.contains(w))
    };
    looped(&meta.architecture_name) || looped(&meta.model_id) || meta.tensors.iter().any(|t| looped(&t.name))
}

/// Metadata description of a single tensor extracted from binary headers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorMeta {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub size_bytes: usize,
    pub offset: u64,
}

/// Complete structural model description extracted without loading weights.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelMetadata {
    pub model_id: String,
    pub format: String,
    pub architecture_name: String,
    pub arch_family: ArchitectureFamily,
    pub attention_type: AttentionType,
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub total_parameters: u64,
    pub active_parameters_per_token: u64,
    pub is_tied_embeddings: bool,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub lora_ranks: Vec<usize>,
    pub tensors: Vec<TensorMeta>,
}

/// Estimated memory requirements across hardware tiers and precision modes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelMemoryEstimate {
    pub total_parameters: u64,
    pub active_parameters: u64,
    pub weight_bytes_fp16: usize,
    pub weight_bytes_fp8: usize,
    pub weight_bytes_q8: usize,
    pub weight_bytes_q4: usize,
    pub weight_bytes_iq2: usize,
    pub kv_cache_bytes_per_token: usize,
    pub activation_scratch_bytes: usize,
    pub ssm_state_bytes: usize,
    pub lora_adapter_bytes: usize,
}

// ==============================================================================
// 1. SAFETENSORS HEADER INSPECTOR
// ==============================================================================

pub struct SafetensorsInspector;

impl SafetensorsInspector {
    /// Inspect a single .safetensors file by reading its 8-byte header size
    /// and parsing the JSON metadata map without reading weight buffers.
    pub fn inspect_file(path: &Path) -> Result<(Option<Value>, Vec<TensorMeta>), String> {
        let mut file = File::open(path).map_err(|e| format!("failed to open {:?}: {e}", path))?;
        Self::inspect_reader(&mut file)
    }

    /// Read header from any Read + Seek stream.
    pub fn inspect_reader<R: Read + Seek>(reader: &mut R) -> Result<(Option<Value>, Vec<TensorMeta>), String> {
        let mut len_bytes = [0u8; 8];
        reader
            .read_exact(&mut len_bytes)
            .map_err(|e| format!("failed to read safetensors header length: {e}"))?;
        let header_len = u64::from_le_bytes(len_bytes) as usize;

        if header_len == 0 || header_len > 128 * 1024 * 1024 {
            return Err(format!("invalid safetensors header length: {header_len} bytes"));
        }

        let mut header_buf = vec![0u8; header_len];
        reader
            .read_exact(&mut header_buf)
            .map_err(|e| format!("failed to read safetensors header json: {e}"))?;

        let parsed: Value = serde_json::from_slice(&header_buf)
            .map_err(|e| format!("failed to parse safetensors header json: {e}"))?;

        let obj = parsed
            .as_object()
            .ok_or_else(|| "safetensors header root is not a JSON object".to_string())?;

        let metadata = obj.get("__metadata__").cloned();
        let mut tensors = Vec::new();

        for (name, item) in obj {
            if name == "__metadata__" {
                continue;
            }
            if let Some(t_obj) = item.as_object() {
                let dtype = t_obj
                    .get("dtype")
                    .and_then(|v| v.as_str())
                    .unwrap_or("F32")
                    .to_string();

                let shape: Vec<usize> = t_obj
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_u64().map(|n| n as usize))
                            .collect()
                    })
                    .unwrap_or_default();

                let offsets = t_obj
                    .get("data_offsets")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_u64())
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();

                let size_bytes = if offsets.len() == 2 && offsets[1] >= offsets[0] {
                    usize::try_from(offsets[1] - offsets[0]).unwrap_or(usize::MAX)
                } else {
                    let num_elements = shape
                        .iter()
                        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                        .unwrap_or(0);
                    num_elements.saturating_mul(dtype_to_bytes(&dtype))
                };

                let offset = offsets.first().copied().unwrap_or(0);

                tensors.push(TensorMeta {
                    name: name.clone(),
                    shape,
                    dtype,
                    size_bytes,
                    offset,
                });
            }
        }

        Ok((metadata, tensors))
    }

    /// Inspect a converted model (manifest.json), or a directory containing model.safetensors or
    /// model.safetensors.index.json.
    pub fn inspect_directory(dir: &Path) -> Result<ModelMetadata, String> {
        if crate::tefq_engine::TefqMoeEngine::is_tefq_pack_dir(dir) {
            let raw = std::fs::read_to_string(dir.join("manifest.json")).map_err(|e| format!("failed to read manifest.json: {e}"))?;
            let manifest = serde_json::from_str(&raw).map_err(|e| format!("invalid manifest.json: {e}"))?;
            return Ok(crate::convert::metadata_from_manifest(&manifest));
        }
        let config_path = dir.join("config.json");
        let config_val = if config_path.exists() {
            let data = std::fs::read_to_string(&config_path)
                .map_err(|e| format!("failed to read config.json: {e}"))?;
            serde_json::from_str::<Value>(&data).ok()
        } else {
            None
        };

        let index_path = dir.join("model.safetensors.index.json");
        let single_file = dir.join("model.safetensors");

        let mut all_tensors = Vec::new();

        if index_path.exists() {
            let data = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("failed to read index.json: {e}"))?;
            let index_json: Value = serde_json::from_str(&data)
                .map_err(|e| format!("invalid index.json: {e}"))?;

            if let Some(weight_map) = index_json.get("weight_map").and_then(|v| v.as_object()) {
                // Collect unique file names
                let mut shard_files = std::collections::BTreeSet::new();
                for shard in weight_map.values().filter_map(|v| v.as_str()) {
                    shard_files.insert(shard.to_string());
                }

                // Inspect each shard header (reject traversal or paths escaping `dir`)
                let canon_dir = dir.canonicalize().ok();
                for shard_name in shard_files {
                    let rel = Path::new(&shard_name);
                    if rel.components().any(|c| {
                        matches!(
                            c,
                            std::path::Component::ParentDir
                                | std::path::Component::RootDir
                                | std::path::Component::Prefix(_)
                        )
                    }) {
                        continue;
                    }
                    let shard_path = dir.join(rel);
                    if let (Some(base), Ok(canon_shard)) = (&canon_dir, shard_path.canonicalize()) {
                        if !canon_shard.starts_with(base) {
                            continue;
                        }
                    } else if !shard_path.exists() {
                        continue;
                    }
                    if let Ok((_, tensors)) = Self::inspect_file(&shard_path) {
                        all_tensors.extend(tensors);
                    }
                }
            }
        } else if single_file.exists() {
            let (_, tensors) = Self::inspect_file(&single_file)?;
            all_tensors = tensors;
        } else {
            // Check for any .safetensors file in dir
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.extension().is_some_and(|ext| ext == "safetensors") {
                        if let Ok((_, tensors)) = Self::inspect_file(&p) {
                            all_tensors.extend(tensors);
                        }
                    }
                }
            }
        }

        if let Some(config) = config_val {
            ArchitectureRegistry::classify_from_config(dir.display().to_string(), "safetensors", &config, all_tensors)
        } else {
            ArchitectureRegistry::infer_from_tensors(dir.display().to_string(), "safetensors", all_tensors)
        }
    }
}

// ==============================================================================
// 2. GGUF BINARY HEADER INSPECTOR
// ==============================================================================

pub struct GgufInspector;

impl GgufInspector {
    const GGUF_MAGIC: [u8; 4] = [0x47, 0x47, 0x55, 0x46]; // "GGUF" in LE

    pub fn inspect_file(path: &Path) -> Result<(HashMap<String, Value>, Vec<TensorMeta>), String> {
        let mut file = File::open(path).map_err(|e| format!("failed to open GGUF {:?}: {e}", path))?;
        let mut reader = BufReader::new(&mut file);

        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if magic != Self::GGUF_MAGIC {
            return Err("invalid GGUF magic identifier".to_string());
        }

        let mut v_bytes = [0u8; 4];
        reader.read_exact(&mut v_bytes).map_err(|e| e.to_string())?;
        let _version = u32::from_le_bytes(v_bytes);

        let mut tc_bytes = [0u8; 8];
        reader.read_exact(&mut tc_bytes).map_err(|e| e.to_string())?;
        let tensor_count = u64::from_le_bytes(tc_bytes) as usize;

        let mut kv_bytes = [0u8; 8];
        reader.read_exact(&mut kv_bytes).map_err(|e| e.to_string())?;
        let kv_count = u64::from_le_bytes(kv_bytes) as usize;

        let mut metadata = HashMap::new();

        // Read metadata KV pairs (bounded up to 8192 entries)
        let bound_kvs = kv_count.min(8192);
        for _ in 0..bound_kvs {
            if let Ok(key) = read_gguf_string(&mut reader) {
                let mut type_buf = [0u8; 4];
                if reader.read_exact(&mut type_buf).is_err() {
                    break;
                }
                let val_type = u32::from_le_bytes(type_buf);
                if let Ok(val) = read_gguf_value(&mut reader, val_type) {
                    metadata.insert(key, val);
                }
            } else {
                break;
            }
        }

        // Read tensor info entries
        let mut tensors = Vec::new();
        let bound_tensors = tensor_count.min(16384);
        for _ in 0..bound_tensors {
            if let Ok(name) = read_gguf_string(&mut reader) {
                let mut ndim_buf = [0u8; 4];
                if reader.read_exact(&mut ndim_buf).is_err() {
                    break;
                }
                let n_dims = u32::from_le_bytes(ndim_buf) as usize;
                if n_dims > 8 {
                    return Err(format!("gguf tensor {name} has invalid rank {n_dims}"));
                }
                let mut shape = Vec::with_capacity(n_dims);
                for _ in 0..n_dims {
                    let mut dim_buf = [0u8; 8];
                    if reader.read_exact(&mut dim_buf).is_err() {
                        break;
                    }
                    shape.push(usize::try_from(u64::from_le_bytes(dim_buf)).unwrap_or(0));
                }

                let mut type_buf = [0u8; 4];
                if reader.read_exact(&mut type_buf).is_err() {
                    break;
                }
                let t_type = u32::from_le_bytes(type_buf);

                let mut offset_buf = [0u8; 8];
                if reader.read_exact(&mut offset_buf).is_err() {
                    break;
                }
                let offset = u64::from_le_bytes(offset_buf);

                let dtype_str = gguf_type_to_string(t_type);
                let num_elements = shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .unwrap_or(0);
                let size_bytes = ggml_tensor_bytes(&dtype_str, num_elements);

                tensors.push(TensorMeta {
                    name,
                    shape,
                    dtype: dtype_str,
                    size_bytes,
                    offset,
                });
            } else {
                break;
            }
        }

        Ok((metadata, tensors))
    }

    pub fn inspect_model(path: &Path) -> Result<ModelMetadata, String> {
        let (metadata, tensors) = Self::inspect_file(path)?;
        ArchitectureRegistry::classify_from_gguf(path.display().to_string(), metadata, tensors)
    }
}

// Helpers for GGUF parsing
fn read_gguf_string<R: Read>(reader: &mut R) -> Result<String, String> {
    let mut len_bytes = [0u8; 8];
    reader.read_exact(&mut len_bytes).map_err(|e| e.to_string())?;
    let len = u64::from_le_bytes(len_bytes) as usize;
    if len > 65536 {
        return Err("gguf string too large".into());
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).map_err(|e| e.to_string())?;
    String::from_utf8(buf).map_err(|e| e.to_string())
}

const MAX_GGUF_INSPECT_DEPTH: usize = 16;

fn read_gguf_value<R: Read>(reader: &mut R, val_type: u32) -> Result<Value, String> {
    read_gguf_value_depth(reader, val_type, 0)
}

fn read_gguf_value_depth<R: Read>(reader: &mut R, val_type: u32, depth: usize) -> Result<Value, String> {
    if depth > MAX_GGUF_INSPECT_DEPTH {
        return Err("gguf nesting exceeds max depth".into());
    }
    match val_type {
        0 => { // UINT8
            let mut b = [0u8; 1];
            reader.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Value::from(b[0]))
        }
        1 => { // INT8
            let mut b = [0u8; 1];
            reader.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Value::from(b[0] as i8))
        }
        2 => { // UINT16
            let mut b = [0u8; 2];
            reader.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Value::from(u16::from_le_bytes(b)))
        }
        3 => { // INT16
            let mut b = [0u8; 2];
            reader.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Value::from(i16::from_le_bytes(b)))
        }
        4 => { // UINT32
            let mut b = [0u8; 4];
            reader.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Value::from(u32::from_le_bytes(b)))
        }
        5 => { // INT32
            let mut b = [0u8; 4];
            reader.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Value::from(i32::from_le_bytes(b)))
        }
        6 => { // FLOAT32
            let mut b = [0u8; 4];
            reader.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Value::from(f32::from_le_bytes(b)))
        }
        7 => { // BOOL
            let mut b = [0u8; 1];
            reader.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Value::from(b[0] != 0))
        }
        8 => { // STRING
            let s = read_gguf_string(reader)?;
            Ok(Value::from(s))
        }
        9 => { // ARRAY
            let mut type_buf = [0u8; 4];
            reader.read_exact(&mut type_buf).map_err(|e| e.to_string())?;
            let elem_type = u32::from_le_bytes(type_buf);
            let mut len_buf = [0u8; 8];
            reader.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
            let raw_len = u64::from_le_bytes(len_buf);
            if raw_len > 262_144 {
                if raw_len > 4 * 1024 * 1024 {
                    return Err(format!("gguf array too large: {raw_len}"));
                }
                for _ in 0..raw_len {
                    skip_gguf_value_depth(reader, elem_type, depth + 1)?;
                }
                return Ok(Value::Array(Vec::new()));
            }
            let arr_len = raw_len as usize;
            let mut items = Vec::with_capacity(arr_len);
            for _ in 0..arr_len {
                items.push(read_gguf_value_depth(reader, elem_type, depth + 1)?);
            }
            Ok(Value::Array(items))
        }
        10 => { // UINT64
            let mut b = [0u8; 8];
            reader.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Value::from(u64::from_le_bytes(b)))
        }
        11 => { // INT64
            let mut b = [0u8; 8];
            reader.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Value::from(i64::from_le_bytes(b)))
        }
        12 => { // FLOAT64
            let mut b = [0u8; 8];
            reader.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Value::from(f64::from_le_bytes(b)))
        }
        _ => Err(format!("unknown gguf value type {val_type}")),
    }
}

fn skip_gguf_value_depth<R: Read>(reader: &mut R, val_type: u32, depth: usize) -> Result<(), String> {
    if depth > MAX_GGUF_INSPECT_DEPTH {
        return Err("gguf nesting exceeds max depth".into());
    }
    match val_type {
        0 | 1 | 7 => {
            let mut b = [0u8; 1];
            reader.read_exact(&mut b).map_err(|e| e.to_string())
        }
        2 | 3 => {
            let mut b = [0u8; 2];
            reader.read_exact(&mut b).map_err(|e| e.to_string())
        }
        4..=6 => {
            let mut b = [0u8; 4];
            reader.read_exact(&mut b).map_err(|e| e.to_string())
        }
        10..=12 => {
            let mut b = [0u8; 8];
            reader.read_exact(&mut b).map_err(|e| e.to_string())
        }
        8 => {
            let mut len_bytes = [0u8; 8];
            reader.read_exact(&mut len_bytes).map_err(|e| e.to_string())?;
            let len = u64::from_le_bytes(len_bytes);
            std::io::copy(&mut reader.by_ref().take(len), &mut std::io::sink())
                .map(|_| ())
                .map_err(|e| e.to_string())
        }
        9 => {
            let mut type_buf = [0u8; 4];
            reader.read_exact(&mut type_buf).map_err(|e| e.to_string())?;
            let elem_type = u32::from_le_bytes(type_buf);
            let mut len_buf = [0u8; 8];
            reader.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
            let raw_len = u64::from_le_bytes(len_buf);
            if raw_len > 4 * 1024 * 1024 {
                return Err(format!("gguf array too large: {raw_len}"));
            }
            for _ in 0..raw_len {
                skip_gguf_value_depth(reader, elem_type, depth + 1)?;
            }
            Ok(())
        }
        _ => Err(format!("unknown gguf value type {val_type}")),
    }
}

fn gguf_type_to_string(t: u32) -> String {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        _ => "UNKNOWN",
    }
    .to_string()
}

fn ggml_tensor_bytes(dtype: &str, num_elements: usize) -> usize {
    match dtype {
        "F32" | "I32" => num_elements * 4,
        "F16" | "BF16" | "I16" => num_elements * 2,
        "I8" => num_elements,
        "F64" | "I64" => num_elements * 8,
        "Q4_0" => num_elements.div_ceil(32) * 18,
        "Q4_1" => num_elements.div_ceil(32) * 20,
        "Q5_0" => num_elements.div_ceil(32) * 22,
        "Q5_1" => num_elements.div_ceil(32) * 24,
        "Q8_0" => num_elements.div_ceil(32) * 34,
        "Q8_1" => num_elements.div_ceil(32) * 36,
        "Q2_K" => num_elements.div_ceil(256) * 84,
        "Q3_K" => num_elements.div_ceil(256) * 110,
        "Q4_K" => num_elements.div_ceil(256) * 144,
        "Q5_K" => num_elements.div_ceil(256) * 176,
        "Q6_K" => num_elements.div_ceil(256) * 210,
        "Q8_K" => num_elements.div_ceil(256) * 292,
        "IQ2_XXS" => num_elements.div_ceil(256) * 66,
        "IQ2_XS" => num_elements.div_ceil(256) * 74,
        "IQ2_S" => num_elements.div_ceil(256) * 82,
        "IQ3_XXS" => num_elements.div_ceil(256) * 98,
        "IQ3_S" => num_elements.div_ceil(256) * 110,
        "IQ1_S" => num_elements.div_ceil(256) * 50,
        "IQ1_M" => num_elements.div_ceil(256) * 56,
        "IQ4_NL" => num_elements.div_ceil(32) * 18,
        "IQ4_XS" => num_elements.div_ceil(256) * 136,
        _ => num_elements * 2,
    }
}

fn dtype_to_bytes(dtype: &str) -> usize {
    match dtype {
        "F32" => 4,
        "F16" | "BF16" => 2,
        "Q8_0" | "Q8_1" | "Q8_K" => 1,
        "Q4_0" | "Q4_1" | "Q4_K" => 1, // effective amortized ~0.56 bytes, minimum 1 byte chunk
        "IQ2_XXS" | "IQ2_XS" => 1,
        _ => 2,
    }
}

// ==============================================================================
// 3. ARCHITECTURE REGISTRY & MODEL ESTIMATOR
// ==============================================================================

pub struct ArchitectureRegistry;

impl ArchitectureRegistry {
    /// Classify model architecture from a standard config.json JSON payload.
    pub fn classify_from_config(
        model_id: String,
        format: &str,
        config: &Value,
        tensors: Vec<TensorMeta>,
    ) -> Result<ModelMetadata, String> {
        let arch_name = config
            .get("architectures")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.first())
            .and_then(|v| v.as_str())
            .or_else(|| config.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("UnknownModel")
            .to_string();

        let num_layers = config
            .get("num_hidden_layers")
            .or_else(|| config.get("n_layer"))
            .or_else(|| config.get("num_layers"))
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;

        let hidden_dim = config
            .get("hidden_size")
            .or_else(|| config.get("d_model"))
            .and_then(|v| v.as_u64())
            .unwrap_or(4096) as usize;

        let intermediate_dim = config
            .get("intermediate_size")
            .and_then(|v| v.as_u64())
            .unwrap_or((hidden_dim * 4) as u64) as usize;

        let vocab_size = config
            .get("vocab_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(32000) as usize;

        let context_length = config
            .get("max_position_embeddings")
            .or_else(|| config.get("seq_length"))
            .and_then(|v| v.as_u64())
            .unwrap_or(4096) as usize;

        let is_tied = config
            .get("tie_word_embeddings")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        // Classify MoE parameters
        let num_routed_experts = config
            .get("num_local_experts")
            .or_else(|| config.get("num_experts"))
            .or_else(|| config.get("n_routed_experts"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(0);

        let num_shared_experts = config
            .get("n_shared_experts")
            .or_else(|| config.get("num_shared_experts"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(0);

        let top_k = config
            .get("num_experts_per_tok")
            .or_else(|| config.get("top_k"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(if num_routed_experts > 0 { 2 } else { 1 });

        // Hybrid SSM detection (e.g. Mamba2 / Jamba)
        let ssm_layers = config
            .get("num_ssm_layers")
            .or_else(|| config.get("ssm_layers"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(0);

        let arch_family = if ssm_layers > 0 {
            ArchitectureFamily::HybridSSM {
                num_routed_experts,
                num_ssm_layers: ssm_layers,
                state_dim: config.get("state_size").and_then(|v| v.as_u64()).unwrap_or(16) as usize,
            }
        } else if num_routed_experts > 0 {
            ArchitectureFamily::MoE {
                num_routed_experts,
                num_shared_experts,
                top_k,
            }
        } else {
            ArchitectureFamily::Dense
        };

        // Attention classification
        let num_q_heads = config
            .get("num_attention_heads")
            .or_else(|| config.get("n_head"))
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;

        let num_kv_heads = config
            .get("num_key_value_heads")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(num_q_heads);

        // Check for DeepSeek MLA
        let attention_type = if let Some(kv_lora) = config.get("kv_lora_rank").and_then(|v| v.as_u64()) {
            AttentionType::MLA {
                q_lora_rank: config.get("q_lora_rank").and_then(|v| v.as_u64()).map(|n| n as usize),
                kv_lora_rank: kv_lora as usize,
                qk_nope_head_dim: config.get("qk_nope_head_dim").and_then(|v| v.as_u64()).unwrap_or(128) as usize,
                qk_rope_head_dim: config.get("qk_rope_head_dim").and_then(|v| v.as_u64()).unwrap_or(64) as usize,
                v_head_dim: config.get("v_head_dim").and_then(|v| v.as_u64()).unwrap_or(128) as usize,
            }
        } else if num_kv_heads == 1 {
            AttentionType::MQA {
                num_query_heads: num_q_heads,
            }
        } else if num_kv_heads < num_q_heads {
            AttentionType::GQA {
                num_query_heads: num_q_heads,
                num_kv_heads,
            }
        } else {
            AttentionType::MHA {
                num_heads: num_q_heads,
            }
        };

        // Parameter estimation
        let (total_params, active_params) = ModelEstimator::compute_param_counts(
            &arch_family,
            num_layers,
            hidden_dim,
            intermediate_dim,
            vocab_size,
            is_tied,
        );

        Ok(ModelMetadata {
            model_id,
            format: format.to_string(),
            architecture_name: arch_name,
            arch_family,
            attention_type,
            num_layers,
            hidden_dim,
            intermediate_dim,
            vocab_size,
            context_length,
            total_parameters: total_params,
            active_parameters_per_token: active_params,
            is_tied_embeddings: is_tied,
            head_dim: config.get("head_dim").and_then(|v| v.as_u64()).map(|n| n as usize),
            lora_ranks: Vec::new(),
            tensors,
        })
    }

    /// Infer model metadata strictly from tensor names and dimensions if config.json is absent.
    pub fn infer_from_tensors(
        model_id: String,
        format: &str,
        tensors: Vec<TensorMeta>,
    ) -> Result<ModelMetadata, String> {
        let mut max_layer = 0;
        let mut max_expert = 0;
        let mut hidden_dim = 4096;
        let mut intermediate_dim = 14336;
        let mut vocab_size = 32000;
        let mut total_params: u64 = 0;

        for t in &tensors {
            let num_el: u64 = t.shape.iter().map(|&x| x as u64).product();
            total_params += num_el;

            // Detect layer index from naming e.g. "model.layers.15..."
            if let Some(pos) = t.name.find("layers.") {
                let rest = &t.name[pos + 7..];
                if let Some(end) = rest.find('.') {
                    if let Ok(l) = rest[..end].parse::<usize>() {
                        max_layer = max_layer.max(l + 1);
                    }
                }
            }

            // Detect expert index e.g. "experts.7..."
            if let Some(pos) = t.name.find("experts.") {
                let rest = &t.name[pos + 8..];
                if let Some(end) = rest.find('.') {
                    if let Ok(e) = rest[..end].parse::<usize>() {
                        max_expert = max_expert.max(e + 1);
                    }
                }
            }

            if t.name.contains("embed_tokens") && t.shape.len() == 2 {
                vocab_size = t.shape[0];
                hidden_dim = t.shape[1];
            }
            if (t.name.contains("w1") || t.name.contains("gate_proj")) && t.shape.len() == 2 {
                intermediate_dim = t.shape[0].max(t.shape[1]);
            }
        }

        let arch_family = if max_expert > 0 {
            ArchitectureFamily::MoE {
                num_routed_experts: max_expert,
                num_shared_experts: 0,
                top_k: 2,
            }
        } else {
            ArchitectureFamily::Dense
        };

        let num_layers = max_layer.max(1);
        let active_params = if max_expert > 0 {
            total_params / (max_expert as u64 / 2).max(1)
        } else {
            total_params
        };

        Ok(ModelMetadata {
            model_id,
            format: format.to_string(),
            architecture_name: if max_expert > 0 { "InferredMoE" } else { "InferredDense" }.to_string(),
            arch_family,
            attention_type: AttentionType::GQA {
                num_query_heads: 32,
                num_kv_heads: 8,
            },
            num_layers,
            hidden_dim,
            intermediate_dim,
            vocab_size,
            context_length: 4096,
            total_parameters: total_params,
            active_parameters_per_token: active_params,
            is_tied_embeddings: false,
            head_dim: None,
            lora_ranks: Vec::new(),
            tensors,
        })
    }

    /// Classify model architecture from GGUF metadata map.
    pub fn classify_from_gguf(
        model_id: String,
        meta: HashMap<String, Value>,
        tensors: Vec<TensorMeta>,
    ) -> Result<ModelMetadata, String> {
        let arch = meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama");

        let get_u64 = |suffix: &str| -> Option<u64> {
            meta.get(&format!("{arch}.{suffix}"))
                .or_else(|| meta.get(&format!("general.{suffix}")))
                .and_then(|v| v.as_u64())
        };

        let num_layers = get_u64("block_count").unwrap_or(32) as usize;
        let hidden_dim = get_u64("embedding_length").unwrap_or(4096) as usize;
        let context_length = get_u64("context_length").unwrap_or(4096) as usize;

        let num_routed_experts = get_u64("expert_count").map(|n| n as usize).unwrap_or(0);
        let num_shared_experts = get_u64("expert_shared_count").map(|n| n as usize).unwrap_or(0);
        let top_k = get_u64("expert_used_count").map(|n| n as usize).unwrap_or(2);
        let intermediate_dim = if num_routed_experts > 0 {
            get_u64("expert_feed_forward_length")
                .filter(|&n| n > 0)
                .or_else(|| get_u64("feed_forward_length"))
                .unwrap_or((hidden_dim * 4) as u64) as usize
        } else {
            get_u64("feed_forward_length").unwrap_or((hidden_dim * 4) as u64) as usize
        };

        let num_q_heads = get_u64("attention.head_count").unwrap_or(32) as usize;
        let num_kv_heads = get_u64("attention.head_count_kv").map(|n| n as usize).unwrap_or(num_q_heads);
        let head_dim = get_u64("attention.key_length").map(|n| n as usize);

        let vocab_size = get_u64("vocab_size")
            .map(|n| n as usize)
            .or_else(|| {
                meta.get("tokenizer.ggml.tokens")
                    .and_then(|v| v.as_array())
                    .map(|a| a.len())
                    .filter(|&n| n > 0)
            })
            .unwrap_or(32000);

        let has_output_weight = tensors.iter().any(|t| t.name == "output.weight");
        let is_tied_embeddings = meta
            .get(&format!("{arch}.tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or(!tensors.is_empty() && !has_output_weight);

        let arch_lower = arch.to_ascii_lowercase();
        let arch_family = if num_routed_experts > 0
            || arch_lower.contains("qwen3moe")
            || arch_lower.contains("olmoe")
        {
            ArchitectureFamily::MoE {
                num_routed_experts,
                num_shared_experts,
                top_k,
            }
        } else {
            ArchitectureFamily::Dense
        };

        let attention_type = if num_kv_heads < num_q_heads {
            AttentionType::GQA {
                num_query_heads: num_q_heads,
                num_kv_heads,
            }
        } else {
            AttentionType::MHA {
                num_heads: num_q_heads,
            }
        };

        let (total_params, active_params) = ModelEstimator::compute_param_counts(
            &arch_family,
            num_layers,
            hidden_dim,
            intermediate_dim,
            vocab_size,
            is_tied_embeddings,
        );

        Ok(ModelMetadata {
            model_id,
            format: "gguf".to_string(),
            architecture_name: arch.to_string(),
            arch_family,
            attention_type,
            num_layers,
            hidden_dim,
            intermediate_dim,
            vocab_size,
            context_length,
            total_parameters: total_params,
            active_parameters_per_token: active_params,
            is_tied_embeddings,
            head_dim,
            lora_ranks: Vec::new(),
            tensors,
        })
    }
}

// ==============================================================================
// 4. MODEL ESTIMATOR
// ==============================================================================

pub struct ModelEstimator;

impl ModelEstimator {
    /// Analytical computation of total parameters and active parameters per token.
    pub fn compute_param_counts(
        arch_family: &ArchitectureFamily,
        num_layers: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
        vocab_size: usize,
        is_tied: bool,
    ) -> (u64, u64) {
        // Embeddings: vocab_size * hidden_dim
        let embed_params = (vocab_size * hidden_dim) as u64;
        let lm_head_params = if is_tied { 0 } else { embed_params };

        // Self-Attention per layer: Q, K, V, O projections: ~ 4 * hidden_dim^2
        let attn_params_per_layer = (4 * hidden_dim * hidden_dim) as u64;

        // FFN per expert: SwiGLU = W1 (hidden x inter) + W2 (inter x hidden) + W3 (hidden x inter)
        // total = 3 * hidden_dim * intermediate_dim
        let ffn_params_per_expert = (3 * hidden_dim * intermediate_dim) as u64;

        match arch_family {
            ArchitectureFamily::Dense => {
                let ffn_per_layer = ffn_params_per_expert;
                let layer_params = attn_params_per_layer + ffn_per_layer;
                let total = embed_params + lm_head_params + (layer_params * num_layers as u64);
                (total, total)
            }
            ArchitectureFamily::MoE {
                num_routed_experts,
                num_shared_experts,
                top_k,
            } => {
                let shared_ffn = (*num_shared_experts as u64) * ffn_params_per_expert;
                let routed_ffn_total = (*num_routed_experts as u64) * ffn_params_per_expert;
                let gate_params = (*num_routed_experts * hidden_dim) as u64;

                let layer_total = attn_params_per_layer + gate_params + shared_ffn + routed_ffn_total;
                let total = embed_params + lm_head_params + (layer_total * num_layers as u64);

                let layer_active = attn_params_per_layer + gate_params + shared_ffn + ((*top_k as u64) * ffn_params_per_expert);
                let active = embed_params + lm_head_params + (layer_active * num_layers as u64);

                (total, active)
            }
            ArchitectureFamily::HybridSSM {
                num_routed_experts,
                num_ssm_layers,
                state_dim,
            } => {
                let ssm_param = (2 * hidden_dim * state_dim + hidden_dim * hidden_dim) as u64;
                let routed_ffn_total = (*num_routed_experts as u64) * ffn_params_per_expert;
                let total = embed_params
                    + lm_head_params
                    + ((attn_params_per_layer + routed_ffn_total) * num_layers as u64)
                    + (ssm_param * *num_ssm_layers as u64);
                let active = total;
                (total, active)
            }
        }
    }

    /// Estimate memory requirements across precisions for a given model metadata.
    pub fn estimate_memory(meta: &ModelMetadata, chunk_size: usize) -> ModelMemoryEstimate {
        let total_p = meta.total_parameters as f64;
        let _active_p = meta.active_parameters_per_token as f64;

        // Weights:
        // FP16: 2.0 bytes/param
        let weight_bytes_fp16 = (total_p * 2.0) as usize;
        // FP8: 1.0 bytes/param
        let weight_bytes_fp8 = (total_p * 1.0) as usize;
        // Q8_0: 34 bytes / 32 weights = 1.0625 bytes/param
        let weight_bytes_q8 = (total_p * 1.0625) as usize;
        // Q4_0: 18 bytes / 32 weights = 0.5625 bytes/param
        let weight_bytes_q4 = (total_p * 0.5625) as usize;
        // IQ2_XXS: 2.06 bits / weight = 0.2575 bytes/param
        let weight_bytes_iq2 = (total_p * 0.2575) as usize;

        // KV Cache per token:
        // Standard: 2 * num_layers * num_kv_heads * head_dim * bytes_per_elem
        let head_dim = meta.head_dim.unwrap_or_else(|| {
            let num_q_heads = match meta.attention_type {
                AttentionType::MHA { num_heads } => num_heads,
                AttentionType::GQA { num_query_heads, .. } => num_query_heads,
                AttentionType::MQA { num_query_heads } => num_query_heads,
                AttentionType::MLA { .. } => 32,
            };
            let kv_h = match meta.attention_type {
                AttentionType::GQA { num_kv_heads, .. } => num_kv_heads.max(1),
                AttentionType::MHA { num_heads } => num_heads.max(1),
                AttentionType::MQA { .. } | AttentionType::MLA { .. } => 1,
            };
            meta.tensors
                .iter()
                .find(|t| t.name.ends_with("attn_k.weight") && t.shape.len() == 2)
                .and_then(|t| {
                    let k_out = if t.shape[0] == meta.hidden_dim && t.shape[1] != meta.hidden_dim {
                        t.shape[1]
                    } else {
                        t.shape[0]
                    };
                    (k_out >= kv_h).then(|| (k_out / kv_h).max(1))
                })
                .unwrap_or_else(|| (meta.hidden_dim / num_q_heads.max(1)).max(1))
        });
        let kv_heads = match meta.attention_type {
            AttentionType::MHA { num_heads } => num_heads,
            AttentionType::GQA { num_kv_heads, .. } => num_kv_heads,
            AttentionType::MQA { .. } => 1,
            AttentionType::MLA { kv_lora_rank, .. } => kv_lora_rank / head_dim.max(1),
        };

        // In Q4 KV cache (Phase 4): 0.5625 bytes/param
        let kv_bytes_per_token = 2 * meta.num_layers * kv_heads * head_dim;

        // Activation scratch for chunk B_chunk (intermediate SwiGLU buffers)
        let activation_scratch_bytes = chunk_size * meta.hidden_dim * 4 * 4;

        // SSM states if hybrid
        let ssm_state_bytes = match meta.arch_family {
            ArchitectureFamily::HybridSSM { num_ssm_layers, state_dim, .. } => {
                num_ssm_layers * meta.hidden_dim * state_dim * 4
            }
            _ => 0,
        };

        // LoRA adapter rank memory
        let lora_adapter_bytes = meta.lora_ranks.iter().map(|&r| {
            2 * r * (meta.hidden_dim + meta.intermediate_dim) * meta.num_layers * 2
        }).sum();

        ModelMemoryEstimate {
            total_parameters: meta.total_parameters,
            active_parameters: meta.active_parameters_per_token,
            weight_bytes_fp16,
            weight_bytes_fp8,
            weight_bytes_q8,
            weight_bytes_q4,
            weight_bytes_iq2,
            kv_cache_bytes_per_token: kv_bytes_per_token,
            activation_scratch_bytes,
            ssm_state_bytes,
            lora_adapter_bytes,
        }
    }
}

// ==============================================================================
// 5. HUGGING FACE REMOTE PROBE
// ==============================================================================

pub struct HfRemoteProbe;

impl HfRemoteProbe {
    /// Probe known frontier architectures or query standard templates when given a Hugging Face repo ID.
    pub fn probe(repo_id: &str) -> Result<ModelMetadata, String> {
        let repo_lower = repo_id.to_lowercase();

        // Built-in knowledge base for frontier MoE and hybrid models
        if repo_lower.contains("mixtral-8x7b") {
            return Self::build_preset_mixtral_8x7b(repo_id);
        } else if repo_lower.contains("mixtral-8x22b") {
            return Self::build_preset_mixtral_8x22b(repo_id);
        } else if repo_lower.contains("deepseek-v3") || repo_lower.contains("deepseek-r1") {
            return Self::build_preset_deepseek_v3(repo_id);
        } else if repo_lower.contains("deepseek-v2") {
            return Self::build_preset_deepseek_v2(repo_id);
        } else if repo_lower.contains("qwen3")
            && (repo_lower.contains("30b") || repo_lower.contains("moe") || repo_lower.contains("a3b"))
        {
            return Self::build_preset_qwen3_moe(repo_id);
        } else if repo_lower.contains("qwen2") && repo_lower.contains("moe") {
            return Self::build_preset_qwen2_moe(repo_id);
        } else if repo_lower.contains("llama-4") || repo_lower.contains("744b") {
            return Self::build_preset_llama4_moe(repo_id);
        }

        // Generic fallback model
        let (total, active) = ModelEstimator::compute_param_counts(
            &ArchitectureFamily::Dense,
            32,
            4096,
            14336,
            32000,
            false,
        );

        Ok(ModelMetadata {
            model_id: repo_id.to_string(),
            format: "hf-remote".to_string(),
            architecture_name: "GenericCausalLM".to_string(),
            arch_family: ArchitectureFamily::Dense,
            attention_type: AttentionType::GQA {
                num_query_heads: 32,
                num_kv_heads: 8,
            },
            num_layers: 32,
            hidden_dim: 4096,
            intermediate_dim: 14336,
            vocab_size: 32000,
            context_length: 4096,
            total_parameters: total,
            active_parameters_per_token: active,
            is_tied_embeddings: false,
            head_dim: None,
            lora_ranks: Vec::new(),
            tensors: Vec::new(),
        })
    }

    fn build_preset_mixtral_8x7b(repo_id: &str) -> Result<ModelMetadata, String> {
        let arch = ArchitectureFamily::MoE {
            num_routed_experts: 8,
            num_shared_experts: 0,
            top_k: 2,
        };
        let (total, active) = ModelEstimator::compute_param_counts(&arch, 32, 4096, 14336, 32000, false);
        Ok(ModelMetadata {
            model_id: repo_id.to_string(),
            format: "hf-remote".to_string(),
            architecture_name: "MixtralForCausalLM".to_string(),
            arch_family: arch,
            attention_type: AttentionType::GQA {
                num_query_heads: 32,
                num_kv_heads: 8,
            },
            num_layers: 32,
            hidden_dim: 4096,
            intermediate_dim: 14336,
            vocab_size: 32000,
            context_length: 32768,
            total_parameters: total,
            active_parameters_per_token: active,
            is_tied_embeddings: false,
            head_dim: None,
            lora_ranks: Vec::new(),
            tensors: Vec::new(),
        })
    }

    fn build_preset_mixtral_8x22b(repo_id: &str) -> Result<ModelMetadata, String> {
        let arch = ArchitectureFamily::MoE {
            num_routed_experts: 8,
            num_shared_experts: 0,
            top_k: 2,
        };
        let (total, active) = ModelEstimator::compute_param_counts(&arch, 56, 6144, 16384, 32768, false);
        Ok(ModelMetadata {
            model_id: repo_id.to_string(),
            format: "hf-remote".to_string(),
            architecture_name: "MixtralForCausalLM".to_string(),
            arch_family: arch,
            attention_type: AttentionType::GQA {
                num_query_heads: 48,
                num_kv_heads: 8,
            },
            num_layers: 56,
            hidden_dim: 6144,
            intermediate_dim: 16384,
            vocab_size: 32768,
            context_length: 65536,
            total_parameters: total,
            active_parameters_per_token: active,
            is_tied_embeddings: false,
            head_dim: None,
            lora_ranks: Vec::new(),
            tensors: Vec::new(),
        })
    }

    fn build_preset_deepseek_v3(repo_id: &str) -> Result<ModelMetadata, String> {
        let arch = ArchitectureFamily::MoE {
            num_routed_experts: 256,
            num_shared_experts: 1,
            top_k: 8,
        };
        let (total, active) = ModelEstimator::compute_param_counts(&arch, 61, 7168, 2048, 129280, false);
        Ok(ModelMetadata {
            model_id: repo_id.to_string(),
            format: "hf-remote".to_string(),
            architecture_name: "DeepseekV3ForCausalLM".to_string(),
            arch_family: arch,
            attention_type: AttentionType::MLA {
                q_lora_rank: Some(1536),
                kv_lora_rank: 512,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
            },
            num_layers: 61,
            hidden_dim: 7168,
            intermediate_dim: 2048,
            vocab_size: 129280,
            context_length: 131072,
            total_parameters: total,
            active_parameters_per_token: active,
            is_tied_embeddings: false,
            head_dim: None,
            lora_ranks: Vec::new(),
            tensors: Vec::new(),
        })
    }

    fn build_preset_deepseek_v2(repo_id: &str) -> Result<ModelMetadata, String> {
        let arch = ArchitectureFamily::MoE {
            num_routed_experts: 160,
            num_shared_experts: 2,
            top_k: 6,
        };
        let (total, active) = ModelEstimator::compute_param_counts(&arch, 60, 5120, 1536, 102400, false);
        Ok(ModelMetadata {
            model_id: repo_id.to_string(),
            format: "hf-remote".to_string(),
            architecture_name: "DeepseekV2ForCausalLM".to_string(),
            arch_family: arch,
            attention_type: AttentionType::MLA {
                q_lora_rank: None,
                kv_lora_rank: 512,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
            },
            num_layers: 60,
            hidden_dim: 5120,
            intermediate_dim: 1536,
            vocab_size: 102400,
            context_length: 131072,
            total_parameters: total,
            active_parameters_per_token: active,
            is_tied_embeddings: false,
            head_dim: None,
            lora_ranks: Vec::new(),
            tensors: Vec::new(),
        })
    }

    fn build_preset_qwen2_moe(repo_id: &str) -> Result<ModelMetadata, String> {
        let arch = ArchitectureFamily::MoE {
            num_routed_experts: 64,
            num_shared_experts: 0,
            top_k: 8,
        };
        let (total, active) = ModelEstimator::compute_param_counts(&arch, 28, 3584, 2560, 152064, false);
        Ok(ModelMetadata {
            model_id: repo_id.to_string(),
            format: "hf-remote".to_string(),
            architecture_name: "Qwen2MoeForCausalLM".to_string(),
            arch_family: arch,
            attention_type: AttentionType::GQA {
                num_query_heads: 28,
                num_kv_heads: 4,
            },
            num_layers: 28,
            hidden_dim: 3584,
            intermediate_dim: 2560,
            vocab_size: 152064,
            context_length: 32768,
            total_parameters: total,
            active_parameters_per_token: active,
            is_tied_embeddings: false,
            head_dim: None,
            lora_ranks: Vec::new(),
            tensors: Vec::new(),
        })
    }

    fn build_preset_qwen3_moe(repo_id: &str) -> Result<ModelMetadata, String> {
        let arch = ArchitectureFamily::MoE {
            num_routed_experts: 128,
            num_shared_experts: 0,
            top_k: 8,
        };
        let (total, active) = ModelEstimator::compute_param_counts(&arch, 48, 2048, 768, 151936, false);
        Ok(ModelMetadata {
            model_id: repo_id.to_string(),
            format: "hf-remote".to_string(),
            architecture_name: "Qwen3MoeForCausalLM".to_string(),
            arch_family: arch,
            attention_type: AttentionType::GQA {
                num_query_heads: 32,
                num_kv_heads: 4,
            },
            num_layers: 48,
            hidden_dim: 2048,
            intermediate_dim: 768,
            vocab_size: 151936,
            context_length: 262144,
            total_parameters: total,
            active_parameters_per_token: active,
            is_tied_embeddings: false,
            head_dim: Some(128),
            lora_ranks: Vec::new(),
            tensors: Vec::new(),
        })
    }

    fn build_preset_llama4_moe(repo_id: &str) -> Result<ModelMetadata, String> {
        let arch = ArchitectureFamily::MoE {
            num_routed_experts: 128,
            num_shared_experts: 0,
            top_k: 4,
        };
        let (total, active) = ModelEstimator::compute_param_counts(&arch, 80, 8192, 28672, 128256, false);
        Ok(ModelMetadata {
            model_id: repo_id.to_string(),
            format: "hf-remote".to_string(),
            architecture_name: "Llama4MoeForCausalLM".to_string(),
            arch_family: arch,
            attention_type: AttentionType::GQA {
                num_query_heads: 64,
                num_kv_heads: 8,
            },
            num_layers: 80,
            hidden_dim: 8192,
            intermediate_dim: 28672,
            vocab_size: 128256,
            context_length: 131072,
            total_parameters: total,
            active_parameters_per_token: active,
            is_tied_embeddings: false,
            head_dim: None,
            lora_ranks: Vec::new(),
            tensors: Vec::new(),
        })
    }
}

/// Generic CLI inspection helper.
pub fn run_inspect_cli(target: &str) -> Result<(), String> {
    let path = PathBuf::from(target);
    let meta = if path.exists() {
        if path.is_dir() {
            SafetensorsInspector::inspect_directory(&path)?
        } else if path.extension().is_some_and(|ext| ext == "gguf") {
            GgufInspector::inspect_model(&path)?
        } else if path.extension().is_some_and(|ext| ext == "safetensors") {
            let (_metadata, tensors) = SafetensorsInspector::inspect_file(&path)?;
            ArchitectureRegistry::infer_from_tensors(target.to_string(), "safetensors", tensors)?
        } else {
            return Err(format!("unrecognized file format at {:?}", path));
        }
    } else {
        HfRemoteProbe::probe(target)?
    };

    let est = ModelEstimator::estimate_memory(&meta, 512);

    println!("==============================================================================");
    println!("SRI ZERO-WEIGHT MODEL INSPECTOR // PRE-FLIGHT REPORT");
    println!("==============================================================================");
    println!("Model ID:             {}", meta.model_id);
    println!("Architecture:         {}", meta.architecture_name);
    println!("Format:               {}", meta.format);
    println!("Total Parameters:     {:.2}B", meta.total_parameters as f64 / 1e9);
    println!("Active Params/Token:  {:.2}B", meta.active_parameters_per_token as f64 / 1e9);
    println!("Layers:               {}", meta.num_layers);
    println!("Hidden Dimension:     {}", meta.hidden_dim);
    println!("Intermediate Dim:     {}", meta.intermediate_dim);
    println!("Vocab Size:           {}", meta.vocab_size);
    println!("Context Window:       {} tokens", meta.context_length);

    match &meta.arch_family {
        ArchitectureFamily::Dense => println!("Model Topology:       Dense Transformer"),
        ArchitectureFamily::MoE { num_routed_experts, num_shared_experts, top_k } => {
            println!("Model Topology:       MoE ({} routed experts, {} shared, Top-{})",
                num_routed_experts, num_shared_experts, top_k);
        }
        ArchitectureFamily::HybridSSM { num_routed_experts, num_ssm_layers, state_dim } => {
            println!("Model Topology:       Hybrid SSM+MoE ({} experts, {} SSM layers, state={})",
                num_routed_experts, num_ssm_layers, state_dim);
        }
    }

    match &meta.attention_type {
        AttentionType::MHA { num_heads } => println!("Attention Type:       MHA ({} heads)", num_heads),
        AttentionType::GQA { num_query_heads, num_kv_heads } => {
            println!("Attention Type:       GQA ({} Query / {} KV heads)", num_query_heads, num_kv_heads);
        }
        AttentionType::MQA { num_query_heads } => println!("Attention Type:       MQA ({} Query / 1 KV head)", num_query_heads),
        AttentionType::MLA { kv_lora_rank, .. } => {
            println!("Attention Type:       DeepSeek MLA (kv_lora_rank={})", kv_lora_rank);
        }
    }

    println!("------------------------------------------------------------------------------");
    println!("ESTIMATED MEMORY PROFILES:");
    println!("  FP16 Uncompressed:  {:.2} GB", est.weight_bytes_fp16 as f64 / (1024.0 * 1024.0 * 1024.0));
    println!("  FP8 Quantized:      {:.2} GB", est.weight_bytes_fp8 as f64 / (1024.0 * 1024.0 * 1024.0));
    println!("  Q8_0 Standard:      {:.2} GB", est.weight_bytes_q8 as f64 / (1024.0 * 1024.0 * 1024.0));
    println!("  Q4_0 / Q4_K:        {:.2} GB", est.weight_bytes_q4 as f64 / (1024.0 * 1024.0 * 1024.0));
    println!("  IQ2_XXS Compressed: {:.2} GB", est.weight_bytes_iq2 as f64 / (1024.0 * 1024.0 * 1024.0));
    println!("  KV Cache (Per 1k):  {:.2} MB", (est.kv_cache_bytes_per_token * 1024) as f64 / (1024.0 * 1024.0));
    println!("==============================================================================");

    Ok(())
}

// ==============================================================================
// 6. UNIT TESTS
// ==============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn named(architecture: &str, model_id: &str, tensor: &str) -> ModelMetadata {
        ModelMetadata {
            model_id: model_id.into(),
            format: "safetensors".into(),
            architecture_name: architecture.into(),
            arch_family: ArchitectureFamily::Dense,
            attention_type: AttentionType::MHA { num_heads: 8 },
            num_layers: 4,
            hidden_dim: 64,
            intermediate_dim: 128,
            vocab_size: 100,
            context_length: 128,
            total_parameters: 1,
            active_parameters_per_token: 1,
            is_tied_embeddings: false,
            head_dim: None,
            lora_ranks: vec![],
            tensors: vec![TensorMeta { name: tensor.into(), shape: vec![1], dtype: "F16".into(), size_bytes: 2, offset: 0 }],
        }
    }

    #[test]
    fn test_only_models_built_to_loop_are_looped_by_design() {
        let plain = "model.layers.0.mlp.experts.0.gate_proj.weight";
        for (arch, id) in [("Qwen3MoeForCausalLM", "Qwen/Qwen3-30B-A3B"), ("OlmoeForCausalLM", "allenai/OLMoE-1B-7B"), ("MixtralForCausalLM", "mistralai/Mixtral-8x7B"), ("", "")] {
            assert!(!loops_by_design(&named(arch, id, plain)), "{arch} {id}");
        }
        assert!(loops_by_design(&named("LoopedMoeForCausalLM", "x/y", plain)));
        assert!(loops_by_design(&named("X", "someone/Ouro-2.6B", plain)));
        assert!(loops_by_design(&named("X", "x/y", "model.recurrent_depth.core.0.weight")));
    }

    #[test]
    fn test_safetensors_synthetic_header_inspection() {
        let header_json = serde_json::json!({
            "__metadata__": { "format": "pt" },
            "model.layers.0.self_attn.q_proj.weight": {
                "dtype": "F16",
                "shape": [4096, 4096],
                "data_offsets": [0, 33554432]
            },
            "model.layers.0.block_sparse_moe.experts.0.w1.weight": {
                "dtype": "F16",
                "shape": [14336, 4096],
                "data_offsets": [33554432, 150994944]
            }
        });

        let header_str = header_json.to_string();
        let header_bytes = header_str.as_bytes();
        let header_len = header_bytes.len() as u64;

        let mut buffer = Vec::new();
        buffer.extend_from_slice(&header_len.to_le_bytes());
        buffer.extend_from_slice(header_bytes);

        let mut cursor = Cursor::new(buffer);
        let (meta, tensors) = SafetensorsInspector::inspect_reader(&mut cursor)
            .expect("failed to inspect synthetic safetensors header");

        assert!(meta.is_some());
        assert_eq!(tensors.len(), 2);
        let q_proj = tensors.iter().find(|t| t.name == "model.layers.0.self_attn.q_proj.weight")
            .expect("expected q_proj tensor");
        assert_eq!(q_proj.shape, vec![4096, 4096]);
        assert_eq!(q_proj.size_bytes, 33554432);

        let w1 = tensors.iter().find(|t| t.name == "model.layers.0.block_sparse_moe.experts.0.w1.weight")
            .expect("expected w1 tensor");
        assert_eq!(w1.shape, vec![14336, 4096]);
    }

    #[test]
    fn test_model_estimator_mixtral_8x7b() {
        let meta = HfRemoteProbe::probe("mistralai/Mixtral-8x7B-v0.1").unwrap();
        assert_eq!(meta.num_layers, 32);
        assert_eq!(meta.hidden_dim, 4096);
        assert_eq!(meta.intermediate_dim, 14336);

        match meta.arch_family {
            ArchitectureFamily::MoE { num_routed_experts, top_k, .. } => {
                assert_eq!(num_routed_experts, 8);
                assert_eq!(top_k, 2);
            }
            _ => panic!("expected MoE family"),
        }

        let est = ModelEstimator::estimate_memory(&meta, 512);
        assert!(est.total_parameters > 40_000_000_000);
        assert!(est.active_parameters < 15_000_000_000);
        // Q4 weights fit in ~24 GB
        assert!(est.weight_bytes_q4 < 30 * 1024 * 1024 * 1024);
        // IQ2 weights fit in ~12 GB
        assert!(est.weight_bytes_iq2 < 14 * 1024 * 1024 * 1024);
    }

    #[test]
    fn test_model_estimator_deepseek_v3_mla() {
        let meta = HfRemoteProbe::probe("deepseek-ai/DeepSeek-V3").unwrap();
        assert_eq!(meta.num_layers, 61);
        assert_eq!(meta.hidden_dim, 7168);

        match meta.attention_type {
            AttentionType::MLA { kv_lora_rank, .. } => {
                assert_eq!(kv_lora_rank, 512);
            }
            _ => panic!("expected MLA attention"),
        }

        let est = ModelEstimator::estimate_memory(&meta, 512);
        assert!(est.total_parameters > 600_000_000_000); // 671B
        assert!(est.active_parameters < 45_000_000_000); // ~37B active
    }

    #[test]
    fn test_classify_from_gguf_prefers_expert_feed_forward_length() {
        let mut kv = HashMap::new();
        kv.insert("general.architecture".into(), serde_json::json!("qwen3moe"));
        kv.insert("qwen3moe.block_count".into(), serde_json::json!(48));
        kv.insert("qwen3moe.embedding_length".into(), serde_json::json!(2048));
        kv.insert("qwen3moe.feed_forward_length".into(), serde_json::json!(5472));
        kv.insert("qwen3moe.expert_feed_forward_length".into(), serde_json::json!(768));
        kv.insert("qwen3moe.expert_count".into(), serde_json::json!(128));
        kv.insert("qwen3moe.expert_used_count".into(), serde_json::json!(8));
        kv.insert("qwen3moe.attention.head_count".into(), serde_json::json!(32));
        kv.insert("qwen3moe.attention.head_count_kv".into(), serde_json::json!(4));
        kv.insert("qwen3moe.attention.key_length".into(), serde_json::json!(128));

        let meta = ArchitectureRegistry::classify_from_gguf("qwen3_test".into(), kv, Vec::new())
            .expect("classify qwen3moe");
        assert_eq!(meta.intermediate_dim, 768);
        assert_eq!(meta.head_dim, Some(128));
    }
}
