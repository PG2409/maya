//! Offline Shard Converter and Learned Pinning Profiler.
//!
//! Implements Phase 4 of the MoE Streaming Architecture:
//! - Safetensors to 4096-byte page-aligned contiguous `.tefq` expert shards.
//! - Atomic tmp-write + rename to guarantee crash-resilience.
//! - SHA-256 checksum verification for zero-copy streaming.
//! - Calibration run over prompt corpus producing a static learned pin set.

use crate::import::sha256_digest;
use crate::model::CausalMoEModel;
use crate::sparse::{quantize_q4_k_slice, quantize_iq2_xxs_slice};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

/// Expert shard descriptor in the manifest.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardDescriptor {
    pub layer: usize,
    pub expert: usize,
    pub tensor_name: String,
    pub filename: String,
    pub format: String,
    pub size_bytes: usize,
    pub sha256: String,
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
}

/// Aligns a byte buffer to the nearest 4096-byte page boundary by zero-padding.
pub fn pad_to_4096_page_boundary(data: &mut Vec<u8>) {
    let remainder = data.len() % 4096;
    if remainder != 0 {
        let padding = 4096 - remainder;
        data.resize(data.len() + padding, 0u8);
    }
}

/// Converts a local model directory into 4096-byte page-aligned `.tefq` expert shards.
pub fn convert_model_to_tefq_shards<P: AsRef<Path>, Q: AsRef<Path>>(
    model_dir: P,
    out_dir: Q,
    calibration_prompts: &[&str],
) -> Result<StreamingManifest, String> {
    let model_dir = model_dir.as_ref();
    let out_dir = out_dir.as_ref();
    fs::create_dir_all(out_dir).map_err(|e| format!("Failed to create output directory: {}", e))?;

    println!("Loading source model from {}...", model_dir.display());
    let model = CausalMoEModel::load_from_dir(model_dir)?;

    let num_layers = model.layers.len();
    let num_experts = model.config.num_local_experts;
    let mut shards = Vec::new();

    println!("Converting {} layers ({} experts/layer) into page-aligned TEFQ shards...", num_layers, num_experts);

    for l in 0..num_layers {
        let layer = &model.layers[l];
        for e in 0..num_experts {
            let expert = &layer.moe.experts[e];

            // Shard 0: W1 (Gate/Inter) in Q4_K
            let mut w1_bytes = quantize_q4_k_slice(&expert.w1.weights, expert.w1.rows, expert.w1.cols);
            pad_to_4096_page_boundary(&mut w1_bytes);
            let w1_filename = format!("layer_{}_expert_{}_w1_q4k.tefq", l, e);
            let w1_sha256 = write_atomic_shard(out_dir, &w1_filename, &w1_bytes)?;
            shards.push(ShardDescriptor {
                layer: l,
                expert: e,
                tensor_name: "w1".into(),
                filename: w1_filename,
                format: "Q4_K".into(),
                size_bytes: w1_bytes.len(),
                sha256: w1_sha256,
            });

            // Shard 1: W2 (Down) in Q4_K
            let mut w2_bytes = quantize_q4_k_slice(&expert.w2.weights, expert.w2.rows, expert.w2.cols);
            pad_to_4096_page_boundary(&mut w2_bytes);
            let w2_filename = format!("layer_{}_expert_{}_w2_q4k.tefq", l, e);
            let w2_sha256 = write_atomic_shard(out_dir, &w2_filename, &w2_bytes)?;
            shards.push(ShardDescriptor {
                layer: l,
                expert: e,
                tensor_name: "w2".into(),
                filename: w2_filename,
                format: "Q4_K".into(),
                size_bytes: w2_bytes.len(),
                sha256: w2_sha256,
            });

            // Shard 2: W3 (Up) in IQ2_XXS
            let mut w3_bytes = quantize_iq2_xxs_slice(&expert.w3.weights, expert.w3.rows, expert.w3.cols);
            pad_to_4096_page_boundary(&mut w3_bytes);
            let w3_filename = format!("layer_{}_expert_{}_w3_iq2.tefq", l, e);
            let w3_sha256 = write_atomic_shard(out_dir, &w3_filename, &w3_bytes)?;
            shards.push(ShardDescriptor {
                layer: l,
                expert: e,
                tensor_name: "w3".into(),
                filename: w3_filename,
                format: "IQ2_XXS".into(),
                size_bytes: w3_bytes.len(),
                sha256: w3_sha256,
            });
        }
    }

    // 2. Profile usage over calibration prompts to find learned pin set
    println!("Running calibration profiling over {} prompts...", calibration_prompts.len());
    let learned_pinned_experts = profile_expert_usage(&model, calibration_prompts, 2)?;
    println!("Learned pin set (top-2 hot experts per layer): {:?}", learned_pinned_experts);

    // 3. Write manifest.json
    let manifest = StreamingManifest {
        model_name: model_dir.file_name().and_then(|s| s.to_str()).unwrap_or("tinymoe").into(),
        model_type: model.config.model_type.clone(),
        hidden_size: model.config.hidden_size,
        intermediate_size: model.config.intermediate_size,
        num_layers,
        num_experts,
        top_k: model.config.num_experts_per_tok,
        page_alignment_bytes: 4096,
        shards,
        learned_pinned_experts,
    };

    let manifest_path = out_dir.join("manifest.json");
    let manifest_json = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(&manifest_path, manifest_json).map_err(|e| format!("Failed to write manifest: {}", e))?;
    println!("Successfully converted model to streaming TEFQ format at {}", out_dir.display());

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
        let enc = model.tokenizer.encode(prompt, true).map_err(|e| e.to_string())?;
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
                indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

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
        layer_experts.sort_by(|a, b| b.1.cmp(&a.1));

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

        let out_dir = std::env::temp_dir().join(format!("jev-convert-test-{}", std::process::id()));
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

        // Verify all shards are page aligned to 4096 bytes
        for shard in &manifest.shards {
            assert_eq!(shard.size_bytes % 4096, 0, "Shard {} not page-aligned", shard.filename);
            assert_eq!(shard.sha256.len(), 64);
        }

        let _ = fs::remove_dir_all(&out_dir);
    }
}
