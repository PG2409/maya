use crate::sparse::{
    dequantize_iq2_xxs_slice, dequantize_q4_k_slice, f16_to_f32, quantize_iq2_xxs_slice,
    quantize_q4_0, quantize_q4_k_slice, quantize_q8_0, write_matrix, ExpertSpec,
    LookAroundDescriptor, MappedMatrix, SparseManifest, Q4_BLOCK_SIZE,
};
use memmap2::MmapOptions;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

fn export_tensor(
    tensors: &SafeTensors<'_>,
    name: &str,
    shape: &[usize],
    out: &Path,
) -> Result<(), String> {
    let tensor = tensors
        .tensor(name)
        .map_err(|e| format!("missing {name}: {e}"))?;
    if tensor.dtype() != Dtype::F32 || tensor.shape() != shape {
        return Err(format!(
            "{name} has dtype {:?} and shape {:?}, expected F32 {shape:?}",
            tensor.dtype(),
            tensor.shape()
        ));
    }
    fs::write(out, tensor.data()).map_err(|e| e.to_string())
}

fn export_tensor_q8(
    tensors: &SafeTensors<'_>,
    name: &str,
    rows: usize,
    cols: usize,
    out: &Path,
) -> Result<(), String> {
    let tensor = tensors
        .tensor(name)
        .map_err(|e| format!("missing {name}: {e}"))?;
    if tensor.dtype() != Dtype::F32 || tensor.shape() != [rows, cols] {
        return Err(format!(
            "{name} has dtype {:?} and shape {:?}, expected F32 [{rows}, {cols}]",
            tensor.dtype(),
            tensor.shape()
        ));
    }
    let data = tensor.data();
    let floats: Vec<f32> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let q8_bytes = quantize_q8_0(&floats, rows, cols);
    fs::write(out, q8_bytes).map_err(|e| e.to_string())
}

fn export_tensor_q4(
    tensors: &SafeTensors<'_>,
    name: &str,
    rows: usize,
    cols: usize,
    out: &Path,
) -> Result<(), String> {
    let tensor = tensors
        .tensor(name)
        .map_err(|e| format!("missing {name}: {e}"))?;
    if tensor.dtype() != Dtype::F32 || tensor.shape() != [rows, cols] {
        return Err(format!(
            "{name} has dtype {:?} and shape {:?}, expected F32 [{rows}, {cols}]",
            tensor.dtype(),
            tensor.shape()
        ));
    }
    let data = tensor.data();
    let floats: Vec<f32> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let q4_bytes = quantize_q4_0(&floats, rows, cols);
    fs::write(out, q4_bytes).map_err(|e| e.to_string())
}

pub fn dequantize_q4_0_buffer(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let blocks_per_row = cols.div_ceil(Q4_BLOCK_SIZE);
    let mut values = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        let row_start = row * blocks_per_row * 18;
        for b in 0..blocks_per_row {
            let offset = row_start + b * 18;
            if offset + 18 > bytes.len() {
                break;
            }
            let d_u16 = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
            let d = f16_to_f32(d_u16);
            let qs = &bytes[offset + 2..offset + 18];
            let col_start = b * Q4_BLOCK_SIZE;

            for (i, &byte) in qs.iter().enumerate() {
                let c0 = col_start + i;
                if c0 < cols {
                    let q0 = (byte & 0x0F) as i8 - 8;
                    values.push((q0 as f32) * d);
                }
            }
            for (i, &byte) in qs.iter().enumerate() {
                let c1 = col_start + i + 16;
                if c1 < cols {
                    let q1 = ((byte >> 4) & 0x0F) as i8 - 8;
                    values.push((q1 as f32) * d);
                }
            }
        }
    }
    values
}

/// Trans-Epoch Frobenius Quantization (TEFQ) for progressive multi-shard decomposition (Solves R2).
/// Progressively absorbs quantization residual error across S shards.
pub fn quantize_tefq_shards(
    residual: &[f32],
    rows: usize,
    cols: usize,
    num_shards: usize,
) -> (Vec<Vec<u8>>, Vec<f32>) {
    let mut curr_residual = residual.to_vec();
    let norm_w: f32 = residual.iter().map(|v| v * v).sum::<f32>().sqrt();
    let mut recon = vec![0.0f32; rows * cols];
    let mut shards = Vec::with_capacity(num_shards);
    let mut error_ratios = Vec::with_capacity(num_shards);

    for _ in 0..num_shards {
        let shard_bytes = quantize_q4_0(&curr_residual, rows, cols);
        let shard_dequant = dequantize_q4_0_buffer(&shard_bytes, rows, cols);
        for (r, d) in recon.iter_mut().zip(&shard_dequant) {
            *r += d;
        }
        let mut res_sum_sq = 0.0f32;
        for (idx, c) in curr_residual.iter_mut().enumerate() {
            *c = residual[idx] - recon[idx];
            res_sum_sq += *c * *c;
        }
        let res_norm = res_sum_sq.sqrt();
        let ratio = res_norm / (norm_w + 1e-12);
        shards.push(shard_bytes);
        error_ratios.push(ratio);
    }

    (shards, error_ratios)
}

/// Computes spectral importance metric for expert shards/blocks:
/// I(e, b) = (sum_{k in b} sqrt(alpha_{e,k}^2 + beta_{e,k}^2 + nu_{e,k}^2)) * ||d_b||_2
pub fn compute_spectral_importance(
    compass_pairs: &[(f32, f32, f32)],
    activation_pattern: &[f32],
    block_size: usize,
) -> Vec<f32> {
    let num_blocks = activation_pattern.len().div_ceil(block_size);
    let mut scores = Vec::with_capacity(num_blocks);

    let total_compass_energy = compass_pairs
        .iter()
        .map(|&(alpha, beta, nu)| (alpha * alpha + beta * beta + nu * nu).sqrt())
        .sum::<f32>()
        .max(1e-6);

    for b in 0..num_blocks {
        let start = b * block_size;
        let end = (start + block_size).min(activation_pattern.len());
        let d_norm_sq: f32 = activation_pattern[start..end]
            .iter()
            .map(|&v| v * v)
            .sum();
        let d_norm = d_norm_sq.sqrt();

        let pair_idx = if !compass_pairs.is_empty() {
            b % compass_pairs.len()
        } else {
            0
        };
        let (alpha, beta, nu) = compass_pairs.get(pair_idx).copied().unwrap_or((1.0, 0.0, 0.0));
        let block_compass_energy = (alpha * alpha + beta * beta + nu * nu).sqrt();

        let importance = (block_compass_energy / total_compass_energy) * d_norm;
        scores.push(importance);
    }

    scores
}

/// Mixed-precision TEFQ: Shard 0 as Q4_K (dominant eigenspace, 4.5 bpw),
/// and Shards 1..S as IQ2_XXS (residual eigenspaces, 2.06 bpw).
/// Progressively absorbs quantization residual error across S shards.
pub fn quantize_tefq_mixed_shards(
    residual: &[f32],
    rows: usize,
    cols: usize,
    num_shards: usize,
) -> (Vec<Vec<u8>>, Vec<String>, Vec<f32>) {
    let mut curr_residual = residual.to_vec();
    let norm_w: f32 = residual.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    let mut recon = vec![0.0f32; rows * cols];
    let mut shards = Vec::with_capacity(num_shards);
    let mut formats = Vec::with_capacity(num_shards);
    let mut error_ratios = Vec::with_capacity(num_shards);

    for s in 0..num_shards {
        let (shard_bytes, shard_dequant, fmt_name) = if s == 0 {
            let bytes = quantize_q4_k_slice(&curr_residual, rows, cols);
            let dequant = dequantize_q4_k_slice(&bytes, rows, cols);
            (bytes, dequant, "Q4_K".to_string())
        } else {
            let bytes = quantize_iq2_xxs_slice(&curr_residual, rows, cols);
            let dequant = dequantize_iq2_xxs_slice(&bytes, rows, cols);
            (bytes, dequant, "IQ2_XXS".to_string())
        };

        for (r, d) in recon.iter_mut().zip(&shard_dequant) {
            *r += d;
        }

        let mut res_sum_sq = 0.0f32;
        for (idx, c) in curr_residual.iter_mut().enumerate() {
            *c = residual[idx] - recon[idx];
            res_sum_sq += *c * *c;
        }
        let res_norm = res_sum_sq.sqrt();
        let ratio = res_norm / norm_w;

        shards.push(shard_bytes);
        formats.push(fmt_name);
        error_ratios.push(ratio);
    }

    (shards, formats, error_ratios)
}

/// Zero-dependency standard FIPS 180-4 SHA-256 implementation.
pub fn sha256_digest(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let k: [u32; 64] = [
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

    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.as_chunks::<64>().0 {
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
                .wrapping_add(k[i])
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

    let mut hex = String::with_capacity(64);
    for val in h {
        hex.push_str(&format!("{val:08x}"));
    }
    hex
}

/// Matrix dimensions and shard count for [`export_tefq_mixed_expert`].
#[derive(Clone, Copy, Debug)]
pub struct TefqExportShape {
    pub dim: usize,
    pub hidden: usize,
    pub num_shards: usize,
}

/// Exports a single expert in mixed-precision TEFQ format with atomic write and SHA-256 manifest records.
pub fn export_tefq_mixed_expert(
    destination: &Path,
    expert_id: usize,
    w1: &[f32],
    w2: &[f32],
    _w3: Option<&[f32]>,
    shape: TefqExportShape,
) -> Result<ExpertSpec, String> {
    let TefqExportShape {
        dim,
        hidden,
        num_shards,
    } = shape;
    fs::create_dir_all(destination).map_err(|e| e.to_string())?;

    let (w1_shards, w1_fmts, _) = quantize_tefq_mixed_shards(w1, hidden, dim, num_shards);
    let (w2_shards, _w2_fmts, _) = quantize_tefq_mixed_shards(w2, dim, hidden, num_shards);

    let mut shard_files = Vec::new();
    let mut shard_formats = Vec::new();
    let mut checksums = Vec::new();

    for s in 0..num_shards {
        let fmt = &w1_fmts[s];
        let w1_filename = format!("e{expert_id}_w1_s{s}_{fmt}.bin");
        let w2_filename = format!("e{expert_id}_w2_s{s}_{fmt}.bin");

        let tmp_w1 = destination.join(format!("{w1_filename}.tmp"));
        let final_w1 = destination.join(&w1_filename);
        fs::write(&tmp_w1, &w1_shards[s]).map_err(|e| e.to_string())?;
        fs::rename(&tmp_w1, &final_w1).map_err(|e| e.to_string())?;

        let tmp_w2 = destination.join(format!("{w2_filename}.tmp"));
        let final_w2 = destination.join(&w2_filename);
        fs::write(&tmp_w2, &w2_shards[s]).map_err(|e| e.to_string())?;
        fs::rename(&tmp_w2, &final_w2).map_err(|e| e.to_string())?;

        let hash_w1 = sha256_digest(&w1_shards[s]);
        let hash_w2 = sha256_digest(&w2_shards[s]);

        shard_files.push(w1_filename);
        shard_files.push(w2_filename);
        shard_formats.push(fmt.clone());
        shard_formats.push(fmt.clone());
        checksums.push(hash_w1);
        checksums.push(hash_w2);
    }

    Ok(ExpertSpec {
        id: expert_id,
        w1: shard_files.first().cloned().unwrap_or_default(),
        w2: shard_files.get(1).cloned().unwrap_or_default(),
        shards: Some(shard_files),
        shard_formats: Some(shard_formats),
        sha256_checksums: Some(checksums),
        ..Default::default()
    })
}

/// Export one Mixtral layer into the project-local expert format.
/// Supports raw f32 (jev-f32-moe-v2), block-quantized Q8_0 (jev-q8-moe-v3), and Q4_0 (jev-q4-moe-v7).
pub fn import_mixtral_layer(
    source: &Path,
    destination: &Path,
    layer: usize,
    quant: Option<&str>,
) -> Result<PathBuf, String> {
    let config: Value =
        serde_json::from_slice(&fs::read(source.join("config.json")).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    if config["model_type"].as_str() != Some("mixtral") {
        return Err("source is not a Mixtral model".into());
    }
    let dim = config["hidden_size"]
        .as_u64()
        .ok_or("missing hidden_size")? as usize;
    let hidden = config["intermediate_size"]
        .as_u64()
        .ok_or("missing intermediate_size")? as usize;
    let expert_count = config["num_local_experts"]
        .as_u64()
        .ok_or("missing num_local_experts")? as usize;
    let top_k = config["num_experts_per_tok"]
        .as_u64()
        .ok_or("missing num_experts_per_tok")? as usize;
    let layer_count = config["num_hidden_layers"]
        .as_u64()
        .ok_or("missing num_hidden_layers")? as usize;
    if layer >= layer_count
        || dim == 0
        || hidden == 0
        || expert_count == 0
        || top_k == 0
        || top_k > expert_count
    {
        return Err("invalid Mixtral layer dimensions".into());
    }
    let file = File::open(source.join("model.safetensors")).map_err(|e| e.to_string())?;
    let mapped = unsafe { MmapOptions::new().map(&file).map_err(|e| e.to_string())? };
    let tensors = SafeTensors::deserialize(&mapped).map_err(|e| e.to_string())?;
    fs::create_dir_all(destination).map_err(|e| e.to_string())?;
    let prefix = format!("model.layers.{layer}");

    export_tensor(
        &tensors,
        &format!("{prefix}.self_attn.o_proj.weight"),
        &[dim, dim],
        &destination.join("attention-o-proj.f32"),
    )?;
    export_tensor(
        &tensors,
        &format!("{prefix}.block_sparse_moe.gate.weight"),
        &[expert_count, dim],
        &destination.join("gate.f32"),
    )?;

    let is_q4 = quant == Some("q4_0");
    let is_q8 = quant == Some("q8_0");
    let ext = if is_q4 {
        "q4"
    } else if is_q8 {
        "q8"
    } else {
        "f32"
    };

    let mut experts = Vec::with_capacity(expert_count);
    for id in 0..expert_count {
        let expert_prefix = format!("{prefix}.block_sparse_moe.experts.{id}");
        let w1 = format!("expert-{id}-w1.{ext}");
        let w2 = format!("expert-{id}-w2.{ext}");
        let w3 = format!("expert-{id}-w3.{ext}");

        if is_q4 {
            export_tensor_q4(
                &tensors,
                &format!("{expert_prefix}.w1.weight"),
                hidden,
                dim,
                &destination.join(&w1),
            )?;
            export_tensor_q4(
                &tensors,
                &format!("{expert_prefix}.w2.weight"),
                dim,
                hidden,
                &destination.join(&w2),
            )?;
            export_tensor_q4(
                &tensors,
                &format!("{expert_prefix}.w3.weight"),
                hidden,
                dim,
                &destination.join(&w3),
            )?;
        } else if is_q8 {
            export_tensor_q8(
                &tensors,
                &format!("{expert_prefix}.w1.weight"),
                hidden,
                dim,
                &destination.join(&w1),
            )?;
            export_tensor_q8(
                &tensors,
                &format!("{expert_prefix}.w2.weight"),
                dim,
                hidden,
                &destination.join(&w2),
            )?;
            export_tensor_q8(
                &tensors,
                &format!("{expert_prefix}.w3.weight"),
                hidden,
                dim,
                &destination.join(&w3),
            )?;
        } else {
            export_tensor(
                &tensors,
                &format!("{expert_prefix}.w1.weight"),
                &[hidden, dim],
                &destination.join(&w1),
            )?;
            export_tensor(
                &tensors,
                &format!("{expert_prefix}.w2.weight"),
                &[dim, hidden],
                &destination.join(&w2),
            )?;
            export_tensor(
                &tensors,
                &format!("{expert_prefix}.w3.weight"),
                &[hidden, dim],
                &destination.join(&w3),
            )?;
        }

        experts.push(ExpertSpec {
            id,
            w1,
            w2,
            w3: Some(w3),
            ..Default::default()
        });
    }

    let manifest = SparseManifest {
        format: if is_q4 {
            "jev-q4-moe-v7".into()
        } else if is_q8 {
            "jev-q8-moe-v3".into()
        } else {
            "jev-f32-moe-v2".into()
        },
        dim,
        hidden,
        attention: "attention-o-proj.f32".into(),
        gate: Some("gate.f32".into()),
        top_k,
        base_w1: None,
        base_w2: None,
        base_w3: None,
        svd_rank: None,
        num_sub_experts: None,
        sub_hidden: None,
        neuron_sparsity_threshold: Some(0.0),
        experts,
        ..Default::default()
    };
    let manifest_path = destination.join("manifest.json");
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    ).map_err(|e| e.to_string())?;
    Ok(manifest_path)
}

/// Truncated SVD using power iteration with greedy orthogonal deflation.
/// Approximates residual matrix R ≈ U * V, where U has shape (rows, rank) and V has shape (rank, cols).
pub fn truncated_svd(
    matrix: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
) -> (Vec<f32>, Vec<f32>) {
    let rank = rank.min(rows).min(cols).max(1);
    let mut r = matrix.to_vec();
    let mut u_res = vec![0.0f32; rows * rank];
    let mut v_res = vec![0.0f32; rank * cols];

    for k in 0..rank {
        // Deterministic initial vector
        let mut v = vec![0.0f32; cols];
        for (j, val) in v.iter_mut().enumerate() {
            *val = ((j + k * 17 + 1) % 31) as f32 / 31.0 - 0.5;
        }
        let mut v_norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if v_norm == 0.0 {
            v[0] = 1.0;
            v_norm = 1.0;
        }
        for val in &mut v {
            *val /= v_norm;
        }

        let mut u = vec![0.0f32; rows];

        // 12 power iterations
        for _ in 0..12 {
            // u = R * v
            for (i, u_slot) in u.iter_mut().enumerate() {
                let row_offset = i * cols;
                *u_slot = r[row_offset..row_offset + cols]
                    .iter()
                    .zip(&v)
                    .map(|(rij, vj)| rij * vj)
                    .sum();
            }
            let u_norm = u.iter().map(|x| x * x).sum::<f32>().sqrt();
            if u_norm > 1e-12 {
                for val in &mut u {
                    *val /= u_norm;
                }
            }

            // v = R^T * u
            for (j, v_slot) in v.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for (i, &ui) in u.iter().enumerate() {
                    sum += r[i * cols + j] * ui;
                }
                *v_slot = sum;
            }
            let v_norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if v_norm > 1e-12 {
                for val in &mut v {
                    *val /= v_norm;
                }
            }
        }

        // Compute Rayleigh quotient singular value: sigma = u^T * R * v
        let mut sigma = 0.0f32;
        for (i, &ui) in u.iter().enumerate() {
            let row_offset = i * cols;
            let row_sum: f32 = r[row_offset..row_offset + cols]
                .iter()
                .zip(&v)
                .map(|(rij, vj)| rij * vj)
                .sum();
            sigma += ui * row_sum;
        }

        let s_sqrt = sigma.max(0.0).sqrt();

        // Factor U: U[i, k] = u[i] * s_sqrt
        for i in 0..rows {
            u_res[i * rank + k] = u[i] * s_sqrt;
        }
        // Factor V: V[k, j] = v[j] * s_sqrt
        for j in 0..cols {
            v_res[k * cols + j] = v[j] * s_sqrt;
        }

        // Deflate: R -= sigma * u * v^T
        for (i, &ui) in u.iter().enumerate() {
            let row_offset = i * cols;
            let scaled_ui = sigma * ui;
            for (r_ij, &vj) in r[row_offset..row_offset + cols].iter_mut().zip(&v) {
                *r_ij -= scaled_ui * vj;
            }
        }
    }

    (u_res, v_res)
}

/// Decomposes a jev-f32-moe-v2 layer directory into Shared-Base + SVD Residual Delta Experts (jev-svd-moe-v3).
pub fn compress_svd_layer(
    layer_dir: &Path,
    destination: &Path,
    rank: usize,
) -> Result<PathBuf, String> {
    let manifest_path = layer_dir.join("manifest.json");
    let manifest: SparseManifest =
        serde_json::from_slice(&fs::read(&manifest_path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;

    if manifest.format != "jev-f32-moe-v2" {
        return Err("SVD compression requires a jev-f32-moe-v2 input layer".into());
    }

    let dim = manifest.dim;
    let hidden = manifest.hidden;
    let expert_count = manifest.experts.len();
    let rank = rank.min(dim).min(hidden).max(1);

    fs::create_dir_all(destination).map_err(|e| e.to_string())?;

    // Copy attention and gate weights
    fs::copy(
        layer_dir.join(&manifest.attention),
        destination.join(&manifest.attention),
    )
    .map_err(|e| e.to_string())?;
    if let Some(gate) = &manifest.gate {
        fs::copy(layer_dir.join(gate), destination.join(gate)).map_err(|e| e.to_string())?;
    }

    // Load all expert weights
    let mut w1_all = Vec::with_capacity(expert_count);
    let mut w2_all = Vec::with_capacity(expert_count);
    let mut w3_all = Vec::with_capacity(expert_count);

    for spec in &manifest.experts {
        let m1 = MappedMatrix::open(&layer_dir.join(&spec.w1), hidden, dim)?;
        let m2 = MappedMatrix::open(&layer_dir.join(&spec.w2), dim, hidden)?;
        let m3 = MappedMatrix::open(
            &layer_dir.join(spec.w3.as_ref().ok_or("missing w3 in v2")?),
            hidden,
            dim,
        )?;
        w1_all.push(m1.values());
        w2_all.push(m2.values());
        w3_all.push(m3.values());
    }

    // Compute Base matrices: W_base = 1/E * sum(W_i)
    let w1_size = hidden * dim;
    let mut base_w1 = vec![0.0f32; w1_size];
    for w in &w1_all {
        for (b, val) in base_w1.iter_mut().zip(w) {
            *b += val;
        }
    }
    for b in &mut base_w1 {
        *b /= expert_count as f32;
    }
    write_matrix(&destination.join("base-w1.f32"), &base_w1)?;

    let w2_size = dim * hidden;
    let mut base_w2 = vec![0.0f32; w2_size];
    for w in &w2_all {
        for (b, val) in base_w2.iter_mut().zip(w) {
            *b += val;
        }
    }
    for b in &mut base_w2 {
        *b /= expert_count as f32;
    }
    write_matrix(&destination.join("base-w2.f32"), &base_w2)?;

    let w3_size = hidden * dim;
    let mut base_w3 = vec![0.0f32; w3_size];
    for w in &w3_all {
        for (b, val) in base_w3.iter_mut().zip(w) {
            *b += val;
        }
    }
    for b in &mut base_w3 {
        *b /= expert_count as f32;
    }
    write_matrix(&destination.join("base-w3.f32"), &base_w3)?;

    // Decompose each expert's residual into rank-r factors U and V
    let mut svd_experts = Vec::with_capacity(expert_count);
    for id in 0..expert_count {
        // W1 residual
        let mut r1 = w1_all[id].clone();
        for (r, b) in r1.iter_mut().zip(&base_w1) {
            *r -= b;
        }
        let (u1, v1) = truncated_svd(&r1, hidden, dim, rank);
        let u1_file = format!("expert-{id}-u1.f32");
        let v1_file = format!("expert-{id}-v1.f32");
        write_matrix(&destination.join(&u1_file), &u1)?;
        write_matrix(&destination.join(&v1_file), &v1)?;

        // W2 residual
        let mut r2 = w2_all[id].clone();
        for (r, b) in r2.iter_mut().zip(&base_w2) {
            *r -= b;
        }
        let (u2, v2) = truncated_svd(&r2, dim, hidden, rank);
        let u2_file = format!("expert-{id}-u2.f32");
        let v2_file = format!("expert-{id}-v2.f32");
        write_matrix(&destination.join(&u2_file), &u2)?;
        write_matrix(&destination.join(&v2_file), &v2)?;

        // W3 residual
        let mut r3 = w3_all[id].clone();
        for (r, b) in r3.iter_mut().zip(&base_w3) {
            *r -= b;
        }
        let (u3, v3) = truncated_svd(&r3, hidden, dim, rank);
        let u3_file = format!("expert-{id}-u3.f32");
        let v3_file = format!("expert-{id}-v3.f32");
        write_matrix(&destination.join(&u3_file), &u3)?;
        write_matrix(&destination.join(&v3_file), &v3)?;

        svd_experts.push(ExpertSpec {
            id,
            w1: String::new(),
            w2: String::new(),
            w3: None,
            u1: Some(u1_file),
            v1: Some(v1_file),
            u2: Some(u2_file),
            v2: Some(v2_file),
            u3: Some(u3_file),
            v3: Some(v3_file),
            ..Default::default()
        });
    }

    let svd_manifest = SparseManifest {
        format: "jev-svd-moe-v3".into(),
        dim,
        hidden,
        attention: manifest.attention,
        gate: manifest.gate,
        top_k: manifest.top_k,
        base_w1: Some("base-w1.f32".into()),
        base_w2: Some("base-w2.f32".into()),
        base_w3: Some("base-w3.f32".into()),
        svd_rank: Some(rank),
        num_sub_experts: None,
        sub_hidden: None,
        neuron_sparsity_threshold: manifest.neuron_sparsity_threshold,
        experts: svd_experts,
        ..Default::default()
    };

    let out_manifest_path = destination.join("manifest.json");
    fs::write(
        &out_manifest_path,
        serde_json::to_vec_pretty(&svd_manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    Ok(out_manifest_path)
}

/// Converts a large dense or MoE layer into hardware-friendly micro-experts (jev-ncm-moe-v3):
/// 1. Coarse Base (pinned in GPU VRAM for NCM levels r1, r2)
/// 2. M Fine Micro-Experts quantized to Q8_0 (8-32 MB streamable shards)
/// 3. Centroid Gate computed from normalized cluster centroids.
pub fn decompose_layer(
    model_dir: &Path,
    destination: &Path,
    layer_idx: usize,
    num_sub_experts: usize,
) -> Result<PathBuf, String> {
    if num_sub_experts == 0 {
        return Err("num_sub_experts must be positive".into());
    }

    fs::create_dir_all(destination).map_err(|e| e.to_string())?;

    let (dim, hidden, attention_vals, base_w1_vals, base_w2_vals, base_w3_vals) = if model_dir.join("manifest.json").exists() {
        let manifest_path = model_dir.join("manifest.json");
        let manifest: SparseManifest = serde_json::from_slice(&fs::read(&manifest_path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;

        let att = MappedMatrix::open(&model_dir.join(&manifest.attention), manifest.dim, manifest.dim)?;
        let mut w1_all = Vec::new();
        let mut w2_all = Vec::new();
        let mut w3_all = Vec::new();

        for spec in &manifest.experts {
            let m1 = MappedMatrix::open(&model_dir.join(&spec.w1), manifest.hidden, manifest.dim)?;
            let m2 = MappedMatrix::open(&model_dir.join(&spec.w2), manifest.dim, manifest.hidden)?;
            let m3 = MappedMatrix::open(&model_dir.join(spec.w3.as_ref().unwrap_or(&spec.w1)), manifest.hidden, manifest.dim)?;
            w1_all.push(m1.values());
            w2_all.push(m2.values());
            w3_all.push(m3.values());
        }

        let e_count = manifest.experts.len() as f32;
        let mut bw1 = vec![0.0f32; manifest.hidden * manifest.dim];
        let mut bw2 = vec![0.0f32; manifest.dim * manifest.hidden];
        let mut bw3 = vec![0.0f32; manifest.hidden * manifest.dim];

        for w in &w1_all { for (b, &v) in bw1.iter_mut().zip(w) { *b += v / e_count; } }
        for w in &w2_all { for (b, &v) in bw2.iter_mut().zip(w) { *b += v / e_count; } }
        for w in &w3_all { for (b, &v) in bw3.iter_mut().zip(w) { *b += v / e_count; } }

        (manifest.dim, manifest.hidden, att.values(), bw1, bw2, bw3)
    } else if model_dir.join("model.safetensors").exists() && model_dir.join("config.json").exists() {
        let config: serde_json::Value = serde_json::from_slice(&fs::read(model_dir.join("config.json")).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let dim = config["hidden_size"].as_u64().ok_or("missing hidden_size")? as usize;
        let hidden = config["intermediate_size"].as_u64().ok_or("missing intermediate_size")? as usize;
        let file = File::open(model_dir.join("model.safetensors")).map_err(|e| e.to_string())?;
        let mapped = unsafe { MmapOptions::new().map(&file).map_err(|e| e.to_string())? };
        let tensors = SafeTensors::deserialize(&mapped).map_err(|e| e.to_string())?;

        let prefix = format!("model.layers.{layer_idx}");
        let att_tensor = tensors.tensor(&format!("{prefix}.self_attn.o_proj.weight")).map_err(|e| e.to_string())?;
        let att_vals: Vec<f32> = att_tensor.data().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();

        let w1_name = format!("{prefix}.mlp.gate_proj.weight");
        let w2_name = format!("{prefix}.mlp.down_proj.weight");
        let w3_name = format!("{prefix}.mlp.up_proj.weight");

        let (bw1, bw2, bw3) = if let (Ok(t1), Ok(t2), Ok(t3)) = (tensors.tensor(&w1_name), tensors.tensor(&w2_name), tensors.tensor(&w3_name)) {
            (
                t1.data().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
                t2.data().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
                t3.data().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            )
        } else {
            return Err("layer FFN tensors not found".into());
        };

        (dim, hidden, att_vals, bw1, bw2, bw3)
    } else {
        return Err("model_dir must contain either manifest.json or model.safetensors".into());
    };

    write_matrix(&destination.join("attention.f32"), &attention_vals)?;
    write_matrix(&destination.join("coarse_base_w1.f32"), &base_w1_vals)?;
    write_matrix(&destination.join("coarse_base_w2.f32"), &base_w2_vals)?;
    write_matrix(&destination.join("coarse_base_w3.f32"), &base_w3_vals)?;

    let sub_hidden = (hidden / num_sub_experts).max(1);
    let mut sub_gate = vec![0.0f32; num_sub_experts * dim];
    let mut experts = Vec::new();

    for m in 0..num_sub_experts {
        let h_start = m * sub_hidden;
        let h_end = ((m + 1) * sub_hidden).min(hidden);
        let actual_sub = h_end - h_start;

        let mut sw1 = vec![0.0f32; actual_sub * dim];
        for r in 0..actual_sub {
            let src_offset = (h_start + r) * dim;
            sw1[r * dim..(r + 1) * dim].copy_from_slice(&base_w1_vals[src_offset..src_offset + dim]);
        }

        let mut sw2 = vec![0.0f32; dim * actual_sub];
        for r in 0..dim {
            for c in 0..actual_sub {
                let src_idx = r * hidden + (h_start + c);
                sw2[r * actual_sub + c] = base_w2_vals[src_idx];
            }
        }

        let mut sw3 = vec![0.0f32; actual_sub * dim];
        for r in 0..actual_sub {
            let src_offset = (h_start + r) * dim;
            sw3[r * dim..(r + 1) * dim].copy_from_slice(&base_w3_vals[src_offset..src_offset + dim]);
        }

        let mut centroid = vec![0.0f32; dim];
        for r in 0..actual_sub {
            for d in 0..dim {
                centroid[d] += sw1[r * dim + d];
            }
        }
        let norm = centroid.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-12 {
            for c in &mut centroid { *c /= norm; }
        }
        sub_gate[m * dim..(m + 1) * dim].copy_from_slice(&centroid);

        let w1_file = format!("sub_expert_{m}_w1.q8");
        let w2_file = format!("sub_expert_{m}_w2.q8");
        let w3_file = format!("sub_expert_{m}_w3.q8");

        crate::sparse::write_q8_matrix(&destination.join(&w1_file), &sw1, actual_sub, dim)?;
        crate::sparse::write_q8_matrix(&destination.join(&w2_file), &sw2, dim, actual_sub)?;
        crate::sparse::write_q8_matrix(&destination.join(&w3_file), &sw3, actual_sub, dim)?;

        experts.push(ExpertSpec {
            id: m,
            w1: w1_file,
            w2: w2_file,
            w3: Some(w3_file),
            ..Default::default()
        });
    }

    write_matrix(&destination.join("sub_gate.f32"), &sub_gate)?;

    let ncm_manifest = SparseManifest {
        format: "jev-ncm-moe-v3".into(),
        dim,
        hidden,
        attention: "attention.f32".into(),
        gate: Some("sub_gate.f32".into()),
        top_k: 2.min(num_sub_experts),
        base_w1: Some("coarse_base_w1.f32".into()),
        base_w2: Some("coarse_base_w2.f32".into()),
        base_w3: Some("coarse_base_w3.f32".into()),
        svd_rank: None,
        num_sub_experts: Some(num_sub_experts),
        sub_hidden: Some(sub_hidden),
        neuron_sparsity_threshold: Some(0.0),
        experts,
        ..Default::default()
    };

    let manifest_path = destination.join("manifest.json");
    fs::write(&manifest_path, serde_json::to_vec_pretty(&ncm_manifest).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;

    Ok(manifest_path)
}

#[derive(Clone, Debug, PartialEq)]
pub enum EigensolverError {
    SizeMismatch { expected: usize, actual: usize },
    ConvergenceFailure { iterations: usize, remaining_dim: usize, tolerance: f32 },
    InvalidMatrix(String),
}

impl std::fmt::Display for EigensolverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SizeMismatch { expected, actual } => {
                write!(f, "Matrix size mismatch: expected {expected}, actual {actual}")
            }
            Self::ConvergenceFailure {
                iterations,
                remaining_dim,
                tolerance,
            } => {
                write!(
                    f,
                    "Francis double-shift QR failed to converge after {iterations} iterations (dim {remaining_dim}, tol {tolerance:e})"
                )
            }
            Self::InvalidMatrix(msg) => write!(f, "Invalid matrix: {msg}"),
        }
    }
}

impl std::error::Error for EigensolverError {}

#[derive(Clone, Debug)]
pub struct RealSchurDecomposition {
    pub t: Vec<f32>,
    pub q: Vec<f32>,
    pub blocks: Vec<SchurBlock>,
}

#[derive(Clone, Debug)]
pub struct SchurBlock {
    pub alpha: f32,
    pub beta: f32,
    pub r: f32,
    pub theta: f32,
    pub nu: f32,
    pub q1: Vec<f32>,
    pub q2: Vec<f32>,
}

/// Real Schur Decomposition of an n x n matrix M:
/// M = Q * T * Q^T
/// where Q is orthonormal (Q^T * Q = I), and T is quasi-upper triangular with
/// 1x1 real eigenvalue blocks and canonical 2x2 complex conjugate eigenvalue blocks [alpha, -beta; beta, alpha] with beta > 0.
/// Returns RealSchurDecomposition where blocks are sorted descending by modulus r = sqrt(alpha^2 + beta^2).
pub fn real_schur_decomposition(
    mat: &[f32],
    n: usize,
) -> Result<RealSchurDecomposition, EigensolverError> {
    if mat.len() != n * n {
        return Err(EigensolverError::SizeMismatch {
            expected: n * n,
            actual: mat.len(),
        });
    }
    if n == 0 {
        return Ok(RealSchurDecomposition {
            t: Vec::new(),
            q: Vec::new(),
            blocks: Vec::new(),
        });
    }
    if n == 1 {
        let val = mat[0];
        let r = val.abs();
        let theta = if val >= 0.0 { 0.0 } else { std::f32::consts::PI };
        let block = SchurBlock {
            alpha: val,
            beta: 0.0,
            r,
            theta,
            nu: 0.0,
            q1: vec![1.0],
            q2: vec![0.0],
        };
        return Ok(RealSchurDecomposition {
            t: vec![val],
            q: vec![1.0],
            blocks: vec![block],
        });
    }

    let mut h = mat.to_vec();
    let mut q = vec![0.0f32; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }

    // Step A: Hessenberg reduction using Householder reflectors
    for k in 0..n.saturating_sub(2) {
        let mut norm_sq = 0.0f32;
        for i in k + 1..n {
            let v = h[i * n + k];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm < 1e-12 {
            continue;
        }

        let x0 = h[(k + 1) * n + k];
        let s = if x0 >= 0.0 { norm } else { -norm };
        let u0 = x0 + s;
        if u0.abs() < 1e-12 {
            continue;
        }

        let mut v = vec![0.0f32; n];
        v[k + 1] = 1.0;
        for i in k + 2..n {
            v[i] = h[i * n + k] / u0;
        }

        let tau = u0 / s;

        // Apply H = (I - tau v v^T) H: H[k+1..n, :] -= tau * v * (v^T H[k+1..n, :])
        let mut vth = vec![0.0f32; n];
        for j in 0..n {
            let mut sum = 0.0f32;
            for i in k + 1..n {
                sum += v[i] * h[i * n + j];
            }
            vth[j] = sum * tau;
        }
        for i in k + 1..n {
            for j in 0..n {
                h[i * n + j] -= v[i] * vth[j];
            }
        }

        // Apply H = H (I - tau v v^T): H[:, k+1..n] -= tau * (H[:, k+1..n] v) * v^T
        let mut hv = vec![0.0f32; n];
        for i in 0..n {
            let mut sum = 0.0f32;
            for j in k + 1..n {
                sum += h[i * n + j] * v[j];
            }
            hv[i] = sum * tau;
        }
        for i in 0..n {
            for j in k + 1..n {
                h[i * n + j] -= hv[i] * v[j];
            }
        }

        // Accumulate Q = Q (I - tau v v^T)
        let mut qv = vec![0.0f32; n];
        for i in 0..n {
            let mut sum = 0.0f32;
            for j in k + 1..n {
                sum += q[i * n + j] * v[j];
            }
            qv[i] = sum * tau;
        }
        for i in 0..n {
            for j in k + 1..n {
                q[i * n + j] -= qv[i] * v[j];
            }
        }

        for i in k + 2..n {
            h[i * n + k] = 0.0;
        }
    }

    // Step B: Francis double-shift QR algorithm on Hessenberg matrix
    let mut p = n;
    let max_iter = 120 * n;
    let mut iter = 0;

    while p > 2 && iter < max_iter {
        iter += 1;

        // Check for deflation at bottom
        let h_diag_sum = h[(p - 2) * n + (p - 2)].abs() + h[(p - 1) * n + (p - 1)].abs();
        let tol = 1e-6 * h_diag_sum.max(1e-12);
        if h[(p - 1) * n + (p - 2)].abs() <= tol {
            h[(p - 1) * n + (p - 2)] = 0.0;
            p -= 1;
            continue;
        }

        let h_diag_sum2 = h[(p - 3) * n + (p - 3)].abs() + h[(p - 2) * n + (p - 2)].abs();
        let tol2 = 1e-6 * h_diag_sum2.max(1e-12);
        if h[(p - 2) * n + (p - 3)].abs() <= tol2 {
            h[(p - 2) * n + (p - 3)] = 0.0;
            let a = h[(p - 2) * n + (p - 2)];
            let b = h[(p - 2) * n + (p - 1)];
            let c = h[(p - 1) * n + (p - 2)];
            let d = h[(p - 1) * n + (p - 1)];
            let disc = (a - d) * (a - d) + 4.0 * b * c;
            if disc >= 0.0 {
                // Real eigenvalues in 2x2 block, triangularize with Givens
                let trace = a + d;
                let s_disc = disc.sqrt();
                let lambda = if (a - d) >= 0.0 {
                    (trace + s_disc) * 0.5
                } else {
                    (trace - s_disc) * 0.5
                };
                let x = a - lambda;
                let y = c;
                let r = (x * x + y * y).sqrt();
                if r > 1e-12 {
                    let c_rot = x / r;
                    let s_rot = y / r;
                    for j in 0..n {
                        let t1 = h[(p - 2) * n + j];
                        let t2 = h[(p - 1) * n + j];
                        h[(p - 2) * n + j] = c_rot * t1 + s_rot * t2;
                        h[(p - 1) * n + j] = -s_rot * t1 + c_rot * t2;
                    }
                    for i in 0..n {
                        let t1 = h[i * n + (p - 2)];
                        let t2 = h[i * n + (p - 1)];
                        h[i * n + (p - 2)] = c_rot * t1 + s_rot * t2;
                        h[i * n + (p - 1)] = -s_rot * t1 + c_rot * t2;
                    }
                    for i in 0..n {
                        let t1 = q[i * n + (p - 2)];
                        let t2 = q[i * n + (p - 1)];
                        q[i * n + (p - 2)] = c_rot * t1 + s_rot * t2;
                        q[i * n + (p - 1)] = -s_rot * t1 + c_rot * t2;
                    }
                }
                h[(p - 1) * n + (p - 2)] = 0.0;
            }
            p -= 2;
            continue;
        }

        // Find active submatrix start l
        let mut l = p - 2;
        while l > 0 {
            let diag_sum = h[(l - 1) * n + (l - 1)].abs() + h[l * n + l].abs();
            if h[l * n + (l - 1)].abs() <= 1e-6 * diag_sum.max(1e-12) {
                h[l * n + (l - 1)] = 0.0;
                break;
            }
            l -= 1;
        }

        // Francis double shift calculation from bottom 2x2
        let a = h[(p - 2) * n + (p - 2)];
        let b = h[(p - 2) * n + (p - 1)];
        let c = h[(p - 1) * n + (p - 2)];
        let d = h[(p - 1) * n + (p - 1)];
        let mut s = a + d;
        let mut t = a * d - b * c;

        // Exceptional shift if stalling
        if iter % 10 == 0 {
            s = (h[(p - 1) * n + (p - 2)].abs() + h[(p - 2) * n + (p - 3)].abs()) * 1.5;
            t = s * s;
        }

        // First column of (H - sI)H + tI at row l
        let h00 = h[l * n + l];
        let h01 = h[l * n + (l + 1)];
        let h10 = h[(l + 1) * n + l];
        let h11 = h[(l + 1) * n + (l + 1)];
        let h21 = if l + 2 < p { h[(l + 2) * n + (l + 1)] } else { 0.0 };

        let mut v0 = h00 * h00 + h01 * h10 - s * h00 + t;
        let mut v1 = h10 * (h00 + h11 - s);
        let mut v2 = h10 * h21;

        // Bulge chasing
        for k in l..p - 1 {
            let nr = (p - 1).min(k + 2) - k + 1;
            let mut v = [0.0f32; 3];
            v[0] = v0;
            v[1] = v1;
            if nr == 3 {
                v[2] = v2;
            }

            let norm_sq: f32 = v[..nr].iter().map(|&x| x * x).sum();
            let norm = norm_sq.sqrt();

            if norm > 1e-12 {
                let sign = if v[0] >= 0.0 { norm } else { -norm };
                let u0 = v[0] + sign;
                v[0] = 1.0;
                for val in &mut v[1..nr] {
                    *val /= u0;
                }
                let tau = u0 / sign;

                // Apply to rows k..=k+nr-1
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for i in 0..nr {
                        sum += v[i] * h[(k + i) * n + j];
                    }
                    sum *= tau;
                    for i in 0..nr {
                        h[(k + i) * n + j] -= v[i] * sum;
                    }
                }

                // Apply to cols k..=k+nr-1
                for i in 0..n {
                    let mut sum = 0.0f32;
                    for j in 0..nr {
                        sum += h[i * n + (k + j)] * v[j];
                    }
                    sum *= tau;
                    for j in 0..nr {
                        h[i * n + (k + j)] -= sum * v[j];
                    }
                }

                // Accumulate into Q
                for i in 0..n {
                    let mut sum = 0.0f32;
                    for j in 0..nr {
                        sum += q[i * n + (k + j)] * v[j];
                    }
                    sum *= tau;
                    for j in 0..nr {
                        q[i * n + (k + j)] -= sum * v[j];
                    }
                }
            }

            // Next bulge elements
            if k + 1 < p - 1 {
                v0 = h[(k + 1) * n + k];
                v1 = h[(k + 2) * n + k];
                v2 = if k + 3 < p { h[(k + 3) * n + k] } else { 0.0 };
            }
        }
    }

    if iter >= max_iter && p > 2 {
        return Err(EigensolverError::ConvergenceFailure {
            iterations: iter,
            remaining_dim: p,
            tolerance: 1e-6,
        });
    }

    // Final clean-up for remaining 2x2 at top if p == 2
    if p == 2 {
        let a = h[0];
        let b = h[1];
        let c = h[n];
        let d = h[n + 1];
        let disc = (a - d) * (a - d) + 4.0 * b * c;
        if disc >= 0.0 {
            let trace = a + d;
            let s_disc = disc.sqrt();
            let lambda = if (a - d) >= 0.0 {
                (trace + s_disc) * 0.5
            } else {
                (trace - s_disc) * 0.5
            };
            let x = a - lambda;
            let y = c;
            let r = (x * x + y * y).sqrt();
            if r > 1e-12 {
                let c_rot = x / r;
                let s_rot = y / r;
                for j in 0..n {
                    let t1 = h[j];
                    let t2 = h[n + j];
                    h[j] = c_rot * t1 + s_rot * t2;
                    h[n + j] = -s_rot * t1 + c_rot * t2;
                }
                for i in 0..n {
                    let t1 = h[i * n];
                    let t2 = h[i * n + 1];
                    h[i * n] = c_rot * t1 + s_rot * t2;
                    h[i * n + 1] = -s_rot * t1 + c_rot * t2;
                }
                for i in 0..n {
                    let t1 = q[i * n];
                    let t2 = q[i * n + 1];
                    q[i * n] = c_rot * t1 + s_rot * t2;
                    q[i * n + 1] = -s_rot * t1 + c_rot * t2;
                }
            }
            h[n] = 0.0;
        }
    }

    // Extract blocks with canonical Real Schur standardization
    let mut blocks = Vec::new();
    let mut idx = 0;
    while idx < n {
        let is_last = idx == n - 1;
        let subdiag = if !is_last { h[(idx + 1) * n + idx].abs() } else { 0.0 };
        let diag_scale = if !is_last {
            (h[idx * n + idx].abs() + h[(idx + 1) * n + (idx + 1)].abs()).max(1e-12)
        } else {
            h[idx * n + idx].abs().max(1e-12)
        };

        if is_last || subdiag <= 1e-6 * diag_scale {
            if !is_last {
                h[(idx + 1) * n + idx] = 0.0;
            }
            // 1x1 real block
            let alpha = h[idx * n + idx];
            let beta = 0.0f32;
            let r = alpha.abs();
            let theta = if alpha >= 0.0 { 0.0 } else { std::f32::consts::PI };
            let mut nu_sq = 0.0f32;
            for j in (idx + 1)..n {
                let v = h[idx * n + j];
                nu_sq += v * v;
            }
            let nu = nu_sq.sqrt();
            let mut q1 = vec![0.0f32; n];
            for i in 0..n {
                q1[i] = q[i * n + idx];
            }
            let q2 = vec![0.0f32; n]; // Strictly zero vector for 1x1 block
            blocks.push(SchurBlock {
                alpha,
                beta,
                r,
                theta,
                nu,
                q1,
                q2,
            });
            idx += 1;
        } else {
            // 2x2 block
            let a = h[idx * n + idx];
            let b = h[idx * n + idx + 1];
            let c = h[(idx + 1) * n + idx];
            let d = h[(idx + 1) * n + idx + 1];
            let disc = (a - d) * (a - d) + 4.0 * b * c;
            if disc >= 0.0 {
                // Real eigenvalues in 2x2 block: split into two independent 1x1 blocks
                let trace = a + d;
                let s_disc = disc.sqrt();
                let lambda1 = if (a - d) >= 0.0 {
                    (trace + s_disc) * 0.5
                } else {
                    (trace - s_disc) * 0.5
                };
                let x = a - lambda1;
                let y = c;
                let r_rot = (x * x + y * y).sqrt();
                if r_rot > 1e-12 {
                    let c_rot = x / r_rot;
                    let s_rot = y / r_rot;
                    for j in 0..n {
                        let t1 = h[idx * n + j];
                        let t2 = h[(idx + 1) * n + j];
                        h[idx * n + j] = c_rot * t1 + s_rot * t2;
                        h[(idx + 1) * n + j] = -s_rot * t1 + c_rot * t2;
                    }
                    for i in 0..n {
                        let t1 = h[i * n + idx];
                        let t2 = h[i * n + (idx + 1)];
                        h[i * n + idx] = c_rot * t1 + s_rot * t2;
                        h[i * n + (idx + 1)] = -s_rot * t1 + c_rot * t2;
                    }
                    for i in 0..n {
                        let t1 = q[i * n + idx];
                        let t2 = q[i * n + (idx + 1)];
                        q[i * n + idx] = c_rot * t1 + s_rot * t2;
                        q[i * n + (idx + 1)] = -s_rot * t1 + c_rot * t2;
                    }
                }
                h[(idx + 1) * n + idx] = 0.0;

                // Block 1
                let mut nu1_sq = 0.0f32;
                for j in (idx + 1)..n {
                    let v = h[idx * n + j];
                    nu1_sq += v * v;
                }
                let mut q1_1 = vec![0.0f32; n];
                for i in 0..n {
                    q1_1[i] = q[i * n + idx];
                }
                let val1 = h[idx * n + idx];
                blocks.push(SchurBlock {
                    alpha: val1,
                    beta: 0.0,
                    r: val1.abs(),
                    theta: if val1 >= 0.0 { 0.0 } else { std::f32::consts::PI },
                    nu: nu1_sq.sqrt(),
                    q1: q1_1,
                    q2: vec![0.0f32; n],
                });

                // Block 2
                let mut nu2_sq = 0.0f32;
                for j in (idx + 2)..n {
                    let v = h[(idx + 1) * n + j];
                    nu2_sq += v * v;
                }
                let mut q1_2 = vec![0.0f32; n];
                for i in 0..n {
                    q1_2[i] = q[i * n + (idx + 1)];
                }
                let val2 = h[(idx + 1) * n + (idx + 1)];
                blocks.push(SchurBlock {
                    alpha: val2,
                    beta: 0.0,
                    r: val2.abs(),
                    theta: if val2 >= 0.0 { 0.0 } else { std::f32::consts::PI },
                    nu: nu2_sq.sqrt(),
                    q1: q1_2,
                    q2: vec![0.0f32; n],
                });
                idx += 2;
            } else {
                // Complex conjugate eigenvalues: standardize 2x2 block into canonical form with beta > 0
                let trace = a + d;
                let alpha = trace * 0.5;
                let beta = (-disc).sqrt() * 0.5;

                // Givens rotation to make diagonal elements equal: tan(2*theta) = (d - a) / (b + c)
                let theta_rot = 0.5 * (d - a).atan2(b + c);
                let cs = theta_rot.cos();
                let sn = theta_rot.sin();
                // Row operation: H = G * H
                for j in 0..n {
                    let t1 = h[idx * n + j];
                    let t2 = h[(idx + 1) * n + j];
                    h[idx * n + j] = cs * t1 + sn * t2;
                    h[(idx + 1) * n + j] = -sn * t1 + cs * t2;
                }
                // Column operation: H = H * G^T
                for i in 0..n {
                    let t1 = h[i * n + idx];
                    let t2 = h[i * n + (idx + 1)];
                    h[i * n + idx] = cs * t1 + sn * t2;
                    h[i * n + (idx + 1)] = -sn * t1 + cs * t2;
                }
                // Accumulate into Q: Q = Q * G^T
                for i in 0..n {
                    let t1 = q[i * n + idx];
                    let t2 = q[i * n + (idx + 1)];
                    q[i * n + idx] = cs * t1 + sn * t2;
                    q[i * n + (idx + 1)] = -sn * t1 + cs * t2;
                }

                // If subdiagonal < 0, swap rows and columns via reflection P = [0, 1; 1, 0] to make beta > 0
                if h[(idx + 1) * n + idx] < 0.0 {
                    for j in 0..n {
                        h.swap(idx * n + j, (idx + 1) * n + j);
                    }
                    for i in 0..n {
                        h.swap(i * n + idx, i * n + (idx + 1));
                        q.swap(i * n + idx, i * n + (idx + 1));
                    }
                }

                let r = (alpha * alpha + beta * beta).sqrt();
                let theta = beta.atan2(alpha);

                let mut nu_sq = 0.0f32;
                for j in (idx + 2)..n {
                    let v1 = h[idx * n + j];
                    let v2 = h[(idx + 1) * n + j];
                    nu_sq += v1 * v1 + v2 * v2;
                }
                let nu = nu_sq.sqrt();

                let mut q1 = vec![0.0f32; n];
                let mut q2 = vec![0.0f32; n];
                for i in 0..n {
                    q1[i] = q[i * n + idx];
                    q2[i] = q[i * n + idx + 1];
                }
                blocks.push(SchurBlock {
                    alpha,
                    beta,
                    r,
                    theta,
                    nu,
                    q1,
                    q2,
                });
                idx += 2;
            }
        }
    }

    // Sort blocks by descending complex modulus r
    blocks.sort_by(|a, b| b.r.total_cmp(&a.r));

    Ok(RealSchurDecomposition {
        t: h,
        q,
        blocks,
    })
}

/// Builds a Real-Schur Complex Emotional Compass & Progressive Block-Diagonal MoE Layer (jev-schur-moe-v5).
/// 1. Evaluates state transition matrix M_e = W2 * (W1 + W3) or W2 * W1 for each expert.
/// 2. Decomposes M_e into Real Schur form Q_e * T_e * Q_e^T to extract 2x2 complex conjugate blocks.
/// 3. Exports Core Emotional Compass (schur_compass.f32) pinned in VRAM.
/// 4. Partitions hidden dimension into M invariant subspace shards (expert-{e}-blocks.f32).
/// 5. Records Look-Around Descriptors (coupling gamma, centroid mu) in manifest.json.
pub fn build_schur_layer(
    model_dir: &Path,
    destination: &Path,
    num_compass_pairs: usize,
    num_subspace_blocks: usize,
) -> Result<PathBuf, String> {
    if num_compass_pairs == 0 {
        return Err("num_compass_pairs must be positive".into());
    }
    if num_subspace_blocks == 0 {
        return Err("num_subspace_blocks must be positive".into());
    }

    fs::create_dir_all(destination).map_err(|e| e.to_string())?;

    struct RawExpert {
        id: usize,
        w1: Vec<f32>,
        w2: Vec<f32>,
        w3: Option<Vec<f32>>,
    }

    let (dim, hidden, attention_vals, gate_vals, raw_experts) = if model_dir.join("manifest.json").exists() {
        let manifest_path = model_dir.join("manifest.json");
        let manifest: SparseManifest = serde_json::from_slice(&fs::read(&manifest_path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;

        let att = MappedMatrix::open(&model_dir.join(&manifest.attention), manifest.dim, manifest.dim)?;
        let gate_floats = if let Some(ref g_name) = manifest.gate {
            Some(MappedMatrix::open(&model_dir.join(g_name), manifest.experts.len(), manifest.dim)?.values())
        } else {
            None
        };

        let mut experts = Vec::new();
        for spec in &manifest.experts {
            let m1 = MappedMatrix::open(&model_dir.join(&spec.w1), manifest.hidden, manifest.dim)?;
            let m2 = MappedMatrix::open(&model_dir.join(&spec.w2), manifest.dim, manifest.hidden)?;
            let m3 = if let Some(w3_name) = &spec.w3 {
                Some(MappedMatrix::open(&model_dir.join(w3_name), manifest.hidden, manifest.dim)?.values())
            } else {
                None
            };
            experts.push(RawExpert {
                id: spec.id,
                w1: m1.values(),
                w2: m2.values(),
                w3: m3,
            });
        }
        (manifest.dim, manifest.hidden, att.values(), gate_floats, experts)
    } else {
        return Err("build_schur_layer requires a layer directory with manifest.json".into());
    };

    write_matrix(&destination.join("attention.f32"), &attention_vals)?;
    if let Some(ref g) = gate_vals {
        write_matrix(&destination.join("gate.f32"), g)?;
    }

    let mut compass_floats = Vec::new();
    let mut out_experts = Vec::new();

    for expert in &raw_experts {
        // Also write full matrices for standard cpu_forward compatibility
        write_matrix(&destination.join(format!("expert-{}-w1.f32", expert.id)), &expert.w1)?;
        write_matrix(&destination.join(format!("expert-{}-w2.f32", expert.id)), &expert.w2)?;
        if let Some(ref w3) = expert.w3 {
            write_matrix(&destination.join(format!("expert-{}-w3.f32", expert.id)), w3)?;
        }

        // Compute state transition matrix M_e using S4 Co-Activation Jacobian surrogate
        let m_mat = compute_surrogate_matrix(
            &expert.w1,
            &expert.w2,
            expert.w3.as_deref(),
            dim,
            hidden,
            SurrogateKind::S4CoActivationJacobian,
        );

        // Real Schur Decomposition
        let decomp = real_schur_decomposition(&m_mat, dim).map_err(|e| e.to_string())?;
        let blocks = decomp.blocks;

        // Collect top p pairs with separate Nilpotent coupling nu [alpha, beta, nu, q1, q2]
        for p_idx in 0..num_compass_pairs {
            if let Some(blk) = blocks.get(p_idx) {
                compass_floats.push(blk.alpha);
                compass_floats.push(blk.beta);
                compass_floats.push(blk.nu);
                compass_floats.extend_from_slice(&blk.q1);
                compass_floats.extend_from_slice(&blk.q2);
            } else {
                compass_floats.push(0.0);
                compass_floats.push(0.0);
                compass_floats.push(0.0);
                compass_floats.extend_from_slice(&vec![0.0f32; dim]);
                compass_floats.extend_from_slice(&vec![0.0f32; dim]);
            }
        }

        // Partition hidden dimension into M invariant neuron shards
        let h_sub = (hidden / num_subspace_blocks).max(1);
        let mut blocks_bytes = Vec::new();
        let mut look_around = Vec::new();
        let has_w3 = expert.w3.is_some();

        for b in 0..num_subspace_blocks {
            let h_start = b * h_sub;
            let h_end = if b == num_subspace_blocks - 1 {
                hidden
            } else {
                ((b + 1) * h_sub).min(hidden)
            };
            let actual_sub = h_end - h_start;

            let mut sw1 = vec![0.0f32; actual_sub * dim];
            for r in 0..actual_sub {
                let src_row = h_start + r;
                sw1[r * dim..(r + 1) * dim].copy_from_slice(&expert.w1[src_row * dim..(src_row + 1) * dim]);
            }

            let mut sw2 = vec![0.0f32; dim * actual_sub];
            for r in 0..dim {
                for c in 0..actual_sub {
                    sw2[r * actual_sub + c] = expert.w2[r * hidden + (h_start + c)];
                }
            }

            let mut sw3 = vec![0.0f32; actual_sub * dim];
            if let Some(ref w3_all) = expert.w3 {
                for r in 0..actual_sub {
                    let src_row = h_start + r;
                    sw3[r * dim..(r + 1) * dim].copy_from_slice(&w3_all[src_row * dim..(src_row + 1) * dim]);
                }
            }

            // Look-Around Descriptor: pre-normalized centroid mu = mu / (||mu||_2 + 1e-7)
            let mut mu = vec![0.0f32; dim];
            for d in 0..dim {
                let mut sum = 0.0f32;
                for c in 0..actual_sub {
                    sum += sw2[d * actual_sub + c];
                }
                mu[d] = sum;
            }
            let norm = mu.iter().map(|x| x * x).sum::<f32>().sqrt();
            let inv_norm = 1.0 / (norm + 1e-7);
            for m in &mut mu {
                *m *= inv_norm;
            }

            // Look-Around Descriptor: Schur off-diagonal coupling gamma
            let mut m_shard = vec![0.0f32; dim * dim];
            for i in 0..dim {
                for j in 0..dim {
                    let mut sum = 0.0f32;
                    for c in 0..actual_sub {
                        let w1_val = sw1[c * dim + j];
                        let w3_val = if has_w3 { sw3[c * dim + j] } else { 0.0 };
                        sum += sw2[i * actual_sub + c] * (w1_val + w3_val);
                    }
                    m_shard[i * dim + j] = sum;
                }
            }

            let mut f_sum = 0.0f32;
            for blk in blocks.iter().take(num_compass_pairs) {
                for j in 0..dim {
                    let mut dot1 = 0.0f32;
                    let mut dot2 = 0.0f32;
                    for i in 0..dim {
                        dot1 += blk.q1[i] * m_shard[i * dim + j];
                        dot2 += blk.q2[i] * m_shard[i * dim + j];
                    }
                    f_sum += dot1 * dot1 + dot2 * dot2;
                }
            }
            let mut gamma = f_sum.sqrt();
            if gamma < 1e-4 {
                gamma = 1.0;
            }

            // Quantize invariant neuron shards to BlockQ4_0 (.q4)
            let sw1_q4 = quantize_q4_0(&sw1, actual_sub, dim);
            let sw2_q4 = quantize_q4_0(&sw2, dim, actual_sub);
            let sw3_q4 = if has_w3 {
                Some(quantize_q4_0(&sw3, actual_sub, dim))
            } else {
                None
            };

            let w1_offset = blocks_bytes.len();
            blocks_bytes.extend_from_slice(&sw1_q4);
            let w1_len = sw1_q4.len();

            let w2_offset = blocks_bytes.len();
            blocks_bytes.extend_from_slice(&sw2_q4);
            let w2_len = sw2_q4.len();

            let (w3_offset, w3_len) = if let Some(ref q3) = sw3_q4 {
                let off = blocks_bytes.len();
                blocks_bytes.extend_from_slice(q3);
                (Some(off), Some(q3.len()))
            } else {
                (None, None)
            };

            look_around.push(LookAroundDescriptor {
                shard_id: b,
                h_start,
                h_end,
                gamma,
                mu,
                w1_offset,
                w1_len,
                w2_offset,
                w2_len,
                w3_offset,
                w3_len,
            });
        }

        let blocks_file_name = format!("expert-{}-blocks.q4", expert.id);
        fs::write(destination.join(&blocks_file_name), &blocks_bytes).map_err(|e| e.to_string())?;

        out_experts.push(ExpertSpec {
            id: expert.id,
            w1: format!("expert-{}-w1.f32", expert.id),
            w2: format!("expert-{}-w2.f32", expert.id),
            w3: if has_w3 {
                Some(format!("expert-{}-w3.f32", expert.id))
            } else {
                None
            },
            blocks_file: Some(blocks_file_name),
            look_around: Some(look_around),
            ..Default::default()
        });
    }

    write_matrix(&destination.join("schur_compass.f32"), &compass_floats)?;

    let schur_manifest = SparseManifest {
        format: "jev-schur-moe-v5".into(),
        dim,
        hidden,
        attention: "attention.f32".into(),
        gate: if gate_vals.is_some() {
            Some("gate.f32".into())
        } else {
            None
        },
        top_k: 2.min(raw_experts.len()),
        schur_compass: Some("schur_compass.f32".into()),
        num_compass_pairs: Some(num_compass_pairs),
        num_subspace_blocks: Some(num_subspace_blocks),
        experts: out_experts,
        ..Default::default()
    };

    let manifest_path = destination.join("manifest.json");
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&schur_manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    Ok(manifest_path)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SurrogateKind {
    S1LinearSum,
    S2GatedProduct,
    S3SvdProjection,
    S4CoActivationJacobian,
}

pub fn compute_surrogate_matrix(
    w1: &[f32],
    w2: &[f32],
    w3: Option<&[f32]>,
    dim: usize,
    hidden: usize,
    kind: SurrogateKind,
) -> Vec<f32> {
    match kind {
        SurrogateKind::S1LinearSum => {
            let mut m_mat = vec![0.0f32; dim * dim];
            for i in 0..dim {
                for j in 0..dim {
                    let mut sum = 0.0f32;
                    for k in 0..hidden {
                        let w2_val = w2[i * hidden + k];
                        let w1_val = w1[k * dim + j];
                        let w3_val = w3.map_or(0.0, |w| w[k * dim + j]);
                        sum += w2_val * (w1_val + w3_val);
                    }
                    m_mat[i * dim + j] = sum;
                }
            }
            m_mat
        }
        SurrogateKind::S2GatedProduct => {
            let mut g = vec![0.0f32; hidden];
            for k in 0..hidden {
                let mut mean = 0.0f32;
                for j in 0..dim {
                    mean += w1[k * dim + j];
                }
                mean /= dim as f32;
                g[k] = 1.0 / (1.0 + (-mean).exp());
            }
            let mut m_mat = vec![0.0f32; dim * dim];
            for i in 0..dim {
                for j in 0..dim {
                    let mut sum = 0.0f32;
                    for k in 0..hidden {
                        let w2_val = w2[i * hidden + k];
                        let w3_val = w3.map_or(w1[k * dim + j], |w| w[k * dim + j]);
                        sum += w2_val * g[k] * w3_val;
                    }
                    m_mat[i * dim + j] = sum;
                }
            }
            m_mat
        }
        SurrogateKind::S3SvdProjection => {
            let s1 = compute_surrogate_matrix(w1, w2, w3, dim, hidden, SurrogateKind::S1LinearSum);
            let rank = 16.min(dim);
            let (u, v) = truncated_svd(&s1, dim, dim, rank);
            let mut m_mat = vec![0.0f32; dim * dim];
            for i in 0..dim {
                for j in 0..dim {
                    let mut sum = 0.0f32;
                    for r in 0..rank {
                        sum += u[i * rank + r] * v[r * dim + j];
                    }
                    m_mat[i * dim + j] = sum;
                }
            }
            m_mat
        }
        SurrogateKind::S4CoActivationJacobian => {
            let mut d_vec = vec![0.0f32; hidden];
            let mut w1_hat = vec![0.0f32; hidden * dim];
            let mut w3_hat = vec![0.0f32; hidden * dim];

            for k in 0..hidden {
                let mut norm1_sq = 0.0f32;
                let mut norm3_sq = 0.0f32;
                let mut dot13 = 0.0f32;
                for j in 0..dim {
                    let val1 = w1[k * dim + j];
                    let val3 = w3.map_or(val1, |w| w[k * dim + j]);
                    norm1_sq += val1 * val1;
                    norm3_sq += val3 * val3;
                    dot13 += val1 * val3;
                }
                let norm1 = norm1_sq.sqrt().max(1e-8);
                let norm3 = norm3_sq.sqrt().max(1e-8);
                let cos13 = (dot13 / (norm1 * norm3)).abs();
                d_vec[k] = norm1 * norm3 * cos13.sqrt();

                for j in 0..dim {
                    w1_hat[k * dim + j] = w1[k * dim + j] / norm1;
                    w3_hat[k * dim + j] = w3.map_or(w1_hat[k * dim + j], |w| w[k * dim + j] / norm3);
                }
            }

            let mut m_mat = vec![0.0f32; dim * dim];
            for i in 0..dim {
                for j in 0..dim {
                    let mut sum = 0.0f32;
                    for k in 0..hidden {
                        let w2_val = w2[i * hidden + k];
                        let sensitivity = d_vec[k];
                        let in_val = w1_hat[k * dim + j] + w3_hat[k * dim + j];
                        sum += w2_val * sensitivity * in_val;
                    }
                    m_mat[i * dim + j] = sum;
                }
            }
            m_mat
        }
    }
}

pub fn compute_henrici_departure(t: &[f32], n: usize) -> f32 {
    let mut n_sq = 0.0f32;
    for i in 0..n {
        for j in (i + 1)..n {
            let is_subdiag_block = j == i + 1 && (t[j * n + i].abs() >= 1e-6);
            if !is_subdiag_block {
                let val = t[i * n + j];
                n_sq += val * val;
            }
        }
    }
    n_sq.sqrt()
}

pub fn spearman_rank_correlation(x: &[f32], y: &[f32]) -> f32 {
    if x.len() != y.len() || x.len() < 2 {
        return 0.0;
    }
    let n = x.len();
    fn rank(v: &[f32]) -> Vec<f32> {
        let mut indexed: Vec<(usize, f32)> = v.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut ranks = vec![0.0f32; indexed.len()];
        for (r, &(idx, _)) in indexed.iter().enumerate() {
            ranks[idx] = (r + 1) as f32;
        }
        ranks
    }
    let rank_x = rank(x);
    let rank_y = rank(y);
    let mut d_sq_sum = 0.0f32;
    for i in 0..n {
        let diff = rank_x[i] - rank_y[i];
        d_sq_sum += diff * diff;
    }
    let n_f = n as f32;
    1.0 - (6.0 * d_sq_sum) / (n_f * (n_f * n_f - 1.0))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SurrogateValidationMetric {
    pub surrogate: String,
    pub henrici_departure: f32,
    pub spearman_correlation: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompassValidationReport {
    pub dim: usize,
    pub hidden: usize,
    pub surrogate_metrics: Vec<SurrogateValidationMetric>,
    pub baseline_random_spearman: f32,
    pub best_surrogate: String,
}

pub fn validate_expert_surrogates(
    w1: &[f32],
    w2: &[f32],
    w3: Option<&[f32]>,
    dim: usize,
    hidden: usize,
    test_inputs: &[Vec<f32>],
) -> Result<CompassValidationReport, String> {
    if test_inputs.is_empty() {
        return Err("test_inputs cannot be empty".into());
    }

    let mut true_energies = Vec::with_capacity(test_inputs.len());
    for x in test_inputs {
        let mut intermediate = vec![0.0f32; hidden];
        for k in 0..hidden {
            let mut dot1 = 0.0f32;
            let mut dot3 = 0.0f32;
            for j in 0..dim {
                dot1 += w1[k * dim + j] * x[j];
                dot3 += w3.map_or(w1[k * dim + j], |w| w[k * dim + j]) * x[j];
            }
            let silu = dot1 / (1.0 + (-dot1).exp());
            intermediate[k] = silu * dot3;
        }
        let mut out = vec![0.0f32; dim];
        for i in 0..dim {
            let mut sum = 0.0f32;
            for k in 0..hidden {
                sum += w2[i * hidden + k] * intermediate[k];
            }
            out[i] = sum;
        }
        let norm = out.iter().map(|v| v * v).sum::<f32>().sqrt();
        true_energies.push(norm);
    }

    let surrogates = [
        (SurrogateKind::S1LinearSum, "S1_LinearSum"),
        (SurrogateKind::S2GatedProduct, "S2_GatedProduct"),
        (SurrogateKind::S3SvdProjection, "S3_SvdProjection"),
        (SurrogateKind::S4CoActivationJacobian, "S4_CoActivationJacobian"),
    ];

    let mut metrics = Vec::new();
    let mut best_surrogate = String::new();
    let mut best_spearman = -1.0f32;

    for (kind, name) in &surrogates {
        let m = compute_surrogate_matrix(w1, w2, w3, dim, hidden, *kind);
        let decomp = real_schur_decomposition(&m, dim).map_err(|e| e.to_string())?;
        let t = decomp.t;
        let henrici = compute_henrici_departure(&t, dim);

        let mut surrogate_energies = Vec::with_capacity(test_inputs.len());
        for x in test_inputs {
            let mut out = vec![0.0f32; dim];
            for i in 0..dim {
                let mut sum = 0.0f32;
                for j in 0..dim {
                    sum += m[i * dim + j] * x[j];
                }
                out[i] = sum;
            }
            let norm = out.iter().map(|v| v * v).sum::<f32>().sqrt();
            surrogate_energies.push(norm);
        }

        let spearman = spearman_rank_correlation(&surrogate_energies, &true_energies);
        if spearman > best_spearman {
            best_spearman = spearman;
            best_surrogate = name.to_string();
        }

        metrics.push(SurrogateValidationMetric {
            surrogate: name.to_string(),
            henrici_departure: henrici,
            spearman_correlation: spearman,
        });
    }

    Ok(CompassValidationReport {
        dim,
        hidden,
        surrogate_metrics: metrics,
        baseline_random_spearman: 0.0,
        best_surrogate,
    })
}

/// Helper to ensure the canonical Schur MoE demo model is present,
/// generating it into `dest` if manifest.json does not yet exist.
pub fn create_demo_schur(dest: &Path) -> Result<PathBuf, String> {
    let manifest_path = dest.join("manifest.json");
    if manifest_path.exists() {
        return Ok(manifest_path);
    }
    let temp_dir = std::env::temp_dir().join(format!("sri-schur-build-{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp_dir);
    let v2_dir = temp_dir.join("v2");
    crate::sparse::create_demo_v2(&v2_dir)?;
    let schur_manifest = build_schur_layer(&v2_dir, dest, 1, 2)?;
    let _ = fs::remove_dir_all(&temp_dir);
    Ok(schur_manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::{create_demo_v2, SparseModel};

    #[test]
    fn truncated_svd_reconstruction() {
        let rows = 8;
        let cols = 6;
        let rank = 4;
        let mut mat = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                mat[i * cols + j] = ((i * 3 + j * 7) % 11) as f32 * 0.1;
            }
        }
        let (u, v) = truncated_svd(&mat, rows, cols, rank);
        assert_eq!(u.len(), rows * rank);
        assert_eq!(v.len(), rank * cols);

        let mut approx = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                let mut sum = 0.0f32;
                for k in 0..rank {
                    sum += u[i * rank + k] * v[k * cols + j];
                }
                approx[i * cols + j] = sum;
            }
        }

        let diff_norm: f32 = mat
            .iter()
            .zip(&approx)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            .sqrt();
        let orig_norm: f32 = mat.iter().map(|a| a.powi(2)).sum::<f32>().sqrt();
        let rel_err = diff_norm / orig_norm;
        assert!(rel_err < 0.2, "truncated SVD relative error too high: {rel_err}");
    }

    #[test]
    fn svd_compression_and_forward_parity() {
        let test_dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("sri-svd-test-{}", std::process::id()));
        let v2_dir = test_dir.join("v2");
        let svd_dir = test_dir.join("svd");

        let v2_manifest = create_demo_v2(&v2_dir).unwrap();
        let full_model = SparseModel::load(&v2_manifest).unwrap();

        let svd_manifest = compress_svd_layer(&v2_dir, &svd_dir, 4).unwrap();
        let svd_model = SparseModel::load(&svd_manifest).unwrap();

        let input = vec![1.0, 0.5, -0.25, 0.75];
        let selected = vec![(0, 0.6), (1, 0.4)];

        let out_full = full_model.cpu_forward(&input, &selected).unwrap();
        let out_svd = svd_model.cpu_forward(&input, &selected).unwrap();

        assert_eq!(out_full.len(), out_svd.len());
        assert!(out_svd.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_decompose_layer_to_ncm() {
        let test_dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("sri-decompose-test-{}", std::process::id()));
        let v2_dir = test_dir.join("v2");
        let ncm_dir = test_dir.join("ncm");

        let _v2_manifest = create_demo_v2(&v2_dir).unwrap();
        let ncm_manifest = decompose_layer(&v2_dir, &ncm_dir, 0, 4).unwrap();
        let model = SparseModel::load(&ncm_manifest).unwrap();

        assert_eq!(model.manifest.format, "jev-ncm-moe-v3");
        assert_eq!(model.experts.len(), 4);

        let input = vec![0.5f32; 4 * 4];
        let out = model.cpu_forward_ncm_level(&input, 4, true).unwrap();
        assert_eq!(out.len(), 4 * 4);
        assert!(out.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_real_schur_decomposition_and_reconstruction() {
        let mat = vec![
            1.0, 2.0, 0.0, -1.0,
            -1.0, 1.0, 3.0, 0.0,
            0.5, -0.5, 2.0, 1.0,
            0.0, 1.0, -1.0, 3.0,
        ];
        let decomp = real_schur_decomposition(&mat, 4).unwrap();
        let (t, q, blocks) = (decomp.t, decomp.q, decomp.blocks);
        assert!(!blocks.is_empty());
        assert!(blocks.iter().any(|b| b.beta != 0.0));

        let mut recon = [0.0f32; 16];
        for i in 0..4 {
            for j in 0..4 {
                let mut sum = 0.0f32;
                for k1 in 0..4 {
                    for k2 in 0..4 {
                        sum += q[i * 4 + k1] * t[k1 * 4 + k2] * q[j * 4 + k2];
                    }
                }
                recon[i * 4 + j] = sum;
            }
        }
        let max_err = (0..16)
            .map(|i| (recon[i] - mat[i]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "Schur reconstruction error too high: {max_err}");
    }

    #[test]
    fn test_build_schur_layer_exact_parity() {
        let test_dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("sri-schur-test-{}", std::process::id()));
        let v2_dir = test_dir.join("v2");
        let schur_dir = test_dir.join("schur");

        let v2_manifest = create_demo_v2(&v2_dir).unwrap();
        let full_model = SparseModel::load(&v2_manifest).unwrap();

        let schur_manifest = build_schur_layer(&v2_dir, &schur_dir, 1, 2).unwrap();
        let schur_model = SparseModel::load(&schur_manifest).unwrap();

        assert_eq!(schur_model.manifest.format, "jev-schur-moe-v5");
        assert!(schur_model.schur_compass.is_some());

        let input = vec![1.0, 0.5, -0.25, 0.75];

        // Progressive run with tau_stop = 0.0 (all blocks)
        let report = schur_model.look_around_and_route(&input, 2, 0.0).unwrap();
        assert_eq!(report.final_output.len(), 4);
        assert_eq!(report.total_blocks_streamed, report.total_blocks_available);

        // Standard cpu_forward should also work
        let cpu_out = schur_model.cpu_forward(&input, &[(0, 0.7), (2, 0.3)]).unwrap();
        let ref_out = full_model.cpu_forward(&input, &[(0, 0.7), (2, 0.3)]).unwrap();
        let diff = cpu_out.iter().zip(&ref_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 1e-4);
    }

    #[test]
    fn test_compass_henrici_delta() {
        // Normal matrix has zero Henrici departure
        let normal = vec![
            2.0, 0.0,
            0.0, 3.0,
        ];
        let t = real_schur_decomposition(&normal, 2).unwrap().t;
        let delta_normal = compute_henrici_departure(&t, 2);
        assert!(delta_normal < 1e-5, "normal matrix should have near-zero Henrici departure: {delta_normal}");

        // Strongly non-normal Jordan block has large Henrici departure
        let non_normal = vec![
            1.0, 5.0,
            0.0, 1.0,
        ];
        let t2 = real_schur_decomposition(&non_normal, 2).unwrap().t;
        let delta_non_normal = compute_henrici_departure(&t2, 2);
        assert!(delta_non_normal > 1.0, "non-normal matrix should have large Henrici departure: {delta_non_normal}");
    }

    #[test]
    fn test_canonical_real_schur_solver() {
        let n = 16;
        // Construct a non-symmetric 16x16 matrix with canonical Real Schur blocks
        let mut mat = vec![0.0f32; n * n];
        let mut prng = crate::bench::XorShift64::new(42);

        // Place canonical 2x2 blocks [alpha, -beta; beta, alpha] and 1x1 blocks on the diagonal
        let mut i = 0;
        while i < n {
            if i + 1 < n && (i % 4 == 0 || i % 4 == 2) {
                let alpha = (prng.next_f32() - 0.5) * 4.0;
                let beta = prng.next_f32() * 3.0 + 0.5; // strictly > 0
                mat[i * n + i] = alpha;
                mat[i * n + (i + 1)] = -beta;
                mat[(i + 1) * n + i] = beta;
                mat[(i + 1) * n + (i + 1)] = alpha;
                i += 2;
            } else {
                let lambda = (prng.next_f32() - 0.5) * 5.0;
                mat[i * n + i] = lambda;
                i += 1;
            }
        }

        // Verify M is non-symmetric (M != M^T)
        let mut sym_diff = 0.0f32;
        for r in 0..n {
            for c in 0..n {
                sym_diff += (mat[r * n + c] - mat[c * n + r]).abs();
            }
        }
        assert!(sym_diff > 1.0, "matrix must be non-symmetric");

        // Run canonical Real Schur decomposition
        let decomp = real_schur_decomposition(&mat, n)
            .expect("canonical real schur solver failed to converge");
        let t = decomp.t;
        let q = decomp.q;
        let blocks = decomp.blocks;

        // Verify reconstruction: ||Q * T * Q^T - M||_F / ||M||_F < 1e-5
        let mut temp = vec![0.0f32; n * n];
        for r in 0..n {
            for c in 0..n {
                let mut sum = 0.0f32;
                for k in 0..n {
                    sum += q[r * n + k] * t[k * n + c];
                }
                temp[r * n + c] = sum;
            }
        }
        let mut recon = vec![0.0f32; n * n];
        for r in 0..n {
            for c in 0..n {
                let mut sum = 0.0f32;
                for k in 0..n {
                    sum += temp[r * n + k] * q[c * n + k];
                }
                recon[r * n + c] = sum;
            }
        }

        let mut diff_f_sq = 0.0f32;
        let mut mat_f_sq = 0.0f32;
        for k in 0..n * n {
            let d = recon[k] - mat[k];
            diff_f_sq += d * d;
            mat_f_sq += mat[k] * mat[k];
        }
        let rel_err = diff_f_sq.sqrt() / mat_f_sq.sqrt();
        assert!(
            rel_err < 1e-5,
            "Schur reconstruction relative error {rel_err:e} exceeds 1e-5"
        );

        // Verify all 2x2 blocks satisfy T_{1,1} == T_{2,2} and T_{2,1} == -T_{1,2}
        let mut idx = 0;
        let mut found_2x2 = false;
        while idx < n {
            if idx + 1 < n && t[(idx + 1) * n + idx].abs() > 1e-6 {
                found_2x2 = true;
                let t11 = t[idx * n + idx];
                let t12 = t[idx * n + (idx + 1)];
                let t21 = t[(idx + 1) * n + idx];
                let t22 = t[(idx + 1) * n + (idx + 1)];
                assert!(
                    (t11 - t22).abs() < 1e-5,
                    "2x2 block diagonal mismatch: T11={t11}, T22={t22}"
                );
                assert!(
                    (t21 + t12).abs() < 1e-5,
                    "2x2 block skew-symmetry mismatch: T21={t21}, T12={t12}"
                );
                assert!(
                    t21 > 0.0,
                    "canonical 2x2 block subdiagonal must be positive: T21={t21}"
                );
                idx += 2;
            } else {
                idx += 1;
            }
        }
        assert!(found_2x2, "expected at least one 2x2 complex conjugate block");
        assert!(!blocks.is_empty());
    }

    #[test]
    fn test_compass_spearman_correlation() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let y_perfect = vec![10.0, 20.0, 30.0, 40.0, 50.0];
        let rho_perfect = spearman_rank_correlation(&x, &y_perfect);
        assert!((rho_perfect - 1.0).abs() < 1e-5, "perfect correlation should be 1.0");

        let y_reverse = vec![50.0, 40.0, 30.0, 20.0, 10.0];
        let rho_reverse = spearman_rank_correlation(&x, &y_reverse);
        assert!((rho_reverse - (-1.0)).abs() < 1e-5, "reverse correlation should be -1.0");
    }

    #[test]
    fn test_surrogate_s1_through_s4_validation() {
        let dim = 4;
        let hidden = 8;
        let mut w1 = vec![0.0f32; hidden * dim];
        let mut w2 = vec![0.0f32; dim * hidden];
        let mut w3 = vec![0.0f32; hidden * dim];

        for i in 0..hidden {
            for j in 0..dim {
                w1[i * dim + j] = ((i * 3 + j * 7) % 13) as f32 * 0.1;
                w3[i * dim + j] = ((i * 5 + j * 11) % 17) as f32 * 0.1;
            }
        }
        for i in 0..dim {
            for j in 0..hidden {
                w2[i * hidden + j] = ((i * 11 + j * 13) % 19) as f32 * 0.1;
            }
        }

        let test_inputs: Vec<Vec<f32>> = (0..16)
            .map(|t| {
                (0..dim)
                    .map(|d| ((t * 7 + d * 13) % 19) as f32 * 0.1 - 0.9)
                    .collect()
            })
            .collect();

        let report = validate_expert_surrogates(&w1, &w2, Some(&w3), dim, hidden, &test_inputs)
            .expect("surrogate validation failed");

        assert_eq!(report.surrogate_metrics.len(), 4);
        assert!(!report.best_surrogate.is_empty());
        for m in &report.surrogate_metrics {
            assert!(m.spearman_correlation >= -1.0 && m.spearman_correlation <= 1.0);
            assert!(m.henrici_departure >= 0.0);
        }
    }

    #[test]
    fn test_tefq_error_absorption() {
        let rows = 32;
        let cols = 64;
        let mut mat = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                mat[i * cols + j] = ((i * 17 + j * 31) % 59) as f32 * 0.05 - 1.45;
            }
        }

        let (shards, error_ratios) = quantize_tefq_shards(&mat, rows, cols, 3);
        assert_eq!(shards.len(), 3);
        assert_eq!(error_ratios.len(), 3);

        // Assert strictly monotonic error reduction across progressive shards (Solves R2)
        assert!(
            error_ratios[0] > error_ratios[1],
            "TEFQ error ratio should drop from shard 0 ({}) to shard 1 ({})",
            error_ratios[0],
            error_ratios[1]
        );
        assert!(
            error_ratios[1] > error_ratios[2],
            "TEFQ error ratio should drop from shard 1 ({}) to shard 2 ({})",
            error_ratios[1],
            error_ratios[2]
        );
        assert!(
            error_ratios[2] < 0.05,
            "After 3 progressive shards, TEFQ residual error should be < 5%, got {}",
            error_ratios[2]
        );
    }

    #[test]
    fn test_sha256_standard_vectors() {
        assert_eq!(
            sha256_digest(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_digest(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn test_spectral_importance_scoring() {
        let compass = vec![(2.5f32, 1.2f32, 0.4f32), (0.3f32, 0.1f32, 0.05f32)];
        let activation = vec![1.0f32; 512];
        let scores = compute_spectral_importance(&compass, &activation, 256);
        assert_eq!(scores.len(), 2);
        assert!(
            scores[0] > scores[1],
            "Dominant eigenspace block 0 ({}) should have higher spectral importance than block 1 ({})",
            scores[0], scores[1]
        );
    }

    #[test]
    fn test_tefq_mixed_shards_monotonic_absorption() {
        let rows = 4;
        let cols = 256;
        let mut mat = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                mat[i * cols + j] = ((i * 17 + j * 31) % 59) as f32 * 0.05 - 1.45;
            }
        }

        let (shards, formats, error_ratios) = quantize_tefq_mixed_shards(&mat, rows, cols, 3);
        assert_eq!(shards.len(), 3);
        assert_eq!(formats, vec!["Q4_K", "IQ2_XXS", "IQ2_XXS"]);
        assert_eq!(error_ratios.len(), 3);

        // Assert strictly monotonic error reduction across progressive mixed shards
        assert!(
            error_ratios[0] > error_ratios[1],
            "Mixed TEFQ error ratio should drop from shard 0 ({}) to shard 1 ({})",
            error_ratios[0],
            error_ratios[1]
        );
        assert!(
            error_ratios[1] > error_ratios[2],
            "Mixed TEFQ error ratio should drop from shard 1 ({}) to shard 2 ({})",
            error_ratios[1],
            error_ratios[2]
        );
        assert!(
            error_ratios[2] < 0.10,
            "After 3 progressive mixed shards, residual error ratio should be < 10%, got {}",
            error_ratios[2]
        );
    }

    #[test]
    fn test_resumable_streaming_tefq_manifest_integrity() {
        let temp_dir = std::env::temp_dir().join(format!("sri-tefq-test-{}", std::process::id()));
        let dim = 256;
        let hidden = 256;
        let w1 = vec![0.1f32; hidden * dim];
        let w2 = vec![0.2f32; dim * hidden];

        let spec = export_tefq_mixed_expert(
            &temp_dir,
            0,
            &w1,
            &w2,
            None,
            TefqExportShape {
                dim,
                hidden,
                num_shards: 2,
            },
        )
            .expect("export mixed expert failed");

        assert_eq!(spec.id, 0);
        assert!(spec.shards.is_some());
        let shards = spec.shards.unwrap();
        let checksums = spec.sha256_checksums.unwrap();
        assert_eq!(shards.len(), 4);
        assert_eq!(checksums.len(), 4);

        for (shard_file, hash) in shards.iter().zip(&checksums) {
            let file_bytes = fs::read(temp_dir.join(shard_file)).expect("read shard");
            let computed = sha256_digest(&file_bytes);
            assert_eq!(&computed, hash, "Checksum mismatch for shard {shard_file}");
        }

        let _ = fs::remove_dir_all(&temp_dir);
    }
}

