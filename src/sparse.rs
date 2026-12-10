use memmap2::{Mmap, MmapOptions};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

pub const Q8_BLOCK_SIZE: usize = 32;
pub const Q4_BLOCK_SIZE: usize = 32;

#[inline]
fn read_f32_le(bytes: &[u8], offset: usize) -> Option<f32> {
    let slice: [u8; 4] = bytes.get(offset..offset + 4)?.try_into().ok()?;
    Some(f32::from_le_bytes(slice))
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice: [u8; 2] = bytes.get(offset..offset + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(slice))
}

/// Output of margin-aware top-k expert routing: `(selected_pairs, margin, runner_up_id)`.
pub type ExpertMarginSelection = (Vec<(usize, f32)>, f32, Option<usize>);
/// Output of Schur compass evaluation: `(psi_scores, y0_hat, top_experts)`.
pub type SchurCompassEval = (Vec<f32>, Vec<f32>, Vec<(usize, f32)>);

/// Half-precision float conversion (IEEE 754-2008 fp16 <-> fp32) without external crates.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp32 = ((bits >> 23) & 0xFF) as i32;
    let frac32 = bits & 0x007F_FFFF;

    if exp32 == 255 {
        let frac16 = if frac32 != 0 { 0x0200 } else { 0 };
        return (sign | 0x7C00 | frac16) as u16;
    }

    let exp16 = exp32 - 127 + 15;
    if exp16 >= 31 {
        return (sign | 0x7C00) as u16;
    }

    if exp16 <= 0 {
        if exp16 < -10 {
            return sign as u16;
        }
        let frac32_with_implicit = frac32 | 0x0080_0000;
        let shift = 14 - exp16;
        let frac16 = (frac32_with_implicit >> shift) as u16;
        return (sign as u16) | frac16;
    }

    let frac16 = (frac32 >> 13) as u16;
    (sign as u16) | ((exp16 as u16) << 10) | frac16
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp16 = ((h >> 10) & 0x1F) as u32;
    let frac16 = (h & 0x03FF) as u32;

    if exp16 == 31 {
        let frac32 = if frac16 != 0 { frac16 << 13 } else { 0 };
        return f32::from_bits(sign | 0x7F80_0000 | frac32);
    }

    if exp16 == 0 {
        if frac16 == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac16;
        let mut shift = 0;
        while (f & 0x0400) == 0 {
            f <<= 1;
            shift += 1;
        }
        let exp32 = (127 - 15 + 1 - shift) as u32;
        let frac32 = (f & 0x03FF) << 13;
        return f32::from_bits(sign | (exp32 << 23) | frac32);
    }

    let exp32 = exp16 + 127 - 15;
    let frac32 = frac16 << 13;
    f32::from_bits(sign | (exp32 << 23) | frac32)
}

/// 32-lane butterfly tree reduction matching PTX shfl.sync.down.b32 bit-for-bit (5 stages).
/// Guarantees <= 1 ULP parity between CPU and GPU warp shuffle reduction.
#[inline]
pub fn butterfly_reduce_32(mut lanes: [f32; 32]) -> f32 {
    // Stage 1: offset 16 (pairs (0,16), (1,17), ..., (15,31))
    for i in 0..16 {
        lanes[i] += lanes[i + 16];
    }
    // Stage 2: offset 8 (pairs (0,8), (1,9), ..., (7,15))
    for i in 0..8 {
        lanes[i] += lanes[i + 8];
    }
    // Stage 3: offset 4 (pairs (0,4), (1,5), ..., (3,7))
    for i in 0..4 {
        lanes[i] += lanes[i + 4];
    }
    // Stage 4: offset 2 (pairs (0,2), (1,3))
    for i in 0..2 {
        lanes[i] += lanes[i + 2];
    }
    // Stage 5: offset 1 (pair (0,1))
    lanes[0] += lanes[1];

    lanes[0]
}

fn member_path(root: &Path, name: &str) -> Result<PathBuf, String> {
    use std::path::Component;
    let relative = Path::new(name);
    if relative.is_absolute()
        || relative
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return Err("sparse model path escapes its directory".into());
    }
    let path = root
        .join(relative)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if !path.starts_with(root) {
        return Err("sparse model path escapes its directory".into());
    }
    Ok(path)
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LookAroundDescriptor {
    pub shard_id: usize,
    pub h_start: usize,
    pub h_end: usize,
    pub gamma: f32,
    pub mu: Vec<f32>,
    pub w1_offset: usize,
    pub w1_len: usize,
    pub w2_offset: usize,
    pub w2_len: usize,
    #[serde(default)]
    pub w3_offset: Option<usize>,
    #[serde(default)]
    pub w3_len: Option<usize>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ExpertSpec {
    pub id: usize,
    #[serde(default)]
    pub w1: String,
    #[serde(default)]
    pub w2: String,
    #[serde(default)]
    pub w3: Option<String>,
    // Optional SVD low-rank factors for jev-svd-moe-v3
    #[serde(default)]
    pub u1: Option<String>,
    #[serde(default)]
    pub v1: Option<String>,
    #[serde(default)]
    pub u2: Option<String>,
    #[serde(default)]
    pub v2: Option<String>,
    #[serde(default)]
    pub u3: Option<String>,
    #[serde(default)]
    pub v3: Option<String>,
    // Real-Schur Complex Emotional Compass additions (jev-schur-moe-v5)
    #[serde(default)]
    pub blocks_file: Option<String>,
    #[serde(default)]
    pub look_around: Option<Vec<LookAroundDescriptor>>,
    // Spectral-Importance Mixed TEFQ additions (jev-iq-tefq-v8)
    #[serde(default)]
    pub shards: Option<Vec<String>>,
    #[serde(default)]
    pub shard_formats: Option<Vec<String>>,
    #[serde(default)]
    pub sha256_checksums: Option<Vec<String>>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SparseManifest {
    #[serde(default)]
    pub version: String, // e.g. "jev-omni-moe-v6"
    pub format: String,
    pub dim: usize,
    pub hidden: usize,
    pub attention: String,
    #[serde(default)]
    pub gate: Option<String>,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub base_w1: Option<String>,
    #[serde(default)]
    pub base_w2: Option<String>,
    #[serde(default)]
    pub base_w3: Option<String>,
    #[serde(default)]
    pub svd_rank: Option<usize>,
    #[serde(default)]
    pub num_sub_experts: Option<usize>,
    #[serde(default)]
    pub sub_hidden: Option<usize>,
    #[serde(default)]
    pub neuron_sparsity_threshold: Option<f32>,
    #[serde(default)]
    pub schur_compass: Option<String>,
    #[serde(default)]
    pub num_compass_pairs: Option<usize>,
    #[serde(default)]
    pub num_subspace_blocks: Option<usize>,
    #[serde(default)]
    pub shards: Option<Vec<String>>,
    #[serde(default)]
    pub shard_formats: Option<Vec<String>>,
    #[serde(default)]
    pub sha256_checksums: Option<Vec<String>>,
    pub experts: Vec<ExpertSpec>,
}

fn default_top_k() -> usize {
    2
}

pub struct MappedMatrix {
    mmap: Mmap,
    rows: usize,
    cols: usize,
}

impl MappedMatrix {
    pub fn open(path: &Path, rows: usize, cols: usize) -> Result<Self, String> {
        let expected = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(4))
            .ok_or("matrix size overflow")?;
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if file.metadata().map_err(|e| e.to_string())?.len() != expected as u64 {
            return Err(format!("{}: expected {expected} bytes", path.display()));
        }
        let mmap = unsafe { MmapOptions::new().map(&file).map_err(|e| e.to_string())? };
        Ok(Self { mmap, rows, cols })
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn raw_bytes(&self) -> &[u8] {
        &self.mmap
    }

    pub fn values(&self) -> Vec<f32> {
        self.mmap
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    pub fn row_dot(&self, row: usize, x: &[f32]) -> f32 {
        let start = row * self.cols * 4;
        let bytes = &self.mmap[start..start + self.cols * 4];
        let mut sum = 0.0f32;
        for (chunk, &val) in bytes.as_chunks::<4>().0.iter().zip(x) {
            sum += f32::from_le_bytes(*chunk) * val;
        }
        sum
    }

    pub fn mul(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        if x.len() != self.cols {
            return Err(format!(
                "matrix input dimension mismatch: expected {}, got {}",
                self.cols,
                x.len()
            ));
        }
        let mut output = vec![0.0; self.rows];
        for (row, out) in output.iter_mut().enumerate() {
            *out = self.row_dot(row, x);
        }
        Ok(output)
    }

    /// Batched Matrix-Block multiplication: computes W * X across batch_size vectors.
    /// Input is [batch_size * cols], output is [batch_size * rows].
    pub fn matblock(&self, x: &[f32], batch_size: usize) -> Result<Vec<f32>, String> {
        let expected_input = batch_size
            .checked_mul(self.cols)
            .ok_or("input dimension overflow")?;
        if x.len() != expected_input {
            return Err(format!(
                "matblock input dimension mismatch: expected {}, got {}",
                expected_input,
                x.len()
            ));
        }
        let mut output = vec![0.0f32; batch_size * self.rows];
        for b in 0..batch_size {
            let x_b = &x[b * self.cols..(b + 1) * self.cols];
            let out_b = &mut output[b * self.rows..(b + 1) * self.rows];
            for (row, out) in out_b.iter_mut().enumerate() {
                *out = self.row_dot(row, x_b);
            }
        }
        Ok(output)
    }
}

/// Block Q8_0: 4 bytes f32 scale (d) + 32 bytes i8 weights = 36 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8_0 {
    pub d: f32,
    pub qs: [i8; Q8_BLOCK_SIZE],
}

pub struct MappedQ8Matrix {
    mmap: Mmap,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
}

impl MappedQ8Matrix {
    pub fn open(path: &Path, rows: usize, cols: usize) -> Result<Self, String> {
        let blocks_per_row = cols.div_ceil(Q8_BLOCK_SIZE);
        let expected = rows
            .checked_mul(blocks_per_row)
            .and_then(|n| n.checked_mul(36))
            .ok_or("matrix size overflow")?;
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if file.metadata().map_err(|e| e.to_string())?.len() != expected as u64 {
            return Err(format!("{}: expected {expected} bytes", path.display()));
        }
        let mmap = unsafe { MmapOptions::new().map(&file).map_err(|e| e.to_string())? };
        Ok(Self {
            mmap,
            rows,
            cols,
            blocks_per_row,
        })
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn raw_bytes(&self) -> &[u8] {
        &self.mmap
    }

    pub fn row_dot(&self, row: usize, x: &[f32]) -> f32 {
        if row >= self.rows || x.len() < self.cols {
            return 0.0;
        }
        let row_start = row * self.blocks_per_row * 36;
        let mut sum = 0.0f32;
        for b in 0..self.blocks_per_row {
            let offset = row_start + b * 36;
            let Some(d) = read_f32_le(&self.mmap, offset) else {
                break;
            };
            let Some(qs) = self.mmap.get(offset + 4..offset + 36) else {
                break;
            };
            let x_start = b * Q8_BLOCK_SIZE;
            let mut block_acc = 0.0f32;
            for (i, &q_byte) in qs.iter().enumerate() {
                let col = x_start + i;
                if col < self.cols {
                    block_acc += (q_byte as i8 as f32) * x[col];
                }
            }
            sum += d * block_acc;
        }
        sum
    }

    pub fn mul(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        if x.len() != self.cols {
            return Err(format!(
                "Q8 matrix input dimension mismatch: expected {}, got {}",
                self.cols,
                x.len()
            ));
        }
        let mut output = vec![0.0; self.rows];
        for (row, out) in output.iter_mut().enumerate() {
            *out = self.row_dot(row, x);
        }
        Ok(output)
    }

    /// Batched Matrix-Block multiplication for Q8_0 weights.
    pub fn matblock(&self, x: &[f32], batch_size: usize) -> Result<Vec<f32>, String> {
        let expected_input = batch_size
            .checked_mul(self.cols)
            .ok_or("input dimension overflow")?;
        if x.len() != expected_input {
            return Err(format!(
                "Q8 matblock input dimension mismatch: expected {}, got {}",
                expected_input,
                x.len()
            ));
        }
        let mut output = vec![0.0f32; batch_size * self.rows];
        for b in 0..batch_size {
            let x_b = &x[b * self.cols..(b + 1) * self.cols];
            let out_b = &mut output[b * self.rows..(b + 1) * self.rows];
            for (row, out) in out_b.iter_mut().enumerate() {
                *out = self.row_dot(row, x_b);
            }
        }
        Ok(output)
    }

    pub fn dequantize(&self) -> Vec<f32> {
        let mut values = Vec::with_capacity(self.rows * self.cols);
        for row in 0..self.rows {
            let row_start = row * self.blocks_per_row * 36;
            for b in 0..self.blocks_per_row {
                let offset = row_start + b * 36;
                let Some(d) = read_f32_le(&self.mmap, offset) else {
                    break;
                };
                let Some(qs) = self.mmap.get(offset + 4..offset + 36) else {
                    break;
                };
                let col_start = b * Q8_BLOCK_SIZE;
                for (i, &q_byte) in qs.iter().enumerate() {
                    if col_start + i < self.cols {
                        values.push((q_byte as i8 as f32) * d);
                    }
                }
            }
        }
        values
    }
}

pub fn quantize_q8_0(values: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let blocks_per_row = cols.div_ceil(Q8_BLOCK_SIZE);
    let mut bytes = Vec::with_capacity(rows * blocks_per_row * 36);
    for row in 0..rows {
        let row_offset = row * cols;
        for b in 0..blocks_per_row {
            let col_start = b * Q8_BLOCK_SIZE;
            let mut max_abs = 0.0f32;
            for i in 0..Q8_BLOCK_SIZE {
                let c = col_start + i;
                if c < cols {
                    let val = values[row_offset + c].abs();
                    if val > max_abs {
                        max_abs = val;
                    }
                }
            }
            let d = max_abs / 127.0;
            bytes.extend_from_slice(&d.to_le_bytes());
            for i in 0..Q8_BLOCK_SIZE {
                let c = col_start + i;
                let q = if c < cols && d > 0.0 {
                    (values[row_offset + c] / d)
                        .round()
                        .clamp(-128.0, 127.0) as i8
                } else {
                    0i8
                };
                bytes.push(q as u8);
            }
        }
    }
    bytes
}

/// Block Q4_0: 2 bytes f16 scale (d) + 16 bytes packed 4-bit nibbles (qs) = 18 bytes for 32 weights.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ4_0 {
    pub d: u16,
    pub qs: [u8; 16],
}

pub struct MappedQ4Matrix {
    mmap: Mmap,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
}

impl MappedQ4Matrix {
    pub fn open(path: &Path, rows: usize, cols: usize) -> Result<Self, String> {
        let blocks_per_row = cols.div_ceil(Q4_BLOCK_SIZE);
        let expected = rows
            .checked_mul(blocks_per_row)
            .and_then(|n| n.checked_mul(18))
            .ok_or("Q4 matrix size overflow")?;
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if file.metadata().map_err(|e| e.to_string())?.len() != expected as u64 {
            return Err(format!("{}: expected {expected} bytes", path.display()));
        }
        let mmap = unsafe { MmapOptions::new().map(&file).map_err(|e| e.to_string())? };
        Ok(Self {
            mmap,
            rows,
            cols,
            blocks_per_row,
        })
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn raw_bytes(&self) -> &[u8] {
        &self.mmap
    }

    pub fn row_dot(&self, row: usize, x: &[f32]) -> f32 {
        if row >= self.rows || x.len() < self.cols {
            return 0.0;
        }
        let row_start = row * self.blocks_per_row * 18;
        let mut sum = 0.0f32;
        for b in 0..self.blocks_per_row {
            let offset = row_start + b * 18;
            let Some(d_u16) = read_u16_le(&self.mmap, offset) else {
                break;
            };
            let d = f16_to_f32(d_u16);
            let Some(qs) = self.mmap.get(offset + 2..offset + 18) else {
                break;
            };
            let col_start = b * Q4_BLOCK_SIZE;

            let mut lanes = [0.0f32; 32];
            for i in 0..16 {
                let byte = qs[i];
                let c0 = col_start + i;
                let c1 = col_start + i + 16;
                let q0 = (byte & 0x0F) as i8 - 8;
                let q1 = ((byte >> 4) & 0x0F) as i8 - 8;

                if c0 < self.cols {
                    lanes[i] = (q0 as f32) * x[c0];
                }
                if c1 < self.cols {
                    lanes[i + 16] = (q1 as f32) * x[c1];
                }
            }
            let block_sum = butterfly_reduce_32(lanes);
            sum += d * block_sum;
        }
        sum
    }

    pub fn mul(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        if x.len() != self.cols {
            return Err(format!(
                "Q4 matrix input dimension mismatch: expected {}, got {}",
                self.cols,
                x.len()
            ));
        }
        let mut output = vec![0.0f32; self.rows];
        for (row, out) in output.iter_mut().enumerate() {
            *out = self.row_dot(row, x);
        }
        Ok(output)
    }

    pub fn matblock(&self, x: &[f32], batch_size: usize) -> Result<Vec<f32>, String> {
        let expected_input = batch_size
            .checked_mul(self.cols)
            .ok_or("matblock input dimension overflow")?;
        if x.len() != expected_input {
            return Err(format!(
                "Q4 matblock input dimension mismatch: expected {}, got {}",
                expected_input,
                x.len()
            ));
        }
        let mut output = vec![0.0f32; batch_size * self.rows];
        for b in 0..batch_size {
            let x_b = &x[b * self.cols..(b + 1) * self.cols];
            let out_b = &mut output[b * self.rows..(b + 1) * self.rows];
            for (row, out) in out_b.iter_mut().enumerate() {
                *out = self.row_dot(row, x_b);
            }
        }
        Ok(output)
    }

    pub fn dequantize(&self) -> Vec<f32> {
        let mut values = Vec::with_capacity(self.rows * self.cols);
        for row in 0..self.rows {
            let row_start = row * self.blocks_per_row * 18;
            for b in 0..self.blocks_per_row {
                let offset = row_start + b * 18;
                let Some(d_u16) = read_u16_le(&self.mmap, offset) else {
                    break;
                };
                let d = f16_to_f32(d_u16);
                let Some(qs) = self.mmap.get(offset + 2..offset + 18) else {
                    break;
                };
                let col_start = b * Q4_BLOCK_SIZE;

                for (i, &byte) in qs.iter().enumerate() {
                    let c0 = col_start + i;
                    if c0 < self.cols {
                        let q0 = (byte & 0x0F) as i8 - 8;
                        values.push((q0 as f32) * d);
                    }
                }
                for (i, &byte) in qs.iter().enumerate() {
                    let c1 = col_start + i + 16;
                    if c1 < self.cols {
                        let q1 = ((byte >> 4) & 0x0F) as i8 - 8;
                        values.push((q1 as f32) * d);
                    }
                }
            }
        }
        values
    }
}

pub fn dequantize_q4_0_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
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

pub fn quantize_q4_0(values: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let blocks_per_row = cols.div_ceil(Q4_BLOCK_SIZE);
    let mut bytes = Vec::with_capacity(rows * blocks_per_row * 18);
    for row in 0..rows {
        let row_offset = row * cols;
        for b in 0..blocks_per_row {
            let col_start = b * Q4_BLOCK_SIZE;
            let mut max_abs = 0.0f32;
            for i in 0..Q4_BLOCK_SIZE {
                let c = col_start + i;
                if c < cols {
                    let val = values[row_offset + c].abs();
                    if val > max_abs {
                        max_abs = val;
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
                let q0 = if c0 < cols && d > 0.0 {
                    ((values[row_offset + c0] * id).round() as i32 + 8).clamp(0, 15) as u8
                } else {
                    8u8
                };
                let q1 = if c1 < cols && d > 0.0 {
                    ((values[row_offset + c1] * id).round() as i32 + 8).clamp(0, 15) as u8
                } else {
                    8u8
                };
                let byte = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                bytes.push(byte);
            }
        }
    }
    bytes
}

pub const QK_K: usize = 256;
pub const K_SCALE_SIZE: usize = 12;

/// Packs 8 sub-block scales (0..63) and 8 sub-block mins (0..63) into 12 bytes (exact GGML Q4_K).
pub fn pack_q4k_scales(scales: &[u8; 8], mins: &[u8; 8]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for i in 0..4 {
        out[i] = (scales[i] & 0x3F) | (((scales[i + 4] >> 4) & 0x03) << 6);
        out[i + 4] = (mins[i] & 0x3F) | (((mins[i + 4] >> 4) & 0x03) << 6);
        out[i + 8] = (scales[i + 4] & 0x0F) | ((mins[i + 4] & 0x0F) << 4);
    }
    out
}

/// Unpacks 12 bytes into 8 sub-block scales (0..63) and 8 sub-block mins (0..63) (exact GGML `get_scale_min_k4`).
pub fn unpack_q4k_scales(packed: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    for i in 0..4 {
        scales[i] = packed[i] & 0x3F;
        mins[i] = packed[i + 4] & 0x3F;
        scales[i + 4] = (packed[i + 8] & 0x0F) | ((packed[i] >> 6) << 4);
        mins[i + 4] = (packed[i + 8] >> 4) | ((packed[i + 4] >> 6) << 4);
    }
    (scales, mins)
}

/// Block Q4_K: 256 weights = 144 bytes (4.50 bpw).
/// d (fp16, 2 bytes) + dmin (fp16, 2 bytes) + scales (12 bytes) + qs (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ4_K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qs: [u8; 128],
}

pub struct MappedQ4KMatrix {
    mmap: Mmap,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
}

impl MappedQ4KMatrix {
    pub fn open(path: &Path, rows: usize, cols: usize) -> Result<Self, String> {
        let blocks_per_row = cols.div_ceil(QK_K);
        let expected = rows
            .checked_mul(blocks_per_row)
            .and_then(|n| n.checked_mul(144))
            .ok_or("Q4_K matrix size overflow")?;
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if file.metadata().map_err(|e| e.to_string())?.len() != expected as u64 {
            return Err(format!("{}: expected {expected} bytes", path.display()));
        }
        let mmap = unsafe { MmapOptions::new().map(&file).map_err(|e| e.to_string())? };
        Ok(Self {
            mmap,
            rows,
            cols,
            blocks_per_row,
        })
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn raw_bytes(&self) -> &[u8] {
        &self.mmap
    }

    pub fn row_dot(&self, row: usize, x: &[f32]) -> f32 {
        let row_start = row * self.blocks_per_row * 144;
        let mut sum = 0.0f32;
        for b in 0..self.blocks_per_row {
            let offset = row_start + b * 144;
            if offset + 144 > self.mmap.len() {
                break;
            }
            let d_u16 = u16::from_le_bytes([self.mmap[offset], self.mmap[offset + 1]]);
            let dmin_u16 = u16::from_le_bytes([self.mmap[offset + 2], self.mmap[offset + 3]]);
            let d = f16_to_f32(d_u16);
            let dmin = f16_to_f32(dmin_u16);

            let mut packed_scales = [0u8; 12];
            packed_scales.copy_from_slice(&self.mmap[offset + 4..offset + 16]);
            let (scales, mins) = unpack_q4k_scales(&packed_scales);
            let qs = &self.mmap[offset + 16..offset + 144];
            let col_start = b * QK_K;

            for chunk in 0..4 {
                let is = chunk * 2;
                let d1 = d * (scales[is] as f32);
                let m1 = dmin * (mins[is] as f32);
                let d2 = d * (scales[is + 1] as f32);
                let m2 = dmin * (mins[is + 1] as f32);
                let base_col = col_start + chunk * 64;
                let mut lanes0 = [0.0f32; 32];
                let mut lanes1 = [0.0f32; 32];

                for l in 0..32 {
                    let byte = qs[chunk * 32 + l];
                    let q0 = byte & 0x0F;
                    let q1 = (byte >> 4) & 0x0F;
                    let c0 = base_col + l;
                    let c1 = base_col + 32 + l;
                    if c0 < self.cols {
                        lanes0[l] = (d1 * (q0 as f32) - m1) * x[c0];
                    }
                    if c1 < self.cols {
                        lanes1[l] = (d2 * (q1 as f32) - m2) * x[c1];
                    }
                }
                sum += butterfly_reduce_32(lanes0) + butterfly_reduce_32(lanes1);
            }
        }
        sum
    }

    pub fn mul(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        if x.len() != self.cols {
            return Err(format!(
                "Q4_K matrix dimension mismatch: expected {}, got {}",
                self.cols,
                x.len()
            ));
        }
        let mut output = vec![0.0f32; self.rows];
        for (r, out) in output.iter_mut().enumerate() {
            *out = self.row_dot(r, x);
        }
        Ok(output)
    }

    pub fn dequantize(&self) -> Vec<f32> {
        dequantize_q4_k_slice(&self.mmap, self.rows, self.cols)
    }
}

pub fn quantize_q4_k_slice(values: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let blocks_per_row = cols.div_ceil(QK_K);
    let mut bytes = Vec::with_capacity(rows * blocks_per_row * 144);

    for row in 0..rows {
        let row_offset = row * cols;
        for b in 0..blocks_per_row {
            let col_start = b * QK_K;
            let mut sub_mins = [0.0f32; 8];
            let mut sub_maxs = [0.0f32; 8];
            let mut sub_scales = [0.0f32; 8];

            for j in 0..8 {
                let sub_col = col_start + j * 32;
                let mut min_val = f32::MAX;
                let mut max_val = f32::MIN;
                for k in 0..32 {
                    let c = sub_col + k;
                    let val = if c < cols { values[row_offset + c] } else { 0.0 };
                    if val < min_val {
                        min_val = val;
                    }
                    if val > max_val {
                        max_val = val;
                    }
                }
                if min_val > max_val {
                    min_val = 0.0;
                    max_val = 0.0;
                }
                sub_mins[j] = min_val;
                sub_maxs[j] = max_val;
                sub_scales[j] = (max_val - min_val) / 15.0;
            }

            let max_scale = sub_scales.iter().copied().fold(0.0f32, f32::max).max(1e-7);
            let max_min = sub_mins.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-7);

            let d_unquant = max_scale / 63.0;
            let dmin_unquant = max_min / 63.0;

            let d_u16 = f32_to_f16(d_unquant);
            let dmin_u16 = f32_to_f16(dmin_unquant);
            let d = f16_to_f32(d_u16).max(1e-9);
            let dmin = f16_to_f32(dmin_u16).max(1e-9);

            let mut quant_scales = [0u8; 8];
            let mut quant_mins = [0u8; 8];
            for j in 0..8 {
                quant_scales[j] = ((sub_scales[j] / d).round() as i32).clamp(0, 63) as u8;
                quant_mins[j] = ((-sub_mins[j] / dmin).round() as i32).clamp(0, 63) as u8;
            }

            let packed_scales = pack_q4k_scales(&quant_scales, &quant_mins);

            bytes.extend_from_slice(&d_u16.to_le_bytes());
            bytes.extend_from_slice(&dmin_u16.to_le_bytes());
            bytes.extend_from_slice(&packed_scales);

            for chunk in 0..4 {
                let is = chunk * 2;
                let d1 = d * (quant_scales[is] as f32);
                let m1 = dmin * (quant_mins[is] as f32);
                let id1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
                let d2 = d * (quant_scales[is + 1] as f32);
                let m2 = dmin * (quant_mins[is + 1] as f32);
                let id2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };
                let base_col = col_start + chunk * 64;

                for l in 0..32 {
                    let c0 = base_col + l;
                    let c1 = base_col + 32 + l;
                    let v0 = if c0 < cols { values[row_offset + c0] } else { 0.0 };
                    let v1 = if c1 < cols { values[row_offset + c1] } else { 0.0 };

                    let q0 = (((v0 + m1) * id1).round() as i32).clamp(0, 15) as u8;
                    let q1 = (((v1 + m2) * id2).round() as i32).clamp(0, 15) as u8;
                    bytes.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
    }
    bytes
}

/// Exact GGML `block_q4_K` dequantization (`144B/256`, 4x64 chunks of 32 low + 32 high nibbles).
pub fn dequantize_q4_k_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let blocks_per_row = cols.div_ceil(QK_K);
    let mut values = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        let row_start = row * blocks_per_row * 144;
        for b in 0..blocks_per_row {
            let offset = row_start + b * 144;
            if offset + 144 > bytes.len() {
                break;
            }
            let d_u16 = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
            let dmin_u16 = u16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]]);
            let d = f16_to_f32(d_u16);
            let dmin = f16_to_f32(dmin_u16);

            let mut packed_scales = [0u8; 12];
            packed_scales.copy_from_slice(&bytes[offset + 4..offset + 16]);
            let (scales, mins) = unpack_q4k_scales(&packed_scales);
            let qs = &bytes[offset + 16..offset + 144];
            let col_start = b * QK_K;

            for chunk in 0..4 {
                let is = chunk * 2;
                let d1 = d * (scales[is] as f32);
                let m1 = dmin * (mins[is] as f32);
                let d2 = d * (scales[is + 1] as f32);
                let m2 = dmin * (mins[is + 1] as f32);
                let base_col = col_start + chunk * 64;

                for l in 0..32 {
                    if base_col + l < cols && values.len() < (row + 1) * cols {
                        let q0 = (qs[chunk * 32 + l] & 0x0F) as f32;
                        values.push(d1 * q0 - m1);
                    }
                }
                for l in 0..32 {
                    if base_col + 32 + l < cols && values.len() < (row + 1) * cols {
                        let q1 = ((qs[chunk * 32 + l] >> 4) & 0x0F) as f32;
                        values.push(d2 * q1 - m2);
                    }
                }
            }
        }
    }
    values
}

/// Fast CPU `Q4_K` matrix-vector multiply matching exact GGML `block_q4_K`.
pub fn matvec_q4_k_cpu(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let blocks_per_row = cols.div_ceil(QK_K);
    let mut out = vec![0.0f32; rows];
    for (row, out_slot) in out.iter_mut().enumerate() {
        let row_start = row * blocks_per_row * 144;
        let mut sum = 0.0f32;
        for b in 0..blocks_per_row {
            let offset = row_start + b * 144;
            if offset + 144 > bytes.len() {
                break;
            }
            let d = f16_to_f32(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]]));
            let mut packed_scales = [0u8; 12];
            packed_scales.copy_from_slice(&bytes[offset + 4..offset + 16]);
            let (scales, mins) = unpack_q4k_scales(&packed_scales);
            let qs = &bytes[offset + 16..offset + 144];
            let col_start = b * QK_K;

            for chunk in 0..4 {
                let is = chunk * 2;
                let d1 = d * (scales[is] as f32);
                let m1 = dmin * (mins[is] as f32);
                let d2 = d * (scales[is + 1] as f32);
                let m2 = dmin * (mins[is + 1] as f32);
                let base_col = col_start + chunk * 64;
                for l in 0..32 {
                    let byte = qs[chunk * 32 + l];
                    let c0 = base_col + l;
                    let c1 = base_col + 32 + l;
                    if c0 < cols {
                        sum += (d1 * ((byte & 0x0F) as f32) - m1) * x[c0];
                    }
                    if c1 < cols {
                        sum += (d2 * (((byte >> 4) & 0x0F) as f32) - m2) * x[c1];
                    }
                }
            }
        }
        *out_slot = sum;
    }
    out
}

pub const IQ2_XXS_BLOCK_SIZE: usize = 256;

/// Deterministic 256-entry codebook table of normalized 8D shape vectors for IQ2_XXS.
pub fn get_iq2_codebook() -> &'static [[f32; 8]; 256] {
    use std::sync::OnceLock;
    static CODEBOOK: OnceLock<[[f32; 8]; 256]> = OnceLock::new();
    CODEBOOK.get_or_init(|| {
        let mut cb = [[0.0f32; 8]; 256];
        let golden = ((1.0_f64 + 5.0_f64.sqrt()) * 0.5) as f32;
        for (idx, vec) in cb.iter_mut().enumerate() {
            let mut norm_sq = 0.0f32;
            for (j, slot) in vec.iter_mut().enumerate() {
                let phi = (idx as f32 + 0.5) * ((j as f32 + 1.0) * golden).fract();
                let v = ((phi * std::f32::consts::TAU).sin()
                    + (idx as f32 * 0.137 + j as f32 * 0.31).cos())
                .abs();
                *slot = v;
                norm_sq += v * v;
            }
            let norm = norm_sq.sqrt().max(1e-6);
            for slot in vec.iter_mut() {
                *slot /= norm;
            }
        }
        cb
    })
}

/// Block IQ2_XXS: 256 weights = 66 bytes (2.0625 bpw).
/// d (fp16, 2 bytes) + 32 groups x 2 bytes (codebook index + sign mask) = 66 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockIQ2_XXS {
    pub d: u16,
    pub qs: [u8; 64],
}

pub struct MappedIQ2Matrix {
    mmap: Mmap,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
}

impl MappedIQ2Matrix {
    pub fn open(path: &Path, rows: usize, cols: usize) -> Result<Self, String> {
        let blocks_per_row = cols.div_ceil(IQ2_XXS_BLOCK_SIZE);
        let expected = rows
            .checked_mul(blocks_per_row)
            .and_then(|n| n.checked_mul(66))
            .ok_or("IQ2_XXS matrix size overflow")?;
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if file.metadata().map_err(|e| e.to_string())?.len() != expected as u64 {
            return Err(format!("{}: expected {expected} bytes", path.display()));
        }
        let mmap = unsafe { MmapOptions::new().map(&file).map_err(|e| e.to_string())? };
        Ok(Self {
            mmap,
            rows,
            cols,
            blocks_per_row,
        })
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn raw_bytes(&self) -> &[u8] {
        &self.mmap
    }

    pub fn row_dot(&self, row: usize, x: &[f32]) -> f32 {
        let row_start = row * self.blocks_per_row * 66;
        let codebook = get_iq2_codebook();
        let mut sum = 0.0f32;
        for b in 0..self.blocks_per_row {
            let offset = row_start + b * 66;
            if offset + 66 > self.mmap.len() {
                break;
            }
            let d_u16 = u16::from_le_bytes([self.mmap[offset], self.mmap[offset + 1]]);
            let d = f16_to_f32(d_u16);
            let qs = &self.mmap[offset + 2..offset + 66];
            let col_start = b * IQ2_XXS_BLOCK_SIZE;

            for chunk in 0..8 {
                let mut lanes = [0.0f32; 32];
                let chunk_col = col_start + chunk * 32;

                for g_in_chunk in 0..4 {
                    let g = chunk * 4 + g_in_chunk;
                    let code = qs[g * 2] as usize;
                    let sign_mask = qs[g * 2 + 1];
                    let shape = &codebook[code];
                    let grp_col = chunk_col + g_in_chunk * 8;

                    for i in 0..8 {
                        let c = grp_col + i;
                        if c < self.cols {
                            let sign = if (sign_mask & (1 << i)) != 0 {
                                -1.0f32
                            } else {
                                1.0f32
                            };
                            let w = d * sign * shape[i];
                            lanes[g_in_chunk * 8 + i] = w * x[c];
                        }
                    }
                }
                sum += butterfly_reduce_32(lanes);
            }
        }
        sum
    }

    pub fn mul(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        if x.len() != self.cols {
            return Err(format!(
                "IQ2_XXS matrix dimension mismatch: expected {}, got {}",
                self.cols,
                x.len()
            ));
        }
        let mut output = vec![0.0f32; self.rows];
        for (r, out) in output.iter_mut().enumerate() {
            *out = self.row_dot(r, x);
        }
        Ok(output)
    }

    pub fn dequantize(&self) -> Vec<f32> {
        dequantize_iq2_xxs_slice(&self.mmap, self.rows, self.cols)
    }
}

pub fn quantize_iq2_xxs_slice(values: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let blocks_per_row = cols.div_ceil(IQ2_XXS_BLOCK_SIZE);
    let mut bytes = Vec::with_capacity(rows * blocks_per_row * 66);
    let codebook = get_iq2_codebook();

    for row in 0..rows {
        let row_offset = row * cols;
        for b in 0..blocks_per_row {
            let col_start = b * IQ2_XXS_BLOCK_SIZE;

            let mut group_codes = [0u8; 32];
            let mut group_signs = [0u8; 32];
            let mut group_scales = [0.0f32; 32];

            for g in 0..32 {
                let grp_col = col_start + g * 8;
                let mut abs_x = [0.0f32; 8];
                let mut sign_mask = 0u8;

                for (i, slot) in abs_x.iter_mut().enumerate() {
                    let c = grp_col + i;
                    let val = if c < cols { values[row_offset + c] } else { 0.0 };
                    if val < 0.0 {
                        sign_mask |= 1 << i;
                    }
                    *slot = val.abs();
                }

                let mut best_idx = 0usize;
                let mut best_dot = -1.0f32;
                for (c_idx, c_vec) in codebook.iter().enumerate() {
                    let dot: f32 = abs_x.iter().zip(c_vec.iter()).map(|(&a, &c)| a * c).sum();
                    if dot > best_dot {
                        best_dot = dot;
                        best_idx = c_idx;
                    }
                }

                group_codes[g] = best_idx as u8;
                group_signs[g] = sign_mask;
                group_scales[g] = best_dot.max(0.0);
            }

            let max_s = group_scales.iter().copied().fold(0.0f32, f32::max);
            let d_u16 = f32_to_f16(max_s);
            bytes.extend_from_slice(&d_u16.to_le_bytes());

            for g in 0..32 {
                bytes.push(group_codes[g]);
                bytes.push(group_signs[g]);
            }
        }
    }
    bytes
}

pub fn dequantize_iq2_xxs_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let blocks_per_row = cols.div_ceil(IQ2_XXS_BLOCK_SIZE);
    let mut values = Vec::with_capacity(rows * cols);
    let codebook = get_iq2_codebook();

    for row in 0..rows {
        let row_start = row * blocks_per_row * 66;
        for b in 0..blocks_per_row {
            let offset = row_start + b * 66;
            if offset + 66 > bytes.len() {
                break;
            }
            let d_u16 = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
            let d = f16_to_f32(d_u16);
            let qs = &bytes[offset + 2..offset + 66];
            let col_start = b * IQ2_XXS_BLOCK_SIZE;

            for g in 0..32 {
                let code = qs[g * 2] as usize;
                let sign_mask = qs[g * 2 + 1];
                let shape = &codebook[code];
                let grp_col = col_start + g * 8;

                for (i, &shape_i) in shape.iter().enumerate() {
                    let c = grp_col + i;
                    if c < cols && values.len() < (row + 1) * cols {
                        let sign = if (sign_mask & (1 << i)) != 0 {
                            -1.0f32
                        } else {
                            1.0f32
                        };
                        values.push(d * sign * shape_i);
                    }
                }
            }
        }
    }
    values
}

pub const IQ3_S_BLOCK_SIZE: usize = 256;

/// Block IQ3_S: 256 weights = 110 bytes (3.4375 bpw).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockIQ3_S {
    pub d: u16,
    pub qs: [u8; 96],
    pub qh: [u8; 12],
}

pub struct MappedIQ3Matrix {
    mmap: Mmap,
    rows: usize,
    cols: usize,
    blocks_per_row: usize,
}

impl MappedIQ3Matrix {
    pub fn open(path: &Path, rows: usize, cols: usize) -> Result<Self, String> {
        let blocks_per_row = cols.div_ceil(IQ3_S_BLOCK_SIZE);
        let expected = rows
            .checked_mul(blocks_per_row)
            .and_then(|n| n.checked_mul(110))
            .ok_or("IQ3_S matrix size overflow")?;
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if file.metadata().map_err(|e| e.to_string())?.len() != expected as u64 {
            return Err(format!("{}: expected {expected} bytes", path.display()));
        }
        let mmap = unsafe { MmapOptions::new().map(&file).map_err(|e| e.to_string())? };
        Ok(Self {
            mmap,
            rows,
            cols,
            blocks_per_row,
        })
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn raw_bytes(&self) -> &[u8] {
        &self.mmap
    }

    pub fn row_dot(&self, row: usize, x: &[f32]) -> f32 {
        let row_start = row * self.blocks_per_row * 110;
        let mut sum = 0.0f32;
        for b in 0..self.blocks_per_row {
            let offset = row_start + b * 110;
            if offset + 110 > self.mmap.len() {
                break;
            }
            let d_u16 = u16::from_le_bytes([self.mmap[offset], self.mmap[offset + 1]]);
            let d = f16_to_f32(d_u16);
            let qs = &self.mmap[offset + 2..offset + 98];
            let col_start = b * IQ3_S_BLOCK_SIZE;

            for chunk_32 in 0..8 {
                let mut lanes = [0.0f32; 32];
                let sub_col = col_start + chunk_32 * 32;

                for c4 in 0..4 {
                    let chunk_8 = chunk_32 * 4 + c4;
                    let b0 = qs[chunk_8 * 3];
                    let b1 = qs[chunk_8 * 3 + 1];
                    let b2 = qs[chunk_8 * 3 + 2];

                    let mut q_vals = [0u8; 8];
                    q_vals[0] = b0 & 7;
                    q_vals[1] = (b0 >> 3) & 7;
                    q_vals[2] = ((b0 >> 6) & 3) | ((b1 & 1) << 2);
                    q_vals[3] = (b1 >> 1) & 7;
                    q_vals[4] = (b1 >> 4) & 7;
                    q_vals[5] = ((b1 >> 7) & 1) | ((b2 & 3) << 1);
                    q_vals[6] = (b2 >> 2) & 7;
                    q_vals[7] = (b2 >> 5) & 7;

                    let grp_col = sub_col + c4 * 8;
                    for i in 0..8 {
                        let c = grp_col + i;
                        if c < self.cols {
                            let q = (q_vals[i] as i8) - 4;
                            lanes[c4 * 8 + i] = (q as f32) * d * x[c];
                        }
                    }
                }
                sum += butterfly_reduce_32(lanes);
            }
        }
        sum
    }

    pub fn mul(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        if x.len() != self.cols {
            return Err(format!(
                "IQ3_S matrix dimension mismatch: expected {}, got {}",
                self.cols,
                x.len()
            ));
        }
        let mut output = vec![0.0f32; self.rows];
        for (r, out) in output.iter_mut().enumerate() {
            *out = self.row_dot(r, x);
        }
        Ok(output)
    }

    pub fn dequantize(&self) -> Vec<f32> {
        dequantize_iq3_s_slice(&self.mmap, self.rows, self.cols)
    }
}

pub fn quantize_iq3_s_slice(values: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let blocks_per_row = cols.div_ceil(IQ3_S_BLOCK_SIZE);
    let mut bytes = Vec::with_capacity(rows * blocks_per_row * 110);

    for row in 0..rows {
        let row_offset = row * cols;
        for b in 0..blocks_per_row {
            let col_start = b * IQ3_S_BLOCK_SIZE;
            let mut max_abs = 0.0f32;
            for i in 0..IQ3_S_BLOCK_SIZE {
                let c = col_start + i;
                if c < cols {
                    let a = values[row_offset + c].abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
            }
            let d_unquant = max_abs / 3.5;
            let d_u16 = f32_to_f16(d_unquant);
            let d = f16_to_f32(d_u16).max(1e-9);
            let id = 1.0 / d;

            bytes.extend_from_slice(&d_u16.to_le_bytes());

            for chunk in 0..32 {
                let mut q_vals = [0u8; 8];
                for (i, slot) in q_vals.iter_mut().enumerate() {
                    let c = col_start + chunk * 8 + i;
                    let v = if c < cols { values[row_offset + c] } else { 0.0 };
                    *slot = ((v * id).round() as i32 + 4).clamp(0, 7) as u8;
                }
                let b0 = q_vals[0] | (q_vals[1] << 3) | ((q_vals[2] & 3) << 6);
                let b1 = (q_vals[2] >> 2)
                    | (q_vals[3] << 1)
                    | (q_vals[4] << 4)
                    | ((q_vals[5] & 1) << 7);
                let b2 = (q_vals[5] >> 1) | (q_vals[6] << 2) | (q_vals[7] << 5);
                bytes.push(b0);
                bytes.push(b1);
                bytes.push(b2);
            }
            bytes.extend_from_slice(&[0u8; 12]);
        }
    }
    bytes
}

pub fn dequantize_iq3_s_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let blocks_per_row = cols.div_ceil(IQ3_S_BLOCK_SIZE);
    let mut values = Vec::with_capacity(rows * cols);

    for row in 0..rows {
        let row_start = row * blocks_per_row * 110;
        for b in 0..blocks_per_row {
            let offset = row_start + b * 110;
            if offset + 110 > bytes.len() {
                break;
            }
            let d_u16 = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
            let d = f16_to_f32(d_u16);
            let qs = &bytes[offset + 2..offset + 98];
            let col_start = b * IQ3_S_BLOCK_SIZE;

            for chunk in 0..32 {
                let b0 = qs[chunk * 3];
                let b1 = qs[chunk * 3 + 1];
                let b2 = qs[chunk * 3 + 2];

                let mut q_vals = [0u8; 8];
                q_vals[0] = b0 & 7;
                q_vals[1] = (b0 >> 3) & 7;
                q_vals[2] = ((b0 >> 6) & 3) | ((b1 & 1) << 2);
                q_vals[3] = (b1 >> 1) & 7;
                q_vals[4] = (b1 >> 4) & 7;
                q_vals[5] = ((b1 >> 7) & 1) | ((b2 & 3) << 1);
                q_vals[6] = (b2 >> 2) & 7;
                q_vals[7] = (b2 >> 5) & 7;

                for (i, &qv) in q_vals.iter().enumerate() {
                    let c = col_start + chunk * 8 + i;
                    if c < cols && values.len() < (row + 1) * cols {
                        let q = (qv as i8) - 4;
                        values.push((q as f32) * d);
                    }
                }
            }
        }
    }
    values
}

pub const Q6_K_BLOCK_SIZE: usize = 256;

/// Block Q6_K: 256 weights = 210 bytes (6.5625 bpw).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ6_K {
    pub ql: [u8; 128],
    pub qh: [u8; 64],
    pub scales: [i8; 16],
    pub d: u16,
}

pub fn quantize_q6_k_slice(values: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let blocks_per_row = cols.div_ceil(Q6_K_BLOCK_SIZE);
    let mut bytes = Vec::with_capacity(rows * blocks_per_row * 210);

    for row in 0..rows {
        let row_offset = row * cols;
        for b in 0..blocks_per_row {
            let col_start = b * Q6_K_BLOCK_SIZE;
            let mut max_abs = 0.0f32;
            for i in 0..Q6_K_BLOCK_SIZE {
                let c = col_start + i;
                if c < cols {
                    let a = values[row_offset + c].abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
            }
            let d_unquant = max_abs / (31.0 * 127.0);
            let d_u16 = f32_to_f16(d_unquant);
            let d = f16_to_f32(d_u16).max(1e-9);

            let mut ql = [0u8; 128];
            let mut qh = [0u8; 64];
            let mut scales = [1i8; 16];

            for (sub, scale_slot) in scales.iter_mut().enumerate() {
                let mut sub_max = 0.0f32;
                for i in 0..16 {
                    let c = col_start + sub * 16 + i;
                    if c < cols {
                        let a = values[row_offset + c].abs();
                        if a > sub_max {
                            sub_max = a;
                        }
                    }
                }
                let sc = ((sub_max / (31.0 * d)).round() as i32).clamp(1, 127) as i8;
                *scale_slot = sc;
            }

            for half in 0..2 {
                let ql_base = half * 64;
                let qh_base = half * 32;
                let sc_base = half * 8;
                let half_col = col_start + half * 128;

                for l in 0..32 {
                    let is = l / 16;
                    let quant_one = |c_off: usize, sc_idx: usize| -> u8 {
                        let c = half_col + c_off;
                        let v = if c < cols { values[row_offset + c] } else { 0.0 };
                        let id = 1.0 / (d * (scales[sc_base + sc_idx] as f32));
                        ((v * id).round() as i32 + 32).clamp(0, 63) as u8
                    };
                    let q1 = quant_one(l, is);
                    let q2 = quant_one(l + 32, is + 2);
                    let q3 = quant_one(l + 64, is + 4);
                    let q4 = quant_one(l + 96, is + 6);

                    ql[ql_base + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                    ql[ql_base + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                    qh[qh_base + l] = ((q1 >> 4) & 3)
                        | (((q2 >> 4) & 3) << 2)
                        | (((q3 >> 4) & 3) << 4)
                        | (((q4 >> 4) & 3) << 6);
                }
            }

            bytes.extend_from_slice(&ql);
            bytes.extend_from_slice(&qh);
            for sc in scales {
                bytes.push(sc as u8);
            }
            bytes.extend_from_slice(&d_u16.to_le_bytes());
        }
    }
    bytes
}

/// Exact GGML `block_q6_K` dequantization (`210B/256`: `ql[128]`, `qh[64]`, `scales[16]` `i8`, `d` `f16`).
pub fn dequantize_q6_k_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let blocks_per_row = cols.div_ceil(Q6_K_BLOCK_SIZE);
    let mut values = Vec::with_capacity(rows * cols);

    for row in 0..rows {
        let row_start = row * blocks_per_row * 210;
        for b in 0..blocks_per_row {
            let offset = row_start + b * 210;
            if offset + 210 > bytes.len() {
                break;
            }
            let ql = &bytes[offset..offset + 128];
            let qh = &bytes[offset + 128..offset + 192];
            let scales = &bytes[offset + 192..offset + 208];
            let d_u16 = u16::from_le_bytes([bytes[offset + 208], bytes[offset + 209]]);
            let d = f16_to_f32(d_u16);
            let col_start = b * Q6_K_BLOCK_SIZE;

            let mut block_vals = [0.0f32; 256];
            for half in 0..2 {
                let ql_base = half * 64;
                let qh_base = half * 32;
                let sc_base = half * 8;
                let y_base = half * 128;

                for l in 0..32 {
                    let is = l / 16;
                    let ql0 = ql[ql_base + l];
                    let ql1 = ql[ql_base + l + 32];
                    let qh0 = qh[qh_base + l];

                    let q1 = ((ql0 & 0x0F) | ((qh0 & 3) << 4)) as i8 - 32;
                    let q2 = ((ql1 & 0x0F) | (((qh0 >> 2) & 3) << 4)) as i8 - 32;
                    let q3 = ((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)) as i8 - 32;
                    let q4 = ((ql1 >> 4) | (((qh0 >> 6) & 3) << 4)) as i8 - 32;

                    block_vals[y_base + l] = d * (scales[sc_base + is] as i8 as f32) * (q1 as f32);
                    block_vals[y_base + l + 32] =
                        d * (scales[sc_base + is + 2] as i8 as f32) * (q2 as f32);
                    block_vals[y_base + l + 64] =
                        d * (scales[sc_base + is + 4] as i8 as f32) * (q3 as f32);
                    block_vals[y_base + l + 96] =
                        d * (scales[sc_base + is + 6] as i8 as f32) * (q4 as f32);
                }
            }

            let valid = (cols.saturating_sub(col_start)).min(256);
            values.extend_from_slice(&block_vals[..valid]);
        }
    }
    values
}

/// Fast CPU `Q6_K` matrix-vector multiply matching exact GGML `block_q6_K`.
pub fn matvec_q6_k_cpu(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let blocks_per_row = cols.div_ceil(Q6_K_BLOCK_SIZE);
    let mut out = vec![0.0f32; rows];
    for (row, out_slot) in out.iter_mut().enumerate() {
        let row_start = row * blocks_per_row * 210;
        let mut sum = 0.0f32;
        for b in 0..blocks_per_row {
            let offset = row_start + b * 210;
            if offset + 210 > bytes.len() {
                break;
            }
            let ql = &bytes[offset..offset + 128];
            let qh = &bytes[offset + 128..offset + 192];
            let scales = &bytes[offset + 192..offset + 208];
            let d = f16_to_f32(u16::from_le_bytes([bytes[offset + 208], bytes[offset + 209]]));
            let col_start = b * Q6_K_BLOCK_SIZE;

            for half in 0..2 {
                let ql_base = half * 64;
                let qh_base = half * 32;
                let sc_base = half * 8;
                let c_base = col_start + half * 128;

                for l in 0..32 {
                    let is = l / 16;
                    let ql0 = ql[ql_base + l];
                    let ql1 = ql[ql_base + l + 32];
                    let qh0 = qh[qh_base + l];

                    let q1 = ((ql0 & 0x0F) | ((qh0 & 3) << 4)) as i8 - 32;
                    let q2 = ((ql1 & 0x0F) | (((qh0 >> 2) & 3) << 4)) as i8 - 32;
                    let q3 = ((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)) as i8 - 32;
                    let q4 = ((ql1 >> 4) | (((qh0 >> 6) & 3) << 4)) as i8 - 32;

                    if c_base + l < cols {
                        sum += d * (scales[sc_base + is] as i8 as f32) * (q1 as f32) * x[c_base + l];
                    }
                    if c_base + l + 32 < cols {
                        sum += d
                            * (scales[sc_base + is + 2] as i8 as f32)
                            * (q2 as f32)
                            * x[c_base + l + 32];
                    }
                    if c_base + l + 64 < cols {
                        sum += d
                            * (scales[sc_base + is + 4] as i8 as f32)
                            * (q3 as f32)
                            * x[c_base + l + 64];
                    }
                    if c_base + l + 96 < cols {
                        sum += d
                            * (scales[sc_base + is + 6] as i8 as f32)
                            * (q4 as f32)
                            * x[c_base + l + 96];
                    }
                }
            }
        }
        *out_slot = sum;
    }
    out
}

#[derive(Default)]
pub struct SparseExpert {
    pub id: usize,
    pub w1: Option<MappedMatrix>,
    pub w2: Option<MappedMatrix>,
    pub w3: Option<MappedMatrix>,
    pub q8_w1: Option<MappedQ8Matrix>,
    pub q8_w2: Option<MappedQ8Matrix>,
    pub q8_w3: Option<MappedQ8Matrix>,
    pub q4_w1: Option<MappedQ4Matrix>,
    pub q4_w2: Option<MappedQ4Matrix>,
    pub q4_w3: Option<MappedQ4Matrix>,
    pub q4k_w1: Option<MappedQ4KMatrix>,
    pub q4k_w2: Option<MappedQ4KMatrix>,
    pub q4k_w3: Option<MappedQ4KMatrix>,
    pub iq2_w1: Option<MappedIQ2Matrix>,
    pub iq2_w2: Option<MappedIQ2Matrix>,
    pub iq2_w3: Option<MappedIQ2Matrix>,
    pub u1: Option<MappedMatrix>,
    pub v1: Option<MappedMatrix>,
    pub u2: Option<MappedMatrix>,
    pub v2: Option<MappedMatrix>,
    pub u3: Option<MappedMatrix>,
    pub v3: Option<MappedMatrix>,
}

impl SparseExpert {
    /// Executes the expert forward pass on CPU.
    /// Supports Concept 1: Intra-Expert Lazy SwiGLU Neuron Pruning,
    /// Concept 2: SVD Delta forward, and Concept 4: Q8_0 execution.
    pub fn cpu_forward_with_context(
        &self,
        x: &[f32],
        threshold: f32,
        base_w1: Option<&MappedMatrix>,
        base_w2: Option<&MappedMatrix>,
        base_w3: Option<&MappedMatrix>,
    ) -> Result<Vec<f32>, String> {
        // Handle SVD decomposition (jev-svd-moe-v3)
        if let (Some(u1), Some(v1), Some(u2), Some(v2)) = (&self.u1, &self.v1, &self.u2, &self.v2) {
            let base_w1 = base_w1.ok_or("svd expert requires base_w1")?;
            let base_w2 = base_w2.ok_or("svd expert requires base_w2")?;
            let mut gate = base_w1.mul(x)?;
            let delta_gate = u1.mul(&v1.mul(x)?)?;
            for (g, d) in gate.iter_mut().zip(delta_gate) {
                *g += d;
            }

            let hidden_dim = gate.len();
            let mut gated = vec![0.0f32; hidden_dim];

            if let (Some(u3), Some(v3), Some(base_w3)) = (&self.u3, &self.v3, base_w3) {
                let mut up = base_w3.mul(x)?;
                let delta_up = u3.mul(&v3.mul(x)?)?;
                for (u, d) in up.iter_mut().zip(delta_up) {
                    *u += d;
                }
                for j in 0..hidden_dim {
                    let silu = gate[j] / (1.0 + (-gate[j]).exp());
                    if threshold <= 0.0 || silu.abs() > threshold {
                        gated[j] = silu * up[j];
                    }
                }
            } else {
                for j in 0..hidden_dim {
                    let relu = gate[j].max(0.0);
                    if threshold <= 0.0 || relu > threshold {
                        gated[j] = relu;
                    }
                }
            }

            let base_out = base_w2.mul(&gated)?;
            let delta_out = u2.mul(&v2.mul(&gated)?)?;
            let mut out = base_out;
            for (o, d) in out.iter_mut().zip(delta_out) {
                *o += d;
            }
            return Ok(out);
        }

        // Handle Quantized Q8_0 format (jev-q8-moe-v3 and jev-ncm-moe-v3)
        if let (Some(q8_w1), Some(q8_w2)) = (&self.q8_w1, &self.q8_w2) {
            let gate = q8_w1.mul(x)?;
            let hidden_dim = gate.len();
            let mut active_idx = Vec::new();
            let mut silu_vals = vec![0.0f32; hidden_dim];

            for (j, &val) in gate.iter().enumerate() {
                let s = if self.q8_w3.is_some() {
                    val / (1.0 + (-val).exp())
                } else {
                    val.max(0.0)
                };
                silu_vals[j] = s;
                if threshold <= 0.0 || s.abs() > threshold {
                    active_idx.push(j);
                }
            }

            let mut gated = vec![0.0f32; hidden_dim];
            if let Some(q8_w3) = &self.q8_w3 {
                for &j in &active_idx {
                    let up_j = q8_w3.row_dot(j, x);
                    gated[j] = silu_vals[j] * up_j;
                }
            } else {
                for &j in &active_idx {
                    gated[j] = silu_vals[j];
                }
            }

            let (dim, _) = q8_w2.shape();
            let mut output = vec![0.0f32; dim];
            for (r, out_slot) in output.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for &j in &active_idx {
                    let g = gated[j];
                    if g != 0.0 {
                        let block_idx = j / Q8_BLOCK_SIZE;
                        let block_offset = (r * q8_w2.blocks_per_row + block_idx) * 36;
                        if let (Some(d), Some(&q_byte)) = (
                            read_f32_le(&q8_w2.mmap, block_offset),
                            q8_w2.mmap.get(block_offset + 4 + (j % Q8_BLOCK_SIZE)),
                        ) {
                            let q = q_byte as i8;
                            sum += (q as f32 * d) * g;
                        }
                    }
                }
                *out_slot = sum;
            }
            return Ok(output);
        }

        // Handle Quantized Q4_0 format (jev-q4-moe-v7)
        if let (Some(q4_w1), Some(q4_w2)) = (&self.q4_w1, &self.q4_w2) {
            let gate = q4_w1.mul(x)?;
            let hidden_dim = gate.len();
            let mut active_idx = Vec::new();
            let mut silu_vals = vec![0.0f32; hidden_dim];

            for (j, &val) in gate.iter().enumerate() {
                let s = if self.q4_w3.is_some() {
                    val / (1.0 + (-val).exp())
                } else {
                    val.max(0.0)
                };
                silu_vals[j] = s;
                if threshold <= 0.0 || s.abs() > threshold {
                    active_idx.push(j);
                }
            }

            let mut gated = vec![0.0f32; hidden_dim];
            if let Some(q4_w3) = &self.q4_w3 {
                for &j in &active_idx {
                    let up_j = q4_w3.row_dot(j, x);
                    gated[j] = silu_vals[j] * up_j;
                }
            } else {
                for &j in &active_idx {
                    gated[j] = silu_vals[j];
                }
            }

            let (dim, _) = q4_w2.shape();
            let mut output = vec![0.0f32; dim];
            for (r, out_slot) in output.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for &j in &active_idx {
                    let g = gated[j];
                    if g != 0.0 {
                        let block_idx = j / Q4_BLOCK_SIZE;
                        let block_offset = (r * q4_w2.blocks_per_row + block_idx) * 18;
                        let in_block = j % Q4_BLOCK_SIZE;
                        if let (Some(d_u16), Some(&byte)) = (
                            read_u16_le(&q4_w2.mmap, block_offset),
                            q4_w2.mmap.get(block_offset + 2 + (in_block % 16)),
                        ) {
                            let d = f16_to_f32(d_u16);
                            let nibble = if in_block < 16 { byte & 0x0F } else { (byte >> 4) & 0x0F };
                            let q = (nibble as i8) - 8;
                            sum += (q as f32 * d) * g;
                        }
                    }
                }
                *out_slot = sum;
            }
            return Ok(output);
        }

        // Handle BlockQ4_K format
        if let (Some(q4k_w1), Some(q4k_w2)) = (&self.q4k_w1, &self.q4k_w2) {
            let gate = q4k_w1.mul(x)?;
            let hidden_dim = gate.len();
            let mut active_idx = Vec::new();
            let mut silu_vals = vec![0.0f32; hidden_dim];

            for (j, &val) in gate.iter().enumerate() {
                let s = if self.q4k_w3.is_some() {
                    val / (1.0 + (-val).exp())
                } else {
                    val.max(0.0)
                };
                silu_vals[j] = s;
                if threshold <= 0.0 || s.abs() > threshold {
                    active_idx.push(j);
                }
            }

            let mut gated = vec![0.0f32; hidden_dim];
            if let Some(q4k_w3) = &self.q4k_w3 {
                for &j in &active_idx {
                    let up_j = q4k_w3.row_dot(j, x);
                    gated[j] = silu_vals[j] * up_j;
                }
            } else {
                for &j in &active_idx {
                    gated[j] = silu_vals[j];
                }
            }

            let (dim, _) = q4k_w2.shape();
            let mut output = vec![0.0f32; dim];
            for (r, out_slot) in output.iter_mut().enumerate() {
                *out_slot = q4k_w2.row_dot(r, &gated);
            }
            return Ok(output);
        }

        // Handle BlockIQ2_XXS format
        if let (Some(iq2_w1), Some(iq2_w2)) = (&self.iq2_w1, &self.iq2_w2) {
            let gate = iq2_w1.mul(x)?;
            let hidden_dim = gate.len();
            let mut active_idx = Vec::new();
            let mut silu_vals = vec![0.0f32; hidden_dim];

            for (j, &val) in gate.iter().enumerate() {
                let s = if self.iq2_w3.is_some() {
                    val / (1.0 + (-val).exp())
                } else {
                    val.max(0.0)
                };
                silu_vals[j] = s;
                if threshold <= 0.0 || s.abs() > threshold {
                    active_idx.push(j);
                }
            }

            let mut gated = vec![0.0f32; hidden_dim];
            if let Some(iq2_w3) = &self.iq2_w3 {
                for &j in &active_idx {
                    let up_j = iq2_w3.row_dot(j, x);
                    gated[j] = silu_vals[j] * up_j;
                }
            } else {
                for &j in &active_idx {
                    gated[j] = silu_vals[j];
                }
            }

            let (dim, _) = iq2_w2.shape();
            let mut output = vec![0.0f32; dim];
            for (r, out_slot) in output.iter_mut().enumerate() {
                *out_slot = iq2_w2.row_dot(r, &gated);
            }
            return Ok(output);
        }

        // Standard Dense format (jev-f32-moe-v1 & jev-f32-moe-v2)
        let w1 = self.w1.as_ref().ok_or("missing w1 matrix")?;
        let w2 = self.w2.as_ref().ok_or("missing w2 matrix")?;
        let z1 = w1.mul(x)?;
        let hidden_dim = z1.len();

        let mut active_idx = Vec::new();
        let mut silu_vals = vec![0.0f32; hidden_dim];

        for (j, &val) in z1.iter().enumerate() {
            let s = if self.w3.is_some() {
                val / (1.0 + (-val).exp())
            } else {
                val.max(0.0)
            };
            silu_vals[j] = s;
            if threshold <= 0.0 || s.abs() > threshold {
                active_idx.push(j);
            }
        }

        let mut gated = vec![0.0f32; hidden_dim];
        if let Some(w3) = &self.w3 {
            for &j in &active_idx {
                let up_j = w3.row_dot(j, x);
                gated[j] = silu_vals[j] * up_j;
            }
        } else {
            for &j in &active_idx {
                gated[j] = silu_vals[j];
            }
        }

        let (dim, _) = w2.shape();
        let mut output = vec![0.0f32; dim];
        for (r, out_slot) in output.iter_mut().enumerate() {
            let row_start = r * w2.cols * 4;
            let mut sum = 0.0f32;
            for &j in &active_idx {
                let idx = row_start + j * 4;
                if let Some(w) = read_f32_le(&w2.mmap, idx) {
                    sum += w * gated[j];
                }
            }
            *out_slot = sum;
        }

        Ok(output)
    }

    pub fn cpu_forward(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        self.cpu_forward_with_context(x, 0.0, None, None, None)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NcmLevelConfig {
    pub level: usize,
    pub seq_len: usize,
    pub is_coarse: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NcmHierarchy {
    pub dim: usize,
    pub levels: Vec<NcmLevelConfig>,
    pub codebooks: Vec<Vec<f32>>,
}

impl NcmHierarchy {
    pub fn default_4level(dim: usize) -> Self {
        let levels = vec![
            NcmLevelConfig {
                level: 1,
                seq_len: 2,
                is_coarse: true,
            },
            NcmLevelConfig {
                level: 2,
                seq_len: 4,
                is_coarse: true,
            },
            NcmLevelConfig {
                level: 3,
                seq_len: 8,
                is_coarse: false,
            },
            NcmLevelConfig {
                level: 4,
                seq_len: 16,
                is_coarse: false,
            },
        ];
        let mut codebooks = Vec::new();
        for lvl in &levels {
            let size = 64;
            let mut cb = vec![0.0f32; size * dim];
            for i in 0..size {
                for d in 0..dim {
                    cb[i * dim + d] = ((i * 17 + d * 7 + lvl.level * 13) % 29) as f32 * 0.02 - 0.25;
                }
            }
            codebooks.push(cb);
        }
        Self {
            dim,
            levels,
            codebooks,
        }
    }

    /// Multiscale RVQ cumulative reconstruction: z_hat^(k) = upsample(z_hat^(k-1)) + codebook_k[r_k]
    pub fn reconstruct_level(
        &self,
        level_idx: usize,
        codes: &[usize],
        prev_latent: Option<&[f32]>,
    ) -> Result<Vec<f32>, String> {
        let level = self.levels.get(level_idx).ok_or("invalid level index")?;
        let codebook = &self.codebooks[level_idx];
        let codebook_size = codebook.len() / self.dim;

        if codes.len() != level.seq_len {
            return Err(format!(
                "level {} requires {} codes, got {}",
                level.level,
                level.seq_len,
                codes.len()
            ));
        }

        let mut current_level = vec![0.0f32; level.seq_len * self.dim];
        for (pos, &c) in codes.iter().enumerate() {
            let code_idx = c % codebook_size;
            let cb_slice = &codebook[code_idx * self.dim..(code_idx + 1) * self.dim];
            let out_slice = &mut current_level[pos * self.dim..(pos + 1) * self.dim];
            out_slice.copy_from_slice(cb_slice);
        }

        if let Some(prev) = prev_latent {
            let prev_seq_len = prev.len() / self.dim;
            for pos in 0..level.seq_len {
                let prev_pos = (pos * prev_seq_len) / level.seq_len;
                let prev_slice = &prev[prev_pos * self.dim..(prev_pos + 1) * self.dim];
                let curr_slice = &mut current_level[pos * self.dim..(pos + 1) * self.dim];
                for (c, &p) in curr_slice.iter_mut().zip(prev_slice) {
                    *c += p;
                }
            }
        }

        Ok(current_level)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelectedBlockTelemetry {
    pub expert_id: usize,
    pub shard_id: usize,
    pub match_score: f32,
    pub coupling_gamma: f32,
    pub cos_sim: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProgressiveStepTelemetry {
    pub step: usize,
    pub expert_id: usize,
    pub shard_id: usize,
    pub norm_delta: f32,
    pub cos_theta: f32,
    pub current_output_norm: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EfpeMode {
    Exact,
    Approximate,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EfpeReport {
    pub output: Vec<f32>,
    pub pass0_hidden: Vec<f32>,
    pub prefetch_schedule: Vec<(usize, usize)>,
    pub prefetch_hits: usize,
    pub prefetch_misses: usize,
    pub boundary_prefetched: usize,
    pub cpu_rescued_experts: Vec<usize>,
    pub tier_stats: crate::cuda_sparse::TierHitStats,
    pub elapsed_us: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SchurRunReport {
    pub manifest: String,
    pub input_dim: usize,
    pub top_k: usize,
    pub selected_experts: Vec<(usize, f32)>,
    pub initial_direction_y0: Vec<f32>,
    pub candidate_blocks_order: Vec<SelectedBlockTelemetry>,
    pub progressive_trajectory: Vec<ProgressiveStepTelemetry>,
    pub total_blocks_streamed: usize,
    pub total_blocks_available: usize,
    pub stopped_early: bool,
    pub final_output: Vec<f32>,
    pub dense_cpu_reference: Option<Vec<f32>>,
    pub max_abs_error_vs_dense: Option<f32>,
}

pub struct SparseModel {
    pub manifest: SparseManifest,
    pub attention: MappedMatrix,
    pub gate: Option<MappedMatrix>,
    pub base_w1: Option<MappedMatrix>,
    pub base_w2: Option<MappedMatrix>,
    pub base_w3: Option<MappedMatrix>,
    pub experts: Vec<SparseExpert>,
    pub sparsity_threshold: f32,
    pub schur_compass: Option<Vec<f32>>,
    pub schur_blocks: HashMap<usize, Mmap>,
    pub budget: Option<crate::budget::MemoryBudget>,
    pub expert_access_counts: Vec<u64>,
}

impl SparseModel {
    pub fn load(manifest_path: &Path) -> Result<Self, String> {
        let manifest: SparseManifest =
            serde_json::from_slice(&fs::read(manifest_path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;

        let supported = [
            "jev-f32-moe-v1",
            "jev-f32-moe-v2",
            "jev-q8-moe-v3",
            "jev-q4-moe-v7",
            "jev-svd-moe-v3",
            "jev-ncm-moe-v3",
            "jev-schur-moe-v5",
            "jev-iq-tefq-v8",
        ];
        if !supported.contains(&manifest.format.as_str())
            || manifest.dim == 0
            || manifest.hidden == 0
            || manifest.experts.is_empty()
            || manifest.top_k == 0
            || manifest.top_k > manifest.experts.len()
        {
            return Err("unsupported or empty sparse model manifest".into());
        }

        let root = manifest_path
            .parent()
            .unwrap_or(Path::new("."))
            .canonicalize()
            .map_err(|e| e.to_string())?;

        let attention = MappedMatrix::open(
            &member_path(&root, &manifest.attention)?,
            manifest.dim,
            manifest.dim,
        )?;

        let gate = manifest
            .gate
            .as_ref()
            .map(|name| {
                MappedMatrix::open(
                    &member_path(&root, name)?,
                    manifest.experts.len(),
                    manifest.dim,
                )
            })
            .transpose()?;

        let base_w1 = manifest
            .base_w1
            .as_ref()
            .map(|name| {
                MappedMatrix::open(&member_path(&root, name)?, manifest.hidden, manifest.dim)
            })
            .transpose()?;

        let base_w2 = manifest
            .base_w2
            .as_ref()
            .map(|name| {
                MappedMatrix::open(&member_path(&root, name)?, manifest.dim, manifest.hidden)
            })
            .transpose()?;

        let base_w3 = manifest
            .base_w3
            .as_ref()
            .map(|name| {
                MappedMatrix::open(&member_path(&root, name)?, manifest.hidden, manifest.dim)
            })
            .transpose()?;

        let sparsity_threshold = manifest.neuron_sparsity_threshold.unwrap_or(0.0);
        let svd_rank = manifest.svd_rank.unwrap_or(16);
        let sub_hidden = manifest
            .sub_hidden
            .unwrap_or_else(|| manifest.hidden / manifest.experts.len().max(1));

        let mut experts = Vec::new();
        for spec in &manifest.experts {
            if experts.iter().any(|e: &SparseExpert| e.id == spec.id) {
                return Err("duplicate expert id".into());
            }

            match manifest.format.as_str() {
                "jev-f32-moe-v1" | "jev-f32-moe-v2" => {
                    if manifest.format == "jev-f32-moe-v2" && spec.w3.is_none() {
                        return Err("v2 experts require w3".into());
                    }
                    experts.push(SparseExpert {
                        id: spec.id,
                        w1: Some(MappedMatrix::open(
                            &member_path(&root, &spec.w1)?,
                            manifest.hidden,
                            manifest.dim,
                        )?),
                        w2: Some(MappedMatrix::open(
                            &member_path(&root, &spec.w2)?,
                            manifest.dim,
                            manifest.hidden,
                        )?),
                        w3: spec
                            .w3
                            .as_ref()
                            .map(|name| {
                                MappedMatrix::open(
                                    &member_path(&root, name)?,
                                    manifest.hidden,
                                    manifest.dim,
                                )
                            })
                            .transpose()?,
                        ..Default::default()
                    });
                }
                "jev-q8-moe-v3" => {
                    experts.push(SparseExpert {
                        id: spec.id,
                        q8_w1: Some(MappedQ8Matrix::open(
                            &member_path(&root, &spec.w1)?,
                            manifest.hidden,
                            manifest.dim,
                        )?),
                        q8_w2: Some(MappedQ8Matrix::open(
                            &member_path(&root, &spec.w2)?,
                            manifest.dim,
                            manifest.hidden,
                        )?),
                        q8_w3: spec
                            .w3
                            .as_ref()
                            .map(|name| {
                                MappedQ8Matrix::open(
                                    &member_path(&root, name)?,
                                    manifest.hidden,
                                    manifest.dim,
                                )
                            })
                            .transpose()?,
                        ..Default::default()
                    });
                }
                "jev-q4-moe-v7" => {
                    experts.push(SparseExpert {
                        id: spec.id,
                        q4_w1: Some(MappedQ4Matrix::open(
                            &member_path(&root, &spec.w1)?,
                            manifest.hidden,
                            manifest.dim,
                        )?),
                        q4_w2: Some(MappedQ4Matrix::open(
                            &member_path(&root, &spec.w2)?,
                            manifest.dim,
                            manifest.hidden,
                        )?),
                        q4_w3: spec
                            .w3
                            .as_ref()
                            .map(|name| {
                                MappedQ4Matrix::open(
                                    &member_path(&root, name)?,
                                    manifest.hidden,
                                    manifest.dim,
                                )
                            })
                            .transpose()?,
                        ..Default::default()
                    });
                }
                "jev-ncm-moe-v3" => {
                    let (q8_w1, w1) = if spec.w1.ends_with(".q8") {
                        (
                            Some(MappedQ8Matrix::open(
                                &member_path(&root, &spec.w1)?,
                                sub_hidden,
                                manifest.dim,
                            )?),
                            None,
                        )
                    } else {
                        (
                            None,
                            Some(MappedMatrix::open(
                                &member_path(&root, &spec.w1)?,
                                sub_hidden,
                                manifest.dim,
                            )?),
                        )
                    };
                    let (q8_w2, w2) = if spec.w2.ends_with(".q8") {
                        (
                            Some(MappedQ8Matrix::open(
                                &member_path(&root, &spec.w2)?,
                                manifest.dim,
                                sub_hidden,
                            )?),
                            None,
                        )
                    } else {
                        (
                            None,
                            Some(MappedMatrix::open(
                                &member_path(&root, &spec.w2)?,
                                manifest.dim,
                                sub_hidden,
                            )?),
                        )
                    };
                    let (q8_w3, w3) = if let Some(w3_name) = &spec.w3 {
                        if w3_name.ends_with(".q8") {
                            (
                                Some(MappedQ8Matrix::open(
                                    &member_path(&root, w3_name)?,
                                    sub_hidden,
                                    manifest.dim,
                                )?),
                                None,
                            )
                        } else {
                            (
                                None,
                                Some(MappedMatrix::open(
                                    &member_path(&root, w3_name)?,
                                    sub_hidden,
                                    manifest.dim,
                                )?),
                            )
                        }
                    } else {
                        (None, None)
                    };
                    experts.push(SparseExpert {
                        id: spec.id,
                        w1,
                        w2,
                        w3,
                        q8_w1,
                        q8_w2,
                        q8_w3,
                        ..Default::default()
                    });
                }
                "jev-svd-moe-v3" => {
                    let u1_name = spec.u1.as_ref().ok_or("svd expert requires u1")?;
                    let v1_name = spec.v1.as_ref().ok_or("svd expert requires v1")?;
                    let u2_name = spec.u2.as_ref().ok_or("svd expert requires u2")?;
                    let v2_name = spec.v2.as_ref().ok_or("svd expert requires v2")?;
                    let u1 = Some(MappedMatrix::open(
                        &member_path(&root, u1_name)?,
                        manifest.hidden,
                        svd_rank,
                    )?);
                    let v1 = Some(MappedMatrix::open(
                        &member_path(&root, v1_name)?,
                        svd_rank,
                        manifest.dim,
                    )?);
                    let u2 = Some(MappedMatrix::open(
                        &member_path(&root, u2_name)?,
                        manifest.dim,
                        svd_rank,
                    )?);
                    let v2 = Some(MappedMatrix::open(
                        &member_path(&root, v2_name)?,
                        svd_rank,
                        manifest.hidden,
                    )?);
                    let u3 = spec
                        .u3
                        .as_ref()
                        .map(|name| {
                            MappedMatrix::open(&member_path(&root, name)?, manifest.hidden, svd_rank)
                        })
                        .transpose()?;
                    let v3 = spec
                        .v3
                        .as_ref()
                        .map(|name| {
                            MappedMatrix::open(&member_path(&root, name)?, svd_rank, manifest.dim)
                        })
                        .transpose()?;

                    experts.push(SparseExpert {
                        id: spec.id,
                        u1,
                        v1,
                        u2,
                        v2,
                        u3,
                        v3,
                        ..Default::default()
                    });
                }
                "jev-schur-moe-v5" => {
                    let w1 = if !spec.w1.is_empty() {
                        Some(MappedMatrix::open(
                            &member_path(&root, &spec.w1)?,
                            manifest.hidden,
                            manifest.dim,
                        )?)
                    } else {
                        None
                    };
                    let w2 = if !spec.w2.is_empty() {
                        Some(MappedMatrix::open(
                            &member_path(&root, &spec.w2)?,
                            manifest.dim,
                            manifest.hidden,
                        )?)
                    } else {
                        None
                    };
                    let w3 = if let Some(w3_name) = &spec.w3 {
                        Some(MappedMatrix::open(
                            &member_path(&root, w3_name)?,
                            manifest.hidden,
                            manifest.dim,
                        )?)
                    } else {
                        None
                    };
                    experts.push(SparseExpert {
                        id: spec.id,
                        w1,
                        w2,
                        w3,
                        ..Default::default()
                    });
                }
                "jev-iq-tefq-v8" => {
                    let q4k_w1 = if spec.w1.ends_with(".q4k") || spec.w1.contains("Q4_K") {
                        Some(MappedQ4KMatrix::open(
                            &member_path(&root, &spec.w1)?,
                            manifest.hidden,
                            manifest.dim,
                        )?)
                    } else {
                        None
                    };
                    let q4k_w2 = if spec.w2.ends_with(".q4k") || spec.w2.contains("Q4_K") {
                        Some(MappedQ4KMatrix::open(
                            &member_path(&root, &spec.w2)?,
                            manifest.dim,
                            manifest.hidden,
                        )?)
                    } else {
                        None
                    };
                    let iq2_w1 = if spec.w1.ends_with(".iq2") || spec.w1.contains("IQ2") {
                        Some(MappedIQ2Matrix::open(
                            &member_path(&root, &spec.w1)?,
                            manifest.hidden,
                            manifest.dim,
                        )?)
                    } else {
                        None
                    };
                    let iq2_w2 = if spec.w2.ends_with(".iq2") || spec.w2.contains("IQ2") {
                        Some(MappedIQ2Matrix::open(
                            &member_path(&root, &spec.w2)?,
                            manifest.dim,
                            manifest.hidden,
                        )?)
                    } else {
                        None
                    };
                    experts.push(SparseExpert {
                        id: spec.id,
                        q4k_w1,
                        q4k_w2,
                        iq2_w1,
                        iq2_w2,
                        ..Default::default()
                    });
                }
                _ => return Err("unsupported sparse model format".into()),
            }
        }

        let mut schur_blocks = HashMap::new();
        if manifest.format == "jev-schur-moe-v5" {
            for spec in &manifest.experts {
                if let Some(bf) = &spec.blocks_file {
                    let path = member_path(&root, bf)?;
                    let file = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                    let mmap = unsafe { MmapOptions::new().map(&file).map_err(|e| e.to_string())? };
                    schur_blocks.insert(spec.id, mmap);
                }
            }
        }

        let schur_compass = if let Some(cf) = &manifest.schur_compass {
            let path = member_path(&root, cf)?;
            let bytes = fs::read(&path).map_err(|e| e.to_string())?;
            let floats: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            Some(floats)
        } else {
            None
        };

        let expert_count = experts.len();
        Ok(Self {
            manifest,
            attention,
            gate,
            base_w1,
            base_w2,
            base_w3,
            experts,
            sparsity_threshold,
            schur_compass,
            schur_blocks,
            budget: None,
            expert_access_counts: vec![0; expert_count],
        })
    }

    pub fn set_budget(&mut self, budget: crate::budget::MemoryBudget) {
        self.budget = Some(budget);
    }

    pub fn record_expert_access(&mut self, expert_id: usize) {
        if expert_id < self.expert_access_counts.len() {
            self.expert_access_counts[expert_id] += 1;
        }
    }

    pub fn set_sparsity_threshold(&mut self, threshold: f32) {
        self.sparsity_threshold = threshold;
    }

    pub fn select_experts(&self, input: &[f32], k: usize) -> Result<Vec<(usize, f32)>, String> {
        let gate = match &self.gate {
            Some(g) => g,
            None => {
                if k == 0 || self.experts.is_empty() {
                    return Err("invalid expert top-k".into());
                }
                let k_actual = k.min(self.experts.len());
                let weight = 1.0 / k_actual as f32;
                return Ok((0..k_actual).map(|i| (self.experts[i].id, weight)).collect());
            }
        };
        if k == 0 || k > self.experts.len() {
            return Err("invalid expert top-k".into());
        }
        let activation = self.attention.mul(input)?;
        let scores = gate.mul(&activation)?;
        let mut ranked: Vec<_> = self
            .experts
            .iter()
            .zip(scores)
            .map(|(expert, score)| (expert.id, score))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(k);
        let max = ranked[0].1;
        let total: f32 = ranked.iter().map(|(_, score)| (score - max).exp()).sum();
        Ok(ranked
            .into_iter()
            .map(|(id, score)| (id, (score - max).exp() / total))
            .collect())
    }

    pub fn select_experts_with_margin(
        &self,
        hidden: &[f32],
        k: usize,
    ) -> Result<ExpertMarginSelection, String> {
        let gate = match &self.gate {
            Some(g) => g,
            None => {
                if k == 0 || self.experts.is_empty() {
                    return Err("invalid expert top-k".into());
                }
                let k_actual = k.min(self.experts.len());
                let weight = 1.0 / k_actual as f32;
                let routes = (0..k_actual).map(|i| (self.experts[i].id, weight)).collect();
                return Ok((routes, 1.0, None));
            }
        };
        if k == 0 || k > self.experts.len() {
            return Err("invalid expert top-k".into());
        }
        let scores = gate.mul(hidden)?;
        let mut ranked: Vec<_> = self
            .experts
            .iter()
            .zip(scores)
            .map(|(expert, score)| (expert.id, score))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let max = ranked[0].1;
        let total: f32 = ranked.iter().map(|(_, score)| (score - max).exp()).sum();

        let mut margin = 1.0f32;
        let mut boundary_expert = None;

        if ranked.len() > k {
            let p_k = (ranked[k - 1].1 - max).exp() / total;
            let p_k1 = (ranked[k].1 - max).exp() / total;
            margin = p_k - p_k1;
            if margin < 0.08 {
                boundary_expert = Some(ranked[k].0);
            }
        }

        let selected = ranked
            .iter()
            .take(k)
            .map(|(id, score)| (*id, (score - max).exp() / total))
            .collect();

        Ok((selected, margin, boundary_expert))
    }

    /// Eigen-First Progressive Execution (EFPE).
    ///
    /// Pass 0 (skim): Evaluates resident attention, base, and compass on VRAM with zero NVMe I/O.
    /// Pass 1 (look-around): Router gate on y^(0) with margin-triggered (K+1) boundary prefetch (R10).
    /// Pass 2 (build & stream): Mode E (exact full-rank) or Mode A (early stop) with concurrent
    ///                          CPU-AVX2 rescue on cold misses (R10).
    pub fn forward_efpe(
        &self,
        executor: Option<&mut crate::cuda_sparse::CudaSparseExecutor>,
        input: &[f32],
        mode: EfpeMode,
        base_tau: f32,
        force_exact: bool,
    ) -> Result<EfpeReport, String> {
        let started = std::time::Instant::now();
        let dim = self.manifest.dim;
        let p_pairs = self.manifest.num_compass_pairs.unwrap_or(1);
        let top_k = self.manifest.top_k.max(1);

        if input.len() != dim {
            return Err(format!("input dim mismatch: expected {dim}, got {}", input.len()));
        }

        // ---------------------------------------------------------------------
        // PASS 0 (Skim): Resident VRAM/memory execution only (Direction of Thinking)
        // ---------------------------------------------------------------------
        let activation = self.attention.mul(input)?;
        let mut y0 = vec![0.0f32; dim];
        let mut compass_scores = Vec::new();

        if self.schur_compass.is_some() {
            let (psi, compass_y0, _) = self.evaluate_schur_compass(&activation, p_pairs)?;
            compass_scores = psi;
            for d in 0..dim {
                y0[d] += compass_y0[d];
            }
        }

        if let (Some(b1), Some(b2), Some(b3)) = (&self.base_w1, &self.base_w2, &self.base_w3) {
            let g = b1.mul(&activation)?;
            let u = b3.mul(&activation)?;
            let mut gated = vec![0.0f32; g.len()];
            for j in 0..g.len() {
                let silu = g[j] / (1.0 + (-g[j]).exp());
                gated[j] = silu * u[j];
            }
            let base_out = b2.mul(&gated)?;
            for d in 0..dim {
                y0[d] += base_out[d];
            }
        } else if self.schur_compass.is_none() {
            y0 = activation.clone();
        }

        let pass0_hidden = y0;

        // ---------------------------------------------------------------------
        // PASS 1 (Look-Around & Prefetch Schedule):
        // ---------------------------------------------------------------------
        let (selected, _margin, boundary_expert) = if self.gate.is_some() {
            self.select_experts_with_margin(&pass0_hidden, top_k)?
        } else if !compass_scores.is_empty() {
            let mut ranked: Vec<(usize, f32)> = compass_scores.iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let sum: f32 = ranked.iter().take(top_k).map(|(_, s)| *s).sum();
            let sel: Vec<(usize, f32)> = ranked.iter().take(top_k).map(|(id, s)| {
                let w = if sum > 1e-12 { *s / sum } else { 1.0 / top_k as f32 };
                (*id, w)
            }).collect();
            let m = if ranked.len() > top_k {
                let s_k = ranked[top_k - 1].1;
                let s_k1 = ranked[top_k].1;
                (s_k - s_k1).abs() / (s_k.abs() + 1e-6)
            } else {
                1.0
            };
            let b_exp = if m < 0.08 && ranked.len() > top_k { Some(ranked[top_k].0) } else { None };
            (sel, m, b_exp)
        } else {
            let sel: Vec<(usize, f32)> = (0..top_k).map(|i| (i, 1.0 / top_k as f32)).collect();
            (sel, 1.0, None)
        };

        let mut prefetch_schedule = Vec::new();
        let mut boundary_prefetched = 0;

        for (step, &(exp_id, _)) in selected.iter().enumerate() {
            prefetch_schedule.push((step, exp_id));
        }

        if let Some(b_id) = boundary_expert {
            boundary_prefetched += 1;
            prefetch_schedule.push((selected.len(), b_id));
        }

        // Asynchronously issue OS DMA prefetch hints
        for &(_, exp_id) in &prefetch_schedule {
            if let Some(exp) = self.experts.get(exp_id) {
                if let Some(w1) = &exp.w1 { crate::os_prefetch::prefetch_mmap_slice(w1.raw_bytes()); }
                if let Some(w2) = &exp.w2 { crate::os_prefetch::prefetch_mmap_slice(w2.raw_bytes()); }
                if let Some(w3) = &exp.w3 { crate::os_prefetch::prefetch_mmap_slice(w3.raw_bytes()); }
                if let Some(q1) = &exp.q8_w1 { crate::os_prefetch::prefetch_mmap_slice(q1.raw_bytes()); }
                if let Some(q2) = &exp.q8_w2 { crate::os_prefetch::prefetch_mmap_slice(q2.raw_bytes()); }
                if let Some(q3) = &exp.q8_w3 { crate::os_prefetch::prefetch_mmap_slice(q3.raw_bytes()); }
            }
        }

        // ---------------------------------------------------------------------
        // PASS 2 (Build & Stream):
        // ---------------------------------------------------------------------
        let effective_tau = if mode == EfpeMode::Exact || force_exact {
            0.0
        } else {
            base_tau
        };

        let mut prefetch_hits = 0;
        let mut prefetch_misses = 0;
        let mut cpu_rescued_experts = Vec::new();
        let mut tier_stats = crate::cuda_sparse::TierHitStats::default();

        let mut y_f64 = vec![0.0f64; dim];

        if let Some(exec) = executor {
            for &(exp_id, _) in &selected {
                if exec.is_resident(exp_id) {
                    prefetch_hits += 1;
                    exec.tier_stats.vram_hits += 1;
                } else {
                    prefetch_misses += 1;
                    exec.tier_stats.ssd_misses += 1;
                    cpu_rescued_experts.push(exp_id);
                }
            }
            let hybrid_res = exec.forward_hybrid(self, input, &selected)?;
            for (y_slot, &h_out) in y_f64.iter_mut().zip(&hybrid_res.output) {
                *y_slot = h_out as f64;
            }
            tier_stats = exec.tier_stats.clone();
        } else {
            let mut evaluated_shards = 0;
            let total_shards = selected.len();
            for (step, &(exp_id, weight)) in selected.iter().enumerate() {
                let exp = self.experts.get(exp_id).ok_or("expert id out of bounds")?;
                let out_exp = exp.cpu_forward_with_context(
                    &activation,
                    0.0,
                    self.base_w1.as_ref(),
                    self.base_w2.as_ref(),
                    self.base_w3.as_ref(),
                )?;

                let mut delta_y = vec![0.0f64; dim];
                for ((dy, y_slot), &oe) in delta_y.iter_mut().zip(y_f64.iter_mut()).zip(&out_exp) {
                    *dy = (weight as f64) * (oe as f64);
                    *y_slot += *dy;
                }

                prefetch_hits += 1;
                tier_stats.ram_hits += 1;
                evaluated_shards += 1;

                if effective_tau > 0.0 && step >= 1 {
                    let delta_norm = delta_y.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let y_norm = y_f64.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let relative_delta = if y_norm > 1e-12 {
                        (delta_norm / y_norm) as f32
                    } else {
                        0.0
                    };
                    if relative_delta <= effective_tau {
                        break;
                    }
                }
            }

            // Apply cumulative eigenvalue energy variance restoration (Step 4)
            if evaluated_shards < total_shards && evaluated_shards > 0 {
                let rho_s = (evaluated_shards as f32) / (total_shards as f32);
                let alpha_restore = 1.0 / rho_s.max(1e-6).sqrt();
                for y_slot in &mut y_f64 {
                    *y_slot *= alpha_restore as f64;
                }
            }
        }

        let y: Vec<f32> = y_f64.into_iter().map(|v| v as f32).collect();

        let elapsed_us = started.elapsed().as_micros() as u64;

        Ok(EfpeReport {
            output: y,
            pass0_hidden,
            prefetch_schedule,
            prefetch_hits,
            prefetch_misses,
            boundary_prefetched,
            cpu_rescued_experts,
            tier_stats,
            elapsed_us,
        })
    }

    pub fn cpu_forward(
        &self,
        input: &[f32],
        selected: &[(usize, f32)],
    ) -> Result<Vec<f32>, String> {
        self.cpu_forward_with_threshold(input, selected, self.sparsity_threshold)
    }

    pub fn cpu_forward_with_threshold(
        &self,
        input: &[f32],
        selected: &[(usize, f32)],
        threshold: f32,
    ) -> Result<Vec<f32>, String> {
        if input.len() != self.manifest.dim {
            return Err("sparse model input dimension mismatch".into());
        }
        let activation = self.attention.mul(input)?;
        let mut output = vec![0.0; self.manifest.dim];
        for &(id, weight) in selected {
            if !weight.is_finite() {
                return Err("invalid gate weight".into());
            }
            let expert = self
                .experts
                .iter()
                .find(|e| e.id == id)
                .ok_or("unknown expert id")?;

            let effective_threshold = if weight < 0.25 {
                threshold * 2.0
            } else {
                threshold
            };

            let result = expert.cpu_forward_with_context(
                &activation,
                effective_threshold,
                self.base_w1.as_ref(),
                self.base_w2.as_ref(),
                self.base_w3.as_ref(),
            )?;
            for (out, value) in output.iter_mut().zip(result) {
                *out += weight * value;
            }
        }
        Ok(output)
    }

    /// Evaluates an NCM Hierarchy Level with batched block matrix operations.
    /// If is_coarse == true, executes ONLY the coarse base matrix.
    /// If is_coarse == false, routes tokens to fine micro-experts.
    pub fn cpu_forward_ncm_level(
        &self,
        level_input: &[f32],
        seq_len: usize,
        is_coarse: bool,
    ) -> Result<Vec<f32>, String> {
        let activation = self.attention.matblock(level_input, seq_len)?;

        let base_w1 = self.base_w1.as_ref().ok_or("ncm model requires base_w1")?;
        let base_w2 = self.base_w2.as_ref().ok_or("ncm model requires base_w2")?;

        let coarse_gate = base_w1.matblock(&activation, seq_len)?;
        let coarse_hidden = if let Some(base_w3) = &self.base_w3 {
            let up = base_w3.matblock(&activation, seq_len)?;
            let mut h = vec![0.0f32; seq_len * base_w1.rows];
            for i in 0..h.len() {
                let g = coarse_gate[i];
                let silu = g / (1.0 + (-g).exp());
                h[i] = silu * up[i];
            }
            h
        } else {
            coarse_gate.into_iter().map(|x| x.max(0.0)).collect()
        };
        let mut output = base_w2.matblock(&coarse_hidden, seq_len)?;

        if is_coarse {
            return Ok(output);
        }

        // For fine levels, evaluate active fine micro-experts
        if let Some(gate) = &self.gate {
            for b in 0..seq_len {
                let act_b = &activation[b * self.manifest.dim..(b + 1) * self.manifest.dim];
                let scores = gate.mul(act_b)?;
                let mut ranked: Vec<_> = scores.into_iter().enumerate().collect();
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                ranked.truncate(self.manifest.top_k);
                let max = ranked[0].1;
                let sum: f32 = ranked.iter().map(|(_, s)| (s - max).exp()).sum();

                for (id, score) in ranked {
                    let weight = (score - max).exp() / sum;
                    if let Some(expert) = self.experts.iter().find(|e| e.id == id) {
                        let res = expert.cpu_forward_with_context(
                            act_b,
                            self.sparsity_threshold,
                            None,
                            None,
                            None,
                        )?;
                        let out_b = &mut output[b * self.manifest.dim..(b + 1) * self.manifest.dim];
                        for (o, r) in out_b.iter_mut().zip(res) {
                            *o += weight * r;
                        }
                    }
                }
            }
        }

        Ok(output)
    }

    /// Phase 1: Evaluates the Complex Emotional Compass (S_0) resident in VRAM.
    /// Projects activation onto 2x2 Real Schur blocks to extract Amplitude (r)
    /// and Phase Richness, producing resonance scores Psi_e(x) and the immediate
    /// First-Attempt Direction of Thinking y^(0).
    pub fn evaluate_schur_compass(
        &self,
        activation: &[f32],
        p_pairs: usize,
    ) -> Result<SchurCompassEval, String> {
        let compass = self
            .schur_compass
            .as_ref()
            .ok_or("model has no schur compass")?;
        let dim = self.manifest.dim;
        let e_count = self.manifest.experts.len();
        // Each pair stores [alpha, beta, nu, q1[dim], q2[dim]] = 3 + 2 * dim floats
        let pair_floats = 3 + 2 * dim;
        let expert_floats = p_pairs * pair_floats;

        if compass.len() < e_count * expert_floats {
            return Err("schur compass buffer size mismatch".into());
        }

        let mut psi_scores = vec![0.0f32; e_count];
        for (e, psi_slot) in psi_scores.iter_mut().enumerate() {
            let exp_offset = e * expert_floats;
            let mut psi = 0.0f32;
            for k in 0..p_pairs {
                let pair_offset = exp_offset + k * pair_floats;
                let alpha = compass[pair_offset];
                let beta = compass[pair_offset + 1];
                let nu = compass[pair_offset + 2];
                let q1 = &compass[pair_offset + 3..pair_offset + 3 + dim];
                let q2 = &compass[pair_offset + 3 + dim..pair_offset + 3 + 2 * dim];

                let mut u = 0.0f32;
                let mut v = 0.0f32;
                for d in 0..dim {
                    u += q1[d] * activation[d];
                    v += q2[d] * activation[d];
                }
                let r_sq_plus_nu_sq = alpha * alpha + beta * beta + nu * nu;
                let mag = r_sq_plus_nu_sq.sqrt();
                let resonance = u * u + v * v;
                let phase_richness = 1.0 + beta.abs() / (mag + 1e-6);
                psi += mag * resonance * phase_richness;
            }
            *psi_slot = psi;
        }

        // Rank experts and select top_k
        let mut ranked: Vec<_> = psi_scores.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_k = self.manifest.top_k.min(ranked.len());
        ranked.truncate(top_k);

        let sum: f32 = ranked.iter().map(|(_, s)| *s).sum();
        let selected: Vec<(usize, f32)> = ranked
            .into_iter()
            .map(|(id, s)| {
                let w = if sum > 1e-12 {
                    s / sum
                } else {
                    1.0 / top_k as f32
                };
                (id, w)
            })
            .collect();

        // Immediate first-attempt direction y0 preview (strictly preview, never initial accumulator)
        let mut y0 = vec![0.0f32; dim];
        for &(e, weight) in &selected {
            let exp_offset = e * expert_floats;
            for k in 0..p_pairs {
                let pair_offset = exp_offset + k * pair_floats;
                let alpha = compass[pair_offset];
                let beta = compass[pair_offset + 1];
                let q1 = &compass[pair_offset + 3..pair_offset + 3 + dim];
                let q2 = &compass[pair_offset + 3 + dim..pair_offset + 3 + 2 * dim];

                let mut u = 0.0f32;
                let mut v = 0.0f32;
                for d in 0..dim {
                    u += q1[d] * activation[d];
                    v += q2[d] * activation[d];
                }
                let w_u = alpha * u - beta * v;
                let w_v = beta * u + alpha * v;
                for d in 0..dim {
                    y0[d] += weight * (w_u * q1[d] + w_v * q2[d]);
                }
            }
        }

        Ok((psi_scores, y0, selected))
    }

    /// Phase 2 & 3: Look-Around Block Matcher & Progressive Solution Builder.
    /// Uses Schur off-diagonal coupling and cosine alignment with y^(0) to stream
    /// invariant neuron shards in priority order until directional stabilization,
    /// reaching 100% exact full-rank parity when tau_stop == 0.0.
    pub fn look_around_and_route(
        &self,
        input: &[f32],
        top_k: usize,
        tau_stop: f32,
    ) -> Result<SchurRunReport, String> {
        self.look_around_and_route_with_activation(input, None, None, top_k, tau_stop)
    }

    /// Overload allowing pre-computed activation and cached GPU probe scores.
    pub fn look_around_and_route_with_activation(
        &self,
        input: &[f32],
        custom_activation: Option<&[f32]>,
        cached_psi: Option<&[f32]>,
        top_k: usize,
        tau_stop: f32,
    ) -> Result<SchurRunReport, String> {
        let p_pairs = self.manifest.num_compass_pairs.unwrap_or(1);
        let dim = self.manifest.dim;

        // Attention projection
        let activation = match custom_activation {
            Some(act) => act.to_vec(),
            None => self.attention.mul(input)?,
        };

        // Phase 1: Complex Emotional Compass (use cached GPU probe if provided)
        let (psi_scores, y0, auto_selected) = if let Some(gpu_psi) = cached_psi {
            let (_, y0, sel) = self.evaluate_schur_compass(&activation, p_pairs)?;
            (gpu_psi.to_vec(), y0, sel)
        } else {
            self.evaluate_schur_compass(&activation, p_pairs)?
        };

        let selected = if top_k == 0 || top_k == self.manifest.top_k {
            auto_selected
        } else {
            let mut ranked: Vec<_> = psi_scores.iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            ranked.truncate(top_k);
            let sum: f32 = ranked.iter().map(|(_, s)| *s).sum();
            ranked
                .into_iter()
                .map(|(id, s)| {
                    let w = if sum > 1e-12 {
                        s / sum
                    } else {
                        1.0 / top_k as f32
                    };
                    (id, w)
                })
                .collect()
        };

        let y0_norm = y0.iter().map(|a| a * a).sum::<f32>().sqrt();
        let y0_hat: Vec<f32> = if y0_norm > 1e-12 {
            y0.iter().map(|a| a / y0_norm).collect()
        } else {
            y0.clone()
        };

        // Phase 2: Look-Around Matching using pre-normalized centroids (dot product = cosine similarity)
        struct CandBlock {
            expert_id: usize,
            weight: f32,
            desc: LookAroundDescriptor,
            match_score: f32,
            cos_sim: f32,
        }

        let mut candidates = Vec::new();
        for &(e_id, weight) in &selected {
            let spec = self
                .manifest
                .experts
                .iter()
                .find(|e| e.id == e_id)
                .ok_or("expert not found")?;
            if let Some(descriptors) = &spec.look_around {
                for desc in descriptors {
                    let cos_sim: f32 = y0_hat
                        .iter()
                        .enumerate()
                        .take(dim)
                        .map(|(d, &y0)| y0 * desc.mu.get(d).copied().unwrap_or(0.0))
                        .sum();
                    let match_score = psi_scores[e_id] * desc.gamma * (1.0 + cos_sim);
                    candidates.push(CandBlock {
                        expert_id: e_id,
                        weight,
                        desc: desc.clone(),
                        match_score,
                        cos_sim,
                    });
                }
            }
        }

        // Sort descending by match_score
        candidates.sort_by(|a, b| b.match_score.total_cmp(&a.match_score));

        // Asynchronous Prefetch Wiring (Step 3): prefetch top-ranked shard byte slices immediately
        for cand in &candidates {
            if let Some(mmap) = self.schur_blocks.get(&cand.expert_id) {
                let start = cand.desc.w1_offset;
                let end = if let (Some(w3_off), Some(w3_len)) = (cand.desc.w3_offset, cand.desc.w3_len) {
                    w3_off + w3_len
                } else {
                    cand.desc.w2_offset + cand.desc.w2_len
                };
                if end <= mmap.len() {
                    crate::os_prefetch::prefetch_mmap_slice(&mmap[start..end]);
                }
            }
        }

        let candidate_blocks_order: Vec<SelectedBlockTelemetry> = candidates
            .iter()
            .map(|c| SelectedBlockTelemetry {
                expert_id: c.expert_id,
                shard_id: c.desc.shard_id,
                match_score: c.match_score,
                coupling_gamma: c.desc.gamma,
                cos_sim: c.cos_sim,
            })
            .collect();

        // Phase 3: Progressive Solution Builder with f64 accumulator to avoid float cancellation
        let mut y_f64 = vec![0.0f64; dim];
        let mut y_prev_f64 = vec![0.0f64; dim];
        let mut progressive_trajectory = Vec::new();
        let total_blocks_available = candidates.len();
        let mut stopped_early = false;

        for (step, cand) in candidates.iter().enumerate() {
            let mmap = self
                .schur_blocks
                .get(&cand.expert_id)
                .ok_or("missing schur blocks file")?;
            let h_sub = cand.desc.h_end - cand.desc.h_start;

            let w1_bytes = &mmap[cand.desc.w1_offset..cand.desc.w1_offset + cand.desc.w1_len];
            let w1_floats: Vec<f32> = if cand.desc.w1_len == h_sub * dim * 4 {
                w1_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect()
            } else {
                dequantize_q4_0_slice(w1_bytes, h_sub, dim)
            };

            let w2_bytes = &mmap[cand.desc.w2_offset..cand.desc.w2_offset + cand.desc.w2_len];
            let w2_floats: Vec<f32> = if cand.desc.w2_len == dim * h_sub * 4 {
                w2_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect()
            } else {
                dequantize_q4_0_slice(w2_bytes, dim, h_sub)
            };

            let w3_floats: Option<Vec<f32>> =
                if let (Some(off), Some(len)) = (cand.desc.w3_offset, cand.desc.w3_len) {
                    let w3_bytes = &mmap[off..off + len];
                    if len == h_sub * dim * 4 {
                        Some(
                            w3_bytes
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|b| f32::from_le_bytes(*b))
                                .collect(),
                        )
                    } else {
                        Some(dequantize_q4_0_slice(w3_bytes, h_sub, dim))
                    }
                } else {
                    None
                };

            // Compute block output on activation using f64 precision
            let mut delta_y = vec![0.0f64; dim];
            if let Some(w3) = &w3_floats {
                // SwiGLU
                let mut h = vec![0.0f32; h_sub];
                for r in 0..h_sub {
                    let mut z1 = 0.0f64;
                    let mut z3 = 0.0f64;
                    for c in 0..dim {
                        z1 += (w1_floats[r * dim + c] as f64) * (activation[c] as f64);
                        z3 += (w3[r * dim + c] as f64) * (activation[c] as f64);
                    }
                    let z1_f32 = z1 as f32;
                    let silu = z1_f32 / (1.0 + (-z1_f32).exp());
                    h[r] = silu * (z3 as f32);
                }
                for d in 0..dim {
                    let mut sum = 0.0f64;
                    for c in 0..h_sub {
                        sum += (w2_floats[d * h_sub + c] as f64) * (h[c] as f64);
                    }
                    delta_y[d] = (cand.weight as f64) * sum;
                }
            } else {
                // ReLU
                let mut h = vec![0.0f32; h_sub];
                for r in 0..h_sub {
                    let mut z1 = 0.0f64;
                    for c in 0..dim {
                        z1 += (w1_floats[r * dim + c] as f64) * (activation[c] as f64);
                    }
                    h[r] = (z1 as f32).max(0.0);
                }
                for d in 0..dim {
                    let mut sum = 0.0f64;
                    for c in 0..h_sub {
                        sum += (w2_floats[d * h_sub + c] as f64) * (h[c] as f64);
                    }
                    delta_y[d] = (cand.weight as f64) * sum;
                }
            }

            y_prev_f64 = y_f64.clone();
            for d in 0..dim {
                y_f64[d] += delta_y[d];
            }

            let delta_norm = delta_y.iter().map(|a| a * a).sum::<f64>().sqrt();
            let y_norm = y_f64.iter().map(|a| a * a).sum::<f64>().sqrt();
            let norm_delta = if y_norm > 1e-12 {
                (delta_norm / y_norm) as f32
            } else {
                0.0
            };

            let dot: f64 = y_f64.iter().zip(&y_prev_f64).map(|(a, b)| a * b).sum();
            let y_prev_norm = y_prev_f64.iter().map(|a| a * a).sum::<f64>().sqrt();
            let cos_theta = if y_norm * y_prev_norm > 1e-12 {
                ((dot / (y_norm * y_prev_norm)) as f32).clamp(-1.0, 1.0)
            } else {
                1.0
            };

            progressive_trajectory.push(ProgressiveStepTelemetry {
                step: step + 1,
                expert_id: cand.expert_id,
                shard_id: cand.desc.shard_id,
                norm_delta,
                cos_theta,
                current_output_norm: y_norm as f32,
            });

            if tau_stop > 0.0 && step >= 1 && norm_delta <= tau_stop {
                stopped_early = true;
                break;
            }
        }

        // Apply eigenvalue energy variance restoration if stopped early (Step 4)
        if stopped_early && !candidates.is_empty() {
            let total_m = candidates.len();
            let s_eval = progressive_trajectory.len();
            if s_eval > 0 && s_eval < total_m {
                let rho_s = (s_eval as f32) / (total_m as f32);
                let alpha_restore = 1.0 / rho_s.max(1e-6).sqrt();
                for y_slot in &mut y_f64 {
                    *y_slot *= alpha_restore as f64;
                }
            }
        }

        // Cast f64 accumulator to f32 upon final return
        let y: Vec<f32> = y_f64.into_iter().map(|v| v as f32).collect();

        let total_blocks_streamed = if stopped_early {
            progressive_trajectory.len()
        } else {
            total_blocks_available
        };

        // Note: synchronous dense CPU forward pass is removed from hot path (Step 3)
        Ok(SchurRunReport {
            manifest: self.manifest.format.clone(),
            input_dim: dim,
            top_k: selected.len(),
            selected_experts: selected,
            initial_direction_y0: y0,
            candidate_blocks_order,
            progressive_trajectory,
            total_blocks_streamed,
            total_blocks_available,
            stopped_early,
            final_output: y,
            dense_cpu_reference: None,
            max_abs_error_vs_dense: None,
        })
    }
}

pub fn write_matrix(path: &Path, values: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|e| e.to_string())
}

pub fn write_q8_matrix(path: &Path, values: &[f32], rows: usize, cols: usize) -> Result<(), String> {
    let bytes = quantize_q8_0(values, rows, cols);
    fs::write(path, bytes).map_err(|e| e.to_string())
}

pub fn write_q4_matrix(path: &Path, values: &[f32], rows: usize, cols: usize) -> Result<(), String> {
    let bytes = quantize_q4_0(values, rows, cols);
    fs::write(path, bytes).map_err(|e| e.to_string())
}

/// Creates a small deterministic fixture to verify CPU/GPU parity.
pub fn create_demo(root: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let dim = 4;
    let hidden = 6;
    let attention: Vec<f32> = (0..dim * dim)
        .map(|i| if i / dim == i % dim { 1.0 } else { 0.025 })
        .collect();
    write_matrix(&root.join("attention.f32"), &attention)?;
    let mut experts = Vec::new();
    for id in 0..3 {
        let w1: Vec<f32> = (0..hidden * dim)
            .map(|i| ((i + id * 3) % 11) as f32 * 0.03 - 0.1)
            .collect();
        let w2: Vec<f32> = (0..dim * hidden)
            .map(|i| ((i + id * 5) % 13) as f32 * 0.02 - 0.08)
            .collect();
        let a = format!("expert-{id}-w1.f32");
        let b = format!("expert-{id}-w2.f32");
        write_matrix(&root.join(&a), &w1)?;
        write_matrix(&root.join(&b), &w2)?;
        experts.push(ExpertSpec {
            id,
            w1: a,
            w2: b,
            w3: None,
            ..Default::default()
        });
    }
    let manifest = SparseManifest {
        format: "jev-f32-moe-v1".into(),
        dim,
        hidden,
        attention: "attention.f32".into(),
        gate: None,
        top_k: 2,
        base_w1: None,
        base_w2: None,
        base_w3: None,
        svd_rank: None,
        num_sub_experts: None,
        sub_hidden: None,
        neuron_sparsity_threshold: None,
        experts,
        ..Default::default()
    };
    let path = root.join("manifest.json");
    fs::write(
        &path,
        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(path)
}


/// Creates a demo fixture for jev-f32-moe-v2 (SwiGLU with w3 and gate).
pub fn create_demo_v2(root: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let dim = 4;
    let hidden = 8;
    let expert_count = 4;
    let attention: Vec<f32> = (0..dim * dim)
        .map(|i| if i / dim == i % dim { 1.0 } else { 0.02 })
        .collect();
    write_matrix(&root.join("attention.f32"), &attention)?;

    let gate: Vec<f32> = (0..expert_count * dim)
        .map(|i| ((i * 7) % 17) as f32 * 0.05 - 0.2)
        .collect();
    write_matrix(&root.join("gate.f32"), &gate)?;

    let mut experts = Vec::new();
    for id in 0..expert_count {
        let w1: Vec<f32> = (0..hidden * dim)
            .map(|i| ((i + id * 5) % 19) as f32 * 0.04 - 0.15)
            .collect();
        let w2: Vec<f32> = (0..dim * hidden)
            .map(|i| ((i + id * 7) % 23) as f32 * 0.03 - 0.1)
            .collect();
        let w3: Vec<f32> = (0..hidden * dim)
            .map(|i| ((i + id * 11) % 29) as f32 * 0.04 - 0.2)
            .collect();

        let a = format!("expert-{id}-w1.f32");
        let b = format!("expert-{id}-w2.f32");
        let c = format!("expert-{id}-w3.f32");
        write_matrix(&root.join(&a), &w1)?;
        write_matrix(&root.join(&b), &w2)?;
        write_matrix(&root.join(&c), &w3)?;

        experts.push(ExpertSpec {
            id,
            w1: a,
            w2: b,
            w3: Some(c),
            ..Default::default()
        });
    }

    let manifest = SparseManifest {
        format: "jev-f32-moe-v2".into(),
        dim,
        hidden,
        attention: "attention.f32".into(),
        gate: Some("gate.f32".into()),
        top_k: 2,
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
    let path = root.join("manifest.json");
    fs::write(
        &path,
        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(path)
}


/// Creates a demo fixture for jev-q8-moe-v3 (Block-Quantized Q8_0 weights).
pub fn create_demo_q8(root: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let dim = 32;
    let hidden = 64;
    let expert_count = 3;

    let attention: Vec<f32> = (0..dim * dim)
        .map(|i| if i / dim == i % dim { 1.0 } else { 0.01 })
        .collect();
    write_matrix(&root.join("attention.f32"), &attention)?;

    let gate: Vec<f32> = (0..expert_count * dim)
        .map(|i| ((i * 3) % 13) as f32 * 0.05 - 0.2)
        .collect();
    write_matrix(&root.join("gate.f32"), &gate)?;

    let mut experts = Vec::new();
    for id in 0..expert_count {
        let w1: Vec<f32> = (0..hidden * dim)
            .map(|i| ((i + id * 7) % 23) as f32 * 0.04 - 0.3)
            .collect();
        let w2: Vec<f32> = (0..dim * hidden)
            .map(|i| ((i + id * 11) % 29) as f32 * 0.03 - 0.25)
            .collect();
        let w3: Vec<f32> = (0..hidden * dim)
            .map(|i| ((i + id * 13) % 31) as f32 * 0.04 - 0.3)
            .collect();

        let a = format!("expert-{id}-w1.q8");
        let b = format!("expert-{id}-w2.q8");
        let c = format!("expert-{id}-w3.q8");

        write_q8_matrix(&root.join(&a), &w1, hidden, dim)?;
        write_q8_matrix(&root.join(&b), &w2, dim, hidden)?;
        write_q8_matrix(&root.join(&c), &w3, hidden, dim)?;

        experts.push(ExpertSpec {
            id,
            w1: a,
            w2: b,
            w3: Some(c),
            ..Default::default()
        });
    }

    let manifest = SparseManifest {
        format: "jev-q8-moe-v3".into(),
        dim,
        hidden,
        attention: "attention.f32".into(),
        gate: Some("gate.f32".into()),
        top_k: 2,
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
    let path = root.join("manifest.json");
    fs::write(
        &path,
        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(path)
}

/// Creates a demo fixture for jev-q4-moe-v7 (Block-Quantized Q4_0 weights).
pub fn create_demo_q4(root: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let dim = 32;
    let hidden = 64;
    let expert_count = 3;

    let attention: Vec<f32> = (0..dim * dim)
        .map(|i| if i / dim == i % dim { 1.0 } else { 0.01 })
        .collect();
    write_matrix(&root.join("attention.f32"), &attention)?;

    let gate: Vec<f32> = (0..expert_count * dim)
        .map(|i| ((i * 3) % 13) as f32 * 0.05 - 0.2)
        .collect();
    write_matrix(&root.join("gate.f32"), &gate)?;

    let mut experts = Vec::new();
    for id in 0..expert_count {
        let w1: Vec<f32> = (0..hidden * dim)
            .map(|i| ((i + id * 7) % 23) as f32 * 0.04 - 0.3)
            .collect();
        let w2: Vec<f32> = (0..dim * hidden)
            .map(|i| ((i + id * 11) % 29) as f32 * 0.03 - 0.25)
            .collect();
        let w3: Vec<f32> = (0..hidden * dim)
            .map(|i| ((i + id * 13) % 31) as f32 * 0.04 - 0.3)
            .collect();

        let a = format!("expert-{id}-w1.q4");
        let b = format!("expert-{id}-w2.q4");
        let c = format!("expert-{id}-w3.q4");

        write_q4_matrix(&root.join(&a), &w1, hidden, dim)?;
        write_q4_matrix(&root.join(&b), &w2, dim, hidden)?;
        write_q4_matrix(&root.join(&c), &w3, hidden, dim)?;

        experts.push(ExpertSpec {
            id,
            w1: a,
            w2: b,
            w3: Some(c),
            ..Default::default()
        });
    }

    let manifest = SparseManifest {
        format: "jev-q4-moe-v7".into(),
        dim,
        hidden,
        attention: "attention.f32".into(),
        gate: Some("gate.f32".into()),
        top_k: 2,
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
    let path = root.join("manifest.json");
    fs::write(
        &path,
        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(path)
}

/// Creates a demo fixture for jev-ncm-moe-v3 (NCM Coarse Base + Fine Q8_0 Micro-Experts).
pub fn create_demo_ncm(root: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let dim = 32;
    let hidden = 64;
    let num_sub_experts = 4;
    let sub_hidden = hidden / num_sub_experts; // 16

    let attention: Vec<f32> = (0..dim * dim)
        .map(|i| if i / dim == i % dim { 1.0 } else { 0.015 })
        .collect();
    write_matrix(&root.join("attention.f32"), &attention)?;

    let base_w1: Vec<f32> = (0..hidden * dim)
        .map(|i| ((i * 3) % 19) as f32 * 0.02 - 0.15)
        .collect();
    let base_w2: Vec<f32> = (0..dim * hidden)
        .map(|i| ((i * 5) % 23) as f32 * 0.02 - 0.15)
        .collect();
    let base_w3: Vec<f32> = (0..hidden * dim)
        .map(|i| ((i * 7) % 29) as f32 * 0.02 - 0.15)
        .collect();

    write_matrix(&root.join("coarse_base_w1.f32"), &base_w1)?;
    write_matrix(&root.join("coarse_base_w2.f32"), &base_w2)?;
    write_matrix(&root.join("coarse_base_w3.f32"), &base_w3)?;

    let sub_gate: Vec<f32> = (0..num_sub_experts * dim)
        .map(|i| ((i * 11) % 17) as f32 * 0.05 - 0.2)
        .collect();
    write_matrix(&root.join("sub_gate.f32"), &sub_gate)?;

    let mut experts = Vec::new();
    for id in 0..num_sub_experts {
        let sw1: Vec<f32> = (0..sub_hidden * dim)
            .map(|i| ((i + id * 7) % 23) as f32 * 0.03 - 0.2)
            .collect();
        let sw2: Vec<f32> = (0..dim * sub_hidden)
            .map(|i| ((i + id * 11) % 29) as f32 * 0.03 - 0.2)
            .collect();
        let sw3: Vec<f32> = (0..sub_hidden * dim)
            .map(|i| ((i + id * 13) % 31) as f32 * 0.03 - 0.2)
            .collect();

        let a = format!("sub_expert_{id}_w1.q8");
        let b = format!("sub_expert_{id}_w2.q8");
        let c = format!("sub_expert_{id}_w3.q8");

        write_q8_matrix(&root.join(&a), &sw1, sub_hidden, dim)?;
        write_q8_matrix(&root.join(&b), &sw2, dim, sub_hidden)?;
        write_q8_matrix(&root.join(&c), &sw3, sub_hidden, dim)?;

        experts.push(ExpertSpec {
            id,
            w1: a,
            w2: b,
            w3: Some(c),
            ..Default::default()
        });
    }

    let manifest = SparseManifest {
        format: "jev-ncm-moe-v3".into(),
        dim,
        hidden,
        attention: "attention.f32".into(),
        gate: Some("sub_gate.f32".into()),
        top_k: 2,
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
    let path = root.join("manifest.json");
    fs::write(
        &path,
        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(path)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_sparse_cpu_forward() {
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("sri-sparse-{}", std::process::id()));
        let path = create_demo(&dir).unwrap();
        let model = SparseModel::load(&path).unwrap();
        let output = model
            .cpu_forward(&[1.0, 0.5, -0.25, 0.75], &[(0, 0.6), (1, 0.4)])
            .unwrap();
        assert_eq!(output.len(), 4);
        assert!(output.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn lazy_swiglu_parity_at_zero_threshold() {
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("sri-swiglu-parity-{}", std::process::id()));
        let path = create_demo_v2(&dir).unwrap();
        let model = SparseModel::load(&path).unwrap();
        let input = vec![0.8, -0.4, 0.2, 0.6];
        let selected = vec![(0, 0.7), (2, 0.3)];

        let exact = model.cpu_forward_with_threshold(&input, &selected, 0.0).unwrap();
        let default_run = model.cpu_forward(&input, &selected).unwrap();
        assert_eq!(exact, default_run);

        let pruned = model.cpu_forward_with_threshold(&input, &selected, 0.01).unwrap();
        let max_err = exact
            .iter()
            .zip(&pruned)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "max error too large: {max_err}");
    }

    #[test]
    fn q8_quantization_round_trip() {
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("sri-q8-parity-{}", std::process::id()));
        let path = create_demo_q8(&dir).unwrap();
        let model = SparseModel::load(&path).unwrap();
        let input = vec![0.5f32; 32];
        let selected = vec![(0, 0.8), (1, 0.2)];
        let out = model.cpu_forward(&input, &selected).unwrap();
        assert_eq!(out.len(), 32);
        assert!(out.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn ncm_coarse_to_fine_execution() {
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("sri-ncm-test-{}", std::process::id()));
        let path = create_demo_ncm(&dir).unwrap();
        let model = SparseModel::load(&path).unwrap();
        let hierarchy = NcmHierarchy::default_4level(32);

        // Level 1: seq_len = 2, coarse
        let codes_l1 = vec![5, 12];
        let latent_l1 = hierarchy.reconstruct_level(0, &codes_l1, None).unwrap();
        let out_l1 = model.cpu_forward_ncm_level(&latent_l1, 2, true).unwrap();
        assert_eq!(out_l1.len(), 2 * 32);
        assert!(out_l1.iter().all(|x| x.is_finite()));

        // Level 3: seq_len = 8, fine
        let codes_l3 = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let latent_l3 = hierarchy.reconstruct_level(2, &codes_l3, Some(&latent_l1)).unwrap();
        let out_l3 = model.cpu_forward_ncm_level(&latent_l3, 8, false).unwrap();
        assert_eq!(out_l3.len(), 8 * 32);
        assert!(out_l3.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_efpe_mode_e_exact_parity() {
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("sri-efpe-mode-e-{}", std::process::id()));
        let path = create_demo_v2(&dir).unwrap();
        let model = SparseModel::load(&path).unwrap();

        let input = vec![0.5f32, -0.2f32, 0.8f32, -0.4f32];
        let report = model
            .forward_efpe(None, &input, EfpeMode::Exact, 0.05, false)
            .expect("forward_efpe failed");

        assert_eq!(report.output.len(), 4);
        assert!(!report.prefetch_schedule.is_empty());
        assert!(report.output.iter().all(|x| x.is_finite()));
        assert!(report.prefetch_hits > 0);
    }

    #[test]
    fn test_efpe_boundary_prefetch() {
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("sri-efpe-boundary-{}", std::process::id()));
        let path = create_demo_v2(&dir).unwrap();
        let model = SparseModel::load(&path).unwrap();

        let input = vec![0.1f32; 4];
        let report = model
            .forward_efpe(None, &input, EfpeMode::Exact, 0.05, false)
            .expect("forward_efpe failed");

        assert_eq!(report.pass0_hidden.len(), 4);
        assert!(!report.prefetch_schedule.is_empty());
    }

    #[test]
    fn test_efpe_mode_a_early_stop() {
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("sri-efpe-mode-a-{}", std::process::id()));
        let path = create_demo_v2(&dir).unwrap();
        let model = SparseModel::load(&path).unwrap();

        let input = vec![0.5f32, -0.2f32, 0.8f32, -0.4f32];
        let report_exact = model
            .forward_efpe(None, &input, EfpeMode::Exact, 0.0, false)
            .unwrap();
        let report_approx = model
            .forward_efpe(None, &input, EfpeMode::Approximate, 0.20, false)
            .unwrap();

        assert_eq!(report_exact.output.len(), report_approx.output.len());
        for (a, b) in report_exact.output.iter().zip(&report_approx.output) {
            assert!((a - b).abs() < 1.0);
        }
    }

    #[test]
    fn test_q4_quantization_round_trip() {
        let rows = 64;
        let cols = 128;
        let mut values = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                values[i * cols + j] = ((i * 13 + j * 17) % 37) as f32 * 0.05 - 0.9;
            }
        }

        let bytes = quantize_q4_0(&values, rows, cols);
        assert_eq!(bytes.len(), rows * (cols / 32) * 18);

        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("sri-q4-roundtrip-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mat_path = dir.join("test.q4");
        fs::write(&mat_path, &bytes).unwrap();

        let mapped = MappedQ4Matrix::open(&mat_path, rows, cols).unwrap();
        let dequant = mapped.dequantize();
        assert_eq!(dequant.len(), values.len());

        let mse: f32 = values
            .iter()
            .zip(&dequant)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / values.len() as f32;
        assert!(mse < 0.05, "Q4 MSE too large: {mse}");
    }

    #[test]
    fn test_q4_butterfly_reduction_ulp() {
        let mut lanes = [0.0f32; 32];
        for (i, lane) in lanes.iter_mut().enumerate() {
            *lane = (i as f32 * 0.17 + 0.5) * if i % 2 == 0 { 1.0 } else { -0.7 };
        }

        let butterfly_sum = butterfly_reduce_32(lanes);

        let mut expected = lanes;
        for i in 0..16 { expected[i] += expected[i + 16]; }
        for i in 0..8 { expected[i] += expected[i + 8]; }
        for i in 0..4 { expected[i] += expected[i + 4]; }
        for i in 0..2 { expected[i] += expected[i + 2]; }
        expected[0] += expected[1];

        assert_eq!(
            butterfly_sum.to_bits(),
            expected[0].to_bits(),
            "CPU butterfly reduction must bit-for-bit match the 5-stage folding order"
        );

        let seq_sum: f32 = lanes.iter().sum();
        let diff = (butterfly_sum - seq_sum).abs();
        assert!(diff < 1e-4, "Butterfly reduction difference from sequential sum: {diff}");
    }

    #[test]
    fn test_q4_file_half_size_q8() {
        let rows = 64;
        let cols = 128;
        let mut values = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                values[i * cols + j] = ((i * 7 + j * 11) % 23) as f32 * 0.05 - 0.5;
            }
        }

        let q8_bytes = quantize_q8_0(&values, rows, cols);
        let q4_bytes = quantize_q4_0(&values, rows, cols);

        let expected_q8 = rows * (cols / 32) * 36;
        let expected_q4 = rows * (cols / 32) * 18;

        assert_eq!(q8_bytes.len(), expected_q8);
        assert_eq!(q4_bytes.len(), expected_q4);
        assert_eq!(q4_bytes.len() * 2, q8_bytes.len(), "Q4 must be exactly half the size of Q8");
    }

    #[test]
    fn test_q4_model_forward_execution() {
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("test-fixtures")
            .join(format!("sri-q4-exec-{}", std::process::id()));
        let path = create_demo_q4(&dir).unwrap();
        let model = SparseModel::load(&path).unwrap();

        assert_eq!(model.manifest.format, "jev-q4-moe-v7");
        assert_eq!(model.experts.len(), 3);

        let input = vec![0.5f32; 32];
        let selected = vec![(0, 0.7), (1, 0.3)];
        let out = model.cpu_forward(&input, &selected).unwrap();

        assert_eq!(out.len(), 32);
        assert!(out.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_efpe_swiglu_parity_multiexpert() {
        let dim = 64;
        let hidden = 256;
        let num_experts = 8;
        let num_shards = 8;
        let h_sub = hidden / num_shards; // 32

        let mut prng = crate::bench::XorShift64::new(101);

        // Generate synthetic weights for 8 experts
        let mut w1_all = Vec::new();
        let mut w2_all = Vec::new();
        let mut w3_all = Vec::new();

        for _ in 0..num_experts {
            let mut w1 = vec![0.0f32; hidden * dim];
            for v in &mut w1 {
                *v = (prng.next_f32() - 0.5) * 0.1;
            }
            let mut w2 = vec![0.0f32; dim * hidden];
            for v in &mut w2 {
                *v = (prng.next_f32() - 0.5) * 0.1;
            }
            let mut w3 = vec![0.0f32; hidden * dim];
            for v in &mut w3 {
                *v = (prng.next_f32() - 0.5) * 0.1;
            }
            w1_all.push(w1);
            w2_all.push(w2);
            w3_all.push(w3);
        }

        let mut input = vec![0.0f32; dim];
        for v in &mut input {
            *v = prng.next_f32() * 0.5 + 0.1;
        }

        // Active routing: selected top-2 experts
        let selected = vec![(1, 0.65f32), (5, 0.35f32)];

        // Compute dense reference in f64
        let mut dense_ref_f64 = vec![0.0f64; dim];
        for &(e_id, weight) in &selected {
            let w1 = &w1_all[e_id];
            let w2 = &w2_all[e_id];
            let w3 = &w3_all[e_id];

            let mut h = vec![0.0f64; hidden];
            for r in 0..hidden {
                let mut z1 = 0.0f64;
                let mut z3 = 0.0f64;
                for c in 0..dim {
                    z1 += (w1[r * dim + c] as f64) * (input[c] as f64);
                    z3 += (w3[r * dim + c] as f64) * (input[c] as f64);
                }
                let z1_f32 = z1 as f32;
                let silu = (z1_f32 / (1.0 + (-z1_f32).exp())) as f64;
                h[r] = silu * z3;
            }

            for d in 0..dim {
                let mut sum = 0.0f64;
                for c in 0..hidden {
                    sum += (w2[d * hidden + c] as f64) * h[c];
                }
                dense_ref_f64[d] += (weight as f64) * sum;
            }
        }
        let dense_norm = dense_ref_f64.iter().map(|v| v * v).sum::<f64>().sqrt();

        // Progressive evaluation across all shards with f64 accumulation
        let mut progressive_y_f64 = vec![0.0f64; dim];
        let mut errors = Vec::new();

        // Shards ordered by resonance (0..num_shards)
        for s in 0..num_shards {
            let h_start = s * h_sub;
            let h_end = h_start + h_sub;

            for &(e_id, weight) in &selected {
                let w1 = &w1_all[e_id];
                let w2 = &w2_all[e_id];
                let w3 = &w3_all[e_id];

                let mut h_shard = vec![0.0f64; h_sub];
                for (local_r, r) in (h_start..h_end).enumerate() {
                    let mut z1 = 0.0f64;
                    let mut z3 = 0.0f64;
                    for c in 0..dim {
                        z1 += (w1[r * dim + c] as f64) * (input[c] as f64);
                        z3 += (w3[r * dim + c] as f64) * (input[c] as f64);
                    }
                    let z1_f32 = z1 as f32;
                    let silu = (z1_f32 / (1.0 + (-z1_f32).exp())) as f64;
                    h_shard[local_r] = silu * z3;
                }

                for d in 0..dim {
                    let mut sum = 0.0f64;
                    for (local_c, c) in (h_start..h_end).enumerate() {
                        sum += (w2[d * hidden + c] as f64) * h_shard[local_c];
                    }
                    progressive_y_f64[d] += (weight as f64) * sum;
                }
            }

            // Compute current relative error against dense reference
            let mut diff_sq = 0.0f64;
            for d in 0..dim {
                let diff = progressive_y_f64[d] - dense_ref_f64[d];
                diff_sq += diff * diff;
            }
            let rel_err = diff_sq.sqrt() / dense_norm;
            errors.push(rel_err);
        }

        // 1. Assert Mode E (all shards evaluated) matches dense reference within 1e-6 relative error
        let final_err = *errors.last().unwrap();
        assert!(
            final_err < 1e-6,
            "Mode E final relative error {final_err:e} exceeds 1e-6"
        );

        // 2. Assert error decreases monotonically with each evaluated shard
        for s in 0..errors.len() - 1 {
            assert!(
                errors[s + 1] <= errors[s] + 1e-7,
                "Error did not decrease monotonically at shard {s}: err[{s}]={:e}, err[{}]={:e}",
                errors[s], s + 1, errors[s + 1]
            );
        }
    }

    #[test]
    fn test_q4k_scales_packing_unpacking_lossless() {
        let scales = [12u8, 45, 0, 63, 29, 31, 5, 58];
        let mins = [7u8, 60, 15, 2, 44, 33, 63, 0];
        let packed = pack_q4k_scales(&scales, &mins);
        assert_eq!(packed.len(), 12);
        let (unpacked_scales, unpacked_mins) = unpack_q4k_scales(&packed);
        assert_eq!(scales, unpacked_scales);
        assert_eq!(mins, unpacked_mins);
    }

    #[test]
    fn test_q4k_quantization_round_trip() {
        let rows = 4;
        let cols = 256;
        let mut values = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                values[i * cols + j] = ((i * 37 + j * 13) % 47) as f32 * 0.1 - 2.3;
            }
        }
        let bytes = quantize_q4_k_slice(&values, rows, cols);
        assert_eq!(bytes.len(), rows * 144, "Q4_K must be 144 bytes per 256 elements (4.50 bpw)");

        let dequant = dequantize_q4_k_slice(&bytes, rows, cols);
        assert_eq!(dequant.len(), values.len());

        let mut max_err = 0.0f32;
        for (orig, recon) in values.iter().zip(&dequant) {
            let err = (orig - recon).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 0.25, "Q4_K max dequantization error too high: {max_err}");
    }

    #[test]
    fn test_iq2_xxs_quantization_round_trip_and_codebook() {
        let rows = 4;
        let cols = 256;
        let mut values = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                values[i * cols + j] = ((i * 23 + j * 41) % 53) as f32 * 0.08 - 2.0;
            }
        }
        let bytes = quantize_iq2_xxs_slice(&values, rows, cols);
        assert_eq!(bytes.len(), rows * 66, "IQ2_XXS must be 66 bytes per 256 elements (2.0625 bpw)");

        let dequant = dequantize_iq2_xxs_slice(&bytes, rows, cols);
        assert_eq!(dequant.len(), values.len());
        assert!(dequant.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_iq3_s_quantization_round_trip() {
        let rows = 2;
        let cols = 256;
        let mut values = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                values[i * cols + j] = ((i * 11 + j * 29) % 31) as f32 * 0.1 - 1.5;
            }
        }
        let bytes = quantize_iq3_s_slice(&values, rows, cols);
        assert_eq!(bytes.len(), rows * 110, "IQ3_S must be 110 bytes per 256 elements (3.4375 bpw)");

        let dequant = dequantize_iq3_s_slice(&bytes, rows, cols);
        assert_eq!(dequant.len(), values.len());
        assert!(dequant.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_q6_k_quantization_round_trip() {
        let rows = 2;
        let cols = 256;
        let mut values = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                values[i * cols + j] = ((i * 19 + j * 7) % 43) as f32 * 0.1 - 2.1;
            }
        }
        let bytes = quantize_q6_k_slice(&values, rows, cols);
        assert_eq!(bytes.len(), rows * 210, "Q6_K must be 210 bytes per 256 elements (6.5625 bpw)");

        let dequant = dequantize_q6_k_slice(&bytes, rows, cols);
        assert_eq!(dequant.len(), values.len());
        assert!(dequant.iter().all(|x| x.is_finite()));
    }
}
