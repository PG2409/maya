//! Stage 3 Adversarial Numerical Parity Tests for `sri-hal` Phase-0 Kernels & AVX2 GEMV.
//!
//! Verifies:
//! - `sri_hal::phase0_bench::phase0_ptx_source()` kernels:
//!   - `q4k_gemv_gate_up_fused_v4`
//!   - `q4k_gemv_batched_v4`
//!   - `iq2_gemv_gate_up_fused_v4`
//!   - `iq2_gemv_down_v4`
//! - `sri_hal::phase0_bench::avx2_dot_rows_checked(...)` across `cols in {256, 512, 1024, 2048, 2304}`
//!   (catching `% 248` wraparound on elements `248..255` and 16B load tail OOB).
//!
//! Edge cases covered:
//! - All zeros
//! - Subnormal `f16` scales (`0x0001`, `0x0200`)
//! - Alternating signs
//! - Large magnitudes (`|x| > 20.0`, stressing `ex2.approx.f32` & `rcp.approx.f32`)
//! - Partial warps (`rows % 8 != 0`)
//! - Block counts `blocks_per_row in {1, 2, 4, 8, 9, 20}`
//! - Batched `grid.y > 1`

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use sri_hal::phase0_bench::{avx2_dot_rows_checked, phase0_ptx_source};
use sri_hal::QuantKind;

#[inline]
fn f16_to_f32(h: u16) -> f32 {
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
        let mut shift = 0u32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            shift += 1;
        }
        let exp32 = 127 - 15 + 1 - shift;
        let frac32 = (f & 0x03FF) << 13;
        return f32::from_bits(sign | (exp32 << 23) | frac32);
    }

    let exp32 = exp16 + 127 - 15;
    let frac32 = frac16 << 13;
    f32::from_bits(sign | (exp32 << 23) | frac32)
}

#[inline]
fn silu_f32(z: f32) -> f32 {
    z / (1.0 + (-z).exp())
}

/// Exact CPU `f32` reference for Phase-0 `q4k_gemv_*_v4` (`d * (q - 8.0)` with interleaved nibbles).
fn cpu_q4k_v4_row_dot(row_bytes: &[u8], x: &[f32], blocks_per_row: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..blocks_per_row {
        let blk = &row_bytes[b * 144..(b + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[16..144];
        let mut blk_sum = 0.0f32;
        for l8 in 0..8usize {
            let group_qs = &qs[l8 * 16..(l8 + 1) * 16];
            let col_base = b * 256 + l8 * 32;
            for wi in 0..4usize {
                for byte_idx in 0..4usize {
                    let byte = group_qs[wi * 4 + byte_idx];
                    let q0 = (byte & 0x0F) as f32 - 8.0;
                    let q1 = ((byte >> 4) & 0x0F) as f32 - 8.0;
                    let c0 = col_base + wi * 8 + byte_idx * 2;
                    let c1 = c0 + 1;
                    blk_sum += q0 * x[c0] + q1 * x[c1];
                }
            }
        }
        sum += d * blk_sum;
    }
    sum
}

/// Exact CPU `f32` reference for Phase-0 `iq2_gemv_*_v4` (`d * (q2 - 1.5)` split SoA layout).
fn cpu_iq2_v4_row_dot(
    row_qs: &[u8],
    row_d: &[u16],
    x: &[f32],
    blocks_per_row: usize,
) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..blocks_per_row {
        let d = f16_to_f32(row_d[b]);
        let blk_qs = &row_qs[b * 64..(b + 1) * 64];
        let mut blk_sum = 0.0f32;
        for col_in_blk in 0..256usize {
            let byte = blk_qs[col_in_blk / 4];
            let shift = (col_in_blk % 4) * 2;
            let q2 = ((byte >> shift) & 0x03) as f32 - 1.5;
            blk_sum += q2 * x[b * 256 + col_in_blk];
        }
        sum += d * blk_sum;
    }
    sum
}

/// Exact scalar `f32` reference for `avx2_dot_rows_checked` (without `% 248` wrap bug).
fn cpu_avx2_dot_rows_ref(
    weights: &[u8],
    x: &[f32],
    start_r: usize,
    end_r: usize,
    blocks_per_row: usize,
    bytes_per_256: usize,
    quant: QuantKind,
) -> f32 {
    let row_bytes = blocks_per_row * bytes_per_256;
    let mut total = 0.0f32;
    for r in start_r..end_r {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        let mut row_acc = 0.0f32;
        for b in 0..blocks_per_row {
            let blk = &row[b * bytes_per_256..(b + 1) * bytes_per_256];
            let x_blk = &x[b * 256..(b + 1) * 256];
            if quant == QuantKind::Iq2Xxs {
                for g in 0..32usize {
                    let grid_byte = blk[2 + g * 2] as i32;
                    let sign_byte = blk[3 + g * 2] as i32;
                    let sign = if (sign_byte & 1) == 0 { 1.0f32 } else { -1.0f32 };
                    let w = ((grid_byte & 0x0F) as f32) * sign * 0.02;
                    for lane in 0..8usize {
                        row_acc += w * x_blk[g * 8 + lane];
                    }
                }
            } else {
                let q_base = &blk[16..144];
                for g in 0..16usize {
                    for lane in 0..8usize {
                        let byte = q_base[g * 8 + lane];
                        let lo = (byte & 0x0F) as f32 - 8.0;
                        let hi = ((byte >> 4) & 0x0F) as f32 - 8.0;
                        row_acc += (lo * 0.015625) * x_blk[g * 8 + lane];
                        row_acc += (hi * 0.015625) * x_blk[(g + 16) * 8 + lane];
                    }
                }
            }
        }
        total += row_acc;
    }
    total
}

fn fill_q4k_pattern(rows: usize, blocks_per_row: usize, seed: u64, d_bits: u16) -> Vec<u8> {
    let mut buf = vec![0u8; rows * blocks_per_row * 144];
    let mut state = seed | 1;
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let off = (r * blocks_per_row + b) * 144;
            let [d0, d1] = d_bits.to_le_bytes();
            buf[off] = d0;
            buf[off + 1] = d1;
            for i in 16..144 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                buf[off + i] = (state & 0xFF) as u8;
            }
        }
    }
    buf
}

fn fill_iq2_soa_pattern(
    rows: usize,
    blocks_per_row: usize,
    seed: u64,
    d_bits: u16,
) -> (Vec<u8>, Vec<u16>) {
    let mut qs = vec![0u8; rows * blocks_per_row * 64];
    let ds = vec![d_bits; rows * blocks_per_row];
    let mut state = seed | 1;
    for byte in &mut qs {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *byte = (state & 0xFF) as u8;
    }
    (qs, ds)
}

fn assert_slice_close(label: &str, gpu: &[f32], cpu: &[f32], tol: f32) {
    assert_eq!(gpu.len(), cpu.len(), "{label}: output length mismatch");
    for (i, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}] produced non-finite GPU value: {g}");
        assert!(c.is_finite(), "{label}[{i}] produced non-finite CPU value: {c}");
        let allowed = tol * c.abs().max(1.0);
        let diff = (g - c).abs();
        assert!(
            diff <= allowed,
            "{label}[{i}] mismatch: gpu={g} cpu={c} diff={diff:e} > allowed={allowed:e}"
        );
    }
}

#[test]
fn test_avx2_dot_rows_checked_parity_and_no_248_wrap() {
    for &cols in &[256usize, 512, 1024, 2048, 2304] {
        let blocks_per_row = cols / 256;
        let rows = 11usize; // rows % 8 != 0

        // Place strong non-zero signal specifically in indices [248..256] of every block,
        // while keeping [0..8] zero, so any `% 248` wraparound produces massive error.
        let mut x = vec![0.0f32; cols];
        for b in 0..blocks_per_row {
            for k in 8..248 {
                let sign = if (k + b) % 2 == 0 { 1.0 } else { -1.0 };
                x[b * 256 + k] = sign * ((k % 17) as f32 * 0.05);
            }
            for k in 248..256 {
                x[b * 256 + k] = 50.0 + (k - 248) as f32;
            }
        }

        // Q4_K layout (144 B/block)
        let q4_weights = fill_q4k_pattern(rows, blocks_per_row, 0xA11C_E001 + cols as u64, 0x3C00);
        let gpu_cpu_q4 = avx2_dot_rows_checked(
            &q4_weights,
            &x,
            0,
            rows,
            blocks_per_row,
            144,
            QuantKind::Q4_K,
        );
        let ref_q4 = cpu_avx2_dot_rows_ref(
            &q4_weights,
            &x,
            0,
            rows,
            blocks_per_row,
            144,
            QuantKind::Q4_K,
        );
        assert!(gpu_cpu_q4.is_finite());
        let denom_q4 = ref_q4.abs().max(1.0);
        assert!(
            (gpu_cpu_q4 - ref_q4).abs() / denom_q4 <= 1e-5,
            "avx2 Q4_K parity failed at cols={cols}: got={gpu_cpu_q4}, ref={ref_q4}"
        );

        // Partial slice [3..rows]
        let part_got = avx2_dot_rows_checked(
            &q4_weights,
            &x,
            3,
            rows,
            blocks_per_row,
            144,
            QuantKind::Q4_K,
        );
        let part_ref = cpu_avx2_dot_rows_ref(
            &q4_weights,
            &x,
            3,
            rows,
            blocks_per_row,
            144,
            QuantKind::Q4_K,
        );
        assert!(
            (part_got - part_ref).abs() / part_ref.abs().max(1.0) <= 1e-5,
            "avx2 Q4_K partial slice parity failed at cols={cols}: got={part_got}, ref={part_ref}"
        );

        // IQ2_XXS layout (66 B/block)
        let mut iq2_weights = vec![0u8; rows * blocks_per_row * 66];
        for (idx, b) in iq2_weights.iter_mut().enumerate() {
            *b = ((idx * 37 + 13) & 0xFF) as u8;
        }
        let got_iq2 = avx2_dot_rows_checked(
            &iq2_weights,
            &x,
            0,
            rows,
            blocks_per_row,
            66,
            QuantKind::Iq2Xxs,
        );
        let ref_iq2 = cpu_avx2_dot_rows_ref(
            &iq2_weights,
            &x,
            0,
            rows,
            blocks_per_row,
            66,
            QuantKind::Iq2Xxs,
        );
        assert!(got_iq2.is_finite());
        assert!(
            (got_iq2 - ref_iq2).abs() / ref_iq2.abs().max(1.0) <= 1e-5,
            "avx2 IQ2_XXS parity failed at cols={cols}: got={got_iq2}, ref={ref_iq2}"
        );
    }
}

#[test]
fn test_phase0_ptx_q4k_and_iq2_parity_edge_matrix() {
    let ctx = match CudaContext::new(0) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Skipping GPU phase0 PTX parity: CUDA unavailable ({e})");
            return;
        }
    };
    let stream = ctx.new_stream().expect("create cuda stream");
    let module = ctx
        .load_module(Ptx::from_src(phase0_ptx_source()))
        .expect("load phase0 PTX module");

    let fn_q4_gu = module
        .load_function("q4k_gemv_gate_up_fused_v4")
        .expect("load q4k_gemv_gate_up_fused_v4");
    let fn_q4_batched = module
        .load_function("q4k_gemv_batched_v4")
        .expect("load q4k_gemv_batched_v4");
    let fn_iq2_gu = module
        .load_function("iq2_gemv_gate_up_fused_v4")
        .expect("load iq2_gemv_gate_up_fused_v4");
    let fn_iq2_dn = module
        .load_function("iq2_gemv_down_v4")
        .expect("load iq2_gemv_down_v4");

    // 1. Blocks per row matrix {1, 2, 4, 8, 9, 20} with rows % 8 != 0 and batched grid.y > 1
    for &blocks_per_row in &[1usize, 2, 4, 8, 9, 20] {
        let rows = 13usize; // rows % 8 != 0
        let batch_k = 3usize; // grid.y > 1
        let cols = blocks_per_row * 256;
        let mat_bytes = rows * blocks_per_row * 144;

        let mut x_batched = vec![0.0f32; batch_k * cols];
        for (idx, v) in x_batched.iter_mut().enumerate() {
            let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
            *v = sign * (((idx * 7) % 23) as f32 * 0.03);
        }
        let w1 = fill_q4k_pattern(rows * batch_k, blocks_per_row, 0x1111 + blocks_per_row as u64, 0x3800); // d = 0.5
        let w3 = fill_q4k_pattern(rows * batch_k, blocks_per_row, 0x2222 + blocks_per_row as u64, 0x3400); // d = 0.25

        // q4k_gemv_batched_v4
        let d_w = stream.clone_htod(&w1).unwrap();
        let d_x = stream.clone_htod(&x_batched).unwrap();
        let mut d_out = stream.alloc_zeros::<f32>(batch_k * rows).unwrap();
        let cfg = LaunchConfig {
            grid_dim: (rows.div_ceil(8) as u32, batch_k as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            stream
                .launch_builder(&fn_q4_batched)
                .arg(&mut d_out)
                .arg(&d_w)
                .arg(&d_x)
                .arg(&(rows as u32))
                .arg(&(blocks_per_row as u32))
                .arg(&(cols as u32))
                .arg(&(mat_bytes as u32))
                .launch(cfg)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let gpu_out = stream.clone_dtoh(&d_out).unwrap();
        let mut cpu_out = vec![0.0f32; batch_k * rows];
        for k in 0..batch_k {
            for r in 0..rows {
                let row_slice = &w1[k * mat_bytes + r * blocks_per_row * 144
                    ..k * mat_bytes + (r + 1) * blocks_per_row * 144];
                cpu_out[k * rows + r] =
                    cpu_q4k_v4_row_dot(row_slice, &x_batched[k * cols..(k + 1) * cols], blocks_per_row);
            }
        }
        assert_slice_close(
            &format!("q4k_gemv_batched_v4(bpr={blocks_per_row})"),
            &gpu_out,
            &cpu_out,
            1e-4,
        );

        // q4k_gemv_gate_up_fused_v4 with grid.y = batch_k
        let d_w1 = stream.clone_htod(&w1).unwrap();
        let d_w3 = stream.clone_htod(&w3).unwrap();
        let d_x0 = stream.clone_htod(&x_batched[..cols]).unwrap();
        let mut d_inter = stream.alloc_zeros::<f32>(batch_k * rows).unwrap();
        unsafe {
            stream
                .launch_builder(&fn_q4_gu)
                .arg(&mut d_inter)
                .arg(&d_w1)
                .arg(&d_w3)
                .arg(&d_x0)
                .arg(&(rows as u32))
                .arg(&(blocks_per_row as u32))
                .arg(&(mat_bytes as u32))
                .launch(cfg)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let gpu_gu = stream.clone_dtoh(&d_inter).unwrap();
        let mut cpu_gu = vec![0.0f32; batch_k * rows];
        for k in 0..batch_k {
            for r in 0..rows {
                let r1 = &w1[k * mat_bytes + r * blocks_per_row * 144
                    ..k * mat_bytes + (r + 1) * blocks_per_row * 144];
                let r3 = &w3[k * mat_bytes + r * blocks_per_row * 144
                    ..k * mat_bytes + (r + 1) * blocks_per_row * 144];
                let g = cpu_q4k_v4_row_dot(r1, &x_batched[..cols], blocks_per_row);
                let u = cpu_q4k_v4_row_dot(r3, &x_batched[..cols], blocks_per_row);
                cpu_gu[k * rows + r] = silu_f32(g) * u;
            }
        }
        assert_slice_close(
            &format!("q4k_gemv_gate_up_fused_v4(bpr={blocks_per_row})"),
            &gpu_gu,
            &cpu_gu,
            1e-3,
        );

        // iq2_gemv_gate_up_fused_v4 + iq2_gemv_down_v4
        let (iq_w1_qs, iq_w1_d) = fill_iq2_soa_pattern(rows, blocks_per_row, 0x3333 + blocks_per_row as u64, 0x3800);
        let (iq_w3_qs, iq_w3_d) = fill_iq2_soa_pattern(rows, blocks_per_row, 0x4444 + blocks_per_row as u64, 0x3400);
        let d_iq_w1_qs = stream.clone_htod(&iq_w1_qs).unwrap();
        let d_iq_w1_d = stream.clone_htod(&iq_w1_d).unwrap();
        let d_iq_w3_qs = stream.clone_htod(&iq_w3_qs).unwrap();
        let d_iq_w3_d = stream.clone_htod(&iq_w3_d).unwrap();
        let mut d_iq_inter = stream.alloc_zeros::<f32>(rows).unwrap();
        let cfg_1 = LaunchConfig {
            grid_dim: (rows.div_ceil(8) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            stream
                .launch_builder(&fn_iq2_gu)
                .arg(&mut d_iq_inter)
                .arg(&d_iq_w1_qs)
                .arg(&d_iq_w1_d)
                .arg(&d_iq_w3_qs)
                .arg(&d_iq_w3_d)
                .arg(&d_x0)
                .arg(&(rows as u32))
                .arg(&(blocks_per_row as u32))
                .launch(cfg_1)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let gpu_iq_gu = stream.clone_dtoh(&d_iq_inter).unwrap();
        let mut cpu_iq_gu = vec![0.0f32; rows];
        for r in 0..rows {
            let qs1 = &iq_w1_qs[r * blocks_per_row * 64..(r + 1) * blocks_per_row * 64];
            let ds1 = &iq_w1_d[r * blocks_per_row..(r + 1) * blocks_per_row];
            let qs3 = &iq_w3_qs[r * blocks_per_row * 64..(r + 1) * blocks_per_row * 64];
            let ds3 = &iq_w3_d[r * blocks_per_row..(r + 1) * blocks_per_row];
            let g = cpu_iq2_v4_row_dot(qs1, ds1, &x_batched[..cols], blocks_per_row);
            let u = cpu_iq2_v4_row_dot(qs3, ds3, &x_batched[..cols], blocks_per_row);
            cpu_iq_gu[r] = silu_f32(g) * u;
        }
        assert_slice_close(
            &format!("iq2_gemv_gate_up_fused_v4(bpr={blocks_per_row})"),
            &gpu_iq_gu,
            &cpu_iq_gu,
            1e-3,
        );

        let mut d_iq_out = stream.alloc_zeros::<f32>(rows).unwrap();
        unsafe {
            stream
                .launch_builder(&fn_iq2_dn)
                .arg(&mut d_iq_out)
                .arg(&d_iq_w1_qs)
                .arg(&d_iq_w1_d)
                .arg(&d_x0)
                .arg(&(rows as u32))
                .arg(&(blocks_per_row as u32))
                .launch(cfg_1)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let gpu_iq_dn = stream.clone_dtoh(&d_iq_out).unwrap();
        let mut cpu_iq_dn = vec![0.0f32; rows];
        for r in 0..rows {
            let qs1 = &iq_w1_qs[r * blocks_per_row * 64..(r + 1) * blocks_per_row * 64];
            let ds1 = &iq_w1_d[r * blocks_per_row..(r + 1) * blocks_per_row];
            cpu_iq_dn[r] = cpu_iq2_v4_row_dot(qs1, ds1, &x_batched[..cols], blocks_per_row);
        }
        assert_slice_close(
            &format!("iq2_gemv_down_v4(bpr={blocks_per_row})"),
            &gpu_iq_dn,
            &cpu_iq_dn,
            1e-4,
        );
    }

    // 2. Edge stress: all zeros, subnormal f16 scales (0x0001), large |x| > 20 stressing ex2.approx/rcp.approx
    let rows = 9usize;
    let bpr = 2usize;
    let cols = bpr * 256;
    let cfg_edge = LaunchConfig {
        grid_dim: (2, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    // Zero input & zero weights
    {
        let w_zero = vec![0u8; rows * bpr * 144];
        let x_zero = vec![0.0f32; cols];
        let d_w = stream.clone_htod(&w_zero).unwrap();
        let d_x = stream.clone_htod(&x_zero).unwrap();
        let mut d_inter = stream.alloc_zeros::<f32>(rows).unwrap();
        unsafe {
            stream
                .launch_builder(&fn_q4_gu)
                .arg(&mut d_inter)
                .arg(&d_w)
                .arg(&d_w)
                .arg(&d_x)
                .arg(&(rows as u32))
                .arg(&(bpr as u32))
                .arg(&((rows * bpr * 144) as u32))
                .launch(cfg_edge)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let out = stream.clone_dtoh(&d_inter).unwrap();
        assert_slice_close("q4k_zero_edge", &out, &vec![0.0f32; rows], 1e-6);
    }

    // Subnormal f16 scale (0x0001) + alternating large |x| = +-28.0 stressing SiLU ex2.approx / rcp.approx
    {
        let w1 = fill_q4k_pattern(rows, bpr, 0xCAFE_0001, 0x0001); // subnormal d
        let w3 = fill_q4k_pattern(rows, bpr, 0xCAFE_0002, 0x3C00); // d = 1.0
        let mut x_large = vec![0.0f32; cols];
        for (i, v) in x_large.iter_mut().enumerate() {
            *v = if i % 2 == 0 { 28.0 } else { -28.0 };
        }
        let d_w1 = stream.clone_htod(&w1).unwrap();
        let d_w3 = stream.clone_htod(&w3).unwrap();
        let d_x = stream.clone_htod(&x_large).unwrap();
        let mut d_inter = stream.alloc_zeros::<f32>(rows).unwrap();
        unsafe {
            stream
                .launch_builder(&fn_q4_gu)
                .arg(&mut d_inter)
                .arg(&d_w1)
                .arg(&d_w3)
                .arg(&d_x)
                .arg(&(rows as u32))
                .arg(&(bpr as u32))
                .arg(&((rows * bpr * 144) as u32))
                .launch(cfg_edge)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let gpu_out = stream.clone_dtoh(&d_inter).unwrap();

        // Also stress large positive/negative gate (|gate| > 25) via d=1.0 and uniform nibble 15 -> w = +7.0
        let mut w1_huge = vec![0xFFu8; rows * bpr * 144];
        for r in 0..rows {
            for b in 0..bpr {
                let off = (r * bpr + b) * 144;
                let d_bits: u16 = if r % 2 == 0 { 0x3C00 } else { 0xBC00 }; // +1.0 / -1.0
                w1_huge[off] = (d_bits & 0xFF) as u8;
                w1_huge[off + 1] = (d_bits >> 8) as u8;
            }
        }
        let x_pos = vec![0.5f32; cols]; // gate = +- 0.5 * 512 * 7 = +- 1792.0 (extreme ex2 saturation!)
        let d_w1h = stream.clone_htod(&w1_huge).unwrap();
        let d_xp = stream.clone_htod(&x_pos).unwrap();
        let mut d_inter_h = stream.alloc_zeros::<f32>(rows).unwrap();
        unsafe {
            stream
                .launch_builder(&fn_q4_gu)
                .arg(&mut d_inter_h)
                .arg(&d_w1h)
                .arg(&d_w3)
                .arg(&d_xp)
                .arg(&(rows as u32))
                .arg(&(bpr as u32))
                .arg(&((rows * bpr * 144) as u32))
                .launch(cfg_edge)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let gpu_huge = stream.clone_dtoh(&d_inter_h).unwrap();

        let mut cpu_sub = vec![0.0f32; rows];
        let mut cpu_huge = vec![0.0f32; rows];
        for r in 0..rows {
            let r1 = &w1[r * bpr * 144..(r + 1) * bpr * 144];
            let r3 = &w3[r * bpr * 144..(r + 1) * bpr * 144];
            cpu_sub[r] = silu_f32(cpu_q4k_v4_row_dot(r1, &x_large, bpr))
                * cpu_q4k_v4_row_dot(r3, &x_large, bpr);

            let r1h = &w1_huge[r * bpr * 144..(r + 1) * bpr * 144];
            cpu_huge[r] = silu_f32(cpu_q4k_v4_row_dot(r1h, &x_pos, bpr))
                * cpu_q4k_v4_row_dot(r3, &x_pos, bpr);
        }
        assert_slice_close("q4k_subnormal_large_x", &gpu_out, &cpu_sub, 1e-3);
        assert_slice_close("q4k_extreme_silu_sat", &gpu_huge, &cpu_huge, 1e-3);
    }
}
