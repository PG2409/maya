//! Stage 3 Numerical Parity Tests for `src/kernels.ptx` vs `src/sparse.rs` & `src/speculative.rs`.
//!
//! Compiles and runs directly against existing public `src/kernels.ptx` and `sri::sparse` /
//! `sri::speculative` / `sri::prefix_kv` symbols to expose GPU/CPU parity defects (including
//! `fused_swiglu_matvec_iq2_tefq` warp-shuffle cross-row corruption).

use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use sri_hal::{DeviceBufHandle, IndirectDeviceDescriptor};
use sri::sparse::{
    dequantize_iq2_xxs_slice, f16_to_f32, f32_to_f16, get_iq2_codebook, matvec_q4_k_cpu,
    matvec_q6_k_cpu, quantize_iq2_xxs_slice, quantize_q4_0, quantize_q4_k_slice,
    quantize_q6_k_slice, MappedQ4Matrix, IQ2_XXS_BLOCK_SIZE, Q4_BLOCK_SIZE,
};
use sri::speculative::fused_dequant_swiglu_w2_cpu;

fn cpu_fused_swiglu_iq2_tefq_ref(
    w2_bytes: &[u8],
    gate: &[f32],
    up: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let dequant = dequantize_iq2_xxs_slice(w2_bytes, rows, cols);
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for c in 0..cols {
            let g = gate[c];
            let silu = g / (1.0 + (-g).exp());
            let act = silu * up[c];
            acc += dequant[r * cols + c] * act;
        }
        out[r] = acc;
    }
    out
}

fn assert_parity(label: &str, gpu: &[f32], cpu: &[f32], tol: f32) {
    assert_eq!(gpu.len(), cpu.len(), "{label}: length mismatch");
    for (i, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}] GPU produced non-finite value {g}");
        assert!(c.is_finite(), "{label}[{i}] CPU produced non-finite value {c}");
        let allowed = tol * c.abs().max(1.0);
        let diff = (g - c).abs();
        assert!(
            diff <= allowed,
            "{label}[{i}] mismatch: gpu={g}, cpu={c}, diff={diff:e} > allowed={allowed:e}"
        );
    }
}

fn make_q4_bytes_with_subnormal_and_signs(rows: usize, cols: usize, d_bits: u16) -> Vec<u8> {
    let bpr = cols.div_ceil(Q4_BLOCK_SIZE);
    let mut bytes = vec![0u8; rows * bpr * 18];
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * 18;
            let [d0, d1] = d_bits.to_le_bytes();
            bytes[off] = d0;
            bytes[off + 1] = d1;
            for i in 0..16 {
                let q0 = ((r * 3 + b * 5 + i) % 16) as u8;
                let q1 = ((r * 7 + b * 2 + i + 4) % 16) as u8;
                bytes[off + 2 + i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
    }
    bytes
}

#[test]
fn test_kernels_ptx_fused_swiglu_matvec_q4_parity() {
    let ctx = match CudaContext::new(0) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Skipping GPU test_kernels_ptx_fused_swiglu_matvec_q4_parity: CUDA unavailable ({e})");
            return;
        }
    };
    let stream = ctx.new_stream().unwrap();
    let module = ctx
        .load_module(Ptx::from_src(include_str!("../src/kernels.ptx")))
        .expect("load src/kernels.ptx");
    let func = module
        .load_function("fused_swiglu_matvec_q4")
        .expect("load fused_swiglu_matvec_q4");

    // Test unaligned rows (13, 37) and tail cols (48, 160) + edge scales & large |gate| > 20
    for &(rows, cols, d_bits, gate_scale) in &[
        (13usize, 48usize, f32_to_f16(0.25), 1.0f32),
        (37, 160, 0x0001u16, 25.0f32), // subnormal f16 scale + |gate| > 20 stressing ex2.approx
        (9, 64, 0x3C00u16, 0.0f32),    // zero gate/up
    ] {
        let w2_bytes = make_q4_bytes_with_subnormal_and_signs(rows, cols, d_bits);
        let gate: Vec<f32> = (0..cols)
            .map(|c| {
                if gate_scale == 0.0 {
                    0.0
                } else {
                    let s = if c % 2 == 0 { 1.0 } else { -1.0 };
                    s * gate_scale * (((c % 5) + 1) as f32 * 0.25)
                }
            })
            .collect();
        let up: Vec<f32> = (0..cols)
            .map(|c| if gate_scale == 0.0 { 0.0 } else { (c % 7) as f32 * 0.3 - 0.9 })
            .collect();

        let cpu_out = fused_dequant_swiglu_w2_cpu(&gate, &up, &w2_bytes, rows, cols)
            .expect("CPU fused_dequant_swiglu_w2_cpu");

        let d_w2 = stream.clone_htod(&w2_bytes).unwrap();
        let d_gate = stream.clone_htod(&gate).unwrap();
        let d_up = stream.clone_htod(&up).unwrap();
        let mut d_out = stream.alloc_zeros::<f32>(rows).unwrap();
        let rows_u32 = rows as u32;
        let cols_u32 = cols as u32;
        let canary_ptr = 0u64;

        unsafe {
            stream
                .launch_builder(&func)
                .arg(&mut d_out)
                .arg(&d_w2)
                .arg(&d_gate)
                .arg(&d_up)
                .arg(&rows_u32)
                .arg(&cols_u32)
                .arg(&canary_ptr)
                .launch(LaunchConfig::for_num_elems(rows_u32))
                .unwrap();
        }
        stream.synchronize().unwrap();
        let gpu_out = stream.clone_dtoh(&d_out).unwrap();
        assert_parity(
            &format!("fused_swiglu_matvec_q4(rows={rows},cols={cols},d=0x{d_bits:04x})"),
            &gpu_out,
            &cpu_out,
            1e-3,
        );
    }
}

#[test]
fn test_kernels_ptx_fused_swiglu_matvec_iq2_tefq_parity() {
    // Unconditional CPU reference sanity check
    let codebook = get_iq2_codebook();
    let flat_codebook: Vec<f32> = codebook.iter().flat_map(|row| row.iter().copied()).collect();
    assert_eq!(flat_codebook.len(), 256 * 8);

    let rows = 37usize; // > 32 rows to expose warp-shuffle cross-row reduction & partial warp divergence
    let cols = 288usize; // not a multiple of 256 (1 full block + 32-col tail)

    let mut dense_w2 = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let sign = if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
            dense_w2[r * cols + c] = sign * (((r * 11 + c * 3) % 19) as f32 * 0.04 + 0.05);
        }
    }
    let w2_iq2 = quantize_iq2_xxs_slice(&dense_w2, rows, cols);
    let gate: Vec<f32> = (0..cols)
        .map(|c| {
            let s = if c % 2 == 0 { 1.0 } else { -1.0 };
            s * (((c % 9) as f32 * 0.4) + if c % 13 == 0 { 22.0 } else { 0.2 })
        })
        .collect();
    let up: Vec<f32> = (0..cols)
        .map(|c| ((c * 5) % 11) as f32 * 0.2 - 1.0)
        .collect();

    let cpu_out = cpu_fused_swiglu_iq2_tefq_ref(&w2_iq2, &gate, &up, rows, cols);
    assert!(cpu_out.iter().all(|v| v.is_finite()));

    let ctx = match CudaContext::new(0) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Skipping GPU test_kernels_ptx_fused_swiglu_matvec_iq2_tefq_parity: CUDA unavailable ({e})");
            return;
        }
    };
    let stream = ctx.new_stream().unwrap();
    let module = ctx
        .load_module(Ptx::from_src(include_str!("../src/kernels.ptx")))
        .expect("load src/kernels.ptx");
    let func = module
        .load_function("fused_swiglu_matvec_iq2_tefq")
        .expect("load fused_swiglu_matvec_iq2_tefq");

    let d_w2 = stream.clone_htod(&w2_iq2).unwrap();
    let d_gate = stream.clone_htod(&gate).unwrap();
    let d_up = stream.clone_htod(&up).unwrap();
    let d_cb = stream.clone_htod(&flat_codebook).unwrap();
    let mut d_out = stream.alloc_zeros::<f32>(rows).unwrap();
    let rows_u32 = rows as u32;
    let cols_u32 = cols as u32;
    let canary_ptr = 0u64;

    unsafe {
        stream
            .launch_builder(&func)
            .arg(&mut d_out)
            .arg(&d_w2)
            .arg(&d_gate)
            .arg(&d_up)
            .arg(&rows_u32)
            .arg(&cols_u32)
            .arg(&canary_ptr)
            .arg(&d_cb)
            .launch(LaunchConfig::for_num_elems(rows_u32))
            .unwrap();
    }
    stream.synchronize().unwrap();
    let gpu_out = stream.clone_dtoh(&d_out).unwrap();

    assert_parity("fused_swiglu_matvec_iq2_tefq", &gpu_out, &cpu_out, 1e-3);
}

#[test]
fn test_kernels_ptx_matvec_q4_indirect_vs_mapped_q4_matrix() {
    let rows = 35usize; // not multiple of 32
    let cols = 48usize; // not multiple of 32 (1 full 32-col block + 16-col tail)
    let mut dense = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let sign = if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
            dense[r * cols + c] = sign * (((r * 5 + c * 7) % 13) as f32 * 0.15 + 0.1);
        }
    }
    let q4_bytes = quantize_q4_0(&dense, rows, cols);
    let x: Vec<f32> = (0..cols)
        .map(|c| if c % 3 == 0 { -1.25 } else { 0.75 })
        .collect();

    let tmp_dir = std::env::temp_dir().join(format!("sri_q4_ind_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let q4_path = tmp_dir.join("w.q4");
    std::fs::write(&q4_path, &q4_bytes).unwrap();
    let mapped = MappedQ4Matrix::open(&q4_path, rows, cols).expect("open MappedQ4Matrix");
    let cpu_linear = mapped.mul(&x).expect("MappedQ4Matrix::mul");
    let cpu_relu: Vec<f32> = cpu_linear.iter().map(|&v| v.max(0.0)).collect();
    drop(mapped);
    let _ = std::fs::remove_file(&q4_path);
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let ctx = match CudaContext::new(0) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Skipping GPU test_kernels_ptx_matvec_q4_indirect: CUDA unavailable ({e})");
            return;
        }
    };
    let stream = ctx.new_stream().unwrap();
    let module = ctx
        .load_module(Ptx::from_src(include_str!("../src/kernels.ptx")))
        .expect("load src/kernels.ptx");
    let func = module
        .load_function("matvec_q4_indirect")
        .expect("load matvec_q4_indirect");

    let d_w = stream.clone_htod(&q4_bytes).unwrap();
    let d_x = stream.clone_htod(&x).unwrap();

    for &(relu, expected) in &[(0u32, &cpu_linear), (1u32, &cpu_relu)] {
        let d_out = stream.alloc_zeros::<f32>(rows).unwrap();
        let desc = IndirectDeviceDescriptor {
            w1_handle: DeviceBufHandle(d_w.device_ptr(&stream).0 as u64),
            w1_offset: 0,
            w2_handle: DeviceBufHandle(d_x.device_ptr(&stream).0 as u64),
            w2_offset: 0,
            w3_handle: DeviceBufHandle(d_out.device_ptr(&stream).0 as u64),
            w3_offset: 0,
            rows: rows as u32,
            cols: cols as u32,
            quant_id: relu,
            batch_m: 1,
        };
        let d_desc = stream.clone_htod(&desc.to_bytes()).unwrap();
        let desc_ptr = d_desc.device_ptr(&stream).0 as u64;
        unsafe {
            stream
                .launch_builder(&func)
                .arg(&desc_ptr)
                .launch(LaunchConfig::for_num_elems(rows as u32))
                .unwrap();
        }
        stream.synchronize().unwrap();
        let gpu_out = stream.clone_dtoh(&d_out).unwrap();
        assert_parity(
            &format!("matvec_q4_indirect(relu={relu})"),
            &gpu_out,
            expected,
            1e-4,
        );
    }

    // Verify subnormal f16 scale via f16_to_f32 helper sanity
    assert!(f16_to_f32(0x0001).is_finite() && f16_to_f32(0x0001) > 0.0);
    let _ = IQ2_XXS_BLOCK_SIZE;
}

#[test]
fn test_kernels_ptx_matvec_q4_k_and_q6_k_ggml_parity() {
    let rows = 33usize;
    let cols = 300usize; // 1 full 256-col block + 44-col tail
    let mut dense = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let sign = if (r * 3 + c) % 2 == 0 { 1.0 } else { -1.0 };
            dense[r * cols + c] = sign * (((r * 7 + c * 11) % 29) as f32 * 0.07 + 0.05);
        }
    }
    let q4k_bytes = quantize_q4_k_slice(&dense, rows, cols);
    let q6k_bytes = quantize_q6_k_slice(&dense, rows, cols);
    let x: Vec<f32> = (0..cols)
        .map(|c| ((c % 13) as f32 - 6.0) * 0.15)
        .collect();

    let cpu_q4k = matvec_q4_k_cpu(&q4k_bytes, &x, rows, cols);
    let cpu_q6k = matvec_q6_k_cpu(&q6k_bytes, &x, rows, cols);

    let ctx = match CudaContext::new(0) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Skipping GPU Q4_K/Q6_K parity test: CUDA unavailable ({e})");
            return;
        }
    };
    let stream = ctx.new_stream().unwrap();
    let module = ctx
        .load_module(Ptx::from_src(include_str!("../src/kernels.ptx")))
        .expect("load src/kernels.ptx");
    let func_q4k = module
        .load_function("matvec_q4_k_ggml")
        .expect("load matvec_q4_k_ggml");
    let func_q6k = module
        .load_function("matvec_q6_k_ggml")
        .expect("load matvec_q6_k_ggml");

    let d_q4k = stream.clone_htod(&q4k_bytes).unwrap();
    let d_q6k = stream.clone_htod(&q6k_bytes).unwrap();
    let d_x = stream.clone_htod(&x).unwrap();
    let mut d_out_q4k = stream.alloc_zeros::<f32>(rows).unwrap();
    let mut d_out_q6k = stream.alloc_zeros::<f32>(rows).unwrap();
    let rows_u32 = rows as u32;
    let cols_u32 = cols as u32;

    unsafe {
        stream
            .launch_builder(&func_q4k)
            .arg(&mut d_out_q4k)
            .arg(&d_q4k)
            .arg(&d_x)
            .arg(&rows_u32)
            .arg(&cols_u32)
            .launch(LaunchConfig::for_num_elems(rows_u32))
            .unwrap();
        stream
            .launch_builder(&func_q6k)
            .arg(&mut d_out_q6k)
            .arg(&d_q6k)
            .arg(&d_x)
            .arg(&rows_u32)
            .arg(&cols_u32)
            .launch(LaunchConfig::for_num_elems(rows_u32))
            .unwrap();
    }
    stream.synchronize().unwrap();

    let gpu_q4k = stream.clone_dtoh(&d_out_q4k).unwrap();
    let gpu_q6k = stream.clone_dtoh(&d_out_q6k).unwrap();
    assert_parity("matvec_q4_k_ggml", &gpu_q4k, &cpu_q4k, 1e-4);
    assert_parity("matvec_q6_k_ggml", &gpu_q6k, &cpu_q6k, 1e-4);
}

#[test]
fn test_kernels_ptx_fused_swiglu_olmoe_q4k_q6k_parity() {
    let hidden = 256usize;
    let inter = 256usize;
    let make_mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| {
                let s = if (i + seed).is_multiple_of(2) { 1.0 } else { -1.0 };
                s * (((i * 13 + seed * 7) % 19) as f32 * 0.03 + 0.02)
            })
            .collect()
    };
    let w1_f32 = make_mat(inter, hidden, 1);
    let w3_f32 = make_mat(inter, hidden, 2);
    let w2_f32 = make_mat(hidden, inter, 3);
    let w1_q4k = quantize_q4_k_slice(&w1_f32, inter, hidden);
    let w3_q4k = quantize_q4_k_slice(&w3_f32, inter, hidden);
    let w2_q6k = quantize_q6_k_slice(&w2_f32, hidden, inter);
    let x: Vec<f32> = (0..hidden).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();

    let gate = matvec_q4_k_cpu(&w1_q4k, &x, inter, hidden);
    let up = matvec_q4_k_cpu(&w3_q4k, &x, inter, hidden);
    let inter_cpu: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let expected = matvec_q6_k_cpu(&w2_q6k, &inter_cpu, hidden, inter);

    let ctx = match CudaContext::new(0) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Skipping GPU fused_swiglu_olmoe_q4k_q6k test: CUDA unavailable ({e})");
            return;
        }
    };
    let stream = ctx.new_stream().unwrap();
    let module = ctx
        .load_module(Ptx::from_src(include_str!("../src/kernels.ptx")))
        .expect("load src/kernels.ptx");
    let func = module
        .load_function("fused_swiglu_olmoe_q4k_q6k")
        .expect("load fused_swiglu_olmoe_q4k_q6k");

    let d_w1 = stream.clone_htod(&w1_q4k).unwrap();
    let d_w3 = stream.clone_htod(&w3_q4k).unwrap();
    let d_w2 = stream.clone_htod(&w2_q6k).unwrap();
    let d_x = stream.clone_htod(&x).unwrap();
    let mut d_inter = stream.alloc_zeros::<f32>(inter).unwrap();
    let mut d_out = stream.alloc_zeros::<f32>(hidden).unwrap();
    let hidden_u32 = hidden as u32;
    let inter_u32 = inter as u32;
    let w2_is_q6k = 1u32;

    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&mut d_out)
            .arg(&d_w1)
            .arg(&d_w3)
            .arg(&d_w2)
            .arg(&d_x)
            .arg(&mut d_inter)
            .arg(&hidden_u32)
            .arg(&inter_u32)
            .arg(&w2_is_q6k)
            .launch(cfg)
            .unwrap();
    }
    stream.synchronize().unwrap();
    let gpu_out = stream.clone_dtoh(&d_out).unwrap();
    assert_parity("fused_swiglu_olmoe_q4k_q6k", &gpu_out, &expected, 1e-4);
}

#[test]
fn test_olmoe_gpu_runtime_warp_kernels_and_axpy_parity() {
    use sri::gpu_runtime::{FusedSwigluArgs, TefqGpuRuntime as OlmoeGpuRuntime};

    let rt = match OlmoeGpuRuntime::new() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Skipping OlmoeGpuRuntime warp parity test: CUDA unavailable ({e})");
            return;
        }
    };

    // 1. Test matvec_q4_k_into & matvec_q6_k_into (warp-per-row) on tail & OLMoE-sized cols
    for &(rows, cols) in &[(33usize, 300usize), (17usize, 1024usize), (19usize, 2048usize)] {
        let mut dense = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let sign = if (r * 3 + c).is_multiple_of(2) { 1.0 } else { -1.0 };
                dense[r * cols + c] = sign * (((r * 7 + c * 11) % 29) as f32 * 0.04 + 0.02);
            }
        }
        let q4k_bytes = quantize_q4_k_slice(&dense, rows, cols);
        let q6k_bytes = quantize_q6_k_slice(&dense, rows, cols);
        let x: Vec<f32> = (0..cols)
            .map(|c| ((c % 13) as f32 - 6.0) * 0.12)
            .collect();

        let cpu_q4k = matvec_q4_k_cpu(&q4k_bytes, &x, rows, cols);
        let cpu_q6k = matvec_q6_k_cpu(&q6k_bytes, &x, rows, cols);

        let d_q4k = rt.upload_u8(&q4k_bytes).unwrap();
        let d_q6k = rt.upload_u8(&q6k_bytes).unwrap();
        rt.synchronize_transfer().unwrap();
        let d_x = rt.upload_f32(&x).unwrap();
        let mut d_out_q4k = rt.alloc_f32(rows).unwrap();
        let mut d_out_q6k = rt.alloc_f32(rows).unwrap();

        rt.matvec_q4_k_into(d_q4k.as_view(), &d_x, &mut d_out_q4k, rows, cols)
            .unwrap();
        rt.matvec_q6_k_into(d_q6k.as_view(), &d_x, &mut d_out_q6k, rows, cols)
            .unwrap();

        let gpu_q4k = rt.download_f32(&d_out_q4k).unwrap();
        let gpu_q6k = rt.download_f32(&d_out_q6k).unwrap();
        assert_parity(
            &format!("matvec_q4_k_ggml_warp({rows}x{cols})"),
            &gpu_q4k,
            &cpu_q4k,
            1e-4,
        );
        assert_parity(
            &format!("matvec_q6_k_ggml_warp({rows}x{cols})"),
            &gpu_q6k,
            &cpu_q6k,
            1e-4,
        );
    }

    // 2. Test fused_swiglu_olmoe_into (warp-per-row) + axpy_f32_inplace
    let hidden = 2048usize;
    let inter = 1024usize;
    let make_mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| {
                let s = if (i + seed).is_multiple_of(2) { 1.0 } else { -1.0 };
                s * (((i * 13 + seed * 7) % 19) as f32 * 0.02 + 0.01)
            })
            .collect()
    };
    let w1_q4k = quantize_q4_k_slice(&make_mat(inter, hidden, 1), inter, hidden);
    let w3_q4k = quantize_q4_k_slice(&make_mat(inter, hidden, 2), inter, hidden);
    let w2_q6k = quantize_q6_k_slice(&make_mat(hidden, inter, 3), hidden, inter);
    let x: Vec<f32> = (0..hidden).map(|i| ((i % 7) as f32 - 3.0) * 0.08).collect();

    let gate = matvec_q4_k_cpu(&w1_q4k, &x, inter, hidden);
    let up = matvec_q4_k_cpu(&w3_q4k, &x, inter, hidden);
    let inter_cpu: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let expert_cpu = matvec_q6_k_cpu(&w2_q6k, &inter_cpu, hidden, inter);
    let alpha = 0.375f32;
    let accum_expected: Vec<f32> = expert_cpu.iter().map(|&v| alpha * v).collect();

    let d_w1 = rt.upload_u8(&w1_q4k).unwrap();
    let d_w3 = rt.upload_u8(&w3_q4k).unwrap();
    let d_w2 = rt.upload_u8(&w2_q6k).unwrap();
    rt.synchronize_transfer().unwrap();
    let d_x = rt.upload_f32(&x).unwrap();
    let mut d_inter = rt.alloc_f32(inter).unwrap();
    let mut d_out = rt.alloc_f32(hidden).unwrap();
    let mut d_accum = rt.alloc_f32(hidden).unwrap();
    rt.zero_f32(&mut d_accum).unwrap();

    rt.fused_swiglu_into(
        FusedSwigluArgs {
            w1_weights: d_w1.as_view(),
            w3_weights: d_w3.as_view(),
            w2_weights: d_w2.as_view(),
            input: &d_x,
            hidden_dim: hidden,
            inter_dim: inter,
            w2_is_q6k: true,
        },
        &mut d_out,
        &mut d_inter,
    )
    .unwrap();
    rt.axpy_f32_inplace(&mut d_accum, &d_out, alpha, hidden)
        .unwrap();

    let mut gpu_accum = vec![0.0f32; hidden];
    rt.download_f32_into(&d_accum, &mut gpu_accum).unwrap();
    assert_parity(
        "fused_swiglu_olmoe_warp + axpy_f32_inplace(2048x1024)",
        &gpu_accum,
        &accum_expected,
        1e-4,
    );
}
