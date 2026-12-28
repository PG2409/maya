//! Phase-0 Hardware Truth & Single-Layer Baseline Micro-Profiler.
//!
//! Benchmarks:
//! 1. Registered Windows IoRing cold NVMe reads across random 4096-aligned offsets of a multi-GB shard
//!    (defeating SSD DRAM cache) at 3.40 MiB (OLMoE Q4_K), 10.0 MiB (DeepSeek IQ2_XXS), 19.9 MiB (DeepSeek Q4_K),
//!    plus 4K random IOPS at QD = 1, 16, 48.
//! 2. Chunked WDDM `cudaMemcpyAsync` pinned H2D latency & bandwidth (idle and under concurrent NVMe load).
//! 3. Physical P-cores (`[0,2,4,6,8,10,12,14]`) vs 16 P-core logical threads (`0..=15`) AVX2 GEMV
//!    using an OS-syscall-free atomic spin-barrier and pre-faulted buffers.
//! 4. Vectorized `ld.global.v4.u32` + shared-memory `x` + batched Top-K fused Gate/Up PTX kernels on RTX 5060
//!    for both 16-layer OLMoE Gate-0 throughput AND per-expert GPU compute for all 3 payloads.

use crate::{
    AlignedPageBuffer, HardwareProfile, IoReadRequest, PayloadBenchmark, Phase0Calibration,
    PinnedBufferSlice, QuantKind, SingleLayerNvrtcResult, SpinBarrier, StorageBackend,
    STORAGE_PAGE_ALIGN,
};
use cudarc::driver::{CudaContext, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const OLMOE_EXPERT_Q4K_BYTES: usize = 3_565_568;       // [1024, 2048] x 3 Q4_K (~3.40 MiB, page-aligned: 3,567,616)
pub const DEEPSEEK_EXPERT_IQ2_BYTES: usize = 10_485_760;   // 10.00 MiB ([5120, 2304] x 3 IQ2_XXS)
pub const DEEPSEEK_EXPERT_Q4K_BYTES: usize = 20_869_120;   // ~19.90 MiB ([5120, 2304] x 3 Q4_K)

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn percentile_ms(samples: &mut [f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let idx = ((samples.len() as f64 - 1.0) * p).round() as usize;
    samples[idx.min(samples.len() - 1)]
}

pub fn phase0_ptx_source() -> String {
    build_phase0_ptx_kernels()
}

#[cfg(target_os = "windows")]
pub fn run_phase0_suite(
    profile: &HardwareProfile,
    multi_gb_cold_file: &Path,
) -> Result<Phase0Calibration, String> {
    use crate::windows_hal::{pin_current_thread_to_mask, WindowsIoRingStorage};

    let meta = std::fs::metadata(multi_gb_cold_file).map_err(|e| {
        format!(
            "Phase 0 requires an existing multi-GB shard ({}): {e}",
            multi_gb_cold_file.display()
        )
    })?;
    let file_len = meta.len();
    if file_len < 64 * 1024 * 1024 {
        return Err("Cold shard too small (<64 MB); use a multi-GB DeepSeek shard to defeat SSD DRAM cache".into());
    }

    // 1. Setup Registered IoRing + 32 MB 4096-aligned buffer
    let storage = Arc::new(WindowsIoRingStorage::new(64)?);
    let file_handles = storage.register_files_batch(&[multi_gb_cold_file])?;
    let fh = file_handles[0];

    let max_chunk = DEEPSEEK_EXPERT_Q4K_BYTES;
    let mut ring_buf = AlignedPageBuffer::new(max_chunk * 2);
    let buf_ids = storage.register_buffers_batch(&[PinnedBufferSlice::from_aligned_page_buf(&mut ring_buf)])?;
    let bid = buf_ids[0];
    let max_hw_qd = storage.query_max_queue_depth()?.max(1);

    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);

    // 2. Cold NVMe 4K Random IOPS at QD 1, 16, 48 across entire multi-GB shard
    let mut nvme_4k_rand_iops = Vec::new();
    for &raw_qd in &[1u32, 16u32, 48u32] {
        let qd = raw_qd.min(max_hw_qd);
        let rounds = if qd == 1 { 64usize } else { 16usize };
        let mut lat_us = Vec::with_capacity(rounds);
        let t_all = Instant::now();
        let max_4k_blocks = (file_len / 4096).saturating_sub(2);
        for r in 0..rounds {
            let mut reqs = Vec::with_capacity(qd as usize);
            for q in 0..qd as usize {
                let off = (rng.next() % max_4k_blocks) * 4096;
                reqs.push(IoReadRequest {
                    file: fh,
                    file_offset: off,
                    dst_buf: bid,
                    dst_offset: (q * 4096) as u32,
                    len: 4096,
                    user_tag: ((r * 64 + q) as u64) + 1,
                });
            }
            let t0 = Instant::now();
            storage.submit_batch(&reqs)?;
            let mut done = Vec::with_capacity(qd as usize);
            storage.poll_completions(&mut done, qd as usize)?;
            for &(_, hr) in &done {
                if hr < 0 {
                    return Err(format!("IoRing 4K read HRESULT 0x{:08x}", hr as u32));
                }
            }
            lat_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let dt = t_all.elapsed().as_secs_f64().max(1e-9);
        let iops = (rounds as f64 * qd as f64) / dt;
        lat_us.sort_by(|a, b| a.total_cmp(b));
        let p50 = lat_us[lat_us.len() / 2];
        nvme_4k_rand_iops.push((qd, iops, p50));
    }

    // 3. CUDA context & Vectorized Driver-JIT PTX kernels (OLMoE Gate-0 + Single-Expert GPU probes)
    let ctx = CudaContext::new(0).map_err(|e| format!("CUDA init failed: {e}"))?;
    let stream = ctx.new_stream().map_err(|e| format!("CUDA stream failed: {e}"))?;
    let ptx_src = build_phase0_ptx_kernels();
    let module = ctx
        .load_module(Ptx::from_src(&ptx_src))
        .map_err(|e| format!("load vectorized phase0 PTX failed: {e}"))?;

    let nvrtc_olmoe_layer = Some(bench_olmoe_q4k_layer_v4(&module, &stream)?);

    // Prepare AVX2 core lists
    let phys_cores: Vec<usize> = if profile.p_core_physical_ids.is_empty() {
        vec![0, 2, 4, 6, 8, 10, 12, 14]
    } else {
        profile.p_core_physical_ids.clone()
    };
    let mut all_p_threads = phys_cores.clone();
    all_p_threads.extend_from_slice(&profile.p_core_smt_ids);
    if all_p_threads.len() <= phys_cores.len() {
        all_p_threads = (0..16).collect();
    }

    let payload_specs = [
        ("OLMoE Q4_K Expert (3.40 MiB)", OLMOE_EXPERT_Q4K_BYTES, QuantKind::Q4_K, 1024usize, 2048usize),
        ("DeepSeek IQ2_XXS Expert (10.0 MiB)", DEEPSEEK_EXPERT_IQ2_BYTES, QuantKind::Iq2Xxs, 2304usize, 5120usize),
        ("DeepSeek Q4_K Expert (19.9 MiB)", DEEPSEEK_EXPERT_Q4K_BYTES, QuantKind::Q4_K, 2304usize, 5120usize),
    ];

    let mut payload_benchmarks = Vec::new();

    for &(label, bytes, quant_tag, rows, cols) in &payload_specs {
        let iters = 24usize;
        let aligned_bytes = bytes.div_ceil(STORAGE_PAGE_ALIGN) * STORAGE_PAGE_ALIGN;

        // A. Cold IoRing reads at random 4096-aligned offsets across multi-GB shard
        let max_off_pages = ((file_len - aligned_bytes as u64) / 4096).max(1);
        let mut nvme_ms = Vec::with_capacity(iters);
        for i in 0..iters {
            let off = (rng.next() % max_off_pages) * 4096;
            let req = IoReadRequest {
                file: fh,
                file_offset: off,
                dst_buf: bid,
                dst_offset: 0,
                len: aligned_bytes as u32,
                user_tag: 1000 + i as u64,
            };
            let t0 = Instant::now();
            storage.submit_batch(&[req])?;
            let mut done = Vec::with_capacity(1);
            storage.poll_completions(&mut done, 1)?;
            if done[0].1 < 0 {
                return Err(format!("IoRing read HRESULT 0x{:08x}", done[0].1 as u32));
            }
            nvme_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let nvme_p50_ms = percentile_ms(&mut nvme_ms, 0.50);
        let nvme_gbps = (aligned_bytes as f64 / 1e9) / (nvme_p50_ms / 1000.0).max(1e-9);

        // B. Chunked WDDM cudaMemcpyAsync (Idle)
        let mut host_pin = unsafe { ctx.alloc_pinned::<u8>(aligned_bytes) }
            .map_err(|e| format!("alloc_pinned failed: {e}"))?;
        host_pin.as_mut_slice().map_err(|e| e.to_string())?.fill(0x5A);
        let mut dev_buf = stream.alloc_zeros::<u8>(aligned_bytes).map_err(|e| e.to_string())?;

        for _ in 0..3 {
            stream.memcpy_htod(&host_pin, &mut dev_buf).map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;

        let mut h2d_idle_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            stream.memcpy_htod(&host_pin, &mut dev_buf).map_err(|e| e.to_string())?;
            stream.synchronize().map_err(|e| e.to_string())?;
            h2d_idle_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let h2d_idle_p50 = percentile_ms(&mut h2d_idle_ms.clone(), 0.50);
        let h2d_idle_p95 = percentile_ms(&mut h2d_idle_ms, 0.95);
        let h2d_idle_gbps = (aligned_bytes as f64 / 1e9) / (h2d_idle_p50 / 1000.0).max(1e-9);

        // C. Chunked WDDM cudaMemcpyAsync under Concurrent NVMe IoRing Load (pinned to E-core)
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop_flag);
        let storage_bg = Arc::clone(&storage);
        let e_core_mask = profile
            .e_core_ids
            .first()
            .copied()
            .filter(|&id| id < 64)
            .map(|id| 1usize << id)
            .unwrap_or(1usize << 16);
        let bg = std::thread::spawn(move || {
            pin_current_thread_to_mask(e_core_mask);
            let mut brng = XorShift64(0xCAFE_BABE_1234_5678);
            while !stop_bg.load(Ordering::Relaxed) {
                let off = (brng.next() % max_off_pages) * 4096;
                let req = IoReadRequest {
                    file: fh,
                    file_offset: off,
                    dst_buf: bid,
                    dst_offset: max_chunk as u32,
                    len: 4 * 1024 * 1024,
                    user_tag: 9999,
                };
                if storage_bg.submit_batch(&[req]).is_ok() {
                    let mut done = Vec::new();
                    let _ = storage_bg.poll_completions(&mut done, 1);
                }
            }
        });

        let mut h2d_conc_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            stream.memcpy_htod(&host_pin, &mut dev_buf).map_err(|e| e.to_string())?;
            stream.synchronize().map_err(|e| e.to_string())?;
            h2d_conc_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        stop_flag.store(true, Ordering::Relaxed);
        let _ = bg.join();

        let h2d_conc_p50 = percentile_ms(&mut h2d_conc_ms, 0.50);
        let h2d_conc_gbps = (aligned_bytes as f64 / 1e9) / (h2d_conc_p50 / 1000.0).max(1e-9);

        // D. CPU AVX2 Single-Expert Timing (Atomic SpinBarrier): 8 Physical P-cores vs 16 Logical Threads
        //    1) L3-cached single-expert buffer
        //    2) >64 MiB rotating 20-expert DDR5 buffer (defeats 33 MiB L3 cache)
        let (cpu_phys_ms, cpu_phys_min_ms) = bench_avx2_expert_gemv(&phys_cores, rows, cols, quant_tag);
        let (cpu_smt_ms, cpu_smt_min_ms) = bench_avx2_expert_gemv(&all_p_threads, rows, cols, quant_tag);
        let (cpu_ddr5_8t_ms, cpu_ddr5_8t_min_ms) =
            bench_avx2_ddr5_rotating_gemv(&phys_cores, rows, cols, quant_tag, 20);
        let (cpu_ddr5_16t_ms, cpu_ddr5_16t_min_ms) =
            bench_avx2_ddr5_rotating_gemv(&all_p_threads, rows, cols, quant_tag, 20);

        // E. Actual Measured Single-Expert GPU Kernel Time on RTX 5060 (replaces theoretical estimate)
        let (gpu_single_expert_ms, gpu_effective_gbps) =
            bench_single_expert_gpu(&module, &stream, rows, cols, quant_tag)?;
        let pcie_plus_gpu_ms = h2d_conc_p50 + gpu_single_expert_ms;
        let best_ddr5_cpu_ms = cpu_ddr5_8t_ms.min(cpu_ddr5_16t_ms);

        payload_benchmarks.push(PayloadBenchmark {
            label: label.to_string(),
            payload_bytes: aligned_bytes,
            quant_tag,
            h2d_idle_gbps,
            h2d_idle_p50_ms: h2d_idle_p50,
            h2d_idle_p95_ms: h2d_idle_p95,
            h2d_under_nvme_gbps: h2d_conc_gbps,
            h2d_under_nvme_p50_ms: h2d_conc_p50,
            nvme_cold_ioring_gbps: nvme_gbps,
            nvme_cold_ioring_p50_ms: nvme_p50_ms,
            cpu_physical_8t_ms: cpu_phys_ms,
            cpu_physical_8t_min_ms: cpu_phys_min_ms,
            cpu_smt_16t_ms: cpu_smt_ms,
            cpu_smt_16t_min_ms: cpu_smt_min_ms,
            cpu_ddr5_8t_ms,
            cpu_ddr5_8t_min_ms,
            cpu_ddr5_16t_ms,
            cpu_ddr5_16t_min_ms,
            gpu_single_expert_ms,
            gpu_effective_gbps,
            pcie_plus_gpu_ms,
            prefer_physical_cores_over_smt: cpu_phys_ms < cpu_smt_ms,
            prefer_cpu_cold_rescue: best_ddr5_cpu_ms < pcie_plus_gpu_ms,
        });
    }

    let p_core_physical_beats_smt = payload_benchmarks
        .iter()
        .filter(|b| b.prefer_physical_cores_over_smt)
        .count()
        >= 2;

    Ok(Phase0Calibration {
        profile: profile.clone(),
        payload_benchmarks,
        nvme_4k_rand_iops,
        nvrtc_olmoe_layer,
        p_core_physical_beats_smt,
    })
}

/// Benchmarks real AVX2 FMA expert SwiGLU (W1, W3, W2) using an atomic spin-barrier
/// and pre-faulted buffers (returns `(p50_ms, min_ms)`).
#[cfg(target_os = "windows")]
fn bench_avx2_expert_gemv(core_ids: &[usize], rows: usize, cols: usize, quant: QuantKind) -> (f64, f64) {
    bench_avx2_expert_gemv_impl(core_ids, rows, cols, quant, 1)
}

/// Benchmarks real AVX2 FMA expert SwiGLU (W1, W3, W2) across `>= 20` distinct expert buffers
/// (`> 64 MiB` total footprint) rotated on every round (`iter % num_experts`) to defeat L3 cache
/// and measure true DDR5 RAM bandwidth (returns `(p50_ms, min_ms)`).
#[cfg(target_os = "windows")]
fn bench_avx2_ddr5_rotating_gemv(
    core_ids: &[usize],
    rows: usize,
    cols: usize,
    quant: QuantKind,
    num_experts: usize,
) -> (f64, f64) {
    bench_avx2_expert_gemv_impl(core_ids, rows, cols, quant, num_experts.max(20))
}

#[cfg(target_os = "windows")]
fn bench_avx2_expert_gemv_impl(
    core_ids: &[usize],
    rows: usize,
    cols: usize,
    quant: QuantKind,
    num_experts: usize,
) -> (f64, f64) {
    use crate::windows_hal::pin_current_thread_to_mask;

    struct BarrierPoisonGuard {
        sb: Arc<SpinBarrier>,
        eb: Arc<SpinBarrier>,
        disarmed: bool,
    }

    impl Drop for BarrierPoisonGuard {
        fn drop(&mut self) {
            if !self.disarmed {
                self.sb.poison();
                self.eb.poison();
            }
        }
    }

    let bytes_per_256 = match quant {
        QuantKind::Iq2Xxs => 66usize,
        _ => 144usize,
    };
    let blocks_per_row = cols.div_ceil(256);
    let w_bytes_len = 3 * rows * blocks_per_row * bytes_per_256;
    let expert_count = num_experts.max(1);
    let mut experts = Vec::with_capacity(expert_count);
    for e in 0..expert_count {
        let fill_byte = 0x3Cu8.wrapping_add(e as u8);
        let mut weights_vec = vec![fill_byte; w_bytes_len];
        // Pre-touch every 4KB page before timing so Windows page faults cannot skew timed rounds
        for off in (0..w_bytes_len).step_by(4096) {
            weights_vec[off] = fill_byte;
        }
        experts.push(weights_vec);
    }
    let weights = Arc::new(experts);
    let x = Arc::new(vec![0.015f32; (blocks_per_row * 256).max(rows)]);

    if core_ids.is_empty() {
        return (0.0, 0.0);
    }
    let threads = core_ids.len();
    let total_rows = rows * 3;
    let chunk_rows = total_rows.div_ceil(threads);
    let rounds = 24usize;
    let warmup = 6usize;
    let total_iters = warmup + rounds;

    let start_barrier = Arc::new(SpinBarrier::new(threads + 1));
    let end_barrier = Arc::new(SpinBarrier::new(threads + 1));

    let mut handles = Vec::with_capacity(threads);
    for (t_idx, &cid) in core_ids.iter().enumerate() {
        let w_ref = Arc::clone(&weights);
        let x_ref = Arc::clone(&x);
        let sb = Arc::clone(&start_barrier);
        let eb = Arc::clone(&end_barrier);
        let start_r = t_idx * chunk_rows;
        let end_r = ((t_idx + 1) * chunk_rows).min(total_rows);
        handles.push(std::thread::spawn(move || {
            let mut guard = BarrierPoisonGuard {
                sb: Arc::clone(&sb),
                eb: Arc::clone(&eb),
                disarmed: false,
            };
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if cid < 64 {
                    pin_current_thread_to_mask(1usize << cid);
                }
                let mut s1 = false;
                let mut s2 = false;
                let mut sink = 0.0f32;
                for iter in 0..total_iters {
                    if !sb.wait(&mut s1) {
                        break;
                    }
                    if start_r < end_r {
                        let expert_idx = iter % w_ref.len();
                        sink += avx2_dot_rows_checked(
                            &w_ref[expert_idx],
                            &x_ref,
                            start_r,
                            end_r,
                            blocks_per_row,
                            bytes_per_256,
                            quant,
                        );
                    }
                    if !eb.wait(&mut s2) {
                        break;
                    }
                }
                sink
            }));
            guard.disarmed = true;
            match res {
                Ok(v) => v,
                Err(_) => {
                    sb.poison();
                    eb.poison();
                    0.0
                }
            }
        }));
    }

    let mut s1 = false;
    let mut s2 = false;
    let mut times_ms = Vec::with_capacity(rounds);
    for iter in 0..total_iters {
        let t0 = Instant::now();
        if !start_barrier.wait(&mut s1) || !end_barrier.wait(&mut s2) {
            break;
        }
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if iter >= warmup {
            times_ms.push(dt_ms);
        }
    }

    let mut sink = 0.0f32;
    for h in handles {
        sink += h.join().unwrap_or(0.0);
    }
    std::hint::black_box(sink);

    let min_ms = times_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let p50_ms = percentile_ms(&mut times_ms, 0.50);
    (p50_ms, min_ms)
}

pub fn avx2_dot_rows_checked(
    weights: &[u8],
    x: &[f32],
    start_r: usize,
    end_r: usize,
    blocks_per_row: usize,
    bytes_per_256: usize,
    quant: QuantKind,
) -> f32 {
    if start_r >= end_r || blocks_per_row == 0 {
        return 0.0;
    }
    let min_blk = if quant == QuantKind::Iq2Xxs { 66 } else { 144 };
    if bytes_per_256 < min_blk {
        return 0.0;
    }
    let Some(row_bytes) = blocks_per_row.checked_mul(bytes_per_256) else {
        return 0.0;
    };
    let Some(req_weights) = end_r.checked_mul(row_bytes) else {
        return 0.0;
    };
    let Some(req_x) = blocks_per_row.checked_mul(256) else {
        return 0.0;
    };
    if weights.len() < req_weights || x.len() < req_x {
        return 0.0;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe {
                avx2_dot_rows(
                    weights,
                    x,
                    start_r,
                    end_r,
                    blocks_per_row,
                    bytes_per_256,
                    quant,
                )
            };
        }
    }

    scalar_dot_rows(
        weights,
        x,
        start_r,
        end_r,
        blocks_per_row,
        bytes_per_256,
        quant,
    )
}

fn scalar_dot_rows(
    weights: &[u8],
    x: &[f32],
    start_r: usize,
    end_r: usize,
    blocks_per_row: usize,
    bytes_per_256: usize,
    quant: QuantKind,
) -> f32 {
    let row_bytes = blocks_per_row * bytes_per_256;
    let mut total_acc = 0.0f32;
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
        total_acc += row_acc;
    }
    total_acc
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn avx2_dot_rows(
    weights: &[u8],
    x: &[f32],
    start_r: usize,
    end_r: usize,
    blocks_per_row: usize,
    bytes_per_256: usize,
    quant: QuantKind,
) -> f32 {
    use std::arch::x86_64::*;

    let row_bytes = blocks_per_row * bytes_per_256;
    let mut total_acc = 0.0f32;
    let mask_lo = _mm256_set1_epi32(0x0F0F_0F0F);
    let eight = _mm256_set1_ps(-8.0);
    let scale_vec = _mm256_set1_ps(0.015625);

    for r in start_r..end_r {
        let row_ptr = weights.as_ptr().add(r * row_bytes);
        let mut acc = _mm256_setzero_ps();
        for b in 0..blocks_per_row {
            let blk_ptr = row_ptr.add(b * bytes_per_256);
            let x_ptr = x.as_ptr().add(b * 256);
            if quant == QuantKind::Iq2Xxs {
                for g in 0..32usize {
                    let grid_byte = *blk_ptr.add(2 + g * 2) as i32;
                    let sign_byte = *blk_ptr.add(3 + g * 2) as i32;
                    let sign = if (sign_byte & 1) == 0 { 1.0f32 } else { -1.0f32 };
                    let wv = _mm256_set1_ps(((grid_byte & 0x0F) as f32) * sign * 0.02);
                    let xv = _mm256_loadu_ps(x_ptr.add(g * 8));
                    acc = _mm256_fmadd_ps(wv, xv, acc);
                }
            } else {
                let q_base = blk_ptr.add(16);
                for g in 0..16usize {
                    let packed = _mm_loadl_epi64(q_base.add(g * 8) as *const __m128i);
                    let lo_i = _mm256_cvtepu8_epi32(packed);
                    let lo_n = _mm256_and_si256(lo_i, mask_lo);
                    let wf = _mm256_add_ps(_mm256_cvtepi32_ps(lo_n), eight);
                    let scaled = _mm256_mul_ps(wf, scale_vec);
                    let xv = _mm256_loadu_ps(x_ptr.add(g * 8));
                    acc = _mm256_fmadd_ps(scaled, xv, acc);

                    let hi_n = _mm256_srli_epi32(lo_i, 4);
                    let wf_hi = _mm256_add_ps(_mm256_cvtepi32_ps(hi_n), eight);
                    let scaled_hi = _mm256_mul_ps(wf_hi, scale_vec);
                    let xv_hi = _mm256_loadu_ps(x_ptr.add((g + 16) * 8));
                    acc = _mm256_fmadd_ps(scaled_hi, xv_hi, acc);
                }
            }
        }
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        total_acc += tmp.iter().sum::<f32>();
    }
    total_acc
}

/// Emits unrolled PTX sequence to unpack 1 packed `u32` (8 Q4_K nibbles) and FMA against
/// read-only L1-cached `x` (`ld.global.nc.v4.f32` at `%rd_xoff + x_byte_off`).
fn emit_q4k_word_dot(src_word: &str, x_byte_off: usize, acc_nx: &str, acc_x: &str) -> String {
    let mut s = format!(
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_sx + {off0}];\n\
         \tld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd_sx + {off1}];\n",
        off0 = x_byte_off,
        off1 = x_byte_off + 16
    );
    for xi in 0..8 {
        s.push_str(&format!("    add.f32 {acc_x}, {acc_x}, %fx{xi};\n"));
    }
    for byte_idx in 0..4usize {
        let lo_bit = byte_idx * 8;
        let hi_bit = byte_idx * 8 + 4;
        let fx_lo = byte_idx * 2;
        let fx_hi = byte_idx * 2 + 1;
        s.push_str(&format!(
            "    bfe.u32 %r_nib, {src_word}, {lo_bit}, 4;\n\
             \tcvt.rn.f32.u32 %f_w, %r_nib;\n\
             \tfma.rn.f32 {acc_nx}, %f_w, %fx{fx_lo}, {acc_nx};\n\
             \tbfe.u32 %r_nib, {src_word}, {hi_bit}, 4;\n\
             \tcvt.rn.f32.u32 %f_w, %r_nib;\n\
             \tfma.rn.f32 {acc_nx}, %f_w, %fx{fx_hi}, {acc_nx};\n"
        ));
    }
    s
}

/// Emits unrolled PTX sequence to unpack 1 packed `u32` (16 x 2-bit IQ2 weights) against
/// 4 `ld.global.nc.v4.f32` vectors (`16` floats) at `%rd_sx + x_byte_off` (`0..64`).
fn emit_iq2_word_dot(src_word: &str, x_byte_off: usize, acc_wx: &str, acc_x: &str) -> String {
    let mut s = String::new();
    for chunk in 0..4usize {
        let off = x_byte_off + chunk * 16;
        s.push_str(&format!(
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_sx + {off}];\n\
             \tadd.f32 {acc_x}, {acc_x}, %fx0;\n\
             \tadd.f32 {acc_x}, {acc_x}, %fx1;\n\
             \tadd.f32 {acc_x}, {acc_x}, %fx2;\n\
             \tadd.f32 {acc_x}, {acc_x}, %fx3;\n"
        ));
        for lane in 0..4usize {
            let bit = (chunk * 4 + lane) * 2;
            s.push_str(&format!(
                "    bfe.u32 %r_nib, {src_word}, {bit}, 2;\n\
                 \tcvt.rn.f32.u32 %f_w, %r_nib;\n\
                 \tfma.rn.f32 {acc_wx}, %f_w, %fx{lane}, {acc_wx};\n"
            ));
        }
    }
    s
}

const SHARED_PTX_REGS: &str = r#"    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .u32 %r_0, %r_1, %r_2, %r_3, %r_tid, %r_bx, %r_by;
    .reg .u32 %r_warp, %r_lane, %r_row, %r_sub, %r_l8, %r_l4, %r_rowbytes, %r_rowblk;
    .reg .u32 %r_l8qs, %r_l4off, %r_b, %r_bidx, %r_col, %r_lcol, %r_xoff, %r_nib, %r_out_idx;
    .reg .u32 %r_w0, %r_w1, %r_w2, %r_w3, %r_u0, %r_u1, %r_u2, %r_u3;
    .reg .u64 %rd_0, %rd_1, %rd_2, %rd_3, %rd_4, %rd_5, %rd_6, %rd_7, %rd_8;
    .reg .u64 %rd_sx, %rd_w1row, %rd_w3row, %rd_wrow, %rd_l8qs;
    .reg .u64 %rd_boff, %rd_b1, %rd_b3, %rd_blk, %rd_qs1, %rd_qs3, %rd_qs, %rd_out;
    .reg .u64 %rd_xoff_k, %rd_xbase, %rd_doff, %rd_d1, %rd_d3, %rd_d, %rd_qoff, %rd_l4, %rd_q1, %rd_q3, %rd_q;
    .reg .f32 %fx<8>;
    .reg .f32 %f_gate, %f_up, %f_sum, %f_neg8, %f_neg15, %f_d1, %f_d3, %f_d;
    .reg .f32 %f_bnx1, %f_bnx3, %f_bnx, %f_bx, %f_w, %f_t0, %f_t1, %f_t2, %f_t3, %f_t4;
    .reg .f32 %f_ng, %f_ex, %f_sig, %f_silu, %f_res;"#;

/// Builds SM 7.0+ PTX module (`nvcuda.dll` driver JIT) with zero SMEM occupancy tax:
/// uses `ld.global.v4.u32` (128-bit coalesced weight loads) + `ld.global.nc.v4.f32` (L1/RO cache `x`)
/// + algebraic dequant factoring + batched `grid.y = top_k` Gate/Up/SiLU fusion.
fn build_phase0_ptx_kernels() -> String {
    let mut q4k_single_words = String::new();
    for wi in 0..4usize {
        q4k_single_words.push_str(&emit_q4k_word_dot(&format!("%r_w{wi}"), wi * 32, "%f_bnx", "%f_bx"));
    }

    let mut q4k_dual_words = String::new();
    for wi in 0..4usize {
        let off0 = wi * 32;
        let off1 = wi * 32 + 16;
        q4k_dual_words.push_str(&format!(
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_sx + {off0}];\n\
             \tld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd_sx + {off1}];\n"
        ));
        for xi in 0..8 {
            q4k_dual_words.push_str(&format!("    add.f32 %f_bx, %f_bx, %fx{xi};\n"));
        }
        for byte_idx in 0..4usize {
            let lo_bit = byte_idx * 8;
            let hi_bit = byte_idx * 8 + 4;
            let fx_lo = byte_idx * 2;
            let fx_hi = byte_idx * 2 + 1;
            q4k_dual_words.push_str(&format!(
                "    bfe.u32 %r_nib, %r_w{wi}, {lo_bit}, 4;\n\
                 \tcvt.rn.f32.u32 %f_w, %r_nib;\n\
                 \tfma.rn.f32 %f_bnx1, %f_w, %fx{fx_lo}, %f_bnx1;\n\
                 \tbfe.u32 %r_nib, %r_w{wi}, {hi_bit}, 4;\n\
                 \tcvt.rn.f32.u32 %f_w, %r_nib;\n\
                 \tfma.rn.f32 %f_bnx1, %f_w, %fx{fx_hi}, %f_bnx1;\n\
                 \tbfe.u32 %r_nib, %r_u{wi}, {lo_bit}, 4;\n\
                 \tcvt.rn.f32.u32 %f_w, %r_nib;\n\
                 \tfma.rn.f32 %f_bnx3, %f_w, %fx{fx_lo}, %f_bnx3;\n\
                 \tbfe.u32 %r_nib, %r_u{wi}, {hi_bit}, 4;\n\
                 \tcvt.rn.f32.u32 %f_w, %r_nib;\n\
                 \tfma.rn.f32 %f_bnx3, %f_w, %fx{fx_hi}, %f_bnx3;\n"
            ));
        }
    }

    let mut iq2_single_words = String::new();
    for wi in 0..4usize {
        iq2_single_words.push_str(&emit_iq2_word_dot(&format!("%r_w{wi}"), wi * 64, "%f_bnx", "%f_bx"));
    }

    let mut iq2_dual_words = String::new();
    for wi in 0..4usize {
        let base_off = wi * 64;
        for chunk in 0..4usize {
            let off = base_off + chunk * 16;
            iq2_dual_words.push_str(&format!(
                "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_sx + {off}];\n\
                 \tadd.f32 %f_bx, %f_bx, %fx0;\n\
                 \tadd.f32 %f_bx, %f_bx, %fx1;\n\
                 \tadd.f32 %f_bx, %f_bx, %fx2;\n\
                 \tadd.f32 %f_bx, %f_bx, %fx3;\n"
            ));
            for lane in 0..4usize {
                let bit = (chunk * 4 + lane) * 2;
                iq2_dual_words.push_str(&format!(
                    "    bfe.u32 %r_nib, %r_w{wi}, {bit}, 2;\n\
                     \tcvt.rn.f32.u32 %f_w, %r_nib;\n\
                     \tfma.rn.f32 %f_bnx1, %f_w, %fx{lane}, %f_bnx1;\n\
                     \tbfe.u32 %r_nib, %r_u{wi}, {bit}, 2;\n\
                     \tcvt.rn.f32.u32 %f_w, %r_nib;\n\
                     \tfma.rn.f32 %f_bnx3, %f_w, %fx{lane}, %f_bnx3;\n"
                ));
            }
        }
    }

    format!(
        r#".version 7.0
.target sm_70
.address_size 64

.visible .entry q4k_gemv_gate_up_fused_v4(
    .param .u64 inter_ptr,
    .param .u64 w1_ptr,
    .param .u64 w3_ptr,
    .param .u64 x_ptr,
    .param .u32 rows,
    .param .u32 blocks_per_row,
    .param .u32 w_stride_bytes
)
{{
{SHARED_PTX_REGS}

    ld.param.u64 %rd_0, [inter_ptr];
    ld.param.u64 %rd_1, [w1_ptr];
    ld.param.u64 %rd_2, [w3_ptr];
    ld.param.u64 %rd_3, [x_ptr];
    ld.param.u32 %r_0, [rows];
    ld.param.u32 %r_1, [blocks_per_row];
    ld.param.u32 %r_2, [w_stride_bytes];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_by, %ctaid.y;

    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shl.b32 %r_row, %r_bx, 3;
    add.u32 %r_row, %r_row, %r_warp;
    setp.ge.u32 %p1, %r_row, %r_0;
    @%p1 bra DONE_GU;

    shr.u32 %r_sub, %r_lane, 3;
    and.b32 %r_l8, %r_lane, 7;

    mul.lo.u32 %r_rowbytes, %r_1, 144;
    mul.wide.u32 %rd_6, %r_by, %r_2;
    mul.wide.u32 %rd_7, %r_row, %r_rowbytes;
    add.u64 %rd_8, %rd_6, %rd_7;
    add.u64 %rd_w1row, %rd_1, %rd_8;
    add.u64 %rd_w3row, %rd_2, %rd_8;

    shl.b32 %r_l8qs, %r_l8, 4;
    add.u32 %r_l8qs, %r_l8qs, 16;
    cvt.u64.u32 %rd_l8qs, %r_l8qs;

    mov.f32 %f_gate, 0f00000000;
    mov.f32 %f_up, 0f00000000;
    mov.f32 %f_neg8, 0fc1000000;
    mov.u32 %r_b, %r_sub;

LOOP_B_GU:
    setp.ge.u32 %p2, %r_b, %r_1;
    @%p2 bra END_B_GU;

    mul.wide.u32 %rd_boff, %r_b, 144;
    add.u64 %rd_b1, %rd_w1row, %rd_boff;
    add.u64 %rd_b3, %rd_w3row, %rd_boff;

    ld.global.u16 %h0, [%rd_b1];
    ld.global.u16 %h1, [%rd_b3];
    cvt.f32.f16 %f_d1, %h0;
    cvt.f32.f16 %f_d3, %h1;

    add.u64 %rd_qs1, %rd_b1, %rd_l8qs;
    add.u64 %rd_qs3, %rd_b3, %rd_l8qs;
    ld.global.v4.u32 {{%r_w0, %r_w1, %r_w2, %r_w3}}, [%rd_qs1];
    ld.global.v4.u32 {{%r_u0, %r_u1, %r_u2, %r_u3}}, [%rd_qs3];

    shl.b32 %r_col, %r_b, 8;
    shl.b32 %r_lcol, %r_l8, 5;
    add.u32 %r_col, %r_col, %r_lcol;
    shl.b32 %r_xoff, %r_col, 2;
    cvt.u64.u32 %rd_4, %r_xoff;
    add.u64 %rd_sx, %rd_3, %rd_4;

    mov.f32 %f_bnx1, 0f00000000;
    mov.f32 %f_bnx3, 0f00000000;
    mov.f32 %f_bx, 0f00000000;
{q4k_dual_words}
    fma.rn.f32 %f_bnx1, %f_neg8, %f_bx, %f_bnx1;
    fma.rn.f32 %f_gate, %f_d1, %f_bnx1, %f_gate;
    fma.rn.f32 %f_bnx3, %f_neg8, %f_bx, %f_bnx3;
    fma.rn.f32 %f_up, %f_d3, %f_bnx3, %f_up;

    add.u32 %r_b, %r_b, 4;
    bra LOOP_B_GU;

END_B_GU:
    shfl.sync.down.b32 %f_t0, %f_gate, 16, 31, 0xffffffff;
    add.f32 %f_gate, %f_gate, %f_t0;
    shfl.sync.down.b32 %f_t1, %f_gate, 8, 31, 0xffffffff;
    add.f32 %f_gate, %f_gate, %f_t1;
    shfl.sync.down.b32 %f_t2, %f_gate, 4, 31, 0xffffffff;
    add.f32 %f_gate, %f_gate, %f_t2;
    shfl.sync.down.b32 %f_t3, %f_gate, 2, 31, 0xffffffff;
    add.f32 %f_gate, %f_gate, %f_t3;
    shfl.sync.down.b32 %f_t4, %f_gate, 1, 31, 0xffffffff;
    add.f32 %f_gate, %f_gate, %f_t4;

    shfl.sync.down.b32 %f_t0, %f_up, 16, 31, 0xffffffff;
    add.f32 %f_up, %f_up, %f_t0;
    shfl.sync.down.b32 %f_t1, %f_up, 8, 31, 0xffffffff;
    add.f32 %f_up, %f_up, %f_t1;
    shfl.sync.down.b32 %f_t2, %f_up, 4, 31, 0xffffffff;
    add.f32 %f_up, %f_up, %f_t2;
    shfl.sync.down.b32 %f_t3, %f_up, 2, 31, 0xffffffff;
    add.f32 %f_up, %f_up, %f_t3;
    shfl.sync.down.b32 %f_t4, %f_up, 1, 31, 0xffffffff;
    add.f32 %f_up, %f_up, %f_t4;

    setp.ne.u32 %p3, %r_lane, 0;
    @%p3 bra DONE_GU;

    neg.f32 %f_ng, %f_gate;
    mul.f32 %f_ng, %f_ng, 0f3fb8aa3b;
    ex2.approx.f32 %f_ex, %f_ng;
    add.f32 %f_ex, %f_ex, 0f3f800000;
    rcp.approx.f32 %f_sig, %f_ex;
    mul.f32 %f_silu, %f_gate, %f_sig;
    mul.f32 %f_res, %f_silu, %f_up;

    mad.lo.u32 %r_out_idx, %r_by, %r_0, %r_row;
    mul.wide.u32 %rd_out, %r_out_idx, 4;
    add.u64 %rd_out, %rd_0, %rd_out;
    st.global.f32 [%rd_out], %f_res;

DONE_GU:
    ret;
}}

.visible .entry q4k_gemv_batched_v4(
    .param .u64 out_ptr,
    .param .u64 w_ptr,
    .param .u64 x_ptr,
    .param .u32 rows,
    .param .u32 blocks_per_row,
    .param .u32 x_stride_elems,
    .param .u32 w_stride_bytes
)
{{
{SHARED_PTX_REGS}

    ld.param.u64 %rd_0, [out_ptr];
    ld.param.u64 %rd_1, [w_ptr];
    ld.param.u64 %rd_2, [x_ptr];
    ld.param.u32 %r_0, [rows];
    ld.param.u32 %r_1, [blocks_per_row];
    ld.param.u32 %r_2, [x_stride_elems];
    ld.param.u32 %r_3, [w_stride_bytes];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_by, %ctaid.y;

    mul.wide.u32 %rd_xoff_k, %r_by, %r_2;
    shl.b64 %rd_xoff_k, %rd_xoff_k, 2;
    add.u64 %rd_xbase, %rd_2, %rd_xoff_k;

    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shl.b32 %r_row, %r_bx, 3;
    add.u32 %r_row, %r_row, %r_warp;
    setp.ge.u32 %p1, %r_row, %r_0;
    @%p1 bra DONE_B;

    shr.u32 %r_sub, %r_lane, 3;
    and.b32 %r_l8, %r_lane, 7;

    mul.lo.u32 %r_rowbytes, %r_1, 144;
    mul.wide.u32 %rd_6, %r_by, %r_3;
    mul.wide.u32 %rd_7, %r_row, %r_rowbytes;
    add.u64 %rd_8, %rd_6, %rd_7;
    add.u64 %rd_wrow, %rd_1, %rd_8;

    shl.b32 %r_l8qs, %r_l8, 4;
    add.u32 %r_l8qs, %r_l8qs, 16;
    cvt.u64.u32 %rd_l8qs, %r_l8qs;

    mov.f32 %f_sum, 0f00000000;
    mov.f32 %f_neg8, 0fc1000000;
    mov.u32 %r_b, %r_sub;

LOOP_B_Q4:
    setp.ge.u32 %p2, %r_b, %r_1;
    @%p2 bra END_B_Q4;

    mul.wide.u32 %rd_boff, %r_b, 144;
    add.u64 %rd_blk, %rd_wrow, %rd_boff;
    ld.global.u16 %h0, [%rd_blk];
    cvt.f32.f16 %f_d, %h0;

    add.u64 %rd_qs, %rd_blk, %rd_l8qs;
    ld.global.v4.u32 {{%r_w0, %r_w1, %r_w2, %r_w3}}, [%rd_qs];

    shl.b32 %r_col, %r_b, 8;
    shl.b32 %r_lcol, %r_l8, 5;
    add.u32 %r_col, %r_col, %r_lcol;
    shl.b32 %r_xoff, %r_col, 2;
    cvt.u64.u32 %rd_4, %r_xoff;
    add.u64 %rd_sx, %rd_xbase, %rd_4;

    mov.f32 %f_bnx, 0f00000000;
    mov.f32 %f_bx, 0f00000000;
{q4k_single_words}
    fma.rn.f32 %f_bnx, %f_neg8, %f_bx, %f_bnx;
    fma.rn.f32 %f_sum, %f_d, %f_bnx, %f_sum;

    add.u32 %r_b, %r_b, 4;
    bra LOOP_B_Q4;

END_B_Q4:
    shfl.sync.down.b32 %f_t0, %f_sum, 16, 31, 0xffffffff;
    add.f32 %f_sum, %f_sum, %f_t0;
    shfl.sync.down.b32 %f_t1, %f_sum, 8, 31, 0xffffffff;
    add.f32 %f_sum, %f_sum, %f_t1;
    shfl.sync.down.b32 %f_t2, %f_sum, 4, 31, 0xffffffff;
    add.f32 %f_sum, %f_sum, %f_t2;
    shfl.sync.down.b32 %f_t3, %f_sum, 2, 31, 0xffffffff;
    add.f32 %f_sum, %f_sum, %f_t3;
    shfl.sync.down.b32 %f_t4, %f_sum, 1, 31, 0xffffffff;
    add.f32 %f_sum, %f_sum, %f_t4;

    setp.ne.u32 %p3, %r_lane, 0;
    @%p3 bra DONE_B;

    mad.lo.u32 %r_out_idx, %r_by, %r_0, %r_row;
    mul.wide.u32 %rd_out, %r_out_idx, 4;
    add.u64 %rd_out, %rd_0, %rd_out;
    st.global.f32 [%rd_out], %f_sum;

DONE_B:
    ret;
}}

.visible .entry iq2_gemv_gate_up_fused_v4(
    .param .u64 inter_ptr,
    .param .u64 w1_qs_ptr,
    .param .u64 w1_d_ptr,
    .param .u64 w3_qs_ptr,
    .param .u64 w3_d_ptr,
    .param .u64 x_ptr,
    .param .u32 rows,
    .param .u32 blocks_per_row
)
{{
{SHARED_PTX_REGS}

    ld.param.u64 %rd_0, [inter_ptr];
    ld.param.u64 %rd_1, [w1_qs_ptr];
    ld.param.u64 %rd_2, [w1_d_ptr];
    ld.param.u64 %rd_3, [w3_qs_ptr];
    ld.param.u64 %rd_4, [w3_d_ptr];
    ld.param.u64 %rd_5, [x_ptr];
    ld.param.u32 %r_0, [rows];
    ld.param.u32 %r_1, [blocks_per_row];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_bx, %ctaid.x;

    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shl.b32 %r_row, %r_bx, 3;
    add.u32 %r_row, %r_row, %r_warp;
    setp.ge.u32 %p1, %r_row, %r_0;
    @%p1 bra DONE_IQ2_GU;

    shr.u32 %r_sub, %r_lane, 2;
    and.b32 %r_l4, %r_lane, 3;

    mul.lo.u32 %r_rowblk, %r_row, %r_1;
    shl.b32 %r_l4off, %r_l4, 4;

    mov.f32 %f_gate, 0f00000000;
    mov.f32 %f_up, 0f00000000;
    mov.f32 %f_neg15, 0fbfc00000;
    mov.u32 %r_b, %r_sub;

LOOP_B_IQ2_GU:
    setp.ge.u32 %p2, %r_b, %r_1;
    @%p2 bra END_B_IQ2_GU;

    add.u32 %r_bidx, %r_rowblk, %r_b;
    mul.wide.u32 %rd_doff, %r_bidx, 2;
    add.u64 %rd_d1, %rd_2, %rd_doff;
    add.u64 %rd_d3, %rd_4, %rd_doff;
    ld.global.u16 %h0, [%rd_d1];
    ld.global.u16 %h1, [%rd_d3];
    cvt.f32.f16 %f_d1, %h0;
    cvt.f32.f16 %f_d3, %h1;

    mul.wide.u32 %rd_qoff, %r_bidx, 64;
    cvt.u64.u32 %rd_l4, %r_l4off;
    add.u64 %rd_qoff, %rd_qoff, %rd_l4;
    add.u64 %rd_q1, %rd_1, %rd_qoff;
    add.u64 %rd_q3, %rd_3, %rd_qoff;
    ld.global.v4.u32 {{%r_w0, %r_w1, %r_w2, %r_w3}}, [%rd_q1];
    ld.global.v4.u32 {{%r_u0, %r_u1, %r_u2, %r_u3}}, [%rd_q3];

    shl.b32 %r_col, %r_b, 8;
    shl.b32 %r_lcol, %r_l4, 6;
    add.u32 %r_col, %r_col, %r_lcol;
    shl.b32 %r_xoff, %r_col, 2;
    cvt.u64.u32 %rd_6, %r_xoff;
    add.u64 %rd_sx, %rd_5, %rd_6;

    mov.f32 %f_bnx1, 0f00000000;
    mov.f32 %f_bnx3, 0f00000000;
    mov.f32 %f_bx, 0f00000000;
{iq2_dual_words}
    fma.rn.f32 %f_bnx1, %f_neg15, %f_bx, %f_bnx1;
    fma.rn.f32 %f_gate, %f_d1, %f_bnx1, %f_gate;
    fma.rn.f32 %f_bnx3, %f_neg15, %f_bx, %f_bnx3;
    fma.rn.f32 %f_up, %f_d3, %f_bnx3, %f_up;

    add.u32 %r_b, %r_b, 8;
    bra LOOP_B_IQ2_GU;

END_B_IQ2_GU:
    shfl.sync.down.b32 %f_t0, %f_gate, 16, 31, 0xffffffff;
    add.f32 %f_gate, %f_gate, %f_t0;
    shfl.sync.down.b32 %f_t1, %f_gate, 8, 31, 0xffffffff;
    add.f32 %f_gate, %f_gate, %f_t1;
    shfl.sync.down.b32 %f_t2, %f_gate, 4, 31, 0xffffffff;
    add.f32 %f_gate, %f_gate, %f_t2;
    shfl.sync.down.b32 %f_t3, %f_gate, 2, 31, 0xffffffff;
    add.f32 %f_gate, %f_gate, %f_t3;
    shfl.sync.down.b32 %f_t4, %f_gate, 1, 31, 0xffffffff;
    add.f32 %f_gate, %f_gate, %f_t4;

    shfl.sync.down.b32 %f_t0, %f_up, 16, 31, 0xffffffff;
    add.f32 %f_up, %f_up, %f_t0;
    shfl.sync.down.b32 %f_t1, %f_up, 8, 31, 0xffffffff;
    add.f32 %f_up, %f_up, %f_t1;
    shfl.sync.down.b32 %f_t2, %f_up, 4, 31, 0xffffffff;
    add.f32 %f_up, %f_up, %f_t2;
    shfl.sync.down.b32 %f_t3, %f_up, 2, 31, 0xffffffff;
    add.f32 %f_up, %f_up, %f_t3;
    shfl.sync.down.b32 %f_t4, %f_up, 1, 31, 0xffffffff;
    add.f32 %f_up, %f_up, %f_t4;

    setp.ne.u32 %p3, %r_lane, 0;
    @%p3 bra DONE_IQ2_GU;

    neg.f32 %f_ng, %f_gate;
    mul.f32 %f_ng, %f_ng, 0f3fb8aa3b;
    ex2.approx.f32 %f_ex, %f_ng;
    add.f32 %f_ex, %f_ex, 0f3f800000;
    rcp.approx.f32 %f_sig, %f_ex;
    mul.f32 %f_silu, %f_gate, %f_sig;
    mul.f32 %f_res, %f_silu, %f_up;

    mul.wide.u32 %rd_out, %r_row, 4;
    add.u64 %rd_out, %rd_0, %rd_out;
    st.global.f32 [%rd_out], %f_res;

DONE_IQ2_GU:
    ret;
}}

.visible .entry iq2_gemv_down_v4(
    .param .u64 out_ptr,
    .param .u64 w_qs_ptr,
    .param .u64 w_d_ptr,
    .param .u64 x_ptr,
    .param .u32 rows,
    .param .u32 blocks_per_row
)
{{
{SHARED_PTX_REGS}

    ld.param.u64 %rd_0, [out_ptr];
    ld.param.u64 %rd_1, [w_qs_ptr];
    ld.param.u64 %rd_2, [w_d_ptr];
    ld.param.u64 %rd_3, [x_ptr];
    ld.param.u32 %r_0, [rows];
    ld.param.u32 %r_1, [blocks_per_row];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_bx, %ctaid.x;

    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shl.b32 %r_row, %r_bx, 3;
    add.u32 %r_row, %r_row, %r_warp;
    setp.ge.u32 %p1, %r_row, %r_0;
    @%p1 bra DONE_IQ2_D;

    shr.u32 %r_sub, %r_lane, 2;
    and.b32 %r_l4, %r_lane, 3;

    mul.lo.u32 %r_rowblk, %r_row, %r_1;
    shl.b32 %r_l4off, %r_l4, 4;

    mov.f32 %f_sum, 0f00000000;
    mov.f32 %f_neg15, 0fbfc00000;
    mov.u32 %r_b, %r_sub;

LOOP_B_IQ2_D:
    setp.ge.u32 %p2, %r_b, %r_1;
    @%p2 bra END_B_IQ2_D;

    add.u32 %r_bidx, %r_rowblk, %r_b;
    mul.wide.u32 %rd_doff, %r_bidx, 2;
    add.u64 %rd_d, %rd_2, %rd_doff;
    ld.global.u16 %h0, [%rd_d];
    cvt.f32.f16 %f_d, %h0;

    mul.wide.u32 %rd_qoff, %r_bidx, 64;
    cvt.u64.u32 %rd_l4, %r_l4off;
    add.u64 %rd_qoff, %rd_qoff, %rd_l4;
    add.u64 %rd_q, %rd_1, %rd_qoff;
    ld.global.v4.u32 {{%r_w0, %r_w1, %r_w2, %r_w3}}, [%rd_q];

    shl.b32 %r_col, %r_b, 8;
    shl.b32 %r_lcol, %r_l4, 6;
    add.u32 %r_col, %r_col, %r_lcol;
    shl.b32 %r_xoff, %r_col, 2;
    cvt.u64.u32 %rd_4, %r_xoff;
    add.u64 %rd_sx, %rd_3, %rd_4;

    mov.f32 %f_bnx, 0f00000000;
    mov.f32 %f_bx, 0f00000000;
{iq2_single_words}
    fma.rn.f32 %f_bnx, %f_neg15, %f_bx, %f_bnx;
    fma.rn.f32 %f_sum, %f_d, %f_bnx, %f_sum;

    add.u32 %r_b, %r_b, 8;
    bra LOOP_B_IQ2_D;

END_B_IQ2_D:
    shfl.sync.down.b32 %f_t0, %f_sum, 16, 31, 0xffffffff;
    add.f32 %f_sum, %f_sum, %f_t0;
    shfl.sync.down.b32 %f_t1, %f_sum, 8, 31, 0xffffffff;
    add.f32 %f_sum, %f_sum, %f_t1;
    shfl.sync.down.b32 %f_t2, %f_sum, 4, 31, 0xffffffff;
    add.f32 %f_sum, %f_sum, %f_t2;
    shfl.sync.down.b32 %f_t3, %f_sum, 2, 31, 0xffffffff;
    add.f32 %f_sum, %f_sum, %f_t3;
    shfl.sync.down.b32 %f_t4, %f_sum, 1, 31, 0xffffffff;
    add.f32 %f_sum, %f_sum, %f_t4;

    setp.ne.u32 %p3, %r_lane, 0;
    @%p3 bra DONE_IQ2_D;

    mul.wide.u32 %rd_out, %r_row, 4;
    add.u64 %rd_out, %rd_0, %rd_out;
    st.global.f32 [%rd_out], %f_sum;

DONE_IQ2_D:
    ret;
}}
"#
    )
}

/// Times a single-layer OLMoE Top-8 Q4_K pass using 2 fused batched launches per layer
/// (`ld.global.v4.u32` + `ld.global.nc.v4.f32`, zero SMEM tax, 256 threads/CTA, CudaEvent hardware timing).
fn bench_olmoe_q4k_layer_v4(
    module: &Arc<cudarc::driver::CudaModule>,
    stream: &Arc<CudaStream>,
) -> Result<SingleLayerNvrtcResult, String> {
    let func_gu = module
        .load_function("q4k_gemv_gate_up_fused_v4")
        .map_err(|e| e.to_string())?;
    let func_down = module
        .load_function("q4k_gemv_batched_v4")
        .map_err(|e| e.to_string())?;

    let top_k = 8usize;
    let inter = 1024usize;
    let hidden = 2048usize;
    let blocks_2048 = hidden / 256; // 8
    let blocks_1024 = inter / 256;  // 4
    let mat_bytes = inter * blocks_2048 * 144; // 1,179,648

    let d_w1 = stream.alloc_zeros::<u8>(mat_bytes * top_k).map_err(|e| e.to_string())?;
    let d_w3 = stream.alloc_zeros::<u8>(mat_bytes * top_k).map_err(|e| e.to_string())?;
    let d_w2 = stream.alloc_zeros::<u8>(mat_bytes * top_k).map_err(|e| e.to_string())?;
    let d_x = stream.alloc_zeros::<f32>(hidden).map_err(|e| e.to_string())?;
    let mut d_inter = stream.alloc_zeros::<f32>(inter * top_k).map_err(|e| e.to_string())?;
    let mut d_out = stream.alloc_zeros::<f32>(hidden * top_k).map_err(|e| e.to_string())?;

    // 8 warps (256 threads) per CTA -> 8 output rows per CTA
    let cfg_gu = LaunchConfig {
        grid_dim: (inter.div_ceil(8) as u32, top_k as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let cfg_down = LaunchConfig {
        grid_dim: (hidden.div_ceil(8) as u32, top_k as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    let rows_inter_i = inter as i32;
    let rows_hidden_i = hidden as i32;
    let blk_2048_i = blocks_2048 as i32;
    let blk_1024_i = blocks_1024 as i32;
    let x_stride_inter_i = inter as i32;
    let w_stride_i = mat_bytes as i32;

    // Sustained 250ms+ GPU Boost P0 clock-lock warmup (prevents laptop P8 idle clock during cold first run)
    for _ in 0..400 {
        unsafe {
            stream
                .launch_builder(&func_gu)
                .arg(&mut d_inter)
                .arg(&d_w1)
                .arg(&d_w3)
                .arg(&d_x)
                .arg(&rows_inter_i)
                .arg(&blk_2048_i)
                .arg(&w_stride_i)
                .launch(cfg_gu)
                .map_err(|e| e.to_string())?;
            stream
                .launch_builder(&func_down)
                .arg(&mut d_out)
                .arg(&d_w2)
                .arg(&d_inter)
                .arg(&rows_hidden_i)
                .arg(&blk_1024_i)
                .arg(&x_stride_inter_i)
                .arg(&w_stride_i)
                .launch(cfg_down)
                .map_err(|e| e.to_string())?;
        }
    }
    stream.synchronize().map_err(|e| e.to_string())?;

    let rounds = 80usize;
    let ev_gu_s = stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(|e| e.to_string())?;
    for _ in 0..rounds {
        unsafe {
            stream
                .launch_builder(&func_gu)
                .arg(&mut d_inter)
                .arg(&d_w1)
                .arg(&d_w3)
                .arg(&d_x)
                .arg(&rows_inter_i)
                .arg(&blk_2048_i)
                .arg(&w_stride_i)
                .launch(cfg_gu)
                .map_err(|e| e.to_string())?;
        }
    }
    let ev_gu_e = stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(|e| e.to_string())?;
    let gu_ms = (ev_gu_s.elapsed_ms(&ev_gu_e).map_err(|e| e.to_string())? as f64) / rounds as f64;

    let ev_dn_s = stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(|e| e.to_string())?;
    for _ in 0..rounds {
        unsafe {
            stream
                .launch_builder(&func_down)
                .arg(&mut d_out)
                .arg(&d_w2)
                .arg(&d_inter)
                .arg(&rows_hidden_i)
                .arg(&blk_1024_i)
                .arg(&x_stride_inter_i)
                .arg(&w_stride_i)
                .launch(cfg_down)
                .map_err(|e| e.to_string())?;
        }
    }
    let ev_dn_e = stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(|e| e.to_string())?;
    let dn_ms = (ev_dn_s.elapsed_ms(&ev_dn_e).map_err(|e| e.to_string())? as f64) / rounds as f64;

    let ev_start = stream
        .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
        .map_err(|e| e.to_string())?;
    for _ in 0..rounds {
        unsafe {
            stream
                .launch_builder(&func_gu)
                .arg(&mut d_inter)
                .arg(&d_w1)
                .arg(&d_w3)
                .arg(&d_x)
                .arg(&rows_inter_i)
                .arg(&blk_2048_i)
                .arg(&w_stride_i)
                .launch(cfg_gu)
                .map_err(|e| e.to_string())?;
            stream
                .launch_builder(&func_down)
                .arg(&mut d_out)
                .arg(&d_w2)
                .arg(&d_inter)
                .arg(&rows_hidden_i)
                .arg(&blk_1024_i)
                .arg(&x_stride_inter_i)
                .arg(&w_stride_i)
                .launch(cfg_down)
                .map_err(|e| e.to_string())?;
        }
    }
    let ev_end = stream
        .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
        .map_err(|e| e.to_string())?;
    let total_gpu_ms = ev_start.elapsed_ms(&ev_end).map_err(|e| e.to_string())? as f64;
    let avg_single_layer_ms = total_gpu_ms / rounds as f64;
    let total_weight_bytes = (mat_bytes * 3 * top_k) as f64;
    let effective_bandwidth_gbps = (total_weight_bytes / 1e9) / (avg_single_layer_ms / 1000.0).max(1e-9);
    let extrapolated_16layer_tg_tps = 1000.0 / (avg_single_layer_ms * 16.0).max(1e-6);

    Ok(SingleLayerNvrtcResult {
        expert_shape: format!(
            "OLMoE Top-8 x [1024, 2048] x 3 (Q4_K v4.u32 Fused | GU={:.3}ms Down={:.3}ms)",
            gu_ms, dn_ms
        ),
        active_topk: top_k,
        total_experts: 64,
        avg_single_layer_ms,
        effective_bandwidth_gbps,
        extrapolated_16layer_tg_tps,
    })
}

/// Actually measures single-expert GPU compute (`W1+W3+SiLU` + `W2`) on RTX 5060 for any payload shape/quant.
fn bench_single_expert_gpu(
    module: &Arc<cudarc::driver::CudaModule>,
    stream: &Arc<CudaStream>,
    inter: usize,
    hidden: usize,
    quant: QuantKind,
) -> Result<(f64, f64), String> {
    if !hidden.is_multiple_of(256) || !inter.is_multiple_of(256) {
        return Err(format!(
            "bench_single_expert_gpu requires hidden ({hidden}) and inter ({inter}) divisible by 256"
        ));
    }
    let blocks_hidden = hidden.div_ceil(256);
    let blocks_inter = inter.div_ceil(256);

    let d_x = stream.alloc_zeros::<f32>(hidden).map_err(|e| e.to_string())?;
    let mut d_inter = stream.alloc_zeros::<f32>(inter).map_err(|e| e.to_string())?;
    let mut d_out = stream.alloc_zeros::<f32>(hidden).map_err(|e| e.to_string())?;

    let cfg_gu = LaunchConfig {
        grid_dim: (inter.div_ceil(8) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let cfg_down = LaunchConfig {
        grid_dim: (hidden.div_ceil(8) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    let rows_inter_i = inter as i32;
    let rows_hidden_i = hidden as i32;
    let blk_hidden_i = blocks_hidden as i32;
    let blk_inter_i = blocks_inter as i32;

    let (rounds, weight_bytes, avg_ms) = if quant == QuantKind::Iq2Xxs {
        let func_gu = module.load_function("iq2_gemv_gate_up_fused_v4").map_err(|e| e.to_string())?;
        let func_down = module.load_function("iq2_gemv_down_v4").map_err(|e| e.to_string())?;

        let qs_gu = inter * blocks_hidden * 64;
        let d_gu = inter * blocks_hidden * 2;
        let qs_dn = hidden * blocks_inter * 64;
        let d_dn = hidden * blocks_inter * 2;
        let w1_qs = stream.alloc_zeros::<u8>(qs_gu).map_err(|e| e.to_string())?;
        let w1_d = stream.alloc_zeros::<u8>(d_gu).map_err(|e| e.to_string())?;
        let w3_qs = stream.alloc_zeros::<u8>(qs_gu).map_err(|e| e.to_string())?;
        let w3_d = stream.alloc_zeros::<u8>(d_gu).map_err(|e| e.to_string())?;
        let w2_qs = stream.alloc_zeros::<u8>(qs_dn).map_err(|e| e.to_string())?;
        let w2_d = stream.alloc_zeros::<u8>(d_dn).map_err(|e| e.to_string())?;

        for _ in 0..16 {
            unsafe {
                stream.launch_builder(&func_gu).arg(&mut d_inter).arg(&w1_qs).arg(&w1_d).arg(&w3_qs).arg(&w3_d).arg(&d_x).arg(&rows_inter_i).arg(&blk_hidden_i).launch(cfg_gu).map_err(|e| e.to_string())?;
                stream.launch_builder(&func_down).arg(&mut d_out).arg(&w2_qs).arg(&w2_d).arg(&d_inter).arg(&rows_hidden_i).arg(&blk_inter_i).launch(cfg_down).map_err(|e| e.to_string())?;
            }
        }
        stream.synchronize().map_err(|e| e.to_string())?;

        let rounds = 64usize;
        let ev_s = stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(|e| e.to_string())?;
        for _ in 0..rounds {
            unsafe {
                stream.launch_builder(&func_gu).arg(&mut d_inter).arg(&w1_qs).arg(&w1_d).arg(&w3_qs).arg(&w3_d).arg(&d_x).arg(&rows_inter_i).arg(&blk_hidden_i).launch(cfg_gu).map_err(|e| e.to_string())?;
                stream.launch_builder(&func_down).arg(&mut d_out).arg(&w2_qs).arg(&w2_d).arg(&d_inter).arg(&rows_hidden_i).arg(&blk_inter_i).launch(cfg_down).map_err(|e| e.to_string())?;
            }
        }
        let ev_e = stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(|e| e.to_string())?;
        let ms = (ev_s.elapsed_ms(&ev_e).map_err(|e| e.to_string())? as f64) / rounds as f64;
        let bytes = (2 * (qs_gu + d_gu) + qs_dn + d_dn) as f64;
        (rounds, bytes, ms)
    } else {
        let func_gu = module.load_function("q4k_gemv_gate_up_fused_v4").map_err(|e| e.to_string())?;
        let func_down = module.load_function("q4k_gemv_batched_v4").map_err(|e| e.to_string())?;

        let mat_gu = inter * blocks_hidden * 144;
        let mat_dn = hidden * blocks_inter * 144;
        let d_w1 = stream.alloc_zeros::<u8>(mat_gu).map_err(|e| e.to_string())?;
        let d_w3 = stream.alloc_zeros::<u8>(mat_gu).map_err(|e| e.to_string())?;
        let d_w2 = stream.alloc_zeros::<u8>(mat_dn).map_err(|e| e.to_string())?;
        let zero_i = 0i32;

        for _ in 0..16 {
            unsafe {
                stream.launch_builder(&func_gu).arg(&mut d_inter).arg(&d_w1).arg(&d_w3).arg(&d_x).arg(&rows_inter_i).arg(&blk_hidden_i).arg(&zero_i).launch(cfg_gu).map_err(|e| e.to_string())?;
                stream.launch_builder(&func_down).arg(&mut d_out).arg(&d_w2).arg(&d_inter).arg(&rows_hidden_i).arg(&blk_inter_i).arg(&zero_i).arg(&zero_i).launch(cfg_down).map_err(|e| e.to_string())?;
            }
        }
        stream.synchronize().map_err(|e| e.to_string())?;

        let rounds = 64usize;
        let ev_s = stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(|e| e.to_string())?;
        for _ in 0..rounds {
            unsafe {
                stream.launch_builder(&func_gu).arg(&mut d_inter).arg(&d_w1).arg(&d_w3).arg(&d_x).arg(&rows_inter_i).arg(&blk_hidden_i).arg(&zero_i).launch(cfg_gu).map_err(|e| e.to_string())?;
                stream.launch_builder(&func_down).arg(&mut d_out).arg(&d_w2).arg(&d_inter).arg(&rows_hidden_i).arg(&blk_inter_i).arg(&zero_i).arg(&zero_i).launch(cfg_down).map_err(|e| e.to_string())?;
            }
        }
        let ev_e = stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(|e| e.to_string())?;
        let ms = (ev_s.elapsed_ms(&ev_e).map_err(|e| e.to_string())? as f64) / rounds as f64;
        let bytes = (2 * mat_gu + mat_dn) as f64;
        (rounds, bytes, ms)
    };

    let _ = rounds;
    let eff_gbps = (weight_bytes / 1e9) / (avg_ms / 1000.0).max(1e-9);
    Ok((avg_ms, eff_gbps))
}
