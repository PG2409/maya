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

pub const Q8_BLOCK_SIZE: usize = 32;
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
    if rows == 0 || cols == 0 {
        return out;
    }

    let can_avx2 = {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && cols.is_multiple_of(QK_K)
                && x.len() >= cols
                && bytes.len() >= rows.saturating_mul(blocks_per_row).saturating_mul(144)
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            false
        }
    };

    if can_avx2 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if rows >= 64 {
                matvec_pool_dispatch(bytes, x, &mut out, blocks_per_row, MatvecKind::Q4KAvx2);
            } else {
                unsafe {
                    matvec_q4_k_avx2_range(bytes, x, &mut out, 0, rows, blocks_per_row);
                }
            }
            return out;
        }
    }

    matvec_q4_k_scalar_range(bytes, x, &mut out, 0, rows, cols, blocks_per_row);
    out
}

fn matvec_q4_k_scalar_range(
    bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    start_row: usize,
    _end_row: usize,
    cols: usize,
    blocks_per_row: usize,
) {
    for (local_idx, out_slot) in out.iter_mut().enumerate() {
        let row = start_row + local_idx;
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
                    if c0 < cols && c0 < x.len() {
                        sum += (d1 * ((byte & 0x0F) as f32) - m1) * x[c0];
                    }
                    if c1 < cols && c1 < x.len() {
                        sum += (d2 * (((byte >> 4) & 0x0F) as f32) - m2) * x[c1];
                    }
                }
            }
        }
        *out_slot = sum;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matvec_q4_k_avx2_range(
    bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    start_row: usize,
    _end_row: usize,
    blocks_per_row: usize,
) {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi32(0x0F0F_0F0F);
    let row_stride = blocks_per_row * 144;

    for (local_idx, out_slot) in out.iter_mut().enumerate() {
        let row = start_row + local_idx;
        let row_ptr = bytes.as_ptr().add(row * row_stride);
        let mut acc = _mm256_setzero_ps();

        for b in 0..blocks_per_row {
            let blk_ptr = row_ptr.add(b * 144);
            let d = f16_to_f32(u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]));
            let dmin = f16_to_f32(u16::from_le_bytes([*blk_ptr.add(2), *blk_ptr.add(3)]));
            let mut packed_scales = [0u8; 12];
            std::ptr::copy_nonoverlapping(blk_ptr.add(4), packed_scales.as_mut_ptr(), 12);
            let (scales, mins) = unpack_q4k_scales(&packed_scales);
            let qs_ptr = blk_ptr.add(16);
            let x_blk_ptr = x.as_ptr().add(b * QK_K);

            for chunk in 0..4usize {
                let is = chunk * 2;
                let d1_v = _mm256_set1_ps(d * (scales[is] as f32));
                let neg_m1_v = _mm256_set1_ps(-dmin * (mins[is] as f32));
                let d2_v = _mm256_set1_ps(d * (scales[is + 1] as f32));
                let neg_m2_v = _mm256_set1_ps(-dmin * (mins[is + 1] as f32));
                let base_col = chunk * 64;
                let q_chunk = qs_ptr.add(chunk * 32);

                for g in 0..4usize {
                    let packed = _mm_loadl_epi64(q_chunk.add(g * 8) as *const __m128i);
                    let lo_i = _mm256_cvtepu8_epi32(packed);
                    let lo_n = _mm256_and_si256(lo_i, mask_lo);
                    let wf = _mm256_cvtepi32_ps(lo_n);
                    let w_lo = _mm256_fmadd_ps(d1_v, wf, neg_m1_v);
                    let x_lo = _mm256_loadu_ps(x_blk_ptr.add(base_col + g * 8));
                    acc = _mm256_fmadd_ps(w_lo, x_lo, acc);

                    let hi_n = _mm256_srli_epi32(lo_i, 4);
                    let wf_hi = _mm256_cvtepi32_ps(hi_n);
                    let w_hi = _mm256_fmadd_ps(d2_v, wf_hi, neg_m2_v);
                    let x_hi = _mm256_loadu_ps(x_blk_ptr.add(base_col + 32 + g * 8));
                    acc = _mm256_fmadd_ps(w_hi, x_hi, acc);
                }
            }
        }

        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        *out_slot = tmp.iter().sum();
    }
}

#[derive(Clone, Copy)]
enum MatvecKind {
    Q4KAvx2,
    Q6KScalar(usize),
    Q6KAvx2,
}

struct MatvecJob {
    bytes_ptr: usize,
    bytes_len: usize,
    x_ptr: usize,
    x_len: usize,
    out_ptr: usize,
    out_len: usize,
    blocks_per_row: usize,
    kind: MatvecKind,
}

struct MatvecShared {
    job: std::cell::UnsafeCell<Option<MatvecJob>>,
    epoch: std::sync::atomic::AtomicU64,
    remaining: std::sync::atomic::AtomicUsize,
    panicked: std::sync::atomic::AtomicBool,
}

unsafe impl Sync for MatvecShared {}

struct MatvecPool {
    dispatch_lock: std::sync::Mutex<()>,
    shared: std::sync::Arc<MatvecShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
    num_threads: usize,
}

fn matvec_execute_slice(job: &MatvecJob, tid: usize, num_threads: usize) {
    let start_row = (job.out_len * tid) / num_threads;
    let end_row = (job.out_len * (tid + 1)) / num_threads;
    if start_row >= end_row {
        return;
    }
    let bytes = unsafe { std::slice::from_raw_parts(job.bytes_ptr as *const u8, job.bytes_len) };
    let x = unsafe { std::slice::from_raw_parts(job.x_ptr as *const f32, job.x_len) };
    // Disjoint per-thread output slice so concurrent workers never form overlapping `&mut [f32]`.
    let out = unsafe {
        std::slice::from_raw_parts_mut((job.out_ptr as *mut f32).add(start_row), end_row - start_row)
    };
    match job.kind {
        MatvecKind::Q4KAvx2 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            unsafe {
                matvec_q4_k_avx2_range(bytes, x, out, start_row, end_row, job.blocks_per_row);
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            {
                let _ = (bytes, x, out, start_row, end_row);
            }
        }
        MatvecKind::Q6KAvx2 => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            unsafe {
                matvec_q6_k_avx2_range(bytes, x, out, start_row, end_row, job.blocks_per_row);
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            {
                let _ = (bytes, x, out, start_row, end_row);
            }
        }
        MatvecKind::Q6KScalar(cols) => {
            matvec_q6_k_scalar_range(bytes, x, out, start_row, end_row, cols, job.blocks_per_row);
        }
    }
}

fn matvec_pool() -> &'static MatvecPool {
    static POOL: std::sync::OnceLock<MatvecPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        // shortcut: two measuring knobs read once (SRI_MATVEC_THREADS, SRI_MATVEC_CORES="0,2,4"); make them the plan's own
        // numbers if running RAM experts on the processor is ever kept.
        let num_threads = std::env::var("SRI_MATVEC_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.clamp(2, 16))
            .or_else(|| std::thread::available_parallelism().map(|n| n.get().clamp(2, 8)).ok())
            .unwrap_or(4);
        let cores: Vec<usize> = std::env::var("SRI_MATVEC_CORES").ok().map(|v| v.split(',').filter_map(|c| c.trim().parse().ok()).collect()).unwrap_or_default();
        let shared = std::sync::Arc::new(MatvecShared {
            job: std::cell::UnsafeCell::new(None),
            epoch: std::sync::atomic::AtomicU64::new(0),
            remaining: std::sync::atomic::AtomicUsize::new(0),
            panicked: std::sync::atomic::AtomicBool::new(false),
        });
        let mut workers = Vec::with_capacity(num_threads - 1);
        for tid in 1..num_threads {
            let s = std::sync::Arc::clone(&shared);
            let pin = cores.get(tid % cores.len().max(1)).copied();
            workers.push(std::thread::spawn(move || {
                if let Some(id) = pin {
                    core_affinity::set_for_current(core_affinity::CoreId { id });
                }
                let mut seen_epoch = 0u64;
                loop {
                    let mut spins = 0u32;
                    loop {
                        let cur = s.epoch.load(std::sync::atomic::Ordering::Acquire);
                        if cur != seen_epoch {
                            seen_epoch = cur;
                            break;
                        }
                        if spins < 2000 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else {
                            std::thread::park();
                            spins = 0;
                        }
                    }
                    struct DoneGuard<'a>(&'a MatvecShared);
                    impl Drop for DoneGuard<'_> {
                        fn drop(&mut self) {
                            self.0.remaining.fetch_sub(1, std::sync::atomic::Ordering::Release);
                        }
                    }
                    let _done = DoneGuard(&s);
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let job_ref = unsafe { &*s.job.get() };
                        if let Some(job) = job_ref.as_ref() {
                            matvec_execute_slice(job, tid, num_threads);
                        }
                    }));
                    if res.is_err() {
                        s.panicked.store(true, std::sync::atomic::Ordering::Release);
                    }
                }
            }));
        }
        MatvecPool {
            dispatch_lock: std::sync::Mutex::new(()),
            shared,
            workers,
            num_threads,
        }
    })
}

fn matvec_pool_dispatch(
    bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    blocks_per_row: usize,
    kind: MatvecKind,
) {
    let pool = matvec_pool();
    let _guard = pool.dispatch_lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let job = MatvecJob {
        bytes_ptr: bytes.as_ptr() as usize,
        bytes_len: bytes.len(),
        x_ptr: x.as_ptr() as usize,
        x_len: x.len(),
        out_ptr: out.as_mut_ptr() as usize,
        out_len: out.len(),
        blocks_per_row,
        kind,
    };
    pool.shared.panicked.store(false, std::sync::atomic::Ordering::Release);
    unsafe {
        *pool.shared.job.get() = Some(job);
    }
    pool.shared
        .remaining
        .store(pool.num_threads - 1, std::sync::atomic::Ordering::Release);
    pool.shared
        .epoch
        .fetch_add(1, std::sync::atomic::Ordering::Release);
    struct JoinGuard<'a>(&'a MatvecShared);
    impl Drop for JoinGuard<'_> {
        fn drop(&mut self) {
            while self.0.remaining.load(std::sync::atomic::Ordering::Acquire) != 0 {
                std::hint::spin_loop();
            }
            unsafe {
                *self.0.job.get() = None;
            }
        }
    }
    let join_guard = JoinGuard(&pool.shared);
    for w in &pool.workers {
        w.thread().unpark();
    }
    if let Some(job_ref) = unsafe { (&*pool.shared.job.get()).as_ref() } {
        matvec_execute_slice(job_ref, 0, pool.num_threads);
    }
    drop(join_guard);
    if pool.shared.panicked.swap(false, std::sync::atomic::Ordering::AcqRel) {
        panic!("matvec worker panicked during CPU matrix-vector multiply");
    }
}



pub const Q6_K_BLOCK_SIZE: usize = 256;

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
    if q6_k_can_avx2(bytes, x, rows, cols) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if rows >= 64 {
                matvec_pool_dispatch(bytes, x, &mut out, blocks_per_row, MatvecKind::Q6KAvx2);
            } else {
                unsafe { matvec_q6_k_avx2_range(bytes, x, &mut out, 0, rows, blocks_per_row) };
            }
            return out;
        }
    }
    if rows >= 64 && cols > 0 && x.len() >= cols {
        matvec_pool_dispatch(bytes, x, &mut out, blocks_per_row, MatvecKind::Q6KScalar(cols));
    } else {
        matvec_q6_k_scalar_range(bytes, x, &mut out, 0, rows, cols, blocks_per_row);
    }
    out
}

/// Whole blocks only (a row that ends inside a block takes the scalar path), and enough bytes and inputs.
fn q6_k_can_avx2(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        rows > 0
            && cols > 0
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && cols.is_multiple_of(Q6_K_BLOCK_SIZE)
            && x.len() >= cols
            && bytes.len() >= rows.saturating_mul(cols / Q6_K_BLOCK_SIZE).saturating_mul(210)
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = (bytes, x, rows, cols);
        false
    }
}

/// `matvec_q6_k_scalar_range` with 8 columns at a time; every block of every row must be whole.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matvec_q6_k_avx2_range(bytes: &[u8], x: &[f32], out: &mut [f32], start_row: usize, _end_row: usize, blocks_per_row: usize) {
    use std::arch::x86_64::*;
    let (low4, low2, thirty_two) = (_mm256_set1_epi32(0x0F), _mm256_set1_epi32(3), _mm256_set1_epi32(32));
    let row_stride = blocks_per_row * 210;
    for (local_idx, out_slot) in out.iter_mut().enumerate() {
        let row = start_row + local_idx;
        let row_ptr = bytes.as_ptr().add(row * row_stride);
        let mut acc = _mm256_setzero_ps();
        for b in 0..blocks_per_row {
            let blk = row_ptr.add(b * 210);
            let (ql, qh, scales) = (blk, blk.add(128), blk.add(192));
            let d = f16_to_f32(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
            let x_blk = x.as_ptr().add(b * Q6_K_BLOCK_SIZE);
            for half in 0..2usize {
                let (ql_h, qh_h, sc_h, x_h) = (ql.add(half * 64), qh.add(half * 32), scales.add(half * 8), x_blk.add(half * 128));
                for g in 0..4usize {
                    let l = g * 8;
                    let is = l / 16;
                    let load = |p: *const u8| _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i));
                    let (ql0, ql1, qh0) = (load(ql_h.add(l)), load(ql_h.add(l + 32)), load(qh_h.add(l)));
                    let q1 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(ql0, low4), _mm256_slli_epi32(_mm256_and_si256(qh0, low2), 4)), thirty_two);
                    let q2 = _mm256_sub_epi32(
                        _mm256_or_si256(_mm256_and_si256(ql1, low4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh0, 2), low2), 4)),
                        thirty_two,
                    );
                    let q3 = _mm256_sub_epi32(
                        _mm256_or_si256(_mm256_srli_epi32(ql0, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh0, 4), low2), 4)),
                        thirty_two,
                    );
                    let q4 = _mm256_sub_epi32(
                        _mm256_or_si256(_mm256_srli_epi32(ql1, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh0, 6), low2), 4)),
                        thirty_two,
                    );
                    for (k, q) in [q1, q2, q3, q4].into_iter().enumerate() {
                        let scale = d * (*sc_h.add(is + 2 * k) as i8 as f32);
                        let w = _mm256_mul_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(q));
                        acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_h.add(l + 32 * k)), acc);
                    }
                }
            }
        }
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        *out_slot = tmp.iter().sum();
    }
}

fn matvec_q6_k_scalar_range(
    bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    start_row: usize,
    _end_row: usize,
    cols: usize,
    blocks_per_row: usize,
) {
    for (local_idx, out_slot) in out.iter_mut().enumerate() {
        let row = start_row + local_idx;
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

                    if c_base + l < cols && c_base + l < x.len() {
                        sum += d * (scales[sc_base + is] as i8 as f32) * (q1 as f32) * x[c_base + l];
                    }
                    if c_base + l + 32 < cols && c_base + l + 32 < x.len() {
                        sum += d
                            * (scales[sc_base + is + 2] as i8 as f32)
                            * (q2 as f32)
                            * x[c_base + l + 32];
                    }
                    if c_base + l + 64 < cols && c_base + l + 64 < x.len() {
                        sum += d
                            * (scales[sc_base + is + 4] as i8 as f32)
                            * (q3 as f32)
                            * x[c_base + l + 64];
                    }
                    if c_base + l + 96 < cols && c_base + l + 96 < x.len() {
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
}


// ============================================================================
// GGML Q5_K (176 B / 256), GGML Q8_0 (34 B / 32), F16 & BF16 HELPERS
// ============================================================================

pub const Q5_K_BLOCK_BYTES: usize = 176;
pub const GGML_Q8_0_BLOCK_BYTES: usize = 34;

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Dequantize a GGML `block_q5_K` buffer (176 bytes per 256 weights) into row-major `f32`.
pub fn dequantize_q5_k_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let blocks_per_row = cols.div_ceil(QK_K);
    let mut values = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        let row_start = row * blocks_per_row * Q5_K_BLOCK_BYTES;
        for b in 0..blocks_per_row {
            let offset = row_start + b * Q5_K_BLOCK_BYTES;
            if offset + Q5_K_BLOCK_BYTES > bytes.len() {
                break;
            }
            let d = f16_to_f32(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]]));
            let mut packed_scales = [0u8; K_SCALE_SIZE];
            packed_scales.copy_from_slice(&bytes[offset + 4..offset + 16]);
            let (scales, mins) = unpack_q4k_scales(&packed_scales);
            let qh = &bytes[offset + 16..offset + 48];
            let qs = &bytes[offset + 48..offset + 176];
            let col_start = b * QK_K;

            let mut block_vals = [0.0f32; QK_K];
            for chunk in 0..4 {
                let is = chunk * 2;
                let d1 = d * (scales[is] as f32);
                let m1 = dmin * (mins[is] as f32);
                let d2 = d * (scales[is + 1] as f32);
                let m2 = dmin * (mins[is + 1] as f32);
                let u1 = 1u8 << (2 * chunk);
                let u2 = 2u8 << (2 * chunk);
                let ql = &qs[chunk * 32..(chunk + 1) * 32];
                let out_base = chunk * 64;

                for l in 0..32 {
                    let q_lo = (ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                    let q_hi = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                    block_vals[out_base + l] = d1 * (q_lo as f32) - m1;
                    block_vals[out_base + 32 + l] = d2 * (q_hi as f32) - m2;
                }
            }
            let valid = (cols.saturating_sub(col_start)).min(QK_K);
            values.extend_from_slice(&block_vals[..valid]);
        }
    }
    values
}

/// CPU `Q5_K` matrix-vector multiply matching exact GGML `block_q5_K`.
pub fn matvec_q5_k_cpu(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let blocks_per_row = cols.div_ceil(QK_K);
    let mut out = vec![0.0f32; rows];
    for (row, out_slot) in out.iter_mut().enumerate() {
        let row_start = row * blocks_per_row * Q5_K_BLOCK_BYTES;
        let mut sum = 0.0f32;
        for b in 0..blocks_per_row {
            let offset = row_start + b * Q5_K_BLOCK_BYTES;
            if offset + Q5_K_BLOCK_BYTES > bytes.len() {
                break;
            }
            let d = f16_to_f32(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]]));
            let mut packed_scales = [0u8; K_SCALE_SIZE];
            packed_scales.copy_from_slice(&bytes[offset + 4..offset + 16]);
            let (scales, mins) = unpack_q4k_scales(&packed_scales);
            let qh = &bytes[offset + 16..offset + 48];
            let qs = &bytes[offset + 48..offset + 176];
            let col_start = b * QK_K;

            for chunk in 0..4 {
                let is = chunk * 2;
                let d1 = d * (scales[is] as f32);
                let m1 = dmin * (mins[is] as f32);
                let d2 = d * (scales[is + 1] as f32);
                let m2 = dmin * (mins[is + 1] as f32);
                let u1 = 1u8 << (2 * chunk);
                let u2 = 2u8 << (2 * chunk);
                let ql = &qs[chunk * 32..(chunk + 1) * 32];
                let c_base = col_start + chunk * 64;

                for l in 0..32 {
                    if c_base + l < cols && c_base + l < x.len() {
                        let q_lo = (ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        sum += (d1 * (q_lo as f32) - m1) * x[c_base + l];
                    }
                    if c_base + 32 + l < cols && c_base + 32 + l < x.len() {
                        let q_hi = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        sum += (d2 * (q_hi as f32) - m2) * x[c_base + 32 + l];
                    }
                }
            }
        }
        *out_slot = sum;
    }
    out
}

/// Quantize row-major `f32` into GGML `block_q5_K` (176 bytes per 256 weights) for parity tests.
pub fn quantize_q5_k_slice(values: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let blocks_per_row = cols.div_ceil(QK_K);
    let mut bytes = Vec::with_capacity(rows * blocks_per_row * Q5_K_BLOCK_BYTES);

    for row in 0..rows {
        let row_start = row * cols;
        for b in 0..blocks_per_row {
            let col_start = b * QK_K;
            let mut sub_scales = [0.0f32; 8];
            let mut sub_mins = [0.0f32; 8];
            let mut max_scale = 0.0f32;
            let mut max_min = 0.0f32;

            for sb in 0..8 {
                let mut min_v = 0.0f32;
                let mut max_v = 0.0f32;
                for i in 0..32 {
                    let c = col_start + sb * 32 + i;
                    let v = if c < cols { values[row_start + c] } else { 0.0 };
                    if v < min_v {
                        min_v = v;
                    }
                    if v > max_v {
                        max_v = v;
                    }
                }
                let sc = (max_v - min_v) / 31.0;
                let mn = -min_v.min(0.0);
                sub_scales[sb] = sc;
                sub_mins[sb] = mn;
                if sc > max_scale {
                    max_scale = sc;
                }
                if mn > max_min {
                    max_min = mn;
                }
            }

            let d_u16 = f32_to_f16(max_scale / 63.0);
            let dmin_u16 = f32_to_f16(max_min / 63.0);
            let d = f16_to_f32(d_u16).max(1e-9);
            let dmin = f16_to_f32(dmin_u16).max(1e-9);

            let mut q_scales = [0u8; 8];
            let mut q_mins = [0u8; 8];
            for sb in 0..8 {
                q_scales[sb] = (sub_scales[sb] / d).round().clamp(0.0, 63.0) as u8;
                q_mins[sb] = (sub_mins[sb] / dmin).round().clamp(0.0, 63.0) as u8;
            }
            let packed_scales = pack_q4k_scales(&q_scales, &q_mins);

            let mut qh = [0u8; 32];
            let mut qs = [0u8; 128];

            for chunk in 0..4 {
                let is = chunk * 2;
                let eff_d1 = (d * q_scales[is] as f32).max(1e-9);
                let eff_m1 = dmin * q_mins[is] as f32;
                let eff_d2 = (d * q_scales[is + 1] as f32).max(1e-9);
                let eff_m2 = dmin * q_mins[is + 1] as f32;
                let u1 = 1u8 << (2 * chunk);
                let u2 = 2u8 << (2 * chunk);

                for l in 0..32 {
                    let c1 = col_start + chunk * 64 + l;
                    let v1 = if c1 < cols { values[row_start + c1] } else { 0.0 };
                    let q1 = ((v1 + eff_m1) / eff_d1).round().clamp(0.0, 31.0) as u8;

                    let c2 = col_start + chunk * 64 + 32 + l;
                    let v2 = if c2 < cols { values[row_start + c2] } else { 0.0 };
                    let q2 = ((v2 + eff_m2) / eff_d2).round().clamp(0.0, 31.0) as u8;

                    qs[chunk * 32 + l] = (q1 & 0x0F) | ((q2 & 0x0F) << 4);
                    if (q1 & 0x10) != 0 {
                        qh[l] |= u1;
                    }
                    if (q2 & 0x10) != 0 {
                        qh[l] |= u2;
                    }
                }
            }

            bytes.extend_from_slice(&d_u16.to_le_bytes());
            bytes.extend_from_slice(&dmin_u16.to_le_bytes());
            bytes.extend_from_slice(&packed_scales);
            bytes.extend_from_slice(&qh);
            bytes.extend_from_slice(&qs);
        }
    }
    bytes
}

/// Dequantize GGML `Q8_0` (34 bytes per 32 weights: `f16` scale + `32 x i8`) into row-major `f32`.
pub fn dequantize_ggml_q8_0_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let blocks_per_row = cols.div_ceil(Q8_BLOCK_SIZE);
    let mut values = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        let row_start = row * blocks_per_row * GGML_Q8_0_BLOCK_BYTES;
        for b in 0..blocks_per_row {
            let offset = row_start + b * GGML_Q8_0_BLOCK_BYTES;
            if offset + GGML_Q8_0_BLOCK_BYTES > bytes.len() {
                break;
            }
            let d = f16_to_f32(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]));
            let col_start = b * Q8_BLOCK_SIZE;
            let valid = (cols.saturating_sub(col_start)).min(Q8_BLOCK_SIZE);
            for i in 0..valid {
                let q = bytes[offset + 2 + i] as i8;
                values.push(d * (q as f32));
            }
        }
    }
    values
}

/// CPU GGML `Q8_0` matrix-vector multiply (34 bytes per 32 weights).
pub fn matvec_ggml_q8_0_cpu(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let blocks_per_row = cols.div_ceil(Q8_BLOCK_SIZE);
    let mut out = vec![0.0f32; rows];
    for (row, out_slot) in out.iter_mut().enumerate() {
        let row_start = row * blocks_per_row * GGML_Q8_0_BLOCK_BYTES;
        let mut sum = 0.0f32;
        for b in 0..blocks_per_row {
            let offset = row_start + b * GGML_Q8_0_BLOCK_BYTES;
            if offset + GGML_Q8_0_BLOCK_BYTES > bytes.len() {
                break;
            }
            let d = f16_to_f32(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]));
            let col_start = b * Q8_BLOCK_SIZE;
            let valid = (cols.saturating_sub(col_start)).min(Q8_BLOCK_SIZE).min(x.len().saturating_sub(col_start));
            for i in 0..valid {
                let q = bytes[offset + 2 + i] as i8;
                sum += d * (q as f32) * x[col_start + i];
            }
        }
        *out_slot = sum;
    }
    out
}

/// Dequantize IEEE `F16` little-endian slice into `f32`.
pub fn dequantize_f16_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let total = rows * cols;
    let mut out = Vec::with_capacity(total);
    for chunk in bytes.as_chunks::<2>().0.iter().take(total) {
        out.push(f16_to_f32(u16::from_le_bytes(*chunk)));
    }
    out
}

/// CPU `F16` matrix-vector multiply.
pub fn matvec_f16_cpu(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for (row, out_slot) in out.iter_mut().enumerate() {
        let row_byte_start = row * cols * 2;
        let mut sum = 0.0f32;
        if row_byte_start + cols * 2 <= bytes.len() {
            let row_bytes = &bytes[row_byte_start..row_byte_start + cols * 2];
            for (c, chunk) in row_bytes.as_chunks::<2>().0.iter().enumerate().take(x.len()) {
                sum += f16_to_f32(u16::from_le_bytes(*chunk)) * x[c];
            }
        }
        *out_slot = sum;
    }
    out
}

/// Dequantize `BF16` little-endian slice into `f32`.
pub fn dequantize_bf16_slice(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let total = rows * cols;
    let mut out = Vec::with_capacity(total);
    for chunk in bytes.as_chunks::<2>().0.iter().take(total) {
        out.push(bf16_to_f32(u16::from_le_bytes(*chunk)));
    }
    out
}

/// CPU `BF16` matrix-vector multiply.
pub fn matvec_bf16_cpu(bytes: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for (row, out_slot) in out.iter_mut().enumerate() {
        let row_byte_start = row * cols * 2;
        let mut sum = 0.0f32;
        if row_byte_start + cols * 2 <= bytes.len() {
            let row_bytes = &bytes[row_byte_start..row_byte_start + cols * 2];
            for (c, chunk) in row_bytes.as_chunks::<2>().0.iter().enumerate().take(x.len()) {
                sum += bf16_to_f32(u16::from_le_bytes(*chunk)) * x[c];
            }
        }
        *out_slot = sum;
    }
    out
}


#[cfg(test)]
mod tests {
    use super::*;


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

    #[test]
    fn test_q5_k_quantization_and_matvec_parity() {
        let rows = 4;
        let cols = 256;
        let mut values = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                values[i * cols + j] = ((i * 29 + j * 17) % 53) as f32 * 0.08 - 2.0;
            }
        }
        let bytes = quantize_q5_k_slice(&values, rows, cols);
        assert_eq!(bytes.len(), rows * Q5_K_BLOCK_BYTES);

        let dequant = dequantize_q5_k_slice(&bytes, rows, cols);
        assert_eq!(dequant.len(), values.len());
        let max_err = values
            .iter()
            .zip(&dequant)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.15, "Q5_K max dequant error too high: {max_err}");

        let x: Vec<f32> = (0..cols).map(|j| ((j % 11) as f32 - 5.0) * 0.1).collect();
        let y_matvec = matvec_q5_k_cpu(&bytes, &x, rows, cols);
        for r in 0..rows {
            let expected: f32 = dequant[r * cols..(r + 1) * cols]
                .iter()
                .zip(&x)
                .map(|(w, xv)| w * xv)
                .sum();
            assert!(
                (y_matvec[r] - expected).abs() < 1e-4,
                "Q5_K matvec mismatch at row {r}: {} vs {expected}",
                y_matvec[r]
            );
        }
    }

    #[test]
    fn test_ggml_q8_0_and_f16_bf16_parity() {
        // GGML Q8_0 (34 bytes / 32 weights)
        let rows = 2;
        let cols = 64;
        let mut q8_bytes = Vec::with_capacity(rows * 2 * GGML_Q8_0_BLOCK_BYTES);
        for b in 0..(rows * 2) {
            let d = f32_to_f16(0.25 + (b as f32) * 0.05);
            q8_bytes.extend_from_slice(&d.to_le_bytes());
            for i in 0..32 {
                q8_bytes.push(((i as i8) - 16) as u8);
            }
        }
        let deq = dequantize_ggml_q8_0_slice(&q8_bytes, rows, cols);
        assert_eq!(deq.len(), rows * cols);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.02 - 0.5).collect();
        let mv = matvec_ggml_q8_0_cpu(&q8_bytes, &x, rows, cols);
        for r in 0..rows {
            let expected: f32 = deq[r * cols..(r + 1) * cols]
                .iter()
                .zip(&x)
                .map(|(w, xv)| w * xv)
                .sum();
            assert!((mv[r] - expected).abs() < 1e-4);
        }

        // F16 & BF16
        let vals: Vec<f32> = (0..rows * cols).map(|i| (i as f32) * 0.1 - 3.0).collect();
        let f16_bytes: Vec<u8> = vals.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
        let bf16_bytes: Vec<u8> = vals
            .iter()
            .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let f16_deq = dequantize_f16_slice(&f16_bytes, rows, cols);
        let bf16_deq = dequantize_bf16_slice(&bf16_bytes, rows, cols);
        let f16_mv = matvec_f16_cpu(&f16_bytes, &x, rows, cols);
        let bf16_mv = matvec_bf16_cpu(&bf16_bytes, &x, rows, cols);
        for r in 0..rows {
            let exp_f16: f32 = f16_deq[r * cols..(r + 1) * cols].iter().zip(&x).map(|(w, xv)| w * xv).sum();
            let exp_bf16: f32 = bf16_deq[r * cols..(r + 1) * cols].iter().zip(&x).map(|(w, xv)| w * xv).sum();
            assert!((f16_mv[r] - exp_f16).abs() < 1e-4);
            assert!((bf16_mv[r] - exp_bf16).abs() < 1e-4);
        }
    }

    #[test]
    fn test_q6_k_avx2_matches_scalar_on_random_rows_including_the_first_and_last() {
        let (rows, cols) = (70usize, 512usize);
        let bpr = cols / Q6_K_BLOCK_SIZE;
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let mut bytes: Vec<u8> = (0..rows * bpr * 210).map(|_| next() as u8).collect();
        // A normal scale for every block, so no value is NaN or infinite.
        for blk in 0..rows * bpr {
            let d = 0x2400u16 + (next() % 0x400) as u16;
            bytes[blk * 210 + 208..blk * 210 + 210].copy_from_slice(&d.to_le_bytes());
        }
        let x: Vec<f32> = (0..cols).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let mut scalar = vec![0.0f32; rows];
        matvec_q6_k_scalar_range(&bytes, &x, &mut scalar, 0, rows, cols, bpr);
        let fast = matvec_q6_k_cpu(&bytes, &x, rows, cols);
        let mut direct = vec![0.0f32; rows];
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { matvec_q6_k_avx2_range(&bytes, &x, &mut direct, 0, rows, bpr) };
        } else {
            direct.clone_from(&scalar);
        }
        for r in 0..rows {
            for got in [fast[r], direct[r]] {
                let rel = (got - scalar[r]).abs() / scalar[r].abs().max(1e-3);
                assert!(rel <= 1e-4, "row {r}: {got} against {}", scalar[r]);
            }
        }
        // A row that ends inside a block, or too few bytes, never takes the fast path.
        assert!(!q6_k_can_avx2(&bytes, &x, rows, cols - 1) && !q6_k_can_avx2(&bytes[..100], &x, rows, cols));
    }
}
