//! Standalone CUDA compute/transfer runtime for TEFQ sparse MoE and dense GGUF inference.
//!
//! Caches compiled PTX kernel handles from `kernels.ptx`, supports `CudaView<u8>` sub-slices
//! inside single contiguous `pack_gpu: CudaSlice<u8>` allocations, and provides async D2H
//! staging on the dedicated transfer stream without stalling the compute stream.

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, DevicePtr, DevicePtrMut,
    LaunchConfig, PinnedHostSlice, PushKernelArg,
};
use crate::tefq_store::WeightDtype;
use cudarc::nvrtc::Ptx;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const ASYNC_D2H_BOUNCE_BYTES: usize = 4 * 1024 * 1024; // 4 MiB bounded pinned bounce buffer
/// Slot 0 is for blocking uploads; async uploads use the others, so neither overwrites bytes still being sent.
const H2D_BOUNCE_SLOTS: usize = 9;
/// Warps that share the cached tokens of one attention head (a block holds at most 32).
const ATTENTION_WARPS: u32 = 32;

/// Extra threads that copy one expert; more only wait for each other.
const COPY_HELPERS: usize = 3;

/// Copies big blocks with several threads: one alone is much slower than the card's own link.
struct Copier(Vec<std::sync::mpsc::Sender<CopyPart>>);

struct CopyPart {
    src: *const u8,
    dst: *mut u8,
    len: usize,
    left: Arc<AtomicUsize>,
}

// SAFETY: `Copier::copy` keeps both borrows alive until every part is done, and parts never overlap.
unsafe impl Send for CopyPart {}

impl CopyPart {
    fn run(self) {
        // SAFETY: see `Send`; the ranges come from slices of at least this length.
        unsafe { std::ptr::copy_nonoverlapping(self.src, self.dst, self.len) };
        self.left.fetch_sub(1, Ordering::Release);
    }
}

impl Copier {
    fn new() -> Self {
        Self(
            (0..COPY_HELPERS)
                .map(|_| {
                    let (tx, rx) = std::sync::mpsc::channel::<CopyPart>();
                    // It ends when the sender is dropped. If it can't start, `copy` does its part.
                    drop(std::thread::Builder::new().name("copy".into()).spawn(move || rx.into_iter().for_each(CopyPart::run)));
                    tx
                })
                .collect(),
        )
    }

    fn copy(&self, src: &[u8], dst: &mut [u8]) {
        assert_eq!(src.len(), dst.len());
        // Waking the helpers costs more than copying a small block.
        if src.len() < 512 * 1024 {
            return dst.copy_from_slice(src);
        }
        let size = src.len().div_ceil(self.0.len() + 1);
        let left = Arc::new(AtomicUsize::new(src.len().div_ceil(size)));
        let mut parts = src.chunks(size).zip(dst.chunks_mut(size)).map(|(s, d)| CopyPart { src: s.as_ptr(), dst: d.as_mut_ptr(), len: s.len(), left: left.clone() });
        let own = parts.next();
        for (part, helper) in parts.zip(&self.0) {
            if let Err(e) = helper.send(part) {
                e.0.run();
            }
        }
        own.into_iter().for_each(CopyPart::run);
        while left.load(Ordering::Acquire) > 0 {
            std::hint::spin_loop();
        }
    }
}

/// Arguments for fused SwiGLU expert evaluation (`gate=W1`, `up=W3`, `down=W2`).
pub struct FusedSwigluArgs<'a> {
    pub w1_weights: CudaView<'a, u8>,
    pub w3_weights: CudaView<'a, u8>,
    pub w2_weights: CudaView<'a, u8>,
    pub input: &'a CudaSlice<f32>,
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub w2_is_q6k: bool,
}

/// Cached PTX runtime with independent `compute` and `transfer` CUDA streams.
pub struct TefqGpuRuntime {
    context: Arc<CudaContext>,
    compute: Arc<CudaStream>,
    transfer: Arc<CudaStream>,
    h2d_bounce: Mutex<Vec<PinnedHostSlice<u8>>>,
    copier: Copier,
    fn_matvec_f32: CudaFunction,
    fn_matvec_q4k_warp: CudaFunction,
    fn_matvec_q4k_warp_axpy: CudaFunction,
    fn_matvec_q5k_warp: CudaFunction,
    fn_matvec_q6k_warp: CudaFunction,
    fn_matvec_q6k_warp_axpy: CudaFunction,
    fn_matvec_q8_0_ggml_warp: CudaFunction,
    fn_fused_swiglu_olmoe_p1_warp: CudaFunction,
    fn_axpy_f32_inplace: CudaFunction,
    fn_rms_norm_f32_warp: CudaFunction,
    fn_rope_neox_f32: CudaFunction,
    fn_attn_decode_gqa_f16: CudaFunction,
    fn_silu_mul_f32_inplace: CudaFunction,
    fn_copy_f32_at_row: CudaFunction,
    fn_fused_swiglu_q4k_batch: CudaFunction,
    fn_matvec_q4k_axpy_batch: CudaFunction,
    fn_matvec_q6k_axpy_batch: CudaFunction,
    fn_kv_append_f16: CudaFunction,
    /// Tests only: allocations left before one fails as if the card were full.
    #[cfg(test)]
    fail_alloc: std::sync::atomic::AtomicUsize,
}

impl TefqGpuRuntime {
    pub fn new() -> Result<Self, String> {
        let context = CudaContext::new(0).map_err(|e| e.to_string())?;
        let compute = context.new_stream().map_err(|e| e.to_string())?;
        let transfer = context.new_stream().map_err(|e| e.to_string())?;
        let mut h2d_slots = Vec::with_capacity(H2D_BOUNCE_SLOTS);
        for _ in 0..H2D_BOUNCE_SLOTS {
            // SAFETY: plain bytes, always written by the CPU before the card reads them.
            let slot = unsafe {
                context
                    .alloc_pinned::<u8>(ASYNC_D2H_BOUNCE_BYTES)
                    .map_err(|e| e.to_string())?
            };
            h2d_slots.push(slot);
        }
        let h2d_bounce = Mutex::new(h2d_slots);
        let module = context
            .load_module(Ptx::from_src(include_str!("kernels.ptx")))
            .map_err(|e| e.to_string())?;

        let load = |name: &str| -> Result<CudaFunction, String> {
            module.load_function(name).map_err(|e| e.to_string())
        };

        Ok(Self {
            context,
            compute,
            transfer,
            h2d_bounce,
            copier: Copier::new(),
            fn_matvec_f32: load("matvec_f32_warp")?,
            fn_matvec_q4k_warp: load("matvec_q4_k_ggml_warp")?,
            fn_matvec_q4k_warp_axpy: load("matvec_q4_k_ggml_warp_axpy")?,
            fn_matvec_q5k_warp: load("matvec_q5_k_ggml_warp")?,
            fn_matvec_q6k_warp: load("matvec_q6_k_ggml_warp")?,
            fn_matvec_q6k_warp_axpy: load("matvec_q6_k_ggml_warp_axpy")?,
            fn_matvec_q8_0_ggml_warp: load("matvec_q8_0_ggml_warp")?,
            fn_fused_swiglu_olmoe_p1_warp: load("fused_swiglu_olmoe_p1_q4k_warp")?,
            fn_axpy_f32_inplace: load("axpy_f32_inplace")?,
            fn_rms_norm_f32_warp: load("rms_norm_f32_warp")?,
            fn_rope_neox_f32: load("rope_neox_f32")?,
            fn_attn_decode_gqa_f16: load("attn_decode_gqa_f16")?,
            fn_silu_mul_f32_inplace: load("silu_mul_f32_inplace")?,
            fn_copy_f32_at_row: load("copy_f32_at_row")?,
            fn_fused_swiglu_q4k_batch: load("fused_swiglu_q4k_batch")?,
            fn_matvec_q4k_axpy_batch: load("matvec_q4_k_axpy_batch")?,
            fn_matvec_q6k_axpy_batch: load("matvec_q6_k_axpy_batch")?,
            fn_kv_append_f16: load("kv_append_f16")?,
            #[cfg(test)]
            fail_alloc: std::sync::atomic::AtomicUsize::new(usize::MAX),
        })
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    #[cfg(test)]
    pub(crate) fn fail_alloc_after(&self, n: usize) {
        self.fail_alloc.store(n, std::sync::atomic::Ordering::SeqCst);
    }

    pub fn compute_stream(&self) -> &Arc<CudaStream> {
        &self.compute
    }

    pub fn transfer_stream(&self) -> &Arc<CudaStream> {
        &self.transfer
    }

    /// Single contiguous H2D upload on the `transfer` stream.
    pub fn upload_u8(&self, data: &[u8]) -> Result<CudaSlice<u8>, String> {
        #[cfg(test)]
        self.fail_if_asked()?;
        // SAFETY: the uninitialised buffer is filled by `upload_u8_into` before anyone reads it.
        let mut dst = unsafe { self.transfer.alloc::<u8>(data.len()) }.map_err(|e| e.to_string())?;
        self.upload_u8_into(data, &mut dst)?;
        Ok(dst)
    }

    /// Reuses an existing `CudaSlice<u8>` via the pinned H2D bounce buffer on `transfer`.
    pub fn upload_u8_into(&self, data: &[u8], dst: &mut CudaSlice<u8>) -> Result<(), String> {
        let total = data.len();
        if total == 0 {
            return Ok(());
        }
        if dst.len() < total {
            return Err(format!(
                "upload_u8_into destination len {} < source len {}",
                dst.len(),
                total
            ));
        }
        let mut bounce = self
            .h2d_bounce
            .lock()
            .map_err(|_| "h2d_bounce mutex poisoned".to_string())?;
        let slot = bounce
            .first_mut()
            .ok_or_else(|| "h2d_bounce has zero slots".to_string())?;
        let mut offset = 0usize;
        while offset < total {
            let chunk = (total - offset).min(ASYNC_D2H_BOUNCE_BYTES);
            {
                let bounce_slice = slot.as_mut_slice().map_err(|e| e.to_string())?;
                self.copier.copy(&data[offset..offset + chunk], &mut bounce_slice[..chunk]);
            }
            let bounce_ro = slot.as_slice().map_err(|e| e.to_string())?;
            let mut dst_view = dst.slice_mut(offset..offset + chunk);
            self.transfer
                .memcpy_htod(&bounce_ro[..chunk], &mut dst_view)
                .map_err(|e| e.to_string())?;
            self.transfer.synchronize().map_err(|e| e.to_string())?;
            offset += chunk;
        }
        Ok(())
    }

    /// Queues an asynchronous H2D upload into `dst` using pinned `slot_idx` on `transfer`
    /// without synchronizing. Caller must call `synchronize_transfer()` before reading `dst`.
    pub fn upload_u8_into_slot_async(
        &self,
        data: &[u8],
        dst: &mut CudaSlice<u8>,
        slot_idx: usize,
    ) -> Result<(), String> {
        let total = data.len();
        if total == 0 {
            return Ok(());
        }
        if dst.len() < total {
            return Err(format!(
                "upload_u8_into_slot_async destination len {} < source len {}",
                dst.len(),
                total
            ));
        }
        if total > ASYNC_D2H_BOUNCE_BYTES || slot_idx + 1 >= H2D_BOUNCE_SLOTS {
            return self.upload_u8_into(data, dst);
        }
        let mut bounce = self
            .h2d_bounce
            .lock()
            .map_err(|_| "h2d_bounce mutex poisoned".to_string())?;
        let slot = &mut bounce[slot_idx + 1];
        {
            let bounce_slice = slot.as_mut_slice().map_err(|e| e.to_string())?;
            self.copier.copy(data, &mut bounce_slice[..total]);
        }
        let bounce_ro = slot.as_slice().map_err(|e| e.to_string())?;
        let mut dst_view = dst.slice_mut(0..total);
        self.transfer
            .memcpy_htod(&bounce_ro[..total], &mut dst_view)
            .map_err(|e| e.to_string())
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<CudaSlice<f32>, String> {
        self.compute.clone_htod(data).map_err(|e| e.to_string())
    }

    pub fn upload_f32_into(&self, data: &[f32], dst: &mut CudaSlice<f32>) -> Result<(), String> {
        self.compute
            .memcpy_htod(data, dst)
            .map_err(|e| e.to_string())
    }

    #[cfg(test)]
    fn fail_if_asked(&self) -> Result<(), String> {
        use std::sync::atomic::Ordering::SeqCst;
        let n = self.fail_alloc.load(SeqCst);
        if n != usize::MAX {
            self.fail_alloc.store(n.wrapping_sub(1), SeqCst); // 0 wraps to "never again"
        }
        if n == 0 {
            return Err(cudarc::driver::DriverError(cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY).to_string());
        }
        Ok(())
    }

    pub fn alloc_f32(&self, len: usize) -> Result<CudaSlice<f32>, String> {
        #[cfg(test)]
        self.fail_if_asked()?;
        self.compute.alloc_zeros::<f32>(len).map_err(|e| e.to_string())
    }

    pub fn alloc_u16(&self, len: usize) -> Result<CudaSlice<u16>, String> {
        #[cfg(test)]
        self.fail_if_asked()?;
        self.compute.alloc_zeros::<u16>(len).map_err(|e| e.to_string())
    }

    pub fn alloc_u8(&self, len: usize) -> Result<CudaSlice<u8>, String> {
        // SAFETY: plain bytes; callers upload into the buffer before any kernel reads it.
        unsafe { self.transfer.alloc::<u8>(len.max(1)) }.map_err(|e| e.to_string())
    }

    pub fn download_f32(&self, buf: &CudaSlice<f32>) -> Result<Vec<f32>, String> {
        self.compute.clone_dtoh(buf).map_err(|e| e.to_string())
    }

    pub fn download_f32_into(&self, src: &CudaSlice<f32>, dst: &mut [f32]) -> Result<(), String> {
        self.compute
            .memcpy_dtoh(src, dst)
            .map_err(|e| e.to_string())
    }

    /// Copies `src` out on the `transfer` stream, after the kernels that still use it.
    pub(crate) fn download_u8_len_async_into_vec(
        &self,
        src: &mut CudaSlice<u8>,
        len: usize,
        dst: &mut Vec<u8>,
    ) -> Result<(), String> {
        if len > src.len() {
            return Err(format!(
                "download_u8_len_async_into_vec len {} > src len {}",
                len,
                src.len()
            ));
        }
        dst.resize(len, 0);
        if len == 0 {
            return Ok(());
        }
        // A buffer remembers only its last read. This copy would replace a kernel's read that is still
        // queued, and the next upload into `src` would not wait for it. Asking for write access waits.
        drop(src.device_ptr_mut(&self.transfer));
        let view = src.slice(0..len);
        self.transfer
            .memcpy_dtoh(&view, dst.as_mut_slice())
            .map_err(|e| e.to_string())?;
        self.transfer.synchronize().map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn synchronize_transfer(&self) -> Result<(), String> {
        self.transfer.synchronize().map_err(|e| e.to_string())
    }

    pub fn synchronize_compute(&self) -> Result<(), String> {
        self.compute.synchronize().map_err(|e| e.to_string())
    }

    pub fn zero_f32(&self, buf: &mut CudaSlice<f32>) -> Result<(), String> {
        self.compute.memset_zeros(buf).map_err(|e| e.to_string())
    }

    pub fn axpy_f32_inplace(
        &self,
        accum: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        alpha: f32,
        len: usize,
    ) -> Result<(), String> {
        let len_u32 = len as u32;
        let config = LaunchConfig::for_num_elems(len_u32);
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; sizes are not checked here, the engine must pass buffers that hold them.
        unsafe {
            self.compute
                .launch_builder(&self.fn_axpy_f32_inplace)
                .arg(accum)
                .arg(x)
                .arg(&alpha)
                .arg(&len_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// `batch` input vectors lie back to back, and so do their outputs.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_f32_into(
        &self,
        weights: &CudaSlice<f32>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<(), String> {
        let rows_u32 = rows as u32;
        let cols_u32 = cols as u32;
        let config = LaunchConfig {
            grid_dim: (rows_u32.div_ceil(8).max(1), batch as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; sizes are not checked here, the engine must pass buffers that hold them.
        unsafe {
            self.compute
                .launch_builder(&self.fn_matvec_f32)
                .arg(out)
                .arg(weights)
                .arg(input)
                .arg(&rows_u32)
                .arg(&cols_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn matvec_q4_k_into(
        &self,
        weights: CudaView<'_, u8>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        self.launch_warp_matvec(&self.fn_matvec_q4k_warp, weights, input, out, rows, cols, 1)
    }

    pub fn matvec_q5_k_into(
        &self,
        weights: CudaView<'_, u8>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        self.launch_warp_matvec(&self.fn_matvec_q5k_warp, weights, input, out, rows, cols, 1)
    }

    pub fn matvec_q6_k_into(
        &self,
        weights: CudaView<'_, u8>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        self.launch_warp_matvec(&self.fn_matvec_q6k_warp, weights, input, out, rows, cols, 1)
    }

    pub fn matvec_q8_0_ggml_into(
        &self,
        weights: CudaView<'_, u8>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        self.launch_warp_matvec(
            &self.fn_matvec_q8_0_ggml_warp,
            weights,
            input,
            out,
            rows,
            cols,
            1,
        )
    }

    /// `batch` matrix-vector products at once: inputs lie back to back, and so do the outputs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matvec_packed_batch(
        &self,
        dtype: WeightDtype,
        weights: CudaView<'_, u8>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<(), String> {
        let func = match dtype {
            WeightDtype::Q4K => &self.fn_matvec_q4k_warp,
            WeightDtype::Q5K => &self.fn_matvec_q5k_warp,
            WeightDtype::Q6K => &self.fn_matvec_q6k_warp,
            WeightDtype::Q8_0 => &self.fn_matvec_q8_0_ggml_warp,
            other => return Err(format!("Unsupported packed GPU expert dtype {other:?}")),
        };
        self.launch_warp_matvec(func, weights, input, out, rows, cols, batch)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_warp_matvec(
        &self,
        func: &CudaFunction,
        weights: CudaView<'_, u8>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<(), String> {
        let rows_u32 = rows as u32;
        let cols_u32 = cols as u32;
        let config = LaunchConfig {
            grid_dim: (rows_u32.div_ceil(8).max(1), batch as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; sizes are not checked here, the engine must pass buffers that hold them.
        unsafe {
            self.compute
                .launch_builder(func)
                .arg(out)
                .arg(&weights)
                .arg(input)
                .arg(&rows_u32)
                .arg(&cols_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn fused_swiglu_into(
        &self,
        args: FusedSwigluArgs<'_>,
        out: &mut CudaSlice<f32>,
        inter_buf: &mut CudaSlice<f32>,
    ) -> Result<(), String> {
        let hidden_u32 = args.hidden_dim as u32;
        let inter_u32 = args.inter_dim as u32;
        let config = LaunchConfig {
            grid_dim: (inter_u32.div_ceil(8).max(1), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; sizes are not checked here, the engine must pass buffers that hold them.
        unsafe {
            self.compute
                .launch_builder(&self.fn_fused_swiglu_olmoe_p1_warp)
                .arg(&mut *inter_buf)
                .arg(&args.w1_weights)
                .arg(&args.w3_weights)
                .arg(args.input)
                .arg(&hidden_u32)
                .arg(&inter_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;

        if args.w2_is_q6k {
            self.matvec_q6_k_into(args.w2_weights, inter_buf, out, args.hidden_dim, args.inter_dim)
        } else {
            self.matvec_q4_k_into(args.w2_weights, inter_buf, out, args.hidden_dim, args.inter_dim)
        }
    }

    /// Fused SwiGLU expert evaluation accumulating `accum += alpha * expert_out` directly.
    pub fn fused_swiglu_into_accum(
        &self,
        args: FusedSwigluArgs<'_>,
        accum: &mut CudaSlice<f32>,
        inter_buf: &mut CudaSlice<f32>,
        alpha: f32,
    ) -> Result<(), String> {
        let hidden_u32 = args.hidden_dim as u32;
        let inter_u32 = args.inter_dim as u32;
        let config = LaunchConfig {
            grid_dim: (inter_u32.div_ceil(8).max(1), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; sizes are not checked here, the engine must pass buffers that hold them.
        unsafe {
            self.compute
                .launch_builder(&self.fn_fused_swiglu_olmoe_p1_warp)
                .arg(&mut *inter_buf)
                .arg(&args.w1_weights)
                .arg(&args.w3_weights)
                .arg(args.input)
                .arg(&hidden_u32)
                .arg(&inter_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;

        let func = if args.w2_is_q6k {
            &self.fn_matvec_q6k_warp_axpy
        } else {
            &self.fn_matvec_q4k_warp_axpy
        };
        let rows_u32 = args.hidden_dim as u32;
        let cols_u32 = args.inter_dim as u32;
        let down_cfg = LaunchConfig {
            grid_dim: (rows_u32.div_ceil(8).max(1), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; sizes are not checked here, the engine must pass buffers that hold them.
        unsafe {
            self.compute
                .launch_builder(func)
                .arg(accum)
                .arg(&args.w2_weights)
                .arg(&*inter_buf)
                .arg(&rows_u32)
                .arg(&cols_u32)
                .arg(&alpha)
                .launch(down_cfg)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn rms_norm_f32_into(
        &self,
        out: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        num_vecs: usize,
        vec_dim: usize,
        eps: f32,
    ) -> Result<(), String> {
        let num_vecs_u32 = num_vecs as u32;
        let vec_dim_u32 = vec_dim as u32;
        let config = LaunchConfig {
            grid_dim: (num_vecs_u32.div_ceil(8).max(1), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; sizes are not checked here, the engine must pass buffers that hold them.
        unsafe {
            self.compute
                .launch_builder(&self.fn_rms_norm_f32_warp)
                .arg(out)
                .arg(x)
                .arg(weight)
                .arg(&num_vecs_u32)
                .arg(&vec_dim_u32)
                .arg(&eps)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// In-place RMSNorm (`out_ptr == x_ptr`), safe because `rms_norm_f32_warp` completes
    /// the sum-of-squares reduction before writing normalized elements.
    pub fn rms_norm_f32_inplace(
        &self,
        x: &mut CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        num_vecs: usize,
        vec_dim: usize,
        eps: f32,
    ) -> Result<(), String> {
        let num_vecs_u32 = num_vecs as u32;
        let vec_dim_u32 = vec_dim as u32;
        let (x_ptr, _guard_x) = x.device_ptr(&self.compute);
        let config = LaunchConfig {
            grid_dim: (num_vecs_u32.div_ceil(8).max(1), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: reading and writing the same buffer is fine here: the kernel finishes the sum before it writes. Argument order and types match the kernel in `kernels.ptx`; sizes are not checked here, the engine must pass buffers that hold them.
        unsafe {
            self.compute
                .launch_builder(&self.fn_rms_norm_f32_warp)
                .arg(&x_ptr)
                .arg(&x_ptr)
                .arg(weight)
                .arg(&num_vecs_u32)
                .arg(&vec_dim_u32)
                .arg(&eps)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn rope_neox_f32_inplace(
        &self,
        vec: &mut CudaSlice<f32>,
        num_heads: usize,
        head_dim: usize,
        pos: usize,
        rope_theta: f32,
    ) -> Result<(), String> {
        self.rope_neox_f32_batch(vec, num_heads, head_dim, pos, None, rope_theta, 1)
    }

    /// Rotates `batch` tokens lying back to back, at positions `pos`, `pos + 1`, ..., or at those in
    /// `table` (`[batch][head_dim / 2]`).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_neox_f32_batch(
        &self,
        vec: &mut CudaSlice<f32>,
        num_heads: usize,
        head_dim: usize,
        pos: usize,
        table: Option<&CudaSlice<u32>>,
        rope_theta: f32,
        batch: usize,
    ) -> Result<(), String> {
        if table.is_some_and(|t| t.len() < batch * (head_dim / 2)) {
            return Err(format!("position table is too short for {batch} tokens"));
        }
        let num_heads_u32 = num_heads as u32;
        let head_dim_u32 = head_dim as u32;
        let pos_u32 = pos as u32;
        let total_pairs = (num_heads * (head_dim / 2)) as u32;
        let mut config = LaunchConfig::for_num_elems(total_pairs.max(1));
        config.grid_dim.1 = batch as u32;
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; sizes are not checked here, the engine must pass buffers that hold them.
        unsafe {
            let mut launch = self.compute.launch_builder(&self.fn_rope_neox_f32);
            launch.arg(vec).arg(&num_heads_u32).arg(&head_dim_u32).arg(&pos_u32).arg(&rope_theta);
            match table {
                Some(t) => launch.arg(t),
                None => launch.arg(&0u64),
            };
            launch.launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode_gqa_f16_into(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k_cache: &CudaSlice<u16>,
        v_cache: &CudaSlice<u16>,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        stride_tokens: usize,
        scale: f32,
    ) -> Result<(), String> {
        self.attn_gqa_f16_batch(
            out, q, k_cache, v_cache, num_heads, num_kv_heads, head_dim, seq_len, stride_tokens, scale, 1,
        )
    }

    /// Attention for `batch` tokens in a row against an F16 KV cache. The first one sees `seq_len`
    /// cached tokens, each later one a token more, so no token sees those after it.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_gqa_f16_batch(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k_cache: &CudaSlice<u16>,
        v_cache: &CudaSlice<u16>,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        stride_tokens: usize,
        scale: f32,
        batch: usize,
    ) -> Result<(), String> {
        let num_heads_u32 = num_heads as u32;
        let num_kv_heads_u32 = num_kv_heads as u32;
        let head_dim_u32 = head_dim as u32;
        let seq_len_u32 = seq_len as u32;
        let stride_tokens_u32 = stride_tokens as u32;
        // Each warp keeps a row, a max and a sum in the block's shared memory (48 KiB on every card).
        let per_warp = head_dim_u32 * 4 + 8;
        let warps = (48 * 1024 / per_warp).clamp(1, ATTENTION_WARPS);
        let config = LaunchConfig {
            grid_dim: (num_heads_u32.max(1), batch as u32, 1),
            block_dim: (32 * warps, 1, 1),
            shared_mem_bytes: warps * per_warp,
        };
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; sizes are not checked here, the engine must pass buffers that hold them.
        unsafe {
            self.compute
                .launch_builder(&self.fn_attn_decode_gqa_f16)
                .arg(out)
                .arg(q)
                .arg(k_cache)
                .arg(v_cache)
                .arg(&num_heads_u32)
                .arg(&num_kv_heads_u32)
                .arg(&head_dim_u32)
                .arg(&seq_len_u32)
                .arg(&stride_tokens_u32)
                .arg(&scale)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Writes `batch` tokens' F32 keys or values (`[token][head][dim]`) into the F16 cache
    /// (`[head][stride_tokens][dim]`) from token `start` on.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_f16(
        &self,
        cache: &mut CudaSlice<u16>,
        src: &CudaSlice<f32>,
        num_kv_heads: usize,
        head_dim: usize,
        stride_tokens: usize,
        start: usize,
        batch: usize,
    ) -> Result<(), String> {
        let per_token = num_kv_heads * head_dim;
        if start + batch > stride_tokens || cache.len() < per_token * stride_tokens || src.len() < per_token * batch {
            return Err(format!("kv_append: {batch} tokens at {start} do not fit a cache of {stride_tokens}"));
        }
        let (heads, dim, stride, start) = (num_kv_heads as u32, head_dim as u32, stride_tokens as u32, start as u32);
        let mut config = LaunchConfig::for_num_elems(per_token as u32);
        config.grid_dim.1 = batch as u32;
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; the sizes were checked above.
        unsafe {
            self.compute
                .launch_builder(&self.fn_kv_append_f16)
                .arg(cache)
                .arg(src)
                .arg(&heads)
                .arg(&dim)
                .arg(&stride)
                .arg(&start)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// One expert for many tokens: `accum[id] += alpha * expert(xs[id])` for each `(id, alpha)`.
    /// `args.input` is the table `xs`; `inter` holds one row per id. Ids must not repeat.
    pub(crate) fn fused_swiglu_batch_accum(
        &self,
        args: FusedSwigluArgs<'_>,
        ids: CudaView<'_, u32>,
        alphas: CudaView<'_, f32>,
        accum: &mut CudaSlice<f32>,
        inter: &mut CudaSlice<f32>,
    ) -> Result<(), String> {
        let n = ids.len();
        if n == 0 || alphas.len() != n || inter.len() < n * args.inter_dim || accum.len() != args.input.len() {
            return Err(format!("expert batch of {n} does not fit its buffers"));
        }
        let (hidden, inter_dim) = (args.hidden_dim as u32, args.inter_dim as u32);
        let config = |rows: u32| LaunchConfig {
            grid_dim: (rows.div_ceil(8).max(1), n as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; the sizes were checked above.
        unsafe {
            self.compute
                .launch_builder(&self.fn_fused_swiglu_q4k_batch)
                .arg(&mut *inter)
                .arg(&args.w1_weights)
                .arg(&args.w3_weights)
                .arg(args.input)
                .arg(&ids)
                .arg(&hidden)
                .arg(&inter_dim)
                .launch(config(inter_dim))
        }
        .map_err(|e| e.to_string())?;
        let down = if args.w2_is_q6k { &self.fn_matvec_q6k_axpy_batch } else { &self.fn_matvec_q4k_axpy_batch };
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; the sizes were checked above.
        unsafe {
            self.compute
                .launch_builder(down)
                .arg(accum)
                .arg(&args.w2_weights)
                .arg(&*inter)
                .arg(&hidden)
                .arg(&inter_dim)
                .arg(&ids)
                .arg(&alphas)
                .launch(config(hidden))
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn silu_mul_f32_inplace(
        &self,
        gate: &mut CudaSlice<f32>,
        up: &CudaSlice<f32>,
        len: usize,
    ) -> Result<(), String> {
        let len_u32 = len as u32;
        let config = LaunchConfig::for_num_elems(len_u32.max(1));
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; sizes are not checked here, the engine must pass buffers that hold them.
        unsafe {
            self.compute
                .launch_builder(&self.fn_silu_mul_f32_inplace)
                .arg(gate)
                .arg(up)
                .arg(&len_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn copy_f32_row_at(
        &self,
        dst_table: &mut CudaSlice<f32>,
        row_idx: usize,
        src_vec: &CudaSlice<f32>,
        row_elems: usize,
    ) -> Result<(), String> {
        let row_idx_u32 = row_idx as u32;
        let row_elems_u32 = row_elems as u32;
        let config = LaunchConfig::for_num_elems(row_elems_u32.max(1));
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; sizes are not checked here, the engine must pass buffers that hold them.
        unsafe {
            self.compute
                .launch_builder(&self.fn_copy_f32_at_row)
                .arg(dst_table)
                .arg(&row_idx_u32)
                .arg(src_vec)
                .arg(&row_elems_u32)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Keeps `stream` busy for a good while, so a missing wait shows up as wrong numbers.
    fn keep_busy(rt: &TefqGpuRuntime, a: &mut CudaSlice<f32>, b: &CudaSlice<f32>) {
        for _ in 0..150 {
            rt.axpy_f32_inplace(a, b, 0.0, b.len()).unwrap();
        }
    }

    /// Row 0 of a Q8_0 matrix whose 32 weights are all `w`, at scale 1 (0x3C00 as f16).
    fn q8_row(w: i8) -> Vec<u8> {
        let mut row = vec![0x00, 0x3C];
        row.extend([w as u8; 32]);
        row
    }

    #[test]
    fn test_a_copy_in_parts_is_whole() {
        let c = Copier::new();
        for len in [0, 5, 512 * 1024 - 1, 512 * 1024, 2_654_208, 3_059_713] {
            let src: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let mut dst = vec![0; len];
            c.copy(&src, &mut dst);
            assert!(dst == src, "{len} bytes");
        }
    }

    #[test]
    fn test_a_kernel_never_sees_its_weights_change() {
        let Ok(rt) = TefqGpuRuntime::new() else {
            assert!(std::env::var_os("SRI_REQUIRE_GPU").is_none(), "no graphics card");
            return;
        };
        let n = 32 * 1024 * 1024;
        let (mut a, b) = (rt.alloc_f32(n).unwrap(), rt.alloc_f32(n).unwrap());
        let ones = rt.upload_f32(&[1.0; 32]).unwrap();
        let mut out = rt.alloc_f32(1).unwrap();
        let sum = |w: f32| vec![32.0 * w];

        // An expert is copied out and its buffer reused while a kernel that reads it is still queued.
        let mut pack = rt.upload_u8(&q8_row(1)).unwrap();
        keep_busy(&rt, &mut a, &b);
        rt.matvec_q8_0_ggml_into(pack.slice(0..34), &ones, &mut out, 1, 32).unwrap();
        let mut host = Vec::new();
        rt.download_u8_len_async_into_vec(&mut pack, 34, &mut host).unwrap();
        rt.upload_u8_into(&q8_row(2), &mut pack).unwrap();
        assert_eq!(host, q8_row(1));
        assert_eq!(rt.download_f32(&out).unwrap(), sum(1.0), "the kernel read the next expert's weights");

        // A kernel is queued right behind an upload that has not finished.
        let big = vec![7u8; ASYNC_D2H_BOUNCE_BYTES];
        let mut sink = rt.alloc_u8(big.len()).unwrap();
        for slot in 1..H2D_BOUNCE_SLOTS - 1 {
            rt.upload_u8_into_slot_async(&big, &mut sink, slot).unwrap();
        }
        rt.upload_u8_into_slot_async(&q8_row(3), &mut pack, 0).unwrap();
        rt.matvec_q8_0_ggml_into(pack.slice(0..34), &ones, &mut out, 1, 32).unwrap();
        assert_eq!(rt.download_f32(&out).unwrap(), sum(3.0), "the kernel ran before its upload");
    }
}
