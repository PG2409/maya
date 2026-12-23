//! Standalone CUDA compute/transfer runtime for TEFQ sparse MoE and dense GGUF inference.
//!
//! Caches compiled PTX kernel handles from `kernels.ptx`, supports `CudaView<u8>` sub-slices
//! inside single contiguous `pack_gpu: CudaSlice<u8>` allocations, and provides async D2H
//! staging on the dedicated transfer stream without stalling the compute stream.

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, DevicePtr, LaunchConfig,
    PinnedHostSlice, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use std::sync::{Arc, Mutex};

const ASYNC_D2H_BOUNCE_BYTES: usize = 4 * 1024 * 1024; // 4 MiB bounded pinned bounce buffer
const H2D_BOUNCE_SLOTS: usize = 8;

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
    fn_attn_decode_gqa_f32: CudaFunction,
    fn_silu_mul_f32_inplace: CudaFunction,
    fn_copy_f32_at_row: CudaFunction,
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
            fn_attn_decode_gqa_f32: load("attn_decode_gqa_f32")?,
            fn_silu_mul_f32_inplace: load("silu_mul_f32_inplace")?,
            fn_copy_f32_at_row: load("copy_f32_at_row")?,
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
                bounce_slice[..chunk].copy_from_slice(&data[offset..offset + chunk]);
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
        if total > ASYNC_D2H_BOUNCE_BYTES || slot_idx >= H2D_BOUNCE_SLOTS {
            return self.upload_u8_into(data, dst);
        }
        let mut bounce = self
            .h2d_bounce
            .lock()
            .map_err(|_| "h2d_bounce mutex poisoned".to_string())?;
        let slot = &mut bounce[slot_idx];
        {
            let bounce_slice = slot.as_mut_slice().map_err(|e| e.to_string())?;
            bounce_slice[..total].copy_from_slice(data);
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

    /// Async D2H copy on the `transfer` stream directly into `dst`,
    /// synchronized on `transfer` so `compute` is never stalled.
    pub fn download_u8_async_into_vec(
        &self,
        src: &CudaSlice<u8>,
        dst: &mut Vec<u8>,
    ) -> Result<(), String> {
        self.download_u8_len_async_into_vec(src, src.len(), dst)
    }

    pub(crate) fn download_u8_len_async_into_vec(
        &self,
        src: &CudaSlice<u8>,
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

    pub fn matvec_f32_into(
        &self,
        weights: &CudaSlice<f32>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        let rows_u32 = rows as u32;
        let cols_u32 = cols as u32;
        let config = LaunchConfig {
            grid_dim: (rows_u32.div_ceil(8).max(1), 1, 1),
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
        self.launch_warp_matvec(&self.fn_matvec_q4k_warp, weights, input, out, rows, cols)
    }

    pub fn matvec_q5_k_into(
        &self,
        weights: CudaView<'_, u8>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        self.launch_warp_matvec(&self.fn_matvec_q5k_warp, weights, input, out, rows, cols)
    }

    pub fn matvec_q6_k_into(
        &self,
        weights: CudaView<'_, u8>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        self.launch_warp_matvec(&self.fn_matvec_q6k_warp, weights, input, out, rows, cols)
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
        )
    }

    fn launch_warp_matvec(
        &self,
        func: &CudaFunction,
        weights: CudaView<'_, u8>,
        input: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        let rows_u32 = rows as u32;
        let cols_u32 = cols as u32;
        let config = LaunchConfig {
            grid_dim: (rows_u32.div_ceil(8).max(1), 1, 1),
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
        let num_heads_u32 = num_heads as u32;
        let head_dim_u32 = head_dim as u32;
        let pos_u32 = pos as u32;
        let total_pairs = (num_heads * (head_dim / 2)) as u32;
        let config = LaunchConfig::for_num_elems(total_pairs.max(1));
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; sizes are not checked here, the engine must pass buffers that hold them.
        unsafe {
            self.compute
                .launch_builder(&self.fn_rope_neox_f32)
                .arg(vec)
                .arg(&num_heads_u32)
                .arg(&head_dim_u32)
                .arg(&pos_u32)
                .arg(&rope_theta)
                .launch(config)
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode_gqa_f32_into(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k_cache: &CudaSlice<f32>,
        v_cache: &CudaSlice<f32>,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        stride_tokens: usize,
        scale: f32,
    ) -> Result<(), String> {
        let num_heads_u32 = num_heads as u32;
        let num_kv_heads_u32 = num_kv_heads as u32;
        let head_dim_u32 = head_dim as u32;
        let seq_len_u32 = seq_len as u32;
        let stride_tokens_u32 = stride_tokens as u32;
        let config = LaunchConfig {
            grid_dim: (num_heads_u32.max(1), 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: (head_dim * 4) as u32,
        };
        // SAFETY: argument order and types match the kernel in `kernels.ptx`; sizes are not checked here, the engine must pass buffers that hold them.
        unsafe {
            self.compute
                .launch_builder(&self.fn_attn_decode_gqa_f32)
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
