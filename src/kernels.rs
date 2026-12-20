use crate::cuda_ffi::*;
use anyhow::{bail, Context, Result};
use std::ffi::{c_uint, c_void, CString};
use std::io::Cursor;
use std::ptr;

const EMBEDDED_PTX_SM120A_XZ: &[u8] = include_bytes!("../kernels/muse_sm120a.ptx.xz");
const EMBEDDED_PTX_SM121A_XZ: &[u8] = include_bytes!("../kernels/muse_sm121a.ptx.xz");

const CUDA_ERROR_NO_BINARY_FOR_GPU: CUresult = 209;
const CUDA_ERROR_UNSUPPORTED_PTX_VERSION: CUresult = 222;
const MIN_REQUIRED_CUDA_DRIVER_VERSION: i32 = 12_080; // CUDA 12.8 (NVIDIA driver >= 570.x)

/// Format a CUDA driver version integer (e.g. `12080`) as `"major.minor"` (e.g. `"12.8"`).
pub(crate) fn format_cuda_driver_version(version: i32) -> String {
    if version <= 0 {
        return "unknown".to_string();
    }
    let major = version / 1000;
    let minor = (version % 1000) / 10;
    format!("{}.{}", major, minor)
}

/// Build an actionable diagnostic when loading the embedded `sm_120a` PTX module fails.
pub(crate) fn format_ptx_load_error(err: CUresult, detected_driver_ver: Option<i32>) -> String {
    let detected = detected_driver_ver
        .map(format_cuda_driver_version)
        .unwrap_or_else(|| "unknown".to_string());

    match err {
        CUDA_ERROR_UNSUPPORTED_PTX_VERSION => format!(
            "Failed to load embedded sm_120a PTX (CUDA_ERROR_UNSUPPORTED_PTX_VERSION, code {}): \
             detected CUDA driver version {}, but Blackwell / RTX 5090 sm_120a kernels require \
             CUDA >= 12.8 (NVIDIA driver >= 570.x). Please upgrade the NVIDIA driver.",
            err, detected
        ),
        CUDA_ERROR_NO_BINARY_FOR_GPU => format!(
            "Failed to load embedded sm_120a PTX (CUDA_ERROR_NO_BINARY_FOR_GPU, code {}): \
             detected CUDA driver version {}; no compatible kernel binary for the active GPU. \
             Requires an NVIDIA RTX 5090 (sm_120) with CUDA >= 12.8 (NVIDIA driver >= 570.x).",
            err, detected
        ),
        _ => {
            let needs_upgrade = detected_driver_ver
                .map(|v| v > 0 && v < MIN_REQUIRED_CUDA_DRIVER_VERSION)
                .unwrap_or(false);
            if needs_upgrade {
                format!(
                    "CUDA Driver error in cuModuleLoadDataEx(muse_sm120a.ptx): code {} \
                     (detected CUDA driver version {}; RTX 5090 sm_120a requires CUDA >= 12.8, \
                     NVIDIA driver >= 570.x)",
                    err, detected
                )
            } else {
                format!(
                    "CUDA Driver error in cuModuleLoadDataEx(muse_sm120a.ptx): code {} \
                     (detected CUDA driver version {})",
                    err, detected
                )
            }
        }
    }
}

pub struct PtxKernels {
    module: CUmodule,
    pub dflash2_rmsnorm_bf16: CUfunction,
    pub dflash2_qk_norm_rope_bf16: CUfunction,
    pub muse_target_causal_gqa_gated_bf16: CUfunction,
    pub muse_target_causal_gqa_gated_fa2_bf16: CUfunction,
    pub muse_target_centered_rmsnorm_bf16: CUfunction,
    pub muse_target_post_norm_res_add_bf16: CUfunction,
    pub muse_embed_nvfp4_batch_bf16: CUfunction,
    pub dflash2_argmax_batch_bf16: CUfunction,
    pub dflash2_topk16_stage1_bf16: CUfunction,
    pub dflash2_topk16_stage2_f32: CUfunction,
    pub dflash2_quant_act_nvfp4_swizzled_sm120: CUfunction,
    pub dflash2_silu_mul_quant_nvfp4_swizzled_sm120: CUfunction,
    pub muse_target_fused_qkvg_rope_write_bf16: CUfunction,
    pub muse_target_fused_post_pre_quant_nvfp4_sm120: CUfunction,
    pub dflash2_grouped_conv_batched_bf16: CUfunction,
    pub muse_target_fused_qkvg_rope_write_batched_bf16: CUfunction,
    pub muse_target_causal_gqa_gated_batched_bf16: CUfunction,
    pub dflash2_fused_qkv_norm_rope_batched_bf16: CUfunction,
    pub dflash2_noncausal_gqa_attn_batched_bf16: CUfunction,
    pub dflash2_selector_greedy_walk_batched_bf16: CUfunction,
    pub dflash2_selector_walk_dspark_batched_bf16: CUfunction,
    pub muse_target_fused_qkvg_rope_write_ragged_bf16: CUfunction,
    pub muse_target_causal_gqa_gated_ragged_bf16: CUfunction,
    pub dflash2_qk_norm_rope_ragged_write_bf16: CUfunction,
    pub dflash2_embed_rmsnorm_bf16: CUfunction,
    pub dflash2_grouped_conv_quant_nvfp4_sm120: CUfunction,
    pub dflash2_grouped_conv_res_rmsnorm_bf16: CUfunction,
    pub dflash2_grouped_conv_res_rmsnorm_quant_nvfp4_sm120: CUfunction,
    pub dflash2_noncausal_gqa_attn_quant_nvfp4_sm120: CUfunction,
    pub muse_target_fused_post_pre_bf16: CUfunction,
    pub dflash2_silu_mul_bf16: CUfunction,
    pub muse_w4a16_nvfp4_splitk_f32: CUfunction,
    pub muse_splitk_reduce_bf16: CUfunction,
    pub k_sample_verify_row: CUfunction,
}

unsafe impl Send for PtxKernels {}

fn load_fn(module: CUmodule, name: &str) -> Result<CUfunction> {
    let cname = CString::new(name)?;
    let mut f: CUfunction = ptr::null_mut();
    cu_check(
        unsafe { cuModuleGetFunction(&mut f, module, cname.as_ptr()) },
        &format!("cuModuleGetFunction({})", name),
    )?;
    Ok(f)
}

#[inline]
unsafe fn launch(
    func: CUfunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    stream: cudaStream_t,
    params: &mut [*mut c_void],
    name: &str,
) -> Result<()> {
    cu_check(
        cuLaunchKernel(
            func,
            grid.0 as c_uint,
            grid.1 as c_uint,
            grid.2 as c_uint,
            block.0 as c_uint,
            block.1 as c_uint,
            block.2 as c_uint,
            0,
            stream,
            params.as_mut_ptr(),
            ptr::null_mut(),
        ),
        name,
    )
}

/// Resolve PTX source bytes for compute capability `(major, minor)`.
/// When `ptx_path_override` is `Some(path)`, reads raw PTX (or decompresses `.xz`).
/// Otherwise embeds `sm_120a` PTX, or returns an actionable error on `sm_121`.
pub(crate) fn resolve_ptx_bytes(
    major: i32,
    minor: i32,
    ptx_path_override: Option<&str>,
) -> Result<Vec<u8>> {
    if let Some(path) = ptx_path_override.filter(|p| !p.is_empty()) {
        let raw = std::fs::read(path)
            .with_context(|| format!("Failed to read MUSE_PTX_PATH '{}'", path))?;
        if path.ends_with(".xz") {
            let mut reader = Cursor::new(&raw);
            let mut ptx_bytes = Vec::with_capacity(330_000);
            lzma_rs::xz_decompress(&mut reader, &mut ptx_bytes)
                .with_context(|| format!("Failed to decompress xz PTX '{}'", path))?;
            return Ok(ptx_bytes);
        }
        return Ok(raw);
    }

    let (blob, label) = match (major, minor) {
        (12, 1) => (EMBEDDED_PTX_SM121A_XZ, "sm_121a"),
        _ => (EMBEDDED_PTX_SM120A_XZ, "sm_120a"),
    };
    let mut reader = Cursor::new(blob);
    let mut ptx_bytes = Vec::with_capacity(350_000);
    lzma_rs::xz_decompress(&mut reader, &mut ptx_bytes)
        .with_context(|| format!("Failed to decompress embedded {} PTX (xz)", label))?;
    Ok(ptx_bytes)
}

impl PtxKernels {
    #[allow(dead_code)]
    pub fn load() -> Result<Self> {
        Self::load_for_sm(12, 0)
    }

    pub fn load_for_sm(major: i32, minor: i32) -> Result<Self> {
        let ptx_path = std::env::var("MUSE_PTX_PATH").ok();
        let ptx_bytes = resolve_ptx_bytes(major, minor, ptx_path.as_deref())?;
        let ptx_cstr = CString::new(ptx_bytes)
            .context("PTX image contains an unexpected interior NUL byte")?;
        let mut module: CUmodule = ptr::null_mut();
        let rc = unsafe {
            cuModuleLoadDataEx(
                &mut module,
                ptx_cstr.as_ptr() as *const c_void,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        if rc != CUDA_SUCCESS {
            let detected = crate::cuda_ffi::driver_version().ok();
            bail!("{}", format_ptx_load_error(rc, detected));
        }

        Ok(Self {
            dflash2_rmsnorm_bf16: load_fn(module, "dflash2_rmsnorm_bf16")?,
            dflash2_qk_norm_rope_bf16: load_fn(module, "dflash2_qk_norm_rope_bf16")?,
            muse_target_causal_gqa_gated_bf16: load_fn(
                module,
                "muse_target_causal_gqa_gated_bf16",
            )?,
            muse_target_causal_gqa_gated_fa2_bf16: load_fn(
                module,
                "muse_target_causal_gqa_gated_fa2_bf16",
            )?,
            muse_target_centered_rmsnorm_bf16: load_fn(
                module,
                "muse_target_centered_rmsnorm_bf16",
            )?,
            muse_target_post_norm_res_add_bf16: load_fn(
                module,
                "muse_target_post_norm_res_add_bf16",
            )?,
            muse_embed_nvfp4_batch_bf16: load_fn(module, "muse_embed_nvfp4_batch_bf16")?,
            dflash2_argmax_batch_bf16: load_fn(module, "dflash2_argmax_batch_bf16")?,
            dflash2_topk16_stage1_bf16: load_fn(module, "dflash2_topk16_stage1_bf16")?,
            dflash2_topk16_stage2_f32: load_fn(module, "dflash2_topk16_stage2_f32")?,
            dflash2_quant_act_nvfp4_swizzled_sm120: load_fn(
                module,
                "dflash2_quant_act_nvfp4_swizzled_sm120",
            )?,
            dflash2_silu_mul_quant_nvfp4_swizzled_sm120: load_fn(
                module,
                "dflash2_silu_mul_quant_nvfp4_swizzled_sm120",
            )?,
            muse_target_fused_qkvg_rope_write_bf16: load_fn(
                module,
                "muse_target_fused_qkvg_rope_write_bf16",
            )?,
            muse_target_fused_post_pre_quant_nvfp4_sm120: load_fn(
                module,
                "muse_target_fused_post_pre_quant_nvfp4_sm120",
            )?,
            dflash2_grouped_conv_batched_bf16: load_fn(
                module,
                "dflash2_grouped_conv_batched_bf16",
            )?,
            muse_target_fused_qkvg_rope_write_batched_bf16: load_fn(
                module,
                "muse_target_fused_qkvg_rope_write_batched_bf16",
            )?,
            muse_target_causal_gqa_gated_batched_bf16: load_fn(
                module,
                "muse_target_causal_gqa_gated_batched_bf16",
            )?,
            dflash2_fused_qkv_norm_rope_batched_bf16: load_fn(
                module,
                "dflash2_fused_qkv_norm_rope_batched_bf16",
            )?,
            dflash2_noncausal_gqa_attn_batched_bf16: load_fn(
                module,
                "dflash2_noncausal_gqa_attn_batched_bf16",
            )?,
            dflash2_selector_greedy_walk_batched_bf16: load_fn(
                module,
                "dflash2_selector_greedy_walk_batched_bf16",
            )?,
            dflash2_selector_walk_dspark_batched_bf16: load_fn(
                module,
                "dflash2_selector_walk_dspark_batched_bf16",
            )?,
            muse_target_fused_qkvg_rope_write_ragged_bf16: load_fn(
                module,
                "muse_target_fused_qkvg_rope_write_ragged_bf16",
            )?,
            muse_target_causal_gqa_gated_ragged_bf16: load_fn(
                module,
                "muse_target_causal_gqa_gated_ragged_bf16",
            )?,
            dflash2_qk_norm_rope_ragged_write_bf16: load_fn(
                module,
                "dflash2_qk_norm_rope_ragged_write_bf16",
            )?,
            dflash2_embed_rmsnorm_bf16: load_fn(module, "dflash2_embed_rmsnorm_bf16")?,
            dflash2_grouped_conv_quant_nvfp4_sm120: load_fn(
                module,
                "dflash2_grouped_conv_quant_nvfp4_sm120",
            )?,
            dflash2_grouped_conv_res_rmsnorm_bf16: load_fn(
                module,
                "dflash2_grouped_conv_res_rmsnorm_bf16",
            )?,
            dflash2_grouped_conv_res_rmsnorm_quant_nvfp4_sm120: load_fn(
                module,
                "dflash2_grouped_conv_res_rmsnorm_quant_nvfp4_sm120",
            )?,
            dflash2_noncausal_gqa_attn_quant_nvfp4_sm120: load_fn(
                module,
                "dflash2_noncausal_gqa_attn_quant_nvfp4_sm120",
            )?,
            muse_target_fused_post_pre_bf16: load_fn(module, "muse_target_fused_post_pre_bf16")?,
            dflash2_silu_mul_bf16: load_fn(module, "dflash2_silu_mul_bf16")?,
            muse_w4a16_nvfp4_splitk_f32: load_fn(module, "muse_w4a16_nvfp4_splitk_f32")?,
            muse_splitk_reduce_bf16: load_fn(module, "muse_splitk_reduce_bf16")?,
            k_sample_verify_row: load_fn(module, "dflash2_sample_verify_row_bf16")?,
            module,
        })
    }

    pub fn launch_rmsnorm(
        &self,
        stream: cudaStream_t,
        m: i32,
        mut x: *const c_void,
        mut residual: *mut c_void,
        mut weight: *const c_void,
        mut out: *mut c_void,
        mut d: i32,
        mut eps: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut residual as *mut _ as *mut c_void,
            &mut weight as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_rmsnorm_bf16,
                (m as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "dflash2_rmsnorm_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_qk_norm_rope(
        &self,
        stream: cudaStream_t,
        grid: (u32, u32, u32),
        mut q: *mut c_void,
        mut k: *mut c_void,
        mut v: *const c_void,
        mut q_norm_w: *const c_void,
        mut k_norm_w: *const c_void,
        mut k_cache: *mut c_void,
        mut v_cache: *mut c_void,
        mut d_start_pos: *const c_void,
        mut start_pos_imm: i32,
        mut m: i32,
        mut n_q_heads: i32,
        mut n_kv_heads: i32,
        mut max_cache_len: i32,
        mut apply_q: i32,
        mut write_cache: i32,
        mut eps: f32,
        mut rope_theta: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 17] = [
            &mut q as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut q_norm_w as *mut _ as *mut c_void,
            &mut k_norm_w as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut d_start_pos as *mut _ as *mut c_void,
            &mut start_pos_imm as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut n_q_heads as *mut _ as *mut c_void,
            &mut n_kv_heads as *mut _ as *mut c_void,
            &mut max_cache_len as *mut _ as *mut c_void,
            &mut apply_q as *mut _ as *mut c_void,
            &mut write_cache as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_qk_norm_rope_bf16,
                grid,
                (128, 1, 1),
                stream,
                &mut params,
                "dflash2_qk_norm_rope_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_target_causal_gqa_gated(
        &self,
        stream: cudaStream_t,
        m: i32,
        mut q: *const c_void,
        mut k_cache: *const c_void,
        mut v_cache: *const c_void,
        mut gate: *const c_void,
        mut o: *mut c_void,
        mut d_start_pos: *const c_void,
        mut start_pos_imm: i32,
        mut m_arg: i32,
        mut max_cache_len: i32,
        mut sliding_window: i32,
    ) -> Result<()> {
        if d_start_pos.is_null() {
            let mut params: [*mut c_void; 9] = [
                &mut q as *mut _ as *mut c_void,
                &mut k_cache as *mut _ as *mut c_void,
                &mut v_cache as *mut _ as *mut c_void,
                &mut gate as *mut _ as *mut c_void,
                &mut o as *mut _ as *mut c_void,
                &mut start_pos_imm as *mut _ as *mut c_void,
                &mut m_arg as *mut _ as *mut c_void,
                &mut max_cache_len as *mut _ as *mut c_void,
                &mut sliding_window as *mut _ as *mut c_void,
            ];
            unsafe {
                launch(
                    self.muse_target_causal_gqa_gated_fa2_bf16,
                    (32, ((m + 63) / 64) as u32, 1),
                    (128, 1, 1),
                    stream,
                    &mut params,
                    "muse_target_causal_gqa_gated_fa2_bf16",
                )
            }
        } else {
            let mut params: [*mut c_void; 10] = [
                &mut q as *mut _ as *mut c_void,
                &mut k_cache as *mut _ as *mut c_void,
                &mut v_cache as *mut _ as *mut c_void,
                &mut gate as *mut _ as *mut c_void,
                &mut o as *mut _ as *mut c_void,
                &mut d_start_pos as *mut _ as *mut c_void,
                &mut start_pos_imm as *mut _ as *mut c_void,
                &mut m_arg as *mut _ as *mut c_void,
                &mut max_cache_len as *mut _ as *mut c_void,
                &mut sliding_window as *mut _ as *mut c_void,
            ];
            unsafe {
                launch(
                    self.muse_target_causal_gqa_gated_bf16,
                    (32, m as u32, 1),
                    (32, 1, 1),
                    stream,
                    &mut params,
                    "muse_target_causal_gqa_gated_bf16",
                )
            }
        }
    }

    pub fn launch_centered_rmsnorm(
        &self,
        stream: cudaStream_t,
        m: i32,
        mut x: *const c_void,
        mut weight: *const c_void,
        mut out: *mut c_void,
        mut d: i32,
        mut eps: f32,
        mut weight_offset: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut weight as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut weight_offset as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.muse_target_centered_rmsnorm_bf16,
                (m as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "muse_target_centered_rmsnorm_bf16",
            )
        }
    }

    pub fn launch_post_norm_res_add(
        &self,
        stream: cudaStream_t,
        m: i32,
        mut sub_out: *const c_void,
        mut post_w: *const c_void,
        mut residual: *mut c_void,
        mut d: i32,
        mut post_eps: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 5] = [
            &mut sub_out as *mut _ as *mut c_void,
            &mut post_w as *mut _ as *mut c_void,
            &mut residual as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut post_eps as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.muse_target_post_norm_res_add_bf16,
                (m as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "muse_target_post_norm_res_add_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_embed_nvfp4(
        &self,
        stream: cudaStream_t,
        mut token_ids: *const c_void,
        mut w_fp4: *const c_void,
        mut w_scale_fp8: *const c_void,
        mut w_scale_2: f32,
        mut out: *mut c_void,
        mut m: i32,
        mut d: i32,
    ) -> Result<()> {
        let gx = ((d / 2) + 255) / 256;
        let mut params: [*mut c_void; 7] = [
            &mut token_ids as *mut _ as *mut c_void,
            &mut w_fp4 as *mut _ as *mut c_void,
            &mut w_scale_fp8 as *mut _ as *mut c_void,
            &mut w_scale_2 as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.muse_embed_nvfp4_batch_bf16,
                (gx as u32, m as u32, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "muse_embed_nvfp4_batch_bf16",
            )
        }
    }

    pub fn launch_argmax(
        &self,
        stream: cudaStream_t,
        m: i32,
        mut logits: *const c_void,
        mut out_ids: *mut c_void,
        mut vocab_size: i32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 3] = [
            &mut logits as *mut _ as *mut c_void,
            &mut out_ids as *mut _ as *mut c_void,
            &mut vocab_size as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_argmax_batch_bf16,
                (m as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "dflash2_argmax_batch_bf16",
            )
        }
    }

    pub fn launch_topk16_stage1(
        &self,
        stream: cudaStream_t,
        m: i32,
        mut logits: *const c_void,
        mut part_ids: *mut c_void,
        mut part_vals: *mut c_void,
        mut vocab_size: i32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 4] = [
            &mut logits as *mut _ as *mut c_void,
            &mut part_ids as *mut _ as *mut c_void,
            &mut part_vals as *mut _ as *mut c_void,
            &mut vocab_size as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_topk16_stage1_bf16,
                (32, m as u32, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "dflash2_topk16_stage1_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_topk16_stage2(
        &self,
        stream: cudaStream_t,
        m: i32,
        mut part_ids: *const c_void,
        mut part_vals: *const c_void,
        mut cand_ids: *mut c_void,
        mut cand_logits: *mut c_void,
        mut out_mult: f32,
        mut softcap: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 6] = [
            &mut part_ids as *mut _ as *mut c_void,
            &mut part_vals as *mut _ as *mut c_void,
            &mut cand_ids as *mut _ as *mut c_void,
            &mut cand_logits as *mut _ as *mut c_void,
            &mut out_mult as *mut _ as *mut c_void,
            &mut softcap as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_topk16_stage2_f32,
                (m as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "dflash2_topk16_stage2_f32",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_quant_act(
        &self,
        stream: cudaStream_t,
        mut x_bf16: *const c_void,
        mut x_fp4: *mut c_void,
        mut x_scale_swz: *mut c_void,
        mut m: i32,
        mut m_pad: i32,
        mut k: i32,
        mut inv_x_s2: f32,
    ) -> Result<()> {
        let gx = ((k >> 4) + 255) / 256;
        let mut params: [*mut c_void; 7] = [
            &mut x_bf16 as *mut _ as *mut c_void,
            &mut x_fp4 as *mut _ as *mut c_void,
            &mut x_scale_swz as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut m_pad as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut inv_x_s2 as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_quant_act_nvfp4_swizzled_sm120,
                (gx as u32, m_pad as u32, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "dflash2_quant_act_nvfp4_swizzled_sm120",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_silu_mul_quant(
        &self,
        stream: cudaStream_t,
        mut y_gu: *const c_void,
        mut x_fp4: *mut c_void,
        mut x_scale_swz: *mut c_void,
        mut s_gate: f32,
        mut s_up: f32,
        mut m: i32,
        mut m_pad: i32,
        mut d_mlp: i32,
        mut inv_x_s2: f32,
    ) -> Result<()> {
        let gx = ((d_mlp >> 4) + 255) / 256;
        let mut params: [*mut c_void; 9] = [
            &mut y_gu as *mut _ as *mut c_void,
            &mut x_fp4 as *mut _ as *mut c_void,
            &mut x_scale_swz as *mut _ as *mut c_void,
            &mut s_gate as *mut _ as *mut c_void,
            &mut s_up as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut m_pad as *mut _ as *mut c_void,
            &mut d_mlp as *mut _ as *mut c_void,
            &mut inv_x_s2 as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_silu_mul_quant_nvfp4_swizzled_sm120,
                (gx as u32, m_pad as u32, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "dflash2_silu_mul_quant_nvfp4_swizzled_sm120",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_target_fused_qkvg_rope_write(
        &self,
        stream: cudaStream_t,
        mut y_qkvg: *const c_void,
        mut q_out: *mut c_void,
        mut gate_out: *mut c_void,
        mut k_cache: *mut c_void,
        mut v_cache: *mut c_void,
        mut d_start_pos: *const c_void,
        mut start_pos_imm: i32,
        mut m: i32,
        mut max_cache_len: i32,
        mut use_rope: i32,
        mut qk_scale: f32,
        mut s_v_ratio: f32,
        mut s_gate_ratio: f32,
        mut eps: f32,
        mut rope_theta: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 15] = [
            &mut y_qkvg as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut gate_out as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut d_start_pos as *mut _ as *mut c_void,
            &mut start_pos_imm as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut max_cache_len as *mut _ as *mut c_void,
            &mut use_rope as *mut _ as *mut c_void,
            &mut qk_scale as *mut _ as *mut c_void,
            &mut s_v_ratio as *mut _ as *mut c_void,
            &mut s_gate_ratio as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.muse_target_fused_qkvg_rope_write_bf16,
                (66, m as u32, 1),
                (128, 1, 1),
                stream,
                &mut params,
                "muse_target_fused_qkvg_rope_write_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_target_fused_post_pre_quant(
        &self,
        stream: cudaStream_t,
        mut sub_out: *const c_void,
        mut post_w: *const c_void,
        mut residual: *mut c_void,
        mut next_w: *const c_void,
        mut x_fp4: *mut c_void,
        mut x_scale_swz: *mut c_void,
        mut m: i32,
        mut m_pad: i32,
        mut post_eps: f32,
        mut next_eps: f32,
        mut next_w_offset: f32,
        mut inv_x_s2: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 12] = [
            &mut sub_out as *mut _ as *mut c_void,
            &mut post_w as *mut _ as *mut c_void,
            &mut residual as *mut _ as *mut c_void,
            &mut next_w as *mut _ as *mut c_void,
            &mut x_fp4 as *mut _ as *mut c_void,
            &mut x_scale_swz as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut m_pad as *mut _ as *mut c_void,
            &mut post_eps as *mut _ as *mut c_void,
            &mut next_eps as *mut _ as *mut c_void,
            &mut next_w_offset as *mut _ as *mut c_void,
            &mut inv_x_s2 as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.muse_target_fused_post_pre_quant_nvfp4_sm120,
                (m_pad as u32, 1, 1),
                (416, 1, 1),
                stream,
                &mut params,
                "muse_target_fused_post_pre_quant_nvfp4_sm120",
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn launch_grouped_conv_batched(
        &self,
        stream: cudaStream_t,
        mut in_h: *const c_void,
        mut base_kernel: *const c_void,
        mut proj_coeff: *const c_void,
        mut out_h: *mut c_void,
        mut b: i32,
        mut k_blk: i32,
        mut d: i32,
        mut num_groups: i32,
        mut side: i32,
    ) -> Result<()> {
        let gx = (d + 255) / 256;
        let gy = b * k_blk;
        let mut params: [*mut c_void; 9] = [
            &mut in_h as *mut _ as *mut c_void,
            &mut base_kernel as *mut _ as *mut c_void,
            &mut proj_coeff as *mut _ as *mut c_void,
            &mut out_h as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut k_blk as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut num_groups as *mut _ as *mut c_void,
            &mut side as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_grouped_conv_batched_bf16,
                (gx as u32, gy as u32, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "dflash2_grouped_conv_batched_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_target_fused_qkvg_rope_write_batched(
        &self,
        stream: cudaStream_t,
        t_verify: i32,
        mut y_qkvg: *const c_void,
        mut q_out: *mut c_void,
        mut gate_out: *mut c_void,
        mut k_cache: *mut c_void,
        mut v_cache: *mut c_void,
        mut d_start_pos_per_req: *const c_void,
        mut b: i32,
        mut k_blk: i32,
        mut max_cache_len: i32,
        mut use_rope: i32,
        mut qk_scale: f32,
        mut s_v_ratio: f32,
        mut s_gate_ratio: f32,
        mut eps: f32,
        mut rope_theta: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 15] = [
            &mut y_qkvg as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut gate_out as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut d_start_pos_per_req as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut k_blk as *mut _ as *mut c_void,
            &mut max_cache_len as *mut _ as *mut c_void,
            &mut use_rope as *mut _ as *mut c_void,
            &mut qk_scale as *mut _ as *mut c_void,
            &mut s_v_ratio as *mut _ as *mut c_void,
            &mut s_gate_ratio as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.muse_target_fused_qkvg_rope_write_batched_bf16,
                (66, t_verify as u32, 1),
                (128, 1, 1),
                stream,
                &mut params,
                "muse_target_fused_qkvg_rope_write_batched_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_target_causal_gqa_gated_batched(
        &self,
        stream: cudaStream_t,
        t_verify: i32,
        mut q: *const c_void,
        mut k_cache: *const c_void,
        mut v_cache: *const c_void,
        mut gate: *const c_void,
        mut o: *mut c_void,
        mut d_start_pos_per_req: *const c_void,
        mut b: i32,
        mut k_blk: i32,
        mut max_cache_len: i32,
        mut sliding_window: i32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 10] = [
            &mut q as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut gate as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut d_start_pos_per_req as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut k_blk as *mut _ as *mut c_void,
            &mut max_cache_len as *mut _ as *mut c_void,
            &mut sliding_window as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.muse_target_causal_gqa_gated_batched_bf16,
                (32, t_verify as u32, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "muse_target_causal_gqa_gated_batched_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_fused_qkv_norm_rope_batched(
        &self,
        stream: cudaStream_t,
        mut y_qkv: *const c_void,
        mut q_out: *mut c_void,
        mut k_out: *mut c_void,
        mut v_out: *mut c_void,
        mut q_norm_w: *const c_void,
        mut k_norm_w: *const c_void,
        mut d_start_pos_per_req: *const c_void,
        mut b: i32,
        mut k_blk: i32,
        mut s_v_ratio: f32,
        mut eps: f32,
        mut rope_theta: f32,
    ) -> Result<()> {
        let m_batch = b * k_blk;
        let mut params: [*mut c_void; 12] = [
            &mut y_qkv as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut k_out as *mut _ as *mut c_void,
            &mut v_out as *mut _ as *mut c_void,
            &mut q_norm_w as *mut _ as *mut c_void,
            &mut k_norm_w as *mut _ as *mut c_void,
            &mut d_start_pos_per_req as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut k_blk as *mut _ as *mut c_void,
            &mut s_v_ratio as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_fused_qkv_norm_rope_batched_bf16,
                (48, m_batch as u32, 1),
                (128, 1, 1),
                stream,
                &mut params,
                "dflash2_fused_qkv_norm_rope_batched_bf16",
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn launch_noncausal_gqa_attn_batched(
        &self,
        stream: cudaStream_t,
        mut q_blk: *const c_void,
        mut k_blk: *const c_void,
        mut v_blk: *const c_void,
        mut k_cache: *const c_void,
        mut v_cache: *const c_void,
        mut o_blk: *mut c_void,
        mut d_ctx_len_per_req: *const c_void,
        mut b: i32,
        mut blk_len: i32,
        mut max_cache_len: i32,
        mut sliding_window: i32,
    ) -> Result<()> {
        let m_batch = b * blk_len;
        let mut params: [*mut c_void; 11] = [
            &mut q_blk as *mut _ as *mut c_void,
            &mut k_blk as *mut _ as *mut c_void,
            &mut v_blk as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut o_blk as *mut _ as *mut c_void,
            &mut d_ctx_len_per_req as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut blk_len as *mut _ as *mut c_void,
            &mut max_cache_len as *mut _ as *mut c_void,
            &mut sliding_window as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_noncausal_gqa_attn_batched_bf16,
                (32, m_batch as u32, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "dflash2_noncausal_gqa_attn_batched_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_selector_greedy_walk_batched(
        &self,
        stream: cudaStream_t,
        b: i32,
        mut proj_h: *const c_void,
        mut pred_codebook: *const c_void,
        mut succ_codebook: *const c_void,
        mut cand_ids: *const c_void,
        mut cand_logits: *const c_void,
        mut draft_ids: *mut c_void,
        mut d_anchor_ids: *const c_void,
        mut k_blk: i32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 8] = [
            &mut proj_h as *mut _ as *mut c_void,
            &mut pred_codebook as *mut _ as *mut c_void,
            &mut succ_codebook as *mut _ as *mut c_void,
            &mut cand_ids as *mut _ as *mut c_void,
            &mut cand_logits as *mut _ as *mut c_void,
            &mut draft_ids as *mut _ as *mut c_void,
            &mut d_anchor_ids as *mut _ as *mut c_void,
            &mut k_blk as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_selector_greedy_walk_batched_bf16,
                (b as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "dflash2_selector_greedy_walk_batched_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_selector_walk_dspark_batched(
        &self,
        stream: cudaStream_t,
        b: i32,
        mut proj_h: *const c_void,
        mut pred_codebook: *const c_void,
        mut succ_codebook: *const c_void,
        mut cand_ids: *const c_void,
        mut cand_logits: *const c_void,
        mut draft_ids: *mut c_void,
        mut survival_probs: *mut c_void,
        mut d_anchor_ids: *const c_void,
        mut k_blk: i32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 9] = [
            &mut proj_h as *mut _ as *mut c_void,
            &mut pred_codebook as *mut _ as *mut c_void,
            &mut succ_codebook as *mut _ as *mut c_void,
            &mut cand_ids as *mut _ as *mut c_void,
            &mut cand_logits as *mut _ as *mut c_void,
            &mut draft_ids as *mut _ as *mut c_void,
            &mut survival_probs as *mut _ as *mut c_void,
            &mut d_anchor_ids as *mut _ as *mut c_void,
            &mut k_blk as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_selector_walk_dspark_batched_bf16,
                (b as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "dflash2_selector_walk_dspark_batched_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_target_fused_qkvg_rope_write_ragged(
        &self,
        stream: cudaStream_t,
        mut y_qkvg: *const c_void,
        mut q_out: *mut c_void,
        mut gate_out: *mut c_void,
        mut k_cache: *mut c_void,
        mut v_cache: *mut c_void,
        mut ragged_req_id: *const c_void,
        mut ragged_pos: *const c_void,
        mut t_budget: i32,
        mut max_cache_len: i32,
        mut use_rope: i32,
        mut qk_scale: f32,
        mut s_v_ratio: f32,
        mut s_gate_ratio: f32,
        mut eps: f32,
        mut rope_theta: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 15] = [
            &mut y_qkvg as *mut _ as *mut c_void,
            &mut q_out as *mut _ as *mut c_void,
            &mut gate_out as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut ragged_req_id as *mut _ as *mut c_void,
            &mut ragged_pos as *mut _ as *mut c_void,
            &mut t_budget as *mut _ as *mut c_void,
            &mut max_cache_len as *mut _ as *mut c_void,
            &mut use_rope as *mut _ as *mut c_void,
            &mut qk_scale as *mut _ as *mut c_void,
            &mut s_v_ratio as *mut _ as *mut c_void,
            &mut s_gate_ratio as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.muse_target_fused_qkvg_rope_write_ragged_bf16,
                (66, t_budget as u32, 1),
                (128, 1, 1),
                stream,
                &mut params,
                "muse_target_fused_qkvg_rope_write_ragged_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_target_causal_gqa_gated_ragged(
        &self,
        stream: cudaStream_t,
        mut q: *const c_void,
        mut k_cache: *const c_void,
        mut v_cache: *const c_void,
        mut gate: *const c_void,
        mut o: *mut c_void,
        mut ragged_req_id: *const c_void,
        mut ragged_pos: *const c_void,
        mut t_budget: i32,
        mut max_cache_len: i32,
        mut sliding_window: i32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 10] = [
            &mut q as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut gate as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut ragged_req_id as *mut _ as *mut c_void,
            &mut ragged_pos as *mut _ as *mut c_void,
            &mut t_budget as *mut _ as *mut c_void,
            &mut max_cache_len as *mut _ as *mut c_void,
            &mut sliding_window as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.muse_target_causal_gqa_gated_ragged_bf16,
                (32, t_budget as u32, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "muse_target_causal_gqa_gated_ragged_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_qk_norm_rope_ragged_write(
        &self,
        stream: cudaStream_t,
        mut k_in: *const c_void,
        mut v_in: *const c_void,
        mut k_norm_w: *const c_void,
        mut k_cache: *mut c_void,
        mut v_cache: *mut c_void,
        mut ctx_req_id: *const c_void,
        mut ctx_pos: *const c_void,
        mut t_verify: i32,
        mut max_cache_len: i32,
        mut eps: f32,
        mut rope_theta: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 11] = [
            &mut k_in as *mut _ as *mut c_void,
            &mut v_in as *mut _ as *mut c_void,
            &mut k_norm_w as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut ctx_req_id as *mut _ as *mut c_void,
            &mut ctx_pos as *mut _ as *mut c_void,
            &mut t_verify as *mut _ as *mut c_void,
            &mut max_cache_len as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_qk_norm_rope_ragged_write_bf16,
                (8, t_verify as u32, 1),
                (128, 1, 1),
                stream,
                &mut params,
                "dflash2_qk_norm_rope_ragged_write_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_embed_rmsnorm(
        &self,
        stream: cudaStream_t,
        mut token_ids: *const c_void,
        mut w_fp4: *const c_void,
        mut w_scale_fp8: *const c_void,
        mut w_scale_2: f32,
        mut ln_weight: *const c_void,
        mut out_x: *mut c_void,
        mut out_norm: *mut c_void,
        mut m: i32,
        mut eps: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 9] = [
            &mut token_ids as *mut _ as *mut c_void,
            &mut w_fp4 as *mut _ as *mut c_void,
            &mut w_scale_fp8 as *mut _ as *mut c_void,
            &mut w_scale_2 as *mut _ as *mut c_void,
            &mut ln_weight as *mut _ as *mut c_void,
            &mut out_x as *mut _ as *mut c_void,
            &mut out_norm as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_embed_rmsnorm_bf16,
                (m as u32, 1, 1),
                (416, 1, 1),
                stream,
                &mut params,
                "dflash2_embed_rmsnorm_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_grouped_conv_quant_nvfp4(
        &self,
        stream: cudaStream_t,
        mut in_h: *const c_void,
        mut base_kernel: *const c_void,
        mut proj_coeff: *const c_void,
        mut x_fp4: *mut c_void,
        mut x_scale_swz: *mut c_void,
        mut m: i32,
        mut m_pad: i32,
        mut k_blk: i32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 8] = [
            &mut in_h as *mut _ as *mut c_void,
            &mut base_kernel as *mut _ as *mut c_void,
            &mut proj_coeff as *mut _ as *mut c_void,
            &mut x_fp4 as *mut _ as *mut c_void,
            &mut x_scale_swz as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut m_pad as *mut _ as *mut c_void,
            &mut k_blk as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_grouped_conv_quant_nvfp4_sm120,
                (m_pad as u32, 1, 1),
                (416, 1, 1),
                stream,
                &mut params,
                "dflash2_grouped_conv_quant_nvfp4_sm120",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_grouped_conv_res_rmsnorm(
        &self,
        stream: cudaStream_t,
        mut in_delta: *const c_void,
        mut base_kernel: *const c_void,
        mut proj_coeff: *const c_void,
        mut residual: *mut c_void,
        mut next_ln_w: *const c_void,
        mut out_norm: *mut c_void,
        mut m: i32,
        mut k_blk: i32,
        mut eps: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 9] = [
            &mut in_delta as *mut _ as *mut c_void,
            &mut base_kernel as *mut _ as *mut c_void,
            &mut proj_coeff as *mut _ as *mut c_void,
            &mut residual as *mut _ as *mut c_void,
            &mut next_ln_w as *mut _ as *mut c_void,
            &mut out_norm as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut k_blk as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_grouped_conv_res_rmsnorm_bf16,
                (m as u32, 1, 1),
                (416, 1, 1),
                stream,
                &mut params,
                "dflash2_grouped_conv_res_rmsnorm_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_grouped_conv_res_rmsnorm_quant_nvfp4(
        &self,
        stream: cudaStream_t,
        mut in_delta: *const c_void,
        mut base_kernel: *const c_void,
        mut proj_coeff: *const c_void,
        mut residual: *mut c_void,
        mut d_norm_w: *const c_void,
        mut out_norm: *mut c_void,
        mut x_fp4: *mut c_void,
        mut x_scale_swz: *mut c_void,
        mut m: i32,
        mut m_pad: i32,
        mut k_blk: i32,
        mut eps: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 12] = [
            &mut in_delta as *mut _ as *mut c_void,
            &mut base_kernel as *mut _ as *mut c_void,
            &mut proj_coeff as *mut _ as *mut c_void,
            &mut residual as *mut _ as *mut c_void,
            &mut d_norm_w as *mut _ as *mut c_void,
            &mut out_norm as *mut _ as *mut c_void,
            &mut x_fp4 as *mut _ as *mut c_void,
            &mut x_scale_swz as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut m_pad as *mut _ as *mut c_void,
            &mut k_blk as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_grouped_conv_res_rmsnorm_quant_nvfp4_sm120,
                (m_pad as u32, 1, 1),
                (416, 1, 1),
                stream,
                &mut params,
                "dflash2_grouped_conv_res_rmsnorm_quant_nvfp4_sm120",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_noncausal_gqa_attn_quant_nvfp4(
        &self,
        stream: cudaStream_t,
        mut q_blk: *const c_void,
        mut k_blk: *const c_void,
        mut v_blk: *const c_void,
        mut k_cache: *const c_void,
        mut v_cache: *const c_void,
        mut x_fp4: *mut c_void,
        mut x_scale_swz: *mut c_void,
        mut d_ctx_len_per_req: *const c_void,
        mut b: i32,
        mut blk_len: i32,
        mut m_pad: i32,
        mut max_cache_len: i32,
        mut sliding_window: i32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 13] = [
            &mut q_blk as *mut _ as *mut c_void,
            &mut k_blk as *mut _ as *mut c_void,
            &mut v_blk as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut x_fp4 as *mut _ as *mut c_void,
            &mut x_scale_swz as *mut _ as *mut c_void,
            &mut d_ctx_len_per_req as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut blk_len as *mut _ as *mut c_void,
            &mut m_pad as *mut _ as *mut c_void,
            &mut max_cache_len as *mut _ as *mut c_void,
            &mut sliding_window as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_noncausal_gqa_attn_quant_nvfp4_sm120,
                (32, m_pad as u32, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "dflash2_noncausal_gqa_attn_quant_nvfp4_sm120",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_target_fused_post_pre_bf16(
        &self,
        stream: cudaStream_t,
        mut sub_out: *const c_void,
        mut post_w: *const c_void,
        mut residual: *mut c_void,
        mut next_w: *const c_void,
        mut out_bf16: *mut c_void,
        mut m: i32,
        mut post_eps: f32,
        mut next_eps: f32,
        mut next_w_offset: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 9] = [
            &mut sub_out as *mut _ as *mut c_void,
            &mut post_w as *mut _ as *mut c_void,
            &mut residual as *mut _ as *mut c_void,
            &mut next_w as *mut _ as *mut c_void,
            &mut out_bf16 as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut post_eps as *mut _ as *mut c_void,
            &mut next_eps as *mut _ as *mut c_void,
            &mut next_w_offset as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.muse_target_fused_post_pre_bf16,
                (m as u32, 1, 1),
                (416, 1, 1),
                stream,
                &mut params,
                "muse_target_fused_post_pre_bf16",
            )
        }
    }

    pub fn launch_silu_mul_bf16(
        &self,
        stream: cudaStream_t,
        mut gate_up: *const c_void,
        mut out: *mut c_void,
        mut m: i32,
        mut inter_dim: i32,
        mut s_up_ratio: f32,
    ) -> Result<()> {
        let gx = ((inter_dim + 2047) / 2048) as u32;
        let mut params: [*mut c_void; 5] = [
            &mut gate_up as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut inter_dim as *mut _ as *mut c_void,
            &mut s_up_ratio as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.dflash2_silu_mul_bf16,
                (gx, m as u32, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "dflash2_silu_mul_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_w4a16_nvfp4_splitk_f32(
        &self,
        stream: cudaStream_t,
        mut x: *const c_void,
        mut w: *const c_void,
        mut s_swz: *const c_void,
        mut p_f32: *mut c_void,
        mut m: i32,
        mut n: i32,
        mut k: i32,
        mut split_k: i32,
    ) -> Result<()> {
        let gx = ((n + 31) / 32) as u32;
        let gy = ((m + 15) / 16) as u32;
        let gz = split_k as u32;
        let mut params: [*mut c_void; 8] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut s_swz as *mut _ as *mut c_void,
            &mut p_f32 as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut split_k as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.muse_w4a16_nvfp4_splitk_f32,
                (gx, gy, gz),
                (128, 1, 1),
                stream,
                &mut params,
                "muse_w4a16_nvfp4_splitk_f32",
            )
        }
    }

    pub fn launch_splitk_reduce_bf16(
        &self,
        stream: cudaStream_t,
        mut p_f32: *const c_void,
        mut global_scale: f32,
        mut y: *mut c_void,
        mut total_elems: i32,
        mut split_k: i32,
    ) -> Result<()> {
        let gx = if (total_elems & 3) == 0 {
            ((total_elems + 1023) / 1024) as u32
        } else {
            ((total_elems + 255) / 256) as u32
        };
        let mut params: [*mut c_void; 5] = [
            &mut p_f32 as *mut _ as *mut c_void,
            &mut global_scale as *mut _ as *mut c_void,
            &mut y as *mut _ as *mut c_void,
            &mut total_elems as *mut _ as *mut c_void,
            &mut split_k as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.muse_splitk_reduce_bf16,
                (gx, 1, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "muse_splitk_reduce_bf16",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_sample_verify_row_bf16(
        &self,
        stream: cudaStream_t,
        num_rows: i32,
        mut logits: *const c_void,
        mut draft_ids: *const c_void,
        mut u_accept: *const c_void,
        mut u_sample: *const c_void,
        mut inv_temp: *const c_void,
        mut min_p_arr: *const c_void,
        mut top_p_arr: *const c_void,
        mut top_k_arr: *const c_void,
        mut out_accepted: *mut c_void,
        mut out_token: *mut c_void,
        mut out_fallback: *mut c_void,
        mut vocab_size: i32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 12] = [
            &mut logits as *mut _ as *mut c_void,
            &mut draft_ids as *mut _ as *mut c_void,
            &mut u_accept as *mut _ as *mut c_void,
            &mut u_sample as *mut _ as *mut c_void,
            &mut inv_temp as *mut _ as *mut c_void,
            &mut min_p_arr as *mut _ as *mut c_void,
            &mut top_p_arr as *mut _ as *mut c_void,
            &mut top_k_arr as *mut _ as *mut c_void,
            &mut out_accepted as *mut _ as *mut c_void,
            &mut out_token as *mut _ as *mut c_void,
            &mut out_fallback as *mut _ as *mut c_void,
            &mut vocab_size as *mut _ as *mut c_void,
        ];
        unsafe {
            launch(
                self.k_sample_verify_row,
                (num_rows as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut params,
                "dflash2_sample_verify_row_bf16",
            )
        }
    }
}

impl Drop for PtxKernels {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = cuModuleUnload(self.module);
            }
            self.module = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_cuda_driver_versions() {
        assert_eq!(format_cuda_driver_version(12_080), "12.8");
        assert_eq!(format_cuda_driver_version(12_040), "12.4");
        assert_eq!(format_cuda_driver_version(13_000), "13.0");
        assert_eq!(format_cuda_driver_version(13_050), "13.5");
        assert_eq!(format_cuda_driver_version(0), "unknown");
        assert_eq!(format_cuda_driver_version(-1), "unknown");
    }

    #[test]
    fn formats_unsupported_ptx_version_error() {
        let msg = format_ptx_load_error(CUDA_ERROR_UNSUPPORTED_PTX_VERSION, Some(12_040));
        assert!(msg.contains("CUDA_ERROR_UNSUPPORTED_PTX_VERSION"));
        assert!(msg.contains("222"));
        assert!(msg.contains("12.4"));
        assert!(msg.contains("12.8"));
        assert!(msg.contains("570.x"));
    }

    #[test]
    fn formats_no_binary_for_gpu_error() {
        let msg = format_ptx_load_error(CUDA_ERROR_NO_BINARY_FOR_GPU, Some(12_080));
        assert!(msg.contains("CUDA_ERROR_NO_BINARY_FOR_GPU"));
        assert!(msg.contains("209"));
        assert!(msg.contains("12.8"));
        assert!(msg.contains("570.x"));
    }

    #[test]
    fn formats_generic_error_with_outdated_or_unknown_driver() {
        let old_msg = format_ptx_load_error(300, Some(12_020));
        assert!(old_msg.contains("300"));
        assert!(old_msg.contains("12.2"));
        assert!(old_msg.contains("12.8"));
        assert!(old_msg.contains("570.x"));

        let ok_msg = format_ptx_load_error(300, Some(12_080));
        assert!(ok_msg.contains("300"));
        assert!(ok_msg.contains("12.8"));
        assert!(!ok_msg.contains("570.x"));

        let unk_msg = format_ptx_load_error(300, None);
        assert!(unk_msg.contains("300"));
        assert!(unk_msg.contains("unknown"));
    }

    #[test]
    fn sm121_resolves_embedded_sm121a_ptx() {
        let ptx = resolve_ptx_bytes(12, 1, None).expect("embedded sm_121a PTX");
        let text = String::from_utf8_lossy(&ptx);
        assert!(text.contains(".target sm_121a"));

        let ptx_empty = resolve_ptx_bytes(12, 1, Some("")).expect("empty override uses embedded");
        assert_eq!(ptx, ptx_empty);
    }

    #[test]
    fn ptx_path_override_reads_raw_ptx() {
        let tmp = std::env::temp_dir().join(format!("muse_test_sm121a_{}.ptx", std::process::id()));
        let sample = b".version 8.7\n.target sm_121a\n";
        std::fs::write(&tmp, sample).unwrap();
        let loaded = resolve_ptx_bytes(12, 1, tmp.to_str()).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded, sample);
    }
}
