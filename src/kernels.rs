use crate::cuda_ffi::*;
use anyhow::{Context, Result};
use std::ffi::{c_uint, c_void, CString};
use std::io::Cursor;
use std::ptr;

const EMBEDDED_PTX_XZ: &[u8] = include_bytes!("../kernels/muse_sm120a.ptx.xz");

pub struct PtxKernels {
    module: CUmodule,
    pub dflash2_rmsnorm_bf16: CUfunction,
    pub dflash2_qk_norm_rope_bf16: CUfunction,
    pub muse_target_causal_gqa_gated_bf16: CUfunction,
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
}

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

impl PtxKernels {
    pub fn load() -> Result<Self> {
        let mut reader = Cursor::new(EMBEDDED_PTX_XZ);
        let mut ptx_bytes = Vec::with_capacity(330_000);
        lzma_rs::xz_decompress(&mut reader, &mut ptx_bytes)
            .context("Failed to decompress embedded sm_120a PTX (xz)")?;
        let ptx_cstr = CString::new(ptx_bytes)
            .context("Embedded PTX contains an unexpected interior NUL byte")?;
        let mut module: CUmodule = ptr::null_mut();
        cu_check(
            unsafe {
                cuModuleLoadDataEx(
                    &mut module,
                    ptx_cstr.as_ptr() as *const c_void,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            "cuModuleLoadDataEx(muse_sm120a.ptx)",
        )?;

        Ok(Self {
            dflash2_rmsnorm_bf16: load_fn(module, "dflash2_rmsnorm_bf16")?,
            dflash2_qk_norm_rope_bf16: load_fn(module, "dflash2_qk_norm_rope_bf16")?,
            muse_target_causal_gqa_gated_bf16: load_fn(module, "muse_target_causal_gqa_gated_bf16")?,
            muse_target_centered_rmsnorm_bf16: load_fn(module, "muse_target_centered_rmsnorm_bf16")?,
            muse_target_post_norm_res_add_bf16: load_fn(module, "muse_target_post_norm_res_add_bf16")?,
            muse_embed_nvfp4_batch_bf16: load_fn(module, "muse_embed_nvfp4_batch_bf16")?,
            dflash2_argmax_batch_bf16: load_fn(module, "dflash2_argmax_batch_bf16")?,
            dflash2_topk16_stage1_bf16: load_fn(module, "dflash2_topk16_stage1_bf16")?,
            dflash2_topk16_stage2_f32: load_fn(module, "dflash2_topk16_stage2_f32")?,
            dflash2_quant_act_nvfp4_swizzled_sm120: load_fn(module, "dflash2_quant_act_nvfp4_swizzled_sm120")?,
            dflash2_silu_mul_quant_nvfp4_swizzled_sm120: load_fn(module, "dflash2_silu_mul_quant_nvfp4_swizzled_sm120")?,
            muse_target_fused_qkvg_rope_write_bf16: load_fn(module, "muse_target_fused_qkvg_rope_write_bf16")?,
            muse_target_fused_post_pre_quant_nvfp4_sm120: load_fn(module, "muse_target_fused_post_pre_quant_nvfp4_sm120")?,
            dflash2_grouped_conv_batched_bf16: load_fn(module, "dflash2_grouped_conv_batched_bf16")?,
            muse_target_fused_qkvg_rope_write_batched_bf16: load_fn(module, "muse_target_fused_qkvg_rope_write_batched_bf16")?,
            muse_target_causal_gqa_gated_batched_bf16: load_fn(module, "muse_target_causal_gqa_gated_batched_bf16")?,
            dflash2_fused_qkv_norm_rope_batched_bf16: load_fn(module, "dflash2_fused_qkv_norm_rope_batched_bf16")?,
            dflash2_noncausal_gqa_attn_batched_bf16: load_fn(module, "dflash2_noncausal_gqa_attn_batched_bf16")?,
            dflash2_selector_greedy_walk_batched_bf16: load_fn(module, "dflash2_selector_greedy_walk_batched_bf16")?,
            dflash2_selector_walk_dspark_batched_bf16: load_fn(module, "dflash2_selector_walk_dspark_batched_bf16")?,
            muse_target_fused_qkvg_rope_write_ragged_bf16: load_fn(module, "muse_target_fused_qkvg_rope_write_ragged_bf16")?,
            muse_target_causal_gqa_gated_ragged_bf16: load_fn(module, "muse_target_causal_gqa_gated_ragged_bf16")?,
            dflash2_qk_norm_rope_ragged_write_bf16: load_fn(module, "dflash2_qk_norm_rope_ragged_write_bf16")?,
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

    pub fn launch_quant_act(
        &self,
        stream: cudaStream_t,
        mut x_bf16: *const c_void,
        mut x_fp4: *mut c_void,
        mut x_scale_swz: *mut c_void,
        mut m: i32,
        mut m_pad: i32,
        mut k: i32,
    ) -> Result<()> {
        let gx = ((k >> 4) + 255) / 256;
        let mut params: [*mut c_void; 6] = [
            &mut x_bf16 as *mut _ as *mut c_void,
            &mut x_fp4 as *mut _ as *mut c_void,
            &mut x_scale_swz as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut m_pad as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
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
    ) -> Result<()> {
        let gx = ((d_mlp >> 4) + 255) / 256;
        let mut params: [*mut c_void; 8] = [
            &mut y_gu as *mut _ as *mut c_void,
            &mut x_fp4 as *mut _ as *mut c_void,
            &mut x_scale_swz as *mut _ as *mut c_void,
            &mut s_gate as *mut _ as *mut c_void,
            &mut s_up as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut m_pad as *mut _ as *mut c_void,
            &mut d_mlp as *mut _ as *mut c_void,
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
    ) -> Result<()> {
        let mut params: [*mut c_void; 11] = [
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

    #[allow(clippy::too_many_arguments)]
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

    #[allow(clippy::too_many_arguments)]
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
