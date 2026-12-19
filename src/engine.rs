use crate::cublas_lt::CublasLtNvfp4Engine;
use crate::cuda_ffi::*;
use crate::kernels::PtxKernels;
use crate::weights::*;
use anyhow::{bail, Result};
use serde::Serialize;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::path::PathBuf;
use std::ptr;
use std::time::Instant;

pub const SWA_WINDOW: i32 = 2048;
pub const CONV_GROUPS: i32 = (D_MODEL / 16) as i32;
pub const CONV_PROJ_N: i32 = 1664;
pub const SEL_RANK: i32 = 256;
pub const MASK_TOK_ID: i32 = 201818;
pub const RMS_EPS: f32 = 1e-5;
pub const POST_EPS: f32 = 1e-8;
pub const ROPE_THETA: f32 = 500_000.0;
pub const QK_SCALE: f32 = 3.87;
pub const OUT_MUL: f32 = 0.19611613513818404;
pub const SOFTCAP: f32 = 20.0;

#[inline]
fn align16(x: usize) -> usize {
    ((x + 15) / 16) * 16
}

/// Remaining writable KV-cache token slots starting at `pos`, capped to `k_blk`.
/// Returns `0` when `pos < 0` or `pos >= cache_cap`.
#[inline]
pub(crate) fn kv_remaining_budget(pos: i32, k_blk: usize, cache_cap: usize) -> usize {
    if pos < 0 {
        return 0;
    }
    let pos_u = pos as usize;
    if pos_u >= cache_cap {
        return 0;
    }
    (cache_cap - pos_u).min(k_blk)
}

/// Returns `true` when a slot at `pos` cannot safely execute another speculative decode round
/// without risking out-of-bounds GPU KV-cache writes.
/// - In DSpark mode (`use_dspark == true`), a slot finishes once `pos >= cache_cap - 1`.
/// - In Fixed-K mode (`use_dspark == false`), every verify launch writes `k_blk` positions
///   `[pos .. pos + k_blk)`, so a slot finishes once `pos + k_blk > cache_cap` or `pos >= cache_cap - 1`.
#[inline]
pub(crate) fn is_slot_kv_exhausted(
    pos: i32,
    k_blk: usize,
    cache_cap: usize,
    use_dspark: bool,
) -> bool {
    if pos < 0 {
        return true;
    }
    let pos_u = pos as usize;
    if pos_u >= cache_cap.saturating_sub(1) {
        return true;
    }
    if !use_dspark {
        match pos_u.checked_add(k_blk) {
            Some(end) => end > cache_cap,
            None => true,
        }
    } else {
        false
    }
}

/// Validate that a prefill prompt fits strictly within `[0 .. cache_cap)` and allocated `max_m`.
pub(crate) fn validate_prefill_bounds(
    slot: usize,
    batch_size: usize,
    prompt_len: usize,
    max_m: usize,
    cache_cap: usize,
) -> Result<()> {
    if slot >= batch_size {
        bail!(
            "KV bounds error (prefill): slot {} >= batch_size {}",
            slot,
            batch_size
        );
    }
    if prompt_len == 0 {
        bail!("Prompt {} is empty", slot);
    }
    if prompt_len >= cache_cap {
        bail!(
            "Prompt {} length ({}) must be strictly less than cache_cap ({})",
            slot,
            prompt_len,
            cache_cap
        );
    }
    if prompt_len > max_m {
        bail!(
            "Prompt {} length ({}) exceeds allocated max_m ({})",
            slot,
            prompt_len,
            max_m
        );
    }
    Ok(())
}

/// Validate that a GPU KV-cache write of `len` tokens starting at `start_pos` for `slot`
/// stays strictly within `[0 .. cache_cap)`.
pub(crate) fn validate_kv_write_range(
    slot: usize,
    batch_size: usize,
    start_pos: i32,
    len: usize,
    cache_cap: usize,
    ctx: &str,
) -> Result<()> {
    if slot >= batch_size {
        bail!(
            "KV bounds error ({}): slot {} >= batch_size {}",
            ctx,
            slot,
            batch_size
        );
    }
    if start_pos < 0 {
        bail!(
            "KV bounds error ({}): slot {} has negative start_pos {}",
            ctx,
            slot,
            start_pos
        );
    }
    let end = (start_pos as usize)
        .checked_add(len)
        .ok_or_else(|| anyhow::anyhow!("KV bounds error ({}): slot {} position overflow", ctx, slot))?;
    if end > cache_cap {
        bail!(
            "KV bounds error ({}): slot {} write [{}..{}) exceeds cache_cap {}",
            ctx,
            slot,
            start_pos,
            end,
            cache_cap
        );
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub target_dir: PathBuf,
    pub draft_dir: PathBuf,
    pub batch_size: usize,
    pub k_blk: usize,
    pub dspark_budget: usize,
    pub cache_cap: usize,
    pub max_prompt_len: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct DecodeStats {
    pub mode: String,
    pub batch_size: usize,
    pub k_blk: usize,
    pub t_verify: usize,
    pub cache_cap: usize,
    pub rounds: usize,
    pub total_tokens_emitted: u64,
    pub total_verified_slots: u64,
    pub mean_acc: f64,
    pub mean_vlen: f64,
    pub eff_pct: f64,
    pub total_dec_ms: f64,
    pub avg_round_ms: f64,
    pub avg_draft_ms: f64,
    pub avg_verify_ms: f64,
    pub avg_ctx_ms: f64,
    pub agg_tok_s: f64,
    pub per_stream_tok_s: f64,
    pub prefill_tokens: usize,
    pub prefill_ms: f64,
    pub prefill_tok_s: f64,
    pub load_s: f64,
    #[allow(dead_code)]
    #[serde(skip_serializing)]
    pub generated: Vec<Vec<i32>>,
}

// Typestate markers (zero-sized types)
pub struct Init;
pub struct Autotuned;
pub struct Prefilled;
pub struct Ready;

struct EngineInner {
    b: usize,
    k_blk: usize,
    use_dspark: bool,
    m_batch: usize,
    t_verify: usize,
    max_m: usize,
    cache_cap: usize,
    load_s: f64,
    prefill_tokens: usize,
    prefill_ms: f64,

    stream: cudaStream_t,
    cublas: cublasHandle_t,
    lt: CublasLtNvfp4Engine,
    kernels: PtxKernels,
    weights: ModelWeights,

    t_kcache: Vec<DeviceBuf>,
    t_vcache: Vec<DeviceBuf>,
    d_kcache: Vec<DeviceBuf>,
    d_vcache: Vec<DeviceBuf>,

    buf_x: DeviceBuf,
    buf_norm: DeviceBuf,
    buf_conv: DeviceBuf,
    buf_q: DeviceBuf,
    buf_k: DeviceBuf,
    buf_v: DeviceBuf,
    buf_gate: DeviceBuf,
    buf_attn_o: DeviceBuf,
    buf_delta: DeviceBuf,
    buf_qkvg: DeviceBuf,
    buf_mlp_gu: DeviceBuf,
    buf_conv_coeff: DeviceBuf,
    buf_capture: DeviceBuf,
    buf_ctx_h: DeviceBuf,
    buf_logits: DeviceBuf,
    buf_sel_proj: DeviceBuf,
    buf_x_fp4: DeviceBuf,
    buf_x_scale_swz: DeviceBuf,

    d_tok_ids: DeviceBuf,
    d_blk_ids: DeviceBuf,
    d_pos_per_req: DeviceBuf,
    d_anchor_ids: DeviceBuf,
    d_cand_ids: DeviceBuf,
    d_cand_logits: DeviceBuf,
    d_part_ids: DeviceBuf,
    d_part_vals: DeviceBuf,
    d_draft_ids: DeviceBuf,
    d_verify_ids: DeviceBuf,
    d_surv_probs: DeviceBuf,
    d_rag_tok: DeviceBuf,
    d_rag_req: DeviceBuf,
    d_rag_pos: DeviceBuf,
    d_ctx_req: DeviceBuf,
    d_ctx_pos: DeviceBuf,

    g_draft: cudaGraph_t,
    g_verify: cudaGraph_t,
    g_ctx: cudaGraph_t,
    exec_draft: cudaGraphExec_t,
    exec_verify: cudaGraphExec_t,
    exec_ctx: cudaGraphExec_t,

    ev0: cudaEvent_t,
    ev1: cudaEvent_t,
    ev2: cudaEvent_t,
    ev3: cudaEvent_t,

    cur_pos: Vec<i32>,
    anchor_ids: Vec<i32>,
    generated: Vec<Vec<i32>>,
    done: Vec<bool>,
}

impl Drop for EngineInner {
    fn drop(&mut self) {
        unsafe {
            for ev in [self.ev0, self.ev1, self.ev2, self.ev3] {
                if !ev.is_null() {
                    let _ = cudaEventDestroy(ev);
                }
            }
            for exec in [self.exec_draft, self.exec_verify, self.exec_ctx] {
                if !exec.is_null() {
                    let _ = cudaGraphExecDestroy(exec);
                }
            }
            for g in [self.g_draft, self.g_verify, self.g_ctx] {
                if !g.is_null() {
                    let _ = cudaGraphDestroy(g);
                }
            }
            if !self.cublas.is_null() {
                let _ = cublasDestroy_v2(self.cublas);
            }
            if !self.stream.is_null() {
                let _ = cudaStreamDestroy(self.stream);
            }
        }
    }
}

impl EngineInner {
    fn quant_act(&self, x: *const c_void, m: usize, k: usize) -> Result<()> {
        let m_pad = align16(m);
        self.kernels.launch_quant_act(
            self.stream,
            x,
            self.buf_x_fp4.as_mut_ptr(),
            self.buf_x_scale_swz.as_mut_ptr(),
            m as i32,
            m_pad as i32,
            k as i32,
        )
    }

    fn linear(
        &mut self,
        w_ptr: *const Nvfp4Weight,
        y: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let m_pad = align16(m);
        let w = unsafe { &*w_ptr };
        self.lt.matmul(
            w,
            self.buf_x_fp4.as_ptr(),
            self.buf_x_scale_swz.as_ptr(),
            y,
            m_pad as i32,
            n as i32,
            k as i32,
            self.stream,
        )
    }

    fn append_draft_ctx_req(
        &mut self,
        b: usize,
        capture_row_off: usize,
        n_commit: usize,
        start_pos: i32,
    ) -> Result<()> {
        if n_commit == 0 {
            return Ok(());
        }
        validate_kv_write_range(
            b,
            self.b,
            start_pos,
            n_commit,
            self.cache_cap,
            "append_draft_ctx_req",
        )?;
        if n_commit > self.max_m {
            bail!(
                "KV bounds error (append_draft_ctx_req): n_commit ({}) exceeds max_m ({})",
                n_commit,
                self.max_m
            );
        }
        let cap_src = self
            .buf_capture
            .byte_ptr(capture_row_off * NUM_CAPTURE * D_MODEL * 2);
        self.quant_act(cap_src, n_commit, NUM_CAPTURE * D_MODEL)?;
        let d_fc_ptr = &self.weights.d_fc as *const Nvfp4Weight;
        self.linear(
            d_fc_ptr,
            self.buf_delta.as_mut_ptr(),
            n_commit,
            D_MODEL,
            NUM_CAPTURE * D_MODEL,
        )?;
        self.kernels.launch_rmsnorm(
            self.stream,
            n_commit as i32,
            self.buf_delta.as_ptr(),
            ptr::null_mut(),
            self.weights.d_hnorm.as_ptr(),
            self.buf_ctx_h.as_mut_ptr(),
            D_MODEL as i32,
            RMS_EPS,
        )?;
        self.quant_act(self.buf_ctx_h.as_ptr(), n_commit, D_MODEL)?;
        for l in 0..D_LAYERS {
            let k_proj_ptr = &self.weights.d_layers[l].k_proj as *const Nvfp4Weight;
            let v_proj_ptr = &self.weights.d_layers[l].v_proj as *const Nvfp4Weight;
            self.linear(k_proj_ptr, self.buf_k.as_mut_ptr(), n_commit, D_KV_DIM, D_MODEL)?;
            self.linear(v_proj_ptr, self.buf_v.as_mut_ptr(), n_commit, D_KV_DIM, D_MODEL)?;
            let req_byte_off = b * 8 * self.cache_cap * HEAD_DIM * 2;
            self.kernels.launch_qk_norm_rope(
                self.stream,
                (8, n_commit as u32, 1),
                ptr::null_mut(),
                self.buf_k.as_mut_ptr(),
                self.buf_v.as_ptr(),
                self.weights.d_layers[l].q_norm.as_ptr(),
                self.weights.d_layers[l].k_norm.as_ptr(),
                self.d_kcache[l].byte_mut_ptr(req_byte_off),
                self.d_vcache[l].byte_mut_ptr(req_byte_off),
                ptr::null(),
                start_pos,
                n_commit as i32,
                32,
                8,
                self.cache_cap as i32,
                0,
                1,
                RMS_EPS,
                ROPE_THETA,
            )?;
        }
        Ok(())
    }
}

pub struct Engine<S> {
    inner: EngineInner,
    _state: PhantomData<S>,
}

impl Engine<Init> {
    pub fn new(cfg: EngineConfig) -> Result<Self> {
        // 1. Validate engine configuration
        if cfg.batch_size == 0 || cfg.k_blk == 0 {
            bail!(
                "Invalid configuration: batch_size ({}) and k_blk ({}) must be > 0",
                cfg.batch_size,
                cfg.k_blk
            );
        }
        if cfg.dspark_budget > 0 && cfg.dspark_budget < cfg.batch_size {
            bail!(
                "Invalid configuration: dspark_budget ({}) must be 0 or >= batch_size ({})",
                cfg.dspark_budget,
                cfg.batch_size
            );
        }
        if !cfg.cache_cap.is_power_of_two() || cfg.cache_cap < 128 {
            bail!(
                "Invalid configuration: cache_cap ({}) must be a power of two >= 128",
                cfg.cache_cap
            );
        }
        if cfg.k_blk >= cfg.cache_cap {
            bail!(
                "Invalid configuration: k_blk ({}) must be < cache_cap ({})",
                cfg.k_blk,
                cfg.cache_cap
            );
        }

        // 2. Validate Blackwell hardware (RTX 5090 sm_120 or DGX Spark GB10 sm_121, >= 30 GiB)
        // and eagerly initialize the CUDA primary context on device 0 before spawning any worker.
        let (major, minor, _total_mem) = check_rtx_5090_hardware()?;
        crate::cuda_ffi::init_primary_context(0)?;

        let use_dspark = cfg.dspark_budget > 0;
        let b = cfg.batch_size;
        let k_blk = cfg.k_blk;
        let m_batch = b * k_blk;
        let t_verify = if use_dspark {
            align16(cfg.dspark_budget)
        } else {
            m_batch
        };
        let cache_cap = cfg.cache_cap;

        // 3. Load PTX (background thread) concurrently with weights
        let t0 = Instant::now();
        let ptx_handle = std::thread::spawn(move || -> Result<(PtxKernels, f64)> {
            let tp = Instant::now();
            cuda_check(unsafe { cudaSetDevice(0) }, "cudaSetDevice(0) [ptx thread]")?;
            let k = PtxKernels::load_for_sm(major, minor)?;
            Ok((k, tp.elapsed().as_secs_f64() * 1e3))
        });
        let (weights, wt) = ModelWeights::load_timed(&cfg.target_dir, &cfg.draft_dir)?;
        let (kernels, ptx_ms) = ptx_handle
            .join()
            .map_err(|_| anyhow::anyhow!("PTX loader thread panicked"))??;
        let load_s = t0.elapsed().as_secs_f64();
        let gb_s = if wt.transfer_ms > 0.0 {
            (wt.total_bytes as f64 / 1e9) / (wt.transfer_ms / 1e3)
        } else {
            0.0
        };
        eprintln!(
            "[load] ptx={:.1}ms(async) headers={:.1}ms alloc={:.1}ms transfer={:.1}ms (read_cpu={:.0}ms swizzle_cpu={:.0}ms, {:.1} GB/s) total={:.1}ms",
            ptx_ms,
            wt.headers_ms,
            wt.alloc_ms,
            wt.transfer_ms,
            wt.read_cpu_ms,
            wt.swizzle_cpu_ms,
            gb_s,
            load_s * 1e3,
        );

        // 4. Allocate Batched KV Caches from a single GPU slab (1 cudaMalloc instead of 114)
        let t_kv_bytes = b * 2 * cache_cap * HEAD_DIM * 2;
        let d_kv_bytes = b * 8 * cache_cap * HEAD_DIM * 2;
        let kv_arena_bytes =
            (2 * T_LAYERS) * DeviceArena::align_up(t_kv_bytes)
            + (2 * D_LAYERS) * DeviceArena::align_up(d_kv_bytes);
        let mut kv_arena = DeviceArena::new(kv_arena_bytes)?;

        let mut t_kcache = Vec::with_capacity(T_LAYERS);
        let mut t_vcache = Vec::with_capacity(T_LAYERS);
        for _ in 0..T_LAYERS {
            t_kcache.push(kv_arena.suballoc(t_kv_bytes)?);
            t_vcache.push(kv_arena.suballoc(t_kv_bytes)?);
        }

        let mut d_kcache = Vec::with_capacity(D_LAYERS);
        let mut d_vcache = Vec::with_capacity(D_LAYERS);
        for _ in 0..D_LAYERS {
            d_kcache.push(kv_arena.suballoc(d_kv_bytes)?);
            d_vcache.push(kv_arena.suballoc(d_kv_bytes)?);
        }

        // 5. Allocate activation buffers
        let max_m = cfg.max_prompt_len.max(1).max(m_batch).max(t_verify);
        let max_m_pad = align16(max_m);
        let max_m_swz = ((max_m_pad + 127) / 128) * 128;
        let max_s_swz = (((NUM_CAPTURE * D_MODEL) / 16 + 3) / 4) * 4;
        let logits_m_pad = align16(m_batch.max(t_verify));

        let buf_x = DeviceBuf::alloc(max_m_pad * D_MODEL * 2)?;
        let buf_norm = DeviceBuf::alloc(max_m_pad * D_MODEL * 2)?;
        let buf_conv = DeviceBuf::alloc(max_m_pad * D_MODEL * 2)?;
        let buf_q = DeviceBuf::alloc(max_m_pad * Q_DIM * 2)?;
        let buf_k = DeviceBuf::alloc(max_m_pad * D_KV_DIM * 2)?;
        let buf_v = DeviceBuf::alloc(max_m_pad * D_KV_DIM * 2)?;
        let buf_gate = DeviceBuf::alloc(max_m_pad * Q_DIM * 2)?;
        let buf_attn_o = DeviceBuf::alloc(max_m_pad * Q_DIM * 2)?;
        let buf_delta = DeviceBuf::alloc(max_m_pad * D_MODEL * 2)?;
        let buf_qkvg = DeviceBuf::alloc(max_m_pad * 8704 * 2)?;
        let buf_mlp_gu = DeviceBuf::alloc(max_m_pad * (2 * D_MLP) * 2)?;
        let buf_conv_coeff = DeviceBuf::alloc(max_m_pad * (CONV_PROJ_N as usize) * 2)?;
        let buf_capture = DeviceBuf::alloc(max_m_pad * NUM_CAPTURE * D_MODEL * 2)?;
        let buf_ctx_h = DeviceBuf::alloc(max_m_pad * D_MODEL * 2)?;
        let buf_logits = DeviceBuf::alloc(logits_m_pad * VOCAB_SIZE * 2)?;
        let buf_sel_proj = DeviceBuf::alloc(max_m_pad * (SEL_RANK as usize) * 2)?;
        // Zero-initialize NVFP4 quantized buffers so padded rows never carry NaN/garbage
        let buf_x_fp4 = DeviceBuf::alloc_zeroed(max_m_pad * (NUM_CAPTURE * D_MODEL / 2))?;
        let buf_x_scale_swz = DeviceBuf::alloc_zeroed(max_m_swz * max_s_swz)?;

        let d_tok_ids = DeviceBuf::alloc(max_m_pad * 4)?;
        let init_blk_ids = vec![MASK_TOK_ID; m_batch];
        let d_blk_ids = DeviceBuf::upload(unsafe {
            std::slice::from_raw_parts(init_blk_ids.as_ptr() as *const u8, m_batch * 4)
        })?;
        let d_pos_per_req = DeviceBuf::alloc(b * 4)?;
        let d_anchor_ids = DeviceBuf::alloc(b * 4)?;
        let d_cand_ids = DeviceBuf::alloc(max_m_pad * 16 * 4)?;
        let d_cand_logits = DeviceBuf::alloc(max_m_pad * 16 * 4)?;
        let d_part_ids = DeviceBuf::alloc(max_m_pad * 512 * 4)?;
        let d_part_vals = DeviceBuf::alloc(max_m_pad * 512 * 4)?;
        let d_draft_ids = DeviceBuf::alloc_zeroed(max_m_pad * 4)?;
        let d_verify_ids = DeviceBuf::alloc(max_m_pad * 4)?;
        let d_surv_probs = DeviceBuf::alloc(max_m_pad * 4)?;
        let d_rag_tok = DeviceBuf::alloc(t_verify * 4)?;
        let d_rag_req = DeviceBuf::alloc(t_verify * 4)?;
        let d_rag_pos = DeviceBuf::alloc(t_verify * 4)?;
        let d_ctx_req = DeviceBuf::alloc(t_verify * 4)?;
        let d_ctx_pos = DeviceBuf::alloc(t_verify * 4)?;

        let mut stream: cudaStream_t = ptr::null_mut();
        cuda_check(unsafe { cudaStreamCreate(&mut stream) }, "cudaStreamCreate")?;
        let mut cublas: cublasHandle_t = ptr::null_mut();
        cublas_check(unsafe { cublasCreate_v2(&mut cublas) }, "cublasCreate")?;
        cublas_check(unsafe { cublasSetStream_v2(cublas, stream) }, "cublasSetStream")?;
        let lt = CublasLtNvfp4Engine::new()?;

        let mut ev0: cudaEvent_t = ptr::null_mut();
        let mut ev1: cudaEvent_t = ptr::null_mut();
        let mut ev2: cudaEvent_t = ptr::null_mut();
        let mut ev3: cudaEvent_t = ptr::null_mut();
        cuda_check(unsafe { cudaEventCreate(&mut ev0) }, "cudaEventCreate(0)")?;
        cuda_check(unsafe { cudaEventCreate(&mut ev1) }, "cudaEventCreate(1)")?;
        cuda_check(unsafe { cudaEventCreate(&mut ev2) }, "cudaEventCreate(2)")?;
        cuda_check(unsafe { cudaEventCreate(&mut ev3) }, "cudaEventCreate(3)")?;

        Ok(Self {
            inner: EngineInner {
                b,
                k_blk,
                use_dspark,
                m_batch,
                t_verify,
                max_m,
                cache_cap,
                load_s,
                prefill_tokens: 0,
                prefill_ms: 0.0,
                stream,
                cublas,
                lt,
                kernels,
                weights,
                t_kcache,
                t_vcache,
                d_kcache,
                d_vcache,
                buf_x,
                buf_norm,
                buf_conv,
                buf_q,
                buf_k,
                buf_v,
                buf_gate,
                buf_attn_o,
                buf_delta,
                buf_qkvg,
                buf_mlp_gu,
                buf_conv_coeff,
                buf_capture,
                buf_ctx_h,
                buf_logits,
                buf_sel_proj,
                buf_x_fp4,
                buf_x_scale_swz,
                d_tok_ids,
                d_blk_ids,
                d_pos_per_req,
                d_anchor_ids,
                d_cand_ids,
                d_cand_logits,
                d_part_ids,
                d_part_vals,
                d_draft_ids,
                d_verify_ids,
                d_surv_probs,
                d_rag_tok,
                d_rag_req,
                d_rag_pos,
                d_ctx_req,
                d_ctx_pos,
                g_draft: ptr::null_mut(),
                g_verify: ptr::null_mut(),
                g_ctx: ptr::null_mut(),
                exec_draft: ptr::null_mut(),
                exec_verify: ptr::null_mut(),
                exec_ctx: ptr::null_mut(),
                ev0,
                ev1,
                ev2,
                ev3,
                cur_pos: vec![0; b],
                anchor_ids: vec![0; b],
                generated: vec![Vec::new(); b],
                done: vec![false; b],
            },
            _state: PhantomData,
        })
    }

    pub fn vram_summary_gib(&self) -> (f64, f64, f64) {
        let gib = (1u64 << 30) as f64;
        (
            self.inner.weights.vram_target_bytes as f64 / gib,
            self.inner.weights.vram_draft_bytes as f64 / gib,
            self.inner.load_s,
        )
    }

    /// Cold multi-layer top-16 cuBLASLt NVFP4 autotuning.
    /// Typestate enforces that autotuning strictly precedes prefill so untuned
    /// heuristic #0 plans can never shadow the tuned steady-state decode shapes.
    pub fn autotune(mut self) -> Result<Engine<Autotuned>> {
        let m_draft_pad = align16(self.inner.m_batch) as i32;
        let m_ver_pad = align16(self.inner.t_verify) as i32;
        let tx = self.inner.buf_x_fp4.as_ptr();
        let txs = self.inner.buf_x_scale_swz.as_ptr();
        let stream = self.inner.stream;

        let w_qkvg: Vec<&Nvfp4Weight> = (0..8).map(|l| &self.inner.weights.t_layers[l].qkvg_proj).collect();
        let w_o: Vec<&Nvfp4Weight> = (0..8).map(|l| &self.inner.weights.t_layers[l].o_proj).collect();
        let w_gu: Vec<&Nvfp4Weight> = (0..8).map(|l| &self.inner.weights.t_layers[l].mlp_gu_proj).collect();
        let w_md: Vec<&Nvfp4Weight> = (0..8).map(|l| &self.inner.weights.t_layers[l].mlp_down).collect();
        let w_dqkv: Vec<&Nvfp4Weight> = (0..D_LAYERS).map(|l| &self.inner.weights.d_layers[l].qkv_proj).collect();
        let w_dk: Vec<&Nvfp4Weight> = (0..D_LAYERS).map(|l| &self.inner.weights.d_layers[l].k_proj).collect();
        let w_fc = [&self.inner.weights.d_fc];
        let w_lm = [&self.inner.weights.lm_head_w];

        let qkvg_y = self.inner.buf_qkvg.as_mut_ptr();
        let delta_y = self.inner.buf_delta.as_mut_ptr();
        let mlp_gu_y = self.inner.buf_mlp_gu.as_mut_ptr();
        let logits_y = self.inner.buf_logits.as_mut_ptr();
        let k_y = self.inner.buf_k.as_mut_ptr();

        self.inner.lt.tune_plan(m_draft_pad, 6144, D_MODEL as i32, &w_dqkv, tx, txs, qkvg_y, stream)?;
        self.inner.lt.tune_plan(m_draft_pad, D_MODEL as i32, Q_DIM as i32, &w_o, tx, txs, delta_y, stream)?;
        self.inner.lt.tune_plan(m_draft_pad, (2 * D_MLP) as i32, D_MODEL as i32, &w_gu, tx, txs, mlp_gu_y, stream)?;
        self.inner.lt.tune_plan(m_draft_pad, D_MODEL as i32, D_MLP as i32, &w_md, tx, txs, delta_y, stream)?;
        self.inner.lt.tune_plan(m_draft_pad, VOCAB_SIZE as i32, D_MODEL as i32, &w_lm, tx, txs, logits_y, stream)?;

        self.inner.lt.tune_plan(m_ver_pad, 8704, D_MODEL as i32, &w_qkvg, tx, txs, qkvg_y, stream)?;
        self.inner.lt.tune_plan(m_ver_pad, D_MODEL as i32, Q_DIM as i32, &w_o, tx, txs, delta_y, stream)?;
        self.inner.lt.tune_plan(m_ver_pad, (2 * D_MLP) as i32, D_MODEL as i32, &w_gu, tx, txs, mlp_gu_y, stream)?;
        self.inner.lt.tune_plan(m_ver_pad, D_MODEL as i32, D_MLP as i32, &w_md, tx, txs, delta_y, stream)?;
        self.inner.lt.tune_plan(m_ver_pad, VOCAB_SIZE as i32, D_MODEL as i32, &w_lm, tx, txs, logits_y, stream)?;
        self.inner.lt.tune_plan(m_ver_pad, D_MODEL as i32, (NUM_CAPTURE * D_MODEL) as i32, &w_fc, tx, txs, delta_y, stream)?;
        self.inner.lt.tune_plan(m_ver_pad, D_KV_DIM as i32, D_MODEL as i32, &w_dk, tx, txs, k_y, stream)?;

        Ok(Engine {
            inner: self.inner,
            _state: PhantomData,
        })
    }
}

impl EngineInner {
    fn prefill_slot(
        &mut self,
        b: usize,
        prompt: &[i32],
        eos_ids: &[i32],
        max_new_tokens: usize,
    ) -> Result<i32> {
        validate_prefill_bounds(b, self.b, prompt.len(), self.max_m, self.cache_cap)?;
        for &tok in prompt {
            if tok < 0 || (tok as usize) >= VOCAB_SIZE {
                bail!("Prompt {} contains out-of-range token id {}", b, tok);
            }
        }

        let cache_cap = self.cache_cap;
        let stream = self.stream;
        let p = prompt.len();
        let p_pad = align16(p);

        cuda_check(
            unsafe {
                cudaMemcpyAsync(
                    self.d_tok_ids.as_mut_ptr(),
                    prompt.as_ptr() as *const c_void,
                    p * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                )
            },
            "prefill copy prompt",
        )?;

        self.kernels.launch_embed_nvfp4(
            stream,
            self.d_tok_ids.as_ptr(),
            self.weights.embed_w.w.as_ptr(),
            self.weights.embed_w.s.as_ref().unwrap().as_ptr(),
            self.weights.embed_w.s2,
            self.buf_norm.as_mut_ptr(),
            p as i32,
            D_MODEL as i32,
        )?;
        self.kernels.launch_centered_rmsnorm(
            stream,
            p as i32,
            self.buf_norm.as_ptr(),
            ptr::null(),
            self.buf_x.as_mut_ptr(),
            D_MODEL as i32,
            RMS_EPS,
            0.0,
        )?;
        self.kernels.launch_centered_rmsnorm(
            stream,
            p as i32,
            self.buf_x.as_ptr(),
            self.weights.t_layers[0].input_ln.as_ptr(),
            self.buf_norm.as_mut_ptr(),
            D_MODEL as i32,
            RMS_EPS,
            1.0,
        )?;
        self.quant_act(self.buf_norm.as_ptr(), p, D_MODEL)?;

        let mut cap_idx = 0usize;
        let t_req_byte_off = b * 2 * cache_cap * HEAD_DIM * 2;
        for l in 0..T_LAYERS {
            if cap_idx < NUM_CAPTURE && l == CAPTURE_IDS[cap_idx] {
                cuda_check(
                    unsafe {
                        cudaMemcpy2DAsync(
                            self.buf_capture.byte_mut_ptr(cap_idx * D_MODEL * 2),
                            NUM_CAPTURE * D_MODEL * 2,
                            self.buf_x.as_ptr(),
                            D_MODEL * 2,
                            D_MODEL * 2,
                            p,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        )
                    },
                    "prefill capture hidden",
                )?;
                cap_idx += 1;
            }

            let is_swa = self.weights.t_layers[l].is_swa;
            let s_v_ratio = self.weights.t_layers[l].s_v_ratio;
            let s_gate_ratio = self.weights.t_layers[l].s_gate_ratio;
            let s_up_ratio = self.weights.t_layers[l].s_up_ratio;

            let qkvg_ptr = &self.weights.t_layers[l].qkvg_proj as *const Nvfp4Weight;
            let o_ptr = &self.weights.t_layers[l].o_proj as *const Nvfp4Weight;
            let gu_ptr = &self.weights.t_layers[l].mlp_gu_proj as *const Nvfp4Weight;
            let md_ptr = &self.weights.t_layers[l].mlp_down as *const Nvfp4Weight;

            self.linear(qkvg_ptr, self.buf_qkvg.as_mut_ptr(), p, 8704, D_MODEL)?;
            self.kernels.launch_target_fused_qkvg_rope_write(
                stream,
                self.buf_qkvg.as_ptr(),
                self.buf_q.as_mut_ptr(),
                self.buf_gate.as_mut_ptr(),
                self.t_kcache[l].byte_mut_ptr(t_req_byte_off),
                self.t_vcache[l].byte_mut_ptr(t_req_byte_off),
                ptr::null(),
                0,
                p as i32,
                cache_cap as i32,
                if is_swa { 1 } else { 0 },
                QK_SCALE,
                s_v_ratio,
                s_gate_ratio,
                RMS_EPS,
                ROPE_THETA,
            )?;
            self.kernels.launch_target_causal_gqa_gated(
                stream,
                p as i32,
                self.buf_q.as_ptr(),
                self.t_kcache[l].byte_ptr(t_req_byte_off),
                self.t_vcache[l].byte_ptr(t_req_byte_off),
                self.buf_gate.as_ptr(),
                self.buf_attn_o.as_mut_ptr(),
                ptr::null(),
                0,
                p as i32,
                cache_cap as i32,
                if is_swa { SWA_WINDOW } else { 0 },
            )?;
            self.quant_act(self.buf_attn_o.as_ptr(), p, Q_DIM)?;
            self.linear(o_ptr, self.buf_delta.as_mut_ptr(), p, D_MODEL, Q_DIM)?;
            self.kernels.launch_target_fused_post_pre_quant(
                stream,
                self.buf_delta.as_ptr(),
                self.weights.t_layers[l].post_attn_ln.as_ptr(),
                self.buf_x.as_mut_ptr(),
                self.weights.t_layers[l].pre_ffn_ln.as_ptr(),
                self.buf_x_fp4.as_mut_ptr(),
                self.buf_x_scale_swz.as_mut_ptr(),
                p as i32,
                p_pad as i32,
                POST_EPS,
                RMS_EPS,
                1.0,
            )?;
            self.linear(gu_ptr, self.buf_mlp_gu.as_mut_ptr(), p, 2 * D_MLP, D_MODEL)?;
            self.kernels.launch_silu_mul_quant(
                stream,
                self.buf_mlp_gu.as_ptr(),
                self.buf_x_fp4.as_mut_ptr(),
                self.buf_x_scale_swz.as_mut_ptr(),
                1.0,
                s_up_ratio,
                p as i32,
                p_pad as i32,
                D_MLP as i32,
            )?;
            self.linear(md_ptr, self.buf_delta.as_mut_ptr(), p, D_MODEL, D_MLP)?;

            if l + 1 < T_LAYERS {
                self.kernels.launch_target_fused_post_pre_quant(
                    stream,
                    self.buf_delta.as_ptr(),
                    self.weights.t_layers[l].post_ffn_ln.as_ptr(),
                    self.buf_x.as_mut_ptr(),
                    self.weights.t_layers[l + 1].input_ln.as_ptr(),
                    self.buf_x_fp4.as_mut_ptr(),
                    self.buf_x_scale_swz.as_mut_ptr(),
                    p as i32,
                    p_pad as i32,
                    POST_EPS,
                    RMS_EPS,
                    1.0,
                )?;
            } else {
                self.kernels.launch_post_norm_res_add(
                    stream,
                    p as i32,
                    self.buf_delta.as_ptr(),
                    self.weights.t_layers[l].post_ffn_ln.as_ptr(),
                    self.buf_x.as_mut_ptr(),
                    D_MODEL as i32,
                    POST_EPS,
                )?;
            }
        }

        self.kernels.launch_centered_rmsnorm(
            stream,
            1,
            self.buf_x.byte_ptr((p - 1) * D_MODEL * 2),
            self.weights.t_norm.as_ptr(),
            self.buf_norm.as_mut_ptr(),
            D_MODEL as i32,
            RMS_EPS,
            0.0,
        )?;
        self.quant_act(self.buf_norm.as_ptr(), 1, D_MODEL)?;
        let lm_ptr = &self.weights.lm_head_w as *const Nvfp4Weight;
        self.linear(lm_ptr, self.buf_logits.as_mut_ptr(), 1, VOCAB_SIZE, D_MODEL)?;
        self.kernels.launch_argmax(
            stream,
            1,
            self.buf_logits.as_ptr(),
            self.d_verify_ids.as_mut_ptr(),
            VOCAB_SIZE as i32,
        )?;

        self.append_draft_ctx_req(b, 0, p, 0)?;

        let mut tok0: i32 = 0;
        cuda_check(
            unsafe {
                cudaMemcpyAsync(
                    &mut tok0 as *mut i32 as *mut c_void,
                    self.d_verify_ids.as_ptr(),
                    4,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream,
                )
            },
            "prefill read tok0",
        )?;
        cuda_check(unsafe { cudaStreamSynchronize(stream) }, "prefill sync")?;

        self.generated[b].clear();
        self.anchor_ids[b] = tok0;
        self.cur_pos[b] = p as i32;
        if max_new_tokens == 0 {
            self.done[b] = true;
        } else {
            self.generated[b].push(tok0);
            self.done[b] = eos_ids.contains(&tok0)
                || max_new_tokens <= 1
                || is_slot_kv_exhausted(
                    self.cur_pos[b],
                    self.k_blk,
                    self.cache_cap,
                    self.use_dspark,
                );
        }
        Ok(tok0)
    }
}

impl Engine<Autotuned> {
    /// Prepare for live multi-request serving: mark all B slots idle and capture CUDA Graphs once.
    pub fn prepare_serve(mut self) -> Result<Engine<Ready>> {
        for b in 0..self.inner.b {
            self.inner.done[b] = true;
            self.inner.cur_pos[b] = 1;
            self.inner.anchor_ids[b] = 0;
            self.inner.generated[b].clear();
        }
        let prefilled = Engine::<Prefilled> {
            inner: self.inner,
            _state: PhantomData,
        };
        prefilled.capture_graphs()
    }

    /// Prefill all B prompts into their target and draft KV caches.
    pub fn prefill(
        mut self,
        prompts: &[Vec<i32>],
        eos_ids: &[i32],
        max_new_tokens: usize,
    ) -> Result<Engine<Prefilled>> {
        if prompts.len() != self.inner.b {
            bail!(
                "Expected {} prompts for batch_size={}, got {}",
                self.inner.b,
                self.inner.b,
                prompts.len()
            );
        }
        let t_pre0 = Instant::now();
        let mut pre_toks = 0usize;
        for (b, prompt) in prompts.iter().enumerate() {
            pre_toks += prompt.len();
            self.inner.prefill_slot(b, prompt, eos_ids, max_new_tokens)?;
        }
        self.inner.prefill_tokens = pre_toks;
        self.inner.prefill_ms = t_pre0.elapsed().as_secs_f64() * 1e3;

        Ok(Engine {
            inner: self.inner,
            _state: PhantomData,
        })
    }
}

impl Engine<Prefilled> {
    /// Capture CUDA Graphs for Draft (5L + selector), Target Verify (52L), and Batched Ctx KV.
    pub fn capture_graphs(mut self) -> Result<Engine<Ready>> {
        let stream = self.inner.stream;
        let b = self.inner.b as i32;
        let k_blk = self.inner.k_blk as i32;
        let m_batch = self.inner.m_batch;
        let m_pad = align16(m_batch);
        let t_verify = self.inner.t_verify;
        let t_pad = align16(t_verify);
        let cache_cap = self.inner.cache_cap as i32;
        let use_dspark = self.inner.use_dspark;

        // 1. Draft CUDA Graph
        cuda_check(
            unsafe { cudaStreamBeginCapture(stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "begin capture draft",
        )?;
        {
            self.inner.kernels.launch_embed_nvfp4(
                stream,
                self.inner.d_blk_ids.as_ptr(),
                self.inner.weights.embed_w.w.as_ptr(),
                self.inner.weights.embed_w.s.as_ref().unwrap().as_ptr(),
                self.inner.weights.embed_w.s2,
                self.inner.buf_x.as_mut_ptr(),
                m_batch as i32,
                D_MODEL as i32,
            )?;

            for l in 0..D_LAYERS {
                if l == 0 {
                    self.inner.kernels.launch_rmsnorm(
                        stream,
                        m_batch as i32,
                        self.inner.buf_x.as_ptr(),
                        ptr::null_mut(),
                        self.inner.weights.d_layers[l].input_ln.as_ptr(),
                        self.inner.buf_norm.as_mut_ptr(),
                        D_MODEL as i32,
                        RMS_EPS,
                    )?;
                } else {
                    self.inner.kernels.launch_rmsnorm(
                        stream,
                        m_batch as i32,
                        self.inner.buf_conv.as_ptr(),
                        self.inner.buf_x.as_mut_ptr(),
                        self.inner.weights.d_layers[l].input_ln.as_ptr(),
                        self.inner.buf_norm.as_mut_ptr(),
                        D_MODEL as i32,
                        RMS_EPS,
                    )?;
                }

                launch_bf16_gemm(
                    self.inner.cublas,
                    self.inner.buf_norm.as_ptr(),
                    self.inner.weights.d_layers[l].attn_conv_proj.as_ptr(),
                    self.inner.buf_conv_coeff.as_mut_ptr(),
                    m_batch as i32,
                    CONV_PROJ_N,
                    D_MODEL as i32,
                )?;
                self.inner.kernels.launch_grouped_conv_batched(
                    stream,
                    self.inner.buf_norm.as_ptr(),
                    self.inner.weights.d_layers[l].attn_conv_base.as_ptr(),
                    self.inner.buf_conv_coeff.as_ptr(),
                    self.inner.buf_conv.as_mut_ptr(),
                    b,
                    k_blk,
                    D_MODEL as i32,
                    CONV_GROUPS,
                    0,
                )?;
                self.inner.quant_act(self.inner.buf_conv.as_ptr(), m_batch, D_MODEL)?;

                let qkv_ptr = &self.inner.weights.d_layers[l].qkv_proj as *const Nvfp4Weight;
                let o_ptr = &self.inner.weights.d_layers[l].o_proj as *const Nvfp4Weight;
                let gu_ptr = &self.inner.weights.d_layers[l].mlp_gu_proj as *const Nvfp4Weight;
                let md_ptr = &self.inner.weights.d_layers[l].mlp_down as *const Nvfp4Weight;
                let s_v_ratio = self.inner.weights.d_layers[l].s_v_ratio;
                let s_up_ratio = self.inner.weights.d_layers[l].s_up_ratio;

                self.inner.linear(qkv_ptr, self.inner.buf_qkvg.as_mut_ptr(), m_batch, 6144, D_MODEL)?;
                self.inner.kernels.launch_fused_qkv_norm_rope_batched(
                    stream,
                    self.inner.buf_qkvg.as_ptr(),
                    self.inner.buf_q.as_mut_ptr(),
                    self.inner.buf_k.as_mut_ptr(),
                    self.inner.buf_v.as_mut_ptr(),
                    self.inner.weights.d_layers[l].q_norm.as_ptr(),
                    self.inner.weights.d_layers[l].k_norm.as_ptr(),
                    self.inner.d_pos_per_req.as_ptr(),
                    b,
                    k_blk,
                    s_v_ratio,
                    RMS_EPS,
                    ROPE_THETA,
                )?;
                self.inner.kernels.launch_noncausal_gqa_attn_batched(
                    stream,
                    self.inner.buf_q.as_ptr(),
                    self.inner.buf_k.as_ptr(),
                    self.inner.buf_v.as_ptr(),
                    self.inner.d_kcache[l].as_ptr(),
                    self.inner.d_vcache[l].as_ptr(),
                    self.inner.buf_attn_o.as_mut_ptr(),
                    self.inner.d_pos_per_req.as_ptr(),
                    b,
                    k_blk,
                    cache_cap,
                    SWA_WINDOW,
                )?;
                self.inner.quant_act(self.inner.buf_attn_o.as_ptr(), m_batch, Q_DIM)?;
                self.inner.linear(o_ptr, self.inner.buf_delta.as_mut_ptr(), m_batch, D_MODEL, Q_DIM)?;
                self.inner.kernels.launch_grouped_conv_batched(
                    stream,
                    self.inner.buf_delta.as_ptr(),
                    self.inner.weights.d_layers[l].attn_conv_base.as_ptr(),
                    self.inner.buf_conv_coeff.as_ptr(),
                    self.inner.buf_conv.as_mut_ptr(),
                    b,
                    k_blk,
                    D_MODEL as i32,
                    CONV_GROUPS,
                    1,
                )?;
                self.inner.kernels.launch_rmsnorm(
                    stream,
                    m_batch as i32,
                    self.inner.buf_conv.as_ptr(),
                    self.inner.buf_x.as_mut_ptr(),
                    self.inner.weights.d_layers[l].post_attn_ln.as_ptr(),
                    self.inner.buf_norm.as_mut_ptr(),
                    D_MODEL as i32,
                    RMS_EPS,
                )?;
                launch_bf16_gemm(
                    self.inner.cublas,
                    self.inner.buf_norm.as_ptr(),
                    self.inner.weights.d_layers[l].mlp_conv_proj.as_ptr(),
                    self.inner.buf_conv_coeff.as_mut_ptr(),
                    m_batch as i32,
                    CONV_PROJ_N,
                    D_MODEL as i32,
                )?;
                self.inner.kernels.launch_grouped_conv_batched(
                    stream,
                    self.inner.buf_norm.as_ptr(),
                    self.inner.weights.d_layers[l].mlp_conv_base.as_ptr(),
                    self.inner.buf_conv_coeff.as_ptr(),
                    self.inner.buf_conv.as_mut_ptr(),
                    b,
                    k_blk,
                    D_MODEL as i32,
                    CONV_GROUPS,
                    0,
                )?;
                self.inner.quant_act(self.inner.buf_conv.as_ptr(), m_batch, D_MODEL)?;
                self.inner.linear(gu_ptr, self.inner.buf_mlp_gu.as_mut_ptr(), m_batch, 2 * D_MLP, D_MODEL)?;
                self.inner.kernels.launch_silu_mul_quant(
                    stream,
                    self.inner.buf_mlp_gu.as_ptr(),
                    self.inner.buf_x_fp4.as_mut_ptr(),
                    self.inner.buf_x_scale_swz.as_mut_ptr(),
                    1.0,
                    s_up_ratio,
                    m_batch as i32,
                    m_pad as i32,
                    D_MLP as i32,
                )?;
                self.inner.linear(md_ptr, self.inner.buf_delta.as_mut_ptr(), m_batch, D_MODEL, D_MLP)?;
                self.inner.kernels.launch_grouped_conv_batched(
                    stream,
                    self.inner.buf_delta.as_ptr(),
                    self.inner.weights.d_layers[l].mlp_conv_base.as_ptr(),
                    self.inner.buf_conv_coeff.as_ptr(),
                    self.inner.buf_conv.as_mut_ptr(),
                    b,
                    k_blk,
                    D_MODEL as i32,
                    CONV_GROUPS,
                    1,
                )?;
            }

            self.inner.kernels.launch_rmsnorm(
                stream,
                m_batch as i32,
                self.inner.buf_conv.as_ptr(),
                self.inner.buf_x.as_mut_ptr(),
                self.inner.weights.d_norm.as_ptr(),
                self.inner.buf_norm.as_mut_ptr(),
                D_MODEL as i32,
                RMS_EPS,
            )?;
            self.inner.quant_act(self.inner.buf_norm.as_ptr(), m_batch, D_MODEL)?;
            let lm_ptr = &self.inner.weights.lm_head_w as *const Nvfp4Weight;
            self.inner.linear(lm_ptr, self.inner.buf_logits.as_mut_ptr(), m_batch, VOCAB_SIZE, D_MODEL)?;
            self.inner.kernels.launch_topk16_stage1(
                stream,
                m_batch as i32,
                self.inner.buf_logits.as_ptr(),
                self.inner.d_part_ids.as_mut_ptr(),
                self.inner.d_part_vals.as_mut_ptr(),
                VOCAB_SIZE as i32,
            )?;
            self.inner.kernels.launch_topk16_stage2(
                stream,
                m_batch as i32,
                self.inner.d_part_ids.as_ptr(),
                self.inner.d_part_vals.as_ptr(),
                self.inner.d_cand_ids.as_mut_ptr(),
                self.inner.d_cand_logits.as_mut_ptr(),
                OUT_MUL,
                SOFTCAP,
            )?;
            launch_bf16_gemm(
                self.inner.cublas,
                self.inner.buf_norm.as_ptr(),
                self.inner.weights.sel_proj.as_ptr(),
                self.inner.buf_sel_proj.as_mut_ptr(),
                m_batch as i32,
                SEL_RANK,
                D_MODEL as i32,
            )?;
            if use_dspark {
                self.inner.kernels.launch_selector_walk_dspark_batched(
                    stream,
                    b,
                    self.inner.buf_sel_proj.as_ptr(),
                    self.inner.weights.sel_pred.as_ptr(),
                    self.inner.weights.sel_succ.as_ptr(),
                    self.inner.d_cand_ids.as_ptr(),
                    self.inner.d_cand_logits.as_ptr(),
                    self.inner.d_draft_ids.as_mut_ptr(),
                    self.inner.d_surv_probs.as_mut_ptr(),
                    self.inner.d_anchor_ids.as_ptr(),
                    k_blk,
                )?;
            } else {
                self.inner.kernels.launch_selector_greedy_walk_batched(
                    stream,
                    b,
                    self.inner.buf_sel_proj.as_ptr(),
                    self.inner.weights.sel_pred.as_ptr(),
                    self.inner.weights.sel_succ.as_ptr(),
                    self.inner.d_cand_ids.as_ptr(),
                    self.inner.d_cand_logits.as_ptr(),
                    self.inner.d_draft_ids.as_mut_ptr(),
                    self.inner.d_anchor_ids.as_ptr(),
                    k_blk,
                )?;
            }
        }
        cuda_check(
            unsafe { cudaStreamEndCapture(stream, &mut self.inner.g_draft) },
            "end capture draft",
        )?;
        cuda_check(
            unsafe { cudaGraphInstantiateWithFlags(&mut self.inner.exec_draft, self.inner.g_draft, 0) },
            "instantiate draft",
        )?;

        // 2. Target Verify CUDA Graph (52L)
        cuda_check(
            unsafe { cudaStreamBeginCapture(stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "begin capture verify",
        )?;
        {
            let ver_in_ids = if use_dspark {
                self.inner.d_rag_tok.as_ptr()
            } else {
                self.inner.d_draft_ids.as_ptr()
            };
            self.inner.kernels.launch_embed_nvfp4(
                stream,
                ver_in_ids,
                self.inner.weights.embed_w.w.as_ptr(),
                self.inner.weights.embed_w.s.as_ref().unwrap().as_ptr(),
                self.inner.weights.embed_w.s2,
                self.inner.buf_norm.as_mut_ptr(),
                t_verify as i32,
                D_MODEL as i32,
            )?;
            self.inner.kernels.launch_centered_rmsnorm(
                stream,
                t_verify as i32,
                self.inner.buf_norm.as_ptr(),
                ptr::null(),
                self.inner.buf_x.as_mut_ptr(),
                D_MODEL as i32,
                RMS_EPS,
                0.0,
            )?;
            self.inner.kernels.launch_centered_rmsnorm(
                stream,
                t_verify as i32,
                self.inner.buf_x.as_ptr(),
                self.inner.weights.t_layers[0].input_ln.as_ptr(),
                self.inner.buf_norm.as_mut_ptr(),
                D_MODEL as i32,
                RMS_EPS,
                1.0,
            )?;
            self.inner.quant_act(self.inner.buf_norm.as_ptr(), t_verify, D_MODEL)?;

            let mut cap_idx = 0usize;
            for l in 0..T_LAYERS {
                if cap_idx < NUM_CAPTURE && l == CAPTURE_IDS[cap_idx] {
                    cuda_check(
                        unsafe {
                            cudaMemcpy2DAsync(
                                self.inner.buf_capture.byte_mut_ptr(cap_idx * D_MODEL * 2),
                                NUM_CAPTURE * D_MODEL * 2,
                                self.inner.buf_x.as_ptr(),
                                D_MODEL * 2,
                                D_MODEL * 2,
                                t_verify,
                                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        },
                        "verify capture hidden",
                    )?;
                    cap_idx += 1;
                }

                let is_swa = self.inner.weights.t_layers[l].is_swa;
                let s_v_ratio = self.inner.weights.t_layers[l].s_v_ratio;
                let s_gate_ratio = self.inner.weights.t_layers[l].s_gate_ratio;
                let s_up_ratio = self.inner.weights.t_layers[l].s_up_ratio;

                let qkvg_ptr = &self.inner.weights.t_layers[l].qkvg_proj as *const Nvfp4Weight;
                let o_ptr = &self.inner.weights.t_layers[l].o_proj as *const Nvfp4Weight;
                let gu_ptr = &self.inner.weights.t_layers[l].mlp_gu_proj as *const Nvfp4Weight;
                let md_ptr = &self.inner.weights.t_layers[l].mlp_down as *const Nvfp4Weight;

                self.inner.linear(qkvg_ptr, self.inner.buf_qkvg.as_mut_ptr(), t_verify, 8704, D_MODEL)?;
                if use_dspark {
                    self.inner.kernels.launch_target_fused_qkvg_rope_write_ragged(
                        stream,
                        self.inner.buf_qkvg.as_ptr(),
                        self.inner.buf_q.as_mut_ptr(),
                        self.inner.buf_gate.as_mut_ptr(),
                        self.inner.t_kcache[l].as_mut_ptr(),
                        self.inner.t_vcache[l].as_mut_ptr(),
                        self.inner.d_rag_req.as_ptr(),
                        self.inner.d_rag_pos.as_ptr(),
                        t_verify as i32,
                        cache_cap,
                        if is_swa { 1 } else { 0 },
                        QK_SCALE,
                        s_v_ratio,
                        s_gate_ratio,
                        RMS_EPS,
                        ROPE_THETA,
                    )?;
                    self.inner.kernels.launch_target_causal_gqa_gated_ragged(
                        stream,
                        self.inner.buf_q.as_ptr(),
                        self.inner.t_kcache[l].as_ptr(),
                        self.inner.t_vcache[l].as_ptr(),
                        self.inner.buf_gate.as_ptr(),
                        self.inner.buf_attn_o.as_mut_ptr(),
                        self.inner.d_rag_req.as_ptr(),
                        self.inner.d_rag_pos.as_ptr(),
                        t_verify as i32,
                        cache_cap,
                        if is_swa { SWA_WINDOW } else { 0 },
                    )?;
                } else {
                    self.inner.kernels.launch_target_fused_qkvg_rope_write_batched(
                        stream,
                        t_verify as i32,
                        self.inner.buf_qkvg.as_ptr(),
                        self.inner.buf_q.as_mut_ptr(),
                        self.inner.buf_gate.as_mut_ptr(),
                        self.inner.t_kcache[l].as_mut_ptr(),
                        self.inner.t_vcache[l].as_mut_ptr(),
                        self.inner.d_pos_per_req.as_ptr(),
                        b,
                        k_blk,
                        cache_cap,
                        if is_swa { 1 } else { 0 },
                        QK_SCALE,
                        s_v_ratio,
                        s_gate_ratio,
                        RMS_EPS,
                        ROPE_THETA,
                    )?;
                    self.inner.kernels.launch_target_causal_gqa_gated_batched(
                        stream,
                        t_verify as i32,
                        self.inner.buf_q.as_ptr(),
                        self.inner.t_kcache[l].as_ptr(),
                        self.inner.t_vcache[l].as_ptr(),
                        self.inner.buf_gate.as_ptr(),
                        self.inner.buf_attn_o.as_mut_ptr(),
                        self.inner.d_pos_per_req.as_ptr(),
                        b,
                        k_blk,
                        cache_cap,
                        if is_swa { SWA_WINDOW } else { 0 },
                    )?;
                }

                self.inner.quant_act(self.inner.buf_attn_o.as_ptr(), t_verify, Q_DIM)?;
                self.inner.linear(o_ptr, self.inner.buf_delta.as_mut_ptr(), t_verify, D_MODEL, Q_DIM)?;
                self.inner.kernels.launch_target_fused_post_pre_quant(
                    stream,
                    self.inner.buf_delta.as_ptr(),
                    self.inner.weights.t_layers[l].post_attn_ln.as_ptr(),
                    self.inner.buf_x.as_mut_ptr(),
                    self.inner.weights.t_layers[l].pre_ffn_ln.as_ptr(),
                    self.inner.buf_x_fp4.as_mut_ptr(),
                    self.inner.buf_x_scale_swz.as_mut_ptr(),
                    t_verify as i32,
                    t_pad as i32,
                    POST_EPS,
                    RMS_EPS,
                    1.0,
                )?;
                self.inner.linear(gu_ptr, self.inner.buf_mlp_gu.as_mut_ptr(), t_verify, 2 * D_MLP, D_MODEL)?;
                self.inner.kernels.launch_silu_mul_quant(
                    stream,
                    self.inner.buf_mlp_gu.as_ptr(),
                    self.inner.buf_x_fp4.as_mut_ptr(),
                    self.inner.buf_x_scale_swz.as_mut_ptr(),
                    1.0,
                    s_up_ratio,
                    t_verify as i32,
                    t_pad as i32,
                    D_MLP as i32,
                )?;
                self.inner.linear(md_ptr, self.inner.buf_delta.as_mut_ptr(), t_verify, D_MODEL, D_MLP)?;

                if l + 1 < T_LAYERS {
                    self.inner.kernels.launch_target_fused_post_pre_quant(
                        stream,
                        self.inner.buf_delta.as_ptr(),
                        self.inner.weights.t_layers[l].post_ffn_ln.as_ptr(),
                        self.inner.buf_x.as_mut_ptr(),
                        self.inner.weights.t_layers[l + 1].input_ln.as_ptr(),
                        self.inner.buf_x_fp4.as_mut_ptr(),
                        self.inner.buf_x_scale_swz.as_mut_ptr(),
                        t_verify as i32,
                        t_pad as i32,
                        POST_EPS,
                        RMS_EPS,
                        1.0,
                    )?;
                } else {
                    self.inner.kernels.launch_target_fused_post_pre_quant(
                        stream,
                        self.inner.buf_delta.as_ptr(),
                        self.inner.weights.t_layers[l].post_ffn_ln.as_ptr(),
                        self.inner.buf_x.as_mut_ptr(),
                        self.inner.weights.t_norm.as_ptr(),
                        self.inner.buf_x_fp4.as_mut_ptr(),
                        self.inner.buf_x_scale_swz.as_mut_ptr(),
                        t_verify as i32,
                        t_pad as i32,
                        POST_EPS,
                        RMS_EPS,
                        0.0,
                    )?;
                }
            }

            let lm_ptr = &self.inner.weights.lm_head_w as *const Nvfp4Weight;
            self.inner.linear(lm_ptr, self.inner.buf_logits.as_mut_ptr(), t_verify, VOCAB_SIZE, D_MODEL)?;
            self.inner.kernels.launch_argmax(
                stream,
                t_verify as i32,
                self.inner.buf_logits.as_ptr(),
                self.inner.d_verify_ids.as_mut_ptr(),
                VOCAB_SIZE as i32,
            )?;
        }
        cuda_check(
            unsafe { cudaStreamEndCapture(stream, &mut self.inner.g_verify) },
            "end capture verify",
        )?;
        cuda_check(
            unsafe { cudaGraphInstantiateWithFlags(&mut self.inner.exec_verify, self.inner.g_verify, 0) },
            "instantiate verify",
        )?;

        // 3. Batched Ctx KV CUDA Graph
        cuda_check(
            unsafe { cudaStreamBeginCapture(stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "begin capture ctx",
        )?;
        {
            self.inner.quant_act(self.inner.buf_capture.as_ptr(), t_verify, NUM_CAPTURE * D_MODEL)?;
            let d_fc_ptr = &self.inner.weights.d_fc as *const Nvfp4Weight;
            self.inner.linear(
                d_fc_ptr,
                self.inner.buf_delta.as_mut_ptr(),
                t_verify,
                D_MODEL,
                NUM_CAPTURE * D_MODEL,
            )?;
            self.inner.kernels.launch_rmsnorm(
                stream,
                t_verify as i32,
                self.inner.buf_delta.as_ptr(),
                ptr::null_mut(),
                self.inner.weights.d_hnorm.as_ptr(),
                self.inner.buf_ctx_h.as_mut_ptr(),
                D_MODEL as i32,
                RMS_EPS,
            )?;
            self.inner.quant_act(self.inner.buf_ctx_h.as_ptr(), t_verify, D_MODEL)?;
            for l in 0..D_LAYERS {
                let k_proj_ptr = &self.inner.weights.d_layers[l].k_proj as *const Nvfp4Weight;
                let v_proj_ptr = &self.inner.weights.d_layers[l].v_proj as *const Nvfp4Weight;
                self.inner.linear(k_proj_ptr, self.inner.buf_k.as_mut_ptr(), t_verify, D_KV_DIM, D_MODEL)?;
                self.inner.linear(v_proj_ptr, self.inner.buf_v.as_mut_ptr(), t_verify, D_KV_DIM, D_MODEL)?;
                self.inner.kernels.launch_qk_norm_rope_ragged_write(
                    stream,
                    self.inner.buf_k.as_ptr(),
                    self.inner.buf_v.as_ptr(),
                    self.inner.weights.d_layers[l].k_norm.as_ptr(),
                    self.inner.d_kcache[l].as_mut_ptr(),
                    self.inner.d_vcache[l].as_mut_ptr(),
                    self.inner.d_ctx_req.as_ptr(),
                    self.inner.d_ctx_pos.as_ptr(),
                    t_verify as i32,
                    cache_cap,
                    RMS_EPS,
                    ROPE_THETA,
                )?;
            }
        }
        cuda_check(
            unsafe { cudaStreamEndCapture(stream, &mut self.inner.g_ctx) },
            "end capture ctx",
        )?;
        cuda_check(
            unsafe { cudaGraphInstantiateWithFlags(&mut self.inner.exec_ctx, self.inner.g_ctx, 0) },
            "instantiate ctx",
        )?;

        Ok(Engine {
            inner: self.inner,
            _state: PhantomData,
        })
    }
}

impl Engine<Ready> {
    /// Run batched speculative decoding until all streams hit EOS, max_new_tokens, or cache_cap.
    pub fn decode<F>(
        mut self,
        max_new_tokens: usize,
        eos_ids: &[i32],
        mut on_token: F,
    ) -> Result<DecodeStats>
    where
        F: FnMut(usize, i32),
    {
        let b_count = self.inner.b;
        let k_blk = self.inner.k_blk;
        let m_batch = self.inner.m_batch;
        let t_verify = self.inner.t_verify;
        let use_dspark = self.inner.use_dspark;
        let stream = self.inner.stream;

        // Emit initial token (tok0) from prefill
        for b in 0..b_count {
            if let Some(&tok0) = self.inner.generated[b].first() {
                on_token(b, tok0);
            }
        }

        let mut h_pos = vec![1i32; b_count];
        let mut h_blk_ids = vec![MASK_TOK_ID; m_batch];
        let mut h_draft = vec![0i32; m_batch];
        let mut h_verify = vec![0i32; t_verify];
        let mut h_surv = vec![0.0f32; m_batch];
        let mut h_rag_tok = vec![0i32; t_verify];
        let mut h_rag_req = vec![-1i32; t_verify];
        let mut h_rag_pos = vec![0i32; t_verify];
        let mut h_ctx_req = vec![-1i32; t_verify];
        let mut h_ctx_pos = vec![0i32; t_verify];
        let mut verify_len = vec![k_blk; b_count];
        let mut rag_start = vec![0usize; b_count];

        let mut sum_draft_ms = 0.0f64;
        let mut sum_ctx_ms = 0.0f64;
        let mut rounds = 0usize;
        let mut total_tokens_emitted = 0u64;
        let mut total_verified_slots = 0u64;
        let mut total_active_stream_rounds = 0u64;

        let t_dec0 = Instant::now();
        loop {
            for b in 0..b_count {
                if !self.inner.done[b]
                    && is_slot_kv_exhausted(
                        self.inner.cur_pos[b],
                        k_blk,
                        self.inner.cache_cap,
                        use_dspark,
                    )
                {
                    self.inner.done[b] = true;
                }
            }
            let active_cnt = self.inner.done.iter().filter(|&&d| !d).count();
            if active_cnt == 0 {
                break;
            }

            for b in 0..b_count {
                h_pos[b] = if self.inner.done[b] {
                    1
                } else {
                    self.inner.cur_pos[b]
                };
                h_blk_ids[b * k_blk] = self.inner.anchor_ids[b];
            }

            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        self.inner.d_pos_per_req.as_mut_ptr(),
                        h_pos.as_ptr() as *const c_void,
                        b_count * 4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "copy pos_per_req",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        self.inner.d_anchor_ids.as_mut_ptr(),
                        self.inner.anchor_ids.as_ptr() as *const c_void,
                        b_count * 4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "copy anchor_ids",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        self.inner.d_blk_ids.as_mut_ptr(),
                        h_blk_ids.as_ptr() as *const c_void,
                        m_batch * 4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "copy blk_ids",
                )?;

                cuda_check(cudaEventRecord(self.inner.ev0, stream), "ev0")?;
                cuda_check(cudaGraphLaunch(self.inner.exec_draft, stream), "launch draft")?;
                cuda_check(cudaEventRecord(self.inner.ev1, stream), "ev1")?;
            }

            if use_dspark {
                unsafe {
                    cuda_check(
                        cudaMemcpyAsync(
                            h_draft.as_mut_ptr() as *mut c_void,
                            self.inner.d_draft_ids.as_ptr(),
                            m_batch * 4,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            stream,
                        ),
                        "copy draft_ids",
                    )?;
                    cuda_check(
                        cudaMemcpyAsync(
                            h_surv.as_mut_ptr() as *mut c_void,
                            self.inner.d_surv_probs.as_ptr(),
                            m_batch * 4,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            stream,
                        ),
                        "copy surv_probs",
                    )?;
                    cuda_check(cudaStreamSynchronize(stream), "sync draft dspark")?;
                }

                // DSpark Top-K Survival Budget Planner (capped to remaining KV capacity per slot)
                let mut cands: Vec<(f32, usize)> = Vec::with_capacity(active_cnt * (k_blk - 1));
                for b in 0..b_count {
                    if self.inner.done[b] {
                        verify_len[b] = 0;
                        continue;
                    }
                    let max_vlen = kv_remaining_budget(
                        self.inner.cur_pos[b],
                        k_blk,
                        self.inner.cache_cap,
                    );
                    if max_vlen == 0 {
                        verify_len[b] = 0;
                        continue;
                    }
                    verify_len[b] = 1; // mandatory anchor
                    for e in 1..max_vlen {
                        cands.push((h_surv[b * k_blk + e], b));
                    }
                }
                let extra_budget = t_verify.saturating_sub(active_cnt);
                if cands.len() > extra_budget {
                    cands.select_nth_unstable_by(extra_budget, |a, b| {
                        b.0.total_cmp(&a.0)
                    });
                    cands.truncate(extra_budget);
                }
                for &(_, b) in &cands {
                    verify_len[b] += 1;
                }

                // Pack dense ragged verify batch of exact size t_verify
                let mut ptr_idx = 0usize;
                for b in 0..b_count {
                    if self.inner.done[b] {
                        rag_start[b] = usize::MAX;
                        continue;
                    }
                    rag_start[b] = ptr_idx;
                    let vlen = verify_len[b];
                    validate_kv_write_range(
                        b,
                        b_count,
                        self.inner.cur_pos[b],
                        vlen,
                        self.inner.cache_cap,
                        "decode dspark verify",
                    )?;
                    for i in 0..vlen {
                        if ptr_idx >= t_verify {
                            break;
                        }
                        h_rag_tok[ptr_idx] = h_draft[b * k_blk + i];
                        h_rag_req[ptr_idx] = b as i32;
                        h_rag_pos[ptr_idx] = self.inner.cur_pos[b] + i as i32;
                        ptr_idx += 1;
                    }
                }
                while ptr_idx < t_verify {
                    h_rag_tok[ptr_idx] = 0;
                    h_rag_req[ptr_idx] = -1;
                    h_rag_pos[ptr_idx] = 0;
                    ptr_idx += 1;
                }

                unsafe {
                    cuda_check(
                        cudaMemcpyAsync(
                            self.inner.d_rag_tok.as_mut_ptr(),
                            h_rag_tok.as_ptr() as *const c_void,
                            t_verify * 4,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            stream,
                        ),
                        "copy rag_tok",
                    )?;
                    cuda_check(
                        cudaMemcpyAsync(
                            self.inner.d_rag_req.as_mut_ptr(),
                            h_rag_req.as_ptr() as *const c_void,
                            t_verify * 4,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            stream,
                        ),
                        "copy rag_req",
                    )?;
                    cuda_check(
                        cudaMemcpyAsync(
                            self.inner.d_rag_pos.as_mut_ptr(),
                            h_rag_pos.as_ptr() as *const c_void,
                            t_verify * 4,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            stream,
                        ),
                        "copy rag_pos",
                    )?;
                    cuda_check(cudaGraphLaunch(self.inner.exec_verify, stream), "launch verify")?;
                    cuda_check(
                        cudaMemcpyAsync(
                            h_verify.as_mut_ptr() as *mut c_void,
                            self.inner.d_verify_ids.as_ptr(),
                            t_verify * 4,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            stream,
                        ),
                        "copy verify_ids",
                    )?;
                    cuda_check(cudaStreamSynchronize(stream), "sync verify dspark")?;
                }
            } else {
                for b in 0..b_count {
                    validate_kv_write_range(
                        b,
                        b_count,
                        h_pos[b],
                        k_blk,
                        self.inner.cache_cap,
                        "decode fixed verify",
                    )?;
                }
                unsafe {
                    cuda_check(cudaGraphLaunch(self.inner.exec_verify, stream), "launch verify")?;
                    cuda_check(
                        cudaMemcpyAsync(
                            h_draft.as_mut_ptr() as *mut c_void,
                            self.inner.d_draft_ids.as_ptr(),
                            m_batch * 4,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            stream,
                        ),
                        "copy draft_ids",
                    )?;
                    cuda_check(
                        cudaMemcpyAsync(
                            h_verify.as_mut_ptr() as *mut c_void,
                            self.inner.d_verify_ids.as_ptr(),
                            t_verify * 4,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            stream,
                        ),
                        "copy verify_ids",
                    )?;
                    cuda_check(cudaStreamSynchronize(stream), "sync verify fixed")?;
                }
                for b in 0..b_count {
                    verify_len[b] = k_blk;
                    rag_start[b] = b * k_blk;
                }
            }

            h_ctx_req.fill(-1);
            h_ctx_pos.fill(0);

            for b in 0..b_count {
                if self.inner.done[b] {
                    continue;
                }
                let d_base = b * k_blk;
                let v_base = rag_start[b];
                let vlen = verify_len[b];
                let mut accepted = 1usize;
                let mut emitted_this_round = 0usize;
                let mut next_anc = h_verify[v_base];
                let mut hit_eos = false;

                for i in 0..vlen.saturating_sub(1) {
                    if h_verify[v_base + i] == h_draft[d_base + i + 1] {
                        let tok = h_draft[d_base + i + 1];
                        if self.inner.generated[b].len() < max_new_tokens {
                            self.inner.generated[b].push(tok);
                            on_token(b, tok);
                            emitted_this_round += 1;
                        }
                        accepted += 1;
                        if eos_ids.contains(&tok) {
                            hit_eos = true;
                            break;
                        }
                        next_anc = h_verify[v_base + i + 1];
                    } else {
                        next_anc = h_verify[v_base + i];
                        break;
                    }
                }

                if !hit_eos && self.inner.generated[b].len() < max_new_tokens {
                    self.inner.generated[b].push(next_anc);
                    on_token(b, next_anc);
                    emitted_this_round += 1;
                    if eos_ids.contains(&next_anc) {
                        hit_eos = true;
                    }
                }

                validate_kv_write_range(
                    b,
                    b_count,
                    self.inner.cur_pos[b],
                    accepted,
                    self.inner.cache_cap,
                    "decode ctx commit",
                )?;
                for i in 0..accepted {
                    h_ctx_req[v_base + i] = b as i32;
                    h_ctx_pos[v_base + i] = self.inner.cur_pos[b] + i as i32;
                }
                self.inner.cur_pos[b] += accepted as i32;
                self.inner.anchor_ids[b] = next_anc;
                total_tokens_emitted += emitted_this_round as u64;
                total_verified_slots += vlen as u64;
                total_active_stream_rounds += 1;

                if hit_eos
                    || self.inner.generated[b].len() >= max_new_tokens
                    || is_slot_kv_exhausted(
                        self.inner.cur_pos[b],
                        k_blk,
                        self.inner.cache_cap,
                        use_dspark,
                    )
                {
                    self.inner.done[b] = true;
                }
            }

            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        self.inner.d_ctx_req.as_mut_ptr(),
                        h_ctx_req.as_ptr() as *const c_void,
                        t_verify * 4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "copy ctx_req",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        self.inner.d_ctx_pos.as_mut_ptr(),
                        h_ctx_pos.as_ptr() as *const c_void,
                        t_verify * 4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "copy ctx_pos",
                )?;
                cuda_check(cudaEventRecord(self.inner.ev2, stream), "ev2")?;
                cuda_check(cudaGraphLaunch(self.inner.exec_ctx, stream), "launch ctx")?;
                cuda_check(cudaEventRecord(self.inner.ev3, stream), "ev3")?;
                cuda_check(cudaStreamSynchronize(stream), "sync ctx")?;
            }

            let mut d_ms: f32 = 0.0;
            let mut c_ms: f32 = 0.0;
            unsafe {
                cuda_check(cudaEventElapsedTime(&mut d_ms, self.inner.ev0, self.inner.ev1), "d_ms")?;
                cuda_check(cudaEventElapsedTime(&mut c_ms, self.inner.ev2, self.inner.ev3), "c_ms")?;
            }
            sum_draft_ms += d_ms as f64;
            sum_ctx_ms += c_ms as f64;
            rounds += 1;
        }

        let total_dec_ms = t_dec0.elapsed().as_secs_f64() * 1e3;
        let rounds_f = (rounds.max(1)) as f64;
        let avg_round_ms = total_dec_ms / rounds_f;
        let avg_draft_ms = sum_draft_ms / rounds_f;
        let avg_ctx_ms = sum_ctx_ms / rounds_f;
        let avg_verify_ms = (avg_round_ms - avg_draft_ms - avg_ctx_ms).max(0.0);
        let denom_rounds = (total_active_stream_rounds.max(1)) as f64;
        let mean_acc = total_tokens_emitted as f64 / denom_rounds;
        let mean_vlen = total_verified_slots as f64 / denom_rounds;
        let eff_pct = 100.0 * mean_acc / mean_vlen.max(1.0);
        let agg_tok_s = if total_dec_ms > 0.0 {
            total_tokens_emitted as f64 / (total_dec_ms * 1e-3)
        } else {
            0.0
        };
        let per_stream_tok_s = agg_tok_s / (b_count as f64);

        Ok(DecodeStats {
            mode: if use_dspark { "DSPARK" } else { "FIXED" }.to_string(),
            batch_size: b_count,
            k_blk,
            t_verify,
            cache_cap: self.inner.cache_cap,
            rounds,
            total_tokens_emitted,
            total_verified_slots,
            mean_acc,
            mean_vlen,
            eff_pct,
            total_dec_ms,
            avg_round_ms,
            avg_draft_ms,
            avg_verify_ms,
            avg_ctx_ms,
            agg_tok_s,
            per_stream_tok_s,
            prefill_tokens: self.inner.prefill_tokens,
            prefill_ms: self.inner.prefill_ms,
            prefill_tok_s: if self.inner.prefill_ms > 0.0 {
                self.inner.prefill_tokens as f64 / (self.inner.prefill_ms * 1e-3)
            } else {
                0.0
            },
            load_s: self.inner.load_s,
            generated: std::mem::take(&mut self.inner.generated),
        })
    }

    pub fn batch_size(&self) -> usize {
        self.inner.b
    }

    pub fn is_slot_free(&self, b: usize) -> bool {
        self.inner.done[b]
    }

    pub fn has_active_slots(&self) -> bool {
        self.inner.done.iter().any(|&d| !d)
    }

    pub fn mark_slot_done(&mut self, b: usize) {
        mark_slot_done_in(&mut self.inner.done, b);
    }

    pub fn abort_all_slots(&mut self) {
        abort_all_slots_in(&mut self.inner.done);
    }

    pub fn new_serve_scratch(&self) -> ServeScratch {
        ServeScratch {
            h_pos: vec![1i32; self.inner.b],
            h_blk_ids: vec![MASK_TOK_ID; self.inner.m_batch],
            h_draft: vec![0i32; self.inner.m_batch],
            h_verify: vec![0i32; self.inner.t_verify],
            h_surv: vec![0.0f32; self.inner.m_batch],
            h_rag_tok: vec![0i32; self.inner.t_verify],
            h_rag_req: vec![-1i32; self.inner.t_verify],
            h_rag_pos: vec![0i32; self.inner.t_verify],
            h_ctx_req: vec![-1i32; self.inner.t_verify],
            h_ctx_pos: vec![0i32; self.inner.t_verify],
            verify_len: vec![self.inner.k_blk; self.inner.b],
            rag_start: vec![0usize; self.inner.b],
        }
    }

    /// Prefill a single idle slot `b` for a newly admitted live request.
    /// Returns `(first_token, finish_reason_if_already_done)`.
    pub fn prefill_slot_for_serve(
        &mut self,
        b: usize,
        prompt: &[i32],
        eos_ids: &[i32],
        max_new_tokens: usize,
    ) -> Result<(Option<i32>, Option<&'static str>)> {
        let tok0 = self.inner.prefill_slot(b, prompt, eos_ids, max_new_tokens)?;
        if max_new_tokens == 0 {
            return Ok((None, Some("length")));
        }
        let finish_reason = if self.inner.done[b] {
            if eos_ids.contains(&tok0) {
                Some("stop")
            } else {
                Some("length")
            }
        } else {
            None
        };
        Ok((Some(tok0), finish_reason))
    }

    /// Execute one speculative decode round across all active slots.
    /// `on_token(slot, tok)` returns `false` if the slot should stop immediately (e.g. stop string
    /// matched or client disconnected). Returns `(slot, finish_reason)` for slots finished this round.
    pub fn step_serve_round<F>(
        &mut self,
        scratch: &mut ServeScratch,
        slot_max_new: &[usize],
        eos_ids: &[i32],
        mut on_token: F,
    ) -> Result<ServeRoundOutcome>
    where
        F: FnMut(usize, i32) -> bool,
    {
        let t_round0 = Instant::now();
        let b_count = self.inner.b;
        let k_blk = self.inner.k_blk;
        let m_batch = self.inner.m_batch;
        let t_verify = self.inner.t_verify;
        let use_dspark = self.inner.use_dspark;
        let stream = self.inner.stream;

        let mut finished: Vec<(usize, &'static str)> = Vec::new();
        let mut active_before_draft = 0usize;
        for b in 0..b_count {
            if !self.inner.done[b]
                && is_slot_kv_exhausted(
                    self.inner.cur_pos[b],
                    k_blk,
                    self.inner.cache_cap,
                    use_dspark,
                )
            {
                self.inner.done[b] = true;
                finished.push((b, "length"));
            }
            if !self.inner.done[b] {
                active_before_draft += 1;
            }
            scratch.h_pos[b] = if self.inner.done[b] {
                1
            } else {
                self.inner.cur_pos[b]
            };
            scratch.h_blk_ids[b * k_blk] = self.inner.anchor_ids[b];
        }
        if active_before_draft == 0 {
            return Ok(ServeRoundOutcome {
                finished,
                active_streams: 0,
                tokens_accepted: 0,
                verified_slots: 0,
                round_ms: t_round0.elapsed().as_secs_f64() * 1e3,
            });
        }

        unsafe {
            cuda_check(
                cudaMemcpyAsync(
                    self.inner.d_pos_per_req.as_mut_ptr(),
                    scratch.h_pos.as_ptr() as *const c_void,
                    b_count * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve copy pos_per_req",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    self.inner.d_anchor_ids.as_mut_ptr(),
                    self.inner.anchor_ids.as_ptr() as *const c_void,
                    b_count * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve copy anchor_ids",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    self.inner.d_blk_ids.as_mut_ptr(),
                    scratch.h_blk_ids.as_ptr() as *const c_void,
                    m_batch * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve copy blk_ids",
            )?;
            cuda_check(cudaGraphLaunch(self.inner.exec_draft, stream), "serve launch draft")?;
        }

        if use_dspark {
            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        scratch.h_draft.as_mut_ptr() as *mut c_void,
                        self.inner.d_draft_ids.as_ptr(),
                        m_batch * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "serve copy draft_ids",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        scratch.h_surv.as_mut_ptr() as *mut c_void,
                        self.inner.d_surv_probs.as_ptr(),
                        m_batch * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "serve copy surv_probs",
                )?;
                cuda_check(cudaStreamSynchronize(stream), "serve sync draft")?;
            }

            let mut active_cnt = 0usize;
            for b in 0..b_count {
                if self.inner.done[b] {
                    scratch.verify_len[b] = 0;
                } else {
                    let max_vlen = kv_remaining_budget(
                        self.inner.cur_pos[b],
                        k_blk,
                        self.inner.cache_cap,
                    );
                    if max_vlen == 0 {
                        scratch.verify_len[b] = 0;
                    } else {
                        scratch.verify_len[b] = 1;
                        active_cnt += 1;
                    }
                }
            }
            let extra_budget = t_verify.saturating_sub(active_cnt);
            if extra_budget > 0 && k_blk > 1 {
                let mut cands: Vec<(f32, usize)> = Vec::with_capacity(active_cnt * (k_blk - 1));
                for b in 0..b_count {
                    if self.inner.done[b] || scratch.verify_len[b] == 0 {
                        continue;
                    }
                    let max_vlen = kv_remaining_budget(
                        self.inner.cur_pos[b],
                        k_blk,
                        self.inner.cache_cap,
                    );
                    for j in 1..max_vlen {
                        cands.push((scratch.h_surv[b * k_blk + j], b));
                    }
                }
                if cands.len() > extra_budget {
                    cands.select_nth_unstable_by(extra_budget, |a, b| b.0.total_cmp(&a.0));
                    cands.truncate(extra_budget);
                }
                for (_, req_b) in cands {
                    scratch.verify_len[req_b] += 1;
                }
            }

            scratch.h_rag_tok.fill(0);
            scratch.h_rag_req.fill(-1);
            scratch.h_rag_pos.fill(0);
            let mut off = 0usize;
            for b in 0..b_count {
                scratch.rag_start[b] = off;
                let vl = scratch.verify_len[b];
                if vl > 0 {
                    validate_kv_write_range(
                        b,
                        b_count,
                        self.inner.cur_pos[b],
                        vl,
                        self.inner.cache_cap,
                        "serve dspark verify",
                    )?;
                }
                for j in 0..vl {
                    if off >= t_verify {
                        break;
                    }
                    scratch.h_rag_tok[off] = scratch.h_draft[b * k_blk + j];
                    scratch.h_rag_req[off] = b as i32;
                    scratch.h_rag_pos[off] = self.inner.cur_pos[b] + j as i32;
                    off += 1;
                }
            }

            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        self.inner.d_rag_tok.as_mut_ptr(),
                        scratch.h_rag_tok.as_ptr() as *const c_void,
                        t_verify * 4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "serve copy rag_tok",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        self.inner.d_rag_req.as_mut_ptr(),
                        scratch.h_rag_req.as_ptr() as *const c_void,
                        t_verify * 4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "serve copy rag_req",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        self.inner.d_rag_pos.as_mut_ptr(),
                        scratch.h_rag_pos.as_ptr() as *const c_void,
                        t_verify * 4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "serve copy rag_pos",
                )?;
                cuda_check(cudaGraphLaunch(self.inner.exec_verify, stream), "serve launch verify")?;
                cuda_check(
                    cudaMemcpyAsync(
                        scratch.h_verify.as_mut_ptr() as *mut c_void,
                        self.inner.d_verify_ids.as_ptr(),
                        t_verify * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "serve copy verify_ids",
                )?;
                cuda_check(cudaStreamSynchronize(stream), "serve sync verify")?;
            }
        } else {
            for b in 0..b_count {
                validate_kv_write_range(
                    b,
                    b_count,
                    scratch.h_pos[b],
                    k_blk,
                    self.inner.cache_cap,
                    "serve fixed verify",
                )?;
            }
            unsafe {
                cuda_check(cudaGraphLaunch(self.inner.exec_verify, stream), "serve launch verify fixed")?;
                cuda_check(
                    cudaMemcpyAsync(
                        scratch.h_draft.as_mut_ptr() as *mut c_void,
                        self.inner.d_draft_ids.as_ptr(),
                        m_batch * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "serve copy draft_ids",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        scratch.h_verify.as_mut_ptr() as *mut c_void,
                        self.inner.d_verify_ids.as_ptr(),
                        t_verify * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "serve copy verify_ids",
                )?;
                cuda_check(cudaStreamSynchronize(stream), "serve sync verify fixed")?;
            }
            for b in 0..b_count {
                scratch.verify_len[b] = k_blk;
                scratch.rag_start[b] = b * k_blk;
            }
        }

        scratch.h_ctx_req.fill(-1);
        scratch.h_ctx_pos.fill(0);
        let mut active_streams = 0usize;
        let mut tokens_accepted = 0usize;
        let mut verified_slots = 0usize;

        for b in 0..b_count {
            if self.inner.done[b] {
                continue;
            }
            active_streams += 1;
            let max_new_b = slot_max_new[b];
            let d_base = b * k_blk;
            let v_base = scratch.rag_start[b];
            let vlen = scratch.verify_len[b];
            let mut accepted = 1usize;
            let mut next_anc = scratch.h_verify[v_base];
            let mut hit_eos = false;
            let mut client_stopped = false;

            for i in 0..vlen.saturating_sub(1) {
                if scratch.h_verify[v_base + i] == scratch.h_draft[d_base + i + 1] {
                    let tok = scratch.h_draft[d_base + i + 1];
                    if self.inner.generated[b].len() < max_new_b {
                        self.inner.generated[b].push(tok);
                        if !on_token(b, tok) {
                            client_stopped = true;
                        }
                    }
                    accepted += 1;
                    if eos_ids.contains(&tok) {
                        hit_eos = true;
                        break;
                    }
                    if client_stopped {
                        break;
                    }
                    next_anc = scratch.h_verify[v_base + i + 1];
                } else {
                    next_anc = scratch.h_verify[v_base + i];
                    break;
                }
            }

            if !hit_eos && !client_stopped && self.inner.generated[b].len() < max_new_b {
                self.inner.generated[b].push(next_anc);
                if !on_token(b, next_anc) {
                    client_stopped = true;
                }
                if eos_ids.contains(&next_anc) {
                    hit_eos = true;
                }
            }

            validate_kv_write_range(
                b,
                b_count,
                self.inner.cur_pos[b],
                accepted,
                self.inner.cache_cap,
                "serve ctx commit",
            )?;
            for i in 0..accepted {
                scratch.h_ctx_req[v_base + i] = b as i32;
                scratch.h_ctx_pos[v_base + i] = self.inner.cur_pos[b] + i as i32;
            }
            self.inner.cur_pos[b] += accepted as i32;
            self.inner.anchor_ids[b] = next_anc;
            tokens_accepted += accepted;
            verified_slots += vlen;

            let hit_len = self.inner.generated[b].len() >= max_new_b
                || is_slot_kv_exhausted(
                    self.inner.cur_pos[b],
                    k_blk,
                    self.inner.cache_cap,
                    use_dspark,
                );
            if hit_eos || client_stopped || hit_len {
                self.inner.done[b] = true;
                let reason = if hit_eos || client_stopped {
                    "stop"
                } else {
                    "length"
                };
                finished.push((b, reason));
            }
        }

        unsafe {
            cuda_check(
                cudaMemcpyAsync(
                    self.inner.d_ctx_req.as_mut_ptr(),
                    scratch.h_ctx_req.as_ptr() as *const c_void,
                    t_verify * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve copy ctx_req",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    self.inner.d_ctx_pos.as_mut_ptr(),
                    scratch.h_ctx_pos.as_ptr() as *const c_void,
                    t_verify * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve copy ctx_pos",
            )?;
            cuda_check(cudaGraphLaunch(self.inner.exec_ctx, stream), "serve launch ctx")?;
            cuda_check(cudaStreamSynchronize(stream), "serve sync ctx")?;
        }

        Ok(ServeRoundOutcome {
            finished,
            active_streams,
            tokens_accepted,
            verified_slots,
            round_ms: t_round0.elapsed().as_secs_f64() * 1e3,
        })
    }
}

pub struct ServeRoundOutcome {
    pub finished: Vec<(usize, &'static str)>,
    pub active_streams: usize,
    pub tokens_accepted: usize,
    pub verified_slots: usize,
    pub round_ms: f64,
}

pub struct ServeScratch {
    h_pos: Vec<i32>,
    h_blk_ids: Vec<i32>,
    h_draft: Vec<i32>,
    h_verify: Vec<i32>,
    h_surv: Vec<f32>,
    h_rag_tok: Vec<i32>,
    h_rag_req: Vec<i32>,
    h_rag_pos: Vec<i32>,
    h_ctx_req: Vec<i32>,
    h_ctx_pos: Vec<i32>,
    verify_len: Vec<usize>,
    rag_start: Vec<usize>,
}

fn mark_slot_done_in(done: &mut [bool], b: usize) {
    if b < done.len() {
        done[b] = true;
    }
}

fn abort_all_slots_in(done: &mut [bool]) {
    done.fill(true);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_remaining_budget_caps_to_k_blk_and_cache_cap() {
        assert_eq!(kv_remaining_budget(0, 16, 128), 16);
        assert_eq!(kv_remaining_budget(112, 16, 128), 16);
        assert_eq!(kv_remaining_budget(120, 16, 128), 8);
        assert_eq!(kv_remaining_budget(127, 16, 128), 1);
        assert_eq!(kv_remaining_budget(128, 16, 128), 0);
        assert_eq!(kv_remaining_budget(200, 16, 128), 0);
        assert_eq!(kv_remaining_budget(-1, 16, 128), 0);
    }

    #[test]
    fn slot_kv_exhausted_respects_dspark_and_fixed_k_modes() {
        // DSpark mode: finishes once pos >= cache_cap - 1
        assert!(!is_slot_kv_exhausted(0, 16, 128, true));
        assert!(!is_slot_kv_exhausted(126, 16, 128, true));
        assert!(is_slot_kv_exhausted(127, 16, 128, true));
        assert!(is_slot_kv_exhausted(128, 16, 128, true));
        assert!(is_slot_kv_exhausted(-1, 16, 128, true));

        // Fixed-K mode: finishes once pos + k_blk > cache_cap or pos >= cache_cap - 1
        assert!(!is_slot_kv_exhausted(0, 16, 128, false));
        assert!(!is_slot_kv_exhausted(112, 16, 128, false));
        assert!(is_slot_kv_exhausted(113, 16, 128, false));
        assert!(is_slot_kv_exhausted(127, 16, 128, false));
        assert!(is_slot_kv_exhausted(-1, 16, 128, false));
    }

    #[test]
    fn validate_prefill_bounds_rejects_out_of_range_prompts() {
        assert!(validate_prefill_bounds(0, 4, 1, 128, 128).is_ok());
        assert!(validate_prefill_bounds(3, 4, 127, 128, 128).is_ok());
        // Empty prompt
        assert!(validate_prefill_bounds(0, 4, 0, 128, 128).is_err());
        // prompt_len >= cache_cap must error cleanly
        assert!(validate_prefill_bounds(0, 4, 128, 256, 128).is_err());
        assert!(validate_prefill_bounds(0, 4, 129, 256, 128).is_err());
        // prompt_len > max_m
        assert!(validate_prefill_bounds(0, 4, 65, 64, 128).is_err());
        // slot >= batch_size
        assert!(validate_prefill_bounds(4, 4, 16, 128, 128).is_err());
    }

    #[test]
    fn validate_kv_write_range_guards_all_boundaries() {
        assert!(validate_kv_write_range(0, 4, 0, 128, 128, "test").is_ok());
        assert!(validate_kv_write_range(3, 4, 112, 16, 128, "test").is_ok());
        assert!(validate_kv_write_range(0, 4, 127, 1, 128, "test").is_ok());
        // Out-of-bounds end
        assert!(validate_kv_write_range(0, 4, 113, 16, 128, "test").is_err());
        assert!(validate_kv_write_range(0, 4, 128, 1, 128, "test").is_err());
        // Negative start_pos
        assert!(validate_kv_write_range(0, 4, -1, 1, 128, "test").is_err());
        // Out-of-bounds slot
        assert!(validate_kv_write_range(4, 4, 0, 1, 128, "test").is_err());
    }

    #[test]
    fn swa_window_constant_is_2048() {
        assert_eq!(SWA_WINDOW, 2048);
    }

    #[test]
    fn slot_done_and_abort_all_helpers_clear_active_state() {
        let mut done = vec![false, false, true, false];
        // Out-of-bounds index is a safe no-op.
        mark_slot_done_in(&mut done, 4);
        assert_eq!(done, vec![false, false, true, false]);

        mark_slot_done_in(&mut done, 1);
        assert_eq!(done, vec![false, true, true, false]);
        assert!(done.iter().any(|&d| !d));

        abort_all_slots_in(&mut done);
        assert_eq!(done, vec![true, true, true, true]);
        assert!(!done.iter().any(|&d| !d));
    }

    #[test]
    fn total_cmp_candidate_selection_handles_nans_without_panicking() {
        let mut cands = vec![
            (0.2f32, 0usize),
            (f32::NAN, 1),
            (0.9, 2),
            (-0.0, 3),
            (0.7, 4),
            (f32::NEG_INFINITY, 5),
        ];
        let extra_budget = 3;
        cands.select_nth_unstable_by(extra_budget, |a, b| b.0.total_cmp(&a.0));
        cands.truncate(extra_budget);
        assert_eq!(cands.len(), 3);
        let picked_slots: Vec<usize> = cands.iter().map(|&(_, b)| b).collect();
        assert!(picked_slots.contains(&2));
        assert!(picked_slots.contains(&4));
    }
}
