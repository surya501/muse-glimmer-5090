use crate::cublas_lt::CublasLtNvfp4Engine;
use crate::cuda_ffi::*;
use crate::kernels::PtxKernels;
use crate::sampling::{
    compute_target_probs_bf16, sample_categorical, speculative_verify_one_hot, SamplingParams,
    SlotRng, TokenHistory,
};
use crate::weights::*;
use anyhow::{bail, Result};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::marker::PhantomData;
use std::path::PathBuf;
use std::ptr;
use std::time::Instant;

pub const SWA_WINDOW: i32 = 2048;
#[allow(dead_code)]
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

pub const W4A16_MAX_M: usize = 32;
const W4A16_MAX_SPLIT_K: usize = 8;

/// Runtime bitmask controlled by `MUSE_W4A16_MASK` for hybrid W4A16_NVFP4 routing (`M <= 32`).
/// Defaults to `o_proj` enabled when `MUSE_W4A16_MASK` is unset; set `MUSE_W4A16_MASK=none`
/// (or `""` / `0` / `off`) to disable all W4A16 routing and allocate zero extra VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct W4a16Mask {
    pub o_proj: bool,
    pub qkvg: bool,
    pub draft_fc: bool,
    pub draft_rest: bool,
}

impl Default for W4a16Mask {
    fn default() -> Self {
        Self {
            o_proj: true,
            qkvg: false,
            draft_fc: false,
            draft_rest: false,
        }
    }
}

impl W4a16Mask {
    pub(crate) const fn off() -> Self {
        Self {
            o_proj: false,
            qkvg: false,
            draft_fc: false,
            draft_rest: false,
        }
    }

    pub(crate) fn from_env() -> Result<Self> {
        let val = std::env::var("MUSE_W4A16_MASK").ok();
        Self::parse(val.as_deref())
    }

    pub(crate) fn parse(spec: Option<&str>) -> Result<Self> {
        let Some(spec) = spec else {
            return Ok(Self::default());
        };
        let mut mask = Self::off();
        for raw in spec.split(',') {
            let tok = raw.trim().to_ascii_lowercase();
            if tok.is_empty() {
                continue;
            }
            match tok.as_str() {
                "none" | "off" | "0" | "false" => {}
                "o_proj" => mask.o_proj = true,
                "qkvg" => mask.qkvg = true,
                "draft_fc" => mask.draft_fc = true,
                "draft_rest" => mask.draft_rest = true,
                "meta" => {
                    mask.o_proj = true;
                    mask.qkvg = true;
                    mask.draft_fc = true;
                    mask.draft_rest = true;
                }
                other => bail!(
                    "Unknown MUSE_W4A16_MASK token '{}' (expected comma-separated: o_proj, qkvg, draft_fc, draft_rest, meta, none, off, 0)",
                    other
                ),
            }
        }
        Ok(mask)
    }

    #[inline]
    pub(crate) fn any(self) -> bool {
        self.o_proj || self.qkvg || self.draft_fc || self.draft_rest
    }

    pub(crate) fn format_active(self) -> String {
        let mut parts = Vec::new();
        if self.o_proj {
            parts.push("o_proj");
        }
        if self.qkvg {
            parts.push("qkvg");
        }
        if self.draft_fc {
            parts.push("draft_fc");
        }
        if self.draft_rest {
            parts.push("draft_rest");
        }
        if parts.is_empty() {
            "off".to_string()
        } else {
            parts.join(",")
        }
    }

    /// Maximum FP32 split-K partial-sum scratch bytes needed for the enabled projection classes.
    /// Returns 0 when all flags are off.
    pub(crate) fn max_splitk_scratch_bytes(self) -> usize {
        if !self.any() {
            return 0;
        }
        let mut max_n_sk = 0usize;
        if self.o_proj {
            max_n_sk = max_n_sk.max(D_MODEL * choose_w4a16_split_k(D_MODEL, Q_DIM) as usize);
        }
        if self.qkvg {
            max_n_sk = max_n_sk.max(8704 * choose_w4a16_split_k(8704, D_MODEL) as usize);
        }
        if self.draft_fc {
            max_n_sk = max_n_sk
                .max(D_MODEL * choose_w4a16_split_k(D_MODEL, NUM_CAPTURE * D_MODEL) as usize);
        }
        if self.draft_rest {
            max_n_sk = max_n_sk.max(6144 * choose_w4a16_split_k(6144, D_MODEL) as usize);
            max_n_sk = max_n_sk.max(D_KV_DIM * choose_w4a16_split_k(D_KV_DIM, D_MODEL) as usize);
            max_n_sk = max_n_sk.max(D_MODEL * choose_w4a16_split_k(D_MODEL, Q_DIM) as usize);
            max_n_sk =
                max_n_sk.max((2 * D_MLP) * choose_w4a16_split_k(2 * D_MLP, D_MODEL) as usize);
            max_n_sk = max_n_sk.max(D_MODEL * choose_w4a16_split_k(D_MODEL, D_MLP) as usize);
        }
        W4A16_MAX_M * max_n_sk * std::mem::size_of::<f32>()
    }
}

#[inline]
pub(crate) fn choose_w4a16_split_k(n: usize, k: usize) -> i32 {
    let total_steps = ((k / 128) + 1) / 2;
    let target = if n >= 16384 {
        2
    } else if n <= 2048 || k >= 16384 {
        8
    } else {
        4
    };
    target.min(W4A16_MAX_SPLIT_K).min(total_steps.max(1)).max(1) as i32
}

#[inline]
fn align16(x: usize) -> usize {
    ((x + 15) / 16) * 16
}

/// Lossless power-of-two ring-buffer capacity for Target SWA layers.
///
/// Target Verify writes all `k_blk` speculative tokens `[pos .. pos + k_blk)` into
/// `K_cache`/`V_cache` before attention reads `[pos - SWA_WINDOW + 1 .. pos]`, so the ring
/// must hold at least `SWA_WINDOW + k_blk - 1` slots (rounded up to a power of two for
/// bitmask indexing `pos & (cap - 1)`) to guarantee zero wrap-around overwrite within the
/// active sliding window. Capped to `cache_cap`.
#[inline]
pub(crate) fn target_swa_cache_cap(cache_cap: usize, k_blk: usize) -> usize {
    let min_ring = (SWA_WINDOW as usize)
        .saturating_add(k_blk.saturating_sub(1))
        .next_power_of_two();
    cache_cap.min(min_ring)
}

/// Lossless power-of-two ring-buffer capacity for Draft SWA layers.
///
/// Draft attention reads historical context `[ctx_len - SWA_WINDOW .. ctx_len)` from
/// `d_kcache`/`d_vcache` while keeping the active `k_blk` block in separate `K_blk`/`V_blk`
/// buffers; accepted tokens are written only after attention completes. Thus `SWA_WINDOW`
/// (2048) slots suffice whenever `k_blk <= SWA_WINDOW`. Capped to `cache_cap`.
#[inline]
pub(crate) fn draft_swa_cache_cap(cache_cap: usize, k_blk: usize) -> usize {
    let min_ring = (SWA_WINDOW as usize).max(k_blk).next_power_of_two();
    cache_cap.min(min_ring)
}

/// Per-layer KV cache slot capacity for a Target layer.
#[inline]
pub(crate) fn target_layer_cache_cap(is_swa: bool, cache_cap: usize, k_blk: usize) -> usize {
    if is_swa {
        target_swa_cache_cap(cache_cap, k_blk)
    } else {
        cache_cap
    }
}

/// Total unaligned KV cache bytes across all Target (`n_t_global` Global + `n_t_swa` SWA, 2 KV
/// heads) and Draft (`n_d_layers`, 8 KV heads) layers for `batch_size` streams.
#[inline]
pub(crate) fn kv_cache_total_bytes(
    batch_size: usize,
    cache_cap: usize,
    k_blk: usize,
    n_t_global: usize,
    n_t_swa: usize,
    n_d_layers: usize,
) -> usize {
    let t_swa_cap = target_swa_cache_cap(cache_cap, k_blk);
    let d_swa_cap = draft_swa_cache_cap(cache_cap, k_blk);
    let t_global_kv = batch_size * 2 * cache_cap * HEAD_DIM * 2;
    let t_swa_kv = batch_size * 2 * t_swa_cap * HEAD_DIM * 2;
    let d_kv = batch_size * 8 * d_swa_cap * HEAD_DIM * 2;
    (2 * n_t_global) * t_global_kv + (2 * n_t_swa) * t_swa_kv + (2 * n_d_layers) * d_kv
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
    let end = (start_pos as usize).checked_add(len).ok_or_else(|| {
        anyhow::anyhow!("KV bounds error ({}): slot {} position overflow", ctx, slot)
    })?;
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

fn cuda_graph_enabled_from_val(val: Option<&str>) -> bool {
    match val {
        None => true,
        Some(raw) => !matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
    }
}

fn cuda_graph_enabled() -> bool {
    let val = std::env::var("MUSE_CUDA_GRAPH").ok();
    cuda_graph_enabled_from_val(val.as_deref())
}

fn multi_bucket_enabled_from_val(val: Option<&str>) -> bool {
    match val {
        None => true,
        Some(raw) => !matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
    }
}

fn multi_bucket_enabled() -> bool {
    let val = std::env::var("MUSE_MULTI_BUCKET").ok();
    multi_bucket_enabled_from_val(val.as_deref())
}

fn gpu_sampling_enabled_from_val(val: Option<&str>) -> bool {
    match val {
        None => true,
        Some(raw) => !matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
    }
}

pub(crate) fn gpu_sampling_enabled() -> bool {
    let val = std::env::var("MUSE_GPU_SAMPLING").ok();
    gpu_sampling_enabled_from_val(val.as_deref())
}

/// Returns `true` when `params` can execute natively on the GPU sampling/verification kernel
/// (`temperature > 0`, optional `top_p <= 1.0`, optional `min_p >= 0.0`, no penalties, no `top_k`).
#[inline]
pub(crate) fn can_use_gpu_sampling(params: &SamplingParams) -> bool {
    !params.is_greedy() && params.temperature > 0.0 && !params.has_penalties() && params.top_k == 0
}

const MAX_GRAPH_BUCKETS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct GraphShapeKey {
    pub(crate) b: usize,
    pub(crate) k_blk: usize,
    pub(crate) t_verify: usize,
}

impl GraphShapeKey {
    #[inline]
    pub(crate) fn m_batch(self) -> usize {
        self.b * self.k_blk
    }

    /// True when this bucket executes ragged DSpark verification (`t_verify < b * k_blk`),
    /// or when it is the full-batch bucket of a DSpark-configured engine.
    /// Smaller buckets whose `t_verify == b * k_blk` automatically use the faster Fixed-K path.
    #[inline]
    pub(crate) fn uses_dspark(self, engine_use_dspark: bool, engine_b: usize) -> bool {
        if self.t_verify < self.b * self.k_blk {
            true
        } else if self.b == engine_b {
            engine_use_dspark
        } else {
            false
        }
    }
}

/// Select the smallest safe CUDA Graph bucket covering `active_span` slots without truncating
/// any active slot index.
///
/// Because KV caches (`t_kcache`, `t_vcache`, `d_kcache`, `d_vcache`), `d_pos_per_req`, and
/// `d_anchor_ids` are indexed directly by slot index `b in 0..b_max`, `eff_b` is guaranteed to
/// satisfy `eff_b >= active_span.max(1)` (capped at `b_max`).
pub(crate) fn select_active_bucket(
    active_span: usize,
    b_max: usize,
    k_blk: usize,
    t_max: usize,
) -> GraphShapeKey {
    const CANDIDATES: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
    let b_cap = b_max.max(1);
    let needed = active_span.max(1).min(b_cap);
    let eff_b = CANDIDATES
        .iter()
        .copied()
        .find(|&c| c >= needed)
        .unwrap_or(b_cap)
        .min(b_cap);

    let full_m = b_cap * k_blk;
    let eff_m = eff_b * k_blk;
    let eff_t = if t_max == 0 || t_max >= full_m {
        eff_m
    } else {
        t_max.min(eff_m)
    };

    GraphShapeKey {
        b: eff_b,
        k_blk,
        t_verify: eff_t,
    }
}

struct CapturedGraphs {
    draft: Option<CudaGraphExec>,
    verify: Option<CudaGraphExec>,
    ctx: Option<CudaGraphExec>,
}

impl CapturedGraphs {
    fn empty() -> Self {
        Self {
            draft: None,
            verify: None,
            ctx: None,
        }
    }
}

struct GraphCache {
    buckets: BTreeMap<GraphShapeKey, CapturedGraphs>,
}

impl GraphCache {
    fn empty() -> Self {
        Self {
            buckets: BTreeMap::new(),
        }
    }

    #[inline]
    fn contains(&self, key: &GraphShapeKey) -> bool {
        self.buckets.contains_key(key)
    }

    #[inline]
    fn get(&self, key: &GraphShapeKey) -> Option<&CapturedGraphs> {
        self.buckets.get(key)
    }

    #[cfg(test)]
    #[inline]
    fn len(&self) -> usize {
        self.buckets.len()
    }

    fn insert(&mut self, key: GraphShapeKey, graphs: CapturedGraphs) {
        if self.buckets.len() >= MAX_GRAPH_BUCKETS && !self.buckets.contains_key(&key) {
            if let Some(&evict_key) = self.buckets.keys().next() {
                self.buckets.remove(&evict_key);
            }
        }
        self.buckets.insert(key, graphs);
    }

    fn clear(&mut self) {
        self.buckets.clear();
    }
}

struct GpuSamplingDeviceBufs {
    d_draft_ids: DeviceBuf,
    d_u_accept: DeviceBuf,
    d_u_sample: DeviceBuf,
    d_inv_temp: DeviceBuf,
    d_min_p: DeviceBuf,
    d_top_p: DeviceBuf,
    d_top_k: DeviceBuf,
    d_out_acc: DeviceBuf,
    d_out_tok: DeviceBuf,
    d_out_fb: DeviceBuf,
}

impl GpuSamplingDeviceBufs {
    fn alloc(cap: usize) -> Result<Self> {
        let n = cap.max(1);
        Ok(Self {
            d_draft_ids: DeviceBuf::alloc(n * 4)?,
            d_u_accept: DeviceBuf::alloc(n * 4)?,
            d_u_sample: DeviceBuf::alloc(n * 4)?,
            d_inv_temp: DeviceBuf::alloc(n * 4)?,
            d_min_p: DeviceBuf::alloc(n * 4)?,
            d_top_p: DeviceBuf::alloc(n * 4)?,
            d_top_k: DeviceBuf::alloc(n * 4)?,
            d_out_acc: DeviceBuf::alloc(n * 4)?,
            d_out_tok: DeviceBuf::alloc(n * 4)?,
            d_out_fb: DeviceBuf::alloc(n * 4)?,
        })
    }
}

struct EngineInner {
    b: usize,
    k_blk: usize,
    use_dspark: bool,
    m_batch: usize,
    t_verify: usize,
    max_m: usize,
    cache_cap: usize,
    target_swa_cap: usize,
    draft_swa_cap: usize,
    sm_major: i32,
    sm_minor: i32,
    draft_kv_region_bytes: usize,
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

    w4a16_mask: W4a16Mask,
    buf_w4a16_splitk: Option<DeviceBuf>,
    buf_w4a16_mlp_a: Option<DeviceBuf>,
    buf_w4a16_conv: Option<DeviceBuf>,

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

    graphs: GraphCache,
    tuned_buckets: BTreeSet<GraphShapeKey>,

    ev0: cudaEvent_t,
    ev1: cudaEvent_t,
    ev2: cudaEvent_t,
    ev3: cudaEvent_t,

    cur_pos: Vec<i32>,
    anchor_ids: Vec<i32>,
    generated: Vec<Vec<i32>>,
    done: Vec<bool>,
    slot_sampling: Vec<SamplingParams>,
    slot_rng: Vec<SlotRng>,
    slot_history: Vec<TokenHistory>,
    /// Lazily allocated 1-row GPU sampling buffers for `prefill_slot` (0 VRAM for greedy).
    prefill_gpu_samp: Option<GpuSamplingDeviceBufs>,
}

impl Drop for EngineInner {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                let _ = cudaStreamSynchronize(self.stream);
            }
            // Destroy captured CUDA Graph executables before tearing down cuBLAS/stream.
            self.graphs.clear();
            for ev in [self.ev0, self.ev1, self.ev2, self.ev3] {
                if !ev.is_null() {
                    let _ = cudaEventDestroy(ev);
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
    fn configure_draft_l2_persistence(&self) {
        if let Some(first) = self.d_kcache.first() {
            configure_l2_persistence(
                self.stream,
                self.sm_major,
                self.sm_minor,
                first.as_mut_ptr(),
                self.draft_kv_region_bytes,
            );
        }
    }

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
            1.0,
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

    fn linear_w4a16(
        &self,
        w_ptr: *const Nvfp4Weight,
        x_bf16: *const c_void,
        y_bf16: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        debug_assert!(m <= W4A16_MAX_M);
        let w = unsafe { &*w_ptr };
        let s_swz = w
            .s_swz
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("W4A16 split-K requires swizzled weight scales"))?;
        let p_buf = self
            .buf_w4a16_splitk
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("W4A16 split-K scratch buffer is not allocated"))?;
        let split_k = choose_w4a16_split_k(n, k);
        let total_elems = (m * n) as i32;
        self.kernels.launch_w4a16_nvfp4_splitk_f32(
            self.stream,
            x_bf16,
            w.w.as_ptr(),
            s_swz.as_ptr(),
            p_buf.as_mut_ptr(),
            m as i32,
            n as i32,
            k as i32,
            split_k,
        )?;
        self.kernels.launch_splitk_reduce_bf16(
            self.stream,
            p_buf.as_ptr(),
            w.s2,
            y_bf16,
            total_elems,
            split_k,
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
        // Draft attention only attends to the most recent `draft_swa_cap` context tokens;
        // skipping older prefix rows avoids parallel ring-slot collisions when n_commit > draft_swa_cap.
        let skip = n_commit.saturating_sub(self.draft_swa_cap);
        let n_write = n_commit - skip;
        let write_capture_off = capture_row_off + skip;
        let write_start_pos = start_pos + skip as i32;
        let cap_src = self
            .buf_capture
            .byte_ptr(write_capture_off * NUM_CAPTURE * D_MODEL * 2);
        let d_fc_ptr = &self.weights.d_fc as *const Nvfp4Weight;
        if self.w4a16_mask.draft_fc && n_write <= W4A16_MAX_M {
            self.linear_w4a16(
                d_fc_ptr,
                cap_src,
                self.buf_delta.as_mut_ptr(),
                n_write,
                D_MODEL,
                NUM_CAPTURE * D_MODEL,
            )?;
        } else {
            self.quant_act(cap_src, n_write, NUM_CAPTURE * D_MODEL)?;
            self.linear(
                d_fc_ptr,
                self.buf_delta.as_mut_ptr(),
                n_write,
                D_MODEL,
                NUM_CAPTURE * D_MODEL,
            )?;
        }
        self.kernels.launch_rmsnorm(
            self.stream,
            n_write as i32,
            self.buf_delta.as_ptr(),
            ptr::null_mut(),
            self.weights.d_hnorm.as_ptr(),
            self.buf_ctx_h.as_mut_ptr(),
            D_MODEL as i32,
            RMS_EPS,
        )?;
        let use_w4a16_ctx_kv = self.w4a16_mask.draft_rest && n_write <= W4A16_MAX_M;
        if !use_w4a16_ctx_kv {
            self.quant_act(self.buf_ctx_h.as_ptr(), n_write, D_MODEL)?;
        }
        for l in 0..D_LAYERS {
            let k_proj_ptr = &self.weights.d_layers[l].k_proj as *const Nvfp4Weight;
            let v_proj_ptr = &self.weights.d_layers[l].v_proj as *const Nvfp4Weight;
            if use_w4a16_ctx_kv {
                self.linear_w4a16(
                    k_proj_ptr,
                    self.buf_ctx_h.as_ptr(),
                    self.buf_k.as_mut_ptr(),
                    n_write,
                    D_KV_DIM,
                    D_MODEL,
                )?;
                self.linear_w4a16(
                    v_proj_ptr,
                    self.buf_ctx_h.as_ptr(),
                    self.buf_v.as_mut_ptr(),
                    n_write,
                    D_KV_DIM,
                    D_MODEL,
                )?;
            } else {
                self.linear(
                    k_proj_ptr,
                    self.buf_k.as_mut_ptr(),
                    n_write,
                    D_KV_DIM,
                    D_MODEL,
                )?;
                self.linear(
                    v_proj_ptr,
                    self.buf_v.as_mut_ptr(),
                    n_write,
                    D_KV_DIM,
                    D_MODEL,
                )?;
            }
            let req_byte_off = b * 8 * self.draft_swa_cap * HEAD_DIM * 2;
            self.kernels.launch_qk_norm_rope(
                self.stream,
                (8, n_write as u32, 1),
                ptr::null_mut(),
                self.buf_k.as_mut_ptr(),
                self.buf_v.as_ptr(),
                self.weights.d_layers[l].q_norm.as_ptr(),
                self.weights.d_layers[l].k_norm.as_ptr(),
                self.d_kcache[l].byte_mut_ptr(req_byte_off),
                self.d_vcache[l].byte_mut_ptr(req_byte_off),
                ptr::null(),
                write_start_pos,
                n_write as i32,
                32,
                8,
                self.draft_swa_cap as i32,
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
        if !cfg.cache_cap.is_power_of_two() || cfg.cache_cap < 128 || cfg.cache_cap > (1usize << 30)
        {
            bail!(
                "Invalid configuration: cache_cap ({}) must be a power of two in [128, 2^30]",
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
        let (weights, wt) = match ModelWeights::load_timed(&cfg.target_dir, &cfg.draft_dir) {
            Ok(res) => res,
            Err(e) => {
                let _ = ptx_handle.join();
                return Err(e);
            }
        };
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

        // 4. Allocate Batched KV Caches from a single GPU slab (1 cudaMalloc instead of 114).
        //    100% lossless SWA ring allocation:
        //    - Global Target layers (13) keep full `cache_cap` (13 KiB/tok marginal).
        //    - SWA Target layers (39) allocate only `target_swa_cap` (0 KiB/tok marginal past ring).
        //    - Draft layers (5) allocate only `draft_swa_cap` (0 KiB/tok marginal past ring).
        let target_swa_cap = target_swa_cache_cap(cache_cap, k_blk);
        let draft_swa_cap = draft_swa_cache_cap(cache_cap, k_blk);
        let t_global_kv_bytes = b * 2 * cache_cap * HEAD_DIM * 2;
        let t_swa_kv_bytes = b * 2 * target_swa_cap * HEAD_DIM * 2;
        let d_kv_bytes = b * 8 * draft_swa_cap * HEAD_DIM * 2;
        let n_t_swa = weights.t_layers.iter().filter(|layer| layer.is_swa).count();
        let n_t_global = T_LAYERS - n_t_swa;
        let draft_kv_region_bytes = (2 * D_LAYERS) * DeviceArena::align_up(d_kv_bytes);
        let kv_arena_bytes = (2 * n_t_global) * DeviceArena::align_up(t_global_kv_bytes)
            + (2 * n_t_swa) * DeviceArena::align_up(t_swa_kv_bytes)
            + draft_kv_region_bytes;
        let mut kv_arena = DeviceArena::new(kv_arena_bytes)?;
        cuda_check(
            unsafe { cudaMemset(kv_arena.base_ptr() as *mut c_void, 0, kv_arena_bytes) },
            "zero kv arena",
        )?;

        let mut t_kcache = Vec::with_capacity(T_LAYERS);
        let mut t_vcache = Vec::with_capacity(T_LAYERS);
        for l in 0..T_LAYERS {
            let t_kv_bytes = if weights.t_layers[l].is_swa {
                t_swa_kv_bytes
            } else {
                t_global_kv_bytes
            };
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

        // Optional W4A16_NVFP4 split-K scratch buffers (allocated only when mask is enabled)
        let w4a16_mask = W4a16Mask::from_env()?;
        let w4a16_splitk_bytes = w4a16_mask.max_splitk_scratch_bytes();
        let buf_w4a16_splitk = if w4a16_splitk_bytes > 0 {
            Some(DeviceBuf::alloc(w4a16_splitk_bytes)?)
        } else {
            None
        };
        let buf_w4a16_mlp_a = if w4a16_mask.draft_rest {
            Some(DeviceBuf::alloc(W4A16_MAX_M * D_MLP * 2)?)
        } else {
            None
        };
        let buf_w4a16_conv = if w4a16_mask.draft_rest {
            Some(DeviceBuf::alloc(W4A16_MAX_M * D_MODEL * 2)?)
        } else {
            None
        };
        if w4a16_mask.any() {
            let extra_bytes = w4a16_splitk_bytes
                + if w4a16_mask.draft_rest {
                    W4A16_MAX_M * (D_MLP + D_MODEL) * 2
                } else {
                    0
                };
            eprintln!(
                "[w4a16] MUSE_W4A16_MASK={} (max_m={}, scratch={:.2} MiB)",
                w4a16_mask.format_active(),
                W4A16_MAX_M,
                extra_bytes as f64 / (1024.0 * 1024.0),
            );
        }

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
        cublas_check(
            unsafe { cublasSetStream_v2(cublas, stream) },
            "cublasSetStream",
        )?;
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
                target_swa_cap,
                draft_swa_cap,
                sm_major: major,
                sm_minor: minor,
                draft_kv_region_bytes,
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
                w4a16_mask,
                buf_w4a16_splitk,
                buf_w4a16_mlp_a,
                buf_w4a16_conv,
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
                graphs: GraphCache::empty(),
                tuned_buckets: BTreeSet::new(),
                ev0,
                ev1,
                ev2,
                ev3,
                cur_pos: vec![0; b],
                anchor_ids: vec![0; b],
                generated: vec![Vec::new(); b],
                done: vec![false; b],
                slot_sampling: vec![SamplingParams::default(); b],
                slot_rng: (0..b).map(|_| SlotRng::new(None)).collect(),
                slot_history: vec![TokenHistory::new(); b],
                prefill_gpu_samp: None,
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
        let full_key = self.inner.graph_shape_key();
        self.inner.autotune_for_bucket(full_key)?;
        self.inner.tuned_buckets.insert(full_key);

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
        sampling: SamplingParams,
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
        let use_w4a16_qkvg = self.w4a16_mask.qkvg && p <= W4A16_MAX_M;
        let use_w4a16_o = self.w4a16_mask.o_proj && p <= W4A16_MAX_M;
        if !use_w4a16_qkvg {
            self.quant_act(self.buf_norm.as_ptr(), p, D_MODEL)?;
        }

        let mut cap_idx = 0usize;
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
            let layer_cap = if is_swa {
                self.target_swa_cap
            } else {
                cache_cap
            };
            let t_req_byte_off = b * 2 * layer_cap * HEAD_DIM * 2;
            let s_v_ratio = self.weights.t_layers[l].s_v_ratio;
            let s_gate_ratio = self.weights.t_layers[l].s_gate_ratio;
            let s_up_ratio = self.weights.t_layers[l].s_up_ratio;

            let qkvg_ptr = &self.weights.t_layers[l].qkvg_proj as *const Nvfp4Weight;
            let o_ptr = &self.weights.t_layers[l].o_proj as *const Nvfp4Weight;
            let gu_ptr = &self.weights.t_layers[l].mlp_gu_proj as *const Nvfp4Weight;
            let md_ptr = &self.weights.t_layers[l].mlp_down as *const Nvfp4Weight;

            if use_w4a16_qkvg {
                self.linear_w4a16(
                    qkvg_ptr,
                    self.buf_norm.as_ptr(),
                    self.buf_qkvg.as_mut_ptr(),
                    p,
                    8704,
                    D_MODEL,
                )?;
            } else {
                self.linear(qkvg_ptr, self.buf_qkvg.as_mut_ptr(), p, 8704, D_MODEL)?;
            }
            // If a prefill prompt exceeds an SWA layer's ring capacity, chunk KV write + attention
            // so later tokens never overwrite ring slots still needed by earlier tokens in the window.
            let max_chunk = if is_swa && p > layer_cap {
                layer_cap
                    .saturating_sub(SWA_WINDOW as usize)
                    .saturating_add(1)
                    .max(1)
            } else {
                p
            };
            let mut off = 0usize;
            while off < p {
                let chunk = (p - off).min(max_chunk);
                self.kernels.launch_target_fused_qkvg_rope_write(
                    stream,
                    self.buf_qkvg.byte_ptr(off * 8704 * 2),
                    self.buf_q.as_mut_ptr(),
                    self.buf_gate.as_mut_ptr(),
                    self.t_kcache[l].byte_mut_ptr(t_req_byte_off),
                    self.t_vcache[l].byte_mut_ptr(t_req_byte_off),
                    ptr::null(),
                    off as i32,
                    chunk as i32,
                    layer_cap as i32,
                    if is_swa { 1 } else { 0 },
                    QK_SCALE,
                    s_v_ratio,
                    s_gate_ratio,
                    RMS_EPS,
                    ROPE_THETA,
                )?;
                self.kernels.launch_target_causal_gqa_gated(
                    stream,
                    chunk as i32,
                    self.buf_q.as_ptr(),
                    self.t_kcache[l].byte_ptr(t_req_byte_off),
                    self.t_vcache[l].byte_ptr(t_req_byte_off),
                    self.buf_gate.as_ptr(),
                    self.buf_attn_o.byte_mut_ptr(off * Q_DIM * 2),
                    ptr::null(),
                    off as i32,
                    chunk as i32,
                    layer_cap as i32,
                    if is_swa { SWA_WINDOW } else { 0 },
                )?;
                off += chunk;
            }
            if use_w4a16_o {
                self.linear_w4a16(
                    o_ptr,
                    self.buf_attn_o.as_ptr(),
                    self.buf_delta.as_mut_ptr(),
                    p,
                    D_MODEL,
                    Q_DIM,
                )?;
            } else {
                self.quant_act(self.buf_attn_o.as_ptr(), p, Q_DIM)?;
                self.linear(o_ptr, self.buf_delta.as_mut_ptr(), p, D_MODEL, Q_DIM)?;
            }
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
                1.0 / self.weights.t_layers[l].mlp_gu_proj.x_s2,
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
                1.0 / self.weights.t_layers[l].mlp_down.x_s2,
            )?;
            self.linear(md_ptr, self.buf_delta.as_mut_ptr(), p, D_MODEL, D_MLP)?;

            if l + 1 < T_LAYERS {
                if use_w4a16_qkvg {
                    self.kernels.launch_target_fused_post_pre_bf16(
                        stream,
                        self.buf_delta.as_ptr(),
                        self.weights.t_layers[l].post_ffn_ln.as_ptr(),
                        self.buf_x.as_mut_ptr(),
                        self.weights.t_layers[l + 1].input_ln.as_ptr(),
                        self.buf_norm.as_mut_ptr(),
                        p as i32,
                        POST_EPS,
                        RMS_EPS,
                        1.0,
                    )?;
                } else {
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
                        1.0 / self.weights.t_layers[l + 1].qkvg_proj.x_s2,
                    )?;
                }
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

        self.slot_sampling[b] = sampling;
        self.slot_history[b].clear();
        let tok0 = if self.slot_sampling[b].is_greedy() {
            // Zero-overhead greedy fast path: GPU argmax -> 4-byte D2H copy.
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
            tok0
        } else if gpu_sampling_enabled() && can_use_gpu_sampling(&self.slot_sampling[b]) {
            // Native GPU sampling fast path: 0 bytes of `buf_logits` copied D2H unless fallback triggers.
            self.slot_rng[b] = SlotRng::new(self.slot_sampling[b].seed);
            self.append_draft_ctx_req(b, 0, p, 0)?;

            let saved_rng = self.slot_rng[b].clone();
            let draft_id: i32 = -1;
            let u_accept: f32 = 1.0;
            let u_sample: f32 = self.slot_rng[b].next_f32();
            let inv_temp: f32 = 1.0 / self.slot_sampling[b].temperature;
            let min_p: f32 = self.slot_sampling[b].min_p;
            let top_p: f32 = self.slot_sampling[b].top_p;
            let top_k: i32 = 0;

            if self.prefill_gpu_samp.is_none() {
                self.prefill_gpu_samp = Some(GpuSamplingDeviceBufs::alloc(1)?);
            }
            let gbuf = self.prefill_gpu_samp.as_mut().unwrap();
            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        gbuf.d_draft_ids.as_mut_ptr(),
                        &draft_id as *const i32 as *const c_void,
                        4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "prefill samp draft_id",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        gbuf.d_u_accept.as_mut_ptr(),
                        &u_accept as *const f32 as *const c_void,
                        4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "prefill samp u_accept",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        gbuf.d_u_sample.as_mut_ptr(),
                        &u_sample as *const f32 as *const c_void,
                        4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "prefill samp u_sample",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        gbuf.d_inv_temp.as_mut_ptr(),
                        &inv_temp as *const f32 as *const c_void,
                        4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "prefill samp inv_temp",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        gbuf.d_min_p.as_mut_ptr(),
                        &min_p as *const f32 as *const c_void,
                        4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "prefill samp min_p",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        gbuf.d_top_p.as_mut_ptr(),
                        &top_p as *const f32 as *const c_void,
                        4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "prefill samp top_p",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        gbuf.d_top_k.as_mut_ptr(),
                        &top_k as *const i32 as *const c_void,
                        4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "prefill samp top_k",
                )?;
            }
            self.kernels.launch_sample_verify_row_bf16(
                stream,
                1,
                self.buf_logits.as_ptr(),
                gbuf.d_draft_ids.as_ptr(),
                gbuf.d_u_accept.as_ptr(),
                gbuf.d_u_sample.as_ptr(),
                gbuf.d_inv_temp.as_ptr(),
                gbuf.d_min_p.as_ptr(),
                gbuf.d_top_p.as_ptr(),
                gbuf.d_top_k.as_ptr(),
                gbuf.d_out_acc.as_mut_ptr(),
                gbuf.d_out_tok.as_mut_ptr(),
                gbuf.d_out_fb.as_mut_ptr(),
                VOCAB_SIZE as i32,
            )?;

            let mut out_tok: i32 = 0;
            let mut out_fb: i32 = 0;
            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        &mut out_tok as *mut i32 as *mut c_void,
                        gbuf.d_out_tok.as_ptr(),
                        4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "prefill samp read out_tok",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        &mut out_fb as *mut i32 as *mut c_void,
                        gbuf.d_out_fb.as_ptr(),
                        4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "prefill samp read out_fb",
                )?;
                cuda_check(cudaStreamSynchronize(stream), "prefill samp sync")?;
            }

            if out_fb == 0 {
                out_tok
            } else {
                // Rare GPU fallback: restore RNG and run host BF16 sampling.
                self.slot_rng[b] = saved_rng;
                let mut h_logits_bf16 = vec![0u16; VOCAB_SIZE];
                cuda_check(
                    unsafe {
                        cudaMemcpyAsync(
                            h_logits_bf16.as_mut_ptr() as *mut c_void,
                            self.buf_logits.as_ptr(),
                            VOCAB_SIZE * 2,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            stream,
                        )
                    },
                    "prefill read logits_bf16 fallback",
                )?;
                cuda_check(
                    unsafe { cudaStreamSynchronize(stream) },
                    "prefill sync fallback",
                )?;

                let mut probs = Vec::with_capacity(VOCAB_SIZE);
                compute_target_probs_bf16(
                    &h_logits_bf16,
                    &self.slot_sampling[b],
                    &self.slot_history[b],
                    &mut probs,
                );
                sample_categorical(&probs, self.slot_rng[b].next_f32())
            }
        } else {
            // Non-greedy / penalized path: copy row 0 BF16 logits D2H and sample on host.
            self.slot_rng[b] = SlotRng::new(self.slot_sampling[b].seed);
            if self.slot_sampling[b].has_penalties() {
                self.slot_history[b].record_slice(prompt);
            }

            self.append_draft_ctx_req(b, 0, p, 0)?;

            let mut h_logits_bf16 = vec![0u16; VOCAB_SIZE];
            cuda_check(
                unsafe {
                    cudaMemcpyAsync(
                        h_logits_bf16.as_mut_ptr() as *mut c_void,
                        self.buf_logits.as_ptr(),
                        VOCAB_SIZE * 2,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    )
                },
                "prefill read logits_bf16",
            )?;
            cuda_check(unsafe { cudaStreamSynchronize(stream) }, "prefill sync")?;

            let mut probs = Vec::with_capacity(VOCAB_SIZE);
            compute_target_probs_bf16(
                &h_logits_bf16,
                &self.slot_sampling[b],
                &self.slot_history[b],
                &mut probs,
            );
            let tok0 = sample_categorical(&probs, self.slot_rng[b].next_f32());
            if max_new_tokens > 0 && self.slot_sampling[b].has_penalties() {
                self.slot_history[b].record_token(tok0);
            }
            tok0
        };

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
        if self.done[b] {
            reset_slot_sampling_in(&mut self.slot_sampling, &mut self.slot_history, b);
        }
        Ok(tok0)
    }

    /// Enqueue GPU sampling/verification for a single slot's contiguous verify rows
    /// `[v_base .. v_base + rows)` on `self.stream`.
    /// When `draft_on_device` is `false` (DSpark), `scratch.h_draft` is already on host and
    /// uploaded H2D; when `true` (Fixed-K), `d_draft_ids[d_base + 1 .. d_base + rows]` is copied
    /// D2D directly on GPU and only the bonus `-1` is uploaded H2D (zero extra syncs).
    #[allow(clippy::too_many_arguments)]
    fn enqueue_gpu_sample_slot(
        &mut self,
        scratch: &mut ServeScratch,
        b: usize,
        d_base: usize,
        v_base: usize,
        rows: usize,
        draft_on_device: bool,
    ) -> Result<SlotRng> {
        let saved_rng = self.slot_rng[b].clone();
        let params = &self.slot_sampling[b];
        let inv_temp = 1.0 / params.temperature;
        let min_p = params.min_p;
        let top_p = params.top_p;
        for i in 0..rows {
            let idx = v_base + i;
            let is_bonus = i + 1 == rows;
            if !draft_on_device {
                scratch.h_samp_draft_ids[idx] = if is_bonus {
                    -1
                } else {
                    scratch.h_draft[d_base + i + 1]
                };
            }
            scratch.h_samp_u_accept[idx] = if is_bonus {
                1.0
            } else {
                self.slot_rng[b].next_f32()
            };
            scratch.h_samp_u_sample[idx] = self.slot_rng[b].next_f32();
            scratch.h_samp_inv_temp[idx] = inv_temp;
            scratch.h_samp_min_p[idx] = min_p;
            scratch.h_samp_top_p[idx] = top_p;
            scratch.h_samp_top_k[idx] = 0;
        }
        if draft_on_device {
            scratch.h_samp_draft_ids[v_base + rows - 1] = -1;
        }

        let stream = self.stream;
        let off_bytes = v_base * 4;
        let n_bytes = rows * 4;
        let d_draft_ids = scratch.d_samp_draft_ids.as_ref().unwrap();
        let d_u_accept = scratch.d_samp_u_accept.as_ref().unwrap();
        let d_u_sample = scratch.d_samp_u_sample.as_ref().unwrap();
        let d_inv_temp = scratch.d_samp_inv_temp.as_ref().unwrap();
        let d_min_p = scratch.d_samp_min_p.as_ref().unwrap();
        let d_top_p = scratch.d_samp_top_p.as_ref().unwrap();
        let d_top_k = scratch.d_samp_top_k.as_ref().unwrap();
        let d_out_acc = scratch.d_samp_out_acc.as_ref().unwrap();
        let d_out_tok = scratch.d_samp_out_tok.as_ref().unwrap();
        let d_out_fb = scratch.d_samp_out_fb.as_ref().unwrap();

        unsafe {
            if draft_on_device {
                if rows > 1 {
                    cuda_check(
                        cudaMemcpyAsync(
                            d_draft_ids.byte_mut_ptr(off_bytes),
                            self.d_draft_ids.byte_ptr((d_base + 1) * 4),
                            (rows - 1) * 4,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        ),
                        "serve samp copy draft_ids d2d",
                    )?;
                }
                cuda_check(
                    cudaMemcpyAsync(
                        d_draft_ids.byte_mut_ptr((v_base + rows - 1) * 4),
                        scratch.h_samp_draft_ids[v_base + rows - 1..].as_ptr() as *const c_void,
                        4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "serve samp copy bonus draft_id",
                )?;
            } else {
                cuda_check(
                    cudaMemcpyAsync(
                        d_draft_ids.byte_mut_ptr(off_bytes),
                        scratch.h_samp_draft_ids[v_base..].as_ptr() as *const c_void,
                        n_bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "serve samp copy draft_ids",
                )?;
            }
            cuda_check(
                cudaMemcpyAsync(
                    d_u_accept.byte_mut_ptr(off_bytes),
                    scratch.h_samp_u_accept[v_base..].as_ptr() as *const c_void,
                    n_bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve samp copy u_accept",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    d_u_sample.byte_mut_ptr(off_bytes),
                    scratch.h_samp_u_sample[v_base..].as_ptr() as *const c_void,
                    n_bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve samp copy u_sample",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    d_inv_temp.byte_mut_ptr(off_bytes),
                    scratch.h_samp_inv_temp[v_base..].as_ptr() as *const c_void,
                    n_bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve samp copy inv_temp",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    d_min_p.byte_mut_ptr(off_bytes),
                    scratch.h_samp_min_p[v_base..].as_ptr() as *const c_void,
                    n_bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve samp copy min_p",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    d_top_p.byte_mut_ptr(off_bytes),
                    scratch.h_samp_top_p[v_base..].as_ptr() as *const c_void,
                    n_bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve samp copy top_p",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    d_top_k.byte_mut_ptr(off_bytes),
                    scratch.h_samp_top_k[v_base..].as_ptr() as *const c_void,
                    n_bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve samp copy top_k",
            )?;
        }

        self.kernels.launch_sample_verify_row_bf16(
            stream,
            rows as i32,
            self.buf_logits.byte_ptr(v_base * VOCAB_SIZE * 2),
            d_draft_ids.byte_ptr(off_bytes),
            d_u_accept.byte_ptr(off_bytes),
            d_u_sample.byte_ptr(off_bytes),
            d_inv_temp.byte_ptr(off_bytes),
            d_min_p.byte_ptr(off_bytes),
            d_top_p.byte_ptr(off_bytes),
            d_top_k.byte_ptr(off_bytes),
            d_out_acc.byte_mut_ptr(off_bytes),
            d_out_tok.byte_mut_ptr(off_bytes),
            d_out_fb.byte_mut_ptr(off_bytes),
            VOCAB_SIZE as i32,
        )?;

        unsafe {
            cuda_check(
                cudaMemcpyAsync(
                    scratch.h_samp_out_acc[v_base..].as_mut_ptr() as *mut c_void,
                    d_out_acc.byte_ptr(off_bytes),
                    n_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream,
                ),
                "serve samp read out_acc",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    scratch.h_samp_out_tok[v_base..].as_mut_ptr() as *mut c_void,
                    d_out_tok.byte_ptr(off_bytes),
                    n_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream,
                ),
                "serve samp read out_tok",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    scratch.h_samp_out_fb[v_base..].as_mut_ptr() as *mut c_void,
                    d_out_fb.byte_ptr(off_bytes),
                    n_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream,
                ),
                "serve samp read out_fb",
            )?;
        }
        Ok(saved_rng)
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
            self.inner.slot_sampling[b] = SamplingParams::default();
            self.inner.slot_history[b].clear();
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
            self.inner.prefill_slot(
                b,
                prompt,
                eos_ids,
                max_new_tokens,
                SamplingParams::default(),
            )?;
        }
        self.inner.prefill_tokens = pre_toks;
        self.inner.prefill_ms = t_pre0.elapsed().as_secs_f64() * 1e3;

        Ok(Engine {
            inner: self.inner,
            _state: PhantomData,
        })
    }
}

impl EngineInner {
    #[inline]
    fn graph_shape_key(&self) -> GraphShapeKey {
        GraphShapeKey {
            b: self.b,
            k_blk: self.k_blk,
            t_verify: self.t_verify,
        }
    }

    /// Autotune all cuBLASLt NVFP4 `(m, n, k)` plans required for `bucket`'s Draft (`b * k_blk`)
    /// and Verify/Ctx (`t_verify`) shapes. Already-cached shapes hit the disk/in-memory cache
    /// immediately.
    fn autotune_for_bucket(&mut self, bucket: GraphShapeKey) -> Result<()> {
        let m_draft_pad = align16(bucket.m_batch()) as i32;
        let m_ver_pad = align16(bucket.t_verify) as i32;
        let tx = self.buf_x_fp4.as_ptr();
        let txs = self.buf_x_scale_swz.as_ptr();
        let stream = self.stream;

        let w_qkvg: Vec<&Nvfp4Weight> = (0..8)
            .map(|l| &self.weights.t_layers[l].qkvg_proj)
            .collect();
        let w_o: Vec<&Nvfp4Weight> = (0..8).map(|l| &self.weights.t_layers[l].o_proj).collect();
        let w_gu: Vec<&Nvfp4Weight> = (0..8)
            .map(|l| &self.weights.t_layers[l].mlp_gu_proj)
            .collect();
        let w_md: Vec<&Nvfp4Weight> = (0..8).map(|l| &self.weights.t_layers[l].mlp_down).collect();
        let w_dqkv: Vec<&Nvfp4Weight> = (0..D_LAYERS)
            .map(|l| &self.weights.d_layers[l].qkv_proj)
            .collect();
        let w_dk: Vec<&Nvfp4Weight> = (0..D_LAYERS)
            .map(|l| &self.weights.d_layers[l].k_proj)
            .collect();
        let w_fc = [&self.weights.d_fc];
        let w_lm = [&self.weights.lm_head_w];

        let qkvg_y = self.buf_qkvg.as_mut_ptr();
        let delta_y = self.buf_delta.as_mut_ptr();
        let mlp_gu_y = self.buf_mlp_gu.as_mut_ptr();
        let logits_y = self.buf_logits.as_mut_ptr();
        let k_y = self.buf_k.as_mut_ptr();

        self.lt.tune_plan(
            m_draft_pad,
            6144,
            D_MODEL as i32,
            &w_dqkv,
            tx,
            txs,
            qkvg_y,
            stream,
        )?;
        self.lt.tune_plan(
            m_draft_pad,
            D_MODEL as i32,
            Q_DIM as i32,
            &w_o,
            tx,
            txs,
            delta_y,
            stream,
        )?;
        self.lt.tune_plan(
            m_draft_pad,
            (2 * D_MLP) as i32,
            D_MODEL as i32,
            &w_gu,
            tx,
            txs,
            mlp_gu_y,
            stream,
        )?;
        self.lt.tune_plan(
            m_draft_pad,
            D_MODEL as i32,
            D_MLP as i32,
            &w_md,
            tx,
            txs,
            delta_y,
            stream,
        )?;
        self.lt.tune_plan(
            m_draft_pad,
            VOCAB_SIZE as i32,
            D_MODEL as i32,
            &w_lm,
            tx,
            txs,
            logits_y,
            stream,
        )?;

        self.lt.tune_plan(
            m_ver_pad,
            8704,
            D_MODEL as i32,
            &w_qkvg,
            tx,
            txs,
            qkvg_y,
            stream,
        )?;
        self.lt.tune_plan(
            m_ver_pad,
            D_MODEL as i32,
            Q_DIM as i32,
            &w_o,
            tx,
            txs,
            delta_y,
            stream,
        )?;
        self.lt.tune_plan(
            m_ver_pad,
            (2 * D_MLP) as i32,
            D_MODEL as i32,
            &w_gu,
            tx,
            txs,
            mlp_gu_y,
            stream,
        )?;
        self.lt.tune_plan(
            m_ver_pad,
            D_MODEL as i32,
            D_MLP as i32,
            &w_md,
            tx,
            txs,
            delta_y,
            stream,
        )?;
        self.lt.tune_plan(
            m_ver_pad,
            VOCAB_SIZE as i32,
            D_MODEL as i32,
            &w_lm,
            tx,
            txs,
            logits_y,
            stream,
        )?;
        self.lt.tune_plan(
            m_ver_pad,
            D_MODEL as i32,
            (NUM_CAPTURE * D_MODEL) as i32,
            &w_fc,
            tx,
            txs,
            delta_y,
            stream,
        )?;
        self.lt.tune_plan(
            m_ver_pad,
            D_KV_DIM as i32,
            D_MODEL as i32,
            &w_dk,
            tx,
            txs,
            k_y,
            stream,
        )?;

        Ok(())
    }

    /// Warm up cuBLAS BF16 GEMM internal state on transient scratch buffers before stream capture
    /// so lazy handle/workspace initialization never occurs inside a capture region.
    fn warmup_cublas_for_capture(&self, m_batch: usize) -> Result<()> {
        let m_batch = m_batch as i32;
        launch_bf16_gemm(
            self.cublas,
            self.buf_norm.as_ptr(),
            self.weights.d_layers[0].attn_conv_proj.as_ptr(),
            self.buf_conv_coeff.as_mut_ptr(),
            m_batch,
            CONV_PROJ_N,
            D_MODEL as i32,
        )?;
        launch_bf16_gemm(
            self.cublas,
            self.buf_norm.as_ptr(),
            self.weights.sel_proj.as_ptr(),
            self.buf_sel_proj.as_mut_ptr(),
            m_batch,
            SEL_RANK,
            D_MODEL as i32,
        )?;
        cuda_check(
            unsafe { cudaStreamSynchronize(self.stream) },
            "warmup cublas before graph capture",
        )
    }

    /// Enqueue Draft (5L + lm_head + topk16 + selector) kernels onto `self.stream` for `bucket`.
    /// All per-round varying state (`d_blk_ids`, `d_pos_per_req`, `d_anchor_ids`) is device-resident;
    /// every host scalar argument (`b`, `k_blk`, `m_batch`, `m_pad`, `draft_swa_cap`) is round-invariant.
    fn enqueue_draft(&mut self, bucket: GraphShapeKey) -> Result<()> {
        let stream = self.stream;
        let b = bucket.b as i32;
        let k_blk = bucket.k_blk as i32;
        let m_batch = bucket.m_batch();
        let m_pad = align16(m_batch);
        let draft_swa_cap = self.draft_swa_cap as i32;
        let use_dspark = bucket.uses_dspark(self.use_dspark, self.b);

        self.kernels.launch_embed_rmsnorm(
            stream,
            self.d_blk_ids.as_ptr(),
            self.weights.embed_w.w.as_ptr(),
            self.weights.embed_w.s.as_ref().unwrap().as_ptr(),
            self.weights.embed_w.s2,
            self.weights.d_layers[0].input_ln.as_ptr(),
            self.buf_x.as_mut_ptr(),
            self.buf_norm.as_mut_ptr(),
            m_batch as i32,
            RMS_EPS,
        )?;

        let use_w4a16_draft_rest = self.w4a16_mask.draft_rest && m_batch <= W4A16_MAX_M;

        for l in 0..D_LAYERS {
            launch_bf16_gemm(
                self.cublas,
                self.buf_norm.as_ptr(),
                self.weights.d_layers[l].attn_conv_proj.as_ptr(),
                self.buf_conv_coeff.as_mut_ptr(),
                m_batch as i32,
                CONV_PROJ_N,
                D_MODEL as i32,
            )?;

            let qkv_ptr = &self.weights.d_layers[l].qkv_proj as *const Nvfp4Weight;
            let o_ptr = &self.weights.d_layers[l].o_proj as *const Nvfp4Weight;
            let gu_ptr = &self.weights.d_layers[l].mlp_gu_proj as *const Nvfp4Weight;
            let md_ptr = &self.weights.d_layers[l].mlp_down as *const Nvfp4Weight;
            let s_v_ratio = self.weights.d_layers[l].s_v_ratio;
            let s_up_ratio = self.weights.d_layers[l].s_up_ratio;

            if use_w4a16_draft_rest {
                let conv_ptr = self
                    .buf_w4a16_conv
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("W4A16 conv scratch buffer not allocated"))?
                    .as_mut_ptr();
                self.kernels.launch_grouped_conv_batched(
                    stream,
                    self.buf_norm.as_ptr(),
                    self.weights.d_layers[l].attn_conv_base.as_ptr(),
                    self.buf_conv_coeff.as_ptr(),
                    conv_ptr,
                    b,
                    k_blk,
                    D_MODEL as i32,
                    CONV_GROUPS,
                    0,
                )?;
                self.linear_w4a16(
                    qkv_ptr,
                    conv_ptr as *const c_void,
                    self.buf_qkvg.as_mut_ptr(),
                    m_batch,
                    6144,
                    D_MODEL,
                )?;
            } else {
                self.kernels.launch_grouped_conv_quant_nvfp4(
                    stream,
                    self.buf_norm.as_ptr(),
                    self.weights.d_layers[l].attn_conv_base.as_ptr(),
                    self.buf_conv_coeff.as_ptr(),
                    self.buf_x_fp4.as_mut_ptr(),
                    self.buf_x_scale_swz.as_mut_ptr(),
                    m_batch as i32,
                    m_pad as i32,
                    k_blk,
                )?;
                self.linear(qkv_ptr, self.buf_qkvg.as_mut_ptr(), m_batch, 6144, D_MODEL)?;
            }
            self.kernels.launch_fused_qkv_norm_rope_batched(
                stream,
                self.buf_qkvg.as_ptr(),
                self.buf_q.as_mut_ptr(),
                self.buf_k.as_mut_ptr(),
                self.buf_v.as_mut_ptr(),
                self.weights.d_layers[l].q_norm.as_ptr(),
                self.weights.d_layers[l].k_norm.as_ptr(),
                self.d_pos_per_req.as_ptr(),
                b,
                k_blk,
                s_v_ratio,
                RMS_EPS,
                ROPE_THETA,
            )?;
            if use_w4a16_draft_rest {
                self.kernels.launch_noncausal_gqa_attn_batched(
                    stream,
                    self.buf_q.as_ptr(),
                    self.buf_k.as_ptr(),
                    self.buf_v.as_ptr(),
                    self.d_kcache[l].as_ptr(),
                    self.d_vcache[l].as_ptr(),
                    self.buf_attn_o.as_mut_ptr(),
                    self.d_pos_per_req.as_ptr(),
                    b,
                    k_blk,
                    draft_swa_cap,
                    SWA_WINDOW,
                )?;
                self.linear_w4a16(
                    o_ptr,
                    self.buf_attn_o.as_ptr(),
                    self.buf_delta.as_mut_ptr(),
                    m_batch,
                    D_MODEL,
                    Q_DIM,
                )?;
            } else {
                self.kernels.launch_noncausal_gqa_attn_quant_nvfp4(
                    stream,
                    self.buf_q.as_ptr(),
                    self.buf_k.as_ptr(),
                    self.buf_v.as_ptr(),
                    self.d_kcache[l].as_ptr(),
                    self.d_vcache[l].as_ptr(),
                    self.buf_x_fp4.as_mut_ptr(),
                    self.buf_x_scale_swz.as_mut_ptr(),
                    self.d_pos_per_req.as_ptr(),
                    b,
                    k_blk,
                    m_pad as i32,
                    draft_swa_cap,
                    SWA_WINDOW,
                )?;
                self.linear(o_ptr, self.buf_delta.as_mut_ptr(), m_batch, D_MODEL, Q_DIM)?;
            }
            self.kernels.launch_grouped_conv_res_rmsnorm(
                stream,
                self.buf_delta.as_ptr(),
                self.weights.d_layers[l].attn_conv_base.as_ptr(),
                self.buf_conv_coeff.as_ptr(),
                self.buf_x.as_mut_ptr(),
                self.weights.d_layers[l].post_attn_ln.as_ptr(),
                self.buf_norm.as_mut_ptr(),
                m_batch as i32,
                k_blk,
                RMS_EPS,
            )?;
            launch_bf16_gemm(
                self.cublas,
                self.buf_norm.as_ptr(),
                self.weights.d_layers[l].mlp_conv_proj.as_ptr(),
                self.buf_conv_coeff.as_mut_ptr(),
                m_batch as i32,
                CONV_PROJ_N,
                D_MODEL as i32,
            )?;
            if use_w4a16_draft_rest {
                let conv_ptr = self
                    .buf_w4a16_conv
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("W4A16 conv scratch buffer not allocated"))?
                    .as_mut_ptr();
                self.kernels.launch_grouped_conv_batched(
                    stream,
                    self.buf_norm.as_ptr(),
                    self.weights.d_layers[l].mlp_conv_base.as_ptr(),
                    self.buf_conv_coeff.as_ptr(),
                    conv_ptr,
                    b,
                    k_blk,
                    D_MODEL as i32,
                    CONV_GROUPS,
                    0,
                )?;
                self.linear_w4a16(
                    gu_ptr,
                    conv_ptr as *const c_void,
                    self.buf_mlp_gu.as_mut_ptr(),
                    m_batch,
                    2 * D_MLP,
                    D_MODEL,
                )?;
                let mlp_a_ptr = self
                    .buf_w4a16_mlp_a
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("W4A16 MLP scratch buffer not allocated"))?
                    .as_mut_ptr();
                self.kernels.launch_silu_mul_bf16(
                    stream,
                    self.buf_mlp_gu.as_ptr(),
                    mlp_a_ptr,
                    m_batch as i32,
                    D_MLP as i32,
                    s_up_ratio,
                )?;
                self.linear_w4a16(
                    md_ptr,
                    mlp_a_ptr as *const c_void,
                    self.buf_delta.as_mut_ptr(),
                    m_batch,
                    D_MODEL,
                    D_MLP,
                )?;
            } else {
                self.kernels.launch_grouped_conv_quant_nvfp4(
                    stream,
                    self.buf_norm.as_ptr(),
                    self.weights.d_layers[l].mlp_conv_base.as_ptr(),
                    self.buf_conv_coeff.as_ptr(),
                    self.buf_x_fp4.as_mut_ptr(),
                    self.buf_x_scale_swz.as_mut_ptr(),
                    m_batch as i32,
                    m_pad as i32,
                    k_blk,
                )?;
                self.linear(
                    gu_ptr,
                    self.buf_mlp_gu.as_mut_ptr(),
                    m_batch,
                    2 * D_MLP,
                    D_MODEL,
                )?;
                self.kernels.launch_silu_mul_quant(
                    stream,
                    self.buf_mlp_gu.as_ptr(),
                    self.buf_x_fp4.as_mut_ptr(),
                    self.buf_x_scale_swz.as_mut_ptr(),
                    1.0,
                    s_up_ratio,
                    m_batch as i32,
                    m_pad as i32,
                    D_MLP as i32,
                    1.0 / self.weights.d_layers[l].mlp_down.x_s2,
                )?;
                self.linear(md_ptr, self.buf_delta.as_mut_ptr(), m_batch, D_MODEL, D_MLP)?;
            }
            if l + 1 < D_LAYERS {
                self.kernels.launch_grouped_conv_res_rmsnorm(
                    stream,
                    self.buf_delta.as_ptr(),
                    self.weights.d_layers[l].mlp_conv_base.as_ptr(),
                    self.buf_conv_coeff.as_ptr(),
                    self.buf_x.as_mut_ptr(),
                    self.weights.d_layers[l + 1].input_ln.as_ptr(),
                    self.buf_norm.as_mut_ptr(),
                    m_batch as i32,
                    k_blk,
                    RMS_EPS,
                )?;
            } else {
                self.kernels.launch_grouped_conv_res_rmsnorm_quant_nvfp4(
                    stream,
                    self.buf_delta.as_ptr(),
                    self.weights.d_layers[l].mlp_conv_base.as_ptr(),
                    self.buf_conv_coeff.as_ptr(),
                    self.buf_x.as_mut_ptr(),
                    self.weights.d_norm.as_ptr(),
                    self.buf_norm.as_mut_ptr(),
                    self.buf_x_fp4.as_mut_ptr(),
                    self.buf_x_scale_swz.as_mut_ptr(),
                    m_batch as i32,
                    m_pad as i32,
                    k_blk,
                    RMS_EPS,
                )?;
            }
        }

        let lm_ptr = &self.weights.lm_head_w as *const Nvfp4Weight;
        self.linear(
            lm_ptr,
            self.buf_logits.as_mut_ptr(),
            m_batch,
            VOCAB_SIZE,
            D_MODEL,
        )?;
        self.kernels.launch_topk16_stage1(
            stream,
            m_batch as i32,
            self.buf_logits.as_ptr(),
            self.d_part_ids.as_mut_ptr(),
            self.d_part_vals.as_mut_ptr(),
            VOCAB_SIZE as i32,
        )?;
        self.kernels.launch_topk16_stage2(
            stream,
            m_batch as i32,
            self.d_part_ids.as_ptr(),
            self.d_part_vals.as_ptr(),
            self.d_cand_ids.as_mut_ptr(),
            self.d_cand_logits.as_mut_ptr(),
            OUT_MUL,
            SOFTCAP,
        )?;
        launch_bf16_gemm(
            self.cublas,
            self.buf_norm.as_ptr(),
            self.weights.sel_proj.as_ptr(),
            self.buf_sel_proj.as_mut_ptr(),
            m_batch as i32,
            SEL_RANK,
            D_MODEL as i32,
        )?;
        if use_dspark {
            self.kernels.launch_selector_walk_dspark_batched(
                stream,
                b,
                self.buf_sel_proj.as_ptr(),
                self.weights.sel_pred.as_ptr(),
                self.weights.sel_succ.as_ptr(),
                self.d_cand_ids.as_ptr(),
                self.d_cand_logits.as_ptr(),
                self.d_draft_ids.as_mut_ptr(),
                self.d_surv_probs.as_mut_ptr(),
                self.d_anchor_ids.as_ptr(),
                k_blk,
            )?;
        } else {
            self.kernels.launch_selector_greedy_walk_batched(
                stream,
                b,
                self.buf_sel_proj.as_ptr(),
                self.weights.sel_pred.as_ptr(),
                self.weights.sel_succ.as_ptr(),
                self.d_cand_ids.as_ptr(),
                self.d_cand_logits.as_ptr(),
                self.d_draft_ids.as_mut_ptr(),
                self.d_anchor_ids.as_ptr(),
                k_blk,
            )?;
        }
        Ok(())
    }

    /// Enqueue Target Verify (52L + lm_head + argmax) kernels onto `self.stream` for `bucket`.
    /// All per-round varying state (`d_draft_ids`/`d_rag_tok`, `d_pos_per_req`/`d_rag_req`/`d_rag_pos`)
    /// is device-resident; every host scalar argument (`b`, `k_blk`, `t_verify`, `t_pad`, `layer_cap`)
    /// is round-invariant.
    fn enqueue_verify(&mut self, bucket: GraphShapeKey) -> Result<()> {
        let stream = self.stream;
        let b = bucket.b as i32;
        let k_blk = bucket.k_blk as i32;
        let t_verify = bucket.t_verify;
        let t_pad = align16(t_verify);
        let cache_cap = self.cache_cap as i32;
        let target_swa_cap = self.target_swa_cap as i32;
        let use_dspark = bucket.uses_dspark(self.use_dspark, self.b);

        let ver_in_ids = if use_dspark {
            self.d_rag_tok.as_ptr()
        } else {
            self.d_draft_ids.as_ptr()
        };
        self.kernels.launch_embed_nvfp4(
            stream,
            ver_in_ids,
            self.weights.embed_w.w.as_ptr(),
            self.weights.embed_w.s.as_ref().unwrap().as_ptr(),
            self.weights.embed_w.s2,
            self.buf_norm.as_mut_ptr(),
            t_verify as i32,
            D_MODEL as i32,
        )?;
        self.kernels.launch_centered_rmsnorm(
            stream,
            t_verify as i32,
            self.buf_norm.as_ptr(),
            ptr::null(),
            self.buf_x.as_mut_ptr(),
            D_MODEL as i32,
            RMS_EPS,
            0.0,
        )?;
        self.kernels.launch_centered_rmsnorm(
            stream,
            t_verify as i32,
            self.buf_x.as_ptr(),
            self.weights.t_layers[0].input_ln.as_ptr(),
            self.buf_norm.as_mut_ptr(),
            D_MODEL as i32,
            RMS_EPS,
            1.0,
        )?;
        let use_w4a16_qkvg = self.w4a16_mask.qkvg && t_verify <= W4A16_MAX_M;
        let use_w4a16_o = self.w4a16_mask.o_proj && t_verify <= W4A16_MAX_M;
        if !use_w4a16_qkvg {
            self.quant_act(self.buf_norm.as_ptr(), t_verify, D_MODEL)?;
        }

        let mut cap_idx = 0usize;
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
                            t_verify,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        )
                    },
                    "verify capture hidden",
                )?;
                cap_idx += 1;
            }

            let is_swa = self.weights.t_layers[l].is_swa;
            let layer_cap = if is_swa { target_swa_cap } else { cache_cap };
            let s_v_ratio = self.weights.t_layers[l].s_v_ratio;
            let s_gate_ratio = self.weights.t_layers[l].s_gate_ratio;
            let s_up_ratio = self.weights.t_layers[l].s_up_ratio;

            let qkvg_ptr = &self.weights.t_layers[l].qkvg_proj as *const Nvfp4Weight;
            let o_ptr = &self.weights.t_layers[l].o_proj as *const Nvfp4Weight;
            let gu_ptr = &self.weights.t_layers[l].mlp_gu_proj as *const Nvfp4Weight;
            let md_ptr = &self.weights.t_layers[l].mlp_down as *const Nvfp4Weight;

            if use_w4a16_qkvg {
                self.linear_w4a16(
                    qkvg_ptr,
                    self.buf_norm.as_ptr(),
                    self.buf_qkvg.as_mut_ptr(),
                    t_verify,
                    8704,
                    D_MODEL,
                )?;
            } else {
                self.linear(
                    qkvg_ptr,
                    self.buf_qkvg.as_mut_ptr(),
                    t_verify,
                    8704,
                    D_MODEL,
                )?;
            }
            if use_dspark {
                self.kernels.launch_target_fused_qkvg_rope_write_ragged(
                    stream,
                    self.buf_qkvg.as_ptr(),
                    self.buf_q.as_mut_ptr(),
                    self.buf_gate.as_mut_ptr(),
                    self.t_kcache[l].as_mut_ptr(),
                    self.t_vcache[l].as_mut_ptr(),
                    self.d_rag_req.as_ptr(),
                    self.d_rag_pos.as_ptr(),
                    t_verify as i32,
                    layer_cap,
                    if is_swa { 1 } else { 0 },
                    QK_SCALE,
                    s_v_ratio,
                    s_gate_ratio,
                    RMS_EPS,
                    ROPE_THETA,
                )?;
                self.kernels.launch_target_causal_gqa_gated_ragged(
                    stream,
                    self.buf_q.as_ptr(),
                    self.t_kcache[l].as_ptr(),
                    self.t_vcache[l].as_ptr(),
                    self.buf_gate.as_ptr(),
                    self.buf_attn_o.as_mut_ptr(),
                    self.d_rag_req.as_ptr(),
                    self.d_rag_pos.as_ptr(),
                    t_verify as i32,
                    layer_cap,
                    if is_swa { SWA_WINDOW } else { 0 },
                )?;
            } else {
                self.kernels.launch_target_fused_qkvg_rope_write_batched(
                    stream,
                    t_verify as i32,
                    self.buf_qkvg.as_ptr(),
                    self.buf_q.as_mut_ptr(),
                    self.buf_gate.as_mut_ptr(),
                    self.t_kcache[l].as_mut_ptr(),
                    self.t_vcache[l].as_mut_ptr(),
                    self.d_pos_per_req.as_ptr(),
                    b,
                    k_blk,
                    layer_cap,
                    if is_swa { 1 } else { 0 },
                    QK_SCALE,
                    s_v_ratio,
                    s_gate_ratio,
                    RMS_EPS,
                    ROPE_THETA,
                )?;
                self.kernels.launch_target_causal_gqa_gated_batched(
                    stream,
                    t_verify as i32,
                    self.buf_q.as_ptr(),
                    self.t_kcache[l].as_ptr(),
                    self.t_vcache[l].as_ptr(),
                    self.buf_gate.as_ptr(),
                    self.buf_attn_o.as_mut_ptr(),
                    self.d_pos_per_req.as_ptr(),
                    b,
                    k_blk,
                    layer_cap,
                    if is_swa { SWA_WINDOW } else { 0 },
                )?;
            }

            if use_w4a16_o {
                self.linear_w4a16(
                    o_ptr,
                    self.buf_attn_o.as_ptr(),
                    self.buf_delta.as_mut_ptr(),
                    t_verify,
                    D_MODEL,
                    Q_DIM,
                )?;
            } else {
                self.quant_act(self.buf_attn_o.as_ptr(), t_verify, Q_DIM)?;
                self.linear(o_ptr, self.buf_delta.as_mut_ptr(), t_verify, D_MODEL, Q_DIM)?;
            }
            self.kernels.launch_target_fused_post_pre_quant(
                stream,
                self.buf_delta.as_ptr(),
                self.weights.t_layers[l].post_attn_ln.as_ptr(),
                self.buf_x.as_mut_ptr(),
                self.weights.t_layers[l].pre_ffn_ln.as_ptr(),
                self.buf_x_fp4.as_mut_ptr(),
                self.buf_x_scale_swz.as_mut_ptr(),
                t_verify as i32,
                t_pad as i32,
                POST_EPS,
                RMS_EPS,
                1.0,
                1.0 / self.weights.t_layers[l].mlp_gu_proj.x_s2,
            )?;
            self.linear(
                gu_ptr,
                self.buf_mlp_gu.as_mut_ptr(),
                t_verify,
                2 * D_MLP,
                D_MODEL,
            )?;
            self.kernels.launch_silu_mul_quant(
                stream,
                self.buf_mlp_gu.as_ptr(),
                self.buf_x_fp4.as_mut_ptr(),
                self.buf_x_scale_swz.as_mut_ptr(),
                1.0,
                s_up_ratio,
                t_verify as i32,
                t_pad as i32,
                D_MLP as i32,
                1.0 / self.weights.t_layers[l].mlp_down.x_s2,
            )?;
            self.linear(
                md_ptr,
                self.buf_delta.as_mut_ptr(),
                t_verify,
                D_MODEL,
                D_MLP,
            )?;

            if l + 1 < T_LAYERS {
                if use_w4a16_qkvg {
                    self.kernels.launch_target_fused_post_pre_bf16(
                        stream,
                        self.buf_delta.as_ptr(),
                        self.weights.t_layers[l].post_ffn_ln.as_ptr(),
                        self.buf_x.as_mut_ptr(),
                        self.weights.t_layers[l + 1].input_ln.as_ptr(),
                        self.buf_norm.as_mut_ptr(),
                        t_verify as i32,
                        POST_EPS,
                        RMS_EPS,
                        1.0,
                    )?;
                } else {
                    self.kernels.launch_target_fused_post_pre_quant(
                        stream,
                        self.buf_delta.as_ptr(),
                        self.weights.t_layers[l].post_ffn_ln.as_ptr(),
                        self.buf_x.as_mut_ptr(),
                        self.weights.t_layers[l + 1].input_ln.as_ptr(),
                        self.buf_x_fp4.as_mut_ptr(),
                        self.buf_x_scale_swz.as_mut_ptr(),
                        t_verify as i32,
                        t_pad as i32,
                        POST_EPS,
                        RMS_EPS,
                        1.0,
                        1.0 / self.weights.t_layers[l + 1].qkvg_proj.x_s2,
                    )?;
                }
            } else {
                self.kernels.launch_target_fused_post_pre_quant(
                    stream,
                    self.buf_delta.as_ptr(),
                    self.weights.t_layers[l].post_ffn_ln.as_ptr(),
                    self.buf_x.as_mut_ptr(),
                    self.weights.t_norm.as_ptr(),
                    self.buf_x_fp4.as_mut_ptr(),
                    self.buf_x_scale_swz.as_mut_ptr(),
                    t_verify as i32,
                    t_pad as i32,
                    POST_EPS,
                    RMS_EPS,
                    0.0,
                    1.0 / self.weights.lm_head_w.x_s2,
                )?;
            }
        }

        let lm_ptr = &self.weights.lm_head_w as *const Nvfp4Weight;
        self.linear(
            lm_ptr,
            self.buf_logits.as_mut_ptr(),
            t_verify,
            VOCAB_SIZE,
            D_MODEL,
        )?;
        self.kernels.launch_argmax(
            stream,
            t_verify as i32,
            self.buf_logits.as_ptr(),
            self.d_verify_ids.as_mut_ptr(),
            VOCAB_SIZE as i32,
        )?;
        Ok(())
    }

    /// Enqueue Batched Ctx KV (d_fc + rmsnorm + 5L K/V proj + ragged KV write) onto `self.stream`
    /// for `bucket`. All per-round varying state (`d_ctx_req`, `d_ctx_pos`) is device-resident;
    /// every host scalar argument (`t_verify`, `draft_swa_cap`) is round-invariant.
    fn enqueue_ctx(&mut self, bucket: GraphShapeKey) -> Result<()> {
        let stream = self.stream;
        let t_verify = bucket.t_verify;
        let draft_swa_cap = self.draft_swa_cap as i32;

        let use_w4a16_draft_fc = self.w4a16_mask.draft_fc && t_verify <= W4A16_MAX_M;
        let use_w4a16_draft_rest = self.w4a16_mask.draft_rest && t_verify <= W4A16_MAX_M;
        let d_fc_ptr = &self.weights.d_fc as *const Nvfp4Weight;
        if use_w4a16_draft_fc {
            self.linear_w4a16(
                d_fc_ptr,
                self.buf_capture.as_ptr(),
                self.buf_delta.as_mut_ptr(),
                t_verify,
                D_MODEL,
                NUM_CAPTURE * D_MODEL,
            )?;
        } else {
            self.quant_act(self.buf_capture.as_ptr(), t_verify, NUM_CAPTURE * D_MODEL)?;
            self.linear(
                d_fc_ptr,
                self.buf_delta.as_mut_ptr(),
                t_verify,
                D_MODEL,
                NUM_CAPTURE * D_MODEL,
            )?;
        }
        self.kernels.launch_rmsnorm(
            stream,
            t_verify as i32,
            self.buf_delta.as_ptr(),
            ptr::null_mut(),
            self.weights.d_hnorm.as_ptr(),
            self.buf_ctx_h.as_mut_ptr(),
            D_MODEL as i32,
            RMS_EPS,
        )?;
        if !use_w4a16_draft_rest {
            self.quant_act(self.buf_ctx_h.as_ptr(), t_verify, D_MODEL)?;
        }
        for l in 0..D_LAYERS {
            let k_proj_ptr = &self.weights.d_layers[l].k_proj as *const Nvfp4Weight;
            let v_proj_ptr = &self.weights.d_layers[l].v_proj as *const Nvfp4Weight;
            if use_w4a16_draft_rest {
                self.linear_w4a16(
                    k_proj_ptr,
                    self.buf_ctx_h.as_ptr(),
                    self.buf_k.as_mut_ptr(),
                    t_verify,
                    D_KV_DIM,
                    D_MODEL,
                )?;
                self.linear_w4a16(
                    v_proj_ptr,
                    self.buf_ctx_h.as_ptr(),
                    self.buf_v.as_mut_ptr(),
                    t_verify,
                    D_KV_DIM,
                    D_MODEL,
                )?;
            } else {
                self.linear(
                    k_proj_ptr,
                    self.buf_k.as_mut_ptr(),
                    t_verify,
                    D_KV_DIM,
                    D_MODEL,
                )?;
                self.linear(
                    v_proj_ptr,
                    self.buf_v.as_mut_ptr(),
                    t_verify,
                    D_KV_DIM,
                    D_MODEL,
                )?;
            }
            self.kernels.launch_qk_norm_rope_ragged_write(
                stream,
                self.buf_k.as_ptr(),
                self.buf_v.as_ptr(),
                self.weights.d_layers[l].k_norm.as_ptr(),
                self.d_kcache[l].as_mut_ptr(),
                self.d_vcache[l].as_mut_ptr(),
                self.d_ctx_req.as_ptr(),
                self.d_ctx_pos.as_ptr(),
                t_verify as i32,
                draft_swa_cap,
                RMS_EPS,
                ROPE_THETA,
            )?;
        }
        Ok(())
    }

    fn capture_single_graph<F>(&mut self, enqueue: F) -> Result<CudaGraphExec>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        let stream = self.stream;
        begin_stream_capture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        if let Err(err) = enqueue(self) {
            abort_stream_capture(stream);
            return Err(err);
        }
        end_stream_capture_and_instantiate(stream)
    }

    /// Capture Draft, Target Verify, and Batched Ctx CUDA Graphs for a single `bucket` and retain
    /// them in the multi-bucket `GraphCache` without disturbing previously captured buckets.
    /// Respects opt-out `MUSE_CUDA_GRAPH=0` and falls back cleanly to ungraphed execution if
    /// capture fails for any reason.
    fn capture_bucket_graphs(&mut self, bucket: GraphShapeKey) {
        if !cuda_graph_enabled() {
            return;
        }
        if let Err(err) = self.warmup_cublas_for_capture(bucket.m_batch()) {
            eprintln!(
                "[cuda_graph] cuBLAS warmup failed for b={} k={} t={} ({}); falling back to ungraphed execution",
                bucket.b, bucket.k_blk, bucket.t_verify, err
            );
            self.graphs.insert(bucket, CapturedGraphs::empty());
            return;
        }

        let draft = match self.capture_single_graph(|s| s.enqueue_draft(bucket)) {
            Ok(g) => Some(g),
            Err(err) => {
                eprintln!(
                    "[cuda_graph] draft capture failed for b={} k={} t={} ({}); falling back to ungraphed draft",
                    bucket.b, bucket.k_blk, bucket.t_verify, err
                );
                None
            }
        };
        let verify = match self.capture_single_graph(|s| s.enqueue_verify(bucket)) {
            Ok(g) => Some(g),
            Err(err) => {
                eprintln!(
                    "[cuda_graph] verify capture failed for b={} k={} t={} ({}); falling back to ungraphed verify",
                    bucket.b, bucket.k_blk, bucket.t_verify, err
                );
                None
            }
        };
        let ctx = match self.capture_single_graph(|s| s.enqueue_ctx(bucket)) {
            Ok(g) => Some(g),
            Err(err) => {
                eprintln!(
                    "[cuda_graph] ctx capture failed for b={} k={} t={} ({}); falling back to ungraphed ctx",
                    bucket.b, bucket.k_blk, bucket.t_verify, err
                );
                None
            }
        };
        self.graphs
            .insert(bucket, CapturedGraphs { draft, verify, ctx });
    }

    /// Ensure `bucket` has all required cuBLASLt plans autotuned and (when `MUSE_CUDA_GRAPH != 0`)
    /// its `(draft, verify, ctx)` CUDA Graphs lazily captured in `self.graphs`.
    fn ensure_bucket_ready(&mut self, bucket: GraphShapeKey) -> Result<()> {
        if !self.tuned_buckets.contains(&bucket) {
            self.autotune_for_bucket(bucket)?;
            self.tuned_buckets.insert(bucket);
        }
        if cuda_graph_enabled() && !self.graphs.contains(&bucket) {
            self.capture_bucket_graphs(bucket);
        }
        Ok(())
    }

    /// Capture Draft, Target Verify, and Batched Ctx CUDA Graphs for the full engine shape.
    fn capture_all_graphs(&mut self) {
        self.graphs.clear();
        let key = self.graph_shape_key();
        self.capture_bucket_graphs(key);
    }

    fn launch_draft_for(&mut self, key: GraphShapeKey) -> Result<()> {
        if let Some(exec) = self.graphs.get(&key).and_then(|g| g.draft.as_ref()) {
            exec.launch(self.stream)
        } else {
            self.enqueue_draft(key)
        }
    }

    fn launch_verify_for(&mut self, key: GraphShapeKey) -> Result<()> {
        if let Some(exec) = self.graphs.get(&key).and_then(|g| g.verify.as_ref()) {
            exec.launch(self.stream)
        } else {
            self.enqueue_verify(key)
        }
    }

    fn launch_ctx_for(&mut self, key: GraphShapeKey) -> Result<()> {
        if let Some(exec) = self.graphs.get(&key).and_then(|g| g.ctx.as_ref()) {
            exec.launch(self.stream)
        } else {
            self.enqueue_ctx(key)
        }
    }

    fn launch_draft(&mut self) -> Result<()> {
        let key = self.graph_shape_key();
        self.launch_draft_for(key)
    }

    fn launch_verify(&mut self) -> Result<()> {
        let key = self.graph_shape_key();
        self.launch_verify_for(key)
    }

    fn launch_ctx(&mut self) -> Result<()> {
        let key = self.graph_shape_key();
        self.launch_ctx_for(key)
    }
}

impl Engine<Prefilled> {
    /// Capture CUDA Graphs for Draft (5L + selector), Target Verify (52L), and Batched Ctx KV.
    /// Opt-out via `MUSE_CUDA_GRAPH=0`; falls back cleanly to ungraphed execution on capture failure.
    pub fn capture_graphs(mut self) -> Result<Engine<Ready>> {
        self.inner.capture_all_graphs();

        // Best-effort L2 cache persistence on the hot Draft KV region right before graph replay.
        self.inner.configure_draft_l2_persistence();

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
            }
            self.inner.launch_draft()?;
            unsafe {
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
                    let max_vlen =
                        kv_remaining_budget(self.inner.cur_pos[b], k_blk, self.inner.cache_cap);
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
                    cands.select_nth_unstable_by(extra_budget, |a, b| b.0.total_cmp(&a.0));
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
                }
                self.inner.launch_verify()?;
                unsafe {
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
                self.inner.launch_verify()?;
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
                    if self.inner.generated[b].len() >= max_new_tokens {
                        break;
                    }
                    if h_verify[v_base + i] == h_draft[d_base + i + 1] {
                        let tok = h_draft[d_base + i + 1];
                        self.inner.generated[b].push(tok);
                        on_token(b, tok);
                        emitted_this_round += 1;
                        accepted += 1;
                        if eos_ids.contains(&tok) {
                            hit_eos = true;
                            break;
                        }
                        if self.inner.generated[b].len() >= max_new_tokens {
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
            }
            self.inner.launch_ctx()?;
            unsafe {
                cuda_check(cudaEventRecord(self.inner.ev3, stream), "ev3")?;
                cuda_check(cudaStreamSynchronize(stream), "sync ctx")?;
            }

            let mut d_ms: f32 = 0.0;
            let mut c_ms: f32 = 0.0;
            unsafe {
                cuda_check(
                    cudaEventElapsedTime(&mut d_ms, self.inner.ev0, self.inner.ev1),
                    "d_ms",
                )?;
                cuda_check(
                    cudaEventElapsedTime(&mut c_ms, self.inner.ev2, self.inner.ev3),
                    "c_ms",
                )?;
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
        reset_slot_sampling_in(
            &mut self.inner.slot_sampling,
            &mut self.inner.slot_history,
            b,
        );
    }

    pub fn abort_all_slots(&mut self) {
        abort_all_slots_in(&mut self.inner.done);
        reset_all_slot_sampling_in(&mut self.inner.slot_sampling, &mut self.inner.slot_history);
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
            // Lazily allocated only when at least one active slot uses non-greedy sampling.
            h_verify_logits: Vec::new(),
            h_probs_f32: Vec::new(),
            // Lazily allocated only on first GPU-sampled round (0 extra VRAM for greedy).
            samp_cap: 0,
            d_samp_draft_ids: None,
            d_samp_u_accept: None,
            d_samp_u_sample: None,
            d_samp_inv_temp: None,
            d_samp_min_p: None,
            d_samp_top_p: None,
            d_samp_top_k: None,
            d_samp_out_acc: None,
            d_samp_out_tok: None,
            d_samp_out_fb: None,
            h_samp_draft_ids: Vec::new(),
            h_samp_u_accept: Vec::new(),
            h_samp_u_sample: Vec::new(),
            h_samp_inv_temp: Vec::new(),
            h_samp_min_p: Vec::new(),
            h_samp_top_p: Vec::new(),
            h_samp_top_k: Vec::new(),
            h_samp_out_acc: Vec::new(),
            h_samp_out_tok: Vec::new(),
            h_samp_out_fb: Vec::new(),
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
        sampling: SamplingParams,
    ) -> Result<(Option<i32>, Option<&'static str>)> {
        let tok0 = self
            .inner
            .prefill_slot(b, prompt, eos_ids, max_new_tokens, sampling)?;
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
        let b_max = self.inner.b;
        let k_blk = self.inner.k_blk;
        let t_max = self.inner.t_verify;
        let engine_use_dspark = self.inner.use_dspark;
        let stream = self.inner.stream;

        let mut finished: Vec<(usize, &'static str)> = Vec::new();
        let mut active_before_draft = 0usize;
        let mut active_span = 0usize;
        for b in 0..b_max {
            if !self.inner.done[b]
                && is_slot_kv_exhausted(
                    self.inner.cur_pos[b],
                    k_blk,
                    self.inner.cache_cap,
                    engine_use_dspark,
                )
            {
                self.inner.done[b] = true;
                reset_slot_sampling_in(
                    &mut self.inner.slot_sampling,
                    &mut self.inner.slot_history,
                    b,
                );
                finished.push((b, "length"));
            }
            if !self.inner.done[b] {
                active_before_draft += 1;
                active_span = b + 1;
            }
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

        let mut bucket = if multi_bucket_enabled() {
            select_active_bucket(active_span, b_max, k_blk, t_max)
        } else {
            self.inner.graph_shape_key()
        };
        // Safety guard: Fixed-K batched verify writes `k_blk` positions `[pos .. pos + k_blk)` per
        // slot. On a DSpark server, if any active slot is within `k_blk - 1` tokens of `cache_cap`,
        // stay on the full DSpark ragged bucket so `kv_remaining_budget` clamps writes safely.
        if engine_use_dspark && !bucket.uses_dspark(engine_use_dspark, b_max) {
            let any_near_cap = (0..bucket.b).any(|b| {
                !self.inner.done[b]
                    && is_slot_kv_exhausted(
                        self.inner.cur_pos[b],
                        k_blk,
                        self.inner.cache_cap,
                        false,
                    )
            });
            if any_near_cap {
                bucket = self.inner.graph_shape_key();
            }
        }
        self.inner.ensure_bucket_ready(bucket)?;

        let eff_b = bucket.b;
        let eff_m = bucket.m_batch();
        let eff_t = bucket.t_verify;
        let bucket_use_dspark = bucket.uses_dspark(engine_use_dspark, b_max);

        for b in 0..eff_b {
            scratch.h_pos[b] = if self.inner.done[b] {
                1
            } else {
                self.inner.cur_pos[b]
            };
            scratch.h_blk_ids[b * k_blk] = self.inner.anchor_ids[b];
        }

        unsafe {
            cuda_check(
                cudaMemcpyAsync(
                    self.inner.d_pos_per_req.as_mut_ptr(),
                    scratch.h_pos.as_ptr() as *const c_void,
                    eff_b * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve copy pos_per_req",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    self.inner.d_anchor_ids.as_mut_ptr(),
                    self.inner.anchor_ids.as_ptr() as *const c_void,
                    eff_b * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve copy anchor_ids",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    self.inner.d_blk_ids.as_mut_ptr(),
                    scratch.h_blk_ids.as_ptr() as *const c_void,
                    eff_m * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve copy blk_ids",
            )?;
        }
        self.inner.launch_draft_for(bucket)?;
        let gpu_samp_on = gpu_sampling_enabled();
        let mut gpu_samp_saved_rng: Vec<Option<SlotRng>> = Vec::new();

        if bucket_use_dspark {
            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        scratch.h_draft.as_mut_ptr() as *mut c_void,
                        self.inner.d_draft_ids.as_ptr(),
                        eff_m * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "serve copy draft_ids",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        scratch.h_surv.as_mut_ptr() as *mut c_void,
                        self.inner.d_surv_probs.as_ptr(),
                        eff_m * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "serve copy surv_probs",
                )?;
                cuda_check(cudaStreamSynchronize(stream), "serve sync draft")?;
            }

            let mut active_cnt = 0usize;
            for b in 0..eff_b {
                if self.inner.done[b] {
                    scratch.verify_len[b] = 0;
                } else {
                    let max_vlen =
                        kv_remaining_budget(self.inner.cur_pos[b], k_blk, self.inner.cache_cap);
                    if max_vlen == 0 {
                        scratch.verify_len[b] = 0;
                    } else {
                        scratch.verify_len[b] = 1;
                        active_cnt += 1;
                    }
                }
            }
            let extra_budget = eff_t.saturating_sub(active_cnt);
            if extra_budget > 0 && k_blk > 1 {
                let mut cands: Vec<(f32, usize)> = Vec::with_capacity(active_cnt * (k_blk - 1));
                for b in 0..eff_b {
                    if self.inner.done[b] || scratch.verify_len[b] == 0 {
                        continue;
                    }
                    let max_vlen =
                        kv_remaining_budget(self.inner.cur_pos[b], k_blk, self.inner.cache_cap);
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

            scratch.h_rag_tok[..eff_t].fill(0);
            scratch.h_rag_req[..eff_t].fill(-1);
            scratch.h_rag_pos[..eff_t].fill(0);
            let mut off = 0usize;
            for b in 0..eff_b {
                scratch.rag_start[b] = off;
                let vl = scratch.verify_len[b];
                if vl > 0 {
                    validate_kv_write_range(
                        b,
                        b_max,
                        self.inner.cur_pos[b],
                        vl,
                        self.inner.cache_cap,
                        "serve dspark verify",
                    )?;
                }
                for j in 0..vl {
                    if off >= eff_t {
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
                        eff_t * 4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "serve copy rag_tok",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        self.inner.d_rag_req.as_mut_ptr(),
                        scratch.h_rag_req.as_ptr() as *const c_void,
                        eff_t * 4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "serve copy rag_req",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        self.inner.d_rag_pos.as_mut_ptr(),
                        scratch.h_rag_pos.as_ptr() as *const c_void,
                        eff_t * 4,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "serve copy rag_pos",
                )?;
            }
            self.inner.launch_verify_for(bucket)?;
            let any_gpu_samp = gpu_samp_on
                && (0..eff_b).any(|b| {
                    !self.inner.done[b] && can_use_gpu_sampling(&self.inner.slot_sampling[b])
                });
            let any_cpu_samp = (0..eff_b).any(|b| {
                !self.inner.done[b]
                    && !self.inner.slot_sampling[b].is_greedy()
                    && !(gpu_samp_on && can_use_gpu_sampling(&self.inner.slot_sampling[b]))
            });
            if any_cpu_samp {
                let needed = eff_t * VOCAB_SIZE;
                if scratch.h_verify_logits.len() < needed {
                    scratch.h_verify_logits.resize(needed, 0);
                }
            }
            if any_gpu_samp {
                scratch.ensure_gpu_sampling_bufs(t_max)?;
                gpu_samp_saved_rng.resize(eff_b, None);
                for b in 0..eff_b {
                    if self.inner.done[b] || !can_use_gpu_sampling(&self.inner.slot_sampling[b]) {
                        continue;
                    }
                    let v_base = scratch.rag_start[b];
                    let rows = scratch.verify_len[b].min(eff_t.saturating_sub(v_base));
                    if rows == 0 {
                        continue;
                    }
                    let saved = self.inner.enqueue_gpu_sample_slot(
                        scratch,
                        b,
                        b * k_blk,
                        v_base,
                        rows,
                        false,
                    )?;
                    gpu_samp_saved_rng[b] = Some(saved);
                }
            }
            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        scratch.h_verify.as_mut_ptr() as *mut c_void,
                        self.inner.d_verify_ids.as_ptr(),
                        eff_t * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "serve copy verify_ids",
                )?;
                if any_cpu_samp {
                    for b in 0..eff_b {
                        if self.inner.done[b]
                            || self.inner.slot_sampling[b].is_greedy()
                            || (gpu_samp_on && can_use_gpu_sampling(&self.inner.slot_sampling[b]))
                        {
                            continue;
                        }
                        let v_base = scratch.rag_start[b];
                        let rows = scratch.verify_len[b].min(eff_t.saturating_sub(v_base));
                        if rows == 0 {
                            continue;
                        }
                        cuda_check(
                            cudaMemcpyAsync(
                                scratch.h_verify_logits[v_base * VOCAB_SIZE..].as_mut_ptr()
                                    as *mut c_void,
                                self.inner.buf_logits.byte_ptr(v_base * VOCAB_SIZE * 2),
                                rows * VOCAB_SIZE * 2,
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                stream,
                            ),
                            "serve copy verify_logits",
                        )?;
                    }
                }
                cuda_check(cudaStreamSynchronize(stream), "serve sync verify")?;
            }
        } else {
            for b in 0..eff_b {
                validate_kv_write_range(
                    b,
                    b_max,
                    scratch.h_pos[b],
                    k_blk,
                    self.inner.cache_cap,
                    "serve fixed verify",
                )?;
            }
            self.inner.launch_verify_for(bucket)?;
            for b in 0..eff_b {
                scratch.verify_len[b] = k_blk;
                scratch.rag_start[b] = b * k_blk;
            }
            let any_gpu_samp = gpu_samp_on
                && (0..eff_b).any(|b| {
                    !self.inner.done[b] && can_use_gpu_sampling(&self.inner.slot_sampling[b])
                });
            let any_cpu_samp = (0..eff_b).any(|b| {
                !self.inner.done[b]
                    && !self.inner.slot_sampling[b].is_greedy()
                    && !(gpu_samp_on && can_use_gpu_sampling(&self.inner.slot_sampling[b]))
            });
            if any_cpu_samp {
                let needed = eff_t * VOCAB_SIZE;
                if scratch.h_verify_logits.len() < needed {
                    scratch.h_verify_logits.resize(needed, 0);
                }
            }
            if any_gpu_samp {
                scratch.ensure_gpu_sampling_bufs(t_max)?;
                gpu_samp_saved_rng.resize(eff_b, None);
                for b in 0..eff_b {
                    if self.inner.done[b] || !can_use_gpu_sampling(&self.inner.slot_sampling[b]) {
                        continue;
                    }
                    let v_base = b * k_blk;
                    let rows = k_blk.min(eff_t.saturating_sub(v_base));
                    if rows == 0 {
                        continue;
                    }
                    let saved = self.inner.enqueue_gpu_sample_slot(
                        scratch,
                        b,
                        b * k_blk,
                        v_base,
                        rows,
                        true,
                    )?;
                    gpu_samp_saved_rng[b] = Some(saved);
                }
            }
            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        scratch.h_draft.as_mut_ptr() as *mut c_void,
                        self.inner.d_draft_ids.as_ptr(),
                        eff_m * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "serve copy draft_ids",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        scratch.h_verify.as_mut_ptr() as *mut c_void,
                        self.inner.d_verify_ids.as_ptr(),
                        eff_t * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "serve copy verify_ids",
                )?;
                if any_cpu_samp {
                    for b in 0..eff_b {
                        if self.inner.done[b]
                            || self.inner.slot_sampling[b].is_greedy()
                            || (gpu_samp_on && can_use_gpu_sampling(&self.inner.slot_sampling[b]))
                        {
                            continue;
                        }
                        let v_base = b * k_blk;
                        let rows = k_blk.min(eff_t.saturating_sub(v_base));
                        if rows == 0 {
                            continue;
                        }
                        cuda_check(
                            cudaMemcpyAsync(
                                scratch.h_verify_logits[v_base * VOCAB_SIZE..].as_mut_ptr()
                                    as *mut c_void,
                                self.inner.buf_logits.byte_ptr(v_base * VOCAB_SIZE * 2),
                                rows * VOCAB_SIZE * 2,
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                stream,
                            ),
                            "serve copy verify_logits fixed",
                        )?;
                    }
                }
                cuda_check(cudaStreamSynchronize(stream), "serve sync verify fixed")?;
            }
        }

        scratch.h_ctx_req[..eff_t].fill(-1);
        scratch.h_ctx_pos[..eff_t].fill(0);
        let mut active_streams = 0usize;
        let mut tokens_accepted = 0usize;
        let mut verified_slots = 0usize;

        for b in 0..eff_b {
            if self.inner.done[b] {
                continue;
            }
            active_streams += 1;
            let max_new_b = slot_max_new[b];
            let d_base = b * k_blk;
            let v_base = scratch.rag_start[b];
            let vlen = scratch.verify_len[b];

            let (accepted, next_anc, hit_eos, client_stopped) = if self.inner.slot_sampling[b]
                .is_greedy()
            {
                // Zero-overhead greedy fast path: compare against GPU argmax `h_verify`.
                let mut accepted = 1usize;
                let mut next_anc = scratch.h_verify[v_base];
                let mut hit_eos = false;
                let mut client_stopped = false;

                for i in 0..vlen.saturating_sub(1) {
                    if self.inner.generated[b].len() >= max_new_b {
                        break;
                    }
                    if scratch.h_verify[v_base + i] == scratch.h_draft[d_base + i + 1] {
                        let tok = scratch.h_draft[d_base + i + 1];
                        self.inner.generated[b].push(tok);
                        if !on_token(b, tok) {
                            client_stopped = true;
                        }
                        accepted += 1;
                        if eos_ids.contains(&tok) {
                            hit_eos = true;
                            break;
                        }
                        if client_stopped {
                            break;
                        }
                        if self.inner.generated[b].len() >= max_new_b {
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
                (accepted, next_anc, hit_eos, client_stopped)
            } else if let Some(saved_rng) = gpu_samp_saved_rng.get_mut(b).and_then(Option::take) {
                // Native GPU Leviathan-Chen rejection sampling (only 12 * vlen bytes copied D2H).
                let rows = vlen.min(eff_t.saturating_sub(v_base));
                let need_fallback = (0..rows).any(|i| scratch.h_samp_out_fb[v_base + i] != 0);
                if !need_fallback {
                    let mut accepted = 1usize;
                    let mut next_anc: Option<i32> = None;
                    let mut hit_eos = false;
                    let mut client_stopped = false;

                    for i in 0..rows.saturating_sub(1) {
                        if self.inner.generated[b].len() >= max_new_b {
                            break;
                        }
                        if scratch.h_samp_out_acc[v_base + i] == 1 {
                            let tok = scratch.h_draft[d_base + i + 1];
                            self.inner.generated[b].push(tok);
                            if !on_token(b, tok) {
                                client_stopped = true;
                            }
                            accepted += 1;
                            if eos_ids.contains(&tok) {
                                hit_eos = true;
                                break;
                            }
                            if client_stopped {
                                break;
                            }
                            if self.inner.generated[b].len() >= max_new_b {
                                break;
                            }
                        } else {
                            next_anc = Some(scratch.h_samp_out_tok[v_base + i]);
                            break;
                        }
                    }

                    if next_anc.is_none()
                        && !hit_eos
                        && !client_stopped
                        && self.inner.generated[b].len() < max_new_b
                        && rows > 0
                    {
                        next_anc = Some(scratch.h_samp_out_tok[v_base + rows - 1]);
                    }

                    if let Some(tok) = next_anc {
                        if !hit_eos && !client_stopped && self.inner.generated[b].len() < max_new_b
                        {
                            self.inner.generated[b].push(tok);
                            if !on_token(b, tok) {
                                client_stopped = true;
                            }
                            if eos_ids.contains(&tok) {
                                hit_eos = true;
                            }
                        }
                    }
                    (
                        accepted,
                        next_anc.unwrap_or(self.inner.anchor_ids[b]),
                        hit_eos,
                        client_stopped,
                    )
                } else {
                    // Rare GPU fallback: restore SlotRng, copy this slot's BF16 logits D2H,
                    // and run exact CPU Leviathan-Chen verification.
                    self.inner.slot_rng[b] = saved_rng;
                    let needed = (v_base + rows) * VOCAB_SIZE;
                    if scratch.h_verify_logits.len() < needed {
                        scratch.h_verify_logits.resize(needed, 0);
                    }
                    if rows > 0 {
                        unsafe {
                            cuda_check(
                                cudaMemcpyAsync(
                                    scratch.h_verify_logits[v_base * VOCAB_SIZE..].as_mut_ptr()
                                        as *mut c_void,
                                    self.inner.buf_logits.byte_ptr(v_base * VOCAB_SIZE * 2),
                                    rows * VOCAB_SIZE * 2,
                                    CUDA_MEMCPY_DEVICE_TO_HOST,
                                    stream,
                                ),
                                "serve copy verify_logits fallback",
                            )?;
                            cuda_check(
                                cudaStreamSynchronize(stream),
                                "serve sync verify fallback",
                            )?;
                        }
                    }
                    let slot_logits = if rows == 0 {
                        &[][..]
                    } else {
                        &scratch.h_verify_logits[v_base * VOCAB_SIZE..(v_base + rows) * VOCAB_SIZE]
                    };
                    let slot_draft = &scratch.h_draft[d_base..d_base + rows];
                    let out = verify_slot_non_greedy(
                        slot_logits,
                        VOCAB_SIZE,
                        slot_draft,
                        &self.inner.slot_sampling[b],
                        &mut self.inner.slot_rng[b],
                        &mut self.inner.slot_history[b],
                        &mut self.inner.generated[b],
                        max_new_b,
                        eos_ids,
                        self.inner.anchor_ids[b],
                        &mut scratch.h_probs_f32,
                        |tok| on_token(b, tok),
                    );
                    (
                        out.accepted,
                        out.next_anchor,
                        out.hit_eos,
                        out.client_stopped,
                    )
                }
            } else {
                // Exact Leviathan-Chen speculative rejection sampling on BF16 target logits.
                let rows = vlen.min(eff_t.saturating_sub(v_base));
                let slot_logits = if rows == 0 {
                    &[][..]
                } else {
                    &scratch.h_verify_logits[v_base * VOCAB_SIZE..(v_base + rows) * VOCAB_SIZE]
                };
                let slot_draft = &scratch.h_draft[d_base..d_base + rows];
                let out = verify_slot_non_greedy(
                    slot_logits,
                    VOCAB_SIZE,
                    slot_draft,
                    &self.inner.slot_sampling[b],
                    &mut self.inner.slot_rng[b],
                    &mut self.inner.slot_history[b],
                    &mut self.inner.generated[b],
                    max_new_b,
                    eos_ids,
                    self.inner.anchor_ids[b],
                    &mut scratch.h_probs_f32,
                    |tok| on_token(b, tok),
                );
                (
                    out.accepted,
                    out.next_anchor,
                    out.hit_eos,
                    out.client_stopped,
                )
            };

            validate_kv_write_range(
                b,
                b_max,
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
                    engine_use_dspark,
                );
            if hit_eos || client_stopped || hit_len {
                self.inner.done[b] = true;
                reset_slot_sampling_in(
                    &mut self.inner.slot_sampling,
                    &mut self.inner.slot_history,
                    b,
                );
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
                    eff_t * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve copy ctx_req",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    self.inner.d_ctx_pos.as_mut_ptr(),
                    scratch.h_ctx_pos.as_ptr() as *const c_void,
                    eff_t * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                ),
                "serve copy ctx_pos",
            )?;
        }
        self.inner.launch_ctx_for(bucket)?;
        unsafe {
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
    h_verify_logits: Vec<u16>,
    h_probs_f32: Vec<f32>,
    samp_cap: usize,
    d_samp_draft_ids: Option<DeviceBuf>,
    d_samp_u_accept: Option<DeviceBuf>,
    d_samp_u_sample: Option<DeviceBuf>,
    d_samp_inv_temp: Option<DeviceBuf>,
    d_samp_min_p: Option<DeviceBuf>,
    d_samp_top_p: Option<DeviceBuf>,
    d_samp_top_k: Option<DeviceBuf>,
    d_samp_out_acc: Option<DeviceBuf>,
    d_samp_out_tok: Option<DeviceBuf>,
    d_samp_out_fb: Option<DeviceBuf>,
    h_samp_draft_ids: Vec<i32>,
    h_samp_u_accept: Vec<f32>,
    h_samp_u_sample: Vec<f32>,
    h_samp_inv_temp: Vec<f32>,
    h_samp_min_p: Vec<f32>,
    h_samp_top_p: Vec<f32>,
    h_samp_top_k: Vec<i32>,
    h_samp_out_acc: Vec<i32>,
    h_samp_out_tok: Vec<i32>,
    h_samp_out_fb: Vec<i32>,
}

impl ServeScratch {
    fn ensure_gpu_sampling_bufs(&mut self, t_max: usize) -> Result<()> {
        let cap = t_max.max(1);
        if self.d_samp_draft_ids.is_some() && self.samp_cap >= cap {
            return Ok(());
        }
        let bytes = cap * 4;
        self.d_samp_draft_ids = Some(DeviceBuf::alloc(bytes)?);
        self.d_samp_u_accept = Some(DeviceBuf::alloc(bytes)?);
        self.d_samp_u_sample = Some(DeviceBuf::alloc(bytes)?);
        self.d_samp_inv_temp = Some(DeviceBuf::alloc(bytes)?);
        self.d_samp_min_p = Some(DeviceBuf::alloc(bytes)?);
        self.d_samp_top_p = Some(DeviceBuf::alloc(bytes)?);
        self.d_samp_top_k = Some(DeviceBuf::alloc(bytes)?);
        self.d_samp_out_acc = Some(DeviceBuf::alloc(bytes)?);
        self.d_samp_out_tok = Some(DeviceBuf::alloc(bytes)?);
        self.d_samp_out_fb = Some(DeviceBuf::alloc(bytes)?);
        self.h_samp_draft_ids.resize(cap, -1);
        self.h_samp_u_accept.resize(cap, 1.0);
        self.h_samp_u_sample.resize(cap, 0.0);
        self.h_samp_inv_temp.resize(cap, 1.0);
        self.h_samp_min_p.resize(cap, 0.0);
        self.h_samp_top_p.resize(cap, 1.0);
        self.h_samp_top_k.resize(cap, 0);
        self.h_samp_out_acc.resize(cap, 0);
        self.h_samp_out_tok.resize(cap, 0);
        self.h_samp_out_fb.resize(cap, 0);
        self.samp_cap = cap;
        Ok(())
    }
}

struct NonGreedyVerifyOutcome {
    accepted: usize,
    next_anchor: i32,
    hit_eos: bool,
    client_stopped: bool,
}

/// Verify a single non-greedy slot's speculative draft tokens (`slot_draft[1..]`) against
/// target BF16 logit rows (`slot_logits`, row-major `[vlen, vocab]`) using exact Leviathan-Chen
/// rejection sampling with deterministic (one-hot) draft proposals.
#[allow(clippy::too_many_arguments)]
fn verify_slot_non_greedy<F>(
    slot_logits_bf16: &[u16],
    vocab: usize,
    slot_draft: &[i32],
    params: &SamplingParams,
    rng: &mut SlotRng,
    history: &mut TokenHistory,
    generated: &mut Vec<i32>,
    max_new: usize,
    eos_ids: &[i32],
    fallback_anchor: i32,
    probs_scratch: &mut Vec<f32>,
    mut on_token: F,
) -> NonGreedyVerifyOutcome
where
    F: FnMut(i32) -> bool,
{
    let vlen = if vocab > 0 {
        (slot_logits_bf16.len() / vocab).min(slot_draft.len())
    } else {
        0
    };
    let track_history = params.has_penalties();
    let mut accepted = 1usize;
    let mut next_anc: Option<i32> = None;
    let mut hit_eos = false;
    let mut client_stopped = false;

    for i in 0..vlen.saturating_sub(1) {
        if generated.len() >= max_new {
            break;
        }
        let row = &slot_logits_bf16[i * vocab..(i + 1) * vocab];
        compute_target_probs_bf16(row, params, history, probs_scratch);
        let cand = slot_draft[i + 1];
        match speculative_verify_one_hot(probs_scratch, cand, rng) {
            Ok(()) => {
                generated.push(cand);
                if track_history {
                    history.record_token(cand);
                }
                if !on_token(cand) {
                    client_stopped = true;
                }
                accepted += 1;
                if eos_ids.contains(&cand) {
                    hit_eos = true;
                    break;
                }
                if client_stopped {
                    break;
                }
                if generated.len() >= max_new {
                    break;
                }
            }
            Err(corrected) => {
                next_anc = Some(corrected);
                break;
            }
        }
    }

    // If all draft proposals were accepted (or vlen == 1), sample the bonus token from row vlen-1.
    if next_anc.is_none() && !hit_eos && !client_stopped && generated.len() < max_new && vlen > 0 {
        let bonus_row = &slot_logits_bf16[(vlen - 1) * vocab..vlen * vocab];
        compute_target_probs_bf16(bonus_row, params, history, probs_scratch);
        next_anc = Some(sample_categorical(probs_scratch, rng.next_f32()));
    }

    if let Some(tok) = next_anc {
        if !hit_eos && !client_stopped && generated.len() < max_new {
            generated.push(tok);
            if track_history {
                history.record_token(tok);
            }
            if !on_token(tok) {
                client_stopped = true;
            }
            if eos_ids.contains(&tok) {
                hit_eos = true;
            }
        }
    }

    NonGreedyVerifyOutcome {
        accepted,
        next_anchor: next_anc.unwrap_or(fallback_anchor),
        hit_eos,
        client_stopped,
    }
}

fn reset_slot_sampling_in(
    slot_sampling: &mut [SamplingParams],
    slot_history: &mut [TokenHistory],
    b: usize,
) {
    if b < slot_sampling.len() {
        slot_sampling[b] = SamplingParams::default();
    }
    if b < slot_history.len() {
        slot_history[b].clear();
    }
}

fn reset_all_slot_sampling_in(
    slot_sampling: &mut [SamplingParams],
    slot_history: &mut [TokenHistory],
) {
    for p in slot_sampling.iter_mut() {
        *p = SamplingParams::default();
    }
    for h in slot_history.iter_mut() {
        h.clear();
    }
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
    fn swa_kv_ring_caps_and_vram_savings_across_all_layers() {
        const N_T_GLOBAL: usize = 13;
        const N_T_SWA: usize = 39;
        assert_eq!(N_T_GLOBAL + N_T_SWA, T_LAYERS);

        // 1. Draft layers always use 2048 (capped to cache_cap) for k_blk <= 2048.
        assert_eq!(draft_swa_cache_cap(1024, 16), 1024);
        assert_eq!(draft_swa_cache_cap(2048, 16), 2048);
        assert_eq!(draft_swa_cache_cap(131_072, 16), 2048);
        assert_eq!(draft_swa_cache_cap(1_048_576, 16), 2048);

        // 2. Target SWA layers use 2048 when k_blk == 1, and 4096 when 2 <= k_blk <= 2049
        //    so speculative verify blocks never overwrite keys still in the 2048-token window.
        assert_eq!(target_swa_cache_cap(131_072, 1), 2048);
        assert_eq!(target_swa_cache_cap(2048, 16), 2048);
        assert_eq!(target_swa_cache_cap(4096, 16), 4096);
        assert_eq!(target_swa_cache_cap(131_072, 16), 4096);
        assert_eq!(target_swa_cache_cap(1_048_576, 16), 4096);

        // Verify power-of-two invariant & layer_cap selection across all 52 Target layers
        // (every 4th layer l % 4 == 3 is Global; 39 SWA + 13 Global).
        let cap = 131_072usize;
        let mut swa_count = 0usize;
        let mut global_count = 0usize;
        for l in 0..T_LAYERS {
            let is_swa = (l % 4) != 3;
            let lcap = target_layer_cache_cap(is_swa, cap, 16);
            assert!(lcap.is_power_of_two());
            if is_swa {
                assert_eq!(lcap, 4096);
                swa_count += 1;
            } else {
                assert_eq!(lcap, cap);
                global_count += 1;
            }
        }
        assert_eq!(swa_count, N_T_SWA);
        assert_eq!(global_count, N_T_GLOBAL);

        // 3. Exact VRAM math per stream:
        //    - Unoptimized: (52 * 1 KiB + 5 * 4 KiB) = 72 KiB/tok
        //    - Optimized marginal cost past ring cap: 13 * 1 KiB = 13 KiB/tok (5.54x reduction!)
        let bytes_at_64k_k1 = kv_cache_total_bytes(1, 65_536, 1, N_T_GLOBAL, N_T_SWA, D_LAYERS);
        let bytes_at_128k_k1 = kv_cache_total_bytes(1, 131_072, 1, N_T_GLOBAL, N_T_SWA, D_LAYERS);
        let marginal_per_tok_k1 = (bytes_at_128k_k1 - bytes_at_64k_k1) / 65_536;
        assert_eq!(marginal_per_tok_k1, 13 * 1024); // 13 KiB/tok vs 72 KiB/tok

        // Fixed SWA ring per stream:
        //   - k_blk == 1: (39 * 1 KiB + 5 * 4 KiB) * 2048 = 118 MiB
        //   - k_blk == 16: (39 * 4096 + 5 * 2048) KiB = 196 MiB
        let fixed_ring_k1 = bytes_at_128k_k1 - 131_072 * (13 * 1024);
        assert_eq!(fixed_ring_k1, 118 * 1024 * 1024);

        let bytes_at_64k_k16 = kv_cache_total_bytes(1, 65_536, 16, N_T_GLOBAL, N_T_SWA, D_LAYERS);
        let bytes_at_128k_k16 = kv_cache_total_bytes(1, 131_072, 16, N_T_GLOBAL, N_T_SWA, D_LAYERS);
        let marginal_per_tok_k16 = (bytes_at_128k_k16 - bytes_at_64k_k16) / 65_536;
        assert_eq!(marginal_per_tok_k16, 13 * 1024);
        let fixed_ring_k16 = bytes_at_128k_k16 - 131_072 * (13 * 1024);
        assert_eq!(fixed_ring_k16, 196 * 1024 * 1024);

        // At 128K context, unoptimized = 9,216 MiB/stream; optimized (k=16) = 1,860 MiB/stream (~4.95x).
        let unopt_128k: usize = 131_072usize * (72 * 1024);
        assert_eq!(unopt_128k, 9_216usize * 1024 * 1024);
        assert_eq!(bytes_at_128k_k16, 1_860 * 1024 * 1024);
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

    #[test]
    fn cuda_graph_env_opt_out_and_multi_bucket_graph_cache() {
        assert!(cuda_graph_enabled_from_val(None));
        assert!(cuda_graph_enabled_from_val(Some("1")));
        assert!(cuda_graph_enabled_from_val(Some("true")));
        assert!(cuda_graph_enabled_from_val(Some("yes")));
        assert!(!cuda_graph_enabled_from_val(Some("0")));
        assert!(!cuda_graph_enabled_from_val(Some(" 0 ")));
        assert!(!cuda_graph_enabled_from_val(Some("false")));
        assert!(!cuda_graph_enabled_from_val(Some("OFF")));
        assert!(!cuda_graph_enabled_from_val(Some("no")));

        assert!(multi_bucket_enabled_from_val(None));
        assert!(multi_bucket_enabled_from_val(Some("1")));
        assert!(multi_bucket_enabled_from_val(Some("true")));
        assert!(!multi_bucket_enabled_from_val(Some("0")));
        assert!(!multi_bucket_enabled_from_val(Some("false")));
        assert!(!multi_bucket_enabled_from_val(Some("OFF")));

        let mut cache = GraphCache::empty();
        assert_eq!(cache.len(), 0);

        let k1 = GraphShapeKey {
            b: 1,
            k_blk: 16,
            t_verify: 16,
        };
        let k4 = GraphShapeKey {
            b: 4,
            k_blk: 16,
            t_verify: 64,
        };
        let k8 = GraphShapeKey {
            b: 8,
            k_blk: 16,
            t_verify: 128,
        };

        cache.insert(k1, CapturedGraphs::empty());
        cache.insert(k4, CapturedGraphs::empty());
        cache.insert(k8, CapturedGraphs::empty());
        assert_eq!(cache.len(), 3);
        assert!(cache.contains(&k1));
        assert!(cache.contains(&k4));
        assert!(cache.contains(&k8));
        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k4).is_some());
        assert!(cache.get(&k8).is_some());

        // Switching/re-inserting an existing bucket retains all other cached buckets.
        cache.insert(k4, CapturedGraphs::empty());
        assert_eq!(cache.len(), 3);
        assert!(cache.contains(&k1));
        assert!(cache.contains(&k8));

        // Capacity cap holds at MAX_GRAPH_BUCKETS without unbounded growth.
        for b in 1..=(MAX_GRAPH_BUCKETS + 4) {
            let k = GraphShapeKey {
                b,
                k_blk: 16,
                t_verify: b * 16,
            };
            cache.insert(k, CapturedGraphs::empty());
        }
        assert_eq!(cache.len(), MAX_GRAPH_BUCKETS);

        cache.clear();
        assert_eq!(cache.len(), 0);
        assert!(!cache.contains(&k1));
        assert!(!cache.contains(&k4));
        assert!(!cache.contains(&k8));
    }

    #[test]
    fn select_active_bucket_preserves_sparse_span_and_clamps_t_verify() {
        // b_max = 1 (Fixed-K)
        assert_eq!(
            select_active_bucket(0, 1, 16, 16),
            GraphShapeKey {
                b: 1,
                k_blk: 16,
                t_verify: 16,
            }
        );
        assert_eq!(
            select_active_bucket(1, 1, 16, 0),
            GraphShapeKey {
                b: 1,
                k_blk: 16,
                t_verify: 16,
            }
        );

        // b_max = 8, Fixed-K (t_max = 128 or 0)
        assert_eq!(
            select_active_bucket(1, 8, 16, 128),
            GraphShapeKey {
                b: 1,
                k_blk: 16,
                t_verify: 16,
            }
        );
        assert_eq!(
            select_active_bucket(2, 8, 16, 128),
            GraphShapeKey {
                b: 2,
                k_blk: 16,
                t_verify: 32,
            }
        );
        assert_eq!(
            select_active_bucket(3, 8, 16, 128),
            GraphShapeKey {
                b: 4,
                k_blk: 16,
                t_verify: 64,
            }
        );
        // Sparse active slot 5 (active_span = 6) MUST pick eff_b = 8, never < 6.
        let sparse_slot5 = select_active_bucket(6, 8, 16, 128);
        assert!(sparse_slot5.b >= 6);
        assert_eq!(
            sparse_slot5,
            GraphShapeKey {
                b: 8,
                k_blk: 16,
                t_verify: 128,
            }
        );

        // b_max = 8, DSpark (t_max = 64 < 8 * 16):
        // Single active user (eff_b = 1) clamps eff_t = 16 -> Fixed-K fast path!
        let b1_dspark = select_active_bucket(1, 8, 16, 64);
        assert_eq!(
            b1_dspark,
            GraphShapeKey {
                b: 1,
                k_blk: 16,
                t_verify: 16,
            }
        );
        assert!(!b1_dspark.uses_dspark(true, 8));

        let b2_dspark = select_active_bucket(2, 8, 16, 64);
        assert_eq!(
            b2_dspark,
            GraphShapeKey {
                b: 2,
                k_blk: 16,
                t_verify: 32,
            }
        );
        assert!(!b2_dspark.uses_dspark(true, 8));

        let b4_dspark = select_active_bucket(4, 8, 16, 64);
        assert_eq!(
            b4_dspark,
            GraphShapeKey {
                b: 4,
                k_blk: 16,
                t_verify: 64,
            }
        );
        assert!(!b4_dspark.uses_dspark(true, 8));

        // Slot 5 active (active_span = 6) -> eff_b = 8, eff_t = 64 -> DSpark ragged path.
        let b8_dspark = select_active_bucket(6, 8, 16, 64);
        assert_eq!(
            b8_dspark,
            GraphShapeKey {
                b: 8,
                k_blk: 16,
                t_verify: 64,
            }
        );
        assert!(b8_dspark.uses_dspark(true, 8));

        // b_max = 80, DSpark (t_max = 256)
        assert_eq!(
            select_active_bucket(1, 80, 16, 256),
            GraphShapeKey {
                b: 1,
                k_blk: 16,
                t_verify: 16,
            }
        );
        assert_eq!(
            select_active_bucket(9, 80, 16, 256),
            GraphShapeKey {
                b: 16,
                k_blk: 16,
                t_verify: 256,
            }
        );
        assert_eq!(
            select_active_bucket(17, 80, 16, 256),
            GraphShapeKey {
                b: 32,
                k_blk: 16,
                t_verify: 256,
            }
        );
        assert_eq!(
            select_active_bucket(64, 80, 16, 256),
            GraphShapeKey {
                b: 64,
                k_blk: 16,
                t_verify: 256,
            }
        );
        let b80_sparse = select_active_bucket(65, 80, 16, 256);
        assert!(b80_sparse.b >= 65);
        assert_eq!(
            b80_sparse,
            GraphShapeKey {
                b: 80,
                k_blk: 16,
                t_verify: 256,
            }
        );
        assert!(b80_sparse.uses_dspark(true, 80));
    }

    #[test]
    fn w4a16_mask_parsing_and_scratch_sizing() {
        let default_mask = W4a16Mask::parse(None).unwrap();
        assert!(default_mask.o_proj);
        assert!(!default_mask.qkvg && !default_mask.draft_fc && !default_mask.draft_rest);
        assert_eq!(default_mask.format_active(), "o_proj");
        assert!(default_mask.max_splitk_scratch_bytes() > 0);

        for off_spec in ["", "none", "0", "off", "false", " NONE "] {
            let off = W4a16Mask::parse(Some(off_spec)).unwrap();
            assert!(!off.any(), "expected all-off for {:?}", off_spec);
            assert_eq!(off.max_splitk_scratch_bytes(), 0);
            assert_eq!(off.format_active(), "off");
        }

        let meta = W4a16Mask::parse(Some("meta")).unwrap();
        assert!(meta.o_proj && meta.qkvg && meta.draft_fc && meta.draft_rest);
        assert_eq!(meta.format_active(), "o_proj,qkvg,draft_fc,draft_rest");
        assert!(meta.max_splitk_scratch_bytes() > 0);
        assert!(meta.max_splitk_scratch_bytes() <= 16 * 1024 * 1024);

        let sub = W4a16Mask::parse(Some(" o_proj , draft_fc ")).unwrap();
        assert!(sub.o_proj && !sub.qkvg && sub.draft_fc && !sub.draft_rest);
        assert_eq!(sub.format_active(), "o_proj,draft_fc");

        assert!(W4a16Mask::parse(Some("o_proj,bogus")).is_err());

        assert_eq!(choose_w4a16_split_k(D_KV_DIM, D_MODEL), 8);
        assert_eq!(choose_w4a16_split_k(D_MODEL, Q_DIM), 4);
        assert_eq!(choose_w4a16_split_k(D_MODEL, NUM_CAPTURE * D_MODEL), 8);
        assert_eq!(choose_w4a16_split_k(2 * D_MLP, D_MODEL), 2);
    }

    fn bf16_row(vals: &[f32]) -> Vec<u16> {
        vals.iter()
            .map(|&v| {
                let bits = v.to_bits();
                let lsb = (bits >> 16) & 1;
                (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
            })
            .collect()
    }

    #[test]
    fn verify_slot_non_greedy_is_deterministic_per_seed_and_tracks_penalties() {
        let vocab = 5;
        // 3 verify rows (2 draft proposals + 1 bonus row).
        let mut logits = Vec::new();
        logits.extend(bf16_row(&[1.5, 1.4, 1.3, 1.2, 1.1]));
        logits.extend(bf16_row(&[1.2, 1.6, 1.1, 1.4, 1.0]));
        logits.extend(bf16_row(&[1.0, 1.1, 1.7, 1.2, 1.3]));
        let draft = [0i32, 1, 2];

        let run_once = |seed: u64| {
            let params = SamplingParams {
                temperature: 0.85,
                repetition_penalty: 1.25,
                seed: Some(seed),
                ..SamplingParams::default()
            };
            let mut rng = SlotRng::new(params.seed);
            let mut history = TokenHistory::new();
            history.record_slice(&[0, 3]);
            let mut generated = vec![0i32];
            let mut probs = Vec::new();
            let mut emitted = Vec::new();
            let out = verify_slot_non_greedy(
                &logits,
                vocab,
                &draft,
                &params,
                &mut rng,
                &mut history,
                &mut generated,
                16,
                &[99],
                0,
                &mut probs,
                |tok| {
                    emitted.push(tok);
                    true
                },
            );
            (generated, emitted, out.accepted, out.next_anchor, history)
        };

        let (g1, e1, a1, n1, h1) = run_once(42);
        let (g2, e2, a2, n2, _) = run_once(42);
        assert_eq!(g1, g2);
        assert_eq!(e1, e2);
        assert_eq!(a1, a2);
        assert_eq!(n1, n2);
        // Every emitted token was recorded in TokenHistory.
        assert!(!h1.is_empty());
        assert_eq!(g1.len(), 1 + e1.len());

        // Across a batch of seeds, non-greedy verification produces diverse outputs.
        let distinct_first: std::collections::HashSet<i32> =
            (1u64..=32).map(|s| run_once(s).1[0]).collect();
        assert!(distinct_first.len() >= 2);
    }

    #[test]
    fn verify_slot_non_greedy_preserves_exact_target_distribution() {
        // Row 0 has target logits -> softmax probs; draft proposes token 0.
        let vocab = 4;
        let row0 = [0.0f32, 1.0, 2.0, 0.5];
        let mut logits = Vec::new();
        logits.extend(bf16_row(&row0));
        logits.extend(bf16_row(&row0)); // bonus row
        let draft = [0i32, 0];

        let params = SamplingParams {
            temperature: 1.0,
            ..SamplingParams::default()
        };
        let mut expected_probs = Vec::new();
        compute_target_probs_bf16(
            &logits[..vocab],
            &params,
            &TokenHistory::new(),
            &mut expected_probs,
        );

        let draws = 10_000usize;
        let mut counts = [0usize; 4];
        let mut rng = SlotRng::new(Some(0xBEEF_1234));
        let mut history = TokenHistory::new();
        let mut probs = Vec::new();

        for _ in 0..draws {
            let mut generated = Vec::new();
            let mut first_tok = -1i32;
            let _ = verify_slot_non_greedy(
                &logits,
                vocab,
                &draft,
                &params,
                &mut rng,
                &mut history,
                &mut generated,
                1, // emit exactly the first verified/corrected token
                &[],
                0,
                &mut probs,
                |tok| {
                    if first_tok == -1 {
                        first_tok = tok;
                    }
                    true
                },
            );
            counts[first_tok as usize] += 1;
        }

        for (tok, &exp_p) in expected_probs.iter().enumerate() {
            let emp_p = counts[tok] as f32 / draws as f32;
            assert!(
                (emp_p - exp_p).abs() < 0.015,
                "tok={tok}: emp={emp_p:.4}, exp={exp_p:.4}"
            );
        }
    }

    #[test]
    fn reset_slot_sampling_clears_params_and_history_on_free_and_abort() {
        let mut sampling = vec![
            SamplingParams {
                temperature: 0.7,
                repetition_penalty: 1.2,
                ..SamplingParams::default()
            },
            SamplingParams {
                temperature: 1.1,
                presence_penalty: 0.5,
                ..SamplingParams::default()
            },
        ];
        let mut history = vec![TokenHistory::new(), TokenHistory::new()];
        history[0].record_slice(&[1, 2, 3]);
        history[1].record_slice(&[4, 5]);

        reset_slot_sampling_in(&mut sampling, &mut history, 0);
        assert!(sampling[0].is_greedy());
        assert!(history[0].is_empty());
        assert!(!sampling[1].is_greedy());
        assert!(!history[1].is_empty());

        reset_all_slot_sampling_in(&mut sampling, &mut history);
        assert!(sampling.iter().all(|p| p.is_greedy()));
        assert!(history.iter().all(|h| h.is_empty()));
    }

    #[test]
    fn gpu_sampling_eligibility_and_env_toggle() {
        // Greedy -> false (uses zero-overhead GPU argmax fast path).
        let greedy = SamplingParams::default();
        assert!(!can_use_gpu_sampling(&greedy));

        // temperature > 0 -> true.
        let temp_only = SamplingParams {
            temperature: 0.7,
            ..SamplingParams::default()
        };
        assert!(can_use_gpu_sampling(&temp_only));

        // temperature > 0 + top_p -> true.
        let with_top_p = SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            ..SamplingParams::default()
        };
        assert!(can_use_gpu_sampling(&with_top_p));

        // temperature > 0 + min_p -> true.
        let with_min_p = SamplingParams {
            temperature: 0.8,
            min_p: 0.05,
            ..SamplingParams::default()
        };
        assert!(can_use_gpu_sampling(&with_min_p));

        // temperature > 0 + top_p + min_p -> true.
        let with_both = SamplingParams {
            temperature: 0.9,
            top_p: 0.95,
            min_p: 0.02,
            ..SamplingParams::default()
        };
        assert!(can_use_gpu_sampling(&with_both));

        // temperature > 0 + top_k > 0 -> false (CPU fallback).
        let with_top_k = SamplingParams {
            temperature: 0.8,
            top_k: 40,
            ..SamplingParams::default()
        };
        assert!(!can_use_gpu_sampling(&with_top_k));

        // temperature > 0 + any penalty -> false (CPU fallback).
        let with_rep = SamplingParams {
            temperature: 0.8,
            repetition_penalty: 1.15,
            ..SamplingParams::default()
        };
        assert!(!can_use_gpu_sampling(&with_rep));

        let with_pres = SamplingParams {
            temperature: 0.8,
            presence_penalty: 0.4,
            ..SamplingParams::default()
        };
        assert!(!can_use_gpu_sampling(&with_pres));

        let with_freq = SamplingParams {
            temperature: 0.8,
            frequency_penalty: 0.25,
            ..SamplingParams::default()
        };
        assert!(!can_use_gpu_sampling(&with_freq));

        // MUSE_GPU_SAMPLING env toggle: defaults ON, opt-out with 0 / false / off / no.
        assert!(gpu_sampling_enabled_from_val(None));
        assert!(gpu_sampling_enabled_from_val(Some("1")));
        assert!(gpu_sampling_enabled_from_val(Some("true")));
        assert!(gpu_sampling_enabled_from_val(Some("yes")));
        assert!(!gpu_sampling_enabled_from_val(Some("0")));
        assert!(!gpu_sampling_enabled_from_val(Some(" 0 ")));
        assert!(!gpu_sampling_enabled_from_val(Some("false")));
        assert!(!gpu_sampling_enabled_from_val(Some("OFF")));
        assert!(!gpu_sampling_enabled_from_val(Some("no")));
    }
}
