use crate::cuda_ffi::*;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::Instant;

pub const T_LAYERS: usize = 52;
pub const D_LAYERS: usize = 5;
pub const D_MODEL: usize = 6656;
pub const D_MLP: usize = 19968;
pub const Q_DIM: usize = 4096;
pub const T_KV_DIM: usize = 256;
pub const D_KV_DIM: usize = 1024;
pub const HEAD_DIM: usize = 128;
pub const VOCAB_SIZE: usize = 202048;
pub const NUM_CAPTURE: usize = 5;
// HuggingFace `hidden_states[id + 1]` is the output of decoder layers 1, 13, 25, 37, 49,
// which is captured at the top of layers 2, 14, 26, 38, 50 before those layers execute.
pub const CAPTURE_IDS: [usize; NUM_CAPTURE] = [2, 14, 26, 38, 50];

const SLOT_BYTES: usize = 8 * 1024 * 1024; // 8 MiB per pinned staging slot
const N_SLOTS: usize = 16; // 128 MiB total pinned ring buffer
const SMALL_THRESHOLD: usize = 1024 * 1024; // Coalesce tensors <= 1 MiB into batched slots

const MODEL_TARGET: u8 = 0;
const MODEL_DRAFT: u8 = 1;

#[derive(Clone, Copy)]
struct TensorRef {
    shard_idx: usize,
    file_offset: u64,
    nbytes: usize,
}

struct ShardFile {
    file: File,
    file_len: u64,
}

pub struct SafetensorsDir {
    shards: Vec<ShardFile>,
    index: HashMap<String, TensorRef>,
}

impl SafetensorsDir {
    pub fn open(model_dir: &Path) -> Result<Self> {
        let mut shard_paths: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(model_dir)
            .with_context(|| format!("Failed to read directory {}", model_dir.display()))?
        {
            let path = entry?.path();
            if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                shard_paths.push(path);
            }
        }
        shard_paths.sort();
        if shard_paths.is_empty() {
            bail!("No .safetensors files found in {}", model_dir.display());
        }

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut index = HashMap::new();

        for (shard_idx, path) in shard_paths.iter().enumerate() {
            let file =
                File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
            let file_len = file
                .metadata()
                .with_context(|| format!("Failed to stat {}", path.display()))?
                .len();
            if file_len < 8 {
                bail!("Truncated safetensors file: {}", path.display());
            }
            let mut hdr_len_bytes = [0u8; 8];
            file.read_exact_at(&mut hdr_len_bytes, 0)
                .with_context(|| format!("Failed to read header length from {}", path.display()))?;
            let hdr_len = u64::from_le_bytes(hdr_len_bytes);
            let data_base = 8u64
                .checked_add(hdr_len)
                .ok_or_else(|| anyhow!("Header length overflow in {}", path.display()))?;
            if data_base > file_len {
                bail!("Invalid header length in {}", path.display());
            }
            let mut hdr_buf = vec![0u8; hdr_len as usize];
            file.read_exact_at(&mut hdr_buf, 8)
                .with_context(|| format!("Failed to read JSON header from {}", path.display()))?;
            let hdr_str = std::str::from_utf8(&hdr_buf)
                .with_context(|| format!("Invalid UTF-8 header in {}", path.display()))?;
            let hdr_val: Value = serde_json::from_str(hdr_str)
                .with_context(|| format!("Invalid JSON header in {}", path.display()))?;
            if let Value::Object(map) = hdr_val {
                for (k, v) in map {
                    if k == "__metadata__" {
                        continue;
                    }
                    if let Some(offsets) = v.get("data_offsets").and_then(|o| o.as_array()) {
                        if offsets.len() == 2 {
                            let a = offsets[0].as_u64().ok_or_else(|| {
                                anyhow!(
                                    "Invalid non-u64 start offset for tensor '{}' in {}",
                                    k,
                                    path.display()
                                )
                            })?;
                            let b = offsets[1].as_u64().ok_or_else(|| {
                                anyhow!(
                                    "Invalid non-u64 end offset for tensor '{}' in {}",
                                    k,
                                    path.display()
                                )
                            })?;
                            if b < a {
                                bail!(
                                    "Invalid data_offsets [{}, {}] for tensor '{}' in {}",
                                    a,
                                    b,
                                    k,
                                    path.display()
                                );
                            }
                            let nbytes = (b - a) as usize;
                            let file_offset = data_base.checked_add(a).ok_or_else(|| {
                                anyhow!("Tensor '{}' offset overflow in {}", k, path.display())
                            })?;
                            let end = file_offset.checked_add(nbytes as u64).ok_or_else(|| {
                                anyhow!("Tensor '{}' length overflow in {}", k, path.display())
                            })?;
                            if end > file_len {
                                bail!("Tensor '{}' out of bounds in {}", k, path.display());
                            }
                            index.insert(
                                k,
                                TensorRef {
                                    shard_idx,
                                    file_offset,
                                    nbytes,
                                },
                            );
                        }
                    }
                }
            }
            shards.push(ShardFile { file, file_len });
        }

        Ok(Self { shards, index })
    }

    fn tensor_ref(&self, name: &str) -> Result<TensorRef> {
        self.index
            .get(name)
            .copied()
            .ok_or_else(|| anyhow!("Missing tensor '{}' in safetensors directory", name))
    }

    pub fn read_f32_scalar(&self, name: &str) -> Result<f32> {
        let tr = self.tensor_ref(name)?;
        if tr.nbytes < 4 {
            bail!("Scalar tensor '{}' has {} bytes (< 4)", name, tr.nbytes);
        }
        let mut buf = [0u8; 4];
        self.shards[tr.shard_idx]
            .file
            .read_exact_at(&mut buf, tr.file_offset)
            .with_context(|| format!("Failed to read scalar tensor '{}'", name))?;
        Ok(f32::from_le_bytes(buf))
    }

    pub fn read_f32_scalar_opt(&self, name: &str) -> Result<Option<f32>> {
        if !self.index.contains_key(name) {
            return Ok(None);
        }
        self.read_f32_scalar(name).map(Some)
    }

    #[inline]
    fn read_exact_at(&self, shard_idx: usize, file_offset: u64, dst: &mut [u8]) -> Result<()> {
        let shard = &self.shards[shard_idx];
        debug_assert!(file_offset + dst.len() as u64 <= shard.file_len);
        shard.file.read_exact_at(dst, file_offset).with_context(|| {
            format!(
                "pread failed on shard {} at offset {} ({} bytes)",
                shard_idx,
                file_offset,
                dst.len()
            )
        })
    }
}

pub struct Nvfp4Weight {
    pub w: DeviceBuf,
    pub s: Option<DeviceBuf>,
    pub s_swz: Option<DeviceBuf>,
    pub s2: f32,
    pub x_s2: f32,
}

pub struct TargetLayer {
    pub input_ln: DeviceBuf,
    pub post_attn_ln: DeviceBuf,
    pub pre_ffn_ln: DeviceBuf,
    pub post_ffn_ln: DeviceBuf,
    pub qkvg_proj: Nvfp4Weight,
    pub o_proj: Nvfp4Weight,
    pub mlp_gu_proj: Nvfp4Weight,
    pub mlp_down: Nvfp4Weight,
    pub s_v_ratio: f32,
    pub s_gate_ratio: f32,
    pub s_up_ratio: f32,
    pub is_swa: bool,
}

pub struct DraftLayer {
    pub input_ln: DeviceBuf,
    pub post_attn_ln: DeviceBuf,
    pub q_norm: DeviceBuf,
    pub k_norm: DeviceBuf,
    pub attn_conv_base: DeviceBuf,
    pub attn_conv_proj: DeviceBuf,
    pub mlp_conv_base: DeviceBuf,
    pub mlp_conv_proj: DeviceBuf,
    pub qkv_proj: Nvfp4Weight,
    pub k_proj: Nvfp4Weight,
    pub v_proj: Nvfp4Weight,
    pub o_proj: Nvfp4Weight,
    pub mlp_gu_proj: Nvfp4Weight,
    pub mlp_down: Nvfp4Weight,
    pub s_v_ratio: f32,
    pub s_up_ratio: f32,
}

pub struct LoadTimings {
    pub headers_ms: f64,
    pub alloc_ms: f64,
    pub transfer_ms: f64,
    pub read_cpu_ms: f64,
    pub swizzle_cpu_ms: f64,
    pub total_bytes: usize,
}

pub struct ModelWeights {
    pub embed_w: Nvfp4Weight,
    pub t_norm: DeviceBuf,
    pub lm_head_w: Nvfp4Weight,
    pub t_layers: Vec<TargetLayer>,
    pub d_fc: Nvfp4Weight,
    pub d_hnorm: DeviceBuf,
    pub d_norm: DeviceBuf,
    pub sel_proj: DeviceBuf,
    pub sel_pred: DeviceBuf,
    pub sel_succ: DeviceBuf,
    pub d_layers: Vec<DraftLayer>,
    pub vram_target_bytes: usize,
    pub vram_draft_bytes: usize,
}

#[derive(Clone, Copy)]
struct DeferredBuf {
    offset: usize,
    bytes: usize,
}

impl DeferredBuf {
    fn resolve(self, arena: &DeviceArena) -> Result<DeviceBuf> {
        arena.buf_at(self.offset, self.bytes)
    }
}

struct DeferredNvfp4 {
    w: DeferredBuf,
    s: Option<DeferredBuf>,
    s_swz: Option<DeferredBuf>,
    s2: f32,
    x_s2: f32,
}

impl DeferredNvfp4 {
    fn resolve(self, arena: &DeviceArena) -> Result<Nvfp4Weight> {
        Ok(Nvfp4Weight {
            w: self.w.resolve(arena)?,
            s: match self.s {
                Some(b) => Some(b.resolve(arena)?),
                None => None,
            },
            s_swz: match self.s_swz {
                Some(b) => Some(b.resolve(arena)?),
                None => None,
            },
            s2: self.s2,
            x_s2: self.x_s2,
        })
    }
}

struct DeferredTargetLayer {
    input_ln: DeferredBuf,
    post_attn_ln: DeferredBuf,
    pre_ffn_ln: DeferredBuf,
    post_ffn_ln: DeferredBuf,
    qkvg_proj: DeferredNvfp4,
    o_proj: DeferredNvfp4,
    mlp_gu_proj: DeferredNvfp4,
    mlp_down: DeferredNvfp4,
    s_v_ratio: f32,
    s_gate_ratio: f32,
    s_up_ratio: f32,
    is_swa: bool,
}

struct DeferredDraftLayer {
    input_ln: DeferredBuf,
    post_attn_ln: DeferredBuf,
    q_norm: DeferredBuf,
    k_norm: DeferredBuf,
    attn_conv_base: DeferredBuf,
    attn_conv_proj: DeferredBuf,
    mlp_conv_base: DeferredBuf,
    mlp_conv_proj: DeferredBuf,
    qkv_proj: DeferredNvfp4,
    k_proj: DeferredNvfp4,
    v_proj: DeferredNvfp4,
    o_proj: DeferredNvfp4,
    mlp_gu_proj: DeferredNvfp4,
    mlp_down: DeferredNvfp4,
    s_v_ratio: f32,
    s_up_ratio: f32,
}

#[derive(Clone, Copy)]
struct SmallCopyItem {
    model: u8,
    shard_idx: usize,
    file_offset: u64,
    dst_arena_off: usize,
    nbytes: usize,
}

enum ChunkJob {
    Raw {
        model: u8,
        shard_idx: usize,
        file_offset: u64,
        dst_arena_off: usize,
        nbytes: usize,
    },
    SmallBatch {
        sort_key: (u8, usize, u64),
        items: Vec<SmallCopyItem>,
    },
    Swizzle {
        model: u8,
        shard_idx: usize,
        file_offset: u64,
        dst_arena_off: usize,
        valid_rows: usize,
        s_cols: usize,
        s_pad: usize,
        out_bytes: usize,
    },
}

impl ChunkJob {
    fn sort_key(&self) -> (u8, usize, u64) {
        match self {
            ChunkJob::Raw {
                model,
                shard_idx,
                file_offset,
                ..
            } => (*model, *shard_idx, *file_offset),
            ChunkJob::SmallBatch { sort_key, .. } => *sort_key,
            ChunkJob::Swizzle {
                model,
                shard_idx,
                file_offset,
                ..
            } => (*model, *shard_idx, *file_offset),
        }
    }
}

struct LoadPlanner {
    arena_cursor: usize,
    jobs: Vec<ChunkJob>,
    small_items: Vec<SmallCopyItem>,
}

impl LoadPlanner {
    fn new() -> Self {
        Self {
            arena_cursor: 0,
            jobs: Vec::with_capacity(2500),
            small_items: Vec::with_capacity(300),
        }
    }

    fn reserve(&mut self, bytes: usize) -> DeferredBuf {
        let offset = DeviceArena::align_up(self.arena_cursor);
        self.arena_cursor = offset + bytes;
        DeferredBuf { offset, bytes }
    }

    fn push_raw_copy(
        &mut self,
        model: u8,
        shard_idx: usize,
        file_offset: u64,
        dst_arena_off: usize,
        nbytes: usize,
    ) {
        if nbytes == 0 {
            return;
        }
        if nbytes <= SMALL_THRESHOLD {
            self.small_items.push(SmallCopyItem {
                model,
                shard_idx,
                file_offset,
                dst_arena_off,
                nbytes,
            });
            return;
        }
        let mut done = 0usize;
        while done < nbytes {
            let chunk = (nbytes - done).min(SLOT_BYTES);
            self.jobs.push(ChunkJob::Raw {
                model,
                shard_idx,
                file_offset: file_offset + done as u64,
                dst_arena_off: dst_arena_off + done,
                nbytes: chunk,
            });
            done += chunk;
        }
    }

    fn push_swizzle_copy(
        &mut self,
        model: u8,
        shard_idx: usize,
        file_offset: u64,
        dst_arena_off: usize,
        n_rows: usize,
        s_cols: usize,
        s_pad: usize,
    ) -> Result<()> {
        let total_tile_r = (n_rows + 127) >> 7;
        let strip_bytes = 128 * s_pad;
        if total_tile_r == 0 || strip_bytes == 0 {
            return Ok(());
        }
        if strip_bytes > SLOT_BYTES {
            bail!(
                "scale strip {} bytes exceeds staging slot {} bytes",
                strip_bytes,
                SLOT_BYTES
            );
        }
        let max_tiles = (SLOT_BYTES / strip_bytes).max(1);

        let mut tile_r = 0usize;
        while tile_r < total_tile_r {
            let tile_end = (tile_r + max_tiles).min(total_tile_r);
            let r_start = tile_r * 128;
            let r_end = (tile_end * 128).min(n_rows);
            let valid_rows = r_end - r_start;
            let out_bytes = (tile_end - tile_r) * strip_bytes;

            self.jobs.push(ChunkJob::Swizzle {
                model,
                shard_idx,
                file_offset: file_offset + (r_start * s_cols) as u64,
                dst_arena_off: dst_arena_off + tile_r * strip_bytes,
                valid_rows,
                s_cols,
                s_pad,
                out_bytes,
            });
            tile_r = tile_end;
        }
        Ok(())
    }

    fn plan_upload(
        &mut self,
        st: &SafetensorsDir,
        model: u8,
        name: &str,
        vram: &mut usize,
    ) -> Result<DeferredBuf> {
        let tr = st.tensor_ref(name)?;
        let buf = self.reserve(tr.nbytes);
        self.push_raw_copy(model, tr.shard_idx, tr.file_offset, buf.offset, tr.nbytes);
        *vram += tr.nbytes;
        Ok(buf)
    }

    fn plan_nvfp4(
        &mut self,
        st: &SafetensorsDir,
        model: u8,
        prefix: &str,
        vram: &mut usize,
        n_rows: usize,
        k_cols: usize,
        build_swz: bool,
    ) -> Result<DeferredNvfp4> {
        let w = self.plan_upload(st, model, &format!("{}.weight", prefix), vram)?;
        let s2 = st.read_f32_scalar(&format!("{}.weight_scale_2", prefix))?;
        if !build_swz {
            let s = self.plan_upload(st, model, &format!("{}.weight_scale", prefix), vram)?;
            Ok(DeferredNvfp4 {
                w,
                s: Some(s),
                s_swz: None,
                s2,
                x_s2: 1.0,
            })
        } else {
            let tr_s = st.tensor_ref(&format!("{}.weight_scale", prefix))?;
            let s_cols = k_cols >> 4;
            let expected_s = n_rows * s_cols;
            if tr_s.nbytes < expected_s {
                bail!(
                    "Tensor '{}.weight_scale' truncated: got {} bytes, expected >= {}",
                    prefix,
                    tr_s.nbytes,
                    expected_s
                );
            }
            let n_pad = ((n_rows + 127) >> 7) << 7;
            let s_pad = ((s_cols + 3) >> 2) << 2;
            let swz_bytes = n_pad * s_pad;
            let s_swz = self.reserve(swz_bytes);
            self.push_swizzle_copy(
                model,
                tr_s.shard_idx,
                tr_s.file_offset,
                s_swz.offset,
                n_rows,
                s_cols,
                s_pad,
            )?;
            *vram += swz_bytes;
            Ok(DeferredNvfp4 {
                w,
                s: None,
                s_swz: Some(s_swz),
                s2,
                x_s2: 1.0,
            })
        }
    }

    fn plan_fused_nvfp4(
        &mut self,
        st: &SafetensorsDir,
        model: u8,
        prefixes: &[String],
        n_list: &[usize],
        k_cols: usize,
        vram: &mut usize,
    ) -> Result<(DeferredNvfp4, Vec<f32>)> {
        let n_tot: usize = n_list.iter().sum();
        let k_half = k_cols >> 1;
        let s_cols = k_cols >> 4;
        let n_pad = ((n_tot + 127) >> 7) << 7;
        let s_pad = ((s_cols + 3) >> 2) << 2;

        let w_bytes = n_tot * k_half;
        let swz_bytes = n_pad * s_pad;
        let w = self.reserve(w_bytes);
        let s_swz = self.reserve(swz_bytes);
        let mut s2_out = Vec::with_capacity(prefixes.len());

        let mut row_off = 0usize;
        for (idx, prefix) in prefixes.iter().enumerate() {
            let nr = n_list[idx];
            if nr % 128 != 0 {
                bail!(
                    "Fused NVFP4 sub-tensor '{}' row count {} must be a multiple of 128",
                    prefix,
                    nr
                );
            }
            let s2 = st.read_f32_scalar(&format!("{}.weight_scale_2", prefix))?;
            s2_out.push(s2);

            let tr_w = st.tensor_ref(&format!("{}.weight", prefix))?;
            let copy_len = nr * k_half;
            if tr_w.nbytes < copy_len {
                bail!(
                    "Tensor '{}.weight' truncated: got {} bytes, expected >= {}",
                    prefix,
                    tr_w.nbytes,
                    copy_len
                );
            }
            self.push_raw_copy(
                model,
                tr_w.shard_idx,
                tr_w.file_offset,
                w.offset + row_off * k_half,
                copy_len,
            );

            let tr_s = st.tensor_ref(&format!("{}.weight_scale", prefix))?;
            let expected_s = nr * s_cols;
            if tr_s.nbytes < expected_s {
                bail!(
                    "Tensor '{}.weight_scale' truncated: got {} bytes, expected >= {}",
                    prefix,
                    tr_s.nbytes,
                    expected_s
                );
            }
            // Since row_off and nr are multiples of 128, each sub-tensor occupies
            // a disjoint contiguous range of 128-row swizzle tiles: offset = row_off * s_pad.
            self.push_swizzle_copy(
                model,
                tr_s.shard_idx,
                tr_s.file_offset,
                s_swz.offset + row_off * s_pad,
                nr,
                s_cols,
                s_pad,
            )?;
            row_off += nr;
        }

        *vram += w_bytes + swz_bytes;
        let s2 = s2_out[0];
        Ok((
            DeferredNvfp4 {
                w,
                s: None,
                s_swz: Some(s_swz),
                s2,
                x_s2: 1.0,
            },
            s2_out,
        ))
    }

    fn finalize_jobs(&mut self) {
        if !self.small_items.is_empty() {
            self.small_items
                .sort_by_key(|it| (it.model, it.shard_idx, it.file_offset));
            let mut batch: Vec<SmallCopyItem> = Vec::new();
            let mut batch_bytes = 0usize;
            for it in self.small_items.drain(..) {
                if !batch.is_empty() && batch_bytes + it.nbytes > SLOT_BYTES {
                    let first = batch[0];
                    self.jobs.push(ChunkJob::SmallBatch {
                        sort_key: (first.model, first.shard_idx, first.file_offset),
                        items: std::mem::take(&mut batch),
                    });
                    batch_bytes = 0;
                }
                batch_bytes += it.nbytes;
                batch.push(it);
            }
            if !batch.is_empty() {
                let first = batch[0];
                self.jobs.push(ChunkJob::SmallBatch {
                    sort_key: (first.model, first.shard_idx, first.file_offset),
                    items: batch,
                });
            }
        }
        // Sort all chunks by (model, shard_idx, file_offset) for sequential NVMe/page-cache I/O
        self.jobs.sort_by_key(|j| j.sort_key());
    }
}

/// Fast 128x4 NVFP4 scale swizzle into pinned staging memory.
/// Bit-identical to `host_swizzle_128x4_off(r, c, s_pad) =
///   (tile_r * (s_pad >> 2) + tile_c) * 512 + (r_in & 31) * 16 + (r_in >> 5) * 4 + c_in`.
#[inline]
fn swizzle_128x4_chunk(raw: &[u8], dst: &mut [u8], valid_rows: usize, s_cols: usize, s_pad: usize) {
    let n_tile_c = s_pad >> 2;
    let strip_bytes = n_tile_c * 512; // == 128 * s_pad
    let n_tile_r = dst.len() / strip_bytes;
    let fast_u32 = s_cols == s_pad;

    for local_tr in 0..n_tile_r {
        let row_base = local_tr * 128;
        let tile_rows = valid_rows.saturating_sub(row_base).min(128);
        let tile_dst_base = local_tr * strip_bytes;

        if tile_rows < 128 || !fast_u32 {
            dst[tile_dst_base..tile_dst_base + strip_bytes].fill(0);
        }

        if fast_u32 {
            let src_ptr = raw.as_ptr();
            let dst_ptr = dst.as_mut_ptr();
            for r_in in 0..tile_rows {
                let src_row_off = (row_base + r_in) * s_cols;
                let in_tile_off = tile_dst_base + ((r_in & 31) << 4) + ((r_in >> 5) << 2);
                unsafe {
                    let mut s_p = src_ptr.add(src_row_off);
                    let mut d_p = dst_ptr.add(in_tile_off);
                    for _ in 0..n_tile_c {
                        ptr::copy_nonoverlapping(s_p, d_p, 4);
                        s_p = s_p.add(4);
                        d_p = d_p.add(512);
                    }
                }
            }
        } else {
            for r_in in 0..tile_rows {
                let src_row_off = (row_base + r_in) * s_cols;
                let in_tile_off = tile_dst_base + ((r_in & 31) << 4) + ((r_in >> 5) << 2);
                for c in 0..s_cols {
                    let tile_c = c >> 2;
                    let c_in = c & 3;
                    dst[in_tile_off + (tile_c << 9) + c_in] = raw[src_row_off + c];
                }
            }
        }
    }
}

/// Exclusively owned 8 MiB page-locked staging slot (`!Copy`, `!Clone`, `!Sync`).
/// Moved by value between `free_tx`/`free_rx`, worker threads, `ready_tx`/`ready_rx`,
/// and `DmaTransfer::in_flight` so a worker can never access a slot while GPU DMA reads it.
struct PinnedSlot {
    id: usize,
    buf: PinnedHostBuf,
}

impl PinnedSlot {
    fn alloc(id: usize, bytes: usize) -> Result<Self> {
        Ok(Self {
            id,
            buf: PinnedHostBuf::alloc(bytes)?,
        })
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.buf.as_ptr()
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        self.buf.as_mut_slice()
    }
}

enum ReadyPayload {
    Single {
        dst_arena_off: usize,
        nbytes: usize,
    },
    Batch {
        /// (slot_byte_offset, dst_arena_off, nbytes)
        copies: Vec<(usize, usize, usize)>,
    },
}

struct ReadySlot {
    slot: PinnedSlot,
    payload: ReadyPayload,
}

/// RAII owner of the async H2D copy stream, per-slot completion events, and all
/// currently in-flight `PinnedSlot`s.
///
/// `Drop` unconditionally calls `cudaStreamSynchronize(copy_stream)` before dropping
/// any in-flight `PinnedSlot` (which calls `cudaFreeHost`), preventing premature frees
/// even on early `?` error returns.
struct DmaTransfer {
    copy_stream: cudaStream_t,
    slot_events: Vec<cudaEvent_t>,
    in_flight: VecDeque<PinnedSlot>,
}

impl DmaTransfer {
    fn new(n_slots: usize) -> Result<Self> {
        let mut copy_stream: cudaStream_t = ptr::null_mut();
        cuda_check(
            unsafe { cudaStreamCreateWithFlags(&mut copy_stream, CUDA_STREAM_NON_BLOCKING) },
            "cudaStreamCreateWithFlags(copy_stream)",
        )?;
        let mut dma = Self {
            copy_stream,
            slot_events: Vec::with_capacity(n_slots),
            in_flight: VecDeque::with_capacity(n_slots),
        };
        for _ in 0..n_slots {
            let mut ev: cudaEvent_t = ptr::null_mut();
            cuda_check(
                unsafe { cudaEventCreateWithFlags(&mut ev, CUDA_EVENT_DISABLE_TIMING) },
                "cudaEventCreateWithFlags(slot)",
            )?;
            dma.slot_events.push(ev);
        }
        Ok(dma)
    }

    #[inline]
    fn in_flight_len(&self) -> usize {
        self.in_flight.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.in_flight.is_empty()
    }

    fn submit(
        &mut self,
        slot: PinnedSlot,
        gpu_base_ptr: *mut u8,
        payload: ReadyPayload,
    ) -> Result<()> {
        let slot_id = slot.id;
        let slot_ptr = slot.as_ptr();
        // Transfer ownership into `in_flight` BEFORE launching async DMA so that if
        // any cudaMemcpyAsync or cudaEventRecord fails, `Drop` still synchronizes
        // `copy_stream` before freeing this pinned buffer.
        self.in_flight.push_back(slot);

        match payload {
            ReadyPayload::Single {
                dst_arena_off,
                nbytes,
            } => {
                cuda_check(
                    unsafe {
                        cudaMemcpyAsync(
                            gpu_base_ptr.add(dst_arena_off) as *mut c_void,
                            slot_ptr as *const c_void,
                            nbytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            self.copy_stream,
                        )
                    },
                    "cudaMemcpyAsync(chunk)",
                )?;
            }
            ReadyPayload::Batch { copies } => {
                for (slot_off, dst_arena_off, nbytes) in copies {
                    cuda_check(
                        unsafe {
                            cudaMemcpyAsync(
                                gpu_base_ptr.add(dst_arena_off) as *mut c_void,
                                slot_ptr.add(slot_off) as *const c_void,
                                nbytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                self.copy_stream,
                            )
                        },
                        "cudaMemcpyAsync(small)",
                    )?;
                }
            }
        }
        cuda_check(
            unsafe { cudaEventRecord(self.slot_events[slot_id], self.copy_stream) },
            "cudaEventRecord(slot)",
        )?;
        Ok(())
    }

    fn try_reclaim_one(&mut self) -> Option<PinnedSlot> {
        let front = self.in_flight.front()?;
        if unsafe { cudaEventQuery(self.slot_events[front.id]) } == CUDA_RT_SUCCESS {
            self.in_flight.pop_front()
        } else {
            None
        }
    }

    fn wait_oldest(&mut self) -> Result<Option<PinnedSlot>> {
        let Some(front) = self.in_flight.front() else {
            return Ok(None);
        };
        cuda_check(
            unsafe { cudaEventSynchronize(self.slot_events[front.id]) },
            "cudaEventSynchronize(slot)",
        )?;
        Ok(self.in_flight.pop_front())
    }

    fn finish(&mut self) -> Result<()> {
        cuda_check(
            unsafe { cudaStreamSynchronize(self.copy_stream) },
            "cudaStreamSynchronize(copy_stream)",
        )?;
        self.in_flight.clear();
        Ok(())
    }
}

impl Drop for DmaTransfer {
    fn drop(&mut self) {
        if !self.copy_stream.is_null() {
            unsafe {
                let _ = cudaStreamSynchronize(self.copy_stream);
            }
        }
        self.in_flight.clear();
        for ev in self.slot_events.drain(..) {
            if !ev.is_null() {
                unsafe {
                    let _ = cudaEventDestroy(ev);
                }
            }
        }
        if !self.copy_stream.is_null() {
            unsafe {
                let _ = cudaStreamDestroy(self.copy_stream);
            }
            self.copy_stream = ptr::null_mut();
        }
    }
}

/// Executes all planned `ChunkJob`s using a pool of CPU worker threads doing
/// parallel `pread` + `u32` scale swizzle into exclusively owned 8 MiB `PinnedSlot`s,
/// overlapped with back-to-back `cudaMemcpyAsync` DMA on a dedicated copy stream.
fn execute_transfer_pipeline(
    st_target: &SafetensorsDir,
    st_draft: &SafetensorsDir,
    arena: &DeviceArena,
    slots: Vec<PinnedSlot>,
    jobs: &[ChunkJob],
) -> Result<(f64, f64)> {
    if jobs.is_empty() {
        return Ok((0.0, 0.0));
    }

    let n_slots = slots.len();
    let mut dma = DmaTransfer::new(n_slots)?;

    let (free_tx, free_rx) = mpsc::channel::<PinnedSlot>();
    for slot in slots {
        free_tx
            .send(slot)
            .map_err(|_| anyhow!("Failed to seed pinned staging slot channel"))?;
    }
    let free_rx = Mutex::new(free_rx);

    let next_job = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);
    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let read_ns_total = AtomicU64::new(0);
    let swizzle_ns_total = AtomicU64::new(0);

    let num_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .clamp(4, 16)
        .min(jobs.len());

    let gpu_base_ptr = arena.base_ptr();

    let dma_result: Result<()> = std::thread::scope(|s| {
        // Move `free_tx` into the scope closure so dropping it on normal or early `?`
        // exit disconnects `free_rx` and unblocks any waiting workers before join.
        let free_tx = free_tx;
        let (ready_tx, ready_rx) = mpsc::channel::<ReadySlot>();

        for _ in 0..num_workers {
            let tx = ready_tx.clone();
            let free_rx = &free_rx;
            let next_job = &next_job;
            let aborted = &aborted;
            let first_err = &first_err;
            let read_ns_total = &read_ns_total;
            let swizzle_ns_total = &swizzle_ns_total;

            s.spawn(move || {
                let mut raw_scratch: Vec<u8> = Vec::new();
                loop {
                    if aborted.load(Ordering::Acquire) {
                        break;
                    }
                    let job_idx = next_job.fetch_add(1, Ordering::Relaxed);
                    if job_idx >= jobs.len() {
                        break;
                    }

                    // Acquire an exclusively owned pinned staging slot by value.
                    let mut slot = match free_rx.lock().unwrap().recv() {
                        Ok(slot) => slot,
                        Err(_) => break,
                    };
                    if aborted.load(Ordering::Acquire) {
                        break;
                    }

                    let slot_slice = slot.as_mut_slice();

                    let res: Result<ReadyPayload> = match &jobs[job_idx] {
                        ChunkJob::Raw {
                            model,
                            shard_idx,
                            file_offset,
                            dst_arena_off,
                            nbytes,
                        } => {
                            let st = if *model == MODEL_TARGET {
                                st_target
                            } else {
                                st_draft
                            };
                            let t0 = Instant::now();
                            st.read_exact_at(*shard_idx, *file_offset, &mut slot_slice[..*nbytes])
                                .map(|()| {
                                    read_ns_total.fetch_add(
                                        t0.elapsed().as_nanos() as u64,
                                        Ordering::Relaxed,
                                    );
                                    ReadyPayload::Single {
                                        dst_arena_off: *dst_arena_off,
                                        nbytes: *nbytes,
                                    }
                                })
                        }
                        ChunkJob::SmallBatch { items, .. } => {
                            let mut copies = Vec::with_capacity(items.len());
                            let mut cursor = 0usize;
                            let t0 = Instant::now();
                            let mut err = None;
                            for it in items {
                                let st = if it.model == MODEL_TARGET {
                                    st_target
                                } else {
                                    st_draft
                                };
                                if let Err(e) = st.read_exact_at(
                                    it.shard_idx,
                                    it.file_offset,
                                    &mut slot_slice[cursor..cursor + it.nbytes],
                                ) {
                                    err = Some(e);
                                    break;
                                }
                                copies.push((cursor, it.dst_arena_off, it.nbytes));
                                cursor += it.nbytes;
                            }
                            read_ns_total
                                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            match err {
                                Some(e) => Err(e),
                                None => Ok(ReadyPayload::Batch { copies }),
                            }
                        }
                        ChunkJob::Swizzle {
                            model,
                            shard_idx,
                            file_offset,
                            dst_arena_off,
                            valid_rows,
                            s_cols,
                            s_pad,
                            out_bytes,
                        } => {
                            let st = if *model == MODEL_TARGET {
                                st_target
                            } else {
                                st_draft
                            };
                            let raw_bytes = valid_rows * s_cols;
                            if raw_scratch.len() < raw_bytes {
                                raw_scratch.resize(raw_bytes, 0);
                            }
                            let t0 = Instant::now();
                            match st.read_exact_at(
                                *shard_idx,
                                *file_offset,
                                &mut raw_scratch[..raw_bytes],
                            ) {
                                Ok(()) => {
                                    let t1 = Instant::now();
                                    read_ns_total.fetch_add(
                                        t1.duration_since(t0).as_nanos() as u64,
                                        Ordering::Relaxed,
                                    );
                                    swizzle_128x4_chunk(
                                        &raw_scratch[..raw_bytes],
                                        &mut slot_slice[..*out_bytes],
                                        *valid_rows,
                                        *s_cols,
                                        *s_pad,
                                    );
                                    swizzle_ns_total.fetch_add(
                                        t1.elapsed().as_nanos() as u64,
                                        Ordering::Relaxed,
                                    );
                                    Ok(ReadyPayload::Single {
                                        dst_arena_off: *dst_arena_off,
                                        nbytes: *out_bytes,
                                    })
                                }
                                Err(e) => Err(e),
                            }
                        }
                    };

                    match res {
                        Ok(payload) => {
                            if tx.send(ReadySlot { slot, payload }).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            aborted.store(true, Ordering::Release);
                            let mut err_guard = first_err.lock().unwrap();
                            if err_guard.is_none() {
                                *err_guard = Some(e);
                            }
                            break;
                        }
                    }
                }
            });
        }

        // Drop original sender so ready_rx disconnects as soon as all workers finish
        drop(ready_tx);

        // Ensure workers abort immediately on any early DMA error (`?`) before scope joins
        struct AbortOnDrop<'a>(&'a AtomicBool);
        impl Drop for AbortOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _abort_guard = AbortOnDrop(&aborted);

        // Main thread acts as the dedicated async DMA submitter + slot recycler
        let mut completed_chunks = 0usize;
        let total_chunks = jobs.len();

        while completed_chunks < total_chunks && !aborted.load(Ordering::Acquire) {
            // 1. Non-blockingly reclaim any slots whose GPU DMA has already completed
            while let Some(slot) = dma.try_reclaim_one() {
                let _ = free_tx.send(slot);
            }

            // 2. If all slots are in flight, wait on the oldest DMA so workers can continue
            if dma.in_flight_len() >= n_slots {
                if let Some(slot) = dma.wait_oldest()? {
                    let _ = free_tx.send(slot);
                }
                continue;
            }

            // 3. Receive next ready slot (never block in recv while holding in-flight slots)
            let maybe_ready = if !dma.is_empty() {
                match ready_rx.try_recv() {
                    Ok(item) => Some(item),
                    Err(mpsc::TryRecvError::Empty) => {
                        if let Some(slot) = dma.wait_oldest()? {
                            let _ = free_tx.send(slot);
                        }
                        None
                    }
                    Err(mpsc::TryRecvError::Disconnected) => break,
                }
            } else {
                match ready_rx.recv() {
                    Ok(item) => Some(item),
                    Err(_) => break,
                }
            };

            if let Some(ReadySlot { slot, payload }) = maybe_ready {
                dma.submit(slot, gpu_base_ptr, payload)?;
                completed_chunks += 1;
            }
        }

        // Wait for all remaining GPU DMAs on copy_stream to finish
        dma.finish()?;
        Ok(())
    });

    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }
    dma_result?;

    let read_cpu_ms = read_ns_total.load(Ordering::Relaxed) as f64 / 1e6;
    let swizzle_cpu_ms = swizzle_ns_total.load(Ordering::Relaxed) as f64 / 1e6;
    Ok((read_cpu_ms, swizzle_cpu_ms))
}

impl ModelWeights {
    #[allow(dead_code)]
    pub fn load(target_dir: &Path, draft_dir: &Path) -> Result<Self> {
        let (weights, _timings) = Self::load_timed(target_dir, draft_dir)?;
        Ok(weights)
    }

    pub fn load_timed(target_dir: &Path, draft_dir: &Path) -> Result<(Self, LoadTimings)> {
        let t_hdr = Instant::now();
        let st_target = SafetensorsDir::open(target_dir)?;
        let st_draft = SafetensorsDir::open(draft_dir)?;

        let mut planner = LoadPlanner::new();
        let mut vram_t = 0usize;
        let mut vram_d = 0usize;

        let embed_w = planner.plan_nvfp4(
            &st_target,
            MODEL_TARGET,
            "model.language_model.embed_tokens",
            &mut vram_t,
            0,
            0,
            false,
        )?;
        let t_norm = planner.plan_upload(
            &st_target,
            MODEL_TARGET,
            "model.language_model.norm.weight",
            &mut vram_t,
        )?;
        let lm_head_w = planner.plan_nvfp4(
            &st_target,
            MODEL_TARGET,
            "lm_head",
            &mut vram_t,
            VOCAB_SIZE,
            D_MODEL,
            true,
        )?;

        let mut d_t_layers = Vec::with_capacity(T_LAYERS);
        for l in 0..T_LAYERS {
            let p = format!("model.language_model.layers.{}", l);
            let is_swa = (l % 4) != 3;
            let input_ln = planner.plan_upload(
                &st_target,
                MODEL_TARGET,
                &format!("{}.input_layernorm.weight", p),
                &mut vram_t,
            )?;
            let post_attn_ln = planner.plan_upload(
                &st_target,
                MODEL_TARGET,
                &format!("{}.post_attention_layernorm.weight", p),
                &mut vram_t,
            )?;
            let pre_ffn_ln = planner.plan_upload(
                &st_target,
                MODEL_TARGET,
                &format!("{}.pre_feedforward_layernorm.weight", p),
                &mut vram_t,
            )?;
            let post_ffn_ln = planner.plan_upload(
                &st_target,
                MODEL_TARGET,
                &format!("{}.post_feedforward_layernorm.weight", p),
                &mut vram_t,
            )?;

            let (qkvg_proj, s2_qkvg) = planner.plan_fused_nvfp4(
                &st_target,
                MODEL_TARGET,
                &[
                    format!("{}.self_attn.q_proj", p),
                    format!("{}.self_attn.k_proj", p),
                    format!("{}.self_attn.v_proj", p),
                    format!("{}.self_attn.gate_proj", p),
                ],
                &[Q_DIM, T_KV_DIM, T_KV_DIM, Q_DIM],
                D_MODEL,
                &mut vram_t,
            )?;
            let s_v_ratio = s2_qkvg[2] / s2_qkvg[0];
            let s_gate_ratio = s2_qkvg[3] / s2_qkvg[0];

            let o_proj = planner.plan_nvfp4(
                &st_target,
                MODEL_TARGET,
                &format!("{}.self_attn.o_proj", p),
                &mut vram_t,
                D_MODEL,
                Q_DIM,
                true,
            )?;
            let (mut mlp_gu_proj, s2_gu) = planner.plan_fused_nvfp4(
                &st_target,
                MODEL_TARGET,
                &[format!("{}.mlp.gate_proj", p), format!("{}.mlp.up_proj", p)],
                &[D_MLP, D_MLP],
                D_MODEL,
                &mut vram_t,
            )?;
            if let Some(xs2) =
                st_target.read_f32_scalar_opt(&format!("{}.mlp.gate_proj.input_scale", p))?
            {
                if xs2.is_finite() && xs2 > 0.0 {
                    mlp_gu_proj.x_s2 = xs2;
                }
            }
            let s_up_ratio = s2_gu[1] / s2_gu[0];
            let mut mlp_down = planner.plan_nvfp4(
                &st_target,
                MODEL_TARGET,
                &format!("{}.mlp.down_proj", p),
                &mut vram_t,
                D_MODEL,
                D_MLP,
                true,
            )?;
            if let Some(xs2) =
                st_target.read_f32_scalar_opt(&format!("{}.mlp.down_proj.input_scale", p))?
            {
                if xs2.is_finite() && xs2 > 0.0 {
                    mlp_down.x_s2 = xs2;
                }
            }

            d_t_layers.push(DeferredTargetLayer {
                input_ln,
                post_attn_ln,
                pre_ffn_ln,
                post_ffn_ln,
                qkvg_proj,
                o_proj,
                mlp_gu_proj,
                mlp_down,
                s_v_ratio,
                s_gate_ratio,
                s_up_ratio,
                is_swa,
            });
        }

        let d_fc = planner.plan_nvfp4(
            &st_draft,
            MODEL_DRAFT,
            "fc",
            &mut vram_d,
            D_MODEL,
            NUM_CAPTURE * D_MODEL,
            true,
        )?;
        let d_hnorm =
            planner.plan_upload(&st_draft, MODEL_DRAFT, "hidden_norm.weight", &mut vram_d)?;
        let d_norm = planner.plan_upload(&st_draft, MODEL_DRAFT, "norm.weight", &mut vram_d)?;
        let sel_proj = planner.plan_upload(
            &st_draft,
            MODEL_DRAFT,
            "candidate_selector.hidden_projection.weight",
            &mut vram_d,
        )?;
        let sel_pred = planner.plan_upload(
            &st_draft,
            MODEL_DRAFT,
            "candidate_selector.predecessor_codebook",
            &mut vram_d,
        )?;
        let sel_succ = planner.plan_upload(
            &st_draft,
            MODEL_DRAFT,
            "candidate_selector.successor_codebook",
            &mut vram_d,
        )?;

        let mut d_d_layers = Vec::with_capacity(D_LAYERS);
        for l in 0..D_LAYERS {
            let p = format!("layers.{}", l);
            let input_ln = planner.plan_upload(
                &st_draft,
                MODEL_DRAFT,
                &format!("{}.input_layernorm.weight", p),
                &mut vram_d,
            )?;
            let post_attn_ln = planner.plan_upload(
                &st_draft,
                MODEL_DRAFT,
                &format!("{}.post_attention_layernorm.weight", p),
                &mut vram_d,
            )?;
            let q_norm = planner.plan_upload(
                &st_draft,
                MODEL_DRAFT,
                &format!("{}.self_attn.q_norm.weight", p),
                &mut vram_d,
            )?;
            let k_norm = planner.plan_upload(
                &st_draft,
                MODEL_DRAFT,
                &format!("{}.self_attn.k_norm.weight", p),
                &mut vram_d,
            )?;
            let attn_conv_base = planner.plan_upload(
                &st_draft,
                MODEL_DRAFT,
                &format!("{}.attention_conv.base_kernel", p),
                &mut vram_d,
            )?;
            let attn_conv_proj = planner.plan_upload(
                &st_draft,
                MODEL_DRAFT,
                &format!("{}.attention_conv.kernel_projection.weight", p),
                &mut vram_d,
            )?;
            let mlp_conv_base = planner.plan_upload(
                &st_draft,
                MODEL_DRAFT,
                &format!("{}.mlp_conv.base_kernel", p),
                &mut vram_d,
            )?;
            let mlp_conv_proj = planner.plan_upload(
                &st_draft,
                MODEL_DRAFT,
                &format!("{}.mlp_conv.kernel_projection.weight", p),
                &mut vram_d,
            )?;
            let k_proj = planner.plan_nvfp4(
                &st_draft,
                MODEL_DRAFT,
                &format!("{}.self_attn.k_proj", p),
                &mut vram_d,
                D_KV_DIM,
                D_MODEL,
                true,
            )?;
            let v_proj = planner.plan_nvfp4(
                &st_draft,
                MODEL_DRAFT,
                &format!("{}.self_attn.v_proj", p),
                &mut vram_d,
                D_KV_DIM,
                D_MODEL,
                true,
            )?;
            let o_proj = planner.plan_nvfp4(
                &st_draft,
                MODEL_DRAFT,
                &format!("{}.self_attn.o_proj", p),
                &mut vram_d,
                D_MODEL,
                Q_DIM,
                true,
            )?;
            let mlp_down = planner.plan_nvfp4(
                &st_draft,
                MODEL_DRAFT,
                &format!("{}.mlp.down_proj", p),
                &mut vram_d,
                D_MODEL,
                D_MLP,
                true,
            )?;
            let (qkv_proj, s2_qkv) = planner.plan_fused_nvfp4(
                &st_draft,
                MODEL_DRAFT,
                &[
                    format!("{}.self_attn.q_proj", p),
                    format!("{}.self_attn.k_proj", p),
                    format!("{}.self_attn.v_proj", p),
                ],
                &[Q_DIM, D_KV_DIM, D_KV_DIM],
                D_MODEL,
                &mut vram_d,
            )?;
            let s_v_ratio = s2_qkv[2] / s2_qkv[0];
            let (mlp_gu_proj, s2_gu) = planner.plan_fused_nvfp4(
                &st_draft,
                MODEL_DRAFT,
                &[format!("{}.mlp.gate_proj", p), format!("{}.mlp.up_proj", p)],
                &[D_MLP, D_MLP],
                D_MODEL,
                &mut vram_d,
            )?;
            let s_up_ratio = s2_gu[1] / s2_gu[0];

            d_d_layers.push(DeferredDraftLayer {
                input_ln,
                post_attn_ln,
                q_norm,
                k_norm,
                attn_conv_base,
                attn_conv_proj,
                mlp_conv_base,
                mlp_conv_proj,
                qkv_proj,
                k_proj,
                v_proj,
                o_proj,
                mlp_gu_proj,
                mlp_down,
                s_v_ratio,
                s_up_ratio,
            });
        }

        planner.finalize_jobs();
        let headers_ms = t_hdr.elapsed().as_secs_f64() * 1e3;

        // Eagerly initialize the primary CUDA context on the main thread before spawning workers
        init_primary_context(0)?;

        // Single GPU slab allocation + N_SLOTS owned 8 MiB pinned staging slots
        let t_alloc = Instant::now();
        let arena = DeviceArena::new(planner.arena_cursor)?;
        let mut slots = Vec::with_capacity(N_SLOTS);
        for id in 0..N_SLOTS {
            slots.push(PinnedSlot::alloc(id, SLOT_BYTES)?);
        }
        let alloc_ms = t_alloc.elapsed().as_secs_f64() * 1e3;

        // Execute pipelined parallel pread + u32 swizzle + async H2D DMA
        let t_xfer = Instant::now();
        let (read_cpu_ms, swizzle_cpu_ms) =
            execute_transfer_pipeline(&st_target, &st_draft, &arena, slots, &planner.jobs)?;
        let transfer_ms = t_xfer.elapsed().as_secs_f64() * 1e3;

        // Materialize arena-backed DeviceBuf handles (zero CUDA calls)
        let mut t_layers = Vec::with_capacity(T_LAYERS);
        for l in d_t_layers {
            t_layers.push(TargetLayer {
                input_ln: l.input_ln.resolve(&arena)?,
                post_attn_ln: l.post_attn_ln.resolve(&arena)?,
                pre_ffn_ln: l.pre_ffn_ln.resolve(&arena)?,
                post_ffn_ln: l.post_ffn_ln.resolve(&arena)?,
                qkvg_proj: l.qkvg_proj.resolve(&arena)?,
                o_proj: l.o_proj.resolve(&arena)?,
                mlp_gu_proj: l.mlp_gu_proj.resolve(&arena)?,
                mlp_down: l.mlp_down.resolve(&arena)?,
                s_v_ratio: l.s_v_ratio,
                s_gate_ratio: l.s_gate_ratio,
                s_up_ratio: l.s_up_ratio,
                is_swa: l.is_swa,
            });
        }

        let mut d_layers = Vec::with_capacity(D_LAYERS);
        for l in d_d_layers {
            d_layers.push(DraftLayer {
                input_ln: l.input_ln.resolve(&arena)?,
                post_attn_ln: l.post_attn_ln.resolve(&arena)?,
                q_norm: l.q_norm.resolve(&arena)?,
                k_norm: l.k_norm.resolve(&arena)?,
                attn_conv_base: l.attn_conv_base.resolve(&arena)?,
                attn_conv_proj: l.attn_conv_proj.resolve(&arena)?,
                mlp_conv_base: l.mlp_conv_base.resolve(&arena)?,
                mlp_conv_proj: l.mlp_conv_proj.resolve(&arena)?,
                qkv_proj: l.qkv_proj.resolve(&arena)?,
                k_proj: l.k_proj.resolve(&arena)?,
                v_proj: l.v_proj.resolve(&arena)?,
                o_proj: l.o_proj.resolve(&arena)?,
                mlp_gu_proj: l.mlp_gu_proj.resolve(&arena)?,
                mlp_down: l.mlp_down.resolve(&arena)?,
                s_v_ratio: l.s_v_ratio,
                s_up_ratio: l.s_up_ratio,
            });
        }

        let weights = Self {
            embed_w: embed_w.resolve(&arena)?,
            t_norm: t_norm.resolve(&arena)?,
            lm_head_w: lm_head_w.resolve(&arena)?,
            t_layers,
            d_fc: d_fc.resolve(&arena)?,
            d_hnorm: d_hnorm.resolve(&arena)?,
            d_norm: d_norm.resolve(&arena)?,
            sel_proj: sel_proj.resolve(&arena)?,
            sel_pred: sel_pred.resolve(&arena)?,
            sel_succ: sel_succ.resolve(&arena)?,
            d_layers,
            vram_target_bytes: vram_t,
            vram_draft_bytes: vram_d,
        };

        let timings = LoadTimings {
            headers_ms,
            alloc_ms,
            transfer_ms,
            read_cpu_ms,
            swizzle_cpu_ms,
            total_bytes: vram_t + vram_d,
        };

        Ok((weights, timings))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple naive reference implementation of the 128x4 NVFP4 scale swizzle.
    fn swizzle_ref(src: &[u8], rows: usize, k_blocks: usize) -> Vec<u8> {
        let (n_pad, s_pad) = (((rows + 127) >> 7) << 7, ((k_blocks + 3) >> 2) << 2);
        let mut out = vec![0u8; n_pad * s_pad];
        for r in 0..rows {
            for c in 0..k_blocks {
                let off = ((r >> 7) * (s_pad >> 2) + (c >> 2)) * 512
                    + (r & 31) * 16
                    + ((r >> 5) & 3) * 4
                    + (c & 3);
                out[off] = src[r * k_blocks + c];
            }
        }
        out
    }

    fn verify_swizzle_shape(rows: usize, k_blocks: usize) {
        let s_pad = ((k_blocks + 3) >> 2) << 2;
        let n_pad = ((rows + 127) >> 7) << 7;

        let mut src = vec![0u8; rows * k_blocks];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 7) ^ (i >> 15)) & 0xFF) as u8;
        }

        let expected = swizzle_ref(&src, rows, k_blocks);

        // 1. Direct swizzle check (pre-filled with non-zero sentinel to verify zero-padding)
        let mut actual_full = vec![0xAAu8; n_pad * s_pad];
        swizzle_128x4_chunk(&src, &mut actual_full, rows, k_blocks, s_pad);
        assert_eq!(
            actual_full, expected,
            "swizzle_128x4_chunk mismatch for rows={}, k_blocks={}",
            rows, k_blocks
        );

        // 2. Multi-chunk check matching LoadPlanner::push_swizzle_copy (8 MiB SLOT_BYTES strips)
        let mut planner = LoadPlanner::new();
        planner
            .push_swizzle_copy(MODEL_TARGET, 0, 0, 0, rows, k_blocks, s_pad)
            .unwrap();
        let mut actual_chunked = vec![0x55u8; n_pad * s_pad];
        for job in &planner.jobs {
            if let ChunkJob::Swizzle {
                file_offset,
                dst_arena_off,
                valid_rows,
                s_cols,
                s_pad: job_s_pad,
                out_bytes,
                ..
            } = *job
            {
                let raw_start = file_offset as usize;
                let raw_end = raw_start + valid_rows * s_cols;
                swizzle_128x4_chunk(
                    &src[raw_start..raw_end],
                    &mut actual_chunked[dst_arena_off..dst_arena_off + out_bytes],
                    valid_rows,
                    s_cols,
                    job_s_pad,
                );
            }
        }
        assert_eq!(
            actual_chunked, expected,
            "chunked swizzle mismatch for rows={}, k_blocks={}",
            rows, k_blocks
        );
    }

    #[test]
    fn swizzle_matches_ref_lm_head() {
        // lm_head: rows=202048 (202048 % 128 == 64), k_blocks=416
        verify_swizzle_shape(VOCAB_SIZE, D_MODEL >> 4);
    }

    #[test]
    fn swizzle_matches_ref_qkvg() {
        // qkvg: rows=8704, k_blocks=416
        verify_swizzle_shape(Q_DIM + T_KV_DIM + T_KV_DIM + Q_DIM, D_MODEL >> 4);
    }

    #[test]
    fn swizzle_matches_ref_d_fc() {
        // d_fc: rows=6656, k_blocks=2080
        verify_swizzle_shape(D_MODEL, (NUM_CAPTURE * D_MODEL) >> 4);
    }

    #[test]
    fn swizzle_matches_ref_tiny_unaligned() {
        // Tiny non-128-multiple row count edge case
        verify_swizzle_shape(130, 8);
        // Non-4-multiple k_blocks fallback path
        verify_swizzle_shape(130, 5);
    }
}
