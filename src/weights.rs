use crate::cuda_ffi::DeviceBuf;
use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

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
pub const CAPTURE_IDS: [usize; NUM_CAPTURE] = [1, 13, 25, 37, 49];

struct TensorRef {
    shard_idx: usize,
    offset: usize,
    nbytes: usize,
}

struct ShardFile {
    mmap: Mmap,
    data_base: usize,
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
            let file = File::open(path)
                .with_context(|| format!("Failed to open {}", path.display()))?;
            let mmap = unsafe { Mmap::map(&file) }
                .with_context(|| format!("Failed to mmap {}", path.display()))?;
            if mmap.len() < 8 {
                bail!("Truncated safetensors file: {}", path.display());
            }
            let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_base = 8usize
                .checked_add(hdr_len)
                .ok_or_else(|| anyhow!("Header length overflow in {}", path.display()))?;
            if data_base > mmap.len() {
                bail!("Invalid header length in {}", path.display());
            }
            let hdr_str = std::str::from_utf8(&mmap[8..data_base])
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
                            let a = offsets[0].as_u64().unwrap_or(0) as usize;
                            let b = offsets[1].as_u64().unwrap_or(0) as usize;
                            index.insert(
                                k,
                                TensorRef {
                                    shard_idx,
                                    offset: a,
                                    nbytes: b.saturating_sub(a),
                                },
                            );
                        }
                    }
                }
            }
            shards.push(ShardFile { mmap, data_base });
        }

        Ok(Self { shards, index })
    }

    pub fn host_slice(&self, name: &str) -> Result<&[u8]> {
        let tr = self
            .index
            .get(name)
            .ok_or_else(|| anyhow!("Missing tensor '{}' in safetensors directory", name))?;
        let shard = &self.shards[tr.shard_idx];
        let start = shard
            .data_base
            .checked_add(tr.offset)
            .ok_or_else(|| anyhow!("Tensor '{}' offset overflow in shard {}", name, tr.shard_idx))?;
        let end = start
            .checked_add(tr.nbytes)
            .ok_or_else(|| anyhow!("Tensor '{}' length overflow in shard {}", name, tr.shard_idx))?;
        if end > shard.mmap.len() {
            bail!("Tensor '{}' out of bounds in shard {}", name, tr.shard_idx);
        }
        Ok(&shard.mmap[start..end])
    }

    pub fn upload(&self, name: &str, total_vram: &mut usize) -> Result<DeviceBuf> {
        let slice = self.host_slice(name)?;
        let buf = DeviceBuf::upload(slice)
            .with_context(|| format!("Failed to upload tensor '{}'", name))?;
        *total_vram += slice.len();
        Ok(buf)
    }

    pub fn read_f32_scalar(&self, name: &str) -> Result<f32> {
        let slice = self.host_slice(name)?;
        if slice.len() < 4 {
            bail!("Scalar tensor '{}' has {} bytes (< 4)", name, slice.len());
        }
        Ok(f32::from_le_bytes(slice[0..4].try_into().unwrap()))
    }
}

pub struct Nvfp4Weight {
    pub w: DeviceBuf,
    pub s: Option<DeviceBuf>,
    pub s_swz: Option<DeviceBuf>,
    pub s2: f32,
}

#[inline]
fn host_swizzle_128x4_off(r: usize, c: usize, s_pad: usize) -> usize {
    let tile_r = r >> 7;
    let tile_c = c >> 2;
    let r_in = r & 127;
    let c_in = c & 3;
    (tile_r * (s_pad >> 2) + tile_c) * 512 + (r_in & 31) * 16 + (r_in >> 5) * 4 + c_in
}

fn load_nvfp4(
    st: &SafetensorsDir,
    prefix: &str,
    vram: &mut usize,
    n_rows: usize,
    k_cols: usize,
    build_swz: bool,
) -> Result<Nvfp4Weight> {
    let w = st.upload(&format!("{}.weight", prefix), vram)?;
    let s2 = st.read_f32_scalar(&format!("{}.weight_scale_2", prefix))?;
    if !build_swz {
        let s = st.upload(&format!("{}.weight_scale", prefix), vram)?;
        Ok(Nvfp4Weight {
            w,
            s: Some(s),
            s_swz: None,
            s2,
        })
    } else {
        let raw_s = st.host_slice(&format!("{}.weight_scale", prefix))?;
        let s_cols = k_cols >> 4;
        let expected_s = n_rows * s_cols;
        if raw_s.len() < expected_s {
            bail!(
                "Tensor '{}.weight_scale' truncated: got {} bytes, expected >= {}",
                prefix,
                raw_s.len(),
                expected_s
            );
        }
        let n_pad = ((n_rows + 127) >> 7) << 7;
        let s_pad = ((s_cols + 3) >> 2) << 2;
        let mut h_swz = vec![0u8; n_pad * s_pad];
        for r in 0..n_rows {
            let row_base = r * s_cols;
            for c in 0..s_cols {
                h_swz[host_swizzle_128x4_off(r, c, s_pad)] = raw_s[row_base + c];
            }
        }
        let s_swz = DeviceBuf::upload(&h_swz)?;
        *vram += h_swz.len();
        Ok(Nvfp4Weight {
            w,
            s: None,
            s_swz: Some(s_swz),
            s2,
        })
    }
}

fn load_fused_nvfp4(
    st: &SafetensorsDir,
    prefixes: &[String],
    n_list: &[usize],
    k_cols: usize,
    vram: &mut usize,
) -> Result<(Nvfp4Weight, Vec<f32>)> {
    let n_tot: usize = n_list.iter().sum();
    let k_half = k_cols >> 1;
    let s_cols = k_cols >> 4;
    let n_pad = ((n_tot + 127) >> 7) << 7;
    let s_pad = ((s_cols + 3) >> 2) << 2;

    let mut h_w = vec![0u8; n_tot * k_half];
    let mut h_swz = vec![0u8; n_pad * s_pad];
    let mut s2_out = Vec::with_capacity(prefixes.len());

    let mut row_off = 0usize;
    for (idx, prefix) in prefixes.iter().enumerate() {
        let nr = n_list[idx];
        let s2 = st.read_f32_scalar(&format!("{}.weight_scale_2", prefix))?;
        s2_out.push(s2);

        let w_src = st.host_slice(&format!("{}.weight", prefix))?;
        let dst_start = row_off * k_half;
        let copy_len = nr * k_half;
        if w_src.len() < copy_len {
            bail!(
                "Tensor '{}.weight' truncated: got {} bytes, expected >= {}",
                prefix,
                w_src.len(),
                copy_len
            );
        }
        h_w[dst_start..dst_start + copy_len].copy_from_slice(&w_src[0..copy_len]);

        let raw_s = st.host_slice(&format!("{}.weight_scale", prefix))?;
        let expected_s = nr * s_cols;
        if raw_s.len() < expected_s {
            bail!(
                "Tensor '{}.weight_scale' truncated: got {} bytes, expected >= {}",
                prefix,
                raw_s.len(),
                expected_s
            );
        }
        for r in 0..nr {
            let src_row = r * s_cols;
            for c in 0..s_cols {
                h_swz[host_swizzle_128x4_off(row_off + r, c, s_pad)] = raw_s[src_row + c];
            }
        }
        row_off += nr;
    }

    let w = DeviceBuf::upload(&h_w)?;
    *vram += h_w.len();
    let s_swz = DeviceBuf::upload(&h_swz)?;
    *vram += h_swz.len();
    let s2 = s2_out[0];

    Ok((
        Nvfp4Weight {
            w,
            s: None,
            s_swz: Some(s_swz),
            s2,
        },
        s2_out,
    ))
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

impl ModelWeights {
    pub fn load(target_dir: &Path, draft_dir: &Path) -> Result<Self> {
        let st_target = SafetensorsDir::open(target_dir)?;
        let st_draft = SafetensorsDir::open(draft_dir)?;
        let mut vram_t = 0usize;
        let mut vram_d = 0usize;

        let embed_w = load_nvfp4(
            &st_target,
            "model.language_model.embed_tokens",
            &mut vram_t,
            0,
            0,
            false,
        )?;
        let t_norm = st_target.upload("model.language_model.norm.weight", &mut vram_t)?;
        let lm_head_w = load_nvfp4(&st_target, "lm_head", &mut vram_t, VOCAB_SIZE, D_MODEL, true)?;

        let mut t_layers = Vec::with_capacity(T_LAYERS);
        for l in 0..T_LAYERS {
            let p = format!("model.language_model.layers.{}", l);
            let is_swa = (l % 4) != 3;
            let input_ln = st_target.upload(&format!("{}.input_layernorm.weight", p), &mut vram_t)?;
            let post_attn_ln =
                st_target.upload(&format!("{}.post_attention_layernorm.weight", p), &mut vram_t)?;
            let pre_ffn_ln =
                st_target.upload(&format!("{}.pre_feedforward_layernorm.weight", p), &mut vram_t)?;
            let post_ffn_ln = st_target.upload(
                &format!("{}.post_feedforward_layernorm.weight", p),
                &mut vram_t,
            )?;

            let (qkvg_proj, s2_qkvg) = load_fused_nvfp4(
                &st_target,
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

            let o_proj = load_nvfp4(
                &st_target,
                &format!("{}.self_attn.o_proj", p),
                &mut vram_t,
                D_MODEL,
                Q_DIM,
                true,
            )?;
            let (mlp_gu_proj, s2_gu) = load_fused_nvfp4(
                &st_target,
                &[
                    format!("{}.mlp.gate_proj", p),
                    format!("{}.mlp.up_proj", p),
                ],
                &[D_MLP, D_MLP],
                D_MODEL,
                &mut vram_t,
            )?;
            let s_up_ratio = s2_gu[1] / s2_gu[0];
            let mlp_down = load_nvfp4(
                &st_target,
                &format!("{}.mlp.down_proj", p),
                &mut vram_t,
                D_MODEL,
                D_MLP,
                true,
            )?;

            t_layers.push(TargetLayer {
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

        let d_fc = load_nvfp4(
            &st_draft,
            "fc",
            &mut vram_d,
            D_MODEL,
            NUM_CAPTURE * D_MODEL,
            true,
        )?;
        let d_hnorm = st_draft.upload("hidden_norm.weight", &mut vram_d)?;
        let d_norm = st_draft.upload("norm.weight", &mut vram_d)?;
        let sel_proj =
            st_draft.upload("candidate_selector.hidden_projection.weight", &mut vram_d)?;
        let sel_pred = st_draft.upload("candidate_selector.predecessor_codebook", &mut vram_d)?;
        let sel_succ = st_draft.upload("candidate_selector.successor_codebook", &mut vram_d)?;

        let mut d_layers = Vec::with_capacity(D_LAYERS);
        for l in 0..D_LAYERS {
            let p = format!("layers.{}", l);
            let input_ln = st_draft.upload(&format!("{}.input_layernorm.weight", p), &mut vram_d)?;
            let post_attn_ln =
                st_draft.upload(&format!("{}.post_attention_layernorm.weight", p), &mut vram_d)?;
            let q_norm = st_draft.upload(&format!("{}.self_attn.q_norm.weight", p), &mut vram_d)?;
            let k_norm = st_draft.upload(&format!("{}.self_attn.k_norm.weight", p), &mut vram_d)?;
            let attn_conv_base =
                st_draft.upload(&format!("{}.attention_conv.base_kernel", p), &mut vram_d)?;
            let attn_conv_proj = st_draft.upload(
                &format!("{}.attention_conv.kernel_projection.weight", p),
                &mut vram_d,
            )?;
            let mlp_conv_base =
                st_draft.upload(&format!("{}.mlp_conv.base_kernel", p), &mut vram_d)?;
            let mlp_conv_proj = st_draft.upload(
                &format!("{}.mlp_conv.kernel_projection.weight", p),
                &mut vram_d,
            )?;
            let k_proj = load_nvfp4(
                &st_draft,
                &format!("{}.self_attn.k_proj", p),
                &mut vram_d,
                D_KV_DIM,
                D_MODEL,
                true,
            )?;
            let v_proj = load_nvfp4(
                &st_draft,
                &format!("{}.self_attn.v_proj", p),
                &mut vram_d,
                D_KV_DIM,
                D_MODEL,
                true,
            )?;
            let o_proj = load_nvfp4(
                &st_draft,
                &format!("{}.self_attn.o_proj", p),
                &mut vram_d,
                D_MODEL,
                Q_DIM,
                true,
            )?;
            let mlp_down = load_nvfp4(
                &st_draft,
                &format!("{}.mlp.down_proj", p),
                &mut vram_d,
                D_MODEL,
                D_MLP,
                true,
            )?;
            let (qkv_proj, s2_qkv) = load_fused_nvfp4(
                &st_draft,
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
            let (mlp_gu_proj, s2_gu) = load_fused_nvfp4(
                &st_draft,
                &[
                    format!("{}.mlp.gate_proj", p),
                    format!("{}.mlp.up_proj", p),
                ],
                &[D_MLP, D_MLP],
                D_MODEL,
                &mut vram_d,
            )?;
            let s_up_ratio = s2_gu[1] / s2_gu[0];

            d_layers.push(DraftLayer {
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

        Ok(Self {
            embed_w,
            t_norm,
            lm_head_w,
            t_layers,
            d_fc,
            d_hnorm,
            d_norm,
            sel_proj,
            sel_pred,
            sel_succ,
            d_layers,
            vram_target_bytes: vram_t,
            vram_draft_bytes: vram_d,
        })
    }
}
