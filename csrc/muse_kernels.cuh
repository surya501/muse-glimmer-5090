#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ============================================================================
// Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 Assistant Kernels (sm_120a / RTX 5090)
// ============================================================================

__device__ __forceinline__ float df2_fp8_e4m3_to_f32(uint8_t bits) {
  __nv_fp8_storage_t s = static_cast<__nv_fp8_storage_t>(bits);
  __half_raw hr = __nv_cvt_fp8_to_halfraw(s, __NV_E4M3);
  return __half2float(*reinterpret_cast<const __half*>(&hr));
}

__device__ __forceinline__ __nv_bfloat162 df2_dequant_fp4x2_to_bf162(uint8_t byte, float scale) {
  __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(
      static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1);
  float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2r));
  return __floats2bfloat162_rn(f2.x * scale, f2.y * scale);
}

// ============================================================================
// 2. DFlash-2 Plain Qwen3 RMSNorm (w directly, NO 1+w)
//    Supports optional residual add: if residual != nullptr,
//      residual[t, i] += x[t, i];  out[t, i] = rmsnorm(residual[t, i]) * w[i]
//    Grid: (M), Block: 256 threads
// ============================================================================
extern "C" __global__ void dflash2_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int D,
    float eps) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int stride = blockDim.x;
  const __nv_bfloat16* x_row = x + (size_t)t * (size_t)D;
  __nv_bfloat16* r_row = residual ? (residual + (size_t)t * (size_t)D) : nullptr;
  __nv_bfloat16* o_row = out + (size_t)t * (size_t)D;

  float ss = 0.0f;
  for (int i = tid; i < D; i += stride) {
    float v = __bfloat162float(x_row[i]);
    if (r_row) {
      v += __bfloat162float(r_row[i]);
      r_row[i] = __float2bfloat16(v);
    }
    ss += v * v;
  }

  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_warp[8];
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) s_warp[wid] = ss;
  __syncthreads();

  float total = 0.0f;
  if (tid < 8) total = s_warp[tid];
  if (wid == 0) {
    for (int off = 4; off > 0; off >>= 1) {
      total += __shfl_down_sync(0xFFFFFFFFu, total, off);
    }
  }
  __shared__ float s_inv;
  if (tid == 0) s_inv = rsqrtf(total / (float)D + eps);
  __syncthreads();
  const float inv = s_inv;

  const __nv_bfloat16* src = r_row ? r_row : x_row;
  for (int i = tid; i < D; i += stride) {
    float v = __bfloat162float(src[i]) * inv * __bfloat162float(weight[i]);
    o_row[i] = __float2bfloat16(v);
  }
}

// ============================================================================
// 4. DFlash-2 Per-Head Q/K RMSNorm + NeoX RoPE (theta=500000.0)
//    Reads start_pos from device pointer d_start_pos (when non-null) for CUDA Graph capture!
//    Grid: (num_heads_total, M), Block: 128 threads (head_dim = 128)
// ============================================================================
extern "C" __global__ void dflash2_qk_norm_rope_bf16(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_imm,
    int M,
    int n_q_heads,
    int n_kv_heads,
    int max_cache_len,
    int apply_q,
    int write_cache,
    float eps,
    float rope_theta) {
  const int h_idx = blockIdx.x;
  const int t = blockIdx.y;
  const int d = threadIdx.x;  // 0..127
  if (t >= M || d >= 128) return;

  const int start_pos = d_start_pos ? (*d_start_pos) : start_pos_imm;
  const int is_q = (apply_q != 0) && (h_idx < n_q_heads);
  const int head = is_q ? h_idx : (apply_q ? (h_idx - n_q_heads) : h_idx);

  __nv_bfloat16* vec = is_q
      ? (Q + ((size_t)t * n_q_heads + head) * 128)
      : (K + ((size_t)t * n_kv_heads + head) * 128);
  const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

  float v = __bfloat162float(vec[d]);
  float ss = v * v;
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_w[4];
  const int wid = d >> 5;
  const int lane = d & 31;
  if (lane == 0) s_w[wid] = ss;
  __syncthreads();

  float total = (d < 4) ? s_w[d] : 0.0f;
  if (wid == 0) {
    for (int off = 2; off > 0; off >>= 1) {
      total += __shfl_down_sync(0xFFFFFFFFu, total, off);
    }
  }
  __shared__ float s_inv;
  if (d == 0) s_inv = rsqrtf(total * (1.0f / 128.0f) + eps);
  __syncthreads();

  float normed = v * s_inv * __bfloat162float(nw[d]);
  __shared__ float s_rot[128];
  s_rot[d] = normed;
  __syncthreads();

  // NeoX half-split RoPE
  const int pos = start_pos + t;
  const int pair_idx = (d < 64) ? d : (d - 64);
  const float freq = powf(rope_theta, -2.0f * (float)pair_idx * (1.0f / 128.0f));
  const float ang = (float)pos * freq;
  const float c = cosf(ang);
  const float s = sinf(ang);

  float out_val;
  if (d < 64) {
    out_val = s_rot[d] * c - s_rot[d + 64] * s;
  } else {
    out_val = s_rot[d] * c + s_rot[d - 64] * s;
  }

  __nv_bfloat16 out_bf16 = __float2bfloat16(out_val);
  vec[d] = out_bf16;

  if (!is_q && write_cache) {
    const int cache_slot = pos & (max_cache_len - 1);
    const size_t dst_off = ((size_t)head * max_cache_len + cache_slot) * 128 + d;
    k_cache[dst_off] = out_bf16;
    v_cache[dst_off] = V[((size_t)t * n_kv_heads + head) * 128 + d];
  }
}

// ============================================================================
// 7. Target Muse-Glimmer Causal Multi-Token GQA Attention + Sigmoid Gate
//    Zero-SMEM, Zero-__syncthreads() Warp-Per-Head! (32 threads = 4 dims/thread)
//    Grid: (32, M), Block: 32 threads (1 warp)
// ============================================================================
extern "C" __global__ void muse_target_causal_gqa_gated_bf16(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const __nv_bfloat16* __restrict__ gate_proj_out,
    __nv_bfloat16* __restrict__ O,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_imm,
    int M,
    int max_cache_len,
    int sliding_window) {
  const int qh = blockIdx.x;    // 0..31
  const int t = blockIdx.y;     // 0..M-1
  const int lane = threadIdx.x; // 0..31 (4 dims/lane)
  if (t >= M || lane >= 32) return;

  const int start_pos = d_start_pos ? (*d_start_pos) : start_pos_imm;
  const int kvh = qh >> 4;  // 32Q / 2KV -> 16:1
  const int cur_pos = start_pos + t;
  const int win_start = (sliding_window > 0 && cur_pos >= sliding_window)
      ? (cur_pos - sliding_window + 1)
      : 0;

  const int d0 = lane << 2;
  const uint2 q_u2 = *reinterpret_cast<const uint2*>(Q + ((size_t)t * 32 + qh) * 128 + d0);
  const __nv_bfloat162* q_b2 = reinterpret_cast<const __nv_bfloat162*>(&q_u2);
  const float2 qf0 = __bfloat1622float2(q_b2[0]);
  const float2 qf1 = __bfloat1622float2(q_b2[1]);
  // Pre-multiply Q by (1/sqrt(128)) * log2(e) for 1-cycle hardware exp2f!
  const float q_scale = 0.08838834764831845f * 1.4426950408889634f;
  const float q0 = qf0.x * q_scale;
  const float q1 = qf0.y * q_scale;
  const float q2 = qf1.x * q_scale;
  const float q3 = qf1.y * q_scale;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  const __nv_bfloat16* k_head_base = K_cache + (size_t)kvh * (size_t)max_cache_len * 128 + d0;
  const __nv_bfloat16* v_head_base = V_cache + (size_t)kvh * (size_t)max_cache_len * 128 + d0;

  for (int pos = win_start; pos <= cur_pos; ++pos) {
    const int slot = pos & (max_cache_len - 1);  // max_cache_len is power of 2 (2048 or 4096)!
    const size_t kv_off = (size_t)slot * 128;
    const uint2 k_u2 = *reinterpret_cast<const uint2*>(k_head_base + kv_off);
    const uint2 v_u2 = *reinterpret_cast<const uint2*>(v_head_base + kv_off);
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&k_u2);
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v_u2);
    const float2 kf0 = __bfloat1622float2(kb[0]);
    const float2 kf1 = __bfloat1622float2(kb[1]);
    const float2 vf0 = __bfloat1622float2(vb[0]);
    const float2 vf1 = __bfloat1622float2(vb[1]);

    float p = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);

    const float new_max = fmaxf(m_max, p);
    const float alpha = exp2f(m_max - new_max);
    const float beta = exp2f(p - new_max);
    o0 = o0 * alpha + beta * vf0.x;
    o1 = o1 * alpha + beta * vf0.y;
    o2 = o2 * alpha + beta * vf1.x;
    o3 = o3 * alpha + beta * vf1.y;
    l_sum = l_sum * alpha + beta;
    m_max = new_max;
  }

  const float inv_l = 1.0f / fmaxf(l_sum, 1e-20f);
  const size_t out_off = ((size_t)t * 32 + qh) * 128 + d0;
  const uint2 g_u2 = *reinterpret_cast<const uint2*>(gate_proj_out + out_off);
  const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g_u2);
  const float2 gf0 = __bfloat1622float2(gb[0]);
  const float2 gf1 = __bfloat1622float2(gb[1]);
  __nv_bfloat162 ob[2];
  ob[0] = __floats2bfloat162_rn(
      (o0 * inv_l) / (1.0f + __expf(-gf0.x)),
      (o1 * inv_l) / (1.0f + __expf(-gf0.y)));
  ob[1] = __floats2bfloat162_rn(
      (o2 * inv_l) / (1.0f + __expf(-gf1.x)),
      (o3 * inv_l) / (1.0f + __expf(-gf1.y)));
  *reinterpret_cast<uint2*>(O + out_off) = *reinterpret_cast<const uint2*>(ob);
}

// Centered (1 + w) RMSNorm for Target Muse-Glimmer multi-token verify/prefill
// Mode 0: out = rmsnorm(x, 1+w_in, eps_in)
// Mode 1: x_res += rmsnorm(sub_out, 1+w_post, eps_post); out = rmsnorm(x_res, 1+w_next, eps_next)
// Mode 2: x_res += rmsnorm(sub_out, 1+w_post, eps_post) (no next norm)
extern "C" __global__ void muse_target_centered_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int D,
    float eps,
    float weight_offset) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* x_row = x + (size_t)t * (size_t)D;
  __nv_bfloat16* o_row = out + (size_t)t * (size_t)D;

  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    float v = __bfloat162float(x_row[i]);
    ss += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_w[8];
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) s_w[wid] = ss;
  __syncthreads();

  float total = (tid < 8) ? s_w[tid] : 0.0f;
  if (wid == 0) {
    for (int off = 4; off > 0; off >>= 1) {
      total += __shfl_down_sync(0xFFFFFFFFu, total, off);
    }
  }
  __shared__ float s_inv;
  if (tid == 0) s_inv = rsqrtf(total / (float)D + eps);
  __syncthreads();
  const float inv = s_inv;

  for (int i = tid; i < D; i += 256) {
    float w = weight ? (__bfloat162float(weight[i]) + weight_offset) : 1.0f;
    o_row[i] = __float2bfloat16(__bfloat162float(x_row[i]) * inv * w);
  }
}

extern "C" __global__ void muse_target_post_norm_res_add_bf16(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ post_w,
    __nv_bfloat16* __restrict__ residual,
    int D,
    float post_eps) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* s_row = sub_out + (size_t)t * (size_t)D;
  __nv_bfloat16* r_row = residual + (size_t)t * (size_t)D;

  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    float v = __bfloat162float(s_row[i]);
    ss += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_w[8];
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) s_w[wid] = ss;
  __syncthreads();

  float total = (tid < 8) ? s_w[tid] : 0.0f;
  if (wid == 0) {
    for (int off = 4; off > 0; off >>= 1) {
      total += __shfl_down_sync(0xFFFFFFFFu, total, off);
    }
  }
  __shared__ float s_inv;
  if (tid == 0) s_inv = rsqrtf(total / (float)D + post_eps);
  __syncthreads();
  const float inv = s_inv;

  for (int i = tid; i < D; i += 256) {
    float normed = __bfloat162float(s_row[i]) * inv * (__bfloat162float(post_w[i]) + 1.0f);
    r_row[i] = __float2bfloat16(__bfloat162float(r_row[i]) + normed);
  }
}

// ============================================================================
// 11. Multi-Token NVFP4 Embedding Lookup (W4A16_NVFP4)
//     Grid: (ceil(D / 256), M), Block: 256 threads
// ============================================================================
extern "C" __global__ void muse_embed_nvfp4_batch_bf16(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_scale_fp8,
    float w_scale_2,
    __nv_bfloat16* __restrict__ out,
    int M,
    int D) {
  const int c_pair = blockIdx.x * blockDim.x + threadIdx.x;  // 2 cols per thread
  const int t = blockIdx.y;
  const int c = c_pair << 1;
  if (t >= M || c >= D) return;

  const int32_t tok = token_ids[t];
  const uint8_t byte = W_fp4[(size_t)tok * (size_t)(D >> 1) + c_pair];
  const float sc = df2_fp8_e4m3_to_f32(W_scale_fp8[(size_t)tok * (size_t)(D >> 4) + (c >> 4)]) * w_scale_2;
  __nv_bfloat162 v2 = df2_dequant_fp4x2_to_bf162(byte, sc);
  *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * (size_t)D + c) = v2;
}

// ============================================================================
// 12. Multi-Token Exact Argmax over Vocab (for Target Parallel Verify)
//     Grid: (M), Block: 256 threads
// ============================================================================
extern "C" __global__ void dflash2_argmax_batch_bf16(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int V) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* row = logits + (size_t)t * (size_t)V;

  float best_v = -1e30f;
  int32_t best_i = 0;
  for (int i = tid; i < V; i += 256) {
    float v = __bfloat162float(row[i]);
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
    int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
    if (ov > best_v) {
      best_v = ov;
      best_i = oi;
    }
  }
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    s_val[wid] = best_v;
    s_idx[wid] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = s_val[0];
    int32_t bi = s_idx[0];
    for (int w = 1; w < 8; ++w) {
      if (s_val[w] > bv) {
        bv = s_val[w];
        bi = s_idx[w];
      }
    }
    out_ids[t] = bi;
  }
}

// ============================================================================
// 16. Fast 2-Stage Split-V Exact Top-16 + Softcap (SV = 32 chunks/slot -> 480 CTAs!)
//     Stage 1: Grid (32, num_pred), Block 256
//     Stage 2: Grid (num_pred), Block 256
// ============================================================================
extern "C" __global__ void dflash2_topk16_stage1_bf16(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_vals,
    int V) {
  const int chunk = blockIdx.x;  // 0..31
  const int slot = blockIdx.y;   // 0..num_pred-1
  const int tid = threadIdx.x;
  const int chunk_sz = (V + 31) / 32;
  const int v_start = chunk * chunk_sz;
  const int v_end = (v_start + chunk_sz < V) ? (v_start + chunk_sz) : V;

  const __nv_bfloat16* row = logits + (size_t)slot * (size_t)V;

  __shared__ int32_t s_picked[16];
  __shared__ float s_picked_val[16];
  __shared__ float s_wval[8];
  __shared__ int32_t s_widx[8];

  const int wid = tid >> 5;
  const int lane = tid & 31;

  for (int k = 0; k < 16; ++k) {
    float best_v = -1e30f;
    int32_t best_i = v_start;
    for (int i = v_start + tid; i < v_end; i += 256) {
      bool skip = false;
      for (int p = 0; p < k; ++p) {
        if (i == s_picked[p]) { skip = true; break; }
      }
      if (!skip) {
        float v = __bfloat162float(row[i]);
        if (v > best_v) { best_v = v; best_i = i; }
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
      int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
      if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_wval[wid] = best_v; s_widx[wid] = best_i; }
    __syncthreads();
    if (tid == 0) {
      float bv = s_wval[0];
      int32_t bi = s_widx[0];
      for (int w = 1; w < 8; ++w) {
        if (s_wval[w] > bv) { bv = s_wval[w]; bi = s_widx[w]; }
      }
      s_picked[k] = (bi >= 0) ? bi : v_start;
      s_picked_val[k] = bv;
    }
    __syncthreads();
  }

  if (tid < 16) {
    const size_t dst = ((size_t)slot * 32 + chunk) * 16 + tid;
    part_ids[dst] = s_picked[tid];
    part_vals[dst] = s_picked_val[tid];
  }
}

extern "C" __global__ void dflash2_topk16_stage2_f32(
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_logits,
    float out_mult,
    float softcap) {
  const int slot = blockIdx.x;
  const int tid = threadIdx.x;
  const int32_t* p_ids = part_ids + (size_t)slot * 512;
  const float* p_vals = part_vals + (size_t)slot * 512;

  __shared__ int32_t s_picked_pos[16];
  __shared__ int32_t s_picked_tok[16];
  __shared__ float s_picked_val[16];
  __shared__ float s_wval[8];
  __shared__ int32_t s_wpos[8];

  const int wid = tid >> 5;
  const int lane = tid & 31;
  const float inv_cap = 1.0f / softcap;

  for (int k = 0; k < 16; ++k) {
    float best_v = -1e30f;
    int32_t best_p = -1;
    for (int i = tid; i < 512; i += 256) {
      bool skip = false;
      for (int p = 0; p < k; ++p) {
        if (i == s_picked_pos[p]) { skip = true; break; }
      }
      if (!skip) {
        float v = p_vals[i];
        if (v > best_v) { best_v = v; best_p = i; }
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
      int32_t op = __shfl_down_sync(0xFFFFFFFFu, best_p, off);
      if (ov > best_v) { best_v = ov; best_p = op; }
    }
    if (lane == 0) { s_wval[wid] = best_v; s_wpos[wid] = best_p; }
    __syncthreads();
    if (tid == 0) {
      float bv = s_wval[0];
      int32_t bp = s_wpos[0];
      for (int w = 1; w < 8; ++w) {
        if (s_wval[w] > bv) { bv = s_wval[w]; bp = s_wpos[w]; }
      }
      s_picked_pos[k] = bp;
      s_picked_tok[k] = (bp >= 0) ? p_ids[bp] : 0;
      s_picked_val[k] = softcap * tanhf((bv * out_mult) * inv_cap);
    }
    __syncthreads();
  }

  if (tid < 16) {
    cand_ids[(size_t)slot * 16 + tid] = s_picked_tok[tid];
    cand_logits[(size_t)slot * 16 + tid] = s_picked_val[tid];
  }
}

// ============================================================================
// 18. Dynamic BF16 -> NVFP4 Activation Quantizer with 128x4 Swizzled FP8 Scales
//     For cuBLASLt CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 (Blackwell sm_120a)
//     Grid: (ceil((K/16) / 256), M_pad), Block: 256 threads (1 thread = 16 elems)
//     - Emits native cvt.rn.satfinite.e2m1x2.f32
//     - Zero shared memory -> 0 spills, 0 barriers
// ============================================================================
extern "C" __global__ void dflash2_quant_act_nvfp4_swizzled_sm120(
    const __nv_bfloat16* __restrict__ X_bf16,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_scale_swz,
    int M,
    int M_pad,
    int K,
    float inv_x_s2) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;  // scale group 0..(K/16 - 1)
  const int r = blockIdx.y;                             // row 0..(M_pad - 1)
  const int S_cols = K >> 4;
  if (c >= S_cols || r >= M_pad) return;

  const int S_pad = ((S_cols + 3) >> 2) << 2;
  const int tile_r = r >> 7;
  const int tile_c = c >> 2;
  const int r_in = r & 127;
  const int c_in = c & 3;
  const int sub_r = r_in & 31;
  const int grp_r = r_in >> 5;
  const size_t swz_off =
      ((size_t)tile_r * (size_t)(S_pad >> 2) + (size_t)tile_c) * 512 +
      (size_t)sub_r * 16 + (size_t)grp_r * 4 + (size_t)c_in;

  uint8_t* dst_fp4 = X_fp4 + (size_t)r * (size_t)(K >> 1) + (size_t)c * 8;

  if (r >= M) {
    // Zero-pad extra rows [M .. M_pad-1]
    X_scale_swz[swz_off] = 0;
    *reinterpret_cast<uint2*>(dst_fp4) = make_uint2(0u, 0u);
    return;
  }

  const __nv_bfloat16* src = X_bf16 + (size_t)r * (size_t)K + (size_t)c * 16;
  float v[16];
  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = __bfloat162float(src[i]);
    amax = fmaxf(amax, fabsf(v[i]));
  }

  float raw_scale = fminf(fmaxf(amax * (1.0f / 6.0f) * inv_x_s2, 1.0f / 512.0f), 448.0f);
  __nv_fp8_storage_t s_fp8 = __nv_cvt_float_to_fp8(raw_scale, __NV_SATFINITE, __NV_E4M3);
  X_scale_swz[swz_off] = static_cast<uint8_t>(s_fp8);

  __half_raw shr = __nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3);
  float s_real = __half2float(*reinterpret_cast<const __half*>(&shr));
  float inv_s = (s_real > 0.0f) ? (inv_x_s2 / s_real) : 0.0f;

  uint8_t out_bytes[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float2 f2 = make_float2(v[i * 2] * inv_s, v[i * 2 + 1] * inv_s);
    __nv_fp4x2_storage_t p = __nv_cvt_float2_to_fp4x2(f2, __NV_E2M1, cudaRoundNearest);
    out_bytes[i] = static_cast<uint8_t>(p);
  }
  *reinterpret_cast<uint2*>(dst_fp4) = *reinterpret_cast<const uint2*>(out_bytes);
}

// ============================================================================
// 19. Fused MLP Gate+Up SwiGLU -> Direct NVFP4 Quant + 128x4 Swizzled Scales
//     Reads fused Y_gu[M, 2 * D_MLP] (gate at [0..D_MLP-1], up at [D_MLP..2*D_MLP-1]),
//     applies silu(gate * s_gate) * (up * s_up), and writes directly to
//     X_fp4[M_pad, D_MLP/2] + X_scale_swz (128x4)!
//     Eliminates intermediate buf_mlp_a write+read AND dflash2_quant_act launch!
//     Grid: (ceil((D_MLP/16) / 256), M_pad), Block: 256 threads
// ============================================================================
extern "C" __global__ void dflash2_silu_mul_quant_nvfp4_swizzled_sm120(
    const __nv_bfloat16* __restrict__ Y_gu,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_scale_swz,
    float s_gate,
    float s_up,
    int M,
    int M_pad,
    int D_mlp,
    float inv_x_s2) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;  // scale group 0..(D_mlp/16 - 1)
  const int r = blockIdx.y;                             // row 0..(M_pad - 1)
  const int S_cols = D_mlp >> 4;
  if (c >= S_cols || r >= M_pad) return;

  const int S_pad = ((S_cols + 3) >> 2) << 2;
  const int tile_r = r >> 7;
  const int tile_c = c >> 2;
  const int r_in = r & 127;
  const int c_in = c & 3;
  const int sub_r = r_in & 31;
  const int grp_r = r_in >> 5;
  const size_t swz_off =
      ((size_t)tile_r * (size_t)(S_pad >> 2) + (size_t)tile_c) * 512 +
      (size_t)sub_r * 16 + (size_t)grp_r * 4 + (size_t)c_in;

  uint8_t* dst_fp4 = X_fp4 + (size_t)r * (size_t)(D_mlp >> 1) + (size_t)c * 8;

  if (r >= M) {
    X_scale_swz[swz_off] = 0;
    *reinterpret_cast<uint2*>(dst_fp4) = make_uint2(0u, 0u);
    return;
  }

  const size_t row_base = (size_t)r * (size_t)(D_mlp * 2);
  const __nv_bfloat16* g_ptr = Y_gu + row_base + (size_t)c * 16;
  const __nv_bfloat16* u_ptr = Y_gu + row_base + (size_t)D_mlp + (size_t)c * 16;

  float v[16];
  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    float g = __bfloat162float(g_ptr[i]) * s_gate;
    float u = __bfloat162float(u_ptr[i]) * s_up;
    float act = (g / (1.0f + expf(-g))) * u;
    v[i] = act;
    amax = fmaxf(amax, fabsf(act));
  }

  float raw_scale = fminf(fmaxf(amax * (1.0f / 6.0f) * inv_x_s2, 1.0f / 512.0f), 448.0f);
  __nv_fp8_storage_t s_fp8 = __nv_cvt_float_to_fp8(raw_scale, __NV_SATFINITE, __NV_E4M3);
  X_scale_swz[swz_off] = static_cast<uint8_t>(s_fp8);

  __half_raw shr = __nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3);
  float s_real = __half2float(*reinterpret_cast<const __half*>(&shr));
  float inv_s = (s_real > 0.0f) ? (inv_x_s2 / s_real) : 0.0f;

  uint8_t out_bytes[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float2 f2 = make_float2(v[i * 2] * inv_s, v[i * 2 + 1] * inv_s);
    __nv_fp4x2_storage_t p = __nv_cvt_float2_to_fp4x2(f2, __NV_E2M1, cudaRoundNearest);
    out_bytes[i] = static_cast<uint8_t>(p);
  }
  *reinterpret_cast<uint2*>(dst_fp4) = *reinterpret_cast<const uint2*>(out_bytes);
}

// ============================================================================
// 20. Fused QKV+Gate Unpack + QK Norm + RoPE + KV Cache Write (for Target 52L)
//     Reads fused Y_qkvg[M, 8704] = [Q(4096), K(256), V(256), Gate(4096)]
//     Writes Q_out[M, 4096], Gate_out[M, 4096] (scaled by s_gate_ratio),
//     and K_cache / V_cache (V scaled by s_v_ratio).
//     Grid: (66, M), Block: 128 threads
//       blockIdx.x in [0..31]  : Q heads (weightless norm * qk_scale + RoPE -> Q_out)
//       blockIdx.x in [32..33] : K/V heads (weightless K norm + RoPE -> K_cache; V * s_v_ratio -> V_cache)
//       blockIdx.x in [34..65] : Gate heads (copy * s_gate_ratio -> Gate_out)
// ============================================================================
extern "C" __global__ void muse_target_fused_qkvg_rope_write_bf16(
    const __nv_bfloat16* __restrict__ Y_qkvg,
    __nv_bfloat16* __restrict__ Q_out,
    __nv_bfloat16* __restrict__ Gate_out,
    __nv_bfloat16* __restrict__ K_cache,
    __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_imm,
    int M,
    int max_cache_len,
    int use_rope,
    float qk_scale,
    float s_v_ratio,
    float s_gate_ratio,
    float eps,
    float rope_theta) {
  const int h_idx = blockIdx.x;  // 0..31=Q, 32..33=KV, 34..65=Gate
  const int t = blockIdx.y;
  const int d = threadIdx.x;     // 0..127
  if (t >= M || d >= 128) return;

  const __nv_bfloat16* row = Y_qkvg + (size_t)t * 8704;

  // Fast path for Gate copy + scale
  if (h_idx >= 34) {
    const int gh = h_idx - 34;
    const size_t off = ((size_t)t * 32 + gh) * 128 + d;
    float gv = __bfloat162float(row[4608 + gh * 128 + d]) * s_gate_ratio;
    Gate_out[off] = __float2bfloat16(gv);
    return;
  }

  const int start_pos = d_start_pos ? (*d_start_pos) : start_pos_imm;
  const int is_q = (h_idx < 32);
  const int head = is_q ? h_idx : (h_idx - 32);
  const __nv_bfloat16* src = is_q ? (row + head * 128) : (row + 4096 + head * 128);

  float v = __bfloat162float(src[d]);
  float ss = v * v;
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_w[4];
  const int wid = d >> 5;
  const int lane = d & 31;
  if (lane == 0) s_w[wid] = ss;
  __syncthreads();

  float total = (d < 4) ? s_w[d] : 0.0f;
  if (wid == 0) {
    for (int off = 2; off > 0; off >>= 1) {
      total += __shfl_down_sync(0xFFFFFFFFu, total, off);
    }
  }
  __shared__ float s_inv;
  if (d == 0) s_inv = rsqrtf(total * (1.0f / 128.0f) + eps) * (is_q ? qk_scale : 1.0f);
  __syncthreads();

  float normed = v * s_inv;
  __shared__ float s_rot[128];
  s_rot[d] = normed;
  __syncthreads();

  float out_val = normed;
  const int pos = start_pos + t;
  if (use_rope) {
    const int pair_idx = (d < 64) ? d : (d - 64);
    const float freq = powf(rope_theta, -2.0f * (float)pair_idx * (1.0f / 128.0f));
    const float ang = (float)pos * freq;
    const float c = cosf(ang);
    const float s = sinf(ang);
    if (d < 64) {
      out_val = s_rot[d] * c - s_rot[d + 64] * s;
    } else {
      out_val = s_rot[d] * c + s_rot[d - 64] * s;
    }
  }

  __nv_bfloat16 out_bf16 = __float2bfloat16(out_val);
  if (is_q) {
    Q_out[((size_t)t * 32 + head) * 128 + d] = out_bf16;
  } else {
    const int slot = pos & (max_cache_len - 1);
    const size_t dst = ((size_t)head * max_cache_len + slot) * 128 + d;
    K_cache[dst] = out_bf16;
    float vv = __bfloat162float(row[4352 + head * 128 + d]) * s_v_ratio;
    V_cache[dst] = __float2bfloat16(vv);
  }
}

// ============================================================================
// 22. Fused Target Post-Norm + Residual Add + Next Pre-Norm + NVFP4 Swizzled Quant
//     Replaces 3 separate kernels per sublayer (post_norm_res_add + centered_rmsnorm + quant_act)!
//     Grid: (M_pad), Block: 416 threads (13 warps, 1 thread = 1 exact 16-elem group for D=6656!)
//     - If r >= M: zero-pads X_fp4 and X_scale_swz directly (no divergence on __syncthreads!).
//     - Uses distinct s_w_post[13], s_w_next[13] SMEM arrays -> 0 SMEM WAR hazards
// ============================================================================
extern "C" __global__ void muse_target_fused_post_pre_quant_nvfp4_sm120(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ post_w,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ next_w,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_scale_swz,
    int M,
    int M_pad,
    float post_eps,
    float next_eps,
    float next_w_offset,
    float inv_x_s2) {
  const int r = blockIdx.x;   // 0 .. M_pad-1
  const int c = threadIdx.x;  // 0 .. 415 (D=6656 => 416 groups of 16)
  const int wid = c >> 5;     // 0 .. 12
  const int lane = c & 31;

  // Compute 128x4 swizzled scale offset (S_cols = 416, S_pad = 416)
  const int tile_r = r >> 7;
  const int tile_c = c >> 2;
  const int r_in = r & 127;
  const int c_in = c & 3;
  const int sub_r = r_in & 31;
  const int grp_r = r_in >> 5;
  const size_t swz_off =
      ((size_t)tile_r * (size_t)(416 >> 2) + (size_t)tile_c) * 512 +
      (size_t)sub_r * 16 + (size_t)grp_r * 4 + (size_t)c_in;

  uint8_t* dst_fp4 = X_fp4 + (size_t)r * 3328 + (size_t)c * 8;

  if (r >= M) {
    X_scale_swz[swz_off] = 0;
    *reinterpret_cast<uint2*>(dst_fp4) = make_uint2(0u, 0u);
    return;
  }

  const size_t base = (size_t)r * 6656 + (size_t)c * 16;
  const __nv_bfloat16* s_ptr = sub_out + base;
  __nv_bfloat16* r_ptr = residual + base;
  const __nv_bfloat16* pw_ptr = post_w + (size_t)c * 16;
  const __nv_bfloat16* nw_ptr = next_w + (size_t)c * 16;

  float sv[16];
  float ss_post = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    sv[i] = __bfloat162float(s_ptr[i]);
    ss_post += sv[i] * sv[i];
  }

  for (int off = 16; off > 0; off >>= 1) {
    ss_post += __shfl_down_sync(0xFFFFFFFFu, ss_post, off);
  }
  __shared__ float s_w_post[13];
  __shared__ float s_inv_post;
  if (lane == 0) s_w_post[wid] = ss_post;
  __syncthreads();
  if (c == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 13; ++w) tot += s_w_post[w];
    s_inv_post = rsqrtf(tot * (1.0f / 6656.0f) + post_eps);
  }
  __syncthreads();
  const float inv_post = s_inv_post;

  float rv[16];
  float ss_next = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    float r_new = __bfloat162float(r_ptr[i]) + sv[i] * inv_post * (__bfloat162float(pw_ptr[i]) + 1.0f);
    r_ptr[i] = __float2bfloat16(r_new);
    rv[i] = r_new;
    ss_next += r_new * r_new;
  }

  for (int off = 16; off > 0; off >>= 1) {
    ss_next += __shfl_down_sync(0xFFFFFFFFu, ss_next, off);
  }
  __shared__ float s_w_next[13];
  __shared__ float s_inv_next;
  if (lane == 0) s_w_next[wid] = ss_next;
  __syncthreads();
  if (c == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 13; ++w) tot += s_w_next[w];
    s_inv_next = rsqrtf(tot * (1.0f / 6656.0f) + next_eps);
  }
  __syncthreads();
  const float inv_next = s_inv_next;

  float nv[16];
  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    float val = rv[i] * inv_next * (__bfloat162float(nw_ptr[i]) + next_w_offset);
    nv[i] = val;
    amax = fmaxf(amax, fabsf(val));
  }

  float raw_scale = fminf(fmaxf(amax * (1.0f / 6.0f) * inv_x_s2, 1.0f / 512.0f), 448.0f);
  __nv_fp8_storage_t s_fp8 = __nv_cvt_float_to_fp8(raw_scale, __NV_SATFINITE, __NV_E4M3);
  X_scale_swz[swz_off] = static_cast<uint8_t>(s_fp8);

  __half_raw shr = __nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3);
  float s_real = __half2float(*reinterpret_cast<const __half*>(&shr));
  float inv_s = (s_real > 0.0f) ? (inv_x_s2 / s_real) : 0.0f;

  uint8_t out_bytes[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float2 f2 = make_float2(nv[i * 2] * inv_s, nv[i * 2 + 1] * inv_s);
    __nv_fp4x2_storage_t p = __nv_cvt_float2_to_fp4x2(f2, __NV_E2M1, cudaRoundNearest);
    out_bytes[i] = static_cast<uint8_t>(p);
  }
  *reinterpret_cast<uint2*>(dst_fp4) = *reinterpret_cast<const uint2*>(out_bytes);
}

// ============================================================================
// 23-28. Batched Multi-Stream DFlash-2 Kernels (B >= 1 concurrent requests)
//        All layout-compatible with M = B * K_blk cuBLASLt NVFP4 GEMMs!
// ============================================================================

// 23. Batched 2-tap Grouped Depthwise Conv (isolates each request b in [0..B-1])
//     Grid: (ceil(D / 256), B * K_blk), Block: 256 threads
extern "C" __global__ void dflash2_grouped_conv_batched_bf16(
    const __nv_bfloat16* __restrict__ in_h,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ proj_coeff,
    __nv_bfloat16* __restrict__ out_h,
    int B,
    int K_blk,
    int D,
    int num_groups,
    int side) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;  // 0 .. B*K_blk - 1
  if (c >= D || t >= B * K_blk) return;

  const int local_t = t % K_blk;
  const int g = c >> 4;
  const size_t base_off0 = ((size_t)side * 2 + 0) * (size_t)D + c;
  const size_t base_off1 = ((size_t)side * 2 + 1) * (size_t)D + c;
  const size_t coeff_base = ((size_t)t * 4 + (size_t)side * 2) * (size_t)num_groups + g;

  const float w0 = __bfloat162float(base_kernel[base_off0]) +
                   __bfloat162float(proj_coeff[coeff_base]);
  float acc = w0 * __bfloat162float(in_h[(size_t)t * (size_t)D + c]);
  if (local_t >= 1) {
    const float w1 = __bfloat162float(base_kernel[base_off1]) +
                     __bfloat162float(proj_coeff[coeff_base + num_groups]);
    acc += w1 * __bfloat162float(in_h[(size_t)(t - 1) * (size_t)D + c]);
  }
  out_h[(size_t)t * (size_t)D + c] = __float2bfloat16(acc);
}

// 24. Batched Target Fused QKV+Gate Unpack + QK Norm + RoPE + Per-Request KV Write
//     Grid: (66, B * K_blk), Block: 128 threads
//     K_cache / V_cache layout: [B, 2, max_cache_len, 128]
extern "C" __global__ void muse_target_fused_qkvg_rope_write_batched_bf16(
    const __nv_bfloat16* __restrict__ Y_qkvg,
    __nv_bfloat16* __restrict__ Q_out,
    __nv_bfloat16* __restrict__ Gate_out,
    __nv_bfloat16* __restrict__ K_cache,
    __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ d_start_pos_per_req,
    int B,
    int K_blk,
    int max_cache_len,
    int use_rope,
    float qk_scale,
    float s_v_ratio,
    float s_gate_ratio,
    float eps,
    float rope_theta) {
  const int h_idx = blockIdx.x;  // 0..31=Q, 32..33=KV, 34..65=Gate
  const int t = blockIdx.y;      // 0 .. B*K_blk - 1
  const int d = threadIdx.x;     // 0..127
  if (t >= B * K_blk || d >= 128) return;

  const __nv_bfloat16* row = Y_qkvg + (size_t)t * 8704;
  if (h_idx >= 34) {
    const int gh = h_idx - 34;
    const size_t off = ((size_t)t * 32 + gh) * 128 + d;
    Gate_out[off] = __float2bfloat16(__bfloat162float(row[4608 + gh * 128 + d]) * s_gate_ratio);
    return;
  }

  const int b = t / K_blk;
  const int local_t = t - b * K_blk;
  const int start_pos = d_start_pos_per_req[b];
  const int is_q = (h_idx < 32);
  const int head = is_q ? h_idx : (h_idx - 32);
  const __nv_bfloat16* src = is_q ? (row + head * 128) : (row + 4096 + head * 128);

  float v = __bfloat162float(src[d]);
  float ss = v * v;
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_w[4];
  const int wid = d >> 5;
  const int lane = d & 31;
  if (lane == 0) s_w[wid] = ss;
  __syncthreads();

  float total = (d < 4) ? s_w[d] : 0.0f;
  if (wid == 0) {
    for (int off = 2; off > 0; off >>= 1) {
      total += __shfl_down_sync(0xFFFFFFFFu, total, off);
    }
  }
  __shared__ float s_inv;
  if (d == 0) s_inv = rsqrtf(total * (1.0f / 128.0f) + eps) * (is_q ? qk_scale : 1.0f);
  __syncthreads();

  float normed = v * s_inv;
  __shared__ float s_rot[128];
  s_rot[d] = normed;
  __syncthreads();

  float out_val = normed;
  const int pos = start_pos + local_t;
  if (use_rope) {
    const int pair_idx = (d < 64) ? d : (d - 64);
    const float freq = powf(rope_theta, -2.0f * (float)pair_idx * (1.0f / 128.0f));
    const float ang = (float)pos * freq;
    const float c = cosf(ang);
    const float s = sinf(ang);
    out_val = (d < 64) ? (s_rot[d] * c - s_rot[d + 64] * s)
                       : (s_rot[d] * c + s_rot[d - 64] * s);
  }

  __nv_bfloat16 out_bf16 = __float2bfloat16(out_val);
  if (is_q) {
    Q_out[((size_t)t * 32 + head) * 128 + d] = out_bf16;
  } else {
    const int slot = pos & (max_cache_len - 1);
    const size_t dst = (((size_t)b * 2 + head) * (size_t)max_cache_len + slot) * 128 + d;
    K_cache[dst] = out_bf16;
    V_cache[dst] = __float2bfloat16(__bfloat162float(row[4352 + head * 128 + d]) * s_v_ratio);
  }
}

// 25. Batched Target Causal GQA Attention + Sigmoid Gate (uint2 + exp2f, 8-Warp Split-KV!)
//     Grid: (32, B * K_blk), Block: 256 threads (8 warps cooperatively split KV)
extern "C" __global__ void muse_target_causal_gqa_gated_batched_bf16(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const __nv_bfloat16* __restrict__ gate_proj_out,
    __nv_bfloat16* __restrict__ O,
    const int32_t* __restrict__ d_start_pos_per_req,
    int B,
    int K_blk,
    int max_cache_len,
    int sliding_window) {
  const int qh = blockIdx.x;          // 0..31
  const int t = blockIdx.y;           // 0 .. B*K_blk - 1
  const int w = threadIdx.x >> 5;     // 0..7
  const int lane = threadIdx.x & 31;  // 0..31
  if (t >= B * K_blk) return;

  const int b = t / K_blk;
  const int local_t = t - b * K_blk;
  const int cur_pos = d_start_pos_per_req[b] + local_t;
  const int kvh = qh >> 4;  // 0..1
  const int win_start = (sliding_window > 0 && cur_pos >= sliding_window)
      ? (cur_pos - sliding_window + 1)
      : 0;

  const int d0 = lane << 2;
  const uint2 q_u2 = *reinterpret_cast<const uint2*>(Q + ((size_t)t * 32 + qh) * 128 + d0);
  const __nv_bfloat162* q_b2 = reinterpret_cast<const __nv_bfloat162*>(&q_u2);
  const float2 qf0 = __bfloat1622float2(q_b2[0]);
  const float2 qf1 = __bfloat1622float2(q_b2[1]);
  const float q_scale = 0.08838834764831845f * 1.4426950408889634f;
  const float q0 = qf0.x * q_scale, q1 = qf0.y * q_scale;
  const float q2 = qf1.x * q_scale, q3 = qf1.y * q_scale;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  const size_t head_base = ((size_t)b * 2 + kvh) * (size_t)max_cache_len * 128 + d0;
  const __nv_bfloat16* k_head_base = K_cache + head_base;
  const __nv_bfloat16* v_head_base = V_cache + head_base;

  for (int pos = win_start + w; pos <= cur_pos; pos += 8) {
    const int slot = pos & (max_cache_len - 1);
    const size_t kv_off = (size_t)slot * 128;
    const uint2 k_u2 = *reinterpret_cast<const uint2*>(k_head_base + kv_off);
    const uint2 v_u2 = *reinterpret_cast<const uint2*>(v_head_base + kv_off);
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&k_u2);
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v_u2);
    const float2 kf0 = __bfloat1622float2(kb[0]);
    const float2 kf1 = __bfloat1622float2(kb[1]);
    const float2 vf0 = __bfloat1622float2(vb[0]);
    const float2 vf1 = __bfloat1622float2(vb[1]);

    float p = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);

    const float new_max = fmaxf(m_max, p);
    const float alpha = exp2f(m_max - new_max);
    const float beta = exp2f(p - new_max);
    o0 = o0 * alpha + beta * vf0.x;
    o1 = o1 * alpha + beta * vf0.y;
    o2 = o2 * alpha + beta * vf1.x;
    o3 = o3 * alpha + beta * vf1.y;
    l_sum = l_sum * alpha + beta;
    m_max = new_max;
  }

  __shared__ float sm_m[8];
  __shared__ float sm_l[8];
  __shared__ float4 sm_o[8 * 32];
  if (lane == 0) {
    sm_m[w] = m_max;
    sm_l[w] = l_sum;
  }
  sm_o[w * 32 + lane] = make_float4(o0, o1, o2, o3);
  __syncthreads();
  if (w != 0) return;

  float g_max = -1e30f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (sm_l[i] > 0.0f) g_max = fmaxf(g_max, sm_m[i]);
  }
  float g_l = 0.0f;
  float go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float li = sm_l[i];
    if (li > 0.0f) {
      const float scale = exp2f(sm_m[i] - g_max);
      const float4 oi = sm_o[i * 32 + lane];
      g_l += li * scale;
      go0 += oi.x * scale;
      go1 += oi.y * scale;
      go2 += oi.z * scale;
      go3 += oi.w * scale;
    }
  }

  const float inv_l = 1.0f / fmaxf(g_l, 1e-20f);
  const size_t out_off = ((size_t)t * 32 + qh) * 128 + d0;
  const uint2 g_u2 = *reinterpret_cast<const uint2*>(gate_proj_out + out_off);
  const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g_u2);
  const float2 gf0 = __bfloat1622float2(gb[0]);
  const float2 gf1 = __bfloat1622float2(gb[1]);
  __nv_bfloat162 ob[2];
  ob[0] = __floats2bfloat162_rn(
      (go0 * inv_l) / (1.0f + __expf(-gf0.x)),
      (go1 * inv_l) / (1.0f + __expf(-gf0.y)));
  ob[1] = __floats2bfloat162_rn(
      (go2 * inv_l) / (1.0f + __expf(-gf1.x)),
      (go3 * inv_l) / (1.0f + __expf(-gf1.y)));
  *reinterpret_cast<uint2*>(O + out_off) = *reinterpret_cast<const uint2*>(ob);
}

// 26. Batched Draft Fused QKV Unpack + QK Norm + RoPE
//     Grid: (48, B * K_blk), Block: 128 threads
extern "C" __global__ void dflash2_fused_qkv_norm_rope_batched_bf16(
    const __nv_bfloat16* __restrict__ Y_qkv,
    __nv_bfloat16* __restrict__ Q_out,
    __nv_bfloat16* __restrict__ K_out,
    __nv_bfloat16* __restrict__ V_out,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ d_start_pos_per_req,
    int B,
    int K_blk,
    float s_v_ratio,
    float eps,
    float rope_theta) {
  const int h_idx = blockIdx.x;  // 0..31=Q, 32..39=K, 40..47=V
  const int t = blockIdx.y;      // 0 .. B*K_blk - 1
  const int d = threadIdx.x;
  if (t >= B * K_blk || d >= 128) return;

  const __nv_bfloat16* row = Y_qkv + (size_t)t * 6144;
  if (h_idx >= 40) {
    const int vh = h_idx - 40;
    V_out[((size_t)t * 8 + vh) * 128 + d] =
        __float2bfloat16(__bfloat162float(row[5120 + vh * 128 + d]) * s_v_ratio);
    return;
  }

  const int b = t / K_blk;
  const int local_t = t - b * K_blk;
  const int start_pos = d_start_pos_per_req[b];
  const int is_q = (h_idx < 32);
  const int head = is_q ? h_idx : (h_idx - 32);
  const __nv_bfloat16* src = is_q ? (row + head * 128) : (row + 4096 + head * 128);
  const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

  float v = __bfloat162float(src[d]);
  float ss = v * v;
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_w[4];
  const int wid = d >> 5;
  const int lane = d & 31;
  if (lane == 0) s_w[wid] = ss;
  __syncthreads();

  float total = (d < 4) ? s_w[d] : 0.0f;
  if (wid == 0) {
    for (int off = 2; off > 0; off >>= 1) {
      total += __shfl_down_sync(0xFFFFFFFFu, total, off);
    }
  }
  __shared__ float s_inv;
  if (d == 0) s_inv = rsqrtf(total * (1.0f / 128.0f) + eps);
  __syncthreads();

  float normed = v * s_inv * __bfloat162float(nw[d]);
  __shared__ float s_rot[128];
  s_rot[d] = normed;
  __syncthreads();

  const int pos = start_pos + local_t;
  const int pair_idx = (d < 64) ? d : (d - 64);
  const float freq = powf(rope_theta, -2.0f * (float)pair_idx * (1.0f / 128.0f));
  const float ang = (float)pos * freq;
  const float c = cosf(ang);
  const float s = sinf(ang);
  float out_val = (d < 64) ? (s_rot[d] * c - s_rot[d + 64] * s)
                           : (s_rot[d] * c + s_rot[d - 64] * s);

  __nv_bfloat16 out_bf16 = __float2bfloat16(out_val);
  if (is_q) Q_out[((size_t)t * 32 + head) * 128 + d] = out_bf16;
  else      K_out[((size_t)t * 8 + head) * 128 + d] = out_bf16;
}

// 27. Batched Draft Non-Causal GQA Attention (uint2 + exp2f, Zero-SMEM!)
//     Grid: (32, B * K_blk), Block: 256 threads (8 warps cooperatively split KV)
//     K_cache / V_cache layout: [B, 8, max_cache_len, 128]
extern "C" __global__ void dflash2_noncausal_gqa_attn_batched_bf16(
    const __nv_bfloat16* __restrict__ Q_blk,
    const __nv_bfloat16* __restrict__ K_blk,
    const __nv_bfloat16* __restrict__ V_blk,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    __nv_bfloat16* __restrict__ O_blk,
    const int32_t* __restrict__ d_ctx_len_per_req,
    int B,
    int blk_len,
    int max_cache_len,
    int sliding_window) {
  const int qh = blockIdx.x;          // 0..31
  const int t = blockIdx.y;           // 0 .. B*blk_len - 1
  const int w = threadIdx.x >> 5;     // 0..7
  const int lane = threadIdx.x & 31;  // 0..31
  if (t >= B * blk_len) return;

  const int b = t / blk_len;
  const int ctx_len = d_ctx_len_per_req[b];
  const int kvh = qh >> 2;  // 0..7
  const int d0 = lane << 2;

  const uint2 q_u2 = *reinterpret_cast<const uint2*>(Q_blk + ((size_t)t * 32 + qh) * 128 + d0);
  const __nv_bfloat162* q_b2 = reinterpret_cast<const __nv_bfloat162*>(&q_u2);
  const float2 qf0 = __bfloat1622float2(q_b2[0]);
  const float2 qf1 = __bfloat1622float2(q_b2[1]);
  const float q_scale = 0.08838834764831845f * 1.4426950408889634f;
  const float q0 = qf0.x * q_scale, q1 = qf0.y * q_scale;
  const float q2 = qf1.x * q_scale, q3 = qf1.y * q_scale;

  const int ctx_start = (ctx_len > sliding_window) ? (ctx_len - sliding_window) : 0;
  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  const size_t head_base = ((size_t)b * 8 + kvh) * (size_t)max_cache_len * 128 + d0;
  const __nv_bfloat16* k_head_base = K_cache + head_base;
  const __nv_bfloat16* v_head_base = V_cache + head_base;

  for (int pos = ctx_start + w; pos < ctx_len; pos += 8) {
    const int slot = pos & (max_cache_len - 1);
    const size_t kv_off = (size_t)slot * 128;
    const uint2 k_u2 = *reinterpret_cast<const uint2*>(k_head_base + kv_off);
    const uint2 v_u2 = *reinterpret_cast<const uint2*>(v_head_base + kv_off);
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&k_u2);
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v_u2);
    const float2 kf0 = __bfloat1622float2(kb[0]);
    const float2 kf1 = __bfloat1622float2(kb[1]);
    const float2 vf0 = __bfloat1622float2(vb[0]);
    const float2 vf1 = __bfloat1622float2(vb[1]);

    float p = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);

    const float new_max = fmaxf(m_max, p);
    const float alpha = exp2f(m_max - new_max);
    const float beta = exp2f(p - new_max);
    o0 = o0 * alpha + beta * vf0.x;
    o1 = o1 * alpha + beta * vf0.y;
    o2 = o2 * alpha + beta * vf1.x;
    o3 = o3 * alpha + beta * vf1.y;
    l_sum = l_sum * alpha + beta;
    m_max = new_max;
  }

  const int blk_start = b * blk_len;
  for (int k = w; k < blk_len; k += 8) {
    const size_t blk_off = ((size_t)(blk_start + k) * 8 + kvh) * 128 + d0;
    const uint2 k_u2 = *reinterpret_cast<const uint2*>(K_blk + blk_off);
    const uint2 v_u2 = *reinterpret_cast<const uint2*>(V_blk + blk_off);
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&k_u2);
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v_u2);
    const float2 kf0 = __bfloat1622float2(kb[0]);
    const float2 kf1 = __bfloat1622float2(kb[1]);
    const float2 vf0 = __bfloat1622float2(vb[0]);
    const float2 vf1 = __bfloat1622float2(vb[1]);

    float p = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);

    const float new_max = fmaxf(m_max, p);
    const float alpha = exp2f(m_max - new_max);
    const float beta = exp2f(p - new_max);
    o0 = o0 * alpha + beta * vf0.x;
    o1 = o1 * alpha + beta * vf0.y;
    o2 = o2 * alpha + beta * vf1.x;
    o3 = o3 * alpha + beta * vf1.y;
    l_sum = l_sum * alpha + beta;
    m_max = new_max;
  }

  __shared__ float sm_m[8];
  __shared__ float sm_l[8];
  __shared__ float4 sm_o[8 * 32];
  if (lane == 0) {
    sm_m[w] = m_max;
    sm_l[w] = l_sum;
  }
  sm_o[w * 32 + lane] = make_float4(o0, o1, o2, o3);
  __syncthreads();
  if (w != 0) return;

  float g_max = -1e30f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (sm_l[i] > 0.0f) g_max = fmaxf(g_max, sm_m[i]);
  }
  float g_l = 0.0f;
  float go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float li = sm_l[i];
    if (li > 0.0f) {
      const float scale = exp2f(sm_m[i] - g_max);
      const float4 oi = sm_o[i * 32 + lane];
      g_l += li * scale;
      go0 += oi.x * scale;
      go1 += oi.y * scale;
      go2 += oi.z * scale;
      go3 += oi.w * scale;
    }
  }

  const float inv_l = 1.0f / fmaxf(g_l, 1e-20f);
  __nv_bfloat162 ob[2];
  ob[0] = __floats2bfloat162_rn(go0 * inv_l, go1 * inv_l);
  ob[1] = __floats2bfloat162_rn(go2 * inv_l, go3 * inv_l);
  *reinterpret_cast<uint2*>(O_blk + ((size_t)t * 32 + qh) * 128 + d0) =
      *reinterpret_cast<const uint2*>(ob);
}

// 28. Batched CandidateSelector Greedy Walk (B independent blocks in parallel!)
//     Grid: (B), Block: 256 threads
//     proj_h: [B * K_blk, 256] (reads slots b*K_blk + 1 .. b*K_blk + K_blk - 1)
//     cand_ids / cand_logits: [B * K_blk, 16]
extern "C" __global__ void dflash2_selector_greedy_walk_batched_bf16(
    const __nv_bfloat16* __restrict__ proj_h,
    const __nv_bfloat16* __restrict__ pred_codebook,
    const __nv_bfloat16* __restrict__ succ_codebook,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_logits,
    int32_t* __restrict__ draft_ids,
    const int32_t* __restrict__ d_anchor_ids,
    int K_blk) {
  const int b = blockIdx.x;
  const int r = threadIdx.x;  // 0..255
  const int wid = r >> 5;
  const int lane = r & 31;

  __shared__ float s_w[8];
  __shared__ float s_scores[16];
  __shared__ int32_t s_prev;

  int32_t* my_draft = draft_ids + (size_t)b * K_blk;
  if (r == 0) {
    const int32_t anc = d_anchor_ids[b];
    my_draft[0] = anc;
    s_prev = anc;
  }
  __syncthreads();

  const int num_pred = K_blk - 1;
  for (int e = 0; e < num_pred; ++e) {
    const int slot = b * K_blk + (e + 1);
    const int32_t prev_tok = s_prev;
    const float ph = __bfloat162float(proj_h[(size_t)slot * 256 + r]);
    const float a_val = __bfloat162float(pred_codebook[(size_t)prev_tok * 256 + r]) * ph;

    for (int c = 0; c < 16; ++c) {
      const int32_t tok_c = cand_ids[(size_t)slot * 16 + c];
      float prod = a_val * __bfloat162float(succ_codebook[(size_t)tok_c * 256 + r]);
      for (int off = 16; off > 0; off >>= 1) {
        prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
      }
      if (lane == 0) s_w[wid] = prod;
      __syncthreads();
      if (r == 0) {
        float dot = s_w[0] + s_w[1] + s_w[2] + s_w[3] +
                    s_w[4] + s_w[5] + s_w[6] + s_w[7];
        s_scores[c] = cand_logits[(size_t)slot * 16 + c] + dot;
      }
      __syncthreads();
    }

    if (r == 0) {
      int best_c = 0;
      float best_s = s_scores[0];
      for (int c = 1; c < 16; ++c) {
        if (s_scores[c] > best_s) {
          best_s = s_scores[c];
          best_c = c;
        }
      }
      const int32_t chosen = cand_ids[(size_t)slot * 16 + best_c];
      my_draft[e + 1] = chosen;
      s_prev = chosen;
    }
    __syncthreads();
  }
}

// ============================================================================
// 29-31. DSpark Confidence-Gated Adaptive Ragged Verification Kernels
//        Matches SGLang DSparkVerifyPlanner + compute_sort_survival!
// ============================================================================

// 29. Batched CandidateSelector Greedy Walk + DSpark Cumulative Survival Probs
//     Grid: (B), Block: 256 threads
//     Outputs:
//       draft_ids[b * K_blk + 0..K_blk-1]
//       survival_probs[b * K_blk + 0] = 2.0f (mandatory anchor)
//       survival_probs[b * K_blk + e + 1] = prod_{j=0..e} softmax(scores[j])[best_c]
extern "C" __global__ void dflash2_selector_walk_dspark_batched_bf16(
    const __nv_bfloat16* __restrict__ proj_h,
    const __nv_bfloat16* __restrict__ pred_codebook,
    const __nv_bfloat16* __restrict__ succ_codebook,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_logits,
    int32_t* __restrict__ draft_ids,
    float* __restrict__ survival_probs,
    const int32_t* __restrict__ d_anchor_ids,
    int K_blk) {
  const int b = blockIdx.x;
  const int r = threadIdx.x;  // 0..255
  const int wid = r >> 5;
  const int lane = r & 31;

  __shared__ float s_w[8];
  __shared__ float s_scores[16];
  __shared__ int32_t s_prev;
  __shared__ float s_surv;

  int32_t* my_draft = draft_ids + (size_t)b * K_blk;
  float* my_surv = survival_probs + (size_t)b * K_blk;
  if (r == 0) {
    const int32_t anc = d_anchor_ids[b];
    my_draft[0] = anc;
    my_surv[0] = 2.0f;  // Mandatory anchor token
    s_prev = anc;
    s_surv = 1.0f;
  }
  __syncthreads();

  const int num_pred = K_blk - 1;
  for (int e = 0; e < num_pred; ++e) {
    const int slot = b * K_blk + (e + 1);
    const int32_t prev_tok = s_prev;
    const float ph = __bfloat162float(proj_h[(size_t)slot * 256 + r]);
    const float a_val = __bfloat162float(pred_codebook[(size_t)prev_tok * 256 + r]) * ph;

    for (int c = 0; c < 16; ++c) {
      const int32_t tok_c = cand_ids[(size_t)slot * 16 + c];
      float prod = a_val * __bfloat162float(succ_codebook[(size_t)tok_c * 256 + r]);
      for (int off = 16; off > 0; off >>= 1) {
        prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
      }
      if (lane == 0) s_w[wid] = prod;
      __syncthreads();
      if (r == 0) {
        float dot = s_w[0] + s_w[1] + s_w[2] + s_w[3] +
                    s_w[4] + s_w[5] + s_w[6] + s_w[7];
        s_scores[c] = cand_logits[(size_t)slot * 16 + c] + dot;
      }
      __syncthreads();
    }

    if (r == 0) {
      int best_c = 0;
      float best_s = s_scores[0];
      for (int c = 1; c < 16; ++c) {
        if (s_scores[c] > best_s) {
          best_s = s_scores[c];
          best_c = c;
        }
      }
      // Compute walked conditional confidence = softmax(s_scores)[best_c]
      float denom = 0.0f;
      for (int c = 0; c < 16; ++c) {
        denom += __expf(s_scores[c] - best_s);
      }
      const float conf = 1.0f / fmaxf(denom, 1.0f);
      const float next_surv = s_surv * conf;
      s_surv = next_surv;

      const int32_t chosen = cand_ids[(size_t)slot * 16 + best_c];
      my_draft[e + 1] = chosen;
      my_surv[e + 1] = next_surv;
      s_prev = chosen;
    }
    __syncthreads();
  }
}

// 30. DSpark Ragged Target Fused QKV+Gate Unpack + QK Norm + RoPE + KV Cache Write
//     Grid: (66, T_budget), Block: 128 threads
//     Reads request ID b = ragged_req_id[t] and position pos = ragged_pos[t].
//     Padding slots (b < 0) skip KV cache writes cleanly.
extern "C" __global__ void muse_target_fused_qkvg_rope_write_ragged_bf16(
    const __nv_bfloat16* __restrict__ Y_qkvg,
    __nv_bfloat16* __restrict__ Q_out,
    __nv_bfloat16* __restrict__ Gate_out,
    __nv_bfloat16* __restrict__ K_cache,
    __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ ragged_req_id,
    const int32_t* __restrict__ ragged_pos,
    int T_budget,
    int max_cache_len,
    int use_rope,
    float qk_scale,
    float s_v_ratio,
    float s_gate_ratio,
    float eps,
    float rope_theta) {
  const int h_idx = blockIdx.x;  // 0..31=Q, 32..33=KV, 34..65=Gate
  const int t = blockIdx.y;      // 0 .. T_budget - 1
  const int d = threadIdx.x;     // 0..127
  if (t >= T_budget || d >= 128) return;

  const int b = ragged_req_id[t];
  if (b < 0) return;

  const __nv_bfloat16* row = Y_qkvg + (size_t)t * 8704;
  if (h_idx >= 34) {
    const int gh = h_idx - 34;
    const size_t off = ((size_t)t * 32 + gh) * 128 + d;
    Gate_out[off] = __float2bfloat16(__bfloat162float(row[4608 + gh * 128 + d]) * s_gate_ratio);
    return;
  }

  const int pos = ragged_pos[t];
  const int is_q = (h_idx < 32);
  const int head = is_q ? h_idx : (h_idx - 32);
  const __nv_bfloat16* src = is_q ? (row + head * 128) : (row + 4096 + head * 128);

  float v = __bfloat162float(src[d]);
  float ss = v * v;
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_w[4];
  const int wid = d >> 5;
  const int lane = d & 31;
  if (lane == 0) s_w[wid] = ss;
  __syncthreads();

  float total = (d < 4) ? s_w[d] : 0.0f;
  if (wid == 0) {
    for (int off = 2; off > 0; off >>= 1) {
      total += __shfl_down_sync(0xFFFFFFFFu, total, off);
    }
  }
  __shared__ float s_inv;
  if (d == 0) s_inv = rsqrtf(total * (1.0f / 128.0f) + eps) * (is_q ? qk_scale : 1.0f);
  __syncthreads();

  float normed = v * s_inv;
  __shared__ float s_rot[128];
  s_rot[d] = normed;
  __syncthreads();

  float out_val = normed;
  if (use_rope) {
    const int pair_idx = (d < 64) ? d : (d - 64);
    const float freq = powf(rope_theta, -2.0f * (float)pair_idx * (1.0f / 128.0f));
    const float ang = (float)pos * freq;
    const float c = cosf(ang);
    const float s = sinf(ang);
    out_val = (d < 64) ? (s_rot[d] * c - s_rot[d + 64] * s)
                       : (s_rot[d] * c + s_rot[d - 64] * s);
  }

  __nv_bfloat16 out_bf16 = __float2bfloat16(out_val);
  if (is_q) {
    Q_out[((size_t)t * 32 + head) * 128 + d] = out_bf16;
  } else {
    const int slot = pos & (max_cache_len - 1);
    const size_t dst = (((size_t)b * 2 + head) * (size_t)max_cache_len + slot) * 128 + d;
    K_cache[dst] = out_bf16;
    V_cache[dst] = __float2bfloat16(__bfloat162float(row[4352 + head * 128 + d]) * s_v_ratio);
  }
}

// 31. DSpark Ragged Target Causal GQA Attention + Sigmoid Gate (uint2 + exp2f, 8-Warp Split-KV!)
//     Grid: (32, T_budget), Block: 256 threads (8 warps cooperatively split KV)
extern "C" __global__ void muse_target_causal_gqa_gated_ragged_bf16(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const __nv_bfloat16* __restrict__ gate_proj_out,
    __nv_bfloat16* __restrict__ O,
    const int32_t* __restrict__ ragged_req_id,
    const int32_t* __restrict__ ragged_pos,
    int T_budget,
    int max_cache_len,
    int sliding_window) {
  const int qh = blockIdx.x;          // 0..31
  const int t = blockIdx.y;           // 0 .. T_budget - 1
  const int w = threadIdx.x >> 5;     // 0..7
  const int lane = threadIdx.x & 31;  // 0..31
  if (t >= T_budget) return;

  const int b = ragged_req_id[t];
  const int d0 = lane << 2;
  const size_t out_off = ((size_t)t * 32 + qh) * 128 + d0;
  if (b < 0) {
    if (w == 0) {
      *reinterpret_cast<uint2*>(O + out_off) = make_uint2(0u, 0u);
    }
    return;
  }

  const int cur_pos = ragged_pos[t];
  const int kvh = qh >> 4;  // 0..1
  const int win_start = (sliding_window > 0 && cur_pos >= sliding_window)
      ? (cur_pos - sliding_window + 1)
      : 0;

  const uint2 q_u2 = *reinterpret_cast<const uint2*>(Q + out_off);
  const __nv_bfloat162* q_b2 = reinterpret_cast<const __nv_bfloat162*>(&q_u2);
  const float2 qf0 = __bfloat1622float2(q_b2[0]);
  const float2 qf1 = __bfloat1622float2(q_b2[1]);
  const float q_scale = 0.08838834764831845f * 1.4426950408889634f;
  const float q0 = qf0.x * q_scale, q1 = qf0.y * q_scale;
  const float q2 = qf1.x * q_scale, q3 = qf1.y * q_scale;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  const size_t head_base = ((size_t)b * 2 + kvh) * (size_t)max_cache_len * 128 + d0;
  const __nv_bfloat16* k_head_base = K_cache + head_base;
  const __nv_bfloat16* v_head_base = V_cache + head_base;

  for (int pos = win_start + w; pos <= cur_pos; pos += 8) {
    const int slot = pos & (max_cache_len - 1);
    const size_t kv_off = (size_t)slot * 128;
    const uint2 k_u2 = *reinterpret_cast<const uint2*>(k_head_base + kv_off);
    const uint2 v_u2 = *reinterpret_cast<const uint2*>(v_head_base + kv_off);
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&k_u2);
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v_u2);
    const float2 kf0 = __bfloat1622float2(kb[0]);
    const float2 kf1 = __bfloat1622float2(kb[1]);
    const float2 vf0 = __bfloat1622float2(vb[0]);
    const float2 vf1 = __bfloat1622float2(vb[1]);

    float p = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);

    const float new_max = fmaxf(m_max, p);
    const float alpha = exp2f(m_max - new_max);
    const float beta = exp2f(p - new_max);
    o0 = o0 * alpha + beta * vf0.x;
    o1 = o1 * alpha + beta * vf0.y;
    o2 = o2 * alpha + beta * vf1.x;
    o3 = o3 * alpha + beta * vf1.y;
    l_sum = l_sum * alpha + beta;
    m_max = new_max;
  }

  __shared__ float sm_m[8];
  __shared__ float sm_l[8];
  __shared__ float4 sm_o[8 * 32];
  if (lane == 0) {
    sm_m[w] = m_max;
    sm_l[w] = l_sum;
  }
  sm_o[w * 32 + lane] = make_float4(o0, o1, o2, o3);
  __syncthreads();
  if (w != 0) return;

  float g_max = -1e30f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (sm_l[i] > 0.0f) g_max = fmaxf(g_max, sm_m[i]);
  }
  float g_l = 0.0f;
  float go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float li = sm_l[i];
    if (li > 0.0f) {
      const float scale = exp2f(sm_m[i] - g_max);
      const float4 oi = sm_o[i * 32 + lane];
      g_l += li * scale;
      go0 += oi.x * scale;
      go1 += oi.y * scale;
      go2 += oi.z * scale;
      go3 += oi.w * scale;
    }
  }

  const float inv_l = 1.0f / fmaxf(g_l, 1e-20f);
  const uint2 g_u2 = *reinterpret_cast<const uint2*>(gate_proj_out + out_off);
  const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g_u2);
  const float2 gf0 = __bfloat1622float2(gb[0]);
  const float2 gf1 = __bfloat1622float2(gb[1]);
  __nv_bfloat162 ob[2];
  ob[0] = __floats2bfloat162_rn(
      (go0 * inv_l) / (1.0f + __expf(-gf0.x)),
      (go1 * inv_l) / (1.0f + __expf(-gf0.y)));
  ob[1] = __floats2bfloat162_rn(
      (go2 * inv_l) / (1.0f + __expf(-gf1.x)),
      (go3 * inv_l) / (1.0f + __expf(-gf1.y)));
  *reinterpret_cast<uint2*>(O + out_off) = *reinterpret_cast<const uint2*>(ob);
}

// ============================================================================
// 32. Batched Ragged Draft Context KV Norm + RoPE + Scatter Write
//     Runs after a single batched fc + hidden_norm + 5L k_proj/v_proj on T_VERIFY rows!
//     Only rows with ctx_req_id[t] >= 0 (accepted tokens) are written to d_kcache/d_vcache.
//     Grid: (8, T_VERIFY), Block: 128 threads
// ============================================================================
extern "C" __global__ void dflash2_qk_norm_rope_ragged_write_bf16(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ K_cache,
    __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ ctx_req_id,
    const int32_t* __restrict__ ctx_pos,
    int T_verify,
    int max_cache_len,
    float eps,
    float rope_theta) {
  const int head = blockIdx.x;  // 0..7
  const int t = blockIdx.y;     // 0..T_verify-1
  const int d = threadIdx.x;    // 0..127
  if (t >= T_verify || d >= 128) return;

  const int b = ctx_req_id[t];
  if (b < 0) return;  // rejected or padding slot -> skip!

  const __nv_bfloat16* src = K_in + ((size_t)t * 8 + head) * 128;
  float v = __bfloat162float(src[d]);
  float ss = v * v;
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_w[4];
  const int wid = d >> 5;
  const int lane = d & 31;
  if (lane == 0) s_w[wid] = ss;
  __syncthreads();

  float total = (d < 4) ? s_w[d] : 0.0f;
  if (wid == 0) {
    for (int off = 2; off > 0; off >>= 1) {
      total += __shfl_down_sync(0xFFFFFFFFu, total, off);
    }
  }
  __shared__ float s_inv;
  if (d == 0) s_inv = rsqrtf(total * (1.0f / 128.0f) + eps);
  __syncthreads();

  float normed = v * s_inv * __bfloat162float(k_norm_w[d]);
  __shared__ float s_rot[128];
  s_rot[d] = normed;
  __syncthreads();

  const int pos = ctx_pos[t];
  const int pair_idx = (d < 64) ? d : (d - 64);
  const float freq = powf(rope_theta, -2.0f * (float)pair_idx * (1.0f / 128.0f));
  const float ang = (float)pos * freq;
  const float c = cosf(ang);
  const float s = sinf(ang);
  float out_val = (d < 64) ? (s_rot[d] * c - s_rot[d + 64] * s)
                           : (s_rot[d] * c + s_rot[d - 64] * s);

  const int slot = pos & (max_cache_len - 1);
  const size_t dst = (((size_t)b * 8 + head) * (size_t)max_cache_len + slot) * 128 + d;
  K_cache[dst] = __float2bfloat16(out_val);
  V_cache[dst] = V_in[((size_t)t * 8 + head) * 128 + d];
}

// ============================================================================
// 29. Fused Post-Sublayer RMSNorm + Residual Add + Pre-Next-Sublayer Centered
//     RMSNorm -> BF16 Output (D = 6656, for W4A16 path when M <= 16)
//     Replaces 2 kernels (post_norm_res_add + centered_rmsnorm) + 1 buf_x
//     round-trip per layer (eliminates 52 launches/step in Target Verify!).
//     Grid: (M), Block: 416 threads (13 warps, 1 thread = 16 BF16s via 2x uint4)
//     Uses distinct s_w_post[13], s_w_next[13] SMEM arrays -> 0 SMEM WAR hazards.
// ============================================================================
extern "C" __global__ void muse_target_fused_post_pre_bf16(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ post_w,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16* __restrict__ out_bf16,
    int M,
    float post_eps,
    float next_eps,
    float next_w_offset) {
  const int r = blockIdx.x;
  if (r >= M) return;
  const int c = threadIdx.x;  // 0 .. 415 (D=6656 => 416 groups of 16)
  const int wid = c >> 5;     // 0 .. 12
  const int lane = c & 31;

  const size_t base = (size_t)r * 6656 + (size_t)c * 16;
  const __nv_bfloat16* s_ptr = sub_out + base;
  __nv_bfloat16* r_ptr = residual + base;
  const __nv_bfloat16* pw_ptr = post_w + (size_t)c * 16;
  const __nv_bfloat16* nw_ptr = next_w + (size_t)c * 16;
  __nv_bfloat16* o_ptr = out_bf16 + base;

  // Vectorized 128-bit loads for sub_out (16 BF16s = 2x uint4)
  uint4 s_v0 = *reinterpret_cast<const uint4*>(s_ptr);
  uint4 s_v1 = *reinterpret_cast<const uint4*>(s_ptr + 8);
  const __nv_bfloat16* s_b0 = reinterpret_cast<const __nv_bfloat16*>(&s_v0);
  const __nv_bfloat16* s_b1 = reinterpret_cast<const __nv_bfloat16*>(&s_v1);

  float sv[16];
  float ss_post = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v0 = __bfloat162float(s_b0[i]);
    float v1 = __bfloat162float(s_b1[i]);
    sv[i] = v0;
    sv[i + 8] = v1;
    ss_post += v0 * v0 + v1 * v1;
  }

  for (int off = 16; off > 0; off >>= 1) {
    ss_post += __shfl_down_sync(0xFFFFFFFFu, ss_post, off);
  }
  __shared__ float s_w_post[13];
  __shared__ float s_inv_post;
  if (lane == 0) s_w_post[wid] = ss_post;
  __syncthreads();
  if (c == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 13; ++w) tot += s_w_post[w];
    s_inv_post = rsqrtf(tot * (1.0f / 6656.0f) + post_eps);
  }
  __syncthreads();
  const float inv_post = s_inv_post;

  // Vectorized 128-bit loads for residual + post_w
  uint4 r_v0 = *reinterpret_cast<const uint4*>(r_ptr);
  uint4 r_v1 = *reinterpret_cast<const uint4*>(r_ptr + 8);
  uint4 pw_v0 = *reinterpret_cast<const uint4*>(pw_ptr);
  uint4 pw_v1 = *reinterpret_cast<const uint4*>(pw_ptr + 8);
  const __nv_bfloat16* r_b0 = reinterpret_cast<const __nv_bfloat16*>(&r_v0);
  const __nv_bfloat16* r_b1 = reinterpret_cast<const __nv_bfloat16*>(&r_v1);
  const __nv_bfloat16* pw_b0 = reinterpret_cast<const __nv_bfloat16*>(&pw_v0);
  const __nv_bfloat16* pw_b1 = reinterpret_cast<const __nv_bfloat16*>(&pw_v1);

  uint4 r_out0, r_out1;
  __nv_bfloat16* ro_b0 = reinterpret_cast<__nv_bfloat16*>(&r_out0);
  __nv_bfloat16* ro_b1 = reinterpret_cast<__nv_bfloat16*>(&r_out1);

  float rv[16];
  float ss_next = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float r0 = __bfloat162float(r_b0[i]) + sv[i] * inv_post * (__bfloat162float(pw_b0[i]) + 1.0f);
    float r1 = __bfloat162float(r_b1[i]) + sv[i + 8] * inv_post * (__bfloat162float(pw_b1[i]) + 1.0f);
    ro_b0[i] = __float2bfloat16(r0);
    ro_b1[i] = __float2bfloat16(r1);
    rv[i] = r0;
    rv[i + 8] = r1;
    ss_next += r0 * r0 + r1 * r1;
  }
  *reinterpret_cast<uint4*>(r_ptr) = r_out0;
  *reinterpret_cast<uint4*>(r_ptr + 8) = r_out1;

  for (int off = 16; off > 0; off >>= 1) {
    ss_next += __shfl_down_sync(0xFFFFFFFFu, ss_next, off);
  }
  __shared__ float s_w_next[13];
  __shared__ float s_inv_next;
  if (lane == 0) s_w_next[wid] = ss_next;
  __syncthreads();
  if (c == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 13; ++w) tot += s_w_next[w];
    s_inv_next = rsqrtf(tot * (1.0f / 6656.0f) + next_eps);
  }
  __syncthreads();
  const float inv_next = s_inv_next;

  // Vectorized 128-bit load for next_w and store for out_bf16
  uint4 nw_v0 = *reinterpret_cast<const uint4*>(nw_ptr);
  uint4 nw_v1 = *reinterpret_cast<const uint4*>(nw_ptr + 8);
  const __nv_bfloat16* nw_b0 = reinterpret_cast<const __nv_bfloat16*>(&nw_v0);
  const __nv_bfloat16* nw_b1 = reinterpret_cast<const __nv_bfloat16*>(&nw_v1);

  uint4 o_out0, o_out1;
  __nv_bfloat16* oo_b0 = reinterpret_cast<__nv_bfloat16*>(&o_out0);
  __nv_bfloat16* oo_b1 = reinterpret_cast<__nv_bfloat16*>(&o_out1);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    oo_b0[i] = __float2bfloat16(rv[i] * inv_next * (__bfloat162float(nw_b0[i]) + next_w_offset));
    oo_b1[i] = __float2bfloat16(rv[i + 8] * inv_next * (__bfloat162float(nw_b1[i]) + next_w_offset));
  }
  *reinterpret_cast<uint4*>(o_ptr) = o_out0;
  *reinterpret_cast<uint4*>(o_ptr + 8) = o_out1;
}

// ============================================================================
// 30. W4A16 Swizzled NVFP4 x BF16 Tensor Core GEMM (Direct-BF16, SK=1, N32)
//     Computes Y[M, N] = X[M, K] @ W[N, K]^T directly from BF16 activations
//     and 128x4 cuBLASLt-swizzled NVFP4 weights (ZERO activation quantization).
//     - M_TILE = 16, N_TILE = 32 (2 warps across N x 2 warps split-K = 256 K/iter)
//     - 2-stage pipelined W (uint4) + warp-cooperative S (uint32_t), 0 byte loads
//     - 16-byte aligned zero-bank-conflict SMEM, hoisted * global_scale
//     Grid: (ceil(N / 32), ceil(M / 16), 1), Block: 128 threads
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4) void muse_w4a16_nvfp4_swizzled_bf16(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S_swz,
    float global_scale,
    __nv_bfloat16* __restrict__ Y,
    int M,
    int N,
    int K) {
  const int m_base = blockIdx.y * 16;
  const int n_base = blockIdx.x * 32;
  if (m_base >= M || n_base >= N) return;

  const int w = threadIdx.x >> 5;     // 0..3
  const int wk = w >> 1;              // 0..1 (2-way intra-CTA split-K)
  const int wn = w & 1;               // 0..1 (N-strip within 32-col tile)
  const int lane = threadIdx.x & 31;  // 0..31
  const int gid = lane >> 2;          // 0..7
  const int tid = lane & 3;           // 0..3

  const int n_warp = n_base + wn * 16;
  const int n0 = n_warp + gid;
  const int n1 = n_warp + 8 + gid;
  const bool valid_n0 = (n0 < N);
  const bool valid_n1 = (n1 < N);

  const int s_cols = K >> 4;
  const int s_pad = ((s_cols + 3) >> 2) << 2;
  const int k_half = K >> 1;

  const uint8_t* w_row0 = W + (size_t)n0 * (size_t)k_half;
  const uint8_t* w_row1 = W + (size_t)n1 * (size_t)k_half;

  // Warp-cooperative 128x4 swizzle address: each tid loads 1 of the 4 u32 scale words
  //   tid 0: (n0, lo), tid 1: (n0, hi), tid 2: (n1, lo), tid 3: (n1, hi)
  const int n_s = (tid < 2) ? n0 : n1;
  const bool valid_ns = (n_s < N);
  const size_t ns_tile_base = (size_t)(n_s >> 7) * (size_t)(s_pad >> 2);
  const int ns_in = n_s & 127;
  const size_t ns_intra_off =
      (size_t)(ns_in & 31) * 16 + (size_t)(ns_in >> 5) * 4 + (size_t)(tid & 1) * 512;

  // Each 64-thread split-K group loads its own 16x128 BF16 X tile (4 uint4s/thread)
  const int grp_tid = threadIdx.x & 63;  // 0..63
  const int xr_base = grp_tid >> 4;      // 0..3
  const int xc4 = grp_tid & 15;          // 0..15
  const int sh = tid * 8;

  // 16-byte aligned zero-bank-conflict X staging (2 x 16 x 68 u32s = 8,704 B)
  __align__(16) __shared__ uint32_t sm_x[2][16][68];
  // 2-way intra-CTA split-K FP32 reduction buffer (4,096 B)
  __align__(16) __shared__ float sm_c[2][16][32];

  float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
  float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;

  const int k_aligned = K & ~127;

  // Stage 0 prologue: prefetch W (uint4) + cooperative S (uint32_t) for kb = 0
  uint4 w0_cur = make_uint4(0u, 0u, 0u, 0u);
  uint4 w1_cur = make_uint4(0u, 0u, 0u, 0u);
  uint32_t s_cur = 0u;

  {
    const int k0 = wk * 128;
    if (k0 < k_aligned) {
      const size_t w_off = (size_t)(k0 >> 1) + (size_t)(tid << 4);
      const size_t s_tile_c = (size_t)(k0 >> 6);
      if (valid_n0) {
        w0_cur = *reinterpret_cast<const uint4*>(w_row0 + w_off);
      }
      if (valid_n1) {
        w1_cur = *reinterpret_cast<const uint4*>(w_row1 + w_off);
      }
      if (valid_ns) {
        const size_t s_off = (ns_tile_base + s_tile_c) * 512 + ns_intra_off;
        s_cur = *reinterpret_cast<const uint32_t*>(S_swz + s_off);
      }
    }
  }

  // CTA-uniform K-loop (2-stage W/S software pipeline, 0 divergent __syncthreads)
  for (int kb = 0; kb < k_aligned; kb += 256) {
    const int k = kb + wk * 128;
    const int k_next = k + 256;
    const bool active_k = (k < k_aligned);

    uint4 w0_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint32_t s_nxt = 0u;

    if (k_next < k_aligned) {
      const size_t w_off_n = (size_t)(k_next >> 1) + (size_t)(tid << 4);
      const size_t s_tile_cn = (size_t)(k_next >> 6);
      if (valid_n0) {
        w0_nxt = *reinterpret_cast<const uint4*>(w_row0 + w_off_n);
      }
      if (valid_n1) {
        w1_nxt = *reinterpret_cast<const uint4*>(w_row1 + w_off_n);
      }
      if (valid_ns) {
        const size_t s_off_n = (ns_tile_base + s_tile_cn) * 512 + ns_intra_off;
        s_nxt = *reinterpret_cast<const uint32_t*>(S_swz + s_off_n);
      }
    }

    // Load 16x128 BF16 X tile for this split-K group (128-bit uint4)
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int r_loc = xr_base + rr * 4;
      const uint4 xv = (active_k && (m_base + r_loc < M))
                           ? *reinterpret_cast<const uint4*>(
                                 X + (size_t)(m_base + r_loc) * (size_t)K + k + xc4 * 8)
                           : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sm_x[wk][r_loc][xc4 * 4]) = xv;
    }
    __syncthreads();

    if (active_k) {
      // Half 0: s = 0..3 (K in [k, k + 64))
      const uint32_t s0_lo = __shfl_sync(0xFFFFFFFFu, s_cur, (gid << 2) | 0);
      const uint32_t s1_lo = __shfl_sync(0xFFFFFFFFu, s_cur, (gid << 2) | 2);

      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int col_a0 = s * 8 + tid;
        const int col_a2 = col_a0 + 4;
        const uint32_t a0 = sm_x[wk][gid][col_a0];
        const uint32_t a1 = sm_x[wk][gid + 8][col_a0];
        const uint32_t a2 = sm_x[wk][gid][col_a2];
        const uint32_t a3 = sm_x[wk][gid + 8][col_a2];

        const int src_lane = (gid << 2) | (s >> 1);
        const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w0_cur.z : w0_cur.x, src_lane);
        const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w0_cur.w : w0_cur.y, src_lane);
        const uint32_t w1_lo = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w1_cur.z : w1_cur.x, src_lane);
        const uint32_t w1_hi = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w1_cur.w : w1_cur.y, src_lane);

        uint32_t b0_0 = 0u, b1_0 = 0u;
        if (valid_n0) {
          const uint8_t sb = static_cast<uint8_t>((s0_lo >> (s * 8)) & 0xFFu);
          const float sc = df2_fp8_e4m3_to_f32(sb);
          const __nv_bfloat162 bf0 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w0_lo >> sh) & 0xFFu), sc);
          const __nv_bfloat162 bf1 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w0_hi >> sh) & 0xFFu), sc);
          b0_0 = *reinterpret_cast<const uint32_t*>(&bf0);
          b1_0 = *reinterpret_cast<const uint32_t*>(&bf1);
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c0_0), "+f"(c0_1), "+f"(c0_2), "+f"(c0_3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b1_0));

        uint32_t b0_1 = 0u, b1_1 = 0u;
        if (valid_n1) {
          const uint8_t sb = static_cast<uint8_t>((s1_lo >> (s * 8)) & 0xFFu);
          const float sc = df2_fp8_e4m3_to_f32(sb);
          const __nv_bfloat162 bf0 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w1_lo >> sh) & 0xFFu), sc);
          const __nv_bfloat162 bf1 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w1_hi >> sh) & 0xFFu), sc);
          b0_1 = *reinterpret_cast<const uint32_t*>(&bf0);
          b1_1 = *reinterpret_cast<const uint32_t*>(&bf1);
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c1_0), "+f"(c1_1), "+f"(c1_2), "+f"(c1_3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1), "r"(b1_1));
      }

      // Half 1: s = 4..7 (K in [k + 64, k + 128))
      const uint32_t s0_hi = __shfl_sync(0xFFFFFFFFu, s_cur, (gid << 2) | 1);
      const uint32_t s1_hi = __shfl_sync(0xFFFFFFFFu, s_cur, (gid << 2) | 3);

      #pragma unroll
      for (int s = 4; s < 8; ++s) {
        const int col_a0 = s * 8 + tid;
        const int col_a2 = col_a0 + 4;
        const uint32_t a0 = sm_x[wk][gid][col_a0];
        const uint32_t a1 = sm_x[wk][gid + 8][col_a0];
        const uint32_t a2 = sm_x[wk][gid][col_a2];
        const uint32_t a3 = sm_x[wk][gid + 8][col_a2];

        const int src_lane = (gid << 2) | (s >> 1);
        const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w0_cur.z : w0_cur.x, src_lane);
        const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w0_cur.w : w0_cur.y, src_lane);
        const uint32_t w1_lo = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w1_cur.z : w1_cur.x, src_lane);
        const uint32_t w1_hi = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w1_cur.w : w1_cur.y, src_lane);

        uint32_t b0_0 = 0u, b1_0 = 0u;
        if (valid_n0) {
          const uint8_t sb = static_cast<uint8_t>((s0_hi >> ((s - 4) * 8)) & 0xFFu);
          const float sc = df2_fp8_e4m3_to_f32(sb);
          const __nv_bfloat162 bf0 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w0_lo >> sh) & 0xFFu), sc);
          const __nv_bfloat162 bf1 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w0_hi >> sh) & 0xFFu), sc);
          b0_0 = *reinterpret_cast<const uint32_t*>(&bf0);
          b1_0 = *reinterpret_cast<const uint32_t*>(&bf1);
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c0_0), "+f"(c0_1), "+f"(c0_2), "+f"(c0_3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b1_0));

        uint32_t b0_1 = 0u, b1_1 = 0u;
        if (valid_n1) {
          const uint8_t sb = static_cast<uint8_t>((s1_hi >> ((s - 4) * 8)) & 0xFFu);
          const float sc = df2_fp8_e4m3_to_f32(sb);
          const __nv_bfloat162 bf0 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w1_lo >> sh) & 0xFFu), sc);
          const __nv_bfloat162 bf1 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w1_hi >> sh) & 0xFFu), sc);
          b0_1 = *reinterpret_cast<const uint32_t*>(&bf0);
          b1_1 = *reinterpret_cast<const uint32_t*>(&bf1);
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c1_0), "+f"(c1_1), "+f"(c1_2), "+f"(c1_3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1), "r"(b1_1));
      }
    }
    __syncthreads();

    w0_cur = w0_nxt;
    w1_cur = w1_nxt;
    s_cur = s_nxt;
  }

  // Vectorized tail loop for remaining 16-element K blocks (wk == 0 only, 0 byte loads)
  if (wk == 0 && k_aligned < K) {
    const bool valid_m0 = (m_base + gid < M);
    const bool valid_m1 = (m_base + gid + 8 < M);
    const __nv_bfloat16* x_row0 = X + (size_t)(m_base + gid) * (size_t)K;
    const __nv_bfloat16* x_row1 = X + (size_t)(m_base + gid + 8) * (size_t)K;

    // Load up to 2 aligned uint32_t scale words cooperatively (bounds-safe for K - k_aligned <= 64)
    uint32_t s_tail = 0u;
    const bool need_hi = (k_aligned + 64 < K);
    if (valid_ns && (((tid & 1) == 0) || need_hi)) {
      const size_t s_off_t = (ns_tile_base + (size_t)(k_aligned >> 6)) * 512 + ns_intra_off;
      s_tail = *reinterpret_cast<const uint32_t*>(S_swz + s_off_t);
    }
    const uint32_t s0_tlo = __shfl_sync(0xFFFFFFFFu, s_tail, (gid << 2) | 0);
    const uint32_t s0_thi = __shfl_sync(0xFFFFFFFFu, s_tail, (gid << 2) | 1);
    const uint32_t s1_tlo = __shfl_sync(0xFFFFFFFFu, s_tail, (gid << 2) | 2);
    const uint32_t s1_thi = __shfl_sync(0xFFFFFFFFu, s_tail, (gid << 2) | 3);

    for (int kt = k_aligned; kt < K; kt += 16) {
      const int k_a0 = kt + tid * 2;
      const int k_a2 = kt + 8 + tid * 2;
      const uint32_t a0 = valid_m0 ? *reinterpret_cast<const uint32_t*>(x_row0 + k_a0) : 0u;
      const uint32_t a1 = valid_m1 ? *reinterpret_cast<const uint32_t*>(x_row1 + k_a0) : 0u;
      const uint32_t a2 = valid_m0 ? *reinterpret_cast<const uint32_t*>(x_row0 + k_a2) : 0u;
      const uint32_t a3 = valid_m1 ? *reinterpret_cast<const uint32_t*>(x_row1 + k_a2) : 0u;

      // Cooperative 64-bit uint2 weight loads (8 bytes per 16-K block, 8-byte aligned)
      uint2 w_t = make_uint2(0u, 0u);
      if (tid == 0 && valid_n0) {
        w_t = *reinterpret_cast<const uint2*>(w_row0 + (kt >> 1));
      } else if (tid == 1 && valid_n1) {
        w_t = *reinterpret_cast<const uint2*>(w_row1 + (kt >> 1));
      }
      const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, w_t.x, (gid << 2) | 0);
      const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, w_t.y, (gid << 2) | 0);
      const uint32_t w1_lo = __shfl_sync(0xFFFFFFFFu, w_t.x, (gid << 2) | 1);
      const uint32_t w1_hi = __shfl_sync(0xFFFFFFFFu, w_t.y, (gid << 2) | 1);

      const int s_idx = (kt - k_aligned) >> 4;
      const int s_shift = (s_idx & 3) * 8;

      uint32_t b0_0 = 0u, b1_0 = 0u;
      if (valid_n0) {
        const uint32_t s4 = (s_idx < 4) ? s0_tlo : s0_thi;
        const float sc = df2_fp8_e4m3_to_f32(static_cast<uint8_t>((s4 >> s_shift) & 0xFFu));
        const __nv_bfloat162 bf0 =
            df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w0_lo >> sh) & 0xFFu), sc);
        const __nv_bfloat162 bf1 =
            df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w0_hi >> sh) & 0xFFu), sc);
        b0_0 = *reinterpret_cast<const uint32_t*>(&bf0);
        b1_0 = *reinterpret_cast<const uint32_t*>(&bf1);
      }
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
          : "+f"(c0_0), "+f"(c0_1), "+f"(c0_2), "+f"(c0_3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b1_0));

      uint32_t b0_1 = 0u, b1_1 = 0u;
      if (valid_n1) {
        const uint32_t s4 = (s_idx < 4) ? s1_tlo : s1_thi;
        const float sc = df2_fp8_e4m3_to_f32(static_cast<uint8_t>((s4 >> s_shift) & 0xFFu));
        const __nv_bfloat162 bf0 =
            df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w1_lo >> sh) & 0xFFu), sc);
        const __nv_bfloat162 bf1 =
            df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w1_hi >> sh) & 0xFFu), sc);
        b0_1 = *reinterpret_cast<const uint32_t*>(&bf0);
        b1_1 = *reinterpret_cast<const uint32_t*>(&bf1);
      }
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
          : "+f"(c1_0), "+f"(c1_1), "+f"(c1_2), "+f"(c1_3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1), "r"(b1_1));
    }
  }

  // 2-Way intra-CTA Split-K reduction + hoisted * global_scale -> direct coalesced BF16 store
  const int c_off = wn * 16;
  sm_c[wk][gid][c_off + tid * 2]              = c0_0;
  sm_c[wk][gid][c_off + tid * 2 + 1]          = c0_1;
  sm_c[wk][gid + 8][c_off + tid * 2]          = c0_2;
  sm_c[wk][gid + 8][c_off + tid * 2 + 1]      = c0_3;
  sm_c[wk][gid][c_off + 8 + tid * 2]          = c1_0;
  sm_c[wk][gid][c_off + 8 + tid * 2 + 1]      = c1_1;
  sm_c[wk][gid + 8][c_off + 8 + tid * 2]      = c1_2;
  sm_c[wk][gid + 8][c_off + 8 + tid * 2 + 1]  = c1_3;
  __syncthreads();

  const int c_col = threadIdx.x & 31;  // 0..31
  const int r_blk = threadIdx.x >> 5;  // 0..3
  if (n_base + c_col < N) {
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int r = r_blk + rr * 4;
      if (m_base + r < M) {
        const float sum = (sm_c[0][r][c_col] + sm_c[1][r][c_col]) * global_scale;
        Y[(size_t)(m_base + r) * (size_t)N + (size_t)(n_base + c_col)] = __float2bfloat16(sum);
      }
    }
  }
}

// ============================================================================
// 31. Fused MLP Gate+Up SwiGLU -> BF16 Output (for Full-W4A16 MLPs, M <= 16)
//     Reads fused gate_up[M, 2 * inter_dim] (gate[0..inter_dim], up[0..inter_dim]),
//     computes out[m, i] = bf16(silu(gate[m, i]) * (up[m, i] * s_up_ratio)).
//     128-bit vectorized uint4 loads/stores (8 BF16s/thread), safe scalar tail
//     if inter_dim % 8 != 0, 0 shared memory, 0 spills.
//     Grid: (ceil(ceil(inter_dim / 8) / 256), M, 1), Block: 256 threads
// ============================================================================
__device__ __forceinline__ uint32_t df2_silu_mul_bf162(
    uint32_t g_bits, uint32_t u_bits, float s_up_ratio) {
  const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g_bits));
  const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_bits));
  const float a0 = (gf.x / (1.0f + __expf(-gf.x))) * (uf.x * s_up_ratio);
  const float a1 = (gf.y / (1.0f + __expf(-gf.y))) * (uf.y * s_up_ratio);
  const __nv_bfloat162 ob = __floats2bfloat162_rn(a0, a1);
  return *reinterpret_cast<const uint32_t*>(&ob);
}

extern "C" __global__ void dflash2_silu_mul_bf16(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int M,
    int inter_dim,
    float s_up_ratio) {
  const int m = blockIdx.y;
  const int i0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (m >= M || i0 >= inter_dim) return;

  const size_t row_base = (size_t)m * (size_t)(inter_dim * 2);
  const __nv_bfloat16* g_row = gate_up + row_base;
  const __nv_bfloat16* u_row = gate_up + row_base + (size_t)inter_dim;
  __nv_bfloat16* o_row = out + (size_t)m * (size_t)inter_dim;

  if ((inter_dim & 7) == 0) {
    const uint4 g_u4 = *reinterpret_cast<const uint4*>(g_row + i0);
    const uint4 u_u4 = *reinterpret_cast<const uint4*>(u_row + i0);
    uint4 o_u4;
    o_u4.x = df2_silu_mul_bf162(g_u4.x, u_u4.x, s_up_ratio);
    o_u4.y = df2_silu_mul_bf162(g_u4.y, u_u4.y, s_up_ratio);
    o_u4.z = df2_silu_mul_bf162(g_u4.z, u_u4.z, s_up_ratio);
    o_u4.w = df2_silu_mul_bf162(g_u4.w, u_u4.w, s_up_ratio);
    *reinterpret_cast<uint4*>(o_row + i0) = o_u4;
  } else {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int idx = i0 + j;
      if (idx < inter_dim) {
        const float g = __bfloat162float(g_row[idx]);
        const float u = __bfloat162float(u_row[idx]);
        const float act = (g / (1.0f + __expf(-g))) * (u * s_up_ratio);
        o_row[idx] = __float2bfloat16(act);
      }
    }
  }
}

// ============================================================================
// 32. W4A16 Swizzled NVFP4 x BF16 Deterministic Split-K FP32 Partial Sums (N32)
//     - Targets narrow-N / deep-K shapes with grid.z Split-K
//     - Warp-cooperative uint32_t scale loads + 2-stage software pipeline, 0 byte loads
//     - 0 atomicAdd: writes deterministic FP32 partial sums to P_f32[kz, m, n]
//     - Hoisted * global_scale deferred to muse_splitk_reduce_bf16
//     Grid: (ceil(N / 32), ceil(M / 16), split_k), Block: 128 threads
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4) void muse_w4a16_nvfp4_splitk_f32(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S_swz,
    float* __restrict__ P_f32,
    int M,
    int N,
    int K,
    int split_k) {
  const int m_base = blockIdx.y * 16;
  const int n_base = blockIdx.x * 32;
  if (m_base >= M || n_base >= N) return;

  const int kz = blockIdx.z;

  const int w = threadIdx.x >> 5;     // 0..3
  const int wk = w >> 1;              // 0..1 (2-way intra-CTA split-K)
  const int wn = w & 1;               // 0..1 (N-strip within 32-col tile)
  const int lane = threadIdx.x & 31;  // 0..31
  const int gid = lane >> 2;          // 0..7
  const int tid = lane & 3;           // 0..3

  const int n_warp = n_base + wn * 16;
  const int n0 = n_warp + gid;
  const int n1 = n_warp + 8 + gid;
  const bool valid_n0 = (n0 < N);
  const bool valid_n1 = (n1 < N);

  const int s_cols = K >> 4;
  const int s_pad = ((s_cols + 3) >> 2) << 2;
  const int k_half = K >> 1;

  const uint8_t* w_row0 = W + (size_t)n0 * (size_t)k_half;
  const uint8_t* w_row1 = W + (size_t)n1 * (size_t)k_half;

  // Warp-cooperative 128x4 swizzle address: each tid loads 1 of the 4 u32 scale words
  const int n_s = (tid < 2) ? n0 : n1;
  const bool valid_ns = (n_s < N);
  const size_t ns_tile_base = (size_t)(n_s >> 7) * (size_t)(s_pad >> 2);
  const int ns_in = n_s & 127;
  const size_t ns_intra_off =
      (size_t)(ns_in & 31) * 16 + (size_t)(ns_in >> 5) * 4 + (size_t)(tid & 1) * 512;

  const int grp_tid = threadIdx.x & 63;  // 0..63
  const int xr_base = grp_tid >> 4;      // 0..3
  const int xc4 = grp_tid & 15;          // 0..15
  const int sh = tid * 8;

  __align__(16) __shared__ uint32_t sm_x[2][16][68];
  __align__(16) __shared__ float sm_c[2][16][32];

  float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
  float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;

  // CTA-uniform K-slice partitioning (in 256-element steps of 2x128 chunks)
  const int k_aligned = K & ~127;
  const int num_chunks = k_aligned >> 7;
  const int total_steps = (num_chunks + 1) >> 1;
  const int steps_per_split = (total_steps + split_k - 1) / split_k;
  const int chunk_start = kz * steps_per_split * 2;
  const int chunk_end_raw = chunk_start + steps_per_split * 2;
  const int chunk_end = (chunk_end_raw < num_chunks) ? chunk_end_raw : num_chunks;
  const int k_start = chunk_start << 7;
  const int k_end = chunk_end << 7;

  // Stage 0 prologue: prefetch W (uint4) + cooperative S (uint32_t) for kb = k_start
  uint4 w0_cur = make_uint4(0u, 0u, 0u, 0u);
  uint4 w1_cur = make_uint4(0u, 0u, 0u, 0u);
  uint32_t s_cur = 0u;

  {
    const int k0 = k_start + wk * 128;
    if (k0 < k_end) {
      const size_t w_off = (size_t)(k0 >> 1) + (size_t)(tid << 4);
      const size_t s_tile_c = (size_t)(k0 >> 6);
      if (valid_n0) {
        w0_cur = *reinterpret_cast<const uint4*>(w_row0 + w_off);
      }
      if (valid_n1) {
        w1_cur = *reinterpret_cast<const uint4*>(w_row1 + w_off);
      }
      if (valid_ns) {
        const size_t s_off = (ns_tile_base + s_tile_c) * 512 + ns_intra_off;
        s_cur = *reinterpret_cast<const uint32_t*>(S_swz + s_off);
      }
    }
  }

  // CTA-uniform K-loop (2-stage W/S software pipeline, 0 divergent __syncthreads)
  for (int kb = k_start; kb < k_end; kb += 256) {
    const int k = kb + wk * 128;
    const int k_next = k + 256;
    const bool active_k = (k < k_end);

    uint4 w0_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint32_t s_nxt = 0u;

    if (k_next < k_end) {
      const size_t w_off_n = (size_t)(k_next >> 1) + (size_t)(tid << 4);
      const size_t s_tile_cn = (size_t)(k_next >> 6);
      if (valid_n0) {
        w0_nxt = *reinterpret_cast<const uint4*>(w_row0 + w_off_n);
      }
      if (valid_n1) {
        w1_nxt = *reinterpret_cast<const uint4*>(w_row1 + w_off_n);
      }
      if (valid_ns) {
        const size_t s_off_n = (ns_tile_base + s_tile_cn) * 512 + ns_intra_off;
        s_nxt = *reinterpret_cast<const uint32_t*>(S_swz + s_off_n);
      }
    }

    // Load 16x128 BF16 X tile for this split-K group (128-bit uint4)
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int r_loc = xr_base + rr * 4;
      const uint4 xv = (active_k && (m_base + r_loc < M))
                           ? *reinterpret_cast<const uint4*>(
                                 X + (size_t)(m_base + r_loc) * (size_t)K + k + xc4 * 8)
                           : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sm_x[wk][r_loc][xc4 * 4]) = xv;
    }
    __syncthreads();

    if (active_k) {
      // Half 0: s = 0..3 (K in [k, k + 64))
      const uint32_t s0_lo = __shfl_sync(0xFFFFFFFFu, s_cur, (gid << 2) | 0);
      const uint32_t s1_lo = __shfl_sync(0xFFFFFFFFu, s_cur, (gid << 2) | 2);

      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int col_a0 = s * 8 + tid;
        const int col_a2 = col_a0 + 4;
        const uint32_t a0 = sm_x[wk][gid][col_a0];
        const uint32_t a1 = sm_x[wk][gid + 8][col_a0];
        const uint32_t a2 = sm_x[wk][gid][col_a2];
        const uint32_t a3 = sm_x[wk][gid + 8][col_a2];

        const int src_lane = (gid << 2) | (s >> 1);
        const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w0_cur.z : w0_cur.x, src_lane);
        const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w0_cur.w : w0_cur.y, src_lane);
        const uint32_t w1_lo = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w1_cur.z : w1_cur.x, src_lane);
        const uint32_t w1_hi = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w1_cur.w : w1_cur.y, src_lane);

        uint32_t b0_0 = 0u, b1_0 = 0u;
        if (valid_n0) {
          const uint8_t sb = static_cast<uint8_t>((s0_lo >> (s * 8)) & 0xFFu);
          const float sc = df2_fp8_e4m3_to_f32(sb);
          const __nv_bfloat162 bf0 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w0_lo >> sh) & 0xFFu), sc);
          const __nv_bfloat162 bf1 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w0_hi >> sh) & 0xFFu), sc);
          b0_0 = *reinterpret_cast<const uint32_t*>(&bf0);
          b1_0 = *reinterpret_cast<const uint32_t*>(&bf1);
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c0_0), "+f"(c0_1), "+f"(c0_2), "+f"(c0_3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b1_0));

        uint32_t b0_1 = 0u, b1_1 = 0u;
        if (valid_n1) {
          const uint8_t sb = static_cast<uint8_t>((s1_lo >> (s * 8)) & 0xFFu);
          const float sc = df2_fp8_e4m3_to_f32(sb);
          const __nv_bfloat162 bf0 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w1_lo >> sh) & 0xFFu), sc);
          const __nv_bfloat162 bf1 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w1_hi >> sh) & 0xFFu), sc);
          b0_1 = *reinterpret_cast<const uint32_t*>(&bf0);
          b1_1 = *reinterpret_cast<const uint32_t*>(&bf1);
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c1_0), "+f"(c1_1), "+f"(c1_2), "+f"(c1_3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1), "r"(b1_1));
      }

      // Half 1: s = 4..7 (K in [k + 64, k + 128))
      const uint32_t s0_hi = __shfl_sync(0xFFFFFFFFu, s_cur, (gid << 2) | 1);
      const uint32_t s1_hi = __shfl_sync(0xFFFFFFFFu, s_cur, (gid << 2) | 3);

      #pragma unroll
      for (int s = 4; s < 8; ++s) {
        const int col_a0 = s * 8 + tid;
        const int col_a2 = col_a0 + 4;
        const uint32_t a0 = sm_x[wk][gid][col_a0];
        const uint32_t a1 = sm_x[wk][gid + 8][col_a0];
        const uint32_t a2 = sm_x[wk][gid][col_a2];
        const uint32_t a3 = sm_x[wk][gid + 8][col_a2];

        const int src_lane = (gid << 2) | (s >> 1);
        const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w0_cur.z : w0_cur.x, src_lane);
        const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w0_cur.w : w0_cur.y, src_lane);
        const uint32_t w1_lo = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w1_cur.z : w1_cur.x, src_lane);
        const uint32_t w1_hi = __shfl_sync(0xFFFFFFFFu, (s & 1) ? w1_cur.w : w1_cur.y, src_lane);

        uint32_t b0_0 = 0u, b1_0 = 0u;
        if (valid_n0) {
          const uint8_t sb = static_cast<uint8_t>((s0_hi >> ((s - 4) * 8)) & 0xFFu);
          const float sc = df2_fp8_e4m3_to_f32(sb);
          const __nv_bfloat162 bf0 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w0_lo >> sh) & 0xFFu), sc);
          const __nv_bfloat162 bf1 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w0_hi >> sh) & 0xFFu), sc);
          b0_0 = *reinterpret_cast<const uint32_t*>(&bf0);
          b1_0 = *reinterpret_cast<const uint32_t*>(&bf1);
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c0_0), "+f"(c0_1), "+f"(c0_2), "+f"(c0_3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b1_0));

        uint32_t b0_1 = 0u, b1_1 = 0u;
        if (valid_n1) {
          const uint8_t sb = static_cast<uint8_t>((s1_hi >> ((s - 4) * 8)) & 0xFFu);
          const float sc = df2_fp8_e4m3_to_f32(sb);
          const __nv_bfloat162 bf0 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w1_lo >> sh) & 0xFFu), sc);
          const __nv_bfloat162 bf1 =
              df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w1_hi >> sh) & 0xFFu), sc);
          b0_1 = *reinterpret_cast<const uint32_t*>(&bf0);
          b1_1 = *reinterpret_cast<const uint32_t*>(&bf1);
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c1_0), "+f"(c1_1), "+f"(c1_2), "+f"(c1_3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1), "r"(b1_1));
      }
    }
    __syncthreads();

    w0_cur = w0_nxt;
    w1_cur = w1_nxt;
    s_cur = s_nxt;
  }

  // Vectorized tail loop for remaining 16-element K blocks (kz == 0 && wk == 0 only, 0 byte loads)
  if (kz == 0 && wk == 0 && k_aligned < K) {
    const bool valid_m0 = (m_base + gid < M);
    const bool valid_m1 = (m_base + gid + 8 < M);
    const __nv_bfloat16* x_row0 = X + (size_t)(m_base + gid) * (size_t)K;
    const __nv_bfloat16* x_row1 = X + (size_t)(m_base + gid + 8) * (size_t)K;

    uint32_t s_tail = 0u;
    const bool need_hi = (k_aligned + 64 < K);
    if (valid_ns && (((tid & 1) == 0) || need_hi)) {
      const size_t s_off_t = (ns_tile_base + (size_t)(k_aligned >> 6)) * 512 + ns_intra_off;
      s_tail = *reinterpret_cast<const uint32_t*>(S_swz + s_off_t);
    }
    const uint32_t s0_tlo = __shfl_sync(0xFFFFFFFFu, s_tail, (gid << 2) | 0);
    const uint32_t s0_thi = __shfl_sync(0xFFFFFFFFu, s_tail, (gid << 2) | 1);
    const uint32_t s1_tlo = __shfl_sync(0xFFFFFFFFu, s_tail, (gid << 2) | 2);
    const uint32_t s1_thi = __shfl_sync(0xFFFFFFFFu, s_tail, (gid << 2) | 3);

    for (int kt = k_aligned; kt < K; kt += 16) {
      const int k_a0 = kt + tid * 2;
      const int k_a2 = kt + 8 + tid * 2;
      const uint32_t a0 = valid_m0 ? *reinterpret_cast<const uint32_t*>(x_row0 + k_a0) : 0u;
      const uint32_t a1 = valid_m1 ? *reinterpret_cast<const uint32_t*>(x_row1 + k_a0) : 0u;
      const uint32_t a2 = valid_m0 ? *reinterpret_cast<const uint32_t*>(x_row0 + k_a2) : 0u;
      const uint32_t a3 = valid_m1 ? *reinterpret_cast<const uint32_t*>(x_row1 + k_a2) : 0u;

      uint2 w_t = make_uint2(0u, 0u);
      if (tid == 0 && valid_n0) {
        w_t = *reinterpret_cast<const uint2*>(w_row0 + (kt >> 1));
      } else if (tid == 1 && valid_n1) {
        w_t = *reinterpret_cast<const uint2*>(w_row1 + (kt >> 1));
      }
      const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, w_t.x, (gid << 2) | 0);
      const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, w_t.y, (gid << 2) | 0);
      const uint32_t w1_lo = __shfl_sync(0xFFFFFFFFu, w_t.x, (gid << 2) | 1);
      const uint32_t w1_hi = __shfl_sync(0xFFFFFFFFu, w_t.y, (gid << 2) | 1);

      const int s_idx = (kt - k_aligned) >> 4;
      const int s_shift = (s_idx & 3) * 8;

      uint32_t b0_0 = 0u, b1_0 = 0u;
      if (valid_n0) {
        const uint32_t s4 = (s_idx < 4) ? s0_tlo : s0_thi;
        const float sc = df2_fp8_e4m3_to_f32(static_cast<uint8_t>((s4 >> s_shift) & 0xFFu));
        const __nv_bfloat162 bf0 =
            df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w0_lo >> sh) & 0xFFu), sc);
        const __nv_bfloat162 bf1 =
            df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w0_hi >> sh) & 0xFFu), sc);
        b0_0 = *reinterpret_cast<const uint32_t*>(&bf0);
        b1_0 = *reinterpret_cast<const uint32_t*>(&bf1);
      }
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
          : "+f"(c0_0), "+f"(c0_1), "+f"(c0_2), "+f"(c0_3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b1_0));

      uint32_t b0_1 = 0u, b1_1 = 0u;
      if (valid_n1) {
        const uint32_t s4 = (s_idx < 4) ? s1_tlo : s1_thi;
        const float sc = df2_fp8_e4m3_to_f32(static_cast<uint8_t>((s4 >> s_shift) & 0xFFu));
        const __nv_bfloat162 bf0 =
            df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w1_lo >> sh) & 0xFFu), sc);
        const __nv_bfloat162 bf1 =
            df2_dequant_fp4x2_to_bf162(static_cast<uint8_t>((w1_hi >> sh) & 0xFFu), sc);
        b0_1 = *reinterpret_cast<const uint32_t*>(&bf0);
        b1_1 = *reinterpret_cast<const uint32_t*>(&bf1);
      }
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
          : "+f"(c1_0), "+f"(c1_1), "+f"(c1_2), "+f"(c1_3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1), "r"(b1_1));
    }
  }

  // 2-Way intra-CTA Split-K reduction -> coalesced FP32 partial-sum store to P_f32[kz, m, n]
  const int c_off = wn * 16;
  sm_c[wk][gid][c_off + tid * 2]              = c0_0;
  sm_c[wk][gid][c_off + tid * 2 + 1]          = c0_1;
  sm_c[wk][gid + 8][c_off + tid * 2]          = c0_2;
  sm_c[wk][gid + 8][c_off + tid * 2 + 1]      = c0_3;
  sm_c[wk][gid][c_off + 8 + tid * 2]          = c1_0;
  sm_c[wk][gid][c_off + 8 + tid * 2 + 1]      = c1_1;
  sm_c[wk][gid + 8][c_off + 8 + tid * 2]      = c1_2;
  sm_c[wk][gid + 8][c_off + 8 + tid * 2 + 1]  = c1_3;
  __syncthreads();

  const int c_col = threadIdx.x & 31;  // 0..31
  const int r_blk = threadIdx.x >> 5;  // 0..3
  const size_t p_slice_base = (size_t)kz * (size_t)M * (size_t)N;
  if (n_base + c_col < N) {
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int r = r_blk + rr * 4;
      if (m_base + r < M) {
        const float sum = sm_c[0][r][c_col] + sm_c[1][r][c_col];
        P_f32[p_slice_base + (size_t)(m_base + r) * (size_t)N + (size_t)(n_base + c_col)] = sum;
      }
    }
  }
}

// ============================================================================
// 33. Deterministic Split-K Epilogue Reduce: FP32[split_k, total_elems] -> BF16[total_elems]
//     - Fixed reduction order kz = 0..split_k-1 (100% deterministic, 0 atomicAdd)
//     - Applies hoisted * global_scale ONCE right before BF16 RNE conversion
//     - 128-bit float4 loads + 64-bit uint2 (4 BF16s) stores when (total_elems % 4) == 0,
//       with alignment-safe scalar fallback for odd total_elems
//     Grid:
//       if (total_elems % 4 == 0): (ceil((total_elems / 4) / 256), 1, 1) == ((total_elems + 1023) / 1024, 1, 1)
//       else:                      ((total_elems + 255) / 256, 1, 1)
//     Block: 256 threads
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void muse_splitk_reduce_bf16(
    const float* __restrict__ P_f32,
    float global_scale,
    __nv_bfloat16* __restrict__ Y,
    int total_elems,
    int split_k) {
  const size_t total = (size_t)total_elems;
  const size_t gid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;

  if ((total & 3u) == 0u) {
    const size_t base = gid << 2;
    if (base >= total) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int kz = 0; kz < split_k; ++kz) {
      const float4 v = *reinterpret_cast<const float4*>(P_f32 + (size_t)kz * total + base);
      a0 += v.x;
      a1 += v.y;
      a2 += v.z;
      a3 += v.w;
    }
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(a0 * global_scale, a1 * global_scale);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(a2 * global_scale, a3 * global_scale);
    uint2 out2;
    out2.x = *reinterpret_cast<const uint32_t*>(&b01);
    out2.y = *reinterpret_cast<const uint32_t*>(&b23);
    *reinterpret_cast<uint2*>(Y + base) = out2;
  } else {
    if (gid >= total) return;
    float acc = 0.0f;
    for (int kz = 0; kz < split_k; ++kz) {
      acc += P_f32[(size_t)kz * total + gid];
    }
    Y[gid] = __float2bfloat16(acc * global_scale);
  }
}

// ============================================================================
// 34. Tensor Core BF16 FlashAttention-2 Prefill Kernel (sm_120a)
//     Drop-in replacement for muse_target_causal_gqa_gated_bf16 during prefill.
//     Tile: BR = 64 (4 warps x 16 rows/warp, Block = 128), BC = 32, HEAD_DIM = 128
//     Grid: (32, ceil(T / 64), 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 2) void muse_target_causal_gqa_gated_fa2_bf16(
    const __nv_bfloat16* __restrict__ Q,        // [T, 32, 128]
    const __nv_bfloat16* __restrict__ K_cache,  // [2, max_cache_len, 128]
    const __nv_bfloat16* __restrict__ V_cache,  // [2, max_cache_len, 128]
    const __nv_bfloat16* __restrict__ Gate,     // [T, 32, 128]
    __nv_bfloat16* __restrict__ Out,            // [T, 32, 128]
    int start_pos,
    int T,
    int max_cache_len,
    int sliding_window) {
  constexpr int BR = 64;
  constexpr int BC = 32;
  constexpr int HEAD_DIM = 128;
  constexpr int SMEM_STRIDE = 136;  // 128 + 8 BF16 = 272 bytes (16B aligned, 0 bank conflicts)
  constexpr float Q_SCALE = 0.08838834764831845f * 1.4426950408889634f;  // (1/sqrt(128)) * log2(e)

  const int qh = blockIdx.x;          // 0..31
  const int q_start_cta = blockIdx.y * BR;
  if (q_start_cta >= T) return;       // CTA-uniform early exit

  const int tid_blk = threadIdx.x;    // 0..127
  const int wid = tid_blk >> 5;       // 0..3
  const int lane = tid_blk & 31;      // 0..31
  const int gid = lane >> 2;          // 0..7
  const int tid = lane & 3;           // 0..3
  const int kvh = qh >> 4;            // 32 Q heads / 2 KV heads -> 16:1 GQA
  const int kv_mask = max_cache_len - 1;

  // CTA-uniform KV loop bounds (ZERO thread divergence across __syncthreads())
  const int q_end_cta = (q_start_cta + BR - 1 < T - 1) ? (q_start_cta + BR - 1) : (T - 1);
  const int q_pos_min = start_pos + q_start_cta;
  const int q_pos_max = start_pos + q_end_cta;
  const int kv_start_cta = (sliding_window > 0 && q_pos_min >= sliding_window)
      ? (q_pos_min - sliding_window + 1)
      : 0;
  const int kv_end_cta = q_pos_max;

  // 34,816 bytes total static SMEM (<= 48 KB default limit)
  __align__(16) __shared__ __nv_bfloat16 sQ[BR][SMEM_STRIDE];
  __align__(16) __shared__ __nv_bfloat16 sK[BC][SMEM_STRIDE];
  __align__(16) __shared__ __nv_bfloat16 sV[BC][SMEM_STRIDE];

  // Cooperative 128-bit uint4 loader coordinates (16 threads/row x 8 BF16 = 128 BF16/row)
  const int ld_r = tid_blk >> 4;          // 0..7
  const int ld_c = (tid_blk & 15) << 3;   // 0, 8, 16, ..., 120
  const __nv_bfloat16* k_head_base =
      K_cache + (size_t)kvh * (size_t)max_cache_len * HEAD_DIM + ld_c;
  const __nv_bfloat16* v_head_base =
      V_cache + (size_t)kvh * (size_t)max_cache_len * HEAD_DIM + ld_c;

  // Prologue 1: Cooperative load Q[q_start_cta .. q_start_cta + 63, qh, :] -> sQ
  #pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int r = s * 8 + ld_r;
    const int qt = q_start_cta + r;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (qt < T) {
      qv = *reinterpret_cast<const uint4*>(
          Q + ((size_t)qt * 32 + (size_t)qh) * HEAD_DIM + ld_c);
    }
    *reinterpret_cast<uint4*>(&sQ[r][ld_c]) = qv;
  }

  // Prologue 2: Cooperative load initial KV tile (kv_start_cta .. kv_start_cta + 31) -> sK, sV
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int r = s * 8 + ld_r;
    const int kv_pos = kv_start_cta + r;
    uint4 kv = make_uint4(0u, 0u, 0u, 0u);
    uint4 vv = make_uint4(0u, 0u, 0u, 0u);
    if (kv_pos <= kv_end_cta) {
      const size_t kv_off = (size_t)(kv_pos & kv_mask) * HEAD_DIM;
      kv = *reinterpret_cast<const uint4*>(k_head_base + kv_off);
      vv = *reinterpret_cast<const uint4*>(v_head_base + kv_off);
    }
    *reinterpret_cast<uint4*>(&sK[r][ld_c]) = kv;
    *reinterpret_cast<uint4*>(&sV[r][ld_c]) = vv;
  }
  __syncthreads();

  // Per-warp query row indices & causal/SWA bounds
  const int warp_row = wid * 16;
  const int qt0 = q_start_cta + warp_row + gid;
  const int qt1 = q_start_cta + warp_row + gid + 8;
  const int q_pos0 = start_pos + qt0;
  const int q_pos1 = start_pos + qt1;
  const int win_start0 = (sliding_window > 0 && q_pos0 >= sliding_window)
      ? (q_pos0 - sliding_window + 1)
      : 0;
  const int win_start1 = (sliding_window > 0 && q_pos1 >= sliding_window)
      ? (q_pos1 - sliding_window + 1)
      : 0;

  // ldmatrix lane-invariant offsets
  const int q_ldm_row = warp_row + (lane & 15);
  const int q_ldm_col_off = (lane >> 4) << 3;         // 0 for lanes 0..15, 8 for lanes 16..31
  const int k_ldm_row_off = lane & 7;                 // 0..7
  const int k_ldm_col_off = ((lane >> 3) & 1) << 3;   // 0 for lanes 0..7, 8 for lanes 8..15
  const int v_ldm_row_off = lane & 15;                // 0..15

  // FP32 output accumulator O[16 x 128] (16 N-tiles x 4 FP32 regs/lane = 64 regs)
  float o[16][4];
  #pragma unroll
  for (int j = 0; j < 16; ++j) {
    o[j][0] = 0.0f;
    o[j][1] = 0.0f;
    o[j][2] = 0.0f;
    o[j][3] = 0.0f;
  }

  // Online softmax running statistics in FP32
  const float neg_inf = -__int_as_float(0x7f800000);
  float m0 = neg_inf;
  float m1 = neg_inf;
  float l0 = 0.0f;
  float l1 = 0.0f;

  // Main CTA-uniform KV loop with 2-stage register-buffered software pipelining
  for (int kv_base = kv_start_cta; kv_base <= kv_end_cta; kv_base += BC) {
    // Stage 1: Prefetch next KV tile (kv_base + BC) into registers while current tile computes
    const int next_kv_base = kv_base + BC;
    const bool has_next = (next_kv_base <= kv_end_cta);
    uint4 k_next[4];
    uint4 v_next[4];
    if (has_next) {
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int r = s * 8 + ld_r;
        const int kv_pos = next_kv_base + r;
        if (kv_pos <= kv_end_cta) {
          const size_t kv_off = (size_t)(kv_pos & kv_mask) * HEAD_DIM;
          k_next[s] = *reinterpret_cast<const uint4*>(k_head_base + kv_off);
          v_next[s] = *reinterpret_cast<const uint4*>(v_head_base + kv_off);
        } else {
          k_next[s] = make_uint4(0u, 0u, 0u, 0u);
          v_next[s] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }

    // Stage 2: S[16 x 32] = Q[16 x 128] @ K[32 x 128]^T via BF16 Tensor Core MMA
    float s_acc[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
      s_acc[n][0] = 0.0f;
      s_acc[n][1] = 0.0f;
      s_acc[n][2] = 0.0f;
      s_acc[n][3] = 0.0f;
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      uint32_t a0, a1, a2, a3;
      const uint32_t q_smem_addr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sQ[q_ldm_row][k * 16 + q_ldm_col_off]));
      asm volatile(
          "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
          : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
          : "r"(q_smem_addr));

      #pragma unroll
      for (int n = 0; n < 4; ++n) {
        uint32_t b0, b1;
        const uint32_t k_smem_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sK[n * 8 + k_ldm_row_off][k * 16 + k_ldm_col_off]));
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
            : "=r"(b0), "=r"(b1)
            : "r"(k_smem_addr));

        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(s_acc[n][0]), "+f"(s_acc[n][1]), "+f"(s_acc[n][2]), "+f"(s_acc[n][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }

    // Stage 3: FP32 post-scale, causal + SWA mask, and NaN-free online softmax
    float tile_max0 = neg_inf;
    float tile_max1 = neg_inf;
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int kv_e = kv_base + n * 8 + tid * 2;
      const int kv_o = kv_e + 1;

      const bool v0e = (qt0 < T) && (kv_e >= win_start0) && (kv_e <= q_pos0);
      const bool v0o = (qt0 < T) && (kv_o >= win_start0) && (kv_o <= q_pos0);
      const bool v1e = (qt1 < T) && (kv_e >= win_start1) && (kv_e <= q_pos1);
      const bool v1o = (qt1 < T) && (kv_o >= win_start1) && (kv_o <= q_pos1);

      s_acc[n][0] = v0e ? (s_acc[n][0] * Q_SCALE) : neg_inf;
      s_acc[n][1] = v0o ? (s_acc[n][1] * Q_SCALE) : neg_inf;
      s_acc[n][2] = v1e ? (s_acc[n][2] * Q_SCALE) : neg_inf;
      s_acc[n][3] = v1o ? (s_acc[n][3] * Q_SCALE) : neg_inf;

      tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[n][0], s_acc[n][1]));
      tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[n][2], s_acc[n][3]));
    }

    // 4-lane subgroup rowmax reduction (tid = 0..3)
    tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xFFFFFFFFu, tile_max0, 1));
    tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xFFFFFFFFu, tile_max0, 2));
    tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xFFFFFFFFu, tile_max1, 1));
    tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xFFFFFFFFu, tile_max1, 2));

    const bool tile_valid0 = (tile_max0 > -1e29f);
    const bool tile_valid1 = (tile_max1 > -1e29f);
    const float m_new0 = tile_valid0 ? fmaxf(m0, tile_max0) : m0;
    const float m_new1 = tile_valid1 ? fmaxf(m1, tile_max1) : m1;
    const float alpha0 = (tile_valid0 && (m0 > -1e29f)) ? exp2f(m0 - m_new0) : 1.0f;
    const float alpha1 = (tile_valid1 && (m1 > -1e29f)) ? exp2f(m1 - m_new1) : 1.0f;

    // Rescale running O accumulator & denominator l
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      o[j][0] *= alpha0;
      o[j][1] *= alpha0;
      o[j][2] *= alpha1;
      o[j][3] *= alpha1;
    }
    l0 *= alpha0;
    l1 *= alpha1;

    // Compute P = exp2f(S - m_new), rowsum, and pack directly into BF16x2 MMA A-fragments
    float tile_sum0 = 0.0f;
    float tile_sum1 = 0.0f;
    uint32_t p_frag[2][4];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int n0 = k * 2;
      const int n1 = k * 2 + 1;

      const float p00 = (tile_valid0 && (s_acc[n0][0] > -1e29f)) ? exp2f(s_acc[n0][0] - m_new0) : 0.0f;
      const float p01 = (tile_valid0 && (s_acc[n0][1] > -1e29f)) ? exp2f(s_acc[n0][1] - m_new0) : 0.0f;
      const float p02 = (tile_valid1 && (s_acc[n0][2] > -1e29f)) ? exp2f(s_acc[n0][2] - m_new1) : 0.0f;
      const float p03 = (tile_valid1 && (s_acc[n0][3] > -1e29f)) ? exp2f(s_acc[n0][3] - m_new1) : 0.0f;

      const float p10 = (tile_valid0 && (s_acc[n1][0] > -1e29f)) ? exp2f(s_acc[n1][0] - m_new0) : 0.0f;
      const float p11 = (tile_valid0 && (s_acc[n1][1] > -1e29f)) ? exp2f(s_acc[n1][1] - m_new0) : 0.0f;
      const float p12 = (tile_valid1 && (s_acc[n1][2] > -1e29f)) ? exp2f(s_acc[n1][2] - m_new1) : 0.0f;
      const float p13 = (tile_valid1 && (s_acc[n1][3] > -1e29f)) ? exp2f(s_acc[n1][3] - m_new1) : 0.0f;

      tile_sum0 += (p00 + p01) + (p10 + p11);
      tile_sum1 += (p02 + p03) + (p12 + p13);

      const __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(p02, p03);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(p10, p11);
      const __nv_bfloat162 b3 = __floats2bfloat162_rn(p12, p13);
      p_frag[k][0] = *reinterpret_cast<const uint32_t*>(&b0);
      p_frag[k][1] = *reinterpret_cast<const uint32_t*>(&b1);
      p_frag[k][2] = *reinterpret_cast<const uint32_t*>(&b2);
      p_frag[k][3] = *reinterpret_cast<const uint32_t*>(&b3);
    }

    // 4-lane subgroup rowsum reduction (tid = 0..3)
    tile_sum0 += __shfl_xor_sync(0xFFFFFFFFu, tile_sum0, 1);
    tile_sum0 += __shfl_xor_sync(0xFFFFFFFFu, tile_sum0, 2);
    tile_sum1 += __shfl_xor_sync(0xFFFFFFFFu, tile_sum1, 1);
    tile_sum1 += __shfl_xor_sync(0xFFFFFFFFu, tile_sum1, 2);

    l0 += tile_sum0;
    l1 += tile_sum1;
    m0 = m_new0;
    m1 = m_new1;

    // Stage 4: O[16 x 128] += P_bf16[16 x 32] @ V[32 x 128] via BF16 Tensor Core MMA
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const uint32_t a0 = p_frag[k][0];
      const uint32_t a1 = p_frag[k][1];
      const uint32_t a2 = p_frag[k][2];
      const uint32_t a3 = p_frag[k][3];

      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        uint32_t b0, b1;
        const uint32_t v_smem_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sV[k * 16 + v_ldm_row_off][j * 8]));
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
            : "=r"(b0), "=r"(b1)
            : "r"(v_smem_addr));

        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[j][0]), "+f"(o[j][1]), "+f"(o[j][2]), "+f"(o[j][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }

    // Stage 5: Commit prefetched next KV tile into SMEM (unpredicated barriers)
    __syncthreads();
    if (has_next) {
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int r = s * 8 + ld_r;
        *reinterpret_cast<uint4*>(&sK[r][ld_c]) = k_next[s];
        *reinterpret_cast<uint4*>(&sV[r][ld_c]) = v_next[s];
      }
    }
    __syncthreads();
  }

  // Fused Gated Epilogue: Out[qt, qh, d] = bf16((O / l) * sigmoid(Gate[qt, qh, d]))
  const float inv_l0 = 1.0f / fmaxf(l0, 1e-20f);
  const float inv_l1 = 1.0f / fmaxf(l1, 1e-20f);

  if (qt0 < T) {
    const size_t row_off0 = ((size_t)qt0 * 32 + (size_t)qh) * HEAD_DIM;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int col = j * 8 + tid * 2;
      const __nv_bfloat162 g_b2 =
          *reinterpret_cast<const __nv_bfloat162*>(Gate + row_off0 + col);
      const float2 gf = __bfloat1622float2(g_b2);
      const __nv_bfloat162 ob = __floats2bfloat162_rn(
          (o[j][0] * inv_l0) / (1.0f + __expf(-gf.x)),
          (o[j][1] * inv_l0) / (1.0f + __expf(-gf.y)));
      *reinterpret_cast<__nv_bfloat162*>(Out + row_off0 + col) = ob;
    }
  }

  if (qt1 < T) {
    const size_t row_off1 = ((size_t)qt1 * 32 + (size_t)qh) * HEAD_DIM;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int col = j * 8 + tid * 2;
      const __nv_bfloat162 g_b2 =
          *reinterpret_cast<const __nv_bfloat162*>(Gate + row_off1 + col);
      const float2 gf = __bfloat1622float2(g_b2);
      const __nv_bfloat162 ob = __floats2bfloat162_rn(
          (o[j][2] * inv_l1) / (1.0f + __expf(-gf.x)),
          (o[j][3] * inv_l1) / (1.0f + __expf(-gf.y)));
      *reinterpret_cast<__nv_bfloat162*>(Out + row_off1 + col) = ob;
    }
  }
}

// ============================================================================
// Helpers for Fused DFlash-2 Draft Kernels (D_MODEL = 6656, Q_DIM = 4096)
// ============================================================================

static __device__ __forceinline__ float2 df2_exp_dequant_fp4x2_to_f2(uint8_t byte, float scale) {
  __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(
      static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1);
  float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2r));
  return make_float2(f2.x * scale, f2.y * scale);
}

static __device__ __forceinline__ float2 df2_exp_bf162_u32_to_f2(uint32_t bits) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
}

static __device__ __forceinline__ uint32_t df2_exp_f2_to_bf162_u32(float a, float b) {
  __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

static __device__ __forceinline__ size_t df2_exp_swz_offset_128x4(int r, int c, int s_pad) {
  const int tile_r = r >> 7;
  const int tile_c = c >> 2;
  const int r_in = r & 127;
  const int c_in = c & 3;
  const int sub_r = r_in & 31;
  const int grp_r = r_in >> 5;
  return ((size_t)tile_r * (size_t)(s_pad >> 2) + (size_t)tile_c) * 512 +
         (size_t)sub_r * 16 + (size_t)grp_r * 4 + (size_t)c_in;
}

static __device__ __forceinline__ void df2_exp_quant16_to_nvfp4(
    const float v[16],
    float amax,
    uint8_t* __restrict__ dst_fp4_8b,
    uint8_t* __restrict__ dst_scale_byte) {
  const float raw_scale = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
  const __nv_fp8_storage_t s_fp8 = __nv_cvt_float_to_fp8(raw_scale, __NV_SATFINITE, __NV_E4M3);
  *dst_scale_byte = static_cast<uint8_t>(s_fp8);

  const __half_raw shr = __nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3);
  const float s_real = __half2float(*reinterpret_cast<const __half*>(&shr));
  const float inv_s = (s_real > 0.0f) ? (1.0f / s_real) : 0.0f;

  uint32_t pack0 = 0u;
  uint32_t pack1 = 0u;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f2_0 = make_float2(v[i * 2] * inv_s, v[i * 2 + 1] * inv_s);
    const uint32_t p0 = static_cast<uint32_t>(
        __nv_cvt_float2_to_fp4x2(f2_0, __NV_E2M1, cudaRoundNearest)) & 0xFFu;
    pack0 |= (p0 << (i * 8));

    const float2 f2_1 = make_float2(v[8 + i * 2] * inv_s, v[8 + i * 2 + 1] * inv_s);
    const uint32_t p1 = static_cast<uint32_t>(
        __nv_cvt_float2_to_fp4x2(f2_1, __NV_E2M1, cudaRoundNearest)) & 0xFFu;
    pack1 |= (p1 << (i * 8));
  }
  *reinterpret_cast<uint2*>(dst_fp4_8b) = make_uint2(pack0, pack1);
}

// ============================================================================
// 35. Fused NVFP4 Embedding Lookup + Layer-0 Plain RMSNorm (D = 6656)
//     Writes both out_x (BF16 residual stream) and out_norm (BF16 layer-0 norm).
//     Grid: (M), Block: 416 threads (13 warps, 1 thread = 1 exact 16-elem group)
// ============================================================================
extern "C" __global__ __launch_bounds__(416, 2) void dflash2_embed_rmsnorm_bf16(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_scale_fp8,
    float w_scale_2,
    const __nv_bfloat16* __restrict__ ln_weight,
    __nv_bfloat16* __restrict__ out_x,
    __nv_bfloat16* __restrict__ out_norm,
    int M,
    float eps) {
  const int r = blockIdx.x;
  if (r >= M) return;  // CTA-uniform

  const int c = threadIdx.x;  // 0 .. 415 (416 * 16 = 6656)
  const int wid = c >> 5;     // 0 .. 12
  const int lane = c & 31;

  const int32_t tok = token_ids[r];
  const float sc =
      df2_fp8_e4m3_to_f32(W_scale_fp8[(size_t)tok * 416 + (size_t)c]) * w_scale_2;

  // 8-byte aligned load of 16 packed FP4 weights (3328B/row, 8B/thread)
  const uint2 w_u2 = *reinterpret_cast<const uint2*>(
      W_fp4 + (size_t)tok * 3328 + (size_t)c * 8);

  float xv[16];
  float ss = 0.0f;

  // Unpack low 4 bytes -> xv[0..7]
  {
    const float2 f0 = df2_exp_dequant_fp4x2_to_f2(static_cast<uint8_t>(w_u2.x & 0xFFu), sc);
    const float2 f1 = df2_exp_dequant_fp4x2_to_f2(static_cast<uint8_t>((w_u2.x >> 8) & 0xFFu), sc);
    const float2 f2 = df2_exp_dequant_fp4x2_to_f2(static_cast<uint8_t>((w_u2.x >> 16) & 0xFFu), sc);
    const float2 f3 = df2_exp_dequant_fp4x2_to_f2(static_cast<uint8_t>((w_u2.x >> 24) & 0xFFu), sc);
    xv[0] = f0.x; xv[1] = f0.y; xv[2] = f1.x; xv[3] = f1.y;
    xv[4] = f2.x; xv[5] = f2.y; xv[6] = f3.x; xv[7] = f3.y;
    ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
          f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
  }
  // Unpack high 4 bytes -> xv[8..15]
  {
    const float2 f4 = df2_exp_dequant_fp4x2_to_f2(static_cast<uint8_t>(w_u2.y & 0xFFu), sc);
    const float2 f5 = df2_exp_dequant_fp4x2_to_f2(static_cast<uint8_t>((w_u2.y >> 8) & 0xFFu), sc);
    const float2 f6 = df2_exp_dequant_fp4x2_to_f2(static_cast<uint8_t>((w_u2.y >> 16) & 0xFFu), sc);
    const float2 f7 = df2_exp_dequant_fp4x2_to_f2(static_cast<uint8_t>((w_u2.y >> 24) & 0xFFu), sc);
    xv[8] = f4.x; xv[9] = f4.y; xv[10] = f5.x; xv[11] = f5.y;
    xv[12] = f6.x; xv[13] = f6.y; xv[14] = f7.x; xv[15] = f7.y;
    ss += f4.x * f4.x + f4.y * f4.y + f5.x * f5.x + f5.y * f5.y +
          f6.x * f6.x + f6.y * f6.y + f7.x * f7.x + f7.y * f7.y;
  }

  // Vectorized 128-bit store of residual stream buf_x
  const size_t base = (size_t)r * 6656 + (size_t)c * 16;
  uint4 x_out0, x_out1;
  x_out0.x = df2_exp_f2_to_bf162_u32(xv[0], xv[1]);
  x_out0.y = df2_exp_f2_to_bf162_u32(xv[2], xv[3]);
  x_out0.z = df2_exp_f2_to_bf162_u32(xv[4], xv[5]);
  x_out0.w = df2_exp_f2_to_bf162_u32(xv[6], xv[7]);
  x_out1.x = df2_exp_f2_to_bf162_u32(xv[8], xv[9]);
  x_out1.y = df2_exp_f2_to_bf162_u32(xv[10], xv[11]);
  x_out1.z = df2_exp_f2_to_bf162_u32(xv[12], xv[13]);
  x_out1.w = df2_exp_f2_to_bf162_u32(xv[14], xv[15]);
  *reinterpret_cast<uint4*>(out_x + base) = x_out0;
  *reinterpret_cast<uint4*>(out_x + base + 8) = x_out1;

  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_w[13];
  __shared__ float s_inv;
  if (lane == 0) s_w[wid] = ss;
  __syncthreads();
  if (c == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 13; ++w) tot += s_w[w];
    s_inv = rsqrtf(tot * (1.0f / 6656.0f) + eps);
  }
  __syncthreads();
  const float inv = s_inv;

  const __nv_bfloat16* w_ptr = ln_weight + (size_t)c * 16;
  const uint4 w_v0 = *reinterpret_cast<const uint4*>(w_ptr);
  const uint4 w_v1 = *reinterpret_cast<const uint4*>(w_ptr + 8);

  const float2 w0 = df2_exp_bf162_u32_to_f2(w_v0.x);
  const float2 w1 = df2_exp_bf162_u32_to_f2(w_v0.y);
  const float2 w2 = df2_exp_bf162_u32_to_f2(w_v0.z);
  const float2 w3 = df2_exp_bf162_u32_to_f2(w_v0.w);
  const float2 w4 = df2_exp_bf162_u32_to_f2(w_v1.x);
  const float2 w5 = df2_exp_bf162_u32_to_f2(w_v1.y);
  const float2 w6 = df2_exp_bf162_u32_to_f2(w_v1.z);
  const float2 w7 = df2_exp_bf162_u32_to_f2(w_v1.w);

  uint4 n_out0, n_out1;
  n_out0.x = df2_exp_f2_to_bf162_u32(xv[0] * inv * w0.x, xv[1] * inv * w0.y);
  n_out0.y = df2_exp_f2_to_bf162_u32(xv[2] * inv * w1.x, xv[3] * inv * w1.y);
  n_out0.z = df2_exp_f2_to_bf162_u32(xv[4] * inv * w2.x, xv[5] * inv * w2.y);
  n_out0.w = df2_exp_f2_to_bf162_u32(xv[6] * inv * w3.x, xv[7] * inv * w3.y);
  n_out1.x = df2_exp_f2_to_bf162_u32(xv[8] * inv * w4.x, xv[9] * inv * w4.y);
  n_out1.y = df2_exp_f2_to_bf162_u32(xv[10] * inv * w5.x, xv[11] * inv * w5.y);
  n_out1.z = df2_exp_f2_to_bf162_u32(xv[12] * inv * w6.x, xv[13] * inv * w6.y);
  n_out1.w = df2_exp_f2_to_bf162_u32(xv[14] * inv * w7.x, xv[15] * inv * w7.y);
  *reinterpret_cast<uint4*>(out_norm + base) = n_out0;
  *reinterpret_cast<uint4*>(out_norm + base + 8) = n_out1;
}

// ============================================================================
// 36. Fused Side-0 Grouped Depthwise Conv + NVFP4 128x4 Swizzled Quant (D=6656)
//     Grid: (M_pad), Block: 416 threads (1 thread = 16 elems = 1 conv group)
// ============================================================================
extern "C" __global__ __launch_bounds__(416, 2) void dflash2_grouped_conv_quant_nvfp4_sm120(
    const __nv_bfloat16* __restrict__ in_h,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ proj_coeff,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_scale_swz,
    int M,
    int M_pad,
    int K_blk) {
  const int r = blockIdx.x;   // 0 .. M_pad - 1
  if (r >= M_pad) return;
  const int c = threadIdx.x;  // 0 .. 415 (conv group == NVFP4 scale col)

  const size_t swz_off = df2_exp_swz_offset_128x4(r, c, 416);
  uint8_t* dst_fp4 = X_fp4 + (size_t)r * 3328 + (size_t)c * 8;

  if (r >= M) {
    X_scale_swz[swz_off] = 0;
    *reinterpret_cast<uint2*>(dst_fp4) = make_uint2(0u, 0u);
    return;
  }

  const int local_t = r % K_blk;
  const size_t col_off = (size_t)c * 16;
  const size_t coeff_base = ((size_t)r * 4) * 416 + (size_t)c;  // side = 0

  const float c0 = __bfloat162float(proj_coeff[coeff_base]);
  const uint4 b0_v0 = *reinterpret_cast<const uint4*>(base_kernel + col_off);
  const uint4 b0_v1 = *reinterpret_cast<const uint4*>(base_kernel + col_off + 8);
  const uint4 x0_v0 = *reinterpret_cast<const uint4*>(in_h + (size_t)r * 6656 + col_off);
  const uint4 x0_v1 = *reinterpret_cast<const uint4*>(in_h + (size_t)r * 6656 + col_off + 8);

  float v[16];
  {
    const float2 bk0 = df2_exp_bf162_u32_to_f2(b0_v0.x);
    const float2 bk1 = df2_exp_bf162_u32_to_f2(b0_v0.y);
    const float2 bk2 = df2_exp_bf162_u32_to_f2(b0_v0.z);
    const float2 bk3 = df2_exp_bf162_u32_to_f2(b0_v0.w);
    const float2 bk4 = df2_exp_bf162_u32_to_f2(b0_v1.x);
    const float2 bk5 = df2_exp_bf162_u32_to_f2(b0_v1.y);
    const float2 bk6 = df2_exp_bf162_u32_to_f2(b0_v1.z);
    const float2 bk7 = df2_exp_bf162_u32_to_f2(b0_v1.w);

    const float2 x0 = df2_exp_bf162_u32_to_f2(x0_v0.x);
    const float2 x1 = df2_exp_bf162_u32_to_f2(x0_v0.y);
    const float2 x2 = df2_exp_bf162_u32_to_f2(x0_v0.z);
    const float2 x3 = df2_exp_bf162_u32_to_f2(x0_v0.w);
    const float2 x4 = df2_exp_bf162_u32_to_f2(x0_v1.x);
    const float2 x5 = df2_exp_bf162_u32_to_f2(x0_v1.y);
    const float2 x6 = df2_exp_bf162_u32_to_f2(x0_v1.z);
    const float2 x7 = df2_exp_bf162_u32_to_f2(x0_v1.w);

    v[0]  = (bk0.x + c0) * x0.x; v[1]  = (bk0.y + c0) * x0.y;
    v[2]  = (bk1.x + c0) * x1.x; v[3]  = (bk1.y + c0) * x1.y;
    v[4]  = (bk2.x + c0) * x2.x; v[5]  = (bk2.y + c0) * x2.y;
    v[6]  = (bk3.x + c0) * x3.x; v[7]  = (bk3.y + c0) * x3.y;
    v[8]  = (bk4.x + c0) * x4.x; v[9]  = (bk4.y + c0) * x4.y;
    v[10] = (bk5.x + c0) * x5.x; v[11] = (bk5.y + c0) * x5.y;
    v[12] = (bk6.x + c0) * x6.x; v[13] = (bk6.y + c0) * x6.y;
    v[14] = (bk7.x + c0) * x7.x; v[15] = (bk7.y + c0) * x7.y;
  }

  if (local_t >= 1) {
    const float c1 = __bfloat162float(proj_coeff[coeff_base + 416]);
    const uint4 b1_v0 = *reinterpret_cast<const uint4*>(base_kernel + 6656 + col_off);
    const uint4 b1_v1 = *reinterpret_cast<const uint4*>(base_kernel + 6656 + col_off + 8);
    const uint4 x1_v0 = *reinterpret_cast<const uint4*>(in_h + (size_t)(r - 1) * 6656 + col_off);
    const uint4 x1_v1 = *reinterpret_cast<const uint4*>(in_h + (size_t)(r - 1) * 6656 + col_off + 8);

    const float2 bk0 = df2_exp_bf162_u32_to_f2(b1_v0.x);
    const float2 bk1 = df2_exp_bf162_u32_to_f2(b1_v0.y);
    const float2 bk2 = df2_exp_bf162_u32_to_f2(b1_v0.z);
    const float2 bk3 = df2_exp_bf162_u32_to_f2(b1_v0.w);
    const float2 bk4 = df2_exp_bf162_u32_to_f2(b1_v1.x);
    const float2 bk5 = df2_exp_bf162_u32_to_f2(b1_v1.y);
    const float2 bk6 = df2_exp_bf162_u32_to_f2(b1_v1.z);
    const float2 bk7 = df2_exp_bf162_u32_to_f2(b1_v1.w);

    const float2 x0 = df2_exp_bf162_u32_to_f2(x1_v0.x);
    const float2 x1 = df2_exp_bf162_u32_to_f2(x1_v0.y);
    const float2 x2 = df2_exp_bf162_u32_to_f2(x1_v0.z);
    const float2 x3 = df2_exp_bf162_u32_to_f2(x1_v0.w);
    const float2 x4 = df2_exp_bf162_u32_to_f2(x1_v1.x);
    const float2 x5 = df2_exp_bf162_u32_to_f2(x1_v1.y);
    const float2 x6 = df2_exp_bf162_u32_to_f2(x1_v1.z);
    const float2 x7 = df2_exp_bf162_u32_to_f2(x1_v1.w);

    v[0]  += (bk0.x + c1) * x0.x; v[1]  += (bk0.y + c1) * x0.y;
    v[2]  += (bk1.x + c1) * x1.x; v[3]  += (bk1.y + c1) * x1.y;
    v[4]  += (bk2.x + c1) * x2.x; v[5]  += (bk2.y + c1) * x2.y;
    v[6]  += (bk3.x + c1) * x3.x; v[7]  += (bk3.y + c1) * x3.y;
    v[8]  += (bk4.x + c1) * x4.x; v[9]  += (bk4.y + c1) * x4.y;
    v[10] += (bk5.x + c1) * x5.x; v[11] += (bk5.y + c1) * x5.y;
    v[12] += (bk6.x + c1) * x6.x; v[13] += (bk6.y + c1) * x6.y;
    v[14] += (bk7.x + c1) * x7.x; v[15] += (bk7.y + c1) * x7.y;
  }

  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    amax = fmaxf(amax, fabsf(v[i]));
  }

  df2_exp_quant16_to_nvfp4(v, amax, dst_fp4, &X_scale_swz[swz_off]);
}

// ============================================================================
// 37. Fused Side-1 Grouped Depthwise Conv + Residual Add + Next Plain RMSNorm (D=6656)
//     Grid: (M), Block: 416 threads (13 warps, 1 thread = 16 elems = 1 conv group)
// ============================================================================
extern "C" __global__ __launch_bounds__(416, 2) void dflash2_grouped_conv_res_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ in_delta,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ proj_coeff,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ next_ln_w,
    __nv_bfloat16* __restrict__ out_norm,
    int M,
    int K_blk,
    float eps) {
  const int r = blockIdx.x;
  if (r >= M) return;  // CTA-uniform

  const int c = threadIdx.x;  // 0 .. 415
  const int wid = c >> 5;     // 0 .. 12
  const int lane = c & 31;

  const int local_t = r % K_blk;
  const size_t col_off = (size_t)c * 16;
  const size_t row_off = (size_t)r * 6656 + col_off;
  // side = 1: base_kernel taps 2 & 3, proj_coeff slot (r*4 + 2) & (r*4 + 3)
  const size_t coeff_base = ((size_t)r * 4 + 2) * 416 + (size_t)c;

  const float c0 = __bfloat162float(proj_coeff[coeff_base]);
  const uint4 b0_v0 = *reinterpret_cast<const uint4*>(base_kernel + 2 * 6656 + col_off);
  const uint4 b0_v1 = *reinterpret_cast<const uint4*>(base_kernel + 2 * 6656 + col_off + 8);
  const uint4 d0_v0 = *reinterpret_cast<const uint4*>(in_delta + row_off);
  const uint4 d0_v1 = *reinterpret_cast<const uint4*>(in_delta + row_off + 8);
  const uint4 r_v0 = *reinterpret_cast<const uint4*>(residual + row_off);
  const uint4 r_v1 = *reinterpret_cast<const uint4*>(residual + row_off + 8);

  float rv[16];
  {
    const float2 bk0 = df2_exp_bf162_u32_to_f2(b0_v0.x);
    const float2 bk1 = df2_exp_bf162_u32_to_f2(b0_v0.y);
    const float2 bk2 = df2_exp_bf162_u32_to_f2(b0_v0.z);
    const float2 bk3 = df2_exp_bf162_u32_to_f2(b0_v0.w);
    const float2 bk4 = df2_exp_bf162_u32_to_f2(b0_v1.x);
    const float2 bk5 = df2_exp_bf162_u32_to_f2(b0_v1.y);
    const float2 bk6 = df2_exp_bf162_u32_to_f2(b0_v1.z);
    const float2 bk7 = df2_exp_bf162_u32_to_f2(b0_v1.w);

    const float2 d0 = df2_exp_bf162_u32_to_f2(d0_v0.x);
    const float2 d1 = df2_exp_bf162_u32_to_f2(d0_v0.y);
    const float2 d2 = df2_exp_bf162_u32_to_f2(d0_v0.z);
    const float2 d3 = df2_exp_bf162_u32_to_f2(d0_v0.w);
    const float2 d4 = df2_exp_bf162_u32_to_f2(d0_v1.x);
    const float2 d5 = df2_exp_bf162_u32_to_f2(d0_v1.y);
    const float2 d6 = df2_exp_bf162_u32_to_f2(d0_v1.z);
    const float2 d7 = df2_exp_bf162_u32_to_f2(d0_v1.w);

    const float2 res0 = df2_exp_bf162_u32_to_f2(r_v0.x);
    const float2 res1 = df2_exp_bf162_u32_to_f2(r_v0.y);
    const float2 res2 = df2_exp_bf162_u32_to_f2(r_v0.z);
    const float2 res3 = df2_exp_bf162_u32_to_f2(r_v0.w);
    const float2 res4 = df2_exp_bf162_u32_to_f2(r_v1.x);
    const float2 res5 = df2_exp_bf162_u32_to_f2(r_v1.y);
    const float2 res6 = df2_exp_bf162_u32_to_f2(r_v1.z);
    const float2 res7 = df2_exp_bf162_u32_to_f2(r_v1.w);

    rv[0]  = res0.x + (bk0.x + c0) * d0.x; rv[1]  = res0.y + (bk0.y + c0) * d0.y;
    rv[2]  = res1.x + (bk1.x + c0) * d1.x; rv[3]  = res1.y + (bk1.y + c0) * d1.y;
    rv[4]  = res2.x + (bk2.x + c0) * d2.x; rv[5]  = res2.y + (bk2.y + c0) * d2.y;
    rv[6]  = res3.x + (bk3.x + c0) * d3.x; rv[7]  = res3.y + (bk3.y + c0) * d3.y;
    rv[8]  = res4.x + (bk4.x + c0) * d4.x; rv[9]  = res4.y + (bk4.y + c0) * d4.y;
    rv[10] = res5.x + (bk5.x + c0) * d5.x; rv[11] = res5.y + (bk5.y + c0) * d5.y;
    rv[12] = res6.x + (bk6.x + c0) * d6.x; rv[13] = res6.y + (bk6.y + c0) * d6.y;
    rv[14] = res7.x + (bk7.x + c0) * d7.x; rv[15] = res7.y + (bk7.y + c0) * d7.y;
  }

  if (local_t >= 1) {
    const float c1 = __bfloat162float(proj_coeff[coeff_base + 416]);
    const uint4 b1_v0 = *reinterpret_cast<const uint4*>(base_kernel + 3 * 6656 + col_off);
    const uint4 b1_v1 = *reinterpret_cast<const uint4*>(base_kernel + 3 * 6656 + col_off + 8);
    const uint4 d1_v0 = *reinterpret_cast<const uint4*>(in_delta + (size_t)(r - 1) * 6656 + col_off);
    const uint4 d1_v1 = *reinterpret_cast<const uint4*>(in_delta + (size_t)(r - 1) * 6656 + col_off + 8);

    const float2 bk0 = df2_exp_bf162_u32_to_f2(b1_v0.x);
    const float2 bk1 = df2_exp_bf162_u32_to_f2(b1_v0.y);
    const float2 bk2 = df2_exp_bf162_u32_to_f2(b1_v0.z);
    const float2 bk3 = df2_exp_bf162_u32_to_f2(b1_v0.w);
    const float2 bk4 = df2_exp_bf162_u32_to_f2(b1_v1.x);
    const float2 bk5 = df2_exp_bf162_u32_to_f2(b1_v1.y);
    const float2 bk6 = df2_exp_bf162_u32_to_f2(b1_v1.z);
    const float2 bk7 = df2_exp_bf162_u32_to_f2(b1_v1.w);

    const float2 d0 = df2_exp_bf162_u32_to_f2(d1_v0.x);
    const float2 d1 = df2_exp_bf162_u32_to_f2(d1_v0.y);
    const float2 d2 = df2_exp_bf162_u32_to_f2(d1_v0.z);
    const float2 d3 = df2_exp_bf162_u32_to_f2(d1_v0.w);
    const float2 d4 = df2_exp_bf162_u32_to_f2(d1_v1.x);
    const float2 d5 = df2_exp_bf162_u32_to_f2(d1_v1.y);
    const float2 d6 = df2_exp_bf162_u32_to_f2(d1_v1.z);
    const float2 d7 = df2_exp_bf162_u32_to_f2(d1_v1.w);

    rv[0]  += (bk0.x + c1) * d0.x; rv[1]  += (bk0.y + c1) * d0.y;
    rv[2]  += (bk1.x + c1) * d1.x; rv[3]  += (bk1.y + c1) * d1.y;
    rv[4]  += (bk2.x + c1) * d2.x; rv[5]  += (bk2.y + c1) * d2.y;
    rv[6]  += (bk3.x + c1) * d3.x; rv[7]  += (bk3.y + c1) * d3.y;
    rv[8]  += (bk4.x + c1) * d4.x; rv[9]  += (bk4.y + c1) * d4.y;
    rv[10] += (bk5.x + c1) * d5.x; rv[11] += (bk5.y + c1) * d5.y;
    rv[12] += (bk6.x + c1) * d6.x; rv[13] += (bk6.y + c1) * d6.y;
    rv[14] += (bk7.x + c1) * d7.x; rv[15] += (bk7.y + c1) * d7.y;
  }

  // Write updated residual buf_x (128-bit) and accumulate sum-of-squares in FP32
  uint4 r_out0, r_out1;
  r_out0.x = df2_exp_f2_to_bf162_u32(rv[0], rv[1]);
  r_out0.y = df2_exp_f2_to_bf162_u32(rv[2], rv[3]);
  r_out0.z = df2_exp_f2_to_bf162_u32(rv[4], rv[5]);
  r_out0.w = df2_exp_f2_to_bf162_u32(rv[6], rv[7]);
  r_out1.x = df2_exp_f2_to_bf162_u32(rv[8], rv[9]);
  r_out1.y = df2_exp_f2_to_bf162_u32(rv[10], rv[11]);
  r_out1.z = df2_exp_f2_to_bf162_u32(rv[12], rv[13]);
  r_out1.w = df2_exp_f2_to_bf162_u32(rv[14], rv[15]);
  *reinterpret_cast<uint4*>(residual + row_off) = r_out0;
  *reinterpret_cast<uint4*>(residual + row_off + 8) = r_out1;

  float ss = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    ss += rv[i] * rv[i];
  }

  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_w[13];
  __shared__ float s_inv;
  if (lane == 0) s_w[wid] = ss;
  __syncthreads();
  if (c == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 13; ++w) tot += s_w[w];
    s_inv = rsqrtf(tot * (1.0f / 6656.0f) + eps);
  }
  __syncthreads();
  const float inv = s_inv;

  const uint4 nw_v0 = *reinterpret_cast<const uint4*>(next_ln_w + col_off);
  const uint4 nw_v1 = *reinterpret_cast<const uint4*>(next_ln_w + col_off + 8);
  const float2 w0 = df2_exp_bf162_u32_to_f2(nw_v0.x);
  const float2 w1 = df2_exp_bf162_u32_to_f2(nw_v0.y);
  const float2 w2 = df2_exp_bf162_u32_to_f2(nw_v0.z);
  const float2 w3 = df2_exp_bf162_u32_to_f2(nw_v0.w);
  const float2 w4 = df2_exp_bf162_u32_to_f2(nw_v1.x);
  const float2 w5 = df2_exp_bf162_u32_to_f2(nw_v1.y);
  const float2 w6 = df2_exp_bf162_u32_to_f2(nw_v1.z);
  const float2 w7 = df2_exp_bf162_u32_to_f2(nw_v1.w);

  uint4 n_out0, n_out1;
  n_out0.x = df2_exp_f2_to_bf162_u32(rv[0] * inv * w0.x, rv[1] * inv * w0.y);
  n_out0.y = df2_exp_f2_to_bf162_u32(rv[2] * inv * w1.x, rv[3] * inv * w1.y);
  n_out0.z = df2_exp_f2_to_bf162_u32(rv[4] * inv * w2.x, rv[5] * inv * w2.y);
  n_out0.w = df2_exp_f2_to_bf162_u32(rv[6] * inv * w3.x, rv[7] * inv * w3.y);
  n_out1.x = df2_exp_f2_to_bf162_u32(rv[8] * inv * w4.x, rv[9] * inv * w4.y);
  n_out1.y = df2_exp_f2_to_bf162_u32(rv[10] * inv * w5.x, rv[11] * inv * w5.y);
  n_out1.z = df2_exp_f2_to_bf162_u32(rv[12] * inv * w6.x, rv[13] * inv * w6.y);
  n_out1.w = df2_exp_f2_to_bf162_u32(rv[14] * inv * w7.x, rv[15] * inv * w7.y);
  *reinterpret_cast<uint4*>(out_norm + row_off) = n_out0;
  *reinterpret_cast<uint4*>(out_norm + row_off + 8) = n_out1;
}

// ============================================================================
// 38. Fused Final Layer-4 Side-1 Conv + Residual Add + Final d_norm RMSNorm +
//     Dual Output (BF16 out_norm for sel_proj + NVFP4 X_fp4/X_scale_swz for lm_head)
//     Grid: (M_pad), Block: 416 threads (13 warps)
// ============================================================================
extern "C" __global__ __launch_bounds__(416, 2) void dflash2_grouped_conv_res_rmsnorm_quant_nvfp4_sm120(
    const __nv_bfloat16* __restrict__ in_delta,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ proj_coeff,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16* __restrict__ out_norm,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_scale_swz,
    int M,
    int M_pad,
    int K_blk,
    float eps) {
  const int r = blockIdx.x;
  if (r >= M_pad) return;  // CTA-uniform

  const int c = threadIdx.x;  // 0 .. 415
  const int wid = c >> 5;     // 0 .. 12
  const int lane = c & 31;

  const size_t swz_off = df2_exp_swz_offset_128x4(r, c, 416);
  uint8_t* dst_fp4 = X_fp4 + (size_t)r * 3328 + (size_t)c * 8;

  if (r >= M) {  // CTA-uniform: zero-pad before any __syncthreads()!
    X_scale_swz[swz_off] = 0;
    *reinterpret_cast<uint2*>(dst_fp4) = make_uint2(0u, 0u);
    return;
  }

  const int local_t = r % K_blk;
  const size_t col_off = (size_t)c * 16;
  const size_t row_off = (size_t)r * 6656 + col_off;
  const size_t coeff_base = ((size_t)r * 4 + 2) * 416 + (size_t)c;

  const float c0 = __bfloat162float(proj_coeff[coeff_base]);
  const uint4 b0_v0 = *reinterpret_cast<const uint4*>(base_kernel + 2 * 6656 + col_off);
  const uint4 b0_v1 = *reinterpret_cast<const uint4*>(base_kernel + 2 * 6656 + col_off + 8);
  const uint4 d0_v0 = *reinterpret_cast<const uint4*>(in_delta + row_off);
  const uint4 d0_v1 = *reinterpret_cast<const uint4*>(in_delta + row_off + 8);
  const uint4 r_v0 = *reinterpret_cast<const uint4*>(residual + row_off);
  const uint4 r_v1 = *reinterpret_cast<const uint4*>(residual + row_off + 8);

  float rv[16];
  {
    const float2 bk0 = df2_exp_bf162_u32_to_f2(b0_v0.x);
    const float2 bk1 = df2_exp_bf162_u32_to_f2(b0_v0.y);
    const float2 bk2 = df2_exp_bf162_u32_to_f2(b0_v0.z);
    const float2 bk3 = df2_exp_bf162_u32_to_f2(b0_v0.w);
    const float2 bk4 = df2_exp_bf162_u32_to_f2(b0_v1.x);
    const float2 bk5 = df2_exp_bf162_u32_to_f2(b0_v1.y);
    const float2 bk6 = df2_exp_bf162_u32_to_f2(b0_v1.z);
    const float2 bk7 = df2_exp_bf162_u32_to_f2(b0_v1.w);

    const float2 d0 = df2_exp_bf162_u32_to_f2(d0_v0.x);
    const float2 d1 = df2_exp_bf162_u32_to_f2(d0_v0.y);
    const float2 d2 = df2_exp_bf162_u32_to_f2(d0_v0.z);
    const float2 d3 = df2_exp_bf162_u32_to_f2(d0_v0.w);
    const float2 d4 = df2_exp_bf162_u32_to_f2(d0_v1.x);
    const float2 d5 = df2_exp_bf162_u32_to_f2(d0_v1.y);
    const float2 d6 = df2_exp_bf162_u32_to_f2(d0_v1.z);
    const float2 d7 = df2_exp_bf162_u32_to_f2(d0_v1.w);

    const float2 res0 = df2_exp_bf162_u32_to_f2(r_v0.x);
    const float2 res1 = df2_exp_bf162_u32_to_f2(r_v0.y);
    const float2 res2 = df2_exp_bf162_u32_to_f2(r_v0.z);
    const float2 res3 = df2_exp_bf162_u32_to_f2(r_v0.w);
    const float2 res4 = df2_exp_bf162_u32_to_f2(r_v1.x);
    const float2 res5 = df2_exp_bf162_u32_to_f2(r_v1.y);
    const float2 res6 = df2_exp_bf162_u32_to_f2(r_v1.z);
    const float2 res7 = df2_exp_bf162_u32_to_f2(r_v1.w);

    rv[0]  = res0.x + (bk0.x + c0) * d0.x; rv[1]  = res0.y + (bk0.y + c0) * d0.y;
    rv[2]  = res1.x + (bk1.x + c0) * d1.x; rv[3]  = res1.y + (bk1.y + c0) * d1.y;
    rv[4]  = res2.x + (bk2.x + c0) * d2.x; rv[5]  = res2.y + (bk2.y + c0) * d2.y;
    rv[6]  = res3.x + (bk3.x + c0) * d3.x; rv[7]  = res3.y + (bk3.y + c0) * d3.y;
    rv[8]  = res4.x + (bk4.x + c0) * d4.x; rv[9]  = res4.y + (bk4.y + c0) * d4.y;
    rv[10] = res5.x + (bk5.x + c0) * d5.x; rv[11] = res5.y + (bk5.y + c0) * d5.y;
    rv[12] = res6.x + (bk6.x + c0) * d6.x; rv[13] = res6.y + (bk6.y + c0) * d6.y;
    rv[14] = res7.x + (bk7.x + c0) * d7.x; rv[15] = res7.y + (bk7.y + c0) * d7.y;
  }

  if (local_t >= 1) {
    const float c1 = __bfloat162float(proj_coeff[coeff_base + 416]);
    const uint4 b1_v0 = *reinterpret_cast<const uint4*>(base_kernel + 3 * 6656 + col_off);
    const uint4 b1_v1 = *reinterpret_cast<const uint4*>(base_kernel + 3 * 6656 + col_off + 8);
    const uint4 d1_v0 = *reinterpret_cast<const uint4*>(in_delta + (size_t)(r - 1) * 6656 + col_off);
    const uint4 d1_v1 = *reinterpret_cast<const uint4*>(in_delta + (size_t)(r - 1) * 6656 + col_off + 8);

    const float2 bk0 = df2_exp_bf162_u32_to_f2(b1_v0.x);
    const float2 bk1 = df2_exp_bf162_u32_to_f2(b1_v0.y);
    const float2 bk2 = df2_exp_bf162_u32_to_f2(b1_v0.z);
    const float2 bk3 = df2_exp_bf162_u32_to_f2(b1_v0.w);
    const float2 bk4 = df2_exp_bf162_u32_to_f2(b1_v1.x);
    const float2 bk5 = df2_exp_bf162_u32_to_f2(b1_v1.y);
    const float2 bk6 = df2_exp_bf162_u32_to_f2(b1_v1.z);
    const float2 bk7 = df2_exp_bf162_u32_to_f2(b1_v1.w);

    const float2 d0 = df2_exp_bf162_u32_to_f2(d1_v0.x);
    const float2 d1 = df2_exp_bf162_u32_to_f2(d1_v0.y);
    const float2 d2 = df2_exp_bf162_u32_to_f2(d1_v0.z);
    const float2 d3 = df2_exp_bf162_u32_to_f2(d1_v0.w);
    const float2 d4 = df2_exp_bf162_u32_to_f2(d1_v1.x);
    const float2 d5 = df2_exp_bf162_u32_to_f2(d1_v1.y);
    const float2 d6 = df2_exp_bf162_u32_to_f2(d1_v1.z);
    const float2 d7 = df2_exp_bf162_u32_to_f2(d1_v1.w);

    rv[0]  += (bk0.x + c1) * d0.x; rv[1]  += (bk0.y + c1) * d0.y;
    rv[2]  += (bk1.x + c1) * d1.x; rv[3]  += (bk1.y + c1) * d1.y;
    rv[4]  += (bk2.x + c1) * d2.x; rv[5]  += (bk2.y + c1) * d2.y;
    rv[6]  += (bk3.x + c1) * d3.x; rv[7]  += (bk3.y + c1) * d3.y;
    rv[8]  += (bk4.x + c1) * d4.x; rv[9]  += (bk4.y + c1) * d4.y;
    rv[10] += (bk5.x + c1) * d5.x; rv[11] += (bk5.y + c1) * d5.y;
    rv[12] += (bk6.x + c1) * d6.x; rv[13] += (bk6.y + c1) * d6.y;
    rv[14] += (bk7.x + c1) * d7.x; rv[15] += (bk7.y + c1) * d7.y;
  }

  // Write updated residual buf_x
  uint4 r_out0, r_out1;
  r_out0.x = df2_exp_f2_to_bf162_u32(rv[0], rv[1]);
  r_out0.y = df2_exp_f2_to_bf162_u32(rv[2], rv[3]);
  r_out0.z = df2_exp_f2_to_bf162_u32(rv[4], rv[5]);
  r_out0.w = df2_exp_f2_to_bf162_u32(rv[6], rv[7]);
  r_out1.x = df2_exp_f2_to_bf162_u32(rv[8], rv[9]);
  r_out1.y = df2_exp_f2_to_bf162_u32(rv[10], rv[11]);
  r_out1.z = df2_exp_f2_to_bf162_u32(rv[12], rv[13]);
  r_out1.w = df2_exp_f2_to_bf162_u32(rv[14], rv[15]);
  *reinterpret_cast<uint4*>(residual + row_off) = r_out0;
  *reinterpret_cast<uint4*>(residual + row_off + 8) = r_out1;

  float ss = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    ss += rv[i] * rv[i];
  }

  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
  }
  __shared__ float s_w[13];
  __shared__ float s_inv;
  if (lane == 0) s_w[wid] = ss;
  __syncthreads();
  if (c == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 13; ++w) tot += s_w[w];
    s_inv = rsqrtf(tot * (1.0f / 6656.0f) + eps);
  }
  __syncthreads();
  const float inv = s_inv;

  const uint4 nw_v0 = *reinterpret_cast<const uint4*>(d_norm_w + col_off);
  const uint4 nw_v1 = *reinterpret_cast<const uint4*>(d_norm_w + col_off + 8);
  const float2 w0 = df2_exp_bf162_u32_to_f2(nw_v0.x);
  const float2 w1 = df2_exp_bf162_u32_to_f2(nw_v0.y);
  const float2 w2 = df2_exp_bf162_u32_to_f2(nw_v0.z);
  const float2 w3 = df2_exp_bf162_u32_to_f2(nw_v0.w);
  const float2 w4 = df2_exp_bf162_u32_to_f2(nw_v1.x);
  const float2 w5 = df2_exp_bf162_u32_to_f2(nw_v1.y);
  const float2 w6 = df2_exp_bf162_u32_to_f2(nw_v1.z);
  const float2 w7 = df2_exp_bf162_u32_to_f2(nw_v1.w);

  // Overwrite rv[0..15] in-place with normalized values to minimize register pressure
  rv[0]  *= inv * w0.x; rv[1]  *= inv * w0.y;
  rv[2]  *= inv * w1.x; rv[3]  *= inv * w1.y;
  rv[4]  *= inv * w2.x; rv[5]  *= inv * w2.y;
  rv[6]  *= inv * w3.x; rv[7]  *= inv * w3.y;
  rv[8]  *= inv * w4.x; rv[9]  *= inv * w4.y;
  rv[10] *= inv * w5.x; rv[11] *= inv * w5.y;
  rv[12] *= inv * w6.x; rv[13] *= inv * w6.y;
  rv[14] *= inv * w7.x; rv[15] *= inv * w7.y;

  // Dual output 1: BF16 out_norm (for sel_proj)
  uint4 n_out0, n_out1;
  n_out0.x = df2_exp_f2_to_bf162_u32(rv[0], rv[1]);
  n_out0.y = df2_exp_f2_to_bf162_u32(rv[2], rv[3]);
  n_out0.z = df2_exp_f2_to_bf162_u32(rv[4], rv[5]);
  n_out0.w = df2_exp_f2_to_bf162_u32(rv[6], rv[7]);
  n_out1.x = df2_exp_f2_to_bf162_u32(rv[8], rv[9]);
  n_out1.y = df2_exp_f2_to_bf162_u32(rv[10], rv[11]);
  n_out1.z = df2_exp_f2_to_bf162_u32(rv[12], rv[13]);
  n_out1.w = df2_exp_f2_to_bf162_u32(rv[14], rv[15]);
  *reinterpret_cast<uint4*>(out_norm + row_off) = n_out0;
  *reinterpret_cast<uint4*>(out_norm + row_off + 8) = n_out1;

  // Dual output 2: NVFP4 X_fp4 + 128x4 swizzled X_scale_swz (for lm_head)
  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    amax = fmaxf(amax, fabsf(rv[i]));
  }
  df2_exp_quant16_to_nvfp4(rv, amax, dst_fp4, &X_scale_swz[swz_off]);
}

// ============================================================================
// 39. Fused Batched Draft Non-Causal GQA Attention + Direct NVFP4 Swizzled Quant
//     Warp 0 computes 4-lane (16-elem) subgroup amax via 2 shfl_xor instructions
//     and writes directly to X_fp4[M_pad, 2048] + X_scale_swz (128x4, S_cols=256).
//     Grid: (32, M_pad), Block: 256 threads (8 warps cooperatively split KV)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void dflash2_noncausal_gqa_attn_quant_nvfp4_sm120(
    const __nv_bfloat16* __restrict__ Q_blk,
    const __nv_bfloat16* __restrict__ K_blk,
    const __nv_bfloat16* __restrict__ V_blk,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_scale_swz,
    const int32_t* __restrict__ d_ctx_len_per_req,
    int B,
    int blk_len,
    int M_pad,
    int max_cache_len,
    int sliding_window) {
  const int qh = blockIdx.x;          // 0..31
  const int t = blockIdx.y;           // 0 .. M_pad - 1
  const int w = threadIdx.x >> 5;     // 0..7
  const int lane = threadIdx.x & 31;  // 0..31
  const int M = B * blk_len;
  if (t >= M_pad) return;  // CTA-uniform

  const int scale_c = (qh << 3) + (lane >> 2);  // 0..255 (Q_DIM/16 = 256)
  const size_t swz_off = df2_exp_swz_offset_128x4(t, scale_c, 256);
  uint16_t* dst_fp4_u16 = reinterpret_cast<uint16_t*>(
      X_fp4 + (size_t)t * 2048 + (size_t)qh * 64 + (size_t)lane * 2);

  if (t >= M) {  // CTA-uniform: zero-pad before any __syncthreads()!
    if (w == 0) {
      if ((lane & 3) == 0) X_scale_swz[swz_off] = 0;
      *dst_fp4_u16 = 0u;
    }
    return;
  }

  const int b = t / blk_len;
  const int ctx_len = d_ctx_len_per_req[b];
  const int kvh = qh >> 2;  // 0..7
  const int d0 = lane << 2;

  const uint2 q_u2 = *reinterpret_cast<const uint2*>(Q_blk + ((size_t)t * 32 + qh) * 128 + d0);
  const float2 qf0 = df2_exp_bf162_u32_to_f2(q_u2.x);
  const float2 qf1 = df2_exp_bf162_u32_to_f2(q_u2.y);
  const float q_scale = 0.08838834764831845f * 1.4426950408889634f;
  const float q0 = qf0.x * q_scale, q1 = qf0.y * q_scale;
  const float q2 = qf1.x * q_scale, q3 = qf1.y * q_scale;

  const int ctx_start = (ctx_len > sliding_window) ? (ctx_len - sliding_window) : 0;
  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  const size_t head_base = ((size_t)b * 8 + kvh) * (size_t)max_cache_len * 128 + d0;
  const __nv_bfloat16* k_head_base = K_cache + head_base;
  const __nv_bfloat16* v_head_base = V_cache + head_base;

  for (int pos = ctx_start + w; pos < ctx_len; pos += 8) {
    const int slot = pos & (max_cache_len - 1);
    const size_t kv_off = (size_t)slot * 128;
    const uint2 k_u2 = *reinterpret_cast<const uint2*>(k_head_base + kv_off);
    const uint2 v_u2 = *reinterpret_cast<const uint2*>(v_head_base + kv_off);
    const float2 kf0 = df2_exp_bf162_u32_to_f2(k_u2.x);
    const float2 kf1 = df2_exp_bf162_u32_to_f2(k_u2.y);
    const float2 vf0 = df2_exp_bf162_u32_to_f2(v_u2.x);
    const float2 vf1 = df2_exp_bf162_u32_to_f2(v_u2.y);

    float p = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);

    const float new_max = fmaxf(m_max, p);
    const float alpha = exp2f(m_max - new_max);
    const float beta = exp2f(p - new_max);
    o0 = o0 * alpha + beta * vf0.x;
    o1 = o1 * alpha + beta * vf0.y;
    o2 = o2 * alpha + beta * vf1.x;
    o3 = o3 * alpha + beta * vf1.y;
    l_sum = l_sum * alpha + beta;
    m_max = new_max;
  }

  const int blk_start = b * blk_len;
  for (int k = w; k < blk_len; k += 8) {
    const size_t blk_off = ((size_t)(blk_start + k) * 8 + kvh) * 128 + d0;
    const uint2 k_u2 = *reinterpret_cast<const uint2*>(K_blk + blk_off);
    const uint2 v_u2 = *reinterpret_cast<const uint2*>(V_blk + blk_off);
    const float2 kf0 = df2_exp_bf162_u32_to_f2(k_u2.x);
    const float2 kf1 = df2_exp_bf162_u32_to_f2(k_u2.y);
    const float2 vf0 = df2_exp_bf162_u32_to_f2(v_u2.x);
    const float2 vf1 = df2_exp_bf162_u32_to_f2(v_u2.y);

    float p = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);

    const float new_max = fmaxf(m_max, p);
    const float alpha = exp2f(m_max - new_max);
    const float beta = exp2f(p - new_max);
    o0 = o0 * alpha + beta * vf0.x;
    o1 = o1 * alpha + beta * vf0.y;
    o2 = o2 * alpha + beta * vf1.x;
    o3 = o3 * alpha + beta * vf1.y;
    l_sum = l_sum * alpha + beta;
    m_max = new_max;
  }

  __shared__ float sm_m[8];
  __shared__ float sm_l[8];
  __shared__ float4 sm_o[8 * 32];
  if (lane == 0) {
    sm_m[w] = m_max;
    sm_l[w] = l_sum;
  }
  sm_o[w * 32 + lane] = make_float4(o0, o1, o2, o3);
  __syncthreads();
  if (w != 0) return;

  float g_max = -1e30f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (sm_l[i] > 0.0f) g_max = fmaxf(g_max, sm_m[i]);
  }
  float g_l = 0.0f;
  float go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float li = sm_l[i];
    if (li > 0.0f) {
      const float scale = exp2f(sm_m[i] - g_max);
      const float4 oi = sm_o[i * 32 + lane];
      g_l += li * scale;
      go0 += oi.x * scale;
      go1 += oi.y * scale;
      go2 += oi.z * scale;
      go3 += oi.w * scale;
    }
  }

  const float inv_l = 1.0f / fmaxf(g_l, 1e-20f);
  const float y0 = go0 * inv_l;
  const float y1 = go1 * inv_l;
  const float y2 = go2 * inv_l;
  const float y3 = go3 * inv_l;

  // 4-lane subgroup reduction (4 lanes x 4 elems = 16 elems = 1 NVFP4 scale block)
  float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

  const float raw_scale = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
  const __nv_fp8_storage_t s_fp8 = __nv_cvt_float_to_fp8(raw_scale, __NV_SATFINITE, __NV_E4M3);
  if ((lane & 3) == 0) {
    X_scale_swz[swz_off] = static_cast<uint8_t>(s_fp8);
  }

  const __half_raw shr = __nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3);
  const float s_real = __half2float(*reinterpret_cast<const __half*>(&shr));
  const float inv_s = (s_real > 0.0f) ? (1.0f / s_real) : 0.0f;

  const uint32_t p0 = static_cast<uint32_t>(
      __nv_cvt_float2_to_fp4x2(make_float2(y0 * inv_s, y1 * inv_s), __NV_E2M1, cudaRoundNearest)) & 0xFFu;
  const uint32_t p1 = static_cast<uint32_t>(
      __nv_cvt_float2_to_fp4x2(make_float2(y2 * inv_s, y3 * inv_s), __NV_E2M1, cudaRoundNearest)) & 0xFFu;
  *dst_fp4_u16 = static_cast<uint16_t>(p0 | (p1 << 8));
}

// ============================================================================
// GPU-Side Non-Greedy Speculative Sampling / Verification Kernel (BF16 Logits)
// Exact Leviathan-Chen acceptance & residual sampling over temperature, min_p,
// and top_p (14-iter L2-cached binary search); sets out_fallback=1 if top_k>0.
// Grid: (num_rows, 1, 1), Block: (256, 1, 1) (8 warps per block).
// Zero spills, zero divergent __syncthreads(), zero SMEM WAR hazards.
// ============================================================================
extern "C" __global__ void dflash2_sample_verify_row_bf16(
    const __nv_bfloat16* __restrict__ logits,
    const int* __restrict__ draft_ids,
    const float* __restrict__ u_accept,
    const float* __restrict__ u_sample,
    const float* __restrict__ inv_temp,
    const float* __restrict__ min_p_arr,
    const float* __restrict__ top_p_arr,
    const int* __restrict__ top_k_arr,
    int* __restrict__ out_accepted,
    int* __restrict__ out_token,
    int* __restrict__ out_fallback,
    int vocab_size) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  // CTA-uniform check: CPU handles top_k > 0 (and invalid vocab_size).
  const int top_k = top_k_arr[row];
  if (top_k > 0 || vocab_size <= 0) {
    if (tid == 0) {
      out_accepted[row] = 0;
      out_token[row] = 0;
      out_fallback[row] = 1;
    }
    return;
  }

  const float inv_t = inv_temp[row];
  const float min_p = min_p_arr[row];
  const float top_p = top_p_arr[row];
  const int draft_id = draft_ids[row];
  const float u_acc = u_accept[row];
  const float u_smp = u_sample[row];
  const __nv_bfloat16* row_logits = logits + (size_t)row * (size_t)vocab_size;

  // Distinct static SMEM arrays per phase (1252 bytes total, zero WAR hazards).
  __shared__ float s_p1_max[8];
  __shared__ float s_p1_sum[8];
  __shared__ float s_row_max;
  __shared__ float s_row_sum;

  __shared__ float s_bs_sum[8];
  __shared__ float s_bs_total;

  __shared__ float s_filt_sum[8];
  __shared__ float s_norm_sum;
  __shared__ float s_target_mass;
  __shared__ int s_early_done;

  __shared__ float s_warp_mass[8];
  __shared__ int s_warp_last[8];
  __shared__ float s_chunk_mass;
  __shared__ int s_last_valid_tok;
  __shared__ float s_chunk_w[256];

  // --------------------------------------------------------------------------
  // Pass 1: Online safe-softmax for exact (row_max, row_sum)
  // --------------------------------------------------------------------------
  float t_max = -1e30f;
  float t_sum = 0.0f;
  for (int i = tid; i < vocab_size; i += 256) {
    const float x = __bfloat162float(row_logits[i]) * inv_t;
    if (t_sum <= 0.0f) {
      t_max = x;
      t_sum = 1.0f;
    } else if (x > t_max) {
      t_sum = t_sum * __expf(t_max - x) + 1.0f;
      t_max = x;
    } else {
      t_sum += __expf(x - t_max);
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float om = __shfl_down_sync(0xFFFFFFFFu, t_max, off);
    const float os = __shfl_down_sync(0xFFFFFFFFu, t_sum, off);
    if (os > 0.0f) {
      if (t_sum <= 0.0f) {
        t_max = om;
        t_sum = os;
      } else if (om > t_max) {
        t_sum = t_sum * __expf(t_max - om) + os;
        t_max = om;
      } else {
        t_sum += os * __expf(om - t_max);
      }
    }
  }

  if (lane == 0) {
    s_p1_max[wid] = t_max;
    s_p1_sum[wid] = t_sum;
  }
  __syncthreads();

  if (tid == 0) {
    float g_max = -1e30f;
    float g_sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float wm = s_p1_max[w];
      const float ws = s_p1_sum[w];
      if (ws > 0.0f) {
        if (g_sum <= 0.0f) {
          g_max = wm;
          g_sum = ws;
        } else if (wm > g_max) {
          g_sum = g_sum * __expf(g_max - wm) + ws;
          g_max = wm;
        } else {
          g_sum += ws * __expf(wm - g_max);
        }
      }
    }
    s_row_max = g_max;
    s_row_sum = g_sum;
  }
  __syncthreads();

  const float row_max = s_row_max;
  const float row_sum = s_row_sum;

  // --------------------------------------------------------------------------
  // Support Filtering: top_p (14-iter binary search) and/or min_p (exact)
  // Both conditions are CTA-uniform.
  // --------------------------------------------------------------------------
  float thresh_logit = -1e38f;
  const float min_p_w = (min_p > 0.0f) ? fminf(min_p, 1.0f) : 0.0f;

  if (top_p < 1.0f) {
    float lo = row_max - 20.0f;
    float hi = row_max;
    const float target_top_p_mass = top_p * row_sum;
    for (int iter = 0; iter < 14; ++iter) {
      const float mid = 0.5f * (lo + hi);
      float local_s = 0.0f;
      for (int i = tid; i < vocab_size; i += 256) {
        const float x = __bfloat162float(row_logits[i]) * inv_t;
        if (x >= mid) {
          local_s += __expf(x - row_max);
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        local_s += __shfl_down_sync(0xFFFFFFFFu, local_s, off);
      }
      if (lane == 0) {
        s_bs_sum[wid] = local_s;
      }
      __syncthreads();
      if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          tot += s_bs_sum[w];
        }
        s_bs_total = tot;
      }
      __syncthreads();
      if (s_bs_total >= target_top_p_mass) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    thresh_logit = lo;
  }

  float norm_sum = row_sum;
  if (top_p < 1.0f || min_p > 0.0f) {
    float local_ns = 0.0f;
    for (int i = tid; i < vocab_size; i += 256) {
      const float x = __bfloat162float(row_logits[i]) * inv_t;
      if (x >= thresh_logit) {
        const float ew = __expf(x - row_max);
        if (ew >= min_p_w) {
          local_ns += ew;
        }
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_ns += __shfl_down_sync(0xFFFFFFFFu, local_ns, off);
    }
    if (lane == 0) {
      s_filt_sum[wid] = local_ns;
    }
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        tot += s_filt_sum[w];
      }
      s_norm_sum = tot;
    }
    __syncthreads();
    norm_sum = s_norm_sum;
  }

  // --------------------------------------------------------------------------
  // Exact Leviathan-Chen Draft Acceptance Check
  // --------------------------------------------------------------------------
  if (tid == 0) {
    float exp_draft = 0.0f;
    if (draft_id >= 0 && draft_id < vocab_size) {
      const float xd = __bfloat162float(row_logits[draft_id]) * inv_t;
      if (xd >= thresh_logit) {
        const float wd = __expf(xd - row_max);
        if (wd >= min_p_w) {
          exp_draft = wd;
        }
      }
    }
    const float p_draft = (norm_sum > 0.0f) ? (exp_draft / norm_sum) : 0.0f;
    if (draft_id >= 0 && draft_id < vocab_size && u_acc < p_draft) {
      out_accepted[row] = 1;
      out_token[row] = draft_id;
      out_fallback[row] = 0;
      s_early_done = 1;
      s_target_mass = 0.0f;
    } else {
      const float resid_mass = norm_sum - exp_draft;
      if (resid_mass <= 0.0f) {
        out_accepted[row] = (draft_id >= 0 && draft_id < vocab_size) ? 1 : 0;
        out_token[row] = (draft_id >= 0 && draft_id < vocab_size) ? draft_id : 0;
        out_fallback[row] = 0;
        s_early_done = 1;
        s_target_mass = 0.0f;
      } else {
        s_early_done = 0;
        s_target_mass = u_smp * resid_mass;
      }
    }
    s_last_valid_tok = 0;
  }
  __syncthreads();

  if (s_early_done != 0) {
    return;  // CTA-uniform early exit on accepted draft!
  }
  const float target_mass = s_target_mass;

  // --------------------------------------------------------------------------
  // Pass 2: Exact Residual Sampling across full vocab S \ {draft_id}
  // --------------------------------------------------------------------------
  float cum_mass = 0.0f;
  for (int base = 0; base < vocab_size; base += 256) {
    const int idx = base + tid;
    float w = 0.0f;
    if (idx < vocab_size && idx != draft_id) {
      const float x = __bfloat162float(row_logits[idx]) * inv_t;
      if (x >= thresh_logit) {
        const float ew = __expf(x - row_max);
        if (ew >= min_p_w) {
          w = ew;
        }
      }
    }

    float warp_sum = w;
    int warp_last = (w > 0.0f) ? idx : -1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      warp_sum += __shfl_down_sync(0xFFFFFFFFu, warp_sum, off);
      const int ol = __shfl_down_sync(0xFFFFFFFFu, warp_last, off);
      if (ol > warp_last) {
        warp_last = ol;
      }
    }
    if (lane == 0) {
      s_warp_mass[wid] = warp_sum;
      s_warp_last[wid] = warp_last;
    }
    __syncthreads();

    if (tid == 0) {
      float cm = 0.0f;
      #pragma unroll
      for (int ww = 0; ww < 8; ++ww) {
        cm += s_warp_mass[ww];
        if (s_warp_last[ww] >= 0) {
          s_last_valid_tok = s_warp_last[ww];
        }
      }
      s_chunk_mass = cm;
    }
    __syncthreads();

    const float chunk_mass = s_chunk_mass;
    if (chunk_mass > 0.0f && (cum_mass + chunk_mass >= target_mass)) {
      s_chunk_w[tid] = w;
      __syncthreads();
      if (tid == 0) {
        float running = cum_mass;
        int chosen = s_last_valid_tok;
        for (int j = 0; j < 256; ++j) {
          const float wj = s_chunk_w[j];
          if (wj > 0.0f) {
            running += wj;
            if (running >= target_mass) {
              chosen = base + j;
              break;
            }
          }
        }
        out_accepted[row] = 0;
        out_token[row] = chosen;
        out_fallback[row] = 0;
      }
      return;  // CTA-uniform exit once target chunk is sampled!
    }
    cum_mass += chunk_mass;
  }

  // FP32 rounding fallback if u_sample is extremely close to 1.0f.
  if (tid == 0) {
    out_accepted[row] = 0;
    out_token[row] = s_last_valid_tok;
    out_fallback[row] = 0;
  }
}
