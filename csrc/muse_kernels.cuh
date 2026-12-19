#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ============================================================================
// Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 Assistant Kernels (sm_120a / RTX 5090)
// Compiled with nvcc -ptx -O3 -arch=sm_120a -x cu csrc/muse_kernels.cuh -o kernels/muse_sm120a.ptx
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
//     - Zero shared memory -> 0 spills, 0 barriers.
// ============================================================================
extern "C" __global__ void dflash2_quant_act_nvfp4_swizzled_sm120(
    const __nv_bfloat16* __restrict__ X_bf16,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_scale_swz,
    int M,
    int M_pad,
    int K) {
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

  float raw_scale = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
  __nv_fp8_storage_t s_fp8 = __nv_cvt_float_to_fp8(raw_scale, __NV_SATFINITE, __NV_E4M3);
  X_scale_swz[swz_off] = static_cast<uint8_t>(s_fp8);

  __half_raw shr = __nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3);
  float s_real = __half2float(*reinterpret_cast<const __half*>(&shr));
  float inv_s = (s_real > 0.0f) ? (1.0f / s_real) : 0.0f;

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
    int D_mlp) {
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

  float raw_scale = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
  __nv_fp8_storage_t s_fp8 = __nv_cvt_float_to_fp8(raw_scale, __NV_SATFINITE, __NV_E4M3);
  X_scale_swz[swz_off] = static_cast<uint8_t>(s_fp8);

  __half_raw shr = __nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3);
  float s_real = __half2float(*reinterpret_cast<const __half*>(&shr));
  float inv_s = (s_real > 0.0f) ? (1.0f / s_real) : 0.0f;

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
//     - Uses distinct s_w_post[13], s_w_next[13] SMEM arrays -> 0 SMEM WAR hazards.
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
    float next_w_offset) {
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

  float raw_scale = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
  __nv_fp8_storage_t s_fp8 = __nv_cvt_float_to_fp8(raw_scale, __NV_SATFINITE, __NV_E4M3);
  X_scale_swz[swz_off] = static_cast<uint8_t>(s_fp8);

  __half_raw shr = __nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3);
  float s_real = __half2float(*reinterpret_cast<const __half*>(&shr));
  float inv_s = (s_real > 0.0f) ? (1.0f / s_real) : 0.0f;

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
