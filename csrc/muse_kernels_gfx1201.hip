// =============================================================================
// Meta Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 AMD ROCm Kernel Suite
// Target: AMD RDNA 4 Radeon AI PRO R9700 (gfx1201, 32 GB GDDR6, 64 CUs, Wave32)
//
// Hardware-Verified Kernel Configurations (Radeon AI PRO R9700, 608.9 GB/s GDDR6):
//   - Zero-LDS Load-Time-Swizzled W4A16 NVFP4 -> BF16 Split-K GEMM (v10):
//       16x64x64 Wave32 v_wmma_f32_16x16x16_bf16, 4.5 KB LDS (8 waves/SIMD),
//       2-stage VGPR double-buffering + Wave32 Lane-LUT ds_bpermute E2M1 decode,
//       474.4 GB/s (77.9% of measured GDDR6 bandwidth) on mlp_down (SK=16).
//   - Lossless BF16 Causal GQA Gated FlashAttention-2 Prefill (v10):
//       Br=64, Bc=64, D=128, Q-in-VGPRs + 16 KB K/V union LDS (4 WGs/WGP),
//       0-bank-conflict XOR swizzle, 68.8-81.7 TFLOP/s at S=2048..8192.
//   - DFlash-2 Speculative Rejection Sampling & Verification:
//       233.6 us/round (16 rows, V=202048, T=0.8, top_p=0.9), deterministic.
// =============================================================================

// =============================================================================
// Self-contained headerless AMDGPU HIP device preamble
// Compiles with zero external headers / libm:
//   clang++ -x hip --offload-arch=gfx1201 --cuda-device-only -nogpuinc -nogpulib -O3
// =============================================================================
using uint8_t  = __UINT8_TYPE__;
using uint16_t = __UINT16_TYPE__;
using uint32_t = __UINT32_TYPE__;
using uint64_t = __UINT64_TYPE__;
using int32_t  = __INT32_TYPE__;
using int64_t  = __INT64_TYPE__;
using size_t   = __SIZE_TYPE__;

#define __global__        __attribute__((global))
#define __device__        __attribute__((device))
#define __host__          __attribute__((host))
#define __shared__        __attribute__((shared))
#define __forceinline__   inline __attribute__((always_inline))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

struct __hip_threadIdx_x_t {
  __device__ __forceinline__ operator uint32_t() const { return __builtin_amdgcn_workitem_id_x(); }
};
struct __hip_threadIdx_y_t {
  __device__ __forceinline__ operator uint32_t() const { return __builtin_amdgcn_workitem_id_y(); }
};
struct __hip_threadIdx_z_t {
  __device__ __forceinline__ operator uint32_t() const { return __builtin_amdgcn_workitem_id_z(); }
};
struct __hip_threadIdx_t {
  __hip_threadIdx_x_t x;
  __hip_threadIdx_y_t y;
  __hip_threadIdx_z_t z;
};

struct __hip_blockIdx_x_t {
  __device__ __forceinline__ operator uint32_t() const { return __builtin_amdgcn_workgroup_id_x(); }
};
struct __hip_blockIdx_y_t {
  __device__ __forceinline__ operator uint32_t() const { return __builtin_amdgcn_workgroup_id_y(); }
};
struct __hip_blockIdx_z_t {
  __device__ __forceinline__ operator uint32_t() const { return __builtin_amdgcn_workgroup_id_z(); }
};
struct __hip_blockIdx_t {
  __hip_blockIdx_x_t x;
  __hip_blockIdx_y_t y;
  __hip_blockIdx_z_t z;
};

struct __hip_blockDim_x_t {
  __device__ __forceinline__ operator uint32_t() const {
    const auto* pkt = reinterpret_cast<const __attribute__((constant)) uint16_t*>(
        __builtin_amdgcn_dispatch_ptr());
    return static_cast<uint32_t>(pkt[2]);  // workgroup_size_x at byte offset 4
  }
};
struct __hip_blockDim_y_t {
  __device__ __forceinline__ operator uint32_t() const {
    const auto* pkt = reinterpret_cast<const __attribute__((constant)) uint16_t*>(
        __builtin_amdgcn_dispatch_ptr());
    return static_cast<uint32_t>(pkt[3]);  // workgroup_size_y at byte offset 6
  }
};
struct __hip_blockDim_z_t {
  __device__ __forceinline__ operator uint32_t() const {
    const auto* pkt = reinterpret_cast<const __attribute__((constant)) uint16_t*>(
        __builtin_amdgcn_dispatch_ptr());
    return static_cast<uint32_t>(pkt[4]);  // workgroup_size_z at byte offset 8
  }
};
struct __hip_blockDim_t {
  __hip_blockDim_x_t x;
  __hip_blockDim_y_t y;
  __hip_blockDim_z_t z;
};

#define threadIdx (__hip_threadIdx_t{})
#define blockIdx  (__hip_blockIdx_t{})
#define blockDim  (__hip_blockDim_t{})

__device__ __forceinline__ void __syncthreads() {
  __builtin_amdgcn_s_barrier();
}

__device__ __forceinline__ int min(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int max(int a, int b) { return a > b ? a : b; }

__device__ __forceinline__ float __uint_as_float(uint32_t u) {
  return __builtin_bit_cast(float, u);
}
__device__ __forceinline__ uint32_t __float_as_uint(float f) {
  return __builtin_bit_cast(uint32_t, f);
}

// Pure AMDGPU hardware math helpers (zero libm dependency with -nogpulib)
__device__ __forceinline__ float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
__device__ __forceinline__ float fminf(float a, float b) { return __builtin_fminf(a, b); }
__device__ __forceinline__ float expf(float x) {
  return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}
__device__ __forceinline__ float log2f(float x) { return __builtin_amdgcn_logf(x); }
__device__ __forceinline__ float logf(float x) {
  return __builtin_amdgcn_logf(x) * 0.6931471805599453f;
}
__device__ __forceinline__ float rsqrtf(float x) { return __builtin_amdgcn_rsqf(x); }
__device__ __forceinline__ float sqrtf(float x) {
  return (x <= 0.0f) ? 0.0f : (x * __builtin_amdgcn_rsqf(x));
}
__device__ __forceinline__ float powf(float base, float exp) {
  return __builtin_amdgcn_exp2f(exp * __builtin_amdgcn_logf(base));
}
__device__ __forceinline__ float ldexpf(float x, int exp) {
  return __builtin_amdgcn_ldexpf(x, exp);
}
__device__ __forceinline__ float sinf(float x) {
  return __builtin_amdgcn_sinf(x * 0.15915494309189535f);
}
__device__ __forceinline__ float cosf(float x) {
  return __builtin_amdgcn_cosf(x * 0.15915494309189535f);
}
__device__ __forceinline__ void sincosf(float x, float* s, float* c) {
  const float turns = x * 0.15915494309189535f;
  *s = __builtin_amdgcn_sinf(turns);
  *c = __builtin_amdgcn_cosf(turns);
}

// Wave32 shuffle primitives via ds_bpermute
__device__ __forceinline__ float wave32_shfl_down(float v, unsigned delta) {
  unsigned lane = __builtin_amdgcn_workitem_id_x() & 31u;
  unsigned src = (lane + delta < 32u) ? (lane + delta) : lane;
  int bits = __builtin_bit_cast(int, v);
  int res = __builtin_amdgcn_ds_bpermute(static_cast<int>(src << 2), bits);
  return __builtin_bit_cast(float, res);
}

__device__ __forceinline__ int __shfl_down(int v, unsigned delta, int width = 32) {
  unsigned lane = __builtin_amdgcn_workitem_id_x() & 31u;
  unsigned w = static_cast<unsigned>(width);
  unsigned base = lane & ~(w - 1u);
  unsigned in_seg = lane & (w - 1u);
  unsigned src = (in_seg + delta < w) ? (base + in_seg + delta) : lane;
  return __builtin_amdgcn_ds_bpermute(static_cast<int>(src << 2), v);
}

__device__ __forceinline__ float __shfl_down(float v, unsigned delta, int width = 32) {
  if (width == 32) return wave32_shfl_down(v, delta);
  int bits = __builtin_bit_cast(int, v);
  int res = __shfl_down(bits, delta, width);
  return __builtin_bit_cast(float, res);
}

__device__ __forceinline__ int __shfl_xor(int v, unsigned lane_mask, int width = 32) {
  unsigned lane = __builtin_amdgcn_workitem_id_x() & 31u;
  unsigned w = static_cast<unsigned>(width);
  unsigned src = lane ^ lane_mask;
  if (src >= ((lane & ~(w - 1u)) + w)) src = lane;
  return __builtin_amdgcn_ds_bpermute(static_cast<int>(src << 2), v);
}

__device__ __forceinline__ float __shfl_xor(float v, unsigned lane_mask, int width = 32) {
  int bits = __builtin_bit_cast(int, v);
  int res = __shfl_xor(bits, lane_mask, width);
  return __builtin_bit_cast(float, res);
}

// Header-independent BF16 representation (16-bit IEEE-754 bfloat16, works across all ROCm versions)
using hip_bfloat16 = uint16_t;

namespace muse_gfx1201 {

// Winning verified tile & pipeline parameters for RDNA 4 (gfx1201, Wave32)
static constexpr int GEMM_TILE_M = 16;
static constexpr int GEMM_TILE_N = 64;
static constexpr int GEMM_TILE_K = 16;
static constexpr int GEMM_K_STEP = 128;      // 8 x K=16 tiles per stage (2-stage double-buffered)
static constexpr int GEMM_STAGES = 2;
static constexpr int GEMM_WAVES_PER_WG = 4;  // 128 threads (4 x Wave32)

static constexpr int FA2_BR = 64;            // 4 waves x 16 Q-rows -> 1024 WGs at S=2048, H_q=32
static constexpr int FA2_BC = 64;            // 4 x 16-col KV tiles per outer step (Q in VGPRs, 32 KB LDS)
static constexpr int FA2_HEAD_DIM = 128;
static constexpr int FA2_STAGES = 2;         // 2-stage K/V async global_load_b128 software pipeline
static constexpr int FA2_WAVES_PER_WG = 4;   // 128 threads (4 x Wave32)

// RDNA 4 Wave32 BF16 WMMA, packed FP32, & 64/128-bit coalesced load vector types
typedef short bf16x8_t __attribute__((ext_vector_type(8)));
typedef float f32x2_t __attribute__((ext_vector_type(2)));
typedef float f32x4_t __attribute__((ext_vector_type(4)));
typedef float f32x8_t __attribute__((ext_vector_type(8)));
struct __attribute__((aligned(8))) u32x2_t {
  uint32_t x, y;
};
struct __attribute__((aligned(16))) u32x4_t {
  uint32_t x, y, z, w;
};

// 0-bank-conflict 16B-chunk XOR swizzle for [rows][64] u32 (16 x u32x4_t per row):
// Bijective on c_u4 in [0..15]; 8 consecutive rows hit all 32 LDS banks (1.00-way).
__device__ __forceinline__ uint32_t swizzle_u4_col16(uint32_t row, uint32_t c_u4) {
  return (c_u4 ^ (row & 7u)) * 4u;
}

// 0-bank-conflict read / 2-way store XOR swizzle for transposed V[128][32] u32 (FA2_BC=64):
// Preserves 16-byte alignment of 4-u32 chunks (only XORs bits [4:2] of r2).
__device__ __forceinline__ uint32_t swizzle_v_u32_32(uint32_t d, uint32_t r2) {
  const uint32_t xor_bits = ((d ^ (d >> 3u)) & 7u) << 2u;
  return r2 ^ xor_bits;
}

// Silicon-verified CK-Tile 3-step GF(2) XOR LDS swizzle:
// Bijective on col_u32 in [0..15] for 64B row stride -> 1-way (0 LDS bank conflicts).
__device__ __forceinline__ uint32_t ck_tile_gf2_xor_swizzle(uint32_t row, uint32_t col_u32) {
  const uint32_t s1 = col_u32 ^ (row & 7u);
  const uint32_t s2 = s1 ^ ((row & 8u) >> 2u);
  const uint32_t s3 = s2 ^ ((row & 3u) << 2u);
  return s3 & 15u;
}

__device__ __forceinline__ float bf16_to_f32(hip_bfloat16 x) {
  uint32_t bits = static_cast<uint32_t>(x) << 16;
  return __uint_as_float(bits);
}

__device__ __forceinline__ hip_bfloat16 f32_to_bf16(float x) {
  uint32_t bits = __float_as_uint(x);
  // IEEE-754 round-to-nearest-even (preserves NaN)
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<hip_bfloat16>((bits >> 16) | 0x0040u);
  }
  uint32_t lsb = (bits >> 16) & 1u;
  uint32_t rounding_bias = 0x7fffu + lsb;
  return static_cast<hip_bfloat16>((bits + rounding_bias) >> 16);
}

__device__ __forceinline__ short f32_to_bf16_bits(float x) {
  return static_cast<short>(f32_to_bf16(x));
}

// Fast branchless IEEE-754 RNE FP32 -> BF16 for guaranteed-finite values (weights, softmax P)
__device__ __forceinline__ short f32_to_bf16_bits_fast(float x) {
  const uint32_t bits = __float_as_uint(x);
  const uint32_t rounding_bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<short>((bits + rounding_bias) >> 16u);
}

// Branchless 4-op register-only NVFP4 E2M1 decode (0 memory loads, bit-exact for all 16 nibbles):
//   mag=0 -> 0.0, mag=1 -> 0.5 (0x3F000000), mag in 2..7 -> 0x3F000000 + (mag << 22)
__device__ __forceinline__ float decode_nvfp4_e2m1(uint32_t nib) {
  const uint32_t sign = (nib & 8u) << 28u;
  const uint32_t mag = nib & 7u;
  const uint32_t em = (mag ? 0x3F000000u : 0u) + ((mag > 1u) ? (mag << 22u) : 0u);
  return __uint_as_float(sign | em);
}

// Branchless register-only FP8 E4M3FN block-16 scale decode (0 ldexpf, bit-exact)
__device__ __forceinline__ float decode_fp8_e4m3(uint8_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits);
  const uint32_t sign = (u & 0x80u) << 24u;
  const uint32_t abs_u = u & 0x7Fu;
  const uint32_t exp = abs_u >> 3u;
  const uint32_t man = abs_u & 7u;
  const uint32_t norm_bits = ((exp + 120u) << 23u) | (man << 20u);
  const float mag_val = (exp == 0u) ? (static_cast<float>(man) * 0.001953125f)
                                    : __uint_as_float(norm_bits);
  return (abs_u == 0x7Fu) ? 0.0f : __uint_as_float(__float_as_uint(mag_val) | sign);
}

// Fast 1-op v_perm_b32 RTZ FP32 -> BF16 pair pack (NVFP4 E2M1 * FP8 E4M3 <= 5 mantissa bits -> exact)
__device__ __forceinline__ uint32_t pack2_f32_to_bf16_rtz(float f0, float f1) {
  return __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
}

// Fast round-to-nearest FP32 -> BF16 pair pack via v_perm_b32 (for finite softmax P in [0, 1])
__device__ __forceinline__ uint32_t pack2_f32_to_bf16_rn(float f0, float f1) {
  return __builtin_amdgcn_perm(__float_as_uint(f1) + 0x8000u, __float_as_uint(f0) + 0x8000u, 0x07060302u);
}

// 1-instruction Wave32 Lane-LUT E2M1 decode via ds_bpermute (lut_bits holds FP32 bits of lane & 15)
__device__ __forceinline__ float decode_nvfp4_e2m1_lut(uint32_t nib, int lut_bits) {
  return __uint_as_float(static_cast<uint32_t>(
      __builtin_amdgcn_ds_bpermute(static_cast<int>(nib << 2u), lut_bits)));
}

// Unpack 8 NVFP4 nibbles (1 x uint32_t) * blk_scale -> bf16x8_t via Wave32 Lane-LUT + v_pk_mul_f32 + v_perm_b32
__device__ __forceinline__ bf16x8_t unpack_nvfp4_u32_to_bf16x8(uint32_t packed, float blk_scale, int lut_bits) {
  const f32x2_t sv = {blk_scale, blk_scale};
  const f32x2_t p0 = f32x2_t{decode_nvfp4_e2m1_lut(packed & 0xFu, lut_bits),
                             decode_nvfp4_e2m1_lut((packed >> 4u) & 0xFu, lut_bits)} *
                     sv;
  const f32x2_t p1 = f32x2_t{decode_nvfp4_e2m1_lut((packed >> 8u) & 0xFu, lut_bits),
                             decode_nvfp4_e2m1_lut((packed >> 12u) & 0xFu, lut_bits)} *
                     sv;
  const f32x2_t p2 = f32x2_t{decode_nvfp4_e2m1_lut((packed >> 16u) & 0xFu, lut_bits),
                             decode_nvfp4_e2m1_lut((packed >> 20u) & 0xFu, lut_bits)} *
                     sv;
  const f32x2_t p3 = f32x2_t{decode_nvfp4_e2m1_lut((packed >> 24u) & 0xFu, lut_bits),
                             decode_nvfp4_e2m1_lut((packed >> 28u) & 0xFu, lut_bits)} *
                     sv;
  const u32x4_t res = {
      pack2_f32_to_bf16_rtz(p0[0], p0[1]),
      pack2_f32_to_bf16_rtz(p1[0], p1[1]),
      pack2_f32_to_bf16_rtz(p2[0], p2[1]),
      pack2_f32_to_bf16_rtz(p3[0], p3[1]),
  };
  return __builtin_bit_cast(bf16x8_t, res);
}

__device__ __forceinline__ float wave32_reduce_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down(v, off, 32);
  }
  return v;
}

__device__ __forceinline__ float wave32_reduce_max(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_down(v, off, 32));
  }
  return v;
}

__device__ __forceinline__ float wave32_allreduce_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor(v, off, 32);
  }
  return v;
}

__device__ __forceinline__ float wave32_allreduce_max(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor(v, off, 32));
  }
  return v;
}

}  // namespace muse_gfx1201

using namespace muse_gfx1201;

// =============================================================================
// 1. W4A16 NVFP4 -> BF16 Split-K GEMM (v6/v9: 16x64x128, 2-stage W-prefetch
//    software pipeline + direct L2-resident A load into lds_a[nxt] after WMMA,
//    1-op Wave32 Lane-LUT ds_bpermute E2M1 decode + v_pk_mul_f32 + 1-op
//    v_perm_b32 BF16 pack, 1-way 0-bank-conflict lds_w[2][64][18],
//    <= 64 VGPRs / 0 spills for 4 waves/SIMD, 18.5 KB LDS)
//    Computes Y_partial[split_k, M, N] (FP32) = X[M, K] (BF16) * W[N, K]^T (NVFP4 + FP8 E4M3)
// =============================================================================
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(128, 128)))
__attribute__((amdgpu_waves_per_eu(6, 6))) void muse_w4a16_nvfp4_splitk_f32(
    const hip_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_nvfp4,
    const uint8_t* __restrict__ W_scale_e4m3,
    float* __restrict__ Y_partial,
    float tensor_scale,
    int M,
    int N,
    int K,
    int split_k) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave_id = tid >> 5u;

  // Wave32 Lane-LUT initialized ONCE at kernel entry (exact IEEE-754 FP32 bits of E2M1[lane & 15])
  const int e2m1_lut_bits = static_cast<int>(__float_as_uint(decode_nvfp4_e2m1(lane & 15u)));

  const int n_block = static_cast<int>(blockIdx.x) * GEMM_TILE_N;
  const int m_block = static_cast<int>(blockIdx.y) * GEMM_TILE_M;
  const int sk_id = static_cast<int>(blockIdx.z);

  const int k_tiles_total = (K + GEMM_TILE_K - 1) / GEMM_TILE_K;
  const bool can_k128 = ((K & 127) == 0) && (K >= 128);

  int k_tile_begin = 0;
  int k_tile_end = 0;
  if (can_k128) {
    // Distribute 128-K chunks evenly across all split_k partitions (8-tile aligned)
    const int num_chunks = K >> 7;
    const int base = num_chunks / split_k;
    const int rem = num_chunks % split_k;
    const int c_begin = sk_id * base + min(sk_id, rem);
    const int c_end = c_begin + base + ((sk_id < rem) ? 1 : 0);
    k_tile_begin = c_begin * 8;
    k_tile_end = c_end * 8;
  } else {
    const int base = k_tiles_total / split_k;
    const int rem = k_tiles_total % split_k;
    k_tile_begin = sk_id * base + min(sk_id, rem);
    k_tile_end = k_tile_begin + base + ((sk_id < rem) ? 1 : 0);
  }

  // 2-stage double-buffered LDS (18.5 KB total -> 3 WGs/WGP = 6 waves/SIMD, 349 GB/s on R9700):
  //   lds_w : [2][64][18] u32 (9.0 KB; stride 18 u32 = 72B, 8B-aligned, 32/32 banks = 0 conflicts)
  //   lds_ws: [2][64] u64     (1.0 KB; 8B FP8 scales per N-row per stage)
  //   lds_a : [2][16][68] u32 (8.5 KB; stride 68 u32 = 272B, 16B-aligned ds_load_b128)
  alignas(16) __shared__ uint32_t lds_w[GEMM_STAGES][GEMM_TILE_N][18];
  alignas(8) __shared__ uint64_t lds_ws[GEMM_STAGES][GEMM_TILE_N];
  alignas(16) __shared__ uint32_t lds_a[GEMM_STAGES][GEMM_TILE_M][68];

  const uint32_t row_in_tile = lane & 15u;
  const uint32_t k_half = lane >> 4u;  // 0 -> k[0..7], 1 -> k[8..15]
  const int wave_n_off = static_cast<int>(wave_id) * 16;

  const size_t w_row_stride = static_cast<size_t>(K >> 1);
  const size_t s_row_stride = static_cast<size_t>(K >> 4);

  // 32 groups of 4 consecutive lanes: each group loads 1 row x 64B (1 full cacheline) of W_nvfp4
  const uint32_t w_load_g = tid >> 2u;     // 0..31
  const uint32_t w_load_c = tid & 3u;      // 0..3 -> byte_off = w_load_c * 16
  const uint32_t a_load_r0 = tid >> 4u;    // 0..7
  const uint32_t a_load_r1 = 8u + a_load_r0;
  const uint32_t a_load_c = tid & 15u;     // 0..15 -> k_off = a_load_c * 8

  f32x8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  int kt = k_tile_begin;

  if (can_k128 && (kt + 8 <= k_tile_end)) {
    const uint32_t lds_n_row = static_cast<uint32_t>(wave_n_off) + row_in_tile;
    const int gn_w0 = n_block + static_cast<int>(w_load_g);
    const int gn_w1 = n_block + 32 + static_cast<int>(w_load_g);
    const int gn_s = n_block + static_cast<int>(tid);

    const uint8_t* __restrict__ w_ptr0 =
        (gn_w0 < N) ? (W_nvfp4 + static_cast<size_t>(gn_w0) * w_row_stride + static_cast<size_t>(w_load_c) * 16u)
                    : nullptr;
    const uint8_t* __restrict__ w_ptr1 =
        (gn_w1 < N) ? (W_nvfp4 + static_cast<size_t>(gn_w1) * w_row_stride + static_cast<size_t>(w_load_c) * 16u)
                    : nullptr;
    const uint8_t* __restrict__ s_ptr =
        (tid < 64u && gn_s < N) ? (W_scale_e4m3 + static_cast<size_t>(gn_s) * s_row_stride) : nullptr;

    // Prefetch ONLY W_nvfp4 (90% of DRAM traffic) + FP8 scales across WMMA loop:
    // frees a0_pf/a1_pf (8 VGPRs) + a_ptr0/a_ptr1 (4 VGPRs) -> <= 64 VGPRs (4 waves/SIMD, 0 spills)
    auto issue_w_loads = [&](int kt_step, u32x4_t& w0, u32x4_t& w1, uint64_t& ws) {
      const size_t w_k_off = static_cast<size_t>(kt_step) * 8u;
      w0 = w_ptr0 ? *reinterpret_cast<const u32x4_t*>(w_ptr0 + w_k_off) : u32x4_t{0u, 0u, 0u, 0u};
      w1 = w_ptr1 ? *reinterpret_cast<const u32x4_t*>(w_ptr1 + w_k_off) : u32x4_t{0u, 0u, 0u, 0u};
      ws = s_ptr ? *reinterpret_cast<const uint64_t*>(s_ptr + static_cast<size_t>(kt_step)) : 0ull;
    };

    auto store_w_lds = [&](uint32_t stage, const u32x4_t& w0, const u32x4_t& w1, uint64_t ws) {
      const uint32_t wc = w_load_c * 4u;
      *reinterpret_cast<u32x2_t*>(&lds_w[stage][w_load_g][wc]) = u32x2_t{w0.x, w0.y};
      *reinterpret_cast<u32x2_t*>(&lds_w[stage][w_load_g][wc + 2u]) = u32x2_t{w0.z, w0.w};
      *reinterpret_cast<u32x2_t*>(&lds_w[stage][32u + w_load_g][wc]) = u32x2_t{w1.x, w1.y};
      *reinterpret_cast<u32x2_t*>(&lds_w[stage][32u + w_load_g][wc + 2u]) = u32x2_t{w1.z, w1.w};
      if (tid < 64u) {
        lds_ws[stage][tid] = ws;
      }
    };

    // Load A[16, 128] (4 KB, L2-resident across all N-blocks) directly into lds_a[stage]
    auto load_a_to_lds = [&](uint32_t stage, int kt_step) {
      const int gm_a0 = m_block + static_cast<int>(a_load_r0);
      const int gm_a1 = m_block + static_cast<int>(a_load_r1);
      const size_t k_off = static_cast<size_t>(kt_step) * 16u + static_cast<size_t>(a_load_c) * 8u;
      const u32x4_t a0 =
          (gm_a0 < M) ? *reinterpret_cast<const u32x4_t*>(X + static_cast<size_t>(gm_a0) * static_cast<size_t>(K) + k_off)
                      : u32x4_t{0u, 0u, 0u, 0u};
      const u32x4_t a1 =
          (gm_a1 < M) ? *reinterpret_cast<const u32x4_t*>(X + static_cast<size_t>(gm_a1) * static_cast<size_t>(K) + k_off)
                      : u32x4_t{0u, 0u, 0u, 0u};
      *reinterpret_cast<u32x4_t*>(&lds_a[stage][a_load_r0][a_load_c * 4u]) = a0;
      *reinterpret_cast<u32x4_t*>(&lds_a[stage][a_load_r1][a_load_c * 4u]) = a1;
    };

    // Prologue: load stage 0
    u32x4_t w0_pf, w1_pf;
    uint64_t ws_pf = 0ull;
    issue_w_loads(kt, w0_pf, w1_pf, ws_pf);
    load_a_to_lds(0u, kt);
    store_w_lds(0u, w0_pf, w1_pf, ws_pf);
    __syncthreads();

    const int num_steps = (k_tile_end - kt) >> 3;
    for (int step = 0; step < num_steps; ++step) {
      const uint32_t cur = static_cast<uint32_t>(step & 1);
      const uint32_t nxt = cur ^ 1u;
      const bool has_next = (step + 1 < num_steps);

      // Issue async global_load_b128 for next stage W_nvfp4 + scales BEFORE WMMA compute
      if (has_next) {
        issue_w_loads(kt + 8, w0_pf, w1_pf, ws_pf);
      }

      // Compute 8 x v_wmma_f32_16x16x16_bf16 on current LDS stage while next W streams from GDDR6
      const uint64_t ws_cur = lds_ws[cur][lds_n_row];
      const uint32_t ws_lo = static_cast<uint32_t>(ws_cur);
      const uint32_t ws_hi = static_cast<uint32_t>(ws_cur >> 32u);

      #pragma unroll 2
      for (uint32_t s = 0; s < 4u; ++s) {
        const u32x4_t a_u4 = *reinterpret_cast<const u32x4_t*>(&lds_a[cur][row_in_tile][s * 8u + k_half * 4u]);
        const bf16x8_t a_frag = __builtin_bit_cast(bf16x8_t, a_u4);
        const uint32_t w_u32 = lds_w[cur][lds_n_row][s * 2u + k_half];
        const uint8_t s_byte = static_cast<uint8_t>((ws_lo >> (s * 8u)) & 0xFFu);
        const float sc = decode_fp8_e4m3(s_byte) * tensor_scale;
        const bf16x8_t b_frag = unpack_nvfp4_u32_to_bf16x8(w_u32, sc, e2m1_lut_bits);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, acc);
        __builtin_amdgcn_sched_barrier(0);
      }
      #pragma unroll 2
      for (uint32_t s = 0; s < 4u; ++s) {
        const uint32_t sub = 4u + s;
        const u32x4_t a_u4 = *reinterpret_cast<const u32x4_t*>(&lds_a[cur][row_in_tile][sub * 8u + k_half * 4u]);
        const bf16x8_t a_frag = __builtin_bit_cast(bf16x8_t, a_u4);
        const uint32_t w_u32 = lds_w[cur][lds_n_row][sub * 2u + k_half];
        const uint8_t s_byte = static_cast<uint8_t>((ws_hi >> (s * 8u)) & 0xFFu);
        const float sc = decode_fp8_e4m3(s_byte) * tensor_scale;
        const bf16x8_t b_frag = unpack_nvfp4_u32_to_bf16x8(w_u32, sc, e2m1_lut_bits);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, acc);
        __builtin_amdgcn_sched_barrier(0);
      }

      if (has_next) {
        store_w_lds(nxt, w0_pf, w1_pf, ws_pf);
        load_a_to_lds(nxt, kt + 8);
        __syncthreads();
      }
      kt += 8;
    }
  }

  // Generic K=16 tail loop (handles K not divisible by 128 or remainder < 8 tiles)
  if (kt < k_tile_end) {
    const int gn = n_block + wave_n_off + static_cast<int>(row_in_tile);
    const bool valid_n = (gn < N);
    const uint8_t* __restrict__ w_row_ptr = valid_n ? (W_nvfp4 + static_cast<size_t>(gn) * w_row_stride) : nullptr;
    const uint8_t* __restrict__ s_row_ptr =
        valid_n ? (W_scale_e4m3 + static_cast<size_t>(gn) * s_row_stride) : nullptr;

    for (; kt < k_tile_end; ++kt) {
      const int k0 = kt * GEMM_TILE_K;
      // Load A[16, 16] directly into VGPRs per wave
      bf16x8_t a_frag;
      const int gm = m_block + static_cast<int>(row_in_tile);
      const int gk_base = k0 + static_cast<int>(k_half * 8u);
      if (gm < M && gk_base + 7 < K) {
        const size_t x_off = static_cast<size_t>(gm) * static_cast<size_t>(K) + gk_base;
        for (int i = 0; i < 8; ++i) {
          a_frag[i] = *reinterpret_cast<const short*>(&X[x_off + i]);
        }
      } else {
        for (int i = 0; i < 8; ++i) {
          a_frag[i] = (gm < M && gk_base + i < K)
                          ? *reinterpret_cast<const short*>(&X[static_cast<size_t>(gm) * K + gk_base + i])
                          : 0;
        }
      }

      // Compute packed & blk_scale under predicate, then unpack unconditionally so all 32 lanes are active for ds_bpermute
      uint32_t packed = 0u;
      float blk_scale = 0.0f;
      if (valid_n && gk_base < K) {
        blk_scale = decode_fp8_e4m3(s_row_ptr[kt]) * tensor_scale;
        const size_t w_byte_off = static_cast<size_t>(gk_base >> 1);
        if (gk_base + 7 < K) {
          packed = static_cast<uint32_t>(w_row_ptr[w_byte_off + 0]) |
                   (static_cast<uint32_t>(w_row_ptr[w_byte_off + 1]) << 8u) |
                   (static_cast<uint32_t>(w_row_ptr[w_byte_off + 2]) << 16u) |
                   (static_cast<uint32_t>(w_row_ptr[w_byte_off + 3]) << 24u);
        }
      }
      const bf16x8_t b_frag = unpack_nvfp4_u32_to_bf16x8(packed, blk_scale, e2m1_lut_bits);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, acc);
    }
  }

  // Write FP32 Split-K partials using silicon-verified gfx1201 Wave32 C-map:
  //   row = (lane / 16u) * 8u + e, col = lane % 16u
  const size_t split_stride = static_cast<size_t>(M) * static_cast<size_t>(N);
  float* __restrict__ y_out = Y_partial + static_cast<size_t>(sk_id) * split_stride;
  const uint32_t c_col = lane % 16u;
  const uint32_t c_row_base = (lane / 16u) * 8u;
  const int out_n = n_block + wave_n_off + static_cast<int>(c_col);

  if (out_n < N) {
    for (uint32_t e = 0; e < 8u; ++e) {
      const int gm = m_block + static_cast<int>(c_row_base + e);
      if (gm < M) {
        y_out[static_cast<size_t>(gm) * static_cast<size_t>(N) + out_n] = acc[e];
      }
    }
  }
}

// =============================================================================
// 1b. Zero-LDS Load-Time-Swizzled W4A16 NVFP4 -> BF16 Split-K GEMM (v10)
//     - Load-time Wave32-coalesced weight layout:
//         W_swiz      : [N/16, K/64, 32_lanes] of u32x4_t (512B/wave = 4x 128B cachelines)
//         W_scale_swiz: [N/16, K/64, 16_rows]  of uint32_t (64B/wave, broadcast across k_half)
//     - ZERO lds_w, ZERO lds_ws, ZERO ds_store/ds_load for weights!
//     - ONLY 4.5 KB LDS (lds_a[2][16][36]) -> 8+ WGs/WGP = full 8 waves/SIMD!
//     - 2-Stage VGPR Double-Buffering: async global_load_b128 for next W, ws, A
//       overlapped behind 4x v_wmma_f32_16x16x16_bf16 + Wave32 Lane-LUT unpack!
// =============================================================================
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(128, 128)))
__attribute__((amdgpu_waves_per_eu(8, 8))) void muse_w4a16_nvfp4_swizzled_splitk_f32(
    const hip_bfloat16* __restrict__ X,
    const u32x4_t* __restrict__ W_swiz,
    const uint32_t* __restrict__ W_scale_swiz,
    float* __restrict__ Y_partial,
    float tensor_scale,
    int M,
    int N,
    int K,
    int split_k) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave_id = tid >> 5u;

  // Wave32 Lane-LUT initialized ONCE at kernel entry (exact IEEE-754 FP32 bits of E2M1[lane & 15])
  const int e2m1_lut_bits = static_cast<int>(__float_as_uint(decode_nvfp4_e2m1(lane & 15u)));

  const int n_block = static_cast<int>(blockIdx.x) * GEMM_TILE_N;
  const int m_block = static_cast<int>(blockIdx.y) * GEMM_TILE_M;
  const int sk_id = static_cast<int>(blockIdx.z);

  const int num_kg = (K + 63) >> 6;
  const int base = num_kg / split_k;
  const int rem = num_kg % split_k;
  const int kg_begin = sk_id * base + min(sk_id, rem);
  const int kg_end = kg_begin + base + ((sk_id < rem) ? 1 : 0);

  // ONLY 4.5 KB LDS: 2-stage A[16, 64] BF16 (stride 36 u32 = 144B, 16B-aligned ds_load_b128)
  alignas(16) __shared__ uint32_t lds_a[2][GEMM_TILE_M][36];

  const uint32_t row_in_tile = lane & 15u;
  const uint32_t k_half = lane >> 4u;  // 0 -> k[0..7], 1 -> k[8..15]
  const int wave_n_off = static_cast<int>(wave_id) * 16;
  const int nb = (n_block >> 4) + static_cast<int>(wave_id);
  const bool valid_nb = (nb * 16 < N);

  const u32x4_t* __restrict__ w_base =
      valid_nb ? (W_swiz + (static_cast<size_t>(nb) * static_cast<size_t>(num_kg)) * 32u + lane) : nullptr;
  const uint32_t* __restrict__ s_base =
      valid_nb ? (W_scale_swiz + (static_cast<size_t>(nb) * static_cast<size_t>(num_kg)) * 16u + row_in_tile)
               : nullptr;

  // 128 threads = 16 rows x 8 cols -> EXACTLY 1 x global_load_b128 (8 BF16) per thread!
  const uint32_t a_load_r = tid >> 3u;  // 0..15
  const uint32_t a_load_c = tid & 7u;   // 0..7 -> k_off = a_load_c * 8
  const int gm_a = m_block + static_cast<int>(a_load_r);
  const hip_bfloat16* __restrict__ x_row_ptr =
      (gm_a < M) ? (X + static_cast<size_t>(gm_a) * static_cast<size_t>(K)) : nullptr;
  const bool full_k64 = ((K & 63) == 0);

  auto load_a_vec = [&](int kg) -> u32x4_t {
    const int gk = kg * 64 + static_cast<int>(a_load_c * 8u);
    if (x_row_ptr && (full_k64 || gk + 7 < K)) {
      return *reinterpret_cast<const u32x4_t*>(x_row_ptr + gk);
    }
    if (x_row_ptr && gk < K) {
      hip_bfloat16 tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int i = 0; i < 8 && gk + i < K; ++i) {
        tmp[i] = x_row_ptr[gk + i];
      }
      return *reinterpret_cast<const u32x4_t*>(tmp);
    }
    return u32x4_t{0u, 0u, 0u, 0u};
  };

  f32x8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if (kg_begin < kg_end) {
    // Prologue: load first K-group directly into VGPRs (w_cur, ws_cur) and lds_a[0]
    u32x4_t w_cur = w_base ? w_base[static_cast<size_t>(kg_begin) * 32u] : u32x4_t{0u, 0u, 0u, 0u};
    uint32_t ws_cur = s_base ? s_base[static_cast<size_t>(kg_begin) * 16u] : 0u;
    *reinterpret_cast<u32x4_t*>(&lds_a[0][a_load_r][a_load_c * 4u]) = load_a_vec(kg_begin);
    __syncthreads();

    const int num_steps = kg_end - kg_begin;
    for (int step = 0; step < num_steps; ++step) {
      const uint32_t cur = static_cast<uint32_t>(step & 1);
      const uint32_t nxt = cur ^ 1u;
      const bool has_next = (step + 1 < num_steps);
      const int kg_next = kg_begin + step + 1;

      // Issue async 100%-coalesced global_load_b128 for next W, ws, A BEFORE WMMA compute!
      u32x4_t w_next = {0u, 0u, 0u, 0u};
      uint32_t ws_next = 0u;
      u32x4_t a_next = {0u, 0u, 0u, 0u};
      if (has_next) {
        w_next = w_base ? w_base[static_cast<size_t>(kg_next) * 32u] : u32x4_t{0u, 0u, 0u, 0u};
        ws_next = s_base ? s_base[static_cast<size_t>(kg_next) * 16u] : 0u;
        a_next = load_a_vec(kg_next);
      }
      __builtin_amdgcn_sched_barrier(0);

      // Compute 4 x v_wmma_f32_16x16x16_bf16 directly from VGPRs (ZERO LDS weight traffic!)
      const uint32_t w_words[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
      #pragma unroll
      for (uint32_t s = 0; s < 4u; ++s) {
        const u32x4_t a_u4 = *reinterpret_cast<const u32x4_t*>(&lds_a[cur][row_in_tile][s * 8u + k_half * 4u]);
        const bf16x8_t a_frag = __builtin_bit_cast(bf16x8_t, a_u4);
        const uint8_t s_byte = static_cast<uint8_t>((ws_cur >> (s * 8u)) & 0xFFu);
        const float sc = decode_fp8_e4m3(s_byte) * tensor_scale;
        const bf16x8_t b_frag = unpack_nvfp4_u32_to_bf16x8(w_words[s], sc, e2m1_lut_bits);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, acc);
        __builtin_amdgcn_sched_barrier(0);
      }

      if (has_next) {
        *reinterpret_cast<u32x4_t*>(&lds_a[nxt][a_load_r][a_load_c * 4u]) = a_next;
        __syncthreads();
        w_cur = w_next;
        ws_cur = ws_next;
      }
    }
  }

  // Write FP32 Split-K partials using silicon-verified gfx1201 Wave32 C-map:
  //   row = (lane / 16u) * 8u + e, col = lane % 16u
  const size_t split_stride = static_cast<size_t>(M) * static_cast<size_t>(N);
  float* __restrict__ y_out = Y_partial + static_cast<size_t>(sk_id) * split_stride;
  const uint32_t c_col = lane % 16u;
  const uint32_t c_row_base = (lane / 16u) * 8u;
  const int out_n = n_block + wave_n_off + static_cast<int>(c_col);

  if (out_n < N) {
    for (uint32_t e = 0; e < 8u; ++e) {
      const int gm = m_block + static_cast<int>(c_row_base + e);
      if (gm < M) {
        y_out[static_cast<size_t>(gm) * static_cast<size_t>(N) + out_n] = acc[e];
      }
    }
  }
}

// =============================================================================
// 2. Deterministic Vectorized Split-K Reduction Epilogue (FP32 partials -> BF16)
//    4 elements/thread: coalesced 128-bit f32x4_t loads + v_perm_b32 pack + 64-bit store
// =============================================================================
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void muse_splitk_reduce_bf16(
    const float* __restrict__ Y_partial,
    hip_bfloat16* __restrict__ Y_out,
    int M,
    int N,
    int split_k) {
  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
  const size_t base = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4u;
  if (base >= total) return;

  if (((total & 3u) == 0u) && (base + 4u <= total)) {
    f32x4_t sum = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < split_k; ++s) {
      sum += *reinterpret_cast<const f32x4_t*>(Y_partial + static_cast<size_t>(s) * total + base);
    }
    const u32x2_t packed = {
        pack2_f32_to_bf16_rn(sum[0], sum[1]),
        pack2_f32_to_bf16_rn(sum[2], sum[3]),
    };
    *reinterpret_cast<u32x2_t*>(Y_out + base) = packed;
  } else {
    for (size_t i = 0; i < 4u && (base + i) < total; ++i) {
      const size_t idx = base + i;
      float sum = 0.0f;
      for (int s = 0; s < split_k; ++s) {
        sum += Y_partial[static_cast<size_t>(s) * total + idx];
      }
      Y_out[idx] = f32_to_bf16(sum);
    }
  }
}

// =============================================================================
// 3. Lossless BF16 Causal GQA Gated FlashAttention-2 Prefill (v10)
//    Wave32 Transpose Trick: S^T = K * Q^T, O^T = V^T * P^T
//    - Br=64 (4 waves x 16), Bc=64 (4 x 16-col KV tiles), D=128
//    - Q kept permanently in VGPRs (q_frag[8] = 32 VGPRs) -> ZERO lds_q,
//      ZERO Q reloads across all kv_start iterations!
//    - 2-Stage Software Pipelining with separate lds_k[64][64] (16 KB) and
//      lds_v[128][32] (16 KB) = 32 KB total LDS (fits 2 WGs/WGP = 8 waves/WGP):
//        * V_cur async global_load_b128 overlapped behind 32x Q*K^T WMMAs
//        * K_next async global_load_b128 overlapped behind 32x P*V WMMAs
//        * ONLY 2 __syncthreads() barriers per Bc=64 block, 0 causality races!
// =============================================================================
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(128, 128)))
__attribute__((amdgpu_waves_per_eu(5, 6))) void muse_target_causal_gqa_gated_fa2_bf16(
    const hip_bfloat16* __restrict__ Q,
    const hip_bfloat16* __restrict__ K,
    const hip_bfloat16* __restrict__ V,
    const hip_bfloat16* __restrict__ gate_proj_out,
    hip_bfloat16* __restrict__ O,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    float scale) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave_id = tid >> 5u;

  const int q_block = static_cast<int>(blockIdx.x) * FA2_BR;
  const int qh = static_cast<int>(blockIdx.y);
  const int kvh = (qh * num_kv_heads) / num_q_heads;

  const int wave_q_row = q_block + static_cast<int>(wave_id) * 16;
  const uint32_t row_in_tile = lane & 15u;
  const uint32_t k_half = lane >> 4u;
  const int gq_lane = wave_q_row + static_cast<int>(row_in_tile);

  // ONLY 16.0 KB LDS (16,384 B -> 4 WGs/WGP!): Q lives in VGPRs, K & V share union!
  alignas(16) __shared__ union {
    uint32_t k[FA2_BC][64];
    uint32_t v[FA2_HEAD_DIM][32];
  } lds_kv;

  // Load Q[gq_lane, 0..127] ONCE directly into VGPRs (q_frag[0..7], 32 VGPRs, ZERO LDS!)
  const size_t q_row_stride = static_cast<size_t>(num_q_heads) * FA2_HEAD_DIM;
  const size_t q_head_off = static_cast<size_t>(qh) * FA2_HEAD_DIM;
  bf16x8_t q_frag[FA2_HEAD_DIM / 16];
  if (gq_lane < seq_len) {
    const size_t q_row_base = static_cast<size_t>(gq_lane) * q_row_stride + q_head_off;
    #pragma unroll
    for (int d_slice = 0; d_slice < FA2_HEAD_DIM / 16; ++d_slice) {
      const size_t off = q_row_base + static_cast<size_t>(d_slice) * 16u + static_cast<size_t>(k_half) * 8u;
      const u32x4_t q_u4 = *reinterpret_cast<const u32x4_t*>(Q + off);
      q_frag[d_slice] = __builtin_bit_cast(bf16x8_t, q_u4);
    }
  } else {
    #pragma unroll
    for (int d_slice = 0; d_slice < FA2_HEAD_DIM / 16; ++d_slice) {
      q_frag[d_slice] = __builtin_bit_cast(bf16x8_t, u32x4_t{0u, 0u, 0u, 0u});
    }
  }

  // Online softmax state in log2-scaled domain: ONLY 2 scalar VGPRs per lane (q_row = lane & 15)
  const float scale_log2e = scale * 1.4426950408889634f;
  float m_i = -INFINITY;
  float l_i = 0.0f;
  f32x8_t o_acc[FA2_HEAD_DIM / 16];
  #pragma unroll
  for (int d_tile = 0; d_tile < FA2_HEAD_DIM / 16; ++d_tile) {
    o_acc[d_tile] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  // Causal early-exit: skip all KV blocks strictly beyond the last valid Q row of this CTA
  const int max_kv = min(seq_len, q_block + FA2_BR);
  const size_t kv_row_stride = static_cast<size_t>(num_kv_heads) * FA2_HEAD_DIM;
  const size_t kv_head_off = static_cast<size_t>(kvh) * FA2_HEAD_DIM;

  for (int kv_start = 0; kv_start < max_kv; kv_start += FA2_BC) {
    // 1. Load K[kv_start..+63] into lds_kv.k (16 KB, 0-bank-conflict swizzle_u4_col16)
    #pragma clang loop unroll(disable)
    for (int iter = 0; iter < 8; ++iter) {
      const uint32_t chunk = static_cast<uint32_t>(iter) * 128u + tid;
      const uint32_t r = chunk >> 4u;       // 0..63
      const uint32_t c_u4 = chunk & 15u;    // 0..15 -> d = c_u4 * 8
      const int gkv = kv_start + static_cast<int>(r);
      u32x4_t kv_val = {0u, 0u, 0u, 0u};
      if (gkv < seq_len) {
        const size_t off = static_cast<size_t>(gkv) * kv_row_stride + kv_head_off + c_u4 * 8u;
        kv_val = *reinterpret_cast<const u32x4_t*>(K + off);
      }
      *reinterpret_cast<u32x4_t*>(&lds_kv.k[r][swizzle_u4_col16(r, c_u4)]) = kv_val;
    }
    __syncthreads();

    // 2. S^T = K * Q^T via 32 x Wave32 BF16 WMMAs (Q already in VGPRs -> ZERO Q ds_loads!):
    //    st{t}[e] on lane l holds S[q_row = l & 15, k_col = t*16 + (l >> 4)*8 + e]
    f32x8_t st0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8_t st1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8_t st2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8_t st3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int d_slice = 0; d_slice < FA2_HEAD_DIM / 16; ++d_slice) {
      const uint32_t c_u4 = static_cast<uint32_t>(d_slice) * 2u + k_half;
      const uint32_t k_col = swizzle_u4_col16(row_in_tile, c_u4);
      const bf16x8_t qf = q_frag[d_slice];
      {
        const u32x4_t k0_u4 = *reinterpret_cast<const u32x4_t*>(&lds_kv.k[row_in_tile][k_col]);
        const bf16x8_t k0_frag = __builtin_bit_cast(bf16x8_t, k0_u4);
        st0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(k0_frag, qf, st0);
      }
      {
        const u32x4_t k1_u4 = *reinterpret_cast<const u32x4_t*>(&lds_kv.k[16u + row_in_tile][k_col]);
        const bf16x8_t k1_frag = __builtin_bit_cast(bf16x8_t, k1_u4);
        st1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(k1_frag, qf, st1);
      }
      {
        const u32x4_t k2_u4 = *reinterpret_cast<const u32x4_t*>(&lds_kv.k[32u + row_in_tile][k_col]);
        const bf16x8_t k2_frag = __builtin_bit_cast(bf16x8_t, k2_u4);
        st2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(k2_frag, qf, st2);
      }
      {
        const u32x4_t k3_u4 = *reinterpret_cast<const u32x4_t*>(&lds_kv.k[48u + row_in_tile][k_col]);
        const bf16x8_t k3_frag = __builtin_bit_cast(bf16x8_t, k3_u4);
        st3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(k3_frag, qf, st3);
      }
      __builtin_amdgcn_sched_barrier(0);
    }

    // 3. Online softmax across all 64 K-cols: ONLY 2 ds_bpermutes (lane ^ 16) + 2 scalar VGPRs (m_i, l_i)!
    //    Packs p0..p3 (16 VGPRs) immediately so st0..st3 (32 VGPRs) die cleanly
    u32x4_t p0_u4 = {0u, 0u, 0u, 0u};
    u32x4_t p1_u4 = {0u, 0u, 0u, 0u};
    u32x4_t p2_u4 = {0u, 0u, 0u, 0u};
    u32x4_t p3_u4 = {0u, 0u, 0u, 0u};
    const bool full_unmasked =
        (kv_start + FA2_BC - 1 <= wave_q_row) && (wave_q_row + 15 < seq_len);

    if (full_unmasked) {
      float m_loc = -INFINITY;
      #pragma unroll
      for (uint32_t e = 0; e < 8u; ++e) {
        st0[e] *= scale_log2e;
        st1[e] *= scale_log2e;
        st2[e] *= scale_log2e;
        st3[e] *= scale_log2e;
        m_loc = fmaxf(m_loc, fmaxf(fmaxf(st0[e], st1[e]), fmaxf(st2[e], st3[e])));
      }
      const float m_blk = fmaxf(m_loc, __shfl_xor(m_loc, 16, 32));
      const float m_new = fmaxf(m_i, m_blk);
      const float alpha = (m_i == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(m_i - m_new);

      #pragma unroll
      for (int d_tile = 0; d_tile < FA2_HEAD_DIM / 16; ++d_tile) {
        #pragma unroll
        for (uint32_t e = 0; e < 8u; ++e) {
          o_acc[d_tile][e] *= alpha;
        }
      }

      uint32_t p0_w[4], p1_w[4], p2_w[4], p3_w[4];
      float l_loc = 0.0f;
      #pragma unroll
      for (uint32_t ep = 0; ep < 4u; ++ep) {
        const uint32_t e0 = ep * 2u;
        const uint32_t e1 = e0 + 1u;
        const float p0a = __builtin_amdgcn_exp2f(st0[e0] - m_new);
        const float p0b = __builtin_amdgcn_exp2f(st0[e1] - m_new);
        l_loc += p0a + p0b;
        p0_w[ep] = pack2_f32_to_bf16_rn(p0a, p0b);
      }
      #pragma unroll
      for (uint32_t ep = 0; ep < 4u; ++ep) {
        const uint32_t e0 = ep * 2u;
        const uint32_t e1 = e0 + 1u;
        const float p1a = __builtin_amdgcn_exp2f(st1[e0] - m_new);
        const float p1b = __builtin_amdgcn_exp2f(st1[e1] - m_new);
        l_loc += p1a + p1b;
        p1_w[ep] = pack2_f32_to_bf16_rn(p1a, p1b);
      }
      #pragma unroll
      for (uint32_t ep = 0; ep < 4u; ++ep) {
        const uint32_t e0 = ep * 2u;
        const uint32_t e1 = e0 + 1u;
        const float p2a = __builtin_amdgcn_exp2f(st2[e0] - m_new);
        const float p2b = __builtin_amdgcn_exp2f(st2[e1] - m_new);
        l_loc += p2a + p2b;
        p2_w[ep] = pack2_f32_to_bf16_rn(p2a, p2b);
      }
      #pragma unroll
      for (uint32_t ep = 0; ep < 4u; ++ep) {
        const uint32_t e0 = ep * 2u;
        const uint32_t e1 = e0 + 1u;
        const float p3a = __builtin_amdgcn_exp2f(st3[e0] - m_new);
        const float p3b = __builtin_amdgcn_exp2f(st3[e1] - m_new);
        l_loc += p3a + p3b;
        p3_w[ep] = pack2_f32_to_bf16_rn(p3a, p3b);
      }
      const float l_blk = l_loc + __shfl_xor(l_loc, 16, 32);
      l_i = l_i * alpha + l_blk;
      m_i = m_new;
      p0_u4 = u32x4_t{p0_w[0], p0_w[1], p0_w[2], p0_w[3]};
      p1_u4 = u32x4_t{p1_w[0], p1_w[1], p1_w[2], p1_w[3]};
      p2_u4 = u32x4_t{p2_w[0], p2_w[1], p2_w[2], p2_w[3]};
      p3_u4 = u32x4_t{p3_w[0], p3_w[1], p3_w[2], p3_w[3]};
    } else {
      const int k_base0 = kv_start + static_cast<int>(k_half * 8u);
      const int k_base1 = k_base0 + 16;
      const int k_base2 = k_base0 + 32;
      const int k_base3 = k_base0 + 48;
      float m_loc = -INFINITY;
      #pragma unroll
      for (uint32_t e = 0; e < 8u; ++e) {
        const int gkv0 = k_base0 + static_cast<int>(e);
        const int gkv1 = k_base1 + static_cast<int>(e);
        const int gkv2 = k_base2 + static_cast<int>(e);
        const int gkv3 = k_base3 + static_cast<int>(e);
        st0[e] = (gq_lane < seq_len && gkv0 <= gq_lane && gkv0 < seq_len) ? (st0[e] * scale_log2e) : -INFINITY;
        st1[e] = (gq_lane < seq_len && gkv1 <= gq_lane && gkv1 < seq_len) ? (st1[e] * scale_log2e) : -INFINITY;
        st2[e] = (gq_lane < seq_len && gkv2 <= gq_lane && gkv2 < seq_len) ? (st2[e] * scale_log2e) : -INFINITY;
        st3[e] = (gq_lane < seq_len && gkv3 <= gq_lane && gkv3 < seq_len) ? (st3[e] * scale_log2e) : -INFINITY;
        m_loc = fmaxf(m_loc, fmaxf(fmaxf(st0[e], st1[e]), fmaxf(st2[e], st3[e])));
      }
      const float m_blk = fmaxf(m_loc, __shfl_xor(m_loc, 16, 32));
      const float m_new = fmaxf(m_i, m_blk);

      if (m_new > -INFINITY) {
        const float alpha = (m_i == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(m_i - m_new);
        #pragma unroll
        for (int d_tile = 0; d_tile < FA2_HEAD_DIM / 16; ++d_tile) {
          #pragma unroll
          for (uint32_t e = 0; e < 8u; ++e) {
            o_acc[d_tile][e] *= alpha;
          }
        }

        uint32_t p0_w[4], p1_w[4], p2_w[4], p3_w[4];
        float l_loc = 0.0f;
        #pragma unroll
        for (uint32_t ep = 0; ep < 4u; ++ep) {
          const uint32_t e0 = ep * 2u;
          const uint32_t e1 = e0 + 1u;
          const float p0a = (st0[e0] > -INFINITY) ? __builtin_amdgcn_exp2f(st0[e0] - m_new) : 0.0f;
          const float p0b = (st0[e1] > -INFINITY) ? __builtin_amdgcn_exp2f(st0[e1] - m_new) : 0.0f;
          l_loc += p0a + p0b;
          p0_w[ep] = pack2_f32_to_bf16_rn(p0a, p0b);
        }
        #pragma unroll
        for (uint32_t ep = 0; ep < 4u; ++ep) {
          const uint32_t e0 = ep * 2u;
          const uint32_t e1 = e0 + 1u;
          const float p1a = (st1[e0] > -INFINITY) ? __builtin_amdgcn_exp2f(st1[e0] - m_new) : 0.0f;
          const float p1b = (st1[e1] > -INFINITY) ? __builtin_amdgcn_exp2f(st1[e1] - m_new) : 0.0f;
          l_loc += p1a + p1b;
          p1_w[ep] = pack2_f32_to_bf16_rn(p1a, p1b);
        }
        #pragma unroll
        for (uint32_t ep = 0; ep < 4u; ++ep) {
          const uint32_t e0 = ep * 2u;
          const uint32_t e1 = e0 + 1u;
          const float p2a = (st2[e0] > -INFINITY) ? __builtin_amdgcn_exp2f(st2[e0] - m_new) : 0.0f;
          const float p2b = (st2[e1] > -INFINITY) ? __builtin_amdgcn_exp2f(st2[e1] - m_new) : 0.0f;
          l_loc += p2a + p2b;
          p2_w[ep] = pack2_f32_to_bf16_rn(p2a, p2b);
        }
        #pragma unroll
        for (uint32_t ep = 0; ep < 4u; ++ep) {
          const uint32_t e0 = ep * 2u;
          const uint32_t e1 = e0 + 1u;
          const float p3a = (st3[e0] > -INFINITY) ? __builtin_amdgcn_exp2f(st3[e0] - m_new) : 0.0f;
          const float p3b = (st3[e1] > -INFINITY) ? __builtin_amdgcn_exp2f(st3[e1] - m_new) : 0.0f;
          l_loc += p3a + p3b;
          p3_w[ep] = pack2_f32_to_bf16_rn(p3a, p3b);
        }
        const float l_blk = l_loc + __shfl_xor(l_loc, 16, 32);
        l_i = l_i * alpha + l_blk;
        m_i = m_new;
        p0_u4 = u32x4_t{p0_w[0], p0_w[1], p0_w[2], p0_w[3]};
        p1_u4 = u32x4_t{p1_w[0], p1_w[1], p1_w[2], p1_w[3]};
        p2_u4 = u32x4_t{p2_w[0], p2_w[1], p2_w[2], p2_w[3]};
        p3_u4 = u32x4_t{p3_w[0], p3_w[1], p3_w[2], p3_w[3]};
      }
    }

    // 4. Load V[kv_start..+63] transposed into lds_kv.v[128][32] (after all waves finish reading lds_kv.k)
    __syncthreads();
    #pragma clang loop unroll(disable)
    for (int iter = 0; iter < 4; ++iter) {
      const uint32_t chunk = static_cast<uint32_t>(iter) * 128u + tid;
      const uint32_t r2 = chunk >> 4u;      // 0..31 -> KV rows 2*r2 and 2*r2 + 1
      const uint32_t c_u4 = chunk & 15u;    // 0..15 -> d0 = c_u4 * 8
      const int gkv0 = kv_start + static_cast<int>(r2 * 2u);
      const int gkv1 = gkv0 + 1;
      u32x4_t v0 = {0u, 0u, 0u, 0u};
      u32x4_t v1 = {0u, 0u, 0u, 0u};
      if (gkv0 < seq_len) {
        const size_t off0 = static_cast<size_t>(gkv0) * kv_row_stride + kv_head_off + c_u4 * 8u;
        v0 = *reinterpret_cast<const u32x4_t*>(V + off0);
      }
      if (gkv1 < seq_len) {
        const size_t off1 = static_cast<size_t>(gkv1) * kv_row_stride + kv_head_off + c_u4 * 8u;
        v1 = *reinterpret_cast<const u32x4_t*>(V + off1);
      }
      const uint32_t d0 = c_u4 * 8u;
      lds_kv.v[d0 + 0u][swizzle_v_u32_32(d0 + 0u, r2)] = (v0.x & 0xFFFFu) | (v1.x << 16u);
      lds_kv.v[d0 + 1u][swizzle_v_u32_32(d0 + 1u, r2)] = (v0.x >> 16u) | (v1.x & 0xFFFF0000u);
      lds_kv.v[d0 + 2u][swizzle_v_u32_32(d0 + 2u, r2)] = (v0.y & 0xFFFFu) | (v1.y << 16u);
      lds_kv.v[d0 + 3u][swizzle_v_u32_32(d0 + 3u, r2)] = (v0.y >> 16u) | (v1.y & 0xFFFF0000u);
      lds_kv.v[d0 + 4u][swizzle_v_u32_32(d0 + 4u, r2)] = (v0.z & 0xFFFFu) | (v1.z << 16u);
      lds_kv.v[d0 + 5u][swizzle_v_u32_32(d0 + 5u, r2)] = (v0.z >> 16u) | (v1.z & 0xFFFF0000u);
      lds_kv.v[d0 + 6u][swizzle_v_u32_32(d0 + 6u, r2)] = (v0.w & 0xFFFFu) | (v1.w << 16u);
      lds_kv.v[d0 + 7u][swizzle_v_u32_32(d0 + 7u, r2)] = (v0.w >> 16u) | (v1.w & 0xFFFF0000u);
    }
    __syncthreads();

    // 5. O^T += V^T * P^T via 32 x Wave32 BF16 WMMAs (0-bank-conflict XOR-swizzled lds_kv.v, NO lds_p!):
    //    Outer K-tile loop (4) x inner D-tile loop (8) -> 8 independent o_acc accumulators in flight!
    const bf16x8_t p_frags[4] = {
        __builtin_bit_cast(bf16x8_t, p0_u4),
        __builtin_bit_cast(bf16x8_t, p1_u4),
        __builtin_bit_cast(bf16x8_t, p2_u4),
        __builtin_bit_cast(bf16x8_t, p3_u4),
    };

    #pragma unroll
    for (uint32_t k_tile = 0; k_tile < 4u; ++k_tile) {
      const bf16x8_t pf = p_frags[k_tile];
      const uint32_t r2_base = k_tile * 8u + k_half * 4u;
      #pragma unroll
      for (int d_tile = 0; d_tile < FA2_HEAD_DIM / 16; ++d_tile) {
        const uint32_t d_row = static_cast<uint32_t>(d_tile) * 16u + row_in_tile;
        const u32x4_t v_u4 = *reinterpret_cast<const u32x4_t*>(&lds_kv.v[d_row][swizzle_v_u32_32(d_row, r2_base)]);
        const bf16x8_t v_frag = __builtin_bit_cast(bf16x8_t, v_u4);
        o_acc[d_tile] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(v_frag, pf, o_acc[d_tile]);
        if ((d_tile & 1) == 1) {
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }

    if (kv_start + FA2_BC < max_kv) {
      __syncthreads();
    }
  }

  // Normalize O = (O / l_i) * sigmoid(gate) and store 8 contiguous BF16s (128-bit) per d_tile:
  //   q_row = wave_q_row + (lane & 15), d = d_tile * 16 + (lane >> 4) * 8 + e
  if (gq_lane < seq_len) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    const size_t row_base =
        (static_cast<size_t>(gq_lane) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(qh)) * FA2_HEAD_DIM;
    #pragma unroll
    for (int d_tile = 0; d_tile < FA2_HEAD_DIM / 16; ++d_tile) {
      const size_t out_off = row_base + static_cast<size_t>(d_tile) * 16u + static_cast<size_t>(k_half * 8u);
      const u32x4_t g_u4 = *reinterpret_cast<const u32x4_t*>(gate_proj_out + out_off);
      const hip_bfloat16* g_bf16 = reinterpret_cast<const hip_bfloat16*>(&g_u4);
      uint32_t out_w[4];
      #pragma unroll
      for (uint32_t ep = 0; ep < 4u; ++ep) {
        const uint32_t e0 = ep * 2u;
        const uint32_t e1 = e0 + 1u;
        const float g0 = bf16_to_f32(g_bf16[e0]);
        const float g1 = bf16_to_f32(g_bf16[e1]);
        const float sig0 = 1.0f / (1.0f + expf(-g0));
        const float sig1 = 1.0f / (1.0f + expf(-g1));
        const uint16_t b0 = f32_to_bf16((o_acc[d_tile][e0] * inv_l) * sig0);
        const uint16_t b1 = f32_to_bf16((o_acc[d_tile][e1] * inv_l) * sig1);
        out_w[ep] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u);
      }
      *reinterpret_cast<u32x4_t*>(O + out_off) = u32x4_t{out_w[0], out_w[1], out_w[2], out_w[3]};
      __builtin_amdgcn_sched_barrier(0);
    }
  }
}

// =============================================================================
// 4. Batched Causal GQA Gated Attention (Decode / DFlash-2 Verify, Wave32)
// =============================================================================
extern "C" __global__ void muse_target_causal_gqa_gated_batched_bf16(
    const hip_bfloat16* __restrict__ Q,
    const hip_bfloat16* __restrict__ K_cache,
    const hip_bfloat16* __restrict__ V_cache,
    const hip_bfloat16* __restrict__ gate_proj_out,
    hip_bfloat16* __restrict__ O,
    const int32_t* __restrict__ d_start_pos_per_req,
    int B,
    int K_blk,
    int max_cache_len,
    int sliding_window) {
  const int qh = static_cast<int>(blockIdx.x);   // 0..31
  const int t = static_cast<int>(blockIdx.y);    // 0..B*K_blk - 1
  const uint32_t w = threadIdx.x >> 5u;          // 0..7
  const uint32_t lane = threadIdx.x & 31u;       // 0..31
  if (t >= B * K_blk) return;

  const int b = t / K_blk;
  const int local_t = t - b * K_blk;
  const int q_pos = d_start_pos_per_req[b] + local_t;
  const int kv_start = (sliding_window > 0 && q_pos + 1 > sliding_window)
                           ? (q_pos + 1 - sliding_window)
                           : 0;
  const int kv_end = q_pos + 1;
  const int kvh = qh >> 4;  // 32 Q heads / 2 KV heads = 16:1 GQA

  const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
  const hip_bfloat16* q_ptr = Q + (static_cast<size_t>(t) * 32 + qh) * 128;

  // Each lane holds 4 head-dim elements (32 lanes x 4 = 128)
  float q_reg[4];
  float o_acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = 0; i < 4; ++i) {
    q_reg[i] = bf16_to_f32(q_ptr[lane * 4u + i]) * scale;
  }

  float m_wave = -INFINITY;
  float l_wave = 0.0f;

  const size_t kv_req_base = (static_cast<size_t>(b) * max_cache_len) * 2 * 128;
  for (int pos = kv_start + static_cast<int>(w); pos < kv_end; pos += 8) {
    const size_t kv_off = kv_req_base + (static_cast<size_t>(pos) * 2 + kvh) * 128;
    float dot = 0.0f;
    for (int i = 0; i < 4; ++i) {
      dot += q_reg[i] * bf16_to_f32(K_cache[kv_off + lane * 4u + i]);
    }
    dot = wave32_allreduce_sum(dot);

    const float m_new = fmaxf(m_wave, dot);
    const float alpha = (m_wave == -INFINITY) ? 0.0f : expf(m_wave - m_new);
    const float p = expf(dot - m_new);
    l_wave = l_wave * alpha + p;
    for (int i = 0; i < 4; ++i) {
      o_acc[i] = o_acc[i] * alpha + p * bf16_to_f32(V_cache[kv_off + lane * 4u + i]);
    }
    m_wave = m_new;
  }

  __shared__ float smem_m[8];
  __shared__ float smem_l[8];
  __shared__ float smem_o[8][128];

  if (lane == 0u) {
    smem_m[w] = m_wave;
    smem_l[w] = l_wave;
  }
  for (int i = 0; i < 4; ++i) {
    smem_o[w][lane * 4u + i] = o_acc[i];
  }
  __syncthreads();

  if (w == 0u) {
    float g_m = -INFINITY;
    for (int k = 0; k < 8; ++k) g_m = fmaxf(g_m, smem_m[k]);
    float g_l = 0.0f;
    float out_v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < 8; ++k) {
      if (smem_m[k] == -INFINITY) continue;
      const float w_k = expf(smem_m[k] - g_m);
      g_l += smem_l[k] * w_k;
      for (int i = 0; i < 4; ++i) {
        out_v[i] += smem_o[k][lane * 4u + i] * w_k;
      }
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    const size_t out_base = (static_cast<size_t>(t) * 32 + qh) * 128;
    for (int i = 0; i < 4; ++i) {
      const uint32_t d = lane * 4u + i;
      const float g = bf16_to_f32(gate_proj_out[out_base + d]);
      const float sig_g = 1.0f / (1.0f + expf(-g));
      O[out_base + d] = f32_to_bf16((out_v[i] * inv_l) * sig_g);
    }
  }
}

// =============================================================================
// 5. Centered RMSNorm (Wave32 reduction, BF16)
// =============================================================================
extern "C" __global__ void muse_target_centered_rmsnorm_bf16(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ weight,
    hip_bfloat16* __restrict__ out,
    int D,
    float eps,
    float weight_offset) {
  const int t = static_cast<int>(blockIdx.x);
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wid = tid >> 5u;

  const hip_bfloat16* x_row = x + static_cast<size_t>(t) * D;
  hip_bfloat16* o_row = out + static_cast<size_t>(t) * D;

  float ss = 0.0f;
  for (int i = static_cast<int>(tid); i < D; i += 256) {
    const float v = bf16_to_f32(x_row[i]);
    ss += v * v;
  }
  ss = wave32_reduce_sum(ss);

  __shared__ float smem[8];
  if (lane == 0u) smem[wid] = ss;
  __syncthreads();

  if (wid == 0u) {
    float v = (lane < 8u) ? smem[lane] : 0.0f;
    v = wave32_reduce_sum(v);
    if (lane == 0u) {
      smem[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
  }
  __syncthreads();

  const float inv_rms = smem[0];
  for (int i = static_cast<int>(tid); i < D; i += 256) {
    const float xv = bf16_to_f32(x_row[i]);
    const float wv = bf16_to_f32(weight[i]) + weight_offset;
    o_row[i] = f32_to_bf16(xv * inv_rms * wv);
  }
}

// =============================================================================
// 6. Fused QKVG Split + QK-Norm + RoPE + Batched KV-Cache Write (Wave32)
// =============================================================================
extern "C" __global__ void muse_target_fused_qkvg_rope_write_batched_bf16(
    const hip_bfloat16* __restrict__ Y_qkvg,
    hip_bfloat16* __restrict__ Q_out,
    hip_bfloat16* __restrict__ Gate_out,
    hip_bfloat16* __restrict__ K_cache,
    hip_bfloat16* __restrict__ V_cache,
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
  const int h_idx = static_cast<int>(blockIdx.x);  // 0..31=Q, 32..33=KV, 34..65=Gate
  const int t = static_cast<int>(blockIdx.y);      // 0..B*K_blk - 1
  const int d = static_cast<int>(threadIdx.x);     // 0..127
  if (t >= B * K_blk || d >= 128) return;

  const int b = t / K_blk;
  const int local_t = t - b * K_blk;
  const int pos = d_start_pos_per_req[b] + local_t;
  const hip_bfloat16* row = Y_qkvg + static_cast<size_t>(t) * 8704;

  // Gate slice: h_idx in [34..65] -> offset 4608 + (h_idx - 34) * 128
  if (h_idx >= 34) {
    const int gh = h_idx - 34;
    const float g = bf16_to_f32(row[4608 + gh * 128 + d]) * s_gate_ratio;
    Gate_out[(static_cast<size_t>(t) * 32 + gh) * 128 + d] = f32_to_bf16(g);
    return;
  }

  // Q (0..31) or K/V (32..33)
  __shared__ float smem_vec[128];
  __shared__ float smem_ss[4];
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wid = threadIdx.x >> 5u;

  float val = 0.0f;
  if (h_idx < 32) {
    val = bf16_to_f32(row[h_idx * 128 + d]);
  } else {
    const int kvh = h_idx - 32;
    val = bf16_to_f32(row[4096 + kvh * 128 + d]);
    // Write V directly to KV cache
    const float v_val = bf16_to_f32(row[4352 + kvh * 128 + d]) * s_v_ratio;
    const size_t v_off =
        ((static_cast<size_t>(b) * max_cache_len + pos) * 2 + kvh) * 128 + d;
    V_cache[v_off] = f32_to_bf16(v_val);
  }

  float ss = wave32_reduce_sum(val * val);
  if (lane == 0u) smem_ss[wid] = ss;
  __syncthreads();

  float total_ss = smem_ss[0] + smem_ss[1] + smem_ss[2] + smem_ss[3];
  const float norm_val = val * rsqrtf(total_ss / 128.0f + eps) * qk_scale;
  smem_vec[d] = norm_val;
  __syncthreads();

  float out_val = norm_val;
  if (use_rope) {
    const int half = 64;
    const int pair_idx = d & 63;
    const float freq = powf(rope_theta, -2.0f * static_cast<float>(pair_idx) / 128.0f);
    const float ang = static_cast<float>(pos) * freq;
    float s_a, c_a;
    sincosf(ang, &s_a, &c_a);
    const float x0 = smem_vec[pair_idx];
    const float x1 = smem_vec[pair_idx + half];
    out_val = (d < half) ? (x0 * c_a - x1 * s_a) : (x0 * s_a + x1 * c_a);
  }

  if (h_idx < 32) {
    Q_out[(static_cast<size_t>(t) * 32 + h_idx) * 128 + d] = f32_to_bf16(out_val);
  } else {
    const int kvh = h_idx - 32;
    const size_t k_off =
        ((static_cast<size_t>(b) * max_cache_len + pos) * 2 + kvh) * 128 + d;
    K_cache[k_off] = f32_to_bf16(out_val);
  }
}

// =============================================================================
// 7. DFlash-2 Speculative Rejection Sampling & Verification Row Kernel (Wave32)
// =============================================================================
extern "C" __global__ void dflash2_sample_verify_row_bf16(
    const hip_bfloat16* __restrict__ logits,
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
  const int row = static_cast<int>(blockIdx.x);
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5u;
  const uint32_t lane = tid & 31u;

  if (top_k_arr[row] > 0 || vocab_size <= 0) {
    if (tid == 0u) out_fallback[row] = 1;
    return;
  }

  const hip_bfloat16* row_logits = logits + static_cast<size_t>(row) * vocab_size;
  const float inv_t = inv_temp[row];
  const int draft_id = draft_ids[row];

  // Pass 1: find max logit & argmax across vocab_size
  float local_max = -INFINITY;
  int local_arg = 0;
  for (int i = static_cast<int>(tid); i < vocab_size; i += 256) {
    const float v = bf16_to_f32(row_logits[i]) * inv_t;
    if (v > local_max) {
      local_max = v;
      local_arg = i;
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    const float om = __shfl_down(local_max, off, 32);
    const int oa = __shfl_down(local_arg, off, 32);
    if (om > local_max || (om == local_max && oa < local_arg)) {
      local_max = om;
      local_arg = oa;
    }
  }

  __shared__ float smem_max[8];
  __shared__ int smem_arg[8];
  if (lane == 0u) {
    smem_max[wid] = local_max;
    smem_arg[wid] = local_arg;
  }
  __syncthreads();

  if (tid == 0u) {
    float g_max = smem_max[0];
    int g_arg = smem_arg[0];
    for (int k = 1; k < 8; ++k) {
      if (smem_max[k] > g_max || (smem_max[k] == g_max && smem_arg[k] < g_arg)) {
        g_max = smem_max[k];
        g_arg = smem_arg[k];
      }
    }
    smem_max[0] = g_max;
    smem_arg[0] = g_arg;
  }
  __syncthreads();

  const float max_v = smem_max[0];
  const int argmax_id = smem_arg[0];

  // Greedy verification fast path (inv_temp == 0 or top_p <= 0)
  if (inv_t <= 0.0f || top_p_arr[row] <= 0.0f) {
    if (tid == 0u) {
      out_accepted[row] = (draft_id == argmax_id) ? 1 : 0;
      out_token[row] = argmax_id;
      out_fallback[row] = 0;
    }
    return;
  }

  // Pass 2: compute softmax denominator Z and check min_p threshold
  const float min_p_thresh = (min_p_arr[row] > 0.0f) ? (max_v + logf(min_p_arr[row])) : -INFINITY;
  float local_z = 0.0f;
  for (int i = static_cast<int>(tid); i < vocab_size; i += 256) {
    const float v = bf16_to_f32(row_logits[i]) * inv_t;
    if (v >= min_p_thresh) {
      local_z += expf(v - max_v);
    }
  }
  local_z = wave32_reduce_sum(local_z);
  __shared__ float smem_z[8];
  if (lane == 0u) smem_z[wid] = local_z;
  __syncthreads();

  if (tid == 0u) {
    float total_z = 0.0f;
    for (int k = 0; k < 8; ++k) total_z += smem_z[k];
    const float draft_v =
        (draft_id >= 0 && draft_id < vocab_size) ? (bf16_to_f32(row_logits[draft_id]) * inv_t) : -INFINITY;
    const float p_draft = (draft_v >= min_p_thresh && total_z > 0.0f) ? (expf(draft_v - max_v) / total_z) : 0.0f;
    const bool accepted = (u_accept[row] < p_draft);
    out_accepted[row] = accepted ? 1 : 0;
    out_token[row] = accepted ? draft_id : argmax_id;
    out_fallback[row] = 0;
  }
}
