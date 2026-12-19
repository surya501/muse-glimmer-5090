# Blackwell (`sm_120a`) CUDA Kernel Architecture (`muse_kernels.cuh`)

Hitting **>6,300 tok/s** on a single RTX 5090 (32 GiB GDDR7, `sm_120a`) with a 30B-parameter target model (`52` layers, `D_MODEL = 6656`, `D_MLP = 19968`, `VOCAB_SIZE = 202048`) and a 5-layer DFlash-2 draft assistant requires eliminating three classic inference bottlenecks simultaneously: **CPU launch latency**, **BF16 HBM round trips between Tensor Core GEMMs**, and **wasted verification FLOPs on low-confidence draft suffixes**. The kernels in [`muse_kernels.cuh`](muse_kernels.cuh) solve all three through a **3-Graph CUDA execution pipeline**, **fused on-GPU NVFP4 quantization with `128×4` swizzled block scales**, **zero-SMEM warp-per-head GQA**, and **DSpark confidence-gated ragged verification**.

## 1. The 3-Graph Decode Pipeline

During `Engine::capture_graphs()`, the entire speculative decode loop is compiled into **three persistent CUDA Graphs** (`CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL`), leaving zero per-layer CPU dispatch overhead and zero runtime device allocations in steady state:

```text
Host H2D (d_pos_per_req, d_anchor_ids, d_blk_ids)
  │
  ▼
[Graph 1: exec_draft]  DFlash-2 5L + LM Head + 2-Stage Top-16 + CandidateSelector (M = B × K_blk)
  │
  ▼  (DSpark mode: D2H draft_ids & surv_probs → Top-K Survival Planner → H2D d_rag_{tok,req,pos})
[Graph 2: exec_verify] Target 52L (M = T_verify, e.g. 256) + 5-Layer Hidden Capture + Exact Argmax
  │
  ▼  (D2H verify_ids → Greedy Acceptance Match → H2D d_ctx_{req,pos} with -1 for rejected/pad)
[Graph 3: exec_ctx]    Batched Context KV Update (fc + hidden_norm + 5L K/V + Ragged Scatter, ~0.23 ms)
```

1. **Graph 1 — Draft + Selector (`exec_draft`)**: Runs NVFP4 embedding lookup over `B × K_blk` slots (anchor token at local slot `0`, `MASK_TOK_ID = 201818` at slots `1..K_blk-1`), executes 5 DFlash-2 layers (dynamic grouped depthwise conv → fused QKV + RoPE → non-causal cross-attention over target context KV + draft block → grouped conv → SwiGLU MLP + grouped conv), projects through the shared NVFP4 LM head (`202048 × 6656`), extracts exact Top-16 candidates per slot in two split-V stages, and runs the rank-256 `CandidateSelector` walk (`B` parallel CTAs) to emit `d_draft_ids` and (under DSpark) cumulative survival probabilities `d_surv_probs`.
2. **Graph 2 — Target Verify (`exec_verify`)**: Runs the full 52-layer Muse-Glimmer-1.5-30B target over `T_verify` tokens (`B × K_blk` in fixed mode, or a fixed `align16(budget)` such as `T = 256` in DSpark ragged mode). Inside the captured graph, `cudaMemcpy2DAsync` snapshots the residual stream at `CAPTURE_IDS = [1, 13, 25, 37, 49]` into `buf_capture[T_verify, 5 × 6656]` without stalling the stream. The graph finishes with the NVFP4 LM head and exact vocabulary argmax (`dflash2_argmax_batch_bf16`) into `d_verify_ids`.
3. **Graph 3 — Batched Context KV Update (`exec_ctx`, `~0.23 ms`)**: After host-side acceptance matching writes `d_ctx_req` and `d_ctx_pos` (marking rejected and padding slots as `-1`), a single CUDA Graph launch dynamically quantizes all `T_verify` captured rows (`33280` cols), projects `d_fc` (`33280 → 6656`) + `hidden_norm`, quantizes once, and runs all 5 draft `k_proj`/`v_proj` layers (`6656 → 1024`) followed by `dflash2_qk_norm_rope_ragged_write_bf16`, which scatters **only accepted tokens** into `d_kcache`/`d_vcache`.

**Cold Multi-Layer cuBLASLt Autotuning (`CublasLtNvfp4Engine::tune_plan`)**: Before prefill or graph capture, the engine runs cold autotuning of every steady-state NVFP4 GEMM shape `(M_pad, N, K)` across real multi-layer weights (8 target layers / 5 draft layers). For each shape, `cublasLtMatmulAlgoGetHeuristic` returns up to 16 Blackwell algorithms, each timed end-to-end with CUDA events (`cudaEventElapsedTime`) using a 32 MiB workspace so untuned heuristic `#0` plans never shadow optimal `sm_120a` Tensor Core kernels.

## 2. NVFP4 (`e2m1` + UE4M3) Memory & Compute Pipeline

All major projections run natively on Blackwell FP4 Tensor Cores via `cublasLtMatmul` with `CUDA_R_4F_E2M1` inputs, `CUBLAS_COMPUTE_32F` accumulation, `CUDA_R_16BF` output, and `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3` (one FP8 E4M3 scale per 16 elements) plus per-tensor FP32 `weight_scale_2` passed as `alpha`:

- **Load-Time Weight Fusion & Ratio Folding (`../src/weights.rs`)**: Target `q_proj`, `k_proj`, `v_proj`, and `gate_proj` are concatenated at load time into a single `[8704, 6656]` NVFP4 matrix (`qkvg_proj`), and `mlp.gate_proj` + `mlp.up_proj` into `[39936, 6656]` (`mlp_gu_proj`). Because fused sub-matrices share a single `alpha = s2[0]` in cuBLASLt, the per-tensor scale ratios `s_v_ratio = s2_v / s2_q`, `s_gate_ratio = s2_gate / s2_q`, and `s_up_ratio = s2_up / s2_gate` are folded into the downstream unpack and SwiGLU kernels at zero extra memory cost.
- **`128×4` Swizzled Block Scales (Zero Transpose Overhead)**: Blackwell `VEC16_UE4M3` Tensor Cores expect FP8 scales tiled in `128×4` swizzled 512-byte blocks:
  ```text
  swz_off(r, c) = ((r >> 7) * (S_pad >> 2) + (c >> 2)) * 512
                + ((r & 127) & 31) * 16 + ((r & 127) >> 5) * 4 + (c & 3)
  ```
  Weight scales are pre-swizzled once on load (`host_swizzle_128x4_off`). Activation quantizers emit scales directly into this swizzled layout on-GPU — clamping `amax / 6.0` to `[1/512, 448]`, converting via native `__nv_cvt_float_to_fp8(..., __NV_E4M3)` and `__nv_cvt_float2_to_fp4x2(..., __NV_E2M1)` (`cvt.rn.satfinite.e2m1x2.f32`), writing 8 packed FP4 bytes per thread via a single 64-bit `uint2` store, and zero-padding rows `r >= M` up to `M_pad = align16(M)`.
- **Fused `SwiGLU + NVFP4 Quant` (`dflash2_silu_mul_quant_nvfp4_swizzled_sm120`)**: Each thread owns one exact 16-element micro-block of `Y_gu[M, 2 × 19968]`, computes `silu(g * s_gate) * (u * s_up)` in registers, finds the 16-element `amax`, and writes packed FP4 + swizzled E4M3 scales directly for `mlp_down`. This eliminates both the `[M, 19968]` BF16 intermediate write/read and a separate quantization kernel launch on every layer.
- **Fused `Post-Norm + Residual + Pre-Norm + NVFP4 Quant` (`muse_target_fused_post_pre_quant_nvfp4_sm120`)**: Launches **416 threads per CTA** (13 warps, so 1 thread = 1 exact 16-element NVFP4 group for `D_MODEL = 6656`), using separate `s_w_post[13]` and `s_w_next[13]` shared-memory warp-reduction arrays. In a single kernel pass, each CTA computes post-sublayer centered RMSNorm (`1 + post_w`), updates `residual` in-place, computes the next sublayer's pre-norm (`1 + next_w` or `t_norm` with `weight_offset = 0.0` on layer 51), and emits packed NVFP4 + `128×4` swizzled scales directly into `buf_x_fp4`/`buf_x_scale_swz`. This collapses **3 kernels into 1** twice per layer — eliminating **208 kernel launches** and **2× `[T_verify, 6656]` BF16 HBM round trips** per 52-layer target pass.

## 3. Attention, KV-Cache & DFlash-2 Convolution Kernels

- **Fused `QKV + Gate Unpack + QK-RMSNorm + RoPE + KV Cache Write`**: Both contiguous (`muse_target_fused_qkvg_rope_write_batched_bf16`) and ragged (`..._ragged_bf16`) variants launch Grid `(66, M)` × `128` threads/CTA over the single `[M, 8704]` `qkvg_proj` output:
  - Blocks `0..31`: weightless per-head RMSNorm scaled by `QK_SCALE = 3.87`, NeoX half-split RoPE (`theta = 500000.0`, active on SWA layers), write to `Q_out`.
  - Blocks `32..33`: weightless K RMSNorm + RoPE, write K and `V * s_v_ratio` into power-of-2 ring-buffered KV cache slots (`pos & (max_cache_len - 1)`).
  - Blocks `34..65`: unpack and scale the attention output gate (`* s_gate_ratio`) into `Gate_out`.
  - In the ragged variant, padding slots (`ragged_req_id[t] < 0`) return immediately so KV cache memory is never corrupted.
- **Zero-SMEM Vectorized `uint2` / `exp2f` Gated GQA**: `muse_target_causal_gqa_gated_{bf16,batched_bf16,ragged_bf16}` implements 16:1 GQA (`32` Q heads / `2` KV heads, `HEAD_DIM = 128`) with Grid `(32, M)` and **Block `32` (1 warp per head, 4 dims/lane, zero shared memory, zero `__syncthreads()`)**:
  - Loads Q, K, V, and Gate in 64-bit `uint2` transactions (`2 × __nv_bfloat162`).
  - Pre-multiplies Q by `(1 / sqrt(128)) * log2(e)` so the inner online-softmax loop uses single-cycle hardware `exp2f` instead of `expf`.
  - Reduces QK dot products across the warp via 5-step `__shfl_xor_sync` butterfly.
  - Enforces **Sliding Window Attention (`W = 2048`)** on 3 of every 4 layers (`(l % 4) != 3`, 39 SWA layers) and full causal attention on every 4th layer (13 full-attention layers).
  - Fuses the output sigmoid gate `(o * inv_l) / (1.0f + __expf(-g))` directly before the final `uint2` store.
- **DFlash-2 Non-Causal Cross-Attention & Dynamic Grouped Convolution**:
  - `dflash2_noncausal_gqa_attn_batched_bf16` (4:1 GQA: `32` Q / `8` KV heads) uses the same zero-SMEM 1-warp/head `uint2` + `exp2f` kernel to attend non-causally over both the request's target-derived context KV (`d_kcache`/`d_vcache`, built from `CAPTURE_IDS = [1, 13, 25, 37, 49]`) and the entire `K_blk` draft block (`K_blk`/`V_blk`) in a single online-softmax pass.
  - `dflash2_grouped_conv_batched_bf16` applies a 2-tap dynamic grouped depthwise convolution (`CONV_GROUPS = 416`, 16 channels/group) before (`side = 0`) and after (`side = 1`) both Attention and MLP in all 5 draft layers. Per-token modulation weights (`[M, 1664]` from a BF16 cuBLAS GEMM) are added to `base_kernel`, and `local_t = t % K_blk` gates the `t - 1` tap so requests remain strictly isolated across batch boundaries.

## 4. DSpark Confidence-Gated Ragged Verification

In naive batched speculative decoding, verifying a fixed `K_blk` tokens for every stream wastes target compute on low-probability draft tails. DSpark keeps target GEMM dimensions **static and CUDA-Graphable** (`T_verify = 256`) while dynamically reallocating verification slots across streams each round:

1. **2-Stage Split-V Exact Top-16 + Softcap**: `dflash2_topk16_stage1_bf16` splits the `202048`-entry vocabulary into `32` chunks per slot (`32 × M` CTAs for high SM occupancy), emitting 512 partial candidates per slot; `dflash2_topk16_stage2_f32` merges the exact Top-16 and applies `SOFTCAP * tanhf((v * OUT_MUL) / SOFTCAP)` (`SOFTCAP = 20.0`, `OUT_MUL = 0.196116...`).
2. **Selector Walk + Cumulative Survival Probabilities (`dflash2_selector_walk_dspark_batched_bf16`)**: Launches `B` CTAs × `256` threads. Starting from `d_anchor_ids[b]` (assigned mandatory survival `2.0`), each block walks `e = 0..K_blk-2`, scoring the 16 candidates via `cand_logits + <pred_codebook[prev] ⊙ proj_h, succ_codebook[cand]>` (rank-256 dot product via warp shuffle), and updates `surv[e+1] = surv[e] * softmax(scores)[best_c]`.
3. **O(B × K_blk) Ragged Packing & Scatter Commit**: On the host, `Engine::decode()` / `step_serve_round()` reserves 1 mandatory anchor slot per active request, partitions the remaining `extra_budget = T_verify - active_cnt` highest-survival tokens across all requests via `select_nth_unstable_by`, and packs each request's variable-length prefix contiguously into `d_rag_tok`, `d_rag_req`, and `d_rag_pos` (unused slots filled with `req = -1`). `exec_verify` then runs the 52-layer target at full `T_verify` Tensor Core density, and `exec_ctx` scatters only the accepted tokens back into `d_kcache`/`d_vcache` via `d_ctx_req` and `d_ctx_pos` in `~0.23 ms`.

## 5. Complete 23-Kernel Reference (`muse_kernels.cuh`)

All 23 kernels are compiled ahead-of-time with `nvcc -ptx -O3 -arch=sm_120a -x cu` and embedded into the binary.

| Stage | Kernel Name | Grid / Block | Fusion & Hardware Optimization |
| :--- | :--- | :--- | :--- |
| **Embedding, Norm & NVFP4 Quant** | `muse_embed_nvfp4_batch_bf16` | `(⌈D/256⌉, M)` / `256` | On-the-fly W4A16 NVFP4 (`e2m1` + E4M3 + `s2`) embedding dequant, 2 cols/thread (`__nv_bfloat162` store). |
| | `dflash2_rmsnorm_bf16` | `(M)` / `256` | Plain RMSNorm with optional fused in-place residual add (`residual += x`) for DFlash-2 & `hidden_norm`. |
| | `muse_target_centered_rmsnorm_bf16` | `(M)` / `256` | Centered `(w + offset)` or weightless RMSNorm for target prefill/embedding & final norm. |
| | `muse_target_post_norm_res_add_bf16` | `(M)` / `256` | Fused post-sublayer centered RMSNorm `(1 + post_w)` + residual add (used on prefill final layer). |
| | `dflash2_quant_act_nvfp4_swizzled_sm120` | `(⌈K/4096⌉, M_pad)` / `256` | Zero-SMEM BF16→NVFP4 quantizer; native `e2m1x2` + `128×4` swizzled E4M3 scales + `uint2` store + `M_pad` zero-pad. |
| | `dflash2_silu_mul_quant_nvfp4_swizzled_sm120` | `(⌈D_mlp/4096⌉, M_pad)` / `256` | Fuses `SiLU(gate * s_gate) * (up * s_up)` with direct NVFP4 + `128×4` swizzled scale emission; zero BF16 intermediate. |
| | `muse_target_fused_post_pre_quant_nvfp4_sm120` | `(M_pad)` / `416` | 13-warp (`D=6656`) megakernel fusing post-norm + residual add + next pre-norm + NVFP4 swizzled quant (3 kernels → 1). |
| **Target Attention & Output (Prefill & Fixed)** | `muse_target_fused_qkvg_rope_write_bf16` | `(66, M)` / `128` | Single-stream prefill unpack of `[Q, K, V, Gate]`, weightless QK-norm (`×3.87`), NeoX RoPE, ring-buffer KV write. |
| | `muse_target_causal_gqa_gated_bf16` | `(32, M)` / `32` | Single-stream prefill 16:1 GQA; 1 warp/head, zero SMEM, `uint2` loads, `exp2f` softmax, SWA (`W=2048`), fused sigmoid gate. |
| | `muse_target_fused_qkvg_rope_write_batched_bf16` | `(66, B·K)` / `128` | Fixed-batch decode QKV+Gate unpack + QK-norm + RoPE + per-request KV cache write (`d_pos_per_req`). |
| | `muse_target_causal_gqa_gated_batched_bf16` | `(32, B·K)` / `256` | Fixed-batch decode 16:1 GQA; 8-warp cooperative Split-KV, `uint2` + `exp2f` + SWA/full attention + fused sigmoid gate. |
| | `dflash2_argmax_batch_bf16` | `(M)` / `256` | Warp-shuffle + shared-memory exact vocabulary argmax (`V = 202048`) for target verification. |
| **DFlash-2 Draft, Top-K & Selector** | `dflash2_qk_norm_rope_bf16` | `(8, M)` / `128` | Prefill per-head K RMSNorm + NeoX RoPE + ring-buffer KV write into draft context cache. |
| | `dflash2_grouped_conv_batched_bf16` | `(⌈D/256⌉, B·K)` / `256` | Batched 2-tap dynamic grouped depthwise conv (`416` groups), request-isolated via `local_t = t % K_blk`. |
| | `dflash2_fused_qkv_norm_rope_batched_bf16` | `(48, B·K)` / `128` | Batched draft unpack of `[Q(32), K(8), V(8)]` + learned QK RMSNorm + NeoX RoPE + `s_v_ratio` scaling. |
| | `dflash2_noncausal_gqa_attn_batched_bf16` | `(32, B·K)` / `256` | Batched 4:1 GQA cross-attention over cached target context KV + non-causal `K_blk` draft block; 8-warp Split-KV, `uint2` + `exp2f`. |
| | `dflash2_topk16_stage1_bf16` | `(32, M)` / `256` | Split-V Stage 1: 32 vocab chunks/slot extract 512 partial Top-16 candidates per slot at high SM occupancy. |
| | `dflash2_topk16_stage2_f32` | `(M)` / `256` | Split-V Stage 2: merges 512 partial candidates into exact Top-16 and applies `OUT_MUL` + `tanh` softcap (`20.0`). |
| | `dflash2_selector_greedy_walk_batched_bf16` | `(B)` / `256` | Fixed-batch rank-256 `CandidateSelector` greedy walk over Top-16 candidates across `B` parallel streams. |
| | `dflash2_selector_walk_dspark_batched_bf16` | `(B)` / `256` | DSpark `CandidateSelector` walk emitting both `draft_ids` and cumulative conditional survival probabilities `surv_probs`. |
| **DSpark Ragged Verify & Ctx KV** | `muse_target_fused_qkvg_rope_write_ragged_bf16` | `(66, T)` / `128` | Ragged QKV+Gate unpack + QK-norm + RoPE + KV write indexed by `(d_rag_req[t], d_rag_pos[t])`; skips `b < 0` padding. |
| | `muse_target_causal_gqa_gated_ragged_bf16` | `(32, T)` / `256` | Ragged 16:1 GQA (8-warp Split-KV, `uint2` + `exp2f` + SWA + sigmoid gate) indexed by `(d_rag_req[t], d_rag_pos[t])`; zeroes `b < 0` outputs. |
| | `dflash2_qk_norm_rope_ragged_write_bf16` | `(8, T)` / `128` | Batched context KV K-norm + RoPE + ragged scatter into `d_kcache`/`d_vcache` for accepted tokens (`d_ctx_req[t] >= 0`). |
