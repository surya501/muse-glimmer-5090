# muse-glimmer-5090

[![Release](https://img.shields.io/github/v/release/surya501/muse-glimmer-5090)](https://github.com/surya501/muse-glimmer-5090/releases)
[![Build](https://github.com/surya501/muse-glimmer-5090/actions/workflows/release.yml/badge.svg)](https://github.com/surya501/muse-glimmer-5090/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/Model-Muse--Glimmer--1.5--30B--NVFP4-yellow)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)

High-performance **NVIDIA Blackwell (`sm_120a` / `sm_121a`) CUDA kernels** and **DSpark** speculative decoding for Meta's **[Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)** paired with its **[DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)** on a single **RTX 5090** (or **DGX Spark GB10**).

- **4.0 MB standalone binary, zero `nvcc` / `hipcc` required:** Precompiled Blackwell PTX (`sm_120a` + `sm_121a`) and an experimental **18 KB** AMD RDNA 4 (`gfx1201`) HSACO kernel bundle for **AMD Radeon AI PRO R9700 (32 GB)** (loaded dynamically via `dlopen("libamdhip64.so")`) are embedded directly in the binary — no Python, no PyTorch, and no GPU toolkit required to build or run.
- **Fast direct safetensors loading:** Streams Meta's raw Hugging Face `.safetensors` (`16.37 GiB` Target + Draft) straight to GPU with zero offline conversion (**0.99 s** warm page cache at `18.3 GB/s`; NVMe-bound on cold boot).
- **5,381–6,378 tok/s aggregate at `B=80`** (via DSpark confidence-gated ragged verification), **255.0 tok/s** single-user code (`1024 tok`, `MeanAcc 3.88`), **514.9 tok/s avg (`736.3 tok/s` peak)** on chat-templated code, and **15,743 tok/s** lossless BF16 FlashAttention-2 prefill at `pp8192` on RTX 5090.

![RTX 5090 DSpark Scaling & Telemetry](assets/benchmarks.svg)

## Model & Algorithm Overview

- **[Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)** (released by [Meta Models](https://huggingface.co/meta-models) under Apache 2.0) is a dense ~30B-parameter causal transformer tuned for coding, agentic workflows, and long context, quantization-aware-trained in native **NVFP4** (`e2m1` weights + E4M3 micro-block scales) for NVIDIA Blackwell Tensor Cores.
- **[DFlash-2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)** is a 5-layer speculative drafter conditioned on intermediate target hidden states that predicts a block of `K` candidate tokens in parallel each round.
- **DSpark** is a confidence-gated ragged verification scheduler on top of DFlash-2: instead of verifying all `B × K` draft tokens in a large batch, it ranks per-token survival probabilities and packs variable-length prefixes across all `B` concurrent users into a fixed hardware-optimal token budget `T` (e.g., `B = 80, K = 6, T = 256`).

## CUDA Performance Highlights

All 23 custom-fused **`sm_120a` CUDA kernels** live in [`csrc/muse_kernels.cuh`](csrc/muse_kernels.cuh) — see **[`csrc/README.md`](csrc/README.md)** for the full deep-dive architecture, swizzle formulas, and 23-kernel reference table:

- **RAII 3-Graph CUDA Graph Pipeline**: Draft (5-layer DFlash-2 + Top-16 + Selector), Target Verify (52-layer Muse-Glimmer + exact `hidden_states[id+1]` 5-layer target taps), and Batched Context KV Update (`0.23 ms`) execute as RAII-managed, shape-keyed CUDA Graphs with cuBLAS pre-capture warmup and `MUSE_CUDA_GRAPH=0` opt-out.
- **5 Fused Draft Kernels (`-27` launches/round) & Best-Effort L2 Persistence**: Fused Draft embedding+RMSNorm, grouped-conv+NVFP4-quant, fused QKV norm+RoPE, non-causal GQA+NVFP4-quant, and grouped-conv+residual+RMSNorm cut 27 kernel launches per round, paired with best-effort L2 cache persistence on the hot Draft KV region.
- **Hybrid Lossless `W4A16_NVFP4` & ModelOpt Static Input Scales**: Low-batch `M <= 32` runs route `self_attn.o_proj` through a lossless BF16-activation `W4A16_NVFP4` split-K kernel (default on, configurable via `MUSE_W4A16_MASK`), while `M > 32` stays on `cuBLASLt` `W4A4` with ModelOpt static `input_scale` applied across all 156 Target MLP layers and fused `SwiGLU + NVFP4 Quant` / 13-warp `Post-Norm + Residual + Pre-Norm + NVFP4 Quant` megakernels.
- **Lossless BF16 Tensor Core FlashAttention-2 Prefill & 8-Warp Cooperative Decode GQA**: Prefill uses BF16 Tensor Core FlashAttention-2 (**16,101 tok/s** at `pp2048` — `2.1×` faster — and **15,743 tok/s** at `pp8192`, **14,522 tok/s** at `pp16384` in 100% lossless BF16), while decode splits KV positions across 8 warps/CTA (`256` threads) with `uint2` wide loads + single-cycle `exp2f` online softmax.
- **DSpark Confidence-Gated Ragged Verification**: Packs variable-length high-survival draft prefixes into a static `T = 256` NVFP4 GEMM budget (**85.4%** verify efficiency at `B = 80`) and scatters accepted tokens back into draft KV caches in `0.23 ms`.
- **Zero-`nvcc` Host Binary**: A thin Rust launcher (`4.0 MB`) embeds the LZMA2-compressed `sm_120a` + `sm_121a` PTX (`kernels/muse_sm120a.ptx.xz`, **30.8 KB**) plus an experimental `gfx1201` HSACO bundle (`kernels/muse_gfx1201.hsaco.xz`, **18 KB**) for **AMD Radeon AI PRO R9700 (32 GB)** and `dlopen`s CUDA/cuBLAS/cuBLASLt (or `libamdhip64.so` on ROCm) at runtime. Target (`14.59 GiB`) + Draft (`1.78 GiB`) require `>= 30 GiB` memory (**RTX 5090**, **DGX Spark GB10**, or **Radeon AI PRO R9700**).

## Live RTX 5090 Benchmarks

Measured on a single **NVIDIA GeForce RTX 5090 (32 GiB GDDR7, Linux x86_64, CUDA 13.x)** with lossless **BF16 KV cache** (`16.37 GiB` raw safetensors: `0.99 s` warm page-cache load at `18.3 GB/s`, NVMe-bound cold) on greedy Python coding prompts (`max_new = 256`, except `B = 5` at `max_new = 64`):

| Operating Point | Mode | Users (`B`) | Draft (`K`) | Verify Budget (`T`) | Mean Acc / Verified (Eff) | Avg Round (Draft / Verify / Ctx) | Aggregate Throughput | Per-User Speed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1-User Prose (`bench`, 1K) | Fixed-K | 1 | 16 | 16 | 1.72 / 16.0 (11%) | 15.67 ms (2.15 / 13.37 / 0.15) | **109.7 tok/s** | **109.7 tok/s** |
| 1-User Reasoning (`bench`, 1K) | Fixed-K | 1 | 16 | 16 | 3.95 / 16.0 (25%) | 15.53 ms (2.14 / 13.24 / 0.15) | **254.3 tok/s** | **254.3 tok/s** |
| 1-User Code (`bench`, 1K) | Fixed-K | 1 | 16 | 16 | 3.88 / 16.0 (24%) | — | **255.0 tok/s** | **255.0 tok/s** |
| 4-User Tutorial (`tutorial_c4`) | DSpark | 4 | 16 | 48 | — | — | **619.4 tok/s** | **154.9 tok/s** |
| 4-User Code (`bench`) | DSpark | 4 | 16 | 48 | 3.94 / 13.59 (29%) | 16.70 ms (2.58 / 13.96 / 0.16) | **652.7 tok/s** | **163.2 tok/s** |
| Small Batch (`bench`) | Fixed-K | 5 | 6 | 30 | 4.04 / 6.00 (67%) | 14.88 ms (2.11 / 12.61 / 0.16) | **1,176.3 tok/s** | **235.3 tok/s** |
| Interactive (`bench`) | DSpark | 8 | 16 | 64 | 5.06 / 9.78 (52%) | 17.58 ms | **1,819.3 tok/s** | **227.4 tok/s** |
| Balanced (`bench`) | DSpark | 16 | 16 | 128 | 4.99 / 10.42 (48%) | 20.60 ms | **2,684.7 tok/s** | **167.8 tok/s** |
| **Peak Throughput (`bench`)** | **DSpark** | **80** | **6** | **256** | **3.15 / 3.69 (85.4%)** | **31.28 ms (7.90 / 23.16 / 0.23)** | **5,381–6,378 tok/s** | **67.3–79.7 tok/s** |

### Prefill Throughput (`B = 1`, Lossless BF16 Tensor Core FlashAttention-2 + 5-Layer Draft Context KV)

| Prompt Length | Latency | Prefill Throughput |
|---|---:|---:|
| `pp512` | 46 ms | **11,119 tok/s** |
| `pp2048` | 127 ms (`2.2×` faster) | **16,101 tok/s** |
| `pp8192` | 520 ms | **15,743 tok/s** |
| `pp16384` | 1.13 s | **14,522 tok/s** |

### Quality & Long-Context Verification

Measured against live `muse-glimmer-5090 serve` (greedy decoding, `reasoning_effort: "none"`, lossless BF16 KV cache):

- **Chat-Templated Code & JSON**: **514.9 tok/s avg** (**736.3 tok/s peak**) on **6 / 6** Python code generation (AST + unit tests) and **452.6 tok/s avg** (**621.9 tok/s peak**) on **6 / 6** strict JSON output (`42.6 ms` median TTFT).
- **Long-Context NIAH (`6 / 6`)**: 100% needle recall across `2,060`-token and `3,511`-token prompts, exercising `>2048` sliding-window attention (SWA) ring-buffer wraparound.

### Key Takeaways

- **Interactive vs. Batch Scaling**: Up to `B = 8`, per-user speed stays virtually flat (`227–255 tok/s per user`), delivering **1,819 tok/s** aggregate at full interactive latency. Scaling to `B = 80, K = 6, T = 256` multiplies total throughput to **6,377.8 tok/s** while sustaining **79.7 tok/s per user**.
- **Why DSpark `T = 256` Wins**: Rather than verifying all `80 × 6 = 480` draft tokens, DSpark packs only high-survival prefixes into a `256`-token NVFP4 GEMM budget — pushing verification efficiency from `22–52%` up to **85.4%** while keeping batched Context KV updates at **0.23 ms** inside a CUDA Graph.
- **Prompt Sensitivity**: Speculative throughput scales linearly with mean accepted tokens per round (`MeanAcc`). Typical Python coding prompts average `3.3–5.1` accepted tokens/round; highly structured or boilerplate completions exceed **400 tok/s** at `B = 1` (~4.5× over non-speculative `B = 1` decoding).

## Requirements

- **OS**: Linux `x86_64` (RTX 5090) or Linux `aarch64` (DGX Spark)
- **GPU**: NVIDIA GeForce RTX 5090 (`sm_120`, 32 GiB VRAM) or NVIDIA DGX Spark GB10 (`sm_121`, 128 GB unified memory)
- **Driver / Runtime**: NVIDIA Linux driver `>= 570.x` with CUDA `12.8+` or `13.x` runtime libraries (`libcuda.so.1`, `libcudart.so`, `libcublas.so`, `libcublasLt.so`)
- **Build (if compiling from source)**: Rust `1.80+` (no `nvcc` or CUDA headers required unless modifying `csrc/muse_kernels.cuh`)
- **Optional BO sweep**: [`uv`](https://docs.astral.sh/uv/) (installs `numpy` + `scipy` automatically via PEP 723 metadata)

## Quick Start

### 1. Download the Models

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir ./models/Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant
```

### 2. Get the Binary (Release Tarball or Build from Source)

Download the prebuilt `muse-glimmer-5090-v*-linux-x86_64.tar.gz` from GitHub Releases, or build locally:

```bash
cargo build --release --locked
# Or tune host code for your local CPU (AVX2 / AVX-512):
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked
```

### 3. Modify & Recompile the CUDA Kernels (Optional)

If you hack on [`csrc/muse_kernels.cuh`](csrc/muse_kernels.cuh), recompile the embedded `sm_120a` PTX (requires CUDA 12.8+ / 13.x `nvcc`):

```bash
nvcc -ptx -O3 -arch=sm_120a -x cu csrc/muse_kernels.cuh -o /tmp/sm120a.ptx
sed 's/^\.version 9\.[0-9]/.version 8.7/' /tmp/sm120a.ptx | xz -9e -c > kernels/muse_sm120a.ptx.xz
cargo build --release --locked
```

### DGX Spark (GB10 / `sm_121a`)

Both `sm_120a` (RTX 5090) and `sm_121a` (DGX Spark GB10) PTX modules are embedded in the binary and selected automatically at startup — no `nvcc` required on either GPU. Just build natively on Grace (`aarch64`) with `cargo build --release` and run normally (or override with `MUSE_PTX_PATH=/path/to/custom.ptx` if hacking on `csrc/muse_kernels.cuh`).

DGX Spark's 128 GB unified memory leaves substantial headroom for larger `--cache-cap` lossless BF16 KV caches *(note: DGX Spark `sm_121a` support has not yet been benchmarked on physical GB10 hardware)*.

### AMD Radeon AI PRO R9700 (`gfx1201`, Experimental)

![AMD Radeon AI PRO R9700 Kernel Benchmarks](assets/benchmarks_amd_r9700.svg)

The same standalone binary embeds **18 KB** of LZMA2-compressed `gfx1201` HSACO kernels ([`csrc/muse_kernels_gfx1201.hip`](csrc/muse_kernels_gfx1201.hip)) and loads `libamdhip64.so` dynamically via `dlopen` (zero link-time ROCm dependency; use `--backend <auto|cuda|rocm>` to control backend selection).

Verified on physical **AMD Radeon AI PRO R9700 (32 GB GDDR6, `608.9 GB/s` measured peak bandwidth, RDNA 4 Wave32)**:

| Kernel | Hardware Result (R9700 `gfx1201`) |
|---|---|
| Zero-LDS Swizzled W4A16 `v_wmma` GEMM (`mlp_down_swiz`, `SK=16`) | **474.4 GB/s** (**77.9%** of measured `608.9 GB/s` GDDR6) |
| Lossless BF16 Causal GQA Gated FlashAttention-2 (`S=2048..8192`) | **68.8–81.7 TFLOP/s** |
| GPU Non-Greedy Speculative Sampling (`16 rows, V=202048, T=0.8, top_p=0.9`) | **233.6 us/round** (deterministic, `0` fallback) |
| HIP Graph Capture & Replay | **Bitwise-exact** match with eager launch |

Run the live verification and benchmark suite on any R9700 host with ROCm installed (optionally overriding the embedded bundle via `--hsaco` or `MUSE_HSACO_PATH`):

```bash
./target/release/muse-glimmer-5090 rocm-bench
# Optional: select device or test a custom compiled .hsaco / .hsaco.xz
./target/release/muse-glimmer-5090 rocm-bench --device 0 --hsaco /path/to/muse_gfx1201.hsaco
```

*(Full end-to-end 30B `run`/`bench`/`serve` inference on ROCm is in progress; passing `--backend rocm` or running on a ROCm-only host directs you to `rocm-bench`.)*

### 4. Single-Stream Generation (`run`)

```bash
./target/release/muse-glimmer-5090 run \
  --target ./models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --prompt "def merge_sort(arr: list[int]) -> list[int]:" \
  --max-new 256 -k 16 --cache-cap 4096
```

### 5. OpenAI-Compatible HTTP & SSE Server (`serve`)

Starts a multi-user OpenAI-compatible server (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/health`, Prometheus `/metrics`) with chunked SSE streaming (`stream: true`), thinking levels (`"reasoning_effort": "none" | "low" | "medium" | "high" | "xhigh"` streamed via `reasoning_content`), native OpenAI tool / function calling (`tools`, `tool_calls`, `role: "tool"`), and live DSpark slot recycling across `B` concurrent users (defaults to `B = 8, K = 16, T = 64` for interactive ~227 tok/s per user; pass `-b 1 -k 16 -t 0` for single-user queued mode):

```bash
./target/release/muse-glimmer-5090 serve \
  --target ./models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --port 8000 -b 8 -k 16 -t 64 --cache-cap 4096
```

Example request (SSE streaming with `reasoning_effort` and usage stats) and Prometheus metrics:

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "muse-glimmer-1.5-30b-nvfp4",
    "messages": [{"role": "user", "content": "Write a Python binary search."}],
    "reasoning_effort": "low",
    "max_tokens": 256,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'

curl http://localhost:8000/metrics
```

### 6. Batched Benchmarks (`bench`)

```bash
./target/release/muse-glimmer-5090 bench \
  --target ./models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  -b 80 -k 6 -t 256 --prompts ./prompts.txt --max-new 256 --json
```

- `-t 0`: Fixed-`K` batched speculative decoding (verifies all `B × K` draft tokens).
- `-t <T>` (`T >= B`): DSpark confidence-gated ragged verification with token budget `T`.

### 7. Bayesian Optimization Sweep (`scripts/bo_sweep.py`)

`scripts/bo_sweep.py` is a self-contained PEP 723 `uv` script that searches over ~400 valid `(B, K, T)` configurations using a Gaussian Process with Expected Improvement (`GP-EI`) driven by `bench --json`. After a short initial exploration set, it adaptively targets the highest-throughput regions on your prompts and prints both the global peak and the Pareto frontier across per-user speed tiers (`>= 200 / 150 / 100 / 75 / 50 tok/s`):

```bash
uv run scripts/bo_sweep.py \
  --bin ./target/release/muse-glimmer-5090 \
  --target ./models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --prompts ./prompts.txt \
  --trials 22
```

### Troubleshooting Missing CUDA Libraries

Because CUDA libraries are loaded dynamically at runtime (`dlopen`), the binary searches standard loader paths, `$CUDA_HOME/lib64`, `/usr/local/cuda/lib64`, `/usr/lib/x86_64-linux-gnu`, and `/usr/lib64`. If `libcudart.so` or `libcublasLt.so` lives in a non-standard directory (such as a Python venv's `nvidia/cublas/lib`), set `LD_LIBRARY_PATH` or `CUDA_HOME`:

```bash
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

## Roadmap

This repo focuses on raw Blackwell CUDA kernel performance for a single model — **pull requests are very welcome!**

### 1. Engine & Hardware Kernels
- [x] **Dual Embedded Blackwell PTX**: `sm_120a` (RTX 5090) and `sm_121a` (DGX Spark) embedded as compressed PTX (`~4.0 MB` static binary, zero `nvcc`).
- [x] **Lossless BF16 FlashAttention-2 Prefill & SWA-2048 Ring KV**: `16,101 tok/s` at 2K, `14,522 tok/s` at 16K, and `256K` lossless BF16 context on 32 GB (`5.5×` less KV VRAM/token).
- [x] **Hybrid Precision & Launch Optimization**: ModelOpt static `input_scale` on all 156 Target MLPs, lossless `W4A16_NVFP4` on `self_attn.o_proj`, exact `hidden_states[id+1]` 5-layer taps, 5 fused Draft kernels, L2 cache persistence, shape-keyed RAII CUDA Graphs, and disk-backed `cuBLASLt` plan cache.
- [x] **AMD R9700 (`gfx1201`) Core Kernel Suite & `GpuBackend` / `rocm_ffi`**: Zero-LDS swizzled W4A16 `v_wmma` GEMM (`474.4 GB/s`), lossless BF16 FA2 (`68.8–81.7 TFLOP/s`), GPU sampling (`233.6 us`), HIP Graphs, and `18 KB` embedded `.hsaco.xz` (`muse-glimmer-5090 rocm-bench`).
- [ ] **Full End-to-End ROCm 30B Inference Loop**: Port remaining auxiliary/Draft kernels and wire `engine.rs` through `GpuBackend` for full `run`/`bench`/`serve` on R9700.
- [ ] **Physical DGX Spark (`sm_121a`) Hardware Benchmark**: Measure and tune end-to-end throughput on physical GB10 hardware.

### 2. Decoding & Sampling
- [x] **Greedy Speculative Decoding**: Fixed-K and DSpark confidence-gated ragged verification (`K=1 == K=16` bit-identical greedy equivalence).
- [x] **Live Non-Greedy Sampling**: `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, and `seed` via exact distribution-preserving Leviathan-Chen speculative rejection sampling (zero overhead on greedy `temperature == 0` fast path).
- [x] **GPU-Side Logit Warping & Sampling Kernel**: Exact on-GPU `temperature` / `top_p` / `min_p` Leviathan-Chen rejection sampling (`dflash2_sample_verify_row_bf16`, `12 B/row` D2H instead of `404 KB/row`, **+56.7%** faster non-greedy decode; automatic CPU fallback for `top_k` / penalties).
- [ ] **Grammar-Constrained Decoding (CFG / JSON-Schema Logit Masking)**: Hard token-level logit masking during decode for guaranteed schema/regex adherence.

### 3. Serving, Scheduling & Memory
- [x] **OpenAI-Compatible HTTP/SSE Server & Observability**: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/health`, Prometheus `/metrics`, live multi-user DSpark slot recycling, cancellation guards, and `X-Muse-Timings`.
- [ ] **Chunked Prefill**: Interleave long prompt prefills with active decodes so long prompts do not stall in-flight users.
- [x] **Multi-Bucket Active-User CUDA Graphs**: 16-bucket `GraphCache` automatically dispatches smaller `B=1/2/4/...` graphs when fewer users are active on a multi-user server (**+11%** faster solo-user latency on a `B=8` server).
- [ ] **Paged KV Cache & Prefix Caching (RadixAttention)**: Replace fixed per-user KV buffers with a paged KV allocator and prefix-tree reuse across shared system prompts and multi-turn chats.

### 4. Chat, Tooling & Multimodal
- [x] **Meta `chat_template.jinja` Parity**: Thinking levels (`reasoning_effort`), `reasoning_content` replay, `<|eom|>`, and `response_format` `json_schema` prompt formatting.
- [x] **Native OpenAI Tool / Function Calling**: `tools`, `tool_calls`, `role: "tool"` round-tripping, parallel calls, streaming `delta.tool_calls`, and schema coercion.
- [ ] **Vision Encoder (`vision_tower` + `vision_adapter`)**: Support multimodal image inputs.

## License

Code in this repository is licensed under the [MIT License](LICENSE). The Muse-Glimmer-1.5-30B-NVFP4 model weights are released by Meta under the Apache 2.0 License.
