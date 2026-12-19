# muse-glimmer-5090

[![Release](https://img.shields.io/github/v/release/surya501/muse-glimmer-5090)](https://github.com/surya501/muse-glimmer-5090/releases)
[![Build](https://github.com/surya501/muse-glimmer-5090/actions/workflows/release.yml/badge.svg)](https://github.com/surya501/muse-glimmer-5090/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Muse--Glimmer--1.5--30B--NVFP4-yellow)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)

High-performance **NVIDIA Blackwell (`sm_120a`) CUDA kernels** and **DSpark** speculative decoding for Meta's **[Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)** paired with its **[DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)** on a single **GeForce RTX 5090** — reaching **6,377.8 effective tok/s** aggregate (**79.7 tok/s/stream** across 80 concurrent streams) and **240–445 tok/s** single-stream.

## Model & Algorithm Overview

- **[Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)** (released by [Meta Models](https://huggingface.co/meta-models) under Apache 2.0) is a dense ~30B-parameter causal transformer tuned for coding, agentic workflows, and long context, quantization-aware-trained in native **NVFP4** (`e2m1` weights + E4M3 micro-block scales) for NVIDIA Blackwell Tensor Cores.
- **[DFlash-2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)** is a 5-layer speculative drafter conditioned on intermediate target hidden states that predicts a block of `K` candidate tokens in parallel each round.
- **DSpark** is a confidence-gated ragged verification scheduler on top of DFlash-2: instead of verifying all `B × K` draft tokens in a large batch, it ranks per-token survival probabilities and packs variable-length prefixes across all `B` concurrent streams into a fixed hardware-optimal token budget `T` (e.g., `B = 80, K = 6, T = 256`).

## CUDA Performance Highlights

All 23 custom-fused **`sm_120a` CUDA kernels** live in [`csrc/muse_kernels.cuh`](csrc/muse_kernels.cuh) — see **[`csrc/README.md`](csrc/README.md)** for the full deep-dive architecture, swizzle formulas, and 23-kernel reference table:

- **3-Graph Full CUDA Graph Pipeline**: Draft (5-layer DFlash-2 + Top-16 + Selector), Target Verify (52-layer Muse-Glimmer + 5-layer hidden capture), and Batched Context KV Update (`0.23 ms`) execute as persistent CUDA Graphs with zero per-layer CPU launch overhead.
- **Fused NVFP4 (`e2m1` + UE4M3) & `128×4` Swizzled Scales**: Fused `SwiGLU + NVFP4 Quant` and a 13-warp (`416`-thread) `Post-Norm + Residual + Pre-Norm + NVFP4 Quant` megakernel emit packed FP4 + `128×4` swizzled E4M3 scales directly for `cuBLASLt` Tensor Cores — eliminating 208 launches and 2× BF16 HBM round trips per 52-layer pass.
- **8-Warp Cooperative Split-KV Gated GQA**: Decode attention splits KV positions across 8 warps/CTA (`256` threads) with `uint2` wide loads + single-cycle `exp2f` online softmax (keeping 1K-token decode flat at **15.3–15.6 ms/step**), while prefill uses zero-SMEM 1-warp GQA (**11,674 tok/s** at `pp512`), paired with fused `QKV + Gate + QK-RMSNorm + RoPE + KV Write`.
- **DSpark Confidence-Gated Ragged Verification**: Packs variable-length high-survival draft prefixes into a static `T = 256` NVFP4 GEMM budget (**83.5%** verify efficiency) and scatters accepted tokens back into draft KV caches in `0.23 ms`.
- **Zero-`nvcc` Host Binary**: A thin Rust launcher (~`4 MB`) embeds the LZMA2-compressed `sm_120a` PTX (`kernels/muse_sm120a.ptx.xz`, **30.8 KB**) and `dlopen`s CUDA/cuBLAS/cuBLASLt at runtime. Target (`14.59 GiB`) + Draft (`1.78 GiB`) require `>= 30 GiB` memory (**RTX 5090** or **DGX Spark GB10**).

## Live RTX 5090 Benchmarks

Measured on a single **NVIDIA GeForce RTX 5090 (32 GiB GDDR7, Linux x86_64, CUDA 13.x)** (`14.59 GiB` Target + `1.78 GiB` Draft loaded in ~`3.4 s`) on greedy Python coding prompts (`max_new = 256`, except `B = 5` at `max_new = 64`):

| Operating Point | Mode | Batch (`B`) | Draft (`K`) | Verify Budget (`T`) | Mean Acc / Verified (Eff) | Avg Round (Draft / Verify / Ctx) | Aggregate Throughput | Per-Stream Speed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Single-Stream Prose (`bench`, 1K) | Fixed-K | 1 | 16 | 16 | 1.72 / 16.0 (11%) | 15.67 ms (2.15 / 13.37 / 0.15) | **109.7 tok/s** | **109.7 tok/s** |
| Single-Stream Reasoning (`bench`, 1K) | Fixed-K | 1 | 16 | 16 | 3.95 / 16.0 (25%) | 15.53 ms (2.14 / 13.24 / 0.15) | **254.3 tok/s** | **254.3 tok/s** |
| Single-Stream Code (`run`) | Fixed-K | 1 | 16 | 16 | 3.54 / 16.0 (22%) | 14.71 ms (2.05 / 12.51 / 0.15) | **240.9 tok/s** | **240.9 tok/s** |
| 4-Stream Code (`bench`) | DSpark | 4 | 16 | 48 | 3.94 / 13.59 (29%) | 16.70 ms (2.58 / 13.96 / 0.16) | **652.7 tok/s** | **163.2 tok/s** |
| Small Batch (`bench`) | Fixed-K | 5 | 6 | 30 | 4.04 / 6.00 (67%) | 14.88 ms (2.11 / 12.61 / 0.16) | **1,176.3 tok/s** | **235.3 tok/s** |
| Interactive (`bench`) | DSpark | 8 | 16 | 64 | 5.06 / 9.78 (52%) | 17.58 ms | **1,819.3 tok/s** | **227.4 tok/s** |
| Balanced (`bench`) | DSpark | 16 | 16 | 128 | 4.99 / 10.42 (48%) | 20.60 ms | **2,684.7 tok/s** | **167.8 tok/s** |
| **Peak Throughput (`bench`)** | **DSpark** | **80** | **6** | **256** | **3.15 / 3.69 (85.4%)** | **31.28 ms (7.90 / 23.16 / 0.23)** | **6,377.8 tok/s** | **79.7 tok/s** |

### Prefill Throughput (`B = 1`, includes 5-layer Draft Context KV)

| Prompt Length | Latency | Prefill Throughput |
|---|---:|---:|
| `pp512` | 43.9 ms | **11,674 tok/s** |
| `pp1024` | 103.1 ms | **9,930 tok/s** |
| `pp2048` | 284.9 ms | **7,189 tok/s** |

### Key Takeaways

- **Interactive vs. Batch Scaling**: Up to `B = 8`, per-stream speed stays virtually flat (`227–241 tok/s/stream`), delivering **1,819 tok/s** aggregate at full interactive latency. Scaling to `B = 80, K = 6, T = 256` multiplies total throughput to **6,321.7 tok/s** while still sustaining **79 tok/s per stream**.
- **Why DSpark `T = 256` Wins**: Rather than verifying all `80 × 6 = 480` draft tokens, DSpark packs only high-survival prefixes into a `256`-token NVFP4 GEMM budget — pushing verification efficiency from `22–52%` up to **83.5%** while keeping batched Context KV updates at **0.23 ms** inside a CUDA Graph.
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

The same Rust + CUDA source builds natively on DGX Spark's `aarch64` Grace CPU (`cargo build --release`). Because the embedded PTX targets `sm_120a`, compile `sm_121a` PTX locally and pass `MUSE_PTX_PATH` (raw `.ptx` or `.ptx.xz`):

```bash
nvcc -ptx -arch=sm_121a -O3 -x cu csrc/muse_kernels.cuh -o muse_sm121a.ptx
MUSE_PTX_PATH=./muse_sm121a.ptx ./target/release/muse-glimmer-5090 run \
  --target ./models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --prompt "def merge_sort(arr: list[int]) -> list[int]:" --max-new 256
```

DGX Spark's 128 GB unified memory fits up to 1M context (`--cache-cap 1048576`) in lossless BF16 KV cache.

### 4. Single-Stream Generation (`run`)

```bash
./target/release/muse-glimmer-5090 run \
  --target ./models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --prompt "def merge_sort(arr: list[int]) -> list[int]:" \
  --max-new 256 -k 16 --cache-cap 4096
```

### 5. OpenAI-Compatible HTTP & SSE Server (`serve`)

Starts a multi-user OpenAI-compatible server (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/health`, Prometheus `/metrics`) with chunked SSE streaming (`stream: true`), thinking levels (`"reasoning_effort": "none" | "low" | "medium" | "high" | "xhigh"` streamed via `reasoning_content`), native OpenAI tool / function calling (`tools`, `tool_calls`, `role: "tool"`), and live DSpark slot recycling across `B` concurrent streams (defaults to `B = 8, K = 16, T = 64` for interactive ~227 tok/s/stream; pass `-b 1 -k 16 -t 0` for single-stream queued mode):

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

`scripts/bo_sweep.py` is a self-contained PEP 723 `uv` script that searches over ~400 valid `(B, K, T)` configurations using a Gaussian Process with Expected Improvement (`GP-EI`) driven by `bench --json`. After a short initial exploration set, it adaptively targets the highest-throughput regions on your prompts and prints both the global peak and the Pareto frontier across per-stream speed tiers (`>= 200 / 150 / 100 / 75 / 50 tok/s`):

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

## Roadmap (TODO toward vLLM / SGLang Serving Parity)

This repo focuses on raw Blackwell CUDA kernel performance for a single model rather than a full serving stack — the Rust host engine is intentionally bare-minimum right now, and **pull requests are very welcome!**

- [x] **OpenAI-Compatible HTTP Server & SSE Streaming**: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, CORS, and chunked SSE streaming (`muse-glimmer-5090 serve`).
- [x] **Live Multi-User Slot Recycling**: Fixed-`B` DSpark slot recycling admits incoming HTTP requests into free slots between decode rounds and releases slots on EOS, stop strings, or client disconnect.
- [ ] **Chunked Prefill & Dynamic Batch Sizing**: Interleave chunked prefills so long prompts do not pause active decodes, and dynamically scale across multi-shape CUDA Graph buckets (`B ∈ {1, 2, 4, 8, 16, 32, 64, 80}`).
- [ ] **Paged KV Cache & Prefix Caching (RadixAttention)**: Replace fixed per-stream KV buffers (`--cache-cap`) with a paged KV block allocator and prefix-tree KV reuse across requests sharing system prompts or multi-turn context.
- [ ] **Full Sampling Controls**: Pure-Rust OpenAI parameter parsing, validation, seeded PRNG, per-slot token history, and exact rejection-sampling scaffolding are implemented in [`src/sampling.rs`](src/sampling.rs) (non-greedy requests return `501 Not Implemented` rather than silently ignoring controls); only the GPU target logit-warping/sampling CUDA kernel remains as TODO.
- [ ] **Structured Outputs & Tool Calling**: Native OpenAI tool / function calling (`<atem:function_calls>` → `tool_calls`, `role: "tool"` round-tripping, streaming `delta.tool_calls`) is implemented in [`src/tools.rs`](src/tools.rs); grammar / JSON-Schema / CFG-constrained structured outputs remain as TODO.
- [x] **Prometheus Observability (`/metrics` & `/health`)**: Zero-dependency Prometheus text exposition for TTFT, decode round time, active/queued slots, token counts, and DSpark acceptance/verify efficiency.

## License

Code in this repository is licensed under the [MIT License](LICENSE). The Muse-Glimmer-1.5-30B-NVFP4 model weights are released by Meta under the Apache 2.0 License.
