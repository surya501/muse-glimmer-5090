mod config;
mod cublas_lt;
mod cuda_ffi;
mod engine;
mod gpu_backend;
mod kernels;
mod rocm_ffi;
mod sampling;
mod server;
mod tools;
mod weights;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use config::load_token_config;
use engine::{Engine, EngineConfig, Init};
use gpu_backend::{is_cuda_runtime_available, is_rocm_runtime_available, BackendKind};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

#[derive(Parser, Debug)]
#[command(
    name = "muse-glimmer-5090",
    version,
    about = "RTX 5090 (sm_120a) NVFP4 + DFlash-2 / DSpark speculative decoding engine for Meta Muse-Glimmer-1.5-30B-NVFP4 (with experimental AMD R9700 gfx1201 ROCm kernel suite)"
)]
struct Cli {
    /// GPU backend selection: auto (CUDA first, then ROCm), cuda, or rocm
    #[arg(long, global = true, default_value = "auto", value_name = "BACKEND")]
    backend: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run single-stream interactive/prompt generation with streaming decoded output
    Run {
        /// Path to Meta Muse-Glimmer-1.5-30B-NVFP4 directory
        #[arg(long)]
        target: PathBuf,

        /// Path to Meta Muse-Glimmer-1.5-30B-NVFP4-assistant directory
        #[arg(long)]
        draft: PathBuf,

        /// Input prompt text
        #[arg(long)]
        prompt: String,

        /// Maximum number of new tokens to generate
        #[arg(long, default_value_t = 256)]
        max_new: usize,

        /// Speculative draft block size K
        #[arg(short = 'k', long = "k-blk", default_value_t = 16)]
        k_blk: usize,

        /// KV cache capacity (power of two >= 128)
        #[arg(long, default_value_t = 4096)]
        cache_cap: usize,
    },

    /// Run batched speculative decoding benchmark (Fixed-K or DSpark confidence-gated ragged verify)
    Bench {
        /// Path to Meta Muse-Glimmer-1.5-30B-NVFP4 directory
        #[arg(long)]
        target: PathBuf,

        /// Path to Meta Muse-Glimmer-1.5-30B-NVFP4-assistant directory
        #[arg(long)]
        draft: PathBuf,

        /// Batch size B (concurrent streams)
        #[arg(short = 'b', long = "batch-size", default_value_t = 80)]
        batch_size: usize,

        /// Speculative draft block size K
        #[arg(short = 'k', long = "k-blk", default_value_t = 6)]
        k_blk: usize,

        /// DSpark ragged verify token budget T (0 = Fixed-K mode, otherwise must be >= B)
        #[arg(short = 't', long = "dspark-budget", default_value_t = 0)]
        dspark_budget: usize,

        /// Path to prompts file (one prompt per line: space-separated token IDs or plain text)
        #[arg(long)]
        prompts: PathBuf,

        /// Maximum number of new tokens per stream
        #[arg(long, default_value_t = 256)]
        max_new: usize,

        /// KV cache capacity (power of two >= 128)
        #[arg(long, default_value_t = 1024)]
        cache_cap: usize,

        /// Emit machine-readable JSON stats to stdout
        #[arg(long)]
        json: bool,
    },

    /// Start an OpenAI-compatible HTTP/SSE server with live multi-user DSpark slot recycling
    Serve {
        /// Path to Meta Muse-Glimmer-1.5-30B-NVFP4 directory
        #[arg(long)]
        target: PathBuf,

        /// Path to Meta Muse-Glimmer-1.5-30B-NVFP4-assistant directory
        #[arg(long)]
        draft: PathBuf,

        /// Bind address
        #[arg(long, default_value = "0.0.0.0")]
        host: String,

        /// TCP port
        #[arg(long, default_value_t = 8000)]
        port: u16,

        /// Concurrent request slots B (1 = single-stream queued, 8 = interactive DSpark)
        #[arg(short = 'b', long = "batch-size", default_value_t = 8)]
        batch_size: usize,

        /// Speculative draft block size K
        #[arg(short = 'k', long = "k-blk", default_value_t = 16)]
        k_blk: usize,

        /// DSpark ragged verify budget T (0 = Fixed-K, otherwise >= B)
        #[arg(short = 't', long = "dspark-budget", default_value_t = 64)]
        dspark_budget: usize,

        /// KV cache capacity per slot (power of two >= 128)
        #[arg(long, default_value_t = 4096)]
        cache_cap: usize,

        /// Maximum prompt length in tokens (must be <= cache_cap - k_blk)
        #[arg(long, default_value_t = 2048)]
        max_prompt_len: usize,

        /// Default max_tokens when a request omits max_tokens/max_completion_tokens (0 = remaining KV cache budget)
        #[arg(long, default_value_t = 0)]
        default_max_tokens: usize,

        /// Model identifier advertised by /v1/models and response payloads
        #[arg(long, default_value = "muse-glimmer-1.5-30b-nvfp4")]
        model_id: String,
    },

    /// Run live AMD ROCm (gfx1201 / Radeon AI PRO R9700) WMMA/FA2/sampling kernel verification & benchmark
    RocmBench {
        /// ROCm HIP device ordinal
        #[arg(long, default_value_t = 0)]
        device: i32,

        /// Optional path to a custom .hsaco or .hsaco.xz file (overrides embedded gfx1201 kernel bundle)
        #[arg(long)]
        hsaco: Option<PathBuf>,
    },
}

fn ensure_cuda_for_inference(preferred: BackendKind, subcommand: &str) -> Result<()> {
    match preferred {
        BackendKind::Cuda => Ok(()),
        BackendKind::Rocm => {
            bail!(
                "AMD ROCm backend selected for `{subcommand}`, but full end-to-end 30B ROCm inference is still in progress.\n\
                 To run the verified AMD R9700 (gfx1201) WMMA GEMM, lossless BF16 FlashAttention-2, GPU sampling, and HIP Graph kernel suite today, run:\n\
                 \n  muse-glimmer-5090 rocm-bench"
            );
        }
        BackendKind::Auto => {
            if is_cuda_runtime_available() {
                Ok(())
            } else if is_rocm_runtime_available() {
                bail!(
                    "No NVIDIA CUDA driver (libcuda.so.1) detected; AMD ROCm HIP (libamdhip64.so) was found.\n\
                     Full end-to-end 30B ROCm inference for `{subcommand}` is still in progress.\n\
                     To run the verified AMD R9700 (gfx1201) WMMA GEMM, lossless BF16 FlashAttention-2, GPU sampling, and HIP Graph kernel suite today, run:\n\
                     \n  muse-glimmer-5090 rocm-bench"
                );
            } else {
                // Fall through to standard CUDA initialization for the usual diagnostic message.
                Ok(())
            }
        }
    }
}

fn load_tokenizer(target_dir: &Path) -> Result<Tokenizer> {
    let tok_path = target_dir.join("tokenizer.json");
    Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("Failed to load {}: {}", tok_path.display(), e))
}

fn load_prompts_file(
    path: &Path,
    target_dir: &Path,
    bos_token_id: Option<i32>,
) -> Result<Vec<Vec<i32>>> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("Failed to read prompts file {}", path.display()))?;
    let mut prompts = Vec::new();
    let mut lazy_tok: Option<Tokenizer> = None;

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed_ids: Result<Vec<i32>, _> = trimmed
            .split_whitespace()
            .map(|tok| tok.parse::<i32>())
            .collect();
        match parsed_ids {
            Ok(ids) if !ids.is_empty() => prompts.push(ids),
            _ => {
                if lazy_tok.is_none() {
                    lazy_tok = Some(load_tokenizer(target_dir)?);
                }
                let enc = lazy_tok
                    .as_ref()
                    .unwrap()
                    .encode(trimmed, true)
                    .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;
                let mut ids: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
                if let Some(bos) = bos_token_id {
                    if ids.first().copied() != Some(bos) {
                        ids.insert(0, bos);
                    }
                }
                if !ids.is_empty() {
                    prompts.push(ids);
                }
            }
        }
    }

    if prompts.is_empty() {
        bail!("No non-empty prompts found in {}", path.display());
    }
    Ok(prompts)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let backend_pref = BackendKind::parse(&cli.backend).map_err(anyhow::Error::msg)?;

    match cli.command {
        Commands::Run {
            target,
            draft,
            prompt,
            max_new,
            k_blk,
            cache_cap,
        } => {
            ensure_cuda_for_inference(backend_pref, "run")?;

            let tok_cfg = load_token_config(&target)?;
            let tokenizer = load_tokenizer(&target)?;

            let enc = tokenizer
                .encode(prompt.as_str(), true)
                .map_err(|e| anyhow::anyhow!("Failed to tokenize prompt: {}", e))?;
            let mut prompt_ids: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
            if let Some(bos) = tok_cfg.bos_token_id {
                if prompt_ids.first().copied() != Some(bos) {
                    prompt_ids.insert(0, bos);
                }
            }
            if prompt_ids.is_empty() {
                bail!("Encoded prompt is empty");
            }

            let cfg = EngineConfig {
                target_dir: target,
                draft_dir: draft,
                batch_size: 1,
                k_blk,
                dspark_budget: 0,
                cache_cap,
                max_prompt_len: prompt_ids.len(),
            };

            let engine = Engine::<Init>::new(cfg)?;
            let (v_t, v_d, load_s) = engine.vram_summary_gib();
            eprintln!(
                "Loaded Target ({:.2} GiB) + Draft ({:.2} GiB) in {:.2} s | K={} cache_cap={}",
                v_t, v_d, load_s, k_blk, cache_cap
            );

            let engine = engine
                .autotune()?
                .prefill(&[prompt_ids], &tok_cfg.eos_token_ids, max_new)?
                .capture_graphs()?;

            let mut emitted_u32: Vec<u32> = Vec::with_capacity(max_new);
            let mut prev_text = String::new();
            let stdout = io::stdout();
            let mut handle = stdout.lock();

            let stats = engine.decode(max_new, &tok_cfg.eos_token_ids, |_stream_idx, tok| {
                if tok_cfg.eos_token_ids.contains(&tok) {
                    return;
                }
                emitted_u32.push(tok as u32);
                if let Ok(full) = tokenizer.decode(&emitted_u32, true) {
                    if !full.ends_with('\u{FFFD}')
                        && full.len() > prev_text.len()
                        && full.starts_with(&prev_text)
                    {
                        let _ = write!(handle, "{}", &full[prev_text.len()..]);
                        let _ = handle.flush();
                        prev_text = full;
                    }
                }
            })?;

            writeln!(handle)?;
            eprintln!(
                "\n[muse-glimmer-5090] Prefill: {} tok in {:.1} ms ({:.0} tok/s) | Decode: {} tokens in {:.1} ms | {:.1} tok/s | MeanAcc={:.2}/{} | AvgRound={:.2} ms (Draft={:.2} Verify={:.2} Ctx={:.2})",
                stats.prefill_tokens,
                stats.prefill_ms,
                stats.prefill_tok_s,
                stats.total_tokens_emitted,
                stats.total_dec_ms,
                stats.agg_tok_s,
                stats.mean_acc,
                stats.k_blk,
                stats.avg_round_ms,
                stats.avg_draft_ms,
                stats.avg_verify_ms,
                stats.avg_ctx_ms,
            );
        }

        Commands::Bench {
            target,
            draft,
            batch_size,
            k_blk,
            dspark_budget,
            prompts,
            max_new,
            cache_cap,
            json,
        } => {
            ensure_cuda_for_inference(backend_pref, "bench")?;

            let tok_cfg = load_token_config(&target)?;
            let raw_prompts = load_prompts_file(&prompts, &target, tok_cfg.bos_token_id)?;
            let batch_prompts: Vec<Vec<i32>> = (0..batch_size)
                .map(|b| raw_prompts[b % raw_prompts.len()].clone())
                .collect();
            let max_prompt_len = batch_prompts.iter().map(|p| p.len()).max().unwrap_or(1);

            let cfg = EngineConfig {
                target_dir: target,
                draft_dir: draft,
                batch_size,
                k_blk,
                dspark_budget,
                cache_cap,
                max_prompt_len,
            };

            let engine = Engine::<Init>::new(cfg)?;
            let (v_t, v_d, load_s) = engine.vram_summary_gib();
            if !json {
                eprintln!(
                    "Loaded Target ({:.2} GiB) + Draft ({:.2} GiB) in {:.2} s | B={} K={} T={}",
                    v_t, v_d, load_s, batch_size, k_blk, dspark_budget
                );
            }

            let stats = engine
                .autotune()?
                .prefill(&batch_prompts, &tok_cfg.eos_token_ids, max_new)?
                .capture_graphs()?
                .decode(max_new, &tok_cfg.eos_token_ids, |_, _| {})?;

            if json {
                println!("{}", serde_json::to_string_pretty(&stats)?);
            } else {
                println!(
                    "RESULT mode={:<6} B={:2} K={:2} T={:3} | Prefill={:.0} tok/s ({} tok/{:.1} ms) | Rounds={:3} | Emitted={:5} | MeanAcc={:.2} / MeanVLen={:.2} (Eff={:.0}%) | AvgRound={:.2} ms (Draft={:.2} Verify={:.2} Ctx={:.2}) | AGG={:.1} tok/s | PerStream={:.1} tok/s",
                    stats.mode,
                    stats.batch_size,
                    stats.k_blk,
                    stats.t_verify,
                    stats.prefill_tok_s,
                    stats.prefill_tokens,
                    stats.prefill_ms,
                    stats.rounds,
                    stats.total_tokens_emitted,
                    stats.mean_acc,
                    stats.mean_vlen,
                    stats.eff_pct,
                    stats.avg_round_ms,
                    stats.avg_draft_ms,
                    stats.avg_verify_ms,
                    stats.avg_ctx_ms,
                    stats.agg_tok_s,
                    stats.per_stream_tok_s
                );
            }
        }

        Commands::Serve {
            target,
            draft,
            host,
            port,
            batch_size,
            k_blk,
            dspark_budget,
            cache_cap,
            max_prompt_len,
            default_max_tokens,
            model_id,
        } => {
            ensure_cuda_for_inference(backend_pref, "serve")?;

            server::run_server(server::ServeOptions {
                target,
                draft,
                host,
                port,
                batch_size,
                k_blk,
                dspark_budget,
                cache_cap,
                max_prompt_len,
                default_max_tokens,
                model_id,
            })?;
        }

        Commands::RocmBench { device, hsaco } => {
            if backend_pref == BackendKind::Cuda {
                bail!("`rocm-bench` requires the AMD ROCm backend (omit `--backend cuda`)");
            }
            rocm_ffi::run_rocm_bench(device, hsaco.as_deref()).map_err(anyhow::Error::msg)?;
        }
    }

    Ok(())
}
