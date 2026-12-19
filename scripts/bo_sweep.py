#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=2.0",
# ]
# ///
"""
Gaussian Process + Expected Improvement (GP-EI) Bayesian Optimization sweep
over (B, K, T) for DSpark confidence-gated ragged verification on RTX 5090.
"""
import argparse
import json
import math
import subprocess
import sys
import time
import numpy as np

B_CHOICES = [4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 72, 80]
K_CHOICES = [4, 6, 8, 10, 12, 16]
T_RATIOS = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.00]


def make_candidates():
    cands = []
    seen = set()
    for B in B_CHOICES:
        for K in K_CHOICES:
            if B * K > 640:
                continue
            for r in T_RATIOS:
                raw_t = max(B, int(round(B * K * r)))
                T = ((raw_t + 15) // 16) * 16
                T = min(T, 512)
                if T < B:
                    T = ((B + 15) // 16) * 16
                if T > B * K:
                    T = ((B * K + 15) // 16) * 16
                if T > 512:
                    continue
                key = (B, K, T)
                if key not in seen:
                    seen.add(key)
                    cands.append(key)
    return cands


def encode(b, k, t):
    return np.array(
        [
            (math.log2(b) - math.log2(4)) / (math.log2(80) - math.log2(4)),
            (k - 4.0) / (16.0 - 4.0),
            (t / float(b * k) - 0.15) / (1.0 - 0.15),
        ],
        dtype=np.float64,
    )


def rbf_kernel(X1, X2, ls=0.35, var=1.0):
    d2 = np.sum((X1[:, None, :] - X2[None, :, :]) ** 2, axis=-1)
    return var * np.exp(-0.5 * d2 / (ls * ls))


def gp_predict(X_train, y_train, X_test, noise=1e-3):
    y_mean = np.mean(y_train)
    y_std = max(np.std(y_train), 1e-6)
    yn = (y_train - y_mean) / y_std
    K = rbf_kernel(X_train, X_train) + noise * np.eye(len(X_train))
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, yn))
    K_s = rbf_kernel(X_train, X_test)
    mu_n = K_s.T @ alpha
    v = np.linalg.solve(L, K_s)
    var_n = np.maximum(1.0 - np.sum(v * v, axis=0), 1e-9)
    return mu_n * y_std + y_mean, np.sqrt(var_n) * y_std


def norm_pdf(z):
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def norm_cdf(z):
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def expected_improvement(mu, sigma, y_best, xi=25.0):
    z = (mu - y_best - xi) / np.maximum(sigma, 1e-9)
    return (mu - y_best - xi) * norm_cdf(z) + sigma * norm_pdf(z)


def eval_hardware(args, B, K, T):
    budget_arg = 0 if T >= B * K else T
    cmd = [
        args.bin,
        "bench",
        "--target",
        args.target,
        "--draft",
        args.draft,
        "-b",
        str(B),
        "-k",
        str(K),
        "-t",
        str(budget_arg),
        "--prompts",
        args.prompts,
        "--max-new",
        str(args.max_new),
        "--cache-cap",
        str(args.cache_cap),
        "--json",
    ]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True)
    except OSError as exc:
        return {
            "B": B,
            "K": K,
            "T": T,
            "mode": "ERROR",
            "agg": 0.0,
            "per_stream": 0.0,
            "mean_acc": 0.0,
            "mean_vlen": 0.0,
            "eff": 0.0,
            "round_ms": 0.0,
            "prefill_tok_s": 0.0,
            "prefill_ms": 0.0,
            "wall_s": time.time() - t0,
            "error": str(exc),
        }
    dt = time.time() - t0
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()
        tail = err[-1] if err else f"exit code {proc.returncode}"
        return {
            "B": B,
            "K": K,
            "T": T,
            "mode": "ERROR",
            "agg": 0.0,
            "per_stream": 0.0,
            "mean_acc": 0.0,
            "mean_vlen": 0.0,
            "eff": 0.0,
            "round_ms": 0.0,
            "prefill_tok_s": 0.0,
            "prefill_ms": 0.0,
            "wall_s": dt,
            "error": tail,
        }
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {
            "B": B,
            "K": K,
            "T": T,
            "mode": "ERROR",
            "agg": 0.0,
            "per_stream": 0.0,
            "mean_acc": 0.0,
            "mean_vlen": 0.0,
            "eff": 0.0,
            "round_ms": 0.0,
            "prefill_tok_s": 0.0,
            "prefill_ms": 0.0,
            "wall_s": dt,
            "error": f"invalid JSON output: {exc}",
        }
    return {
        "B": B,
        "K": K,
        "T": T,
        "mode": data["mode"],
        "agg": float(data["agg_tok_s"]),
        "per_stream": float(data["per_stream_tok_s"]),
        "mean_acc": float(data["mean_acc"]),
        "mean_vlen": float(data["mean_vlen"]),
        "eff": float(data["eff_pct"]),
        "round_ms": float(data["avg_round_ms"]),
        "prefill_tok_s": float(data.get("prefill_tok_s", 0.0)),
        "prefill_ms": float(data.get("prefill_ms", 0.0)),
        "wall_s": dt,
        "error": None,
    }


def main():
    parser = argparse.ArgumentParser(
        description="GP-EI Bayesian Optimization sweep over (B, K, T) for muse-glimmer-5090"
    )
    parser.add_argument("--bin", default="./target/release/muse-glimmer-5090", help="Path to muse-glimmer-5090 binary")
    parser.add_argument("--target", required=True, help="Path to Meta Muse-Glimmer-1.5-30B-NVFP4 directory")
    parser.add_argument("--draft", required=True, help="Path to Meta Muse-Glimmer-1.5-30B-NVFP4-assistant directory")
    parser.add_argument("--prompts", required=True, help="Path to prompts file")
    parser.add_argument("--trials", type=int, default=22, help="Number of BO trials")
    parser.add_argument("--max-new", type=int, default=256, help="Max new tokens per stream")
    parser.add_argument("--cache-cap", type=int, default=1024, help="KV cache capacity (power of two)")
    parser.add_argument(
        "--min-per-stream",
        type=float,
        default=0.0,
        help="Minimum per-stream tok/s SLO constraint (0 = unconstrained max aggregate)",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Optional output path to save full trial history and summary as JSON",
    )
    args = parser.parse_args()

    cands = make_candidates()
    X_all = np.array([encode(b, k, t) for (b, k, t) in cands])
    slo_note = f", SLO PerStream>={args.min_per_stream:.0f} tok/s" if args.min_per_stream > 0 else ""
    print(f"Bayesian Optimization over {len(cands)} valid (B, K, T) configs ({args.trials} RTX 5090 trials{slo_note})")

    init_pts = [
        (8, 16, 64),
        (16, 16, 128),
        (32, 8, 256),
        (48, 8, 256),
        (64, 6, 256),
        (80, 6, 256),
    ]
    evaluated = {}
    history = []

    def run_and_log(idx, b, k, t, tag):
        res = eval_hardware(args, b, k, t)
        evaluated[(b, k, t)] = res
        history.append(res)
        if res["error"] is not None:
            print(
                f"[{idx:02d}/{args.trials}] ({tag:5s}) B={b:2d} K={k:2d} T={t:3d} -> FAILED ({res['error']})"
            )
        else:
            print(
                f"[{idx:02d}/{args.trials}] ({tag:5s}) B={b:2d} K={k:2d} T={t:3d} ({res['mode']:6s}) -> "
                f"AGG={res['agg']:6.1f} tok/s | PerStream={res['per_stream']:5.1f} | "
                f"Acc={res['mean_acc']:.2f}/{res['mean_vlen']:.2f} ({res['eff']:2.0f}%) | "
                f"Round={res['round_ms']:5.2f} ms"
            )
        sys.stdout.flush()

    trial = 1
    for (b, k, t) in init_pts:
        if trial > args.trials:
            break
        run_and_log(trial, b, k, t, "INIT")
        trial += 1

    if not any(r["error"] is None for r in history):
        print("\nAll initial trials failed; aborting BO sweep.", file=sys.stderr)
        sys.exit(1)

    def objective(r):
        if r["error"] is not None:
            return 0.0
        if args.min_per_stream > 0.0 and r["per_stream"] < args.min_per_stream:
            ratio = r["per_stream"] / args.min_per_stream
            return r["agg"] * (ratio * ratio) * 0.25
        return r["agg"]

    while trial <= args.trials:
        X_tr = np.array([encode(r["B"], r["K"], r["T"]) for r in history])
        y_tr = np.array([objective(r) for r in history])
        mu, sigma = gp_predict(X_tr, y_tr, X_all)
        ei = expected_improvement(mu, sigma, np.max(y_tr), xi=25.0)
        for i, key in enumerate(cands):
            if key in evaluated:
                ei[i] = -1.0
        best_i = int(np.argmax(ei))
        if ei[best_i] < 0.0:
            break
        b, k, t = cands[best_i]
        run_and_log(trial, b, k, t, "GP-EI")
        trial += 1

    valid = [r for r in history if r["error"] is None]
    if not valid:
        print("\nNo valid trials succeeded.", file=sys.stderr)
        sys.exit(1)

    print("\n==================== BAYESIAN OPTIMIZATION SUMMARY ====================")
    best = max(valid, key=lambda r: r["agg"])
    print(
        f"GLOBAL PEAK AGGREGATE: B={best['B']}, K={best['K']}, T={best['T']} ({best['mode']}) -> "
        f"{best['agg']:.1f} tok/s ({best['per_stream']:.1f} tok/s/stream, "
        f"Acc={best['mean_acc']:.2f}/{best['mean_vlen']:.2f}, Round={best['round_ms']:.2f} ms)"
    )

    print("\n--- Top 5 Configs by Aggregate Effective Throughput ---")
    for r in sorted(valid, key=lambda x: -x["agg"])[:5]:
        print(
            f"  B={r['B']:2d} K={r['K']:2d} T={r['T']:3d} ({r['mode']:6s}) | "
            f"AGG={r['agg']:6.1f} tok/s | PerStream={r['per_stream']:5.1f} tok/s | "
            f"Acc={r['mean_acc']:.2f}/{r['mean_vlen']:.2f} ({r['eff']:2.0f}%) | Round={r['round_ms']:5.2f} ms"
        )

    print("\n--- Pareto Frontier (Best Aggregate Throughput per Per-Stream Speed Tier) ---")
    for tier in [200, 150, 100, 75, 50]:
        elig = [r for r in valid if r["per_stream"] >= tier]
        if elig:
            r = max(elig, key=lambda x: x["agg"])
            print(
                f"  PerStream >= {tier:3d} tok/s: B={r['B']:2d} K={r['K']:2d} T={r['T']:3d} ({r['mode']:6s}) -> "
                f"AGG={r['agg']:6.1f} tok/s (PerStream={r['per_stream']:5.1f}, Round={r['round_ms']:5.2f} ms)"
            )

    best_slo = None
    if args.min_per_stream > 0.0:
        slo_elig = [r for r in valid if r["per_stream"] >= args.min_per_stream]
        if slo_elig:
            best_slo = max(slo_elig, key=lambda x: x["agg"])
            print(
                f"\nBEST MEETING SLO (PerStream >= {args.min_per_stream:.0f} tok/s): "
                f"B={best_slo['B']}, K={best_slo['K']}, T={best_slo['T']} ({best_slo['mode']}) -> "
                f"{best_slo['agg']:.1f} tok/s ({best_slo['per_stream']:.1f} tok/s/stream, Round={best_slo['round_ms']:.2f} ms)"
            )
        else:
            print(f"\nNo trial met PerStream >= {args.min_per_stream:.0f} tok/s.")

    if args.out_json:
        payload = {
            "min_per_stream": args.min_per_stream,
            "cache_cap": args.cache_cap,
            "max_new": args.max_new,
            "best": best,
            "best_slo": best_slo,
            "trials": history,
        }
        with open(args.out_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved {len(history)} trials to {args.out_json}")


if __name__ == "__main__":
    main()
