from __future__ import annotations

import argparse
import csv
import re
import statistics
import subprocess
import time
from pathlib import Path


def run_one(exe: Path, model: Path, model_label: str, mode: str, threads: int, max_tokens: int, prompt: str) -> dict:
    cmd = [
        str(exe), "--model", str(model), "--raw", "--prompt", prompt,
        "--ctx", "32", "--max-tokens", str(max_tokens),
        "--threads", str(threads), "--temperature", "0",
    ]
    if mode == "int8":
        cmd += ["--int8-matvec", "--int8-rows-per-tile", "2"]
    started = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall = time.perf_counter() - started
    if proc.returncode:
        raise RuntimeError(f"{model_label} {mode} failed:\n{proc.stderr}")
    prompt_m = re.search(r"Prompt:\s*(\d+) tokens,\s*([0-9.]+) tok/s", proc.stderr)
    decode_m = re.search(r"Decode:\s*(\d+) forward steps in\s*([0-9.]+) s,\s*([0-9.]+) tok/s", proc.stderr)
    if not prompt_m or not decode_m:
        raise RuntimeError(f"Could not parse {model_label} {mode}:\n{proc.stderr}")
    return {
        "model": model_label,
        "mode": mode,
        "threads": threads,
        "wall_s": wall,
        "prompt_tokens": int(prompt_m.group(1)),
        "prompt_tok_s": float(prompt_m.group(2)),
        "decode_steps": int(decode_m.group(1)),
        "decode_s": float(decode_m.group(2)),
        "decode_tok_s": float(decode_m.group(3)),
        "output": proc.stdout.strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair Nanbeige/Qwen3.5 CPU benchmark")
    parser.add_argument("--exe", type=Path, default=Path("build/ainfer.exe"))
    parser.add_argument("--nanbeige", type=Path, default=Path("Nanbeige4.3-3B-Uncensored-Q4_K_M.gguf"))
    parser.add_argument("--qwen", type=Path, default=Path("Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2-heretic.Q4_K_M.gguf"))
    parser.add_argument("--out", type=Path, default=Path("build/model-comparison-benchmark.csv"))
    parser.add_argument("--plot", type=Path, default=Path("build/model-comparison-benchmark.png"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--prompt", default="2+2=")
    args = parser.parse_args()

    models = [("Nanbeige 4.3 3B", args.nanbeige), ("Qwen3.5 4B", args.qwen)]
    rows: list[dict] = []
    for label, model in models:
        for mode in ("fp32", "int8"):
            print(f"warming up {label} {mode}", flush=True)
            run_one(args.exe, model, label, mode, args.threads, args.max_tokens, args.prompt)
            for repeat in range(1, args.repeats + 1):
                print(f"running {label} {mode} repeat={repeat}/{args.repeats}", flush=True)
                row = run_one(args.exe, model, label, mode, args.threads, args.max_tokens, args.prompt)
                row["repeat"] = repeat
                rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "mode", "threads", "repeat", "wall_s", "prompt_tokens", "prompt_tok_s", "decode_steps", "decode_s", "decode_tok_s", "output"])
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib.pyplot as plt
    import numpy as np

    groups = [(m, mode) for m, _ in models for mode in ("fp32", "int8")]
    labels = [f"{m.split()[0]}\n{mode.upper()}" for m, mode in groups]
    decode = [statistics.mean(float(r["decode_tok_s"]) for r in rows if r["model"] == m and r["mode"] == mode) for m, mode in groups]
    decode_std = [statistics.stdev(float(r["decode_tok_s"]) for r in rows if r["model"] == m and r["mode"] == mode) if args.repeats > 1 else 0 for m, mode in groups]
    prefill = [statistics.mean(float(r["prompt_tok_s"]) for r in rows if r["model"] == m and r["mode"] == mode) for m, mode in groups]
    prefill_std = [statistics.stdev(float(r["prompt_tok_s"]) for r in rows if r["model"] == m and r["mode"] == mode) if args.repeats > 1 else 0 for m, mode in groups]

    x = np.arange(len(labels))
    width = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3), dpi=160)
    axes[0].bar(x, decode, yerr=decode_std, capsize=4, color=["#4C78A8", "#59A14F", "#F58518", "#E45756"])
    axes[0].set_ylabel("decode tokens / second")
    axes[0].set_title("Decode throughput (one token per step)")
    axes[1].bar(x, prefill, yerr=prefill_std, capsize=4, color=["#4C78A8", "#59A14F", "#F58518", "#E45756"])
    axes[1].set_ylabel("prefill tokens / second")
    axes[1].set_title("Prefill throughput (prompt tokenization differs)")
    for ax, values in zip(axes, (decode, prefill)):
        ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=0.25)
        for i, value in enumerate(values):
            ax.text(i, value, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle(f"Ainfer model comparison · raw prompt={args.prompt!r} · {args.threads} threads · {args.repeats} measured runs", fontsize=13)
    fig.text(0.5, 0.01, "Each mode had one warm-up run; INT8 uses rows-per-tile=2. Same executable, context=32, max-tokens=8.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, bbox_inches="tight")

    print(f"wrote {args.out}")
    print(f"wrote {args.plot}")
    print("summary:")
    for m, mode in groups:
        rs = [r for r in rows if r["model"] == m and r["mode"] == mode]
        print(f"  {m:16s} {mode:5s} prefill={statistics.mean(float(r['prompt_tok_s']) for r in rs):.2f} tok/s decode={statistics.mean(float(r['decode_tok_s']) for r in rs):.2f} tok/s decode_s={statistics.mean(float(r['decode_s']) for r in rs):.3f}")


if __name__ == "__main__":
    main()
