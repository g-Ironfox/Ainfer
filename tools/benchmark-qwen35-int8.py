from __future__ import annotations

import argparse
import csv
import re
import statistics
import subprocess
import time
from pathlib import Path


def run_one(exe: Path, model: Path, mode: str, rows: int, threads: int, max_tokens: int) -> dict:
    cmd = [
        str(exe), "--model", str(model), "--raw", "--prompt", "2+2=",
        "--ctx", "32", "--max-tokens", str(max_tokens),
        "--threads", str(threads), "--temperature", "0",
    ]
    if mode != "fp32":
        cmd += ["--int8-matvec", "--int8-rows-per-tile", str(rows)]
    started = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall = time.perf_counter() - started
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    prompt = re.search(r"Prompt:\s*(\d+) tokens,\s*([0-9.]+) tok/s", proc.stderr)
    decode = re.search(r"Decode:\s*(\d+) forward steps in\s*([0-9.]+) s,\s*([0-9.]+) tok/s", proc.stderr)
    if not prompt or not decode:
        raise RuntimeError("Could not parse Ainfer output:\n" + proc.stderr)
    return {
        "mode": mode,
        "rows_per_tile": rows if mode != "fp32" else 0,
        "threads": threads,
        "wall_s": wall,
        "prompt_tokens": int(prompt.group(1)),
        "prompt_tok_s": float(prompt.group(2)),
        "decode_steps": int(decode.group(1)),
        "decode_s": float(decode.group(2)),
        "decode_tok_s": float(decode.group(3)),
        "output": proc.stdout.strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, default=Path("build/ainfer.exe"))
    parser.add_argument("--model", type=Path, default=Path("Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2-heretic.Q4_K_M.gguf"))
    parser.add_argument("--out", type=Path, default=Path("build/qwen35-int8-benchmark.csv"))
    parser.add_argument("--plot", type=Path, default=Path("build/qwen35-int8-benchmark.png"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=8)
    args = parser.parse_args()

    modes = [("fp32", 0), ("int8", 2), ("int8", 4)]
    rows: list[dict] = []
    for mode, tile in modes:
        label = mode if mode == "fp32" else f"int8-tile{tile}"
        print(f"warming up {label}", flush=True)
        run_one(args.exe, args.model, mode, tile, args.threads, args.max_tokens)
        for repeat in range(1, args.repeats + 1):
            print(f"running {label} repeat={repeat}/{args.repeats}", flush=True)
            row = run_one(args.exe, args.model, mode, tile, args.threads, args.max_tokens)
            row["label"] = label
            row["repeat"] = repeat
            rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    labels = ["FP32", "INT8 tile 2", "INT8 tile 4"]
    keys = ["fp32", "int8-tile2", "int8-tile4"]
    prefill_means = []
    prefill_stds = []
    decode_means = []
    decode_stds = []
    for key in keys:
        values_p = [r["prompt_tok_s"] for r in rows if r["label"] == key]
        values_d = [r["decode_tok_s"] for r in rows if r["label"] == key]
        prefill_means.append(statistics.mean(values_p))
        decode_means.append(statistics.mean(values_d))
        prefill_stds.append(statistics.stdev(values_p) if len(values_p) > 1 else 0.0)
        decode_stds.append(statistics.stdev(values_d) if len(values_d) > 1 else 0.0)

    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=150)
    ax.bar(x - width / 2, prefill_means, width, yerr=prefill_stds, capsize=4,
           label="Prefill tok/s", color="#4C78A8")
    ax.bar(x + width / 2, decode_means, width, yerr=decode_stds, capsize=4,
           label="Decode tok/s", color="#F58518")
    ax.set_xticks(x, labels)
    ax.set_ylabel("tokens / second")
    ax.set_title(f"Qwen3.5-4B CPU matvec comparison ({args.threads} threads, {args.repeats} runs)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    for i, (p, d) in enumerate(zip(prefill_means, decode_means)):
        ax.text(i - width / 2, p, f"{p:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + width / 2, d, f"{d:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, bbox_inches="tight")
    print(f"wrote {args.out}")
    print(f"wrote {args.plot}")
    print("summary:")
    for label, p, d in zip(labels, prefill_means, decode_means):
        print(f"  {label:12s} prefill={p:.2f} tok/s decode={d:.2f} tok/s")


if __name__ == "__main__":
    main()