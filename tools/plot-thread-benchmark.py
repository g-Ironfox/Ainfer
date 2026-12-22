from pathlib import Path
import csv
import math
import statistics
import matplotlib.pyplot as plt

root = Path(r"D:\Ainfer")
csv_path = root / "build" / "int8-thread-benchmark.csv"
out_path = root / "build" / "int8-thread-benchmark.png"
svg_path = root / "build" / "int8-thread-benchmark.svg"
md_path = root / "build" / "int8-thread-benchmark.md"

rows = []
with csv_path.open(newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        rows.append({
            "threads": int(r["threads"]),
            "repeat": int(r["repeat"]),
            "wall_s": float(r["wall_s"]),
            "decode_s": float(r["decode_s"]),
            "decode_tok_s": float(r["decode_tok_s"]),
            "prompt_tok_s": float(r["prompt_tok_s"]),
        })

threads = sorted({r["threads"] for r in rows})
groups = {t: [r for r in rows if r["threads"] == t] for t in threads}
summary = []
for t in threads:
    g = groups[t]
    vals = sorted(r["decode_tok_s"] for r in g)
    med = statistics.median(vals)
    summary.append({
        "threads": t,
        "median": med,
        "min": min(vals),
        "max": max(vals),
        "p25": vals[max(0, math.floor((len(vals)-1)*0.25))],
        "p75": vals[min(len(vals)-1, math.ceil((len(vals)-1)*0.75))],
        "latency_ms": 1000.0 / med,
        "speedup": med / next(x["median"] for x in summary) if summary else 1.0,
    })
base = summary[0]["median"]
for x in summary:
    x["speedup"] = x["median"] / base
    x["efficiency"] = x["speedup"] / x["threads"] * 100.0

xs = [x["threads"] for x in summary]
med = [x["median"] for x in summary]
lo = [x["min"] for x in summary]
hi = [x["max"] for x in summary]
lat = [x["latency_ms"] for x in summary]
spd = [x["speedup"] for x in summary]
eff = [x["efficiency"] for x in summary]

fig, axs = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)
fig.patch.set_facecolor("white")
blue = "#2563eb"
orange = "#ea580c"
green = "#059669"
gray = "#64748b"

ax = axs[0, 0]
ax.plot(xs, med, marker="o", linewidth=2.5, markersize=6, color=blue, label="median")
ax.fill_between(xs, lo, hi, color=blue, alpha=0.14, label="min–max")
for x, y in zip(xs, med):
    ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
ax.set_title("INT8 decode throughput")
ax.set_xlabel("CPU threads")
ax.set_ylabel("token/s")
ax.set_xticks(xs)
ax.grid(True, alpha=0.25)
ax.legend(frameon=False)

ax = axs[0, 1]
ax.plot(xs, lat, marker="o", linewidth=2.5, color=orange)
ax.set_title("Per-token decode latency")
ax.set_xlabel("CPU threads")
ax.set_ylabel("ms/token")
ax.set_xticks(xs)
ax.grid(True, alpha=0.25)

ax = axs[1, 0]
ax.plot(xs, spd, marker="o", linewidth=2.5, color=green, label="measured speedup")
ax.plot(xs, xs, linestyle="--", linewidth=1.5, color=gray, label="ideal linear")
ax.set_title("Scaling speedup")
ax.set_xlabel("CPU threads")
ax.set_ylabel("speedup vs 1 thread")
ax.set_xticks(xs)
ax.grid(True, alpha=0.25)
ax.legend(frameon=False)

ax = axs[1, 1]
ax.plot(xs, eff, marker="o", linewidth=2.5, color="#9333ea")
ax.axhline(100, linestyle="--", linewidth=1.2, color=gray)
ax.set_title("Parallel efficiency")
ax.set_xlabel("CPU threads")
ax.set_ylabel("efficiency (%)")
ax.set_xticks(xs)
ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.25)

fig.suptitle("Ainfer INT8 thread scaling: 1–16 threads", fontsize=16, fontweight="bold", y=0.98)
fig.text(0.5, 0.01, "Nanbeige 4.3 3B · prompt=1+1= · ctx=32 · 3 serial runs/config · current INT8 path · error band=min–max",
         ha="center", fontsize=9, color="#4b5563")
fig.tight_layout(rect=[0, 0.04, 1, 0.95])
fig.savefig(out_path, bbox_inches="tight")
fig.savefig(svg_path, bbox_inches="tight")

with md_path.open("w", encoding="utf-8") as f:
    f.write("# INT8 线程扩展性测试\n\n")
    f.write("条件：Nanbeige 4.3 3B，`prompt=1+1=`，`ctx=32`，每个线程数 3 次串行运行；没有并行启动多个推理进程。\n\n")
    f.write("| threads | median token/s | min | max | ms/token | speedup | efficiency |\n|---:|---:|---:|---:|---:|---:|---:|\n")
    for x in summary:
        f.write(f"| {x['threads']} | {x['median']:.4f} | {x['min']:.4f} | {x['max']:.4f} | {x['latency_ms']:.2f} | {x['speedup']:.2f}x | {x['efficiency']:.1f}% |\n")
    f.write("\n注：这里的带宽和效率是软件吞吐扩展性指标，不等同于硬件 PMU 测得的 DRAM 带宽。\n")

print(out_path)
print(svg_path)
print(md_path)
