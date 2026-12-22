from pathlib import Path
import csv
import matplotlib.pyplot as plt

root = Path(r'D:\Ainfer')
csv_path = root / 'build' / 'roofline-benchmark.csv'
out_path = root / 'build' / 'roofline-benchmark.png'
svg_path = root / 'build' / 'roofline-benchmark.svg'

rows = []
with csv_path.open(newline='', encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        rows.append({
            'mode': r['mode'],
            'threads': int(r['threads']),
            'decode_tok_s': float(r['decode_tok_s']),
        })

# Source-level estimate: one decode forward scans ~4,147,697,664 bytes.
weight_bytes = 4_147_697_664
for r in rows:
    r['bandwidth_gib_s'] = weight_bytes * r['decode_tok_s'] / (1024**3)

colors = {'fp32': '#2563eb', 'int8': '#dc2626'}
labels = {'fp32': 'FP32', 'int8': 'INT8'}
threads = sorted({r['threads'] for r in rows})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.8), dpi=160)
fig.patch.set_facecolor('white')

for mode in ['fp32', 'int8']:
    part = sorted((r for r in rows if r['mode'] == mode), key=lambda x: x['threads'])
    xs = [r['threads'] for r in part]
    ys = [r['decode_tok_s'] for r in part]
    bs = [r['bandwidth_gib_s'] for r in part]
    ax1.plot(xs, ys, marker='o', linewidth=2.5, markersize=7, color=colors[mode], label=labels[mode])
    ax2.plot(xs, bs, marker='o', linewidth=2.5, markersize=7, color=colors[mode], label=labels[mode])
    for x, y in zip(xs, ys):
        ax1.annotate(f'{y:.2f}', (x, y), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=8, color=colors[mode])

ax1.set_title('Decode throughput vs. CPU threads', fontsize=13, pad=12)
ax1.set_xlabel('Threads')
ax1.set_ylabel('Decode throughput (token/s)')
ax1.set_xscale('log', base=2)
ax1.set_xticks(threads, [str(x) for x in threads])
ax1.set_ylim(bottom=0)
ax1.grid(True, which='major', alpha=0.25)
ax1.legend(frameon=False, loc='upper left')

ax2.set_title('Estimated logical weight traffic', fontsize=13, pad=12)
ax2.set_xlabel('Threads')
ax2.set_ylabel('Effective weight traffic (GiB/s)')
ax2.set_xscale('log', base=2)
ax2.set_xticks(threads, [str(x) for x in threads])
ax2.set_ylim(bottom=0)
ax2.grid(True, which='major', alpha=0.25)
ax2.legend(frameon=False, loc='upper left')

fig.suptitle('Ainfer roofline probe: FP32 vs INT8', fontsize=16, fontweight='bold', y=0.98)
fig.text(0.5, 0.01, 'Nanbeige 4.3 3B · prompt=1+1= · ctx=32 · one run/config · bandwidth is a source-level estimate, not a DRAM counter',
         ha='center', fontsize=9, color='#4b5563')
fig.tight_layout(rect=[0, 0.055, 1, 0.93])
fig.savefig(out_path, bbox_inches='tight')
fig.savefig(svg_path, bbox_inches='tight')
print(out_path)
print(svg_path)
