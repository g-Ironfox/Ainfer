from pathlib import Path
import csv
import statistics
import matplotlib.pyplot as plt

root = Path(r'D:\Ainfer')
source = root / 'build' / 'q6-unpack-full.csv'
png = root / 'build' / 'q6-unpack-full.png'
svg = root / 'build' / 'q6-unpack-full.svg'
rows = []
with source.open(newline='', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        rows.append({
            'variant': row['variant'],
            'threads': int(row['threads']),
            'tok_s': float(row['decode_tok_s']),
        })
threads = sorted({r['threads'] for r in rows})
colors = {'scalar': '#64748b', 'simd': '#2563eb'}
labels = {'scalar': 'Q6 scalar unpack', 'simd': 'Q6 SIMD unpack'}
summary = []
fig, ax = plt.subplots(figsize=(9.2, 5.4), dpi=170)
fig.patch.set_facecolor('white')
for variant in ('scalar', 'simd'):
    medians, low, high = [], [], []
    for t in threads:
        vals = [r['tok_s'] for r in rows if r['variant'] == variant and r['threads'] == t]
        med = statistics.median(vals)
        medians.append(med)
        low.append(med - min(vals))
        high.append(max(vals) - med)
        summary.append((variant, t, med, min(vals), max(vals)))
    ax.errorbar(threads, medians, yerr=[low, high], color=colors[variant], label=labels[variant],
                marker='o', markersize=7, linewidth=2.4, capsize=4, elinewidth=1.2)
    for x, y in zip(threads, medians):
        ax.annotate(f'{y:.2f}', (x, y), xytext=(0, 8 if variant == 'simd' else -15),
                    textcoords='offset points', ha='center', fontsize=8, color=colors[variant])
ax.set_title('Q6_K unpack path: decode throughput vs. threads', fontsize=13, pad=12)
ax.set_xlabel('CPU threads')
ax.set_ylabel('Decode throughput (token/s)')
ax.set_xticks(threads, [str(t) for t in threads])
ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.25)
ax.legend(frameon=False, loc='upper left')
fig.text(0.5, 0.015, 'Nanbeige 4.3 3B · INT8 matvec · 5 runs per point · 7 decode steps/run · whiskers = observed min–max',
         ha='center', fontsize=8.5, color='#475569')
fig.tight_layout(rect=[0, 0.055, 1, 1])
fig.savefig(png, bbox_inches='tight')
fig.savefig(svg, bbox_inches='tight')
print(f'PNG: {png}')
print(f'SVG: {svg}')
print('variant,threads,median_tok_s,min_tok_s,max_tok_s')
for variant, t, med, mn, mx in summary:
    print(f'{variant},{t},{med:.3f},{mn:.3f},{mx:.3f}')
