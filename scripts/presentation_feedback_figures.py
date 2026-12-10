#!/usr/bin/env python3
"""Regenerate two presentation chart assets from audited project results."""
from pathlib import Path
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/presentation-feedback'
SOURCE = ROOT / '6b1acd50a786b1711b8e1e8d/data/paper_results.json'
CHART_DATA = OUT / 'chart-data.json'
if SOURCE.exists():
    D = json.loads(SOURCE.read_text())
    source_path = str(SOURCE.relative_to(ROOT))
    source_sha256 = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    archived = None
else:
    archived = json.loads(CHART_DATA.read_text())
    D = None
    source_path = archived['noise_source']
    source_sha256 = archived['noise_source_sha256']
OUT.mkdir(parents=True, exist_ok=True)
NAVY, TEAL, ORANGE, GRAY = '#23466d', '#008775', '#cf6b28', '#6c7480'
INK, LIGHT = '#172638', '#e4e9ee'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 16,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK,
    'ytick.color': INK, 'axes.edgecolor': '#aeb7c0',
    'svg.fonttype': 'none', 'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
})


def save(fig, stem):
    svg_path = OUT / f'{stem}.svg'
    fig.savefig(svg_path)
    svg_path.write_text('\n'.join(line.rstrip() for line in svg_path.read_text().splitlines()) + '\n')
    fig.savefig(OUT / f'{stem}.png', dpi=180)
    plt.close(fig)


def archived_row(label):
    return np.array(next(row['seed_success_percent'] for row in archived['noise_rows'] if row['label'] == label))


def fixed(arm):
    if D is not None:
        return np.array([x['success_rate'] * 100 for x in D['fixed'][arm]])
    labels = {'upstream': 'Original DPPO', 'correlated': 'Natural correlation',
              'permuted': 'Permuted correlation', 'scaled': 'Stronger iid'}
    return archived_row(labels[arm])


def learned(arm):
    if D is not None:
        return np.array([x['paired_success_rate_500'] * 100 for x in D['learned'] if x['arm'] == arm])
    labels = {'matched-iid': 'Matched iid', 'fixed-late': 'Fixed correlation',
              'learned-shared': 'Learned shared', 'learned-per-step': 'Learned per step'}
    return archived_row(labels[arm])


fig = plt.figure(figsize=(14, 8))
ax = fig.add_axes([0.285, 0.24, 0.60, 0.61])
fig.text(.045, .955, 'Noise results depend on the comparison', fontsize=24, weight='bold')
fig.text(.045, .904, 'Square task, 2.16M training interactions per seed, 500 evaluation episodes per policy', fontsize=15, color=GRAY)
rows = [
    (9.0, 'Original DPPO', fixed('upstream'), GRAY),
    (8.0, 'Natural correlation', fixed('correlated'), NAVY),
    (7.0, 'Permuted correlation', fixed('permuted'), TEAL),
    (6.0, 'Stronger iid', fixed('scaled'), ORANGE),
    (3.5, 'Matched iid', learned('matched-iid'), GRAY),
    (2.5, 'Fixed correlation', learned('fixed-late'), NAVY),
    (1.5, 'Learned shared', learned('learned-shared'), ORANGE),
    (0.5, 'Learned per step', learned('learned-per-step'), TEAL),
]
for y, name, values, color in rows:
    mean, sd = np.mean(values), np.std(values, ddof=1)
    ax.errorbar(mean, y, xerr=sd, fmt='D', color=color, ecolor=color,
                elinewidth=2.5, capsize=5, markersize=8, markeredgecolor='white', zorder=4)
    ax.scatter(values, y + np.array([-.12, 0, .12]), s=46, facecolors='white', edgecolors=color, linewidths=1.8, zorder=5)
    ax.text(-.025, y, name, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=16)
    ax.text(1.02, y, f'{mean:.2f}%', transform=ax.get_yaxis_transform(), va='center', fontsize=17, weight='bold', color=color)
ax.text(-.40, 9.8, 'Fixed-noise study: all 20 denoising steps', transform=ax.get_yaxis_transform(), fontsize=17, weight='bold')
ax.text(-.40, 4.3, 'Learned-noise study: final 10 steps', transform=ax.get_yaxis_transform(), fontsize=17, weight='bold')
ax.axhline(4.95, color=LIGHT, linewidth=1.5, xmin=-.40, xmax=1.15, clip_on=False)
ax.set_xlim(60, 90)
ax.set_ylim(-.1, 10.15)
ax.set_xticks(np.arange(60, 91, 5))
ax.set_yticks([])
ax.set_xlabel('Final success (%)', fontsize=18, labelpad=10)
ax.grid(axis='x', color=LIGHT, linewidth=1, zorder=0)
for s in ['left', 'top', 'right']:
    ax.spines[s].set_visible(False)
legend = [
    Line2D([0], [0], color=INK, marker='D', markersize=7, linewidth=2, label='Mean and sample SD'),
    Line2D([0], [0], color='none', marker='o', markeredgecolor=INK, markerfacecolor='white', markersize=7, label='Individual training seeds'),
]
fig.legend(handles=legend, loc='lower left', bbox_to_anchor=(.28, .095), frameon=False, ncol=2, fontsize=14)
fig.text(.045, .052, 'Compare within each study. Stronger iid matches physical dispersion only at the frozen BC policy.', fontsize=13, color=GRAY)
fig.text(.045, .019, 'The late-stage study has no physical-strength-matched iid control. Error bars are seed SD, not confidence intervals.', fontsize=13, color=GRAY)
save(fig, 'noise-study-success')

fig = plt.figure(figsize=(14, 7.7))
fig.text(.045, .94, 'A one-step student cuts inference time, with similar observed success', fontsize=23, weight='bold')
fig.text(.045, .887, 'Square task, one trained teacher-student pair, 500 fresh paired evaluation episodes', fontsize=16, color=GRAY)
ax1 = fig.add_axes([.19, .31, .29, .44])
ax2 = fig.add_axes([.64, .31, .31, .44])
ys = np.array([1, 0])
labels = ['DPPO teacher', 'One-step student']
colors = [NAVY, TEAL]
ax1.barh(ys, [74.2,75.0], color=colors, height=.32)
for y, val, c in zip(ys, [74.2,75.0], colors):
    ax1.text(val+2, y, f'{val:.1f}%', va='center', fontsize=22, weight='bold', color=c)
ax1.set_yticks(ys, labels, fontsize=16)
ax1.set_xlim(0, 100)
ax1.set_xticks([0, 25, 50, 75, 100])
ax1.set_ylim(-.6, 1.65)
ax1.set_xlabel('Fresh-test success (%)', fontsize=17, labelpad=12)
ax1.set_title('Task performance', fontsize=21, weight='bold', pad=17)
ax1.grid(axis='x', color=LIGHT, zorder=0)
ax1.set_axisbelow(True)
ax2.scatter([7.8,.068], ys, color=colors, s=170, zorder=4)
for y, val, label, c in zip(ys, [7.8,.068], ['7.80 ms','0.068 ms'], colors):
    ax2.annotate(label, (val,y), xytext=(-12,20) if val>1 else (12,20), textcoords='offset points', ha='right' if val>1 else 'left', fontsize=22, weight='bold', color=c)
ax2.set_xscale('log')
ax2.set_xlim(.01, 20)
ax2.set_ylim(-.6, 1.65)
ax2.set_yticks(ys, ['Teacher','Student'], fontsize=16)
ax2.set_xticks([.01,.1,1,10], ['0.01','0.1','1','10'])
ax2.minorticks_off()
ax2.grid(axis='x', color=LIGHT)
ax2.set_xlabel('Median policy-call latency (ms, log scale)', fontsize=16, labelpad=12)
ax2.set_title('About 115 times faster', fontsize=21, weight='bold', pad=17)
for ax in [ax1,ax2]:
    ax.tick_params(axis='y', length=0, pad=10)
    for s in ['left','top','right']:
        ax.spines[s].set_visible(False)
fig.text(.045,.16, 'Success difference: +0.8 percentage points; reported paired 95% interval [-4.0, +5.6].', fontsize=15)
fig.text(.045,.105, 'Latency: batch one on the same RTX PRO 6000 GPU. This excludes simulation and observation transfer.', fontsize=14, color=GRAY)
fig.text(.045,.055, 'Distillation adds about 424k collection interactions. The timing result measures policy calls, not full control-loop speed.', fontsize=14, color=GRAY)
save(fig, 'distillation-success-and-latency')

meta = {
  'noise_source': source_path,
  'noise_source_sha256': source_sha256,
  'noise_rows': [{ 'label':name, 'seed_success_percent': values.tolist(), 'mean_percent': float(np.mean(values)), 'sample_sd_percent':float(np.std(values,ddof=1))} for y,name,values,color in rows],
  'distillation_source': 'docs/ONE_STEP_DPPO.html at git revision b097f42de3f6ec916969a30c52ead4bc5d83b110; extracted in Overleaf SOURCE_NOTES.md',
  'distillation': {'fresh_success_teacher_percent':74.2,'fresh_success_student_percent':75.0,'median_teacher_ms':7.80,'median_student_ms':0.068,'latency_ratio':7.80/.068,'trained_pairs':1,'fresh_paired_episodes':500,'extra_collection_interactions':424000,'reported_paired_success_difference_95ci_pp':[-4.0,5.6]},
}
(OUT/'chart-data.json').write_text(json.dumps(meta,indent=2)+'\n')
(OUT/'captions.txt').write_text('''noise-study-success.svg / .png
Final Square success after 2.16M training interactions. Diamonds and horizontal bars show the three-seed mean and sample standard deviation; hollow circles show individual seeds. Each trained policy was audited on 500 matched episodes with the common upstream low-noise evaluation sampler. The two blocks are separate studies with different covariance placement and likelihood paths. The all-stage stronger-iid arm matches frozen-BC physical dispersion, not necessarily exploration throughout learning. The late-stage study lacks a physically strength-matched iid arm. Do not pool controls or rank cross-block differences as causal schedule effects.

distillation-success-and-latency.svg / .png
The final one-step student and its separate DPPO teacher achieved 75.0% and 74.2% success on 500 fresh paired episodes. The reported paired difference interval is [-4.0,+5.6] percentage points, so the result does not establish improvement or equivalence. Median batch-one GPU policy-call latency was 0.068 versus 7.80 ms (approximately 115 times faster), measured on the same RTX PRO 6000 with on-device input, ten warm-ups, and 100 CUDA-synchronized calls. This excludes simulator and observation-transfer time. One trained pair; distillation adds 416k training-collection plus 8k validation-collection interactions. The teacher uses 20 denoising stages but 30 denoiser forwards in the released implementation. Numbers are transcribed from the teammate's report at b097f42 and have not been independently recalculated from raw episode or timing records.

Provenance
Noise chart: 6b1acd50a786b1711b8e1e8d/data/paper_results.json (source hashes inside JSON). If the separate Overleaf checkout is unavailable, the generator uses committed chart-data.json and retains its original source path and SHA-256 hash.
Distillation: docs/ONE_STEP_DPPO.html on frank/dppo-one-step at b097f42de3f6ec916969a30c52ead4bc5d83b110; integration provenance in 6b1acd50a786b1711b8e1e8d/SOURCE_NOTES.md.
Regenerate with python3 scripts/presentation_feedback_figures.py (NumPy and Matplotlib required).
''')
print('Created chart assets in', OUT)
