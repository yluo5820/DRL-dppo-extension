#!/usr/bin/env python3
"""Draw the completed Square primary comparison without hiding seed variation."""
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data = json.loads((ROOT / "checks/results/square-screen/replication-progress.json").read_text())
arms = ["upstream", "iid", "correlated", "permuted", "scaled"]
labels = ["Original\nDPPO", "Controlled\niid", "Natural\ncorrelation", "Permuted\ncorrelation", "Stronger\niid"]
colors = ["#444444", "#94a3b8", "#2563eb", "#c56d0b", "#16816a"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
for ax, key, ylabel in zip(axes, ["success_rate", "normalized_success_auc"],
                          ["Final audit success (%)", "Normalized learning-curve area (%)"]):
    for i, arm in enumerate(arms):
        values = np.array([data["arms"][arm]["by_seed"][str(s)][key] for s in range(3)])*100
        ax.bar(i, values.mean(), color=colors[i], alpha=.65, width=.7)
        ax.scatter(i+np.array([-.14, 0, .14]), values, color=colors[i], edgecolors="white", zorder=3, s=34)
        ax.text(i, max(values)+1.5, f"{values.mean():.2f}", ha="center", fontsize=9)
    ax.set(xticks=range(5), xticklabels=labels, ylabel=ylabel, ylim=(0, 90 if key=="success_rate" else 70))
    ax.tick_params(axis="x", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Square: 2.16M training interactions per run\nBars: equal-weight means; dots: three training seeds. Audit and learning-curve cohorts differ.", fontsize=11)
out = ROOT / "checks/results/square-screen/baseline-comparison"
fig.savefig(out / "square-final-results.png", dpi=180)
fig.savefig(out / "square-final-results.pdf")
plt.close(fig)
