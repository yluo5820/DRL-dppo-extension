#!/usr/bin/env python3
"""Plot a completed frozen-policy noise-strength calibration and fresh validation."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    report = json.loads((root / "calibration.json").read_text())
    assert report["status"] == "passed"
    calibration = json.loads((root / "calibration/summary.json").read_text())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained")
    grid = report["grid"]
    y = [calibration[f"iid_{scale:g}"]["mean_conditional_eef_variance_m2"]*1e6 for scale in grid]
    target = calibration["corr_01"]["mean_conditional_eef_variance_m2"]*1e6
    axes[0].plot(grid, y, "o-", color="#64748B", label="Independent noise")
    axes[0].axhline(target, color="#2563EB", linestyle="--", label="Correlated rho = 0.1")
    selected = report["selected_scale"]
    axes[0].scatter([selected], [y[grid.index(selected)]], color="#059669", s=90, zorder=3,
                    label=f"Selected scale: {selected:g}")
    axes[0].set(xlabel="Independent-noise standard-deviation multiplier", ylabel="Conditional EEF endpoint variance (mm²)",
                title="A  Calibration: 20 starts × 8 noise draws")
    axes[0].legend(frameon=False, fontsize=8)
    names = ["iid", "corr_01", "permuted_01", "scaled"]
    labels = ["IID", "Corr .1", "Permuted .1", f"IID × {selected:g}"]
    colors = ["#64748B", "#2563EB", "#D97706", "#059669"]
    draws = np.random.default_rng(7821).integers(0, 40, (5000, 40))
    for i, name in enumerate(names):
        values = np.load(root / f"validation/{name}.npz")["eef_variance_trace"]*1e6
        lo, hi = np.quantile(values[draws].mean(1), [.025, .975])
        axes[1].bar(i, values.mean(), color=colors[i])
        axes[1].errorbar(i, values.mean(), yerr=[[values.mean()-lo], [hi-values.mean()]],
                         fmt="none", ecolor="#27272A", capsize=4)
    axes[1].set(xticks=range(4), xticklabels=labels, ylabel="Conditional EEF endpoint variance (mm²)",
                title="B  Validation: 40 fresh starts × 12 draws")
    for axis in axes:
        axis.grid(axis="y", alpha=.18)
        axis.set_axisbelow(True)
    ratio = report["validation_ratios"]["scaled"]
    low, high = ratio["paired_start_bootstrap_95"]
    fig.suptitle("Matching physical exploration strength before PPO", fontsize=14)
    fig.supxlabel(f"40 physical steps; one frozen BC checkpoint. Scale selected without rewards.\n"
                  f"B error bars: 95% bootstrap intervals over initial states.\n"
                  f"Validation scaled-IID / correlated variance: {ratio['ratio_to_correlated']:.3f} "
                  f"(paired-start 95% interval {low:.3f}–{high:.3f}); a local match, not equivalence during learning.", fontsize=9)
    fig.savefig(root / "noise-calibration.png", dpi=180)
    fig.savefig(root / "noise-calibration.pdf")
    print(root / "noise-calibration.png")


if __name__ == "__main__":
    main()
