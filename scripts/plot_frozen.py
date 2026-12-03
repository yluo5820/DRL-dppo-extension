#!/usr/bin/env python3
"""Plot completed frozen-policy diagnostics; uncertainty is within one BC policy."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    directory = args.directory.resolve()
    report = json.loads((directory / "summary.json").read_text())
    assert report["status"] == "passed", "Do not plot incomplete diagnostics as final results"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    styles = {"upstream":("Upstream", "#52525B"), "iid":("IID", "#A1A1AA"),
              "corr_05":("Corr .5", "#2563EB"), "perm_05":("Shuffled .5", "#D97706"),
              "corr_08":("Corr .8", "#7C3AED"), "corr_01":("Corr .1", "#059669"),
              "late_corr_05":("Late corr .5", "#0891B2"), "late_perm_05":("Late shuffled .5", "#C2410C")}
    variants = [v for v in styles if v in report["conditional"]]
    labels = [styles[v][0] for v in variants]
    colors = [styles[v][1] for v in variants]
    rng = np.random.default_rng(671)
    def interval(values):
        draws = rng.integers(0, len(values), size=(5000, len(values)))
        return np.quantile(values[draws].mean(axis=1), [.025, .975])
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.labelcolor": "#27272A"})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.3), layout="constrained")
    x = np.arange(len(variants))
    rates = np.array([report["rollouts"][v]["success_rate"] for v in variants])
    intervals = np.array([report["rollouts"][v]["success_wilson_95"] for v in variants])
    axes[0,0].bar(x, rates*100, color=colors)
    axes[0,0].errorbar(x, rates*100, yerr=np.stack([rates-intervals[:,0], intervals[:,1]-rates])*100,
                     fmt="none", ecolor="#27272A", capsize=3)
    axes[0,0].axhline(report["rollouts"]["bc_eval"]["success_rate"]*100, color="#18181B", linestyle=":", label="BC evaluation sampler")
    axes[0,0].set(ylabel="Success (%)", ylim=(0, 100), title="A  Task performance under exploration")
    axes[0,0].legend(frameon=False, fontsize=8)
    rows = []
    iid_actions = np.load(directory / "conditional-iid.npz")["actions"] if "iid" in variants else None
    mean_shifts = {}
    for i, variant in enumerate(variants):
        with np.load(directory / f"conditional-{variant}.npz") as data:
            if iid_actions is not None:
                delta = data["actions"] - iid_actions
                raw = np.square(delta.mean(axis=1)).sum(axis=(1,2))
                sampling_error = delta.var(axis=1, ddof=1).sum(axis=(1,2))/delta.shape[1]
                mean_shifts[variant] = {"mean_shift_squared_raw":float(raw.mean()),
                    "mean_shift_squared_bias_corrected":float((raw-sampling_error).mean()),
                    "paired_change_variance":float(sampling_error.mean()*delta.shape[1]),
                    "samples":delta.shape[1], "states":delta.shape[0],
                    "note":"Bias correction subtracts paired sample-mean estimation variance; the corrected estimator can be negative near zero."}
            action_var = data["per_state_variance_trace"]
            sum_action_var = float(data["actions"].sum(axis=2).var(axis=1, ddof=1).sum(axis=-1).mean())
            sum_translation_var = float(data["actions"][:, :, :, :3].sum(axis=2).var(axis=1, ddof=1).sum(axis=-1).mean())
        with np.load(directory / f"branches-{variant}.npz") as data:
            eef_var = data["eef_variance_trace"] * 1e6
        with np.load(directory / f"rollouts-{variant}.npz") as data:
            chunk_actions = data["actions"]
            boundary_difference = chunk_actions[:, 1:, 0] - chunk_actions[:, :-1, -1]
            full_sequence = chunk_actions.reshape(len(chunk_actions), -1, chunk_actions.shape[-1])
            boundary_roughness = float(np.square(boundary_difference).mean())
            full_roughness = float(np.square(np.diff(full_sequence, axis=1)).mean())
        for ax, values in [(axes[0,1], action_var), (axes[1,0], eef_var)]:
            ci = interval(values)
            ax.bar(i, values.mean(), color=colors[i])
            ax.errorbar(i, values.mean(), yerr=np.array([[values.mean()-ci[0]], [ci[1]-values.mean()]]), fmt="none", ecolor="#27272A", capsize=3)
        stages = report["conditional"][variant]["stage_replacement_influence"]
        axes[1,1].plot([item["reverse_stage"] for item in stages], [item["mean_square_gain"] for item in stages],
                       "o-", color=colors[i], label=labels[i], markersize=4)
        rows.append({"variant":variant, "success_rate":rates[i], "action_variance_trace":float(action_var.mean()),
                     "eef_variance_trace_mm2":float(eef_var.mean()),
                     "across_chunk_action_difference_sq":boundary_roughness,
                     "full_sequence_action_difference_sq":full_roughness,
                     "conditional_sum_action_variance_trace":sum_action_var,
                     "conditional_sum_translation_variance_trace":sum_translation_var,
                     "centered_adjacent_action_correlation":report["conditional"][variant]["centered_adjacent_correlation"]})
    axes[0,1].set(ylabel="Conditional action variance (trace)", title="B  Randomness reaching final actions")
    axes[1,0].set(ylabel="Conditional end-effector variance (mm²)", title="C  Physical diversity after 40 steps")
    axes[1,1].set(xlabel="Reverse stage (0 = first, 19 = last)", ylabel="Final action change / injected change (squared)",
                  yscale="log", title="D  Influence of replacing one noise draw")
    axes[1,1].legend(frameon=False, fontsize=8)
    for ax in [axes[0,0], axes[0,1], axes[1,0]]:
        ax.set_xticks(x, labels, rotation=15)
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("Frozen Can policy: noise structure → actions → environment", fontsize=14)
    fig.supxlabel("One released BC checkpoint. A: 100 episodes/arm, Wilson 95% intervals. B–C: bootstrap over sampled states.\nD is a coupled intervention, not a variance decomposition; final-stage gain = 1 is a sampler sanity check.", fontsize=9)
    fig.savefig(directory / "frozen-diagnostics.png", dpi=180)
    fig.savefig(directory / "frozen-diagnostics.pdf")
    with (directory / "comparison.csv").open("w") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    effects = {}
    for a, b in [("corr_05", "iid"), ("corr_05", "perm_05"), ("corr_08", "corr_05"),
                 ("corr_01", "iid"), ("late_corr_05", "iid"), ("late_corr_05", "corr_05"), ("late_corr_05", "late_perm_05")]:
        if a not in variants or b not in variants:
            continue
        with np.load(directory / f"branches-{a}.npz") as da, np.load(directory / f"branches-{b}.npz") as db:
            np.testing.assert_array_equal(da["seeds"], db["seeds"])
            delta = (da["eef_variance_trace"]-db["eef_variance_trace"]) * 1e6
            effects[f"{a}_minus_{b}"] = {"eef_variance_trace_difference_mm2":float(delta.mean()),
                                         "paired_start_state_bootstrap_95":interval(delta).tolist()}
    (directory / "branch-paired-effects.json").write_text(json.dumps(effects, indent=2)+"\n")
    (directory / "conditional-mean-shifts.json").write_text(json.dumps(mean_shifts, indent=2)+"\n")
    print(json.dumps({"comparison":rows, "branch_paired_effects":effects}, indent=2))


if __name__ == "__main__":
    main()
