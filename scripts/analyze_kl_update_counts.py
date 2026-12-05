#!/usr/bin/env python3
"""Descriptive actor-count analysis; no causal fit from six adaptive runs."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checks/results/square-screen/kl-budget"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def association(x, y, labels):
    """Report sensitivity, not a p-value for dependent arm/seed observations."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return {
        "pearson_r": float(np.corrcoef(x, y)[0, 1]),
        "leave_one_run_out": {
            label: float(np.corrcoef(np.delete(x, i), np.delete(y, i))[0, 1])
            for i, label in enumerate(labels)
        },
    }


def main():
    paths = {
        "budget_analysis": OUT / "analysis.json",
        "metadata": ROOT / "checks/results/square-kl-budget-v13/completed-metadata.json",
        "mechanisms": ROOT / "checks/results/square-screen/mechanisms/analysis.json",
        "crossover": ROOT / "checks/results/square-screen/crossover/analysis.json",
    }
    data = {key: json.loads(path.read_text()) for key, path in paths.items()}
    budget, metadata = data["budget_analysis"], data["metadata"]
    assert budget["status"] == "passed" and len(budget["runs"]) == 6
    assert sha(paths["metadata"]) == budget["metadata_sha256"]
    assert sha(paths["mechanisms"]) == budget["v11_mechanism_analysis_sha256"]
    old_scores = {(r["seed"], r["arm"], r["iteration"]): r["success_rate"]
                  for r in data["mechanisms"]["runs"]}
    old_drift = {(r["seed"], r["arm"]): r["mean"]
                 for r in data["crossover"]["common_iid_metric_drift"]
                 if r["reference"] == "bc" and r["iteration"] == 30}
    runs = []
    for run in budget["runs"]:
        seed, arm = run["seed"], run["arm"]
        rows = metadata["files"][f"log/seed-{seed}-{arm}/training/kl-budget-diagnostics.jsonl"]["data"]
        updates = [r for r in rows if r["actor_proposals"]]
        assert [r["iteration"] for r in updates] == [i for i in range(2, 30) if i % 10]
        counts = []
        for row in updates:
            proposals = row["actor_proposals"]
            assert all(0 < p["fraction"] <= 1 for p in proposals)
            assert len(proposals) + row["actor_steps_skipped"] == 200
            assert row["critic_minibatches"] == 200
            counts.append(len(proposals))
        assert sum(counts) == run["accepted_actor_proposals"]
        phases = []
        for cp in [10, 20, 30]:
            window = [r for r in updates if cp - 10 <= r["iteration"] < cp]
            retained = sum(len(r["actor_proposals"]) for r in window)
            new_score = run["checkpoints"][str(cp)]["success_rate"]
            old_score = old_scores[(seed, arm, cp)]
            phases.append({
                "checkpoint": cp, "actor_rounds": len(window),
                "accepted_actor_proposals": retained,
                "retention_fraction": retained / (200 * len(window)),
                "cumulative_actor_proposals": sum(len(r["actor_proposals"]) for r in updates if r["iteration"] < cp),
                "capped_success": new_score, "uncapped_success": old_score,
                "success_change_pp": 100 * (new_score - old_score),
            })
        fractions = [p["fraction"] for row in updates for p in row["actor_proposals"]]
        old_final_drift = old_drift[(seed, arm)]
        runs.append({
            "seed": seed, "arm": arm,
            "accepted_actor_proposals": sum(counts),
            "retention_fraction": sum(counts) / 5200,
            "sum_of_step_fractions": sum(fractions),
            "round_iterations": [r["iteration"] for r in updates],
            "actor_proposals_by_round": counts,
            "first_round_accepted": counts[0],
            "first_round_last_step_fraction": updates[0]["actor_proposals"][-1]["fraction"],
            "rounds_stopping_on_first_proposal": sum(c == 1 for c in counts),
            "phases": phases,
            "final_success": phases[-1]["capped_success"],
            "final_success_change_pp": phases[-1]["success_change_pp"],
            "old_bc_drift": old_final_drift,
            "new_bc_drift": run["final_bc_drift_common_iid"],
            "relative_bc_drift_change": run["final_bc_drift_common_iid"] / old_final_drift - 1,
            "mean_guard_holdout_kl": run["mean_guard_holdout_kl"],
        })
    labels = [f"{r['arm']}-s{r['seed']}" for r in runs]
    counts = [r["accepted_actor_proposals"] for r in runs]
    scores = [r["final_success"] for r in runs]
    changes = [r["final_success_change_pp"] for r in runs]
    phase_means = [{
        "checkpoint": cp,
        **{key: float(np.mean([r["phases"][i][key] for r in runs]))
           for key in ["retention_fraction", "capped_success", "uncapped_success", "success_change_pp"]},
    } for i, cp in enumerate([10, 20, 30])]
    paired_seed_differences = []
    for seed in range(3):
        natural = next(r for r in runs if r["seed"] == seed and r["arm"] == "correlated")
        permuted = next(r for r in runs if r["seed"] == seed and r["arm"] == "permuted")
        paired_seed_differences.append({
            "seed": seed,
            "permuted_minus_natural_actor_proposals": permuted["accepted_actor_proposals"] - natural["accepted_actor_proposals"],
            "permuted_minus_natural_final_success_pp": 100 * (permuted["final_success"] - natural["final_success"]),
            "permuted_minus_natural_cap_effect_pp": permuted["final_success_change_pp"] - natural["final_success_change_pp"],
        })
    mean_per_round = float(np.mean(counts) / 26)
    report = {
        "status": "passed", "date": "2026-12-05",
        "source_artifacts": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in paths.values()],
        "scope": "Six adaptively capped runs, three paired training seeds, reused 500-reset audit cohort. Descriptive associations only; checkpoints and arms are not independent extra training replications.",
        "identification_limit": "Update count is chosen by the KL guard, not randomized. It depends on update geometry and visited states, which also affect reward. No causal share of the performance loss is identified.",
        "runs": runs, "phase_means": phase_means, "paired_seed_differences": paired_seed_differences,
        "associations": {
            "count_vs_final_success": association(counts, scores, labels),
            "count_vs_success_change": association(counts, changes, labels),
            "count_vs_final_bc_drift": association(counts, [r["new_bc_drift"] for r in runs], labels),
            "final_bc_drift_vs_success_change": association([r["new_bc_drift"] for r in runs], changes, labels),
        },
        "prospective_count_control": {
            "status": "proposed_only_not_implemented_or_submitted",
            "pooled_capped_proposals_per_actor_round": mean_per_round,
            "fixed_full_actor_steps_per_round": round(mean_per_round),
            "actor_rounds": 26, "total_actor_steps": 26 * round(mean_per_round),
            "selection": "Round pooled proposal count per round; no reward tuning. Matches overall count approximately, not adaptive timing, fractional steps, or achieved KL.",
        },
    }
    (OUT / "update-count-analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot(runs)
    print(json.dumps({key: report[key] for key in ["phase_means", "paired_seed_differences", "associations", "prospective_count_control"]}, indent=2))


def plot(runs):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained", gridspec_kw={"width_ratios": [1, 1.5]})
    colors = {"correlated": "#2563eb", "permuted": "#c56d0b"}
    for arm, color in colors.items():
        group = [r for r in runs if r["arm"] == arm]
        axes[0].scatter([r["accepted_actor_proposals"] for r in group],
                        [r["final_success_change_pp"] for r in group],
                        color=color, s=55, label="Natural" if arm == "correlated" else "Permuted")
        for r in group:
            axes[0].annotate(f"s{r['seed']}", (r["accepted_actor_proposals"], r["final_success_change_pp"]),
                             xytext=(5, 5), textcoords="offset points", color=color, fontsize=9)
    axes[0].axhline(0, color="#888", linewidth=1)
    axes[0].set(xlabel="Accepted actor proposals (uncapped: 5,200)", ylabel="Success change from own uncapped run (pp)",
                title="Counts track part of the variation", ylim=(-16, 1), xlim=(1000, 3400))
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].spines[["top", "right"]].set_visible(False)
    values = np.array([r["actor_proposals_by_round"] for r in runs])
    im = axes[1].imshow(values, vmin=0, vmax=200, aspect="auto", cmap="viridis")
    ticks = [0, 3, 7, 8, 12, 16, 17, 21, 25]
    axes[1].set(xticks=ticks, xticklabels=[runs[0]["round_iterations"][i] for i in ticks],
                yticks=np.arange(6), yticklabels=[f"{'Natural' if r['arm']=='correlated' else 'Permuted'} s{r['seed']}" for r in runs],
                xlabel="Training iteration (evaluation rounds omitted)", title="The cap changes when updates happen")
    for x in [7.5, 16.5]:
        axes[1].axvline(x, color="white", linewidth=1)
    fig.colorbar(im, ax=axes[1], label="Accepted actor proposals per round", shrink=.8)
    fig.suptitle("KL-budget diagnostics: six runs, three paired seeds\nUpdate counts are adaptive outcomes, not randomized treatments.", fontsize=11)
    fig.savefig(OUT / "update-count.png", dpi=180)
    fig.savefig(OUT / "update-count.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
