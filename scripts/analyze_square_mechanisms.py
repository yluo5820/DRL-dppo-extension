#!/usr/bin/env python3
"""Analyze trusted v11 Square artifacts; no policy training or new rollouts.

Episode bootstrap intervals condition on the saved policies. The same episode
indices are resampled across training seeds because the reset cohort is reused.
Branch intervals resample the 20 common starts, retaining their eight draws.
Neither interval estimates uncertainty across new training seeds.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["upstream", "iid", "correlated", "permuted", "scaled"]
ITERS = [10, 20, 30]
PAIRS = [("permuted", "correlated"), ("permuted", "scaled"),
         ("correlated", "scaled"), ("permuted", "upstream")]
LABELS = {"upstream": "Original DPPO", "iid": "IID", "correlated": "Correlated",
          "permuted": "Permuted", "scaled": "Stronger IID"}
COLORS = {"upstream": "#444444", "iid": "#89939f", "correlated": "#2563eb",
          "permuted": "#c56d0b", "scaled": "#07966a"}


def read_json(path):
    return json.loads(path.read_text())


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def metadata_root(seed):
    if seed < 2:
        return ROOT / f"checks/results/cluster/log/square-pilot-v11-s{seed}"
    return ROOT / "checks/results/cluster/square-recovery-v11/recovery"


def raw_root(seed, arm, iteration):
    if seed == 0:
        return metadata_root(seed) / arm / "paired-audit" / f"iteration-{iteration}"
    return ROOT / f"checks/results/cluster/square-mechanism-raw-v11/seed-{seed}/{arm}/iteration-{iteration}"


def interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def paired_estimate(a, b, indices):
    # Inputs [training seed, common reset] or [common reset].
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    across_fixed_policies = delta.mean(axis=0) if delta.ndim == 2 else delta
    return {"difference": float(delta.mean()),
            "fixed_policy_paired_bootstrap_95": interval(across_fixed_policies[indices].mean(axis=1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "checks/results/square-screen/mechanisms")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261204)
    episode_indices = rng.integers(0, 500, (5000, 500))
    branch_indices = rng.integers(0, 20, (5000, 20))
    runs, episodes, branches, diagnostics, sources = {}, {}, {}, {}, []
    reference, branch_reference = None, None
    replication = read_json(ROOT / "checks/results/square-screen/replication-progress.json")
    norm_path = ROOT / "data/robomimic/square/normalization.npz"
    norm_hash = hashlib.sha256(norm_path.read_bytes()).hexdigest()
    assert norm_hash == "68ec0abfd989d5f0121f0e9a1dd074b49f859c167ff941c70d2eff8006074ff3"
    normalization = read_npz(norm_path)
    obs_scale = (normalization["obs_max"]-normalization["obs_min"]+1e-6)/2
    for seed in range(3):
        for arm in ARMS:
            directory = metadata_root(seed) / arm
            audit = read_json(directory / "paired-audit/audit.json")
            assert audit["status"] == "passed"
            for itr in ITERS:
                key = (seed, arm, itr)
                folder = raw_root(seed, arm, itr)
                ep_path = folder / ("episodes.npz" if seed == 0 else "episode-metrics.npz")
                ep, br = read_npz(ep_path), read_npz(folder / "branches.npz")
                if reference is None:
                    reference, branch_reference = ep, br
                for name in ["seeds", "sample_batch_seed", "sample_row"]:
                    np.testing.assert_array_equal(ep[name], reference[name])
                np.testing.assert_allclose(ep["initial"], reference["initial"], rtol=0, atol=1e-6)
                np.testing.assert_array_equal(br["seeds"], branch_reference["seeds"])
                np.testing.assert_allclose(br["initial"], branch_reference["initial"], rtol=0, atol=1e-6)
                assert len(ep["success"]) == 500 and br["endpoints"].shape == (20, 8, 23)
                expected = (ep["rewards"] / 4 >= 1).any(axis=1)
                np.testing.assert_array_equal(expected, ep["success"])
                np.testing.assert_allclose(ep["rewards"].sum(axis=1), ep["episode_return"])
                first = (ep["rewards"] / 4 >= 1).argmax(axis=1)
                np.testing.assert_array_equal(np.where(expected, (first+1)*4, 400), ep["success_time_capped_steps"])
                physical_endpoints = (br["endpoints"][..., :3]+1)*obs_scale[:3]+normalization["obs_min"][:3]
                np.testing.assert_allclose(physical_endpoints.var(axis=1, ddof=1).sum(axis=-1), br["eef_variance_trace"], rtol=1e-10, atol=1e-12)
                saved = audit["checkpoints"][str(itr)]
                assert float(expected.mean()) == saved["success_rate"]
                np.testing.assert_allclose(br["eef_variance_trace"].mean(), saved["exploration"]["mean_conditional_eef_variance_m2"])
                ep["first_chunk_actions"] = ep["actions"][:, 0] if "actions" in ep else ep["first_chunk_actions"]
                ep["first_chunk_roughness"] = np.square(np.diff(ep["first_chunk_actions"], axis=1)).mean(axis=(1, 2))
                episodes[key], branches[key] = ep, br
                runs[key] = {
                    "success_rate": float(ep["success"].mean()),
                    **{name: float(ep[name].mean()) for name in ["episode_return", "success_time_capped_steps", "full_sequence_roughness", "within_chunk_roughness", "boundary_roughness", "first_chunk_roughness", "eef_path_length", "action_outside_unit_fraction"]},
                    "branch_variance_m2": float(br["eef_variance_trace"].mean()),
                    "branch_reward_mean": float(br["episode_return"].mean()),
                    "branch_positive_reward_count": int((br["episode_return"] > 0).sum()),
                    "branch_samples": int(br["episode_return"].size),
                    "checkpoint_sha256": saved["checkpoint_sha256"],
                }
                for source in [ep_path, folder / "branches.npz"]:
                    sources.append({"path": str(source.relative_to(ROOT)), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
            if arm != "upstream":
                path = directory / "training/update-diagnostics.jsonl"
                raw = [json.loads(line) for line in path.read_text().splitlines()]
                rows = [r for r in raw if r.get("loss_calls", 0) and r["iteration"] >= 2]
                assert len(rows) == 26 and all(r["loss_calls"] == 200 for r in rows)
                means = [r["end_update_conditional_kl"]["mean"] for r in rows]
                assert np.isfinite(means).all()
                stages = []
                for lo, hi in [(2, 9), (11, 19), (21, 29)]:
                    selected = [r for r in rows if lo <= r["iteration"] <= hi]
                    stages.append({"iterations": [lo, hi], "updates": len(selected),
                                   "mean_endpoint_kl": float(np.mean([r["end_update_conditional_kl"]["mean"] for r in selected]))})
                diagnostics[(seed, arm)] = {
                    "mean_endpoint_kl": float(np.mean(means)), "median_endpoint_kl": float(np.median(means)),
                    "maximum_endpoint_kl_mean": float(max(means)),
                    "maximum_endpoint_kl_iteration": rows[int(np.argmax(means))]["iteration"],
                    "mean_clip_fraction": float(np.mean([r["clip_fraction"] for r in rows])),
                    "mean_tempered_approx_kl": float(np.mean([r["tempered_approx_kl"] for r in rows])),
                    "final_actor_parameter_l2_from_bc": raw[-1]["actor_parameter_l2_from_bc"],
                    "mean_last_minibatch_gradient_l2": float(np.mean([r["last_minibatch_actor_gradient_l2"] for r in rows])),
                    "by_learning_interval": stages,
                    "series": [{"iteration": r["iteration"], **r["end_update_conditional_kl"]} for r in rows],
                }
                sources.append({"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    comparisons = {}
    for a, b in PAIRS:
        checkpoints = {}
        for itr in ITERS:
            by_seed = []
            for seed in range(3):
                ae, be = episodes[(seed, a, itr)], episodes[(seed, b, itr)]
                both = ae["success"] & be["success"]
                row = {"seed": seed,
                       "a_only_success": int((ae["success"] & ~be["success"]).sum()),
                       "b_only_success": int((~ae["success"] & be["success"]).sum()),
                       "both_success": int(both.sum()),
                       "both_fail": int((~ae["success"] & ~be["success"]).sum()),
                       "common_success_time_difference": float((ae["success_time_capped_steps"]-be["success_time_capped_steps"])[both].mean()),
                       "common_initial_action_rms_difference": float(np.sqrt(np.mean((ae["first_chunk_actions"]-be["first_chunk_actions"])**2))),
                       "branch_variance_ratio": runs[(seed, a, itr)]["branch_variance_m2"] / runs[(seed, b, itr)]["branch_variance_m2"]}
                for metric in ["success", "episode_return", "success_time_capped_steps", "full_sequence_roughness", "first_chunk_roughness"]:
                    row[metric] = paired_estimate(ae[metric], be[metric], episode_indices)
                by_seed.append(row)
            grouped = {metric: paired_estimate(np.stack([episodes[(s, a, itr)][metric] for s in range(3)]),
                                               np.stack([episodes[(s, b, itr)][metric] for s in range(3)]), episode_indices)
                       for metric in ["success", "episode_return", "success_time_capped_steps", "full_sequence_roughness", "first_chunk_roughness"]}
            av = np.stack([branches[(s, a, itr)]["eef_variance_trace"] for s in range(3)]).mean(axis=0)
            bv = np.stack([branches[(s, b, itr)]["eef_variance_trace"] for s in range(3)]).mean(axis=0)
            grouped["branch_variance_ratio"] = {"ratio_of_means": float(av.mean()/bv.mean()),
                                                "fixed_policy_start_bootstrap_95": interval(av[branch_indices].mean(axis=1)/bv[branch_indices].mean(axis=1))}
            checkpoints[str(itr)] = {"by_seed": by_seed, "fixed_three_policy_mean": grouped}
        comparisons[f"{a}_minus_{b}"] = checkpoints

    C = .1 ** np.abs(np.arange(4)[:, None]-np.arange(4)[None, :])
    P = C[[0, 2, 1, 3]][:, [0, 2, 1, 3]]
    np.testing.assert_allclose(np.linalg.eigvalsh(C), np.linalg.eigvalsh(P))
    np.testing.assert_allclose(C.sum(), P.sum())
    chol = np.linalg.cholesky(C)
    kl_bounds = np.linalg.eigvalsh(chol.T @ np.linalg.inv(P) @ chol)[[0, -1]]
    geometry = {"natural_covariance": C.tolist(), "permuted_covariance": P.tolist(),
                "shared_eigenvalues": np.linalg.eigvalsh(C).tolist(), "shared_sum_variance": float(C.sum()),
                "natural_expected_adjacent_noise_difference_squared": float(2*(1-np.diag(C, 1).mean())),
                "permuted_expected_adjacent_noise_difference_squared": float(2*(1-np.diag(P, 1).mean())),
                "same_mean_shift_KL_permuted_over_natural_bounds": kl_bounds.tolist(),
                "qualification": "Fixed scalar std and identical denoising-state/mean displacement. Does not bound the cumulative effect on learned updates or rollout distributions."}
    report = {
        "scope": "Three trained seeds per method, checkpoints 10/20/30, paired 500-episode common low-noise evaluations and 20-start/eight-draw stochastic 40-step probes.",
        "uncertainty": "Bootstrap intervals condition on the saved policies. Common reset indices are resampled jointly across seeds; branch starts retain all eight noise draws. Training-seed generalization remains described by individual seed results, not these intervals.",
        "geometry": geometry,
        "runs": [{"seed": s, "arm": a, "iteration": i, **r} for (s, a, i), r in runs.items()],
        "optimization": [{"seed": s, "arm": a, **r} for (s, a), r in diagnostics.items()],
        "comparisons": comparisons,
        "branch_total_positive_reward": sum(r["branch_positive_reward_count"] for r in runs.values()),
        "branch_total_draws": sum(r["branch_samples"] for r in runs.values()),
        "normalization_sha256": norm_hash,
        "source_artifacts": sources,
    }
    (args.output / "analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for arm in ["correlated", "permuted", "scaled"]:
        for ax, key, scale in [(axes[0, 0], "branch_variance_m2", 1000), (axes[0, 1], "full_sequence_roughness", 1)]:
            values = np.array([[runs[(s, arm, i)][key] for i in ITERS] for s in range(3)]) * scale
            ax.plot(ITERS, values.mean(0), "o-", color=COLORS[arm], label=LABELS[arm])
            ax.fill_between(ITERS, values.min(0), values.max(0), alpha=.09, color=COLORS[arm])
            ax.set_xticks(ITERS)
    axes[0, 0].set(ylabel="EEF endpoint variance trace (×10⁻³ m²)", xlabel="Checkpoint", title="Less spread under permuted policies")
    axes[0, 1].set(ylabel="Mean squared adjacent action difference", xlabel="Checkpoint", title="Learned action roughness, common evaluator")
    axes[0, 0].legend(frameon=False)
    for j, arm in enumerate(["correlated", "permuted", "scaled"]):
        axes[1, 0].bar(np.arange(3)+(j-1)*.23, [diagnostics[(s, arm)]["mean_endpoint_kl"] for s in range(3)], width=.23, color=COLORS[arm], label=LABELS[arm])
    axes[1, 0].set(xticks=range(3), xticklabels=["Seed 0", "Seed 1", "Seed 2"], ylabel="Mean end-of-update conditional KL (nats)", title="PPO drift ordering changes across seeds")
    for j, (a, b) in enumerate([("permuted", "correlated"), ("permuted", "scaled")]):
        delta = [100*(replication["arms"][a]["by_seed"][str(s)]["success_rate"]-replication["arms"][b]["by_seed"][str(s)]["success_rate"]) for s in range(3)]
        axes[1, 1].plot(range(3), delta, "o-", color=[COLORS["correlated"], COLORS["scaled"]][j], label=f"Permuted − {LABELS[b]}")
    axes[1, 1].axhline(0, color="#999999", lw=.8)
    axes[1, 1].set(xticks=range(3), xticklabels=["Seed 0", "Seed 1", "Seed 2"], ylabel="Final success difference (percentage points)", title="Final-score advantage varies by seed")
    axes[1, 1].legend(frameon=False, fontsize=9)
    fig.suptitle("Square mechanisms: three training seeds, matched 2.16M interactions\nShading: observed seed range, not a confidence interval", fontsize=12)
    fig.savefig(args.output / "mechanisms.png", dpi=180)
    fig.savefig(args.output / "mechanisms.pdf")
    plt.close(fig)
    print(json.dumps({"branch_positive_rewards": report["branch_total_positive_reward"], "branch_draws": report["branch_total_draws"], "geometry": geometry, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
