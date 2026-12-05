#!/usr/bin/env python3
"""Audit local baseline provenance and compare with approximate Figure 5 readings.

Requires the official v3 PDF rendered to tmp/pdfs/paper-page9-large.png at
3600 pixels on its longest side. Reads only trusted project result.pkl files.
Paper coordinates are approximate image readings, not released experiment data.
"""
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checks/results/square-screen/baseline-comparison"
UPSTREAM = "cc7234ad7ff39a8f32de3af903606723a16f0648"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = []

    def record(path):
        sources.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path)})
        return path

    pdf = record(ROOT / "tmp/pdfs/dppo-2409.00588v3.pdf")
    rendered = record(ROOT / "tmp/pdfs/paper-page9-large.png")
    page = Image.open(rendered).convert("RGB")
    assert page.size == (2782, 3600)
    crop = page.crop((900, 2460, 1950, 2885))
    crop.save(OUT / "paper-figure5-can-square.png")
    pixels = np.asarray(crop).astype(int)
    report = {"status": "passed", "date": "2026-12-05", "upstream_commit": UPSTREAM,
              "paper": {"url": "https://arxiv.org/abs/2409.00588v3", "pdf_sha256": sha(pdf),
                        "figure": 5, "page": 9, "license": "CC BY 4.0",
                        "attribution": "Ren et al., Diffusion Policy Policy Optimization, arXiv:2409.00588v3. Figure 5 cropped and sampled for approximate curve comparison.",
                        "digitization": {"render_long_side_pixels": 3600, "crop_box": [900, 2460, 1950, 2885],
                                         "top_y": 70, "bottom_y": 382,
                                         "mask": "R>200, G<160, B<150, R-G>65; median red-line y in five neighboring columns",
                                         "interpretation": "Rounded whole-percent readings for descriptive comparison only. Allow roughly 2 percentage points for reading/curve ambiguity; this is not a statistical interval. No original paper run arrays were available in the inspected pinned checkout."}},
              "tasks": {}, "source_artifacts": sources}
    settings = [("can", [0], [0, 540000, 1080000, 1620000], 40, 480, 3000000),
                ("square", [0, 1, 2], [0, 720000, 1440000, 2160000], 566, 1006, 10000000)]
    for task, seeds, points, x0, x1, xmax in settings:
        released_path = record(ROOT / f"external/dppo/cfg/robomimic/finetune/{task}/ft_ppo_diffusion_mlp.yaml")
        released = yaml.safe_load(released_path.read_text())
        runs = []
        for seed in seeds:
            folder = ROOT / ("checks/results/cluster/log/can-pilot-v8-s0/baseline" if task == "can"
                             else f"checks/results/cluster/log/square-pilot-v11-s{seed}/upstream/training")
            config_path = record(folder / "provenance/config.yaml")
            manifest_path = record(folder / "provenance/manifest.json")
            result_path = record(folder / "result.pkl")
            config = yaml.safe_load(config_path.read_text())
            manifest = json.loads(manifest_path.read_text())
            assert manifest["upstream_sha"] == UPSTREAM and not manifest["upstream_has_diff"]
            assert manifest["returncode"] == 0 and config["seed"] == seed
            # Exact comparison of relevant direct-valued fields against the pinned release.
            for key in ["obs_dim", "action_dim", "denoising_steps", "ft_denoising_steps", "cond_steps", "horizon_steps", "act_steps"]:
                assert config[key] == released[key]
            for key in ["n_envs", "max_episode_steps", "best_reward_threshold_for_success"]:
                assert config["env"][key] == released["env"][key]
            for key in ["n_steps", "n_critic_warmup_itr", "gamma", "actor_lr", "critic_lr", "gae_lambda", "batch_size", "update_epochs", "target_kl"]:
                assert float(config["train"][key]) == float(released["train"][key])
            for key in ["gamma_denoising", "clip_ploss_coef", "clip_ploss_coef_base", "clip_ploss_coef_rate", "randn_clip_value", "min_sampling_denoising_std", "min_logprob_denoising_std"]:
                assert config["model"][key] == released["model"][key]
            for key in ["time_dim", "mlp_dims", "cond_mlp_dims"]:
                assert config["model"]["actor"].get(key) == released["model"]["actor"].get(key)
            assert config["train"]["actor_lr_scheduler"]["first_cycle_steps"] == released["train"]["n_train_itr"]
            all_rows = pickle.loads(result_path.read_bytes())
            curves = [{k: float(r[k]) if k.startswith("eval_") else int(r[k])
                       for k in ["itr", "step", "eval_success_rate", "eval_episode_reward"]}
                      for r in all_rows if "eval_success_rate" in r]
            n_iterations = config["train"]["n_train_itr"]
            n_rollouts = sum(i % config["train"]["val_freq"] != 0 for i in range(n_iterations))
            per_rollout = config["env"]["n_envs"] * config["train"]["n_steps"] * config["act_steps"]
            assert curves[-1]["step"] == n_rollouts * per_rollout
            assert [r["step"] for r in curves[:4]] == points
            checkpoint = next(a for a in manifest["assets"] if a["kind"] == "checkpoint")
            runs.append({"seed": seed, "training_rollouts": n_rollouts,
                         "primitive_training_interactions": n_rollouts * per_rollout,
                         "checkpoint_name": Path(checkpoint["path"]).name, "checkpoint_sha256": checkpoint["sha256"],
                         "curve": curves})
        paper_points = []
        for step in points:
            x = min(x1 - 3, max(x0 + 3, round(x0 + (x1 - x0) * step / xmax)))
            sample = pixels[72:381, x-2:x+3]
            mask = ((sample[:, :, 0] > 200) & (sample[:, :, 1] < 160) &
                    (sample[:, :, 2] < 150) & ((sample[:, :, 0] - sample[:, :, 1]) > 65))
            ys = np.where(mask)[0] + 72
            assert len(ys) >= 5 and np.ptp(ys) < 25
            value = 1 - (float(np.median(ys)) - 70) / 312
            paper_points.append({"step": step, "column": x, "median_row": float(np.median(ys)),
                                 "approx_success_percent": round(100 * value)})
        mean = np.mean([[r["eval_success_rate"] for r in run["curve"][:4]] for run in runs], axis=0)
        report["tasks"][task] = {
            "runs": runs, "matched_steps": points, "mean_training_stream_success": mean.tolist(),
            "paper_approximate_points": paper_points, "paper_panel_max_steps": xmax,
            "released_default_iterations": released["train"]["n_train_itr"],
            "configuration": {"observation_dim": config["obs_dim"], "action_dim": config["action_dim"],
                              "chunk_length": config["act_steps"], "denoising_steps": config["denoising_steps"],
                              "trainable_denoising_steps": config["ft_denoising_steps"],
                              "n_envs": config["env"]["n_envs"], "episode_horizon": config["env"]["max_episode_steps"],
                              "actor_lr": config["train"]["actor_lr"], "critic_lr": config["train"]["critic_lr"],
                              "minibatch_transitions": config["train"]["batch_size"],
                              "rollout_decisions_per_worker": config["train"]["n_steps"],
                              "ppo_epochs": config["train"]["update_epochs"],
                              "actor_hidden_dims": config["model"]["actor"]["mlp_dims"]},
        }
    final_path = record(ROOT / "checks/results/cluster/log/can-pilot-v8-s0/baseline-eval/result.npz")
    with np.load(final_path) as z:
        report["tasks"]["can"]["separate_final_evaluation"] = {k: z[k].item() for k in z.files}
    assert report["tasks"]["can"]["separate_final_evaluation"]["num_episode"] == 200
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    draw(report)
    print(json.dumps({task: {"paper": d["paper_approximate_points"], "ours": d["mean_training_stream_success"]}
                      for task, d in report["tasks"].items()}, indent=2))


def draw(report):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, task in zip(axes, ["can", "square"]):
        d = report["tasks"][task]
        x = np.array(d["matched_steps"]) / 1e6
        for run in d["runs"]:
            ax.plot(x, [100*r["eval_success_rate"] for r in run["curve"][:4]], color="#2563eb", alpha=.25, linewidth=1)
        ax.plot(x, np.array(d["mean_training_stream_success"])*100, "o-", color="#2563eb", label=f"Our released-code run{'s (mean)' if task=='square' else ''}")
        ax.plot(x, [p["approx_success_percent"] for p in d["paper_approximate_points"]], "s--", color="#c56d0b", label="Paper Fig. 5 (approx. image reading)")
        ax.set(title=f"{task.title()}: {'one training seed' if task=='can' else 'three training seeds'}", xlabel="Primitive training interactions (millions)", ylabel="Evaluation success (%)", ylim=(25, 103))
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Matched-budget baseline comparison\nPaper points are approximate three-seed means; evaluation cohorts differ.", fontsize=11)
    fig.savefig(OUT / "baseline-comparison.png", dpi=180)
    fig.savefig(OUT / "baseline-comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
