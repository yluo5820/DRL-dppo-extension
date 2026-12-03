#!/usr/bin/env python3
"""Choose IID noise strength using physical dispersion; validate on fresh starts.

The objective is conditional EEF endpoint variance after 40 physical steps.
Rewards are recorded but never used to choose a scale. Matching is local to
the frozen checkpoint and does not guarantee matched dispersion during RL.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "external/dppo")]
import numpy as np
import torch
from experiments.noise import sample_frozen
from scripts.frozen_diagnostics import batched_observation, write_json


@torch.no_grad()
def probe(venv, model, cfg, output, arms, count, repeats, seed, sample_seed):
    normalization = np.load(cfg.normalization_path)
    obs_scale = (normalization["obs_max"]-normalization["obs_min"]+1e-6)/2
    initial = None
    summary = {}
    variances = {}
    for name, variant, rho, scale in arms:
        endpoints, returns = [], []
        for repeat in range(repeats):
            seeds = np.arange(count)+seed
            obs = batched_observation(venv.reset_arg(options_list=[{"seed": int(s)} for s in seeds]))
            if initial is None:
                initial = obs["state"].copy()
            np.testing.assert_allclose(obs["state"], initial, atol=1e-6, rtol=0)
            generator = torch.Generator(device=cfg.device).manual_seed(sample_seed+repeat)
            rewards = np.zeros(count)
            for _ in range(10):
                cond = {"state": torch.as_tensor(obs["state"], device=cfg.device, dtype=torch.float32)}
                action = sample_frozen(model, cond, variant, rho, generator=generator, noise_scale=scale).actions.cpu().numpy()
                obs, reward, terminated, truncated, _ = venv.step(action)
                obs = batched_observation(obs)
                assert not (terminated | truncated).any()
                rewards += reward
            endpoints.append(obs["state"][:, -1].copy())
            returns.append(rewards)
        endpoints = np.stack(endpoints, axis=1)
        physical = (endpoints+1)*obs_scale + normalization["obs_min"]
        variance = physical[:, :, :3].var(axis=1, ddof=1).sum(-1)
        variances[name] = variance
        np.savez_compressed(output / f"{name}.npz", initial=initial, seeds=seeds, endpoints=endpoints,
                            eef_variance_trace=variance, returns=np.stack(returns, axis=1))
        summary[name] = {"scale": scale, "rho": rho, "variant": variant,
                         "mean_conditional_eef_variance_m2": float(variance.mean()),
                         "initial_sha256": hashlib.sha256(initial.tobytes()).hexdigest()}
        write_json(output / "summary.json", summary)
        print(f"{output.name}/{name}: EEF variance {variance.mean()*1e6:.1f} mm^2", flush=True)
    return summary, variances


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--task", choices=["can", "square"], default="can")
    p.add_argument("--allow-imperfect-match", action="store_true",
                   help="Report a poor physical match without treating it as an execution failure")
    args = p.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("DPPO_DATA_DIR", str(ROOT / "data"))
    os.environ.setdefault("DPPO_LOG_DIR", str(ROOT / "log"))
    os.chdir(ROOT / "external/dppo")
    import hydra
    from omegaconf import OmegaConf
    from env.gym_utils import make_async
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(f"cfg/robomimic/finetune/{args.task}/ft_ppo_diffusion_mlp.yaml")
    cfg.device = args.device
    torch.set_num_threads(1)
    torch.manual_seed(4271)
    np.random.seed(4271)
    model = None
    reference = ("corr_01", "correlated", .1, 1.)
    grid = [1., 1.025, 1.05, 1.075, 1.1, 1.15]
    for split, count, repeats, seed, sample_seed in [("calibration", 20, 8, 280000, 290000),
                                                    ("validation", 40, 12, 380000, 390000)]:
        folder = args.output / split
        folder.mkdir()
        # Workers are forked before CUDA initialization; this job is CPU by default.
        venv = make_async(cfg.env_name, num_envs=count, wrappers=cfg.env.wrappers,
                          obs_dim=cfg.obs_dim, action_dim=cfg.action_dim,
                          robomimic_env_cfg_path=cfg.robomimic_env_cfg_path)
        if model is None:
            model = hydra.utils.instantiate(cfg.model).eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
        try:
            if split == "calibration":
                arms = [reference] + [(f"iid_{s:g}", "iid", 0., s) for s in grid]
                summaries, _ = probe(venv, model, cfg, folder, arms, count, repeats, seed, sample_seed)
                target = summaries["corr_01"]["mean_conditional_eef_variance_m2"]
                chosen = min(arms[1:], key=lambda arm: abs(np.log(summaries[arm[0]]["mean_conditional_eef_variance_m2"]/target)))
                selection = {"selected_scale": chosen[3], "grid": grid,
                             "objective": "absolute log ratio of mean conditional EEF endpoint variance to corr_01",
                             "used_rewards_for_selection": False, "calibration_seeds": [seed, seed+count-1],
                             "physical_steps": 40, "noise_repeats": repeats}
                write_json(args.output / "selection.json", selection)
            else:
                arms = [reference, ("permuted_01", "permuted", .1, 1.),
                        ("iid", "iid", 0., 1.), ("scaled", "iid", 0., chosen[3])]
                summaries, variances = probe(venv, model, cfg, folder, arms, count, repeats, seed, sample_seed)
                draws = np.random.default_rng(5681).integers(0, count, (5000, count))
                target = variances["corr_01"]
                ratios = {}
                for name, variance in variances.items():
                    bootstrap = variance[draws].mean(1)/target[draws].mean(1)
                    ratios[name] = {"ratio_to_correlated": float(variance.mean()/target.mean()),
                                    "paired_start_bootstrap_95": np.quantile(bootstrap, [.025,.975]).tolist()}
                ratio = ratios["scaled"]["ratio_to_correlated"]
                report = {**selection, "status": "passed", "task": args.task, "validation_seeds": [seed, seed+count-1],
                          "validation_noise_repeats": repeats, "validation_ratios": ratios,
                          "approximate_match_tolerance": .15, "point_estimate_within_tolerance": abs(ratio-1) <= .15,
                          "checkpoint_sha256": hashlib.sha256(Path(cfg.base_policy_path).read_bytes()).hexdigest(),
                          "caveat": "Local frozen-checkpoint match, not proof of equivalent exploration or a match after fine-tuning."}
                write_json(args.output / "calibration.json", report)
                if not report["point_estimate_within_tolerance"] and not args.allow_imperfect_match:
                    raise RuntimeError("Fresh-start dispersion match outside preregistered 15% tolerance; inspect before pilots")
        finally:
            venv.close()


if __name__ == "__main__":
    main()
