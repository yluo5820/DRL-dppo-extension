#!/usr/bin/env python3
"""Confirm saved policies differ using weights and shared-state/common-noise actions.

This is a functional diagnostic on BC-visited observations, not a simulator
evaluation or a measure of beneficial behavior. The full baseline has a larger
training budget; its inclusion only checks that equal success is not identity.
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "external/dppo")]
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf


def main():
    torch.set_num_threads(1)
    root = ROOT / "checks/results/cluster/log"
    output = ROOT / "checks/results/controlled-analysis"
    output.mkdir(parents=True, exist_ok=True)
    bank = np.load(root / "frozen-cpu-v8/observation-bank.npy")
    cond = {"state": torch.from_numpy(np.repeat(bank, 4, axis=0)).float()}
    models, actions, metadata = {}, {}, {}
    for arm in ["iid", "correlated", "permuted", "scaled", "baseline_full"]:
        directory = root / ("can-pilot-v8-s0/baseline" if arm == "baseline_full" else f"controlled-pilot-v10-s0/{arm}/training")
        checkpoint = directory / f"checkpoint/state_{150 if arm == 'baseline_full' else 30}.pt"
        config = OmegaConf.load(directory / "provenance/config.yaml")
        config.model.device = "cpu"
        config.model.network_path = str(checkpoint)
        if "diagnostics_path" in config.model:
            config.model.diagnostics_path = None
        model = hydra.utils.instantiate(config.model).eval()
        models[arm] = {name: value.detach().clone() for name, value in model.actor_ft.state_dict().items()}
        torch.manual_seed(62031)
        with torch.no_grad():
            actions[arm] = model(cond, deterministic=True).trajectories.cpu()
        metadata[arm] = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                         "actor_l2_norm": float(torch.cat([x.flatten() for x in models[arm].values()]).norm())}
    comparisons = {}
    for a, b in [("correlated", "iid"), ("correlated", "scaled"), ("correlated", "permuted"), ("correlated", "baseline_full")]:
        delta = torch.cat([(models[a][k]-models[b][k]).flatten() for k in models[a]])
        action_delta = actions[a]-actions[b]
        comparisons[f"{a}_minus_{b}"] = {
            "different_actor_tensors": sum(not torch.equal(models[a][k], models[b][k]) for k in models[a]),
            "actor_tensor_count": len(models[a]), "actor_parameter_l2_distance": float(delta.norm()),
            "common_noise_action_rms_difference": float(action_delta.square().mean().sqrt()),
            "common_noise_action_max_absolute_difference": float(action_delta.abs().max()),
        }
    report = {"scope": "CPU policy-output diagnostic, no environment rollout; actions in normalized coordinates.",
              "states": len(bank), "shared_noise_samples_per_state": 4, "common_noise_seed": 62031,
              "bank_sha256": hashlib.sha256(bank.tobytes()).hexdigest(),
              "evaluation_sampler": "Common original low-noise DPPO sampler; deterministic=True retains nonfinal DDPM noise.",
              "metadata": metadata, "comparisons": comparisons}
    (output / "policy-differences.json").write_text(json.dumps(report, indent=2)+"\n")
    np.savez_compressed(output / "common-noise-actions.npz", observations=bank, **{k:v.numpy() for k,v in actions.items()})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
