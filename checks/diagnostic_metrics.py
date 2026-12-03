#!/usr/bin/env python3
"""Analytical rollout fixture: reset jumps must not become exploration/motion."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.frozen_diagnostics import rollout, paired_effects


class Policy:
    def __call__(self, cond, deterministic):
        return NS(trajectories=torch.zeros(len(cond["state"]), 4, 7))


class ResetJumpEnv:
    def reset_arg(self, options_list):
        self.step_count = 0
        self.n = len(options_list)
        return [{"state": np.zeros((1, 23), dtype=np.float32)} for _ in range(self.n)]

    def step(self, action):
        full = np.zeros((self.n, 4, 23), dtype=np.float32)
        full[:, :, 0] = np.arange(self.step_count+1, self.step_count+5)*.1
        self.step_count += 4
        done = self.step_count == 8
        infos = [{"full_obs": {"state": full[i]}, "final_obs": {"state": full[i, -1:]}} for i in range(self.n)]
        observation = np.full((self.n, 1, 23), 999, dtype=np.float32) if done else full[:, -1:]
        return {"state": observation}, np.full(self.n, 4 if done else 0), np.zeros(self.n, bool), np.full(self.n, done), infos


with tempfile.TemporaryDirectory(prefix="dppo-metrics-check-") as directory:
    output = Path(directory)
    np.savez(output / "normalization.npz", obs_min=np.zeros(23), obs_max=np.full(23, 2-1e-6),
             action_min=-np.ones(7), action_max=np.ones(7))
    cfg = NS(env=NS(max_episode_steps=8, best_reward_threshold_for_success=1),
             act_steps=4, horizon_steps=4, action_dim=7, obs_dim=23, normalization_path=output / "normalization.npz")
    args = NS(output=output, batches=2, n_envs=2, env_seed=1, sample_seed=2, device="cpu")
    data, metrics, initial = rollout(ResetJumpEnv(), Policy(), cfg, args, "test", "eval", 0.)
    np.testing.assert_allclose(data["eef_net_distance"], .8, atol=1e-6)
    np.testing.assert_allclose(data["eef_path_length"], .8, atol=1e-6)
    assert metrics["success_rate"] == 1 and metrics["episodes"] == 4
    for name in ["upstream", "iid", "corr_05", "perm_05", "corr_08"]:
        np.savez_compressed(output / f"rollouts-{name}.npz", **data)
    paired = paired_effects(output)
    assert all(v["mean_difference"] == 0 and v["paired_bootstrap_95"] == [0, 0]
               for comparison in paired.values() for v in comparison.values())
result = {"status": "passed", "scope": "analytical simulator fixture, not MuJoCo",
          "reset_jump_excluded": True, "completed_episode_count": 4,
          "known_path_and_net_distance_m": .8, "identical_arm_paired_effect": 0}
(ROOT / "checks/results/diagnostic-metrics.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result))
