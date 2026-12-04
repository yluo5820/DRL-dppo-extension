#!/usr/bin/env python3
"""Check checkpoint/sampler parity and replay/terminal accounting before ICE."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "external/dppo")]
os.environ.setdefault("DPPO_DATA_DIR", str(ROOT / "data"))
os.environ.setdefault("DPPO_LOG_DIR", str(ROOT / "log"))
import hydra
import numpy as np
from omegaconf import OmegaConf, open_dict
import torch
from scripts.square_crossover import verify_loading, replay, continuation, condition_summary


class ReplayFixture:
    def reset_arg(self, options_list):
        assert len(options_list) == 20
        self.t = 0
        return {"state": np.zeros((20, 1, 23))}

    def step(self, actions):
        assert actions.shape == (20, 4, 7)
        self.t += 4
        state = np.full((20, 1, 23), self.t/400.)
        done = np.full(20, self.t == 400)
        infos = [{"final_obs": {"state": s.copy()}} for s in state]
        obs = np.zeros_like(state) if done.all() else state
        return {"state": obs}, np.full(20, 4. if self.t >= 392 else 0.), np.zeros(20, dtype=bool), done, infos


class ZeroPolicy:
    def __call__(self, cond, deterministic, return_chain):
        assert deterministic is False and return_chain is False
        return SimpleNamespace(trajectories=torch.zeros(20, 4, 7))


def main():
    torch.set_num_threads(1)
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(ROOT/"external/dppo/cfg/robomimic/finetune/square/ft_ppo_diffusion_mlp.yaml")
    cfg.device = "cpu"
    cfg.model._target_ = "experiments.correlated_ppo.CorrelatedPPODiffusion"
    with open_dict(cfg.model):
        cfg.model.diagnostics_path = None
        cfg.model.noise_rho = 0.
        cfg.model.noise_permuted = False
        cfg.model.noise_scale = 1.
    policy = hydra.utils.instantiate(cfg.model).eval()
    with tempfile.TemporaryDirectory(prefix="drl-crossover-check-") as temporary:
        tmp = Path(temporary)
        OmegaConf.save(OmegaConf.create({"model": OmegaConf.to_container(cfg.model, resolve=True)}), tmp/"config.yaml")
        # A deliberately changed learned actor catches accidentally using the base actor.
        with torch.no_grad():
            next(policy.actor_ft.parameters()).add_(.003)
        torch.save({"model": policy.state_dict()}, tmp/"trained.pt")
        manifest = {"template_config": str(tmp/"config.yaml"), "weights": [
            {"label": "bc", "checkpoint": str(cfg.base_policy_path), "ft_steps": 0},
            {"label": "modified_ft", "checkpoint": str(tmp/"trained.pt"), "ft_steps": 10}]}
        results = verify_loading(manifest, "cpu")
        assert len(results) == 2
        assert results[0]["actor_sha256"] != results[1]["actor_sha256"]
    bank = {"seeds": np.arange(20)+900000,
            "observations": np.broadcast_to(np.arange(51)[None, :, None, None]/100., (20, 51, 1, 23)).copy(),
            "actions": np.zeros((20, 50, 4, 7)), "rewards": np.zeros((20, 50))}
    for t in [80, 200]:
        result = replay(ReplayFixture(), bank, t)
        np.testing.assert_allclose(result["state"], t/400.)
    broken = {k: v.copy() for k,v in bank.items()}
    broken["observations"][0, 5, 0, 1] += .01
    try:
        replay(ReplayFixture(), broken, 80)
    except AssertionError:
        pass
    else:
        raise AssertionError("A mismatched replay was accepted")
    norm = {"obs_max": np.ones(23), "obs_min": -np.ones(23)}
    data = continuation(ReplayFixture(), ZeroPolicy(), bank, 200, 940000, "cpu", norm)
    assert data["actions"].shape == (20, 50, 4, 7)
    assert data["success"].all() and (data["success_time_capped_steps"] == 192).all()
    assert (data["episode_return"] == 12).all()
    # Terminal EEF must use final_obs, not the autoreset observation.
    np.testing.assert_allclose(data["eef_positions"][:, -1], 1.000001)
    summary = condition_summary([data, data])["200"]
    assert summary["acquisition_success_rate"] == 1 and summary["prefix_unsuccessful_states"] == 20
    assert summary["maintenance_final_success_rate"] is None
    assert summary["eef_variance_trace_m2_by_offset"]["160"] == 0
    print("PASSED: BC/learned actor loading, evaluator parity, fixed-weight sampler swaps, RNG repeatability, prefix replay rejection, continuation horizon/metrics, terminal observation, and stratum accounting.")


if __name__ == "__main__":
    main()
