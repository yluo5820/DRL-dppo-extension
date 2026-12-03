#!/usr/bin/env python3
"""Check BC EMA and fine-tuned evaluation loading against the training sampler."""
import json
import argparse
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
import torch
from omegaconf import OmegaConf
from scripts.experiment import config_for

torch.set_num_threads(1)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", choices=["can", "square"], default="can")
check_args = parser.parse_args()
OmegaConf.register_new_resolver("eval", eval, replace=True)
cfg = OmegaConf.load(ROOT / f"external/dppo/cfg/robomimic/finetune/{check_args.task}/ft_ppo_diffusion_mlp.yaml")
cfg.device = "cpu"
policy = hydra.utils.instantiate(cfg.model).eval()
cond = {"state": torch.randn(8, 1, 23)}
results = {}
with tempfile.TemporaryDirectory(prefix="dppo-eval-check-") as temporary:
    for kind, steps in [("bc_ema", 0), ("fine_tuned", 10)]:
        path = Path(cfg.base_policy_path)
        if steps:
            with torch.no_grad():
                next(policy.actor_ft.parameters()).add_(.001)
            path = Path(temporary) / "trained.pt"
            torch.save({"model": policy.state_dict()}, path)
        args = SimpleNamespace(suite="robomimic", task=check_args.task, seed=0, override=["device=cpu"],
                               checkpoint=path, ft_denoising_steps=steps, mode="eval", run_dir=None)
        evaluation_cfg, _ = config_for(args, "eval")
        evaluation = hydra.utils.instantiate(evaluation_cfg.model).eval()
        torch.manual_seed(821)
        with torch.no_grad():
            expected = policy(cond, deterministic=True).trajectories
            torch.manual_seed(821)
            actual = evaluation(cond, deterministic=True).trajectories
        error = float((actual-expected).abs().max())
        assert error == 0, (kind, error)
        results[kind] = {"target": evaluation_cfg.model._target_, "max_sampler_error": error}
result = {"status": "passed", "task": check_args.task, "scope": "CPU checkpoint loading/sampler parity, no simulator", "checks": results}
(ROOT / f"checks/results/eval-loading-{check_args.task}.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result, indent=2))
