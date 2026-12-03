#!/usr/bin/env python3
"""Import/device check; this deliberately does not claim a successful env rollout."""
import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["core", "gym", "robomimic"], default="core")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "external/dppo"))
    os.environ.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")
    report = {"python": sys.version, "platform": platform.platform(), "suite": args.suite,
              "checks": {}, "errors": [], "note": "Imports/device only; run smoke for environment rollout and PPO update."}
    names = ["numpy", "torch", "einops", "hydra", "omegaconf", "gdown"]
    if args.suite != "core":
        names += ["gym", "av", "wandb", "agent.finetune.train_ppo_diffusion_agent"]
    if args.suite == "gym":
        names += ["mujoco_py", "d4rl.gym_mujoco"]
    elif args.suite == "robomimic":
        names += ["mujoco", "robosuite", "robomimic", "robomimic.utils.env_utils", "robomimic.envs.env_robosuite"]
    for name in names:
        try:
            module = importlib.import_module(name)
            report["checks"][name] = getattr(module, "__version__", "import OK")
        except Exception as exc:
            report["errors"].append(f"{name}: {type(exc).__name__}: {exc}")
    if "torch" in report["checks"]:
        import torch
        report["cuda_available"] = torch.cuda.is_available()
        report["torch_cuda"] = torch.version.cuda
        report["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if args.require_cuda and not torch.cuda.is_available():
            report["errors"].append("CUDA unavailable; run on an allocated NVIDIA compute node and check the driver.")
    if args.suite != "core" and platform.system() != "Linux":
        report["errors"].append("The reproduction environment is intended for Linux, not this platform.")
    try:
        report["upstream_sha"] = subprocess.check_output(["git", "-C", str(root / "external/dppo"), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        report["errors"].append(f"Cannot read upstream revision: {exc}")
    print(json.dumps(report, indent=2))
    return bool(report["errors"])


if __name__ == "__main__":
    raise SystemExit(main())
