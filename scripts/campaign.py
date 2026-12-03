#!/usr/bin/env python3
"""Gated Can experiment: simulator/PPO smoke, frozen diagnostics, baseline seed."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default=os.environ.get("DPPO_DEVICE", "cuda:0"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--diagnostics-only", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = {"started_utc": datetime.now(timezone.utc).isoformat(), "job_id": os.getenv("SLURM_JOB_ID"),
               "source_bundle": os.getenv("DPPO_SOURCE_BUNDLE"), "device": args.device, "seed": args.seed,
               "stages": [], "status": "running"}
    def save():
        (args.output / "campaign.json").write_text(json.dumps(receipt, indent=2) + "\n")
    def run(name, command):
        stage = {"name": name, "command": command, "started_utc": datetime.now(timezone.utc).isoformat(), "status": "running"}
        receipt["stages"].append(stage)
        save()
        print(f"\nCampaign stage: {name}", flush=True)
        result = subprocess.run(command, cwd=ROOT)
        stage.update(returncode=result.returncode, finished_utc=datetime.now(timezone.utc).isoformat(),
                     status="passed" if result.returncode == 0 else "failed")
        save()
        result.check_returncode()
    def experiment(name, mode, seed, *extra):
        run(name, [sys.executable, str(ROOT / "scripts/experiment.py"), mode, "--suite", "robomimic",
                   "--task", "can", "--seed", str(seed), "--run-dir", str(args.output / name),
                   "--override", f"device={args.device}", *extra])
    try:
        save()
        experiment("smoke", "smoke", args.seed)
        checkpoint = args.output / "smoke/checkpoint/state_3.pt"
        run("verify-smoke", [sys.executable, str(ROOT / "checks/verify_training.py"), str(args.output / "smoke")])
        experiment("smoke-reload", "eval", 9000 + args.seed, "--checkpoint", str(checkpoint),
                   "--ft-denoising-steps", "10", "--override", "env.n_envs=2", "--override", "n_steps=75")
        run("verify-smoke-eval", [sys.executable, str(ROOT / "checks/verify_eval.py"), str(args.output / "smoke-reload/result.npz"), "--episodes", "2"])
        if not args.smoke_only:
            smoke_manifest = json.loads((args.output / "smoke/provenance/manifest.json").read_text())
            bc_checkpoint = next(asset["path"] for asset in smoke_manifest["assets"] if asset["kind"] == "checkpoint")
            experiment("bc-eval", "eval", 10000 + args.seed, "--checkpoint", bc_checkpoint, "--ft-denoising-steps", "0")
            run("verify-bc-eval", [sys.executable, str(ROOT / "checks/verify_eval.py"), str(args.output / "bc-eval/result.npz"), "--episodes", "200"])
            run("frozen-diagnostics", [sys.executable, str(ROOT / "scripts/frozen_diagnostics.py"),
                                      "--output", str(args.output / "frozen"), "--device", args.device])
            if not args.diagnostics_only:
                # Keep the released Can training config intact except seed, device, logging.
                experiment("baseline", "finetune", args.seed)
                run("verify-baseline", [sys.executable, str(ROOT / "checks/verify_training.py"), str(args.output / "baseline"), "--iteration", "150"])
                experiment("baseline-eval", "eval", 10000 + args.seed,
                           "--checkpoint", str(args.output / "baseline/checkpoint/state_150.pt"),
                           "--ft-denoising-steps", "10")
                run("verify-baseline-eval", [sys.executable, str(ROOT / "checks/verify_eval.py"), str(args.output / "baseline-eval/result.npz"), "--episodes", "200"])
        receipt["status"] = "passed"
    except BaseException as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == "__main__":
    main()
