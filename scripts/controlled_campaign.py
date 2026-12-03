#!/usr/bin/env python3
"""Gated calibration/smoke and a single matched 31-iteration PPO pilot arm."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["iid", "correlated", "permuted", "scaled"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "pilot"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--preparation", type=Path)
    p.add_argument("--arm", choices=ARMS+["upstream"])
    p.add_argument("--task", choices=["can", "square"], default="can")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--include-upstream", action="store_true")
    p.add_argument("--smoke-arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--allow-imperfect-match", action="store_true")
    p.add_argument("--audit-episodes", type=int, default=0)
    p.add_argument("--device", default=os.environ.get("DPPO_DEVICE", "cuda:0"))
    args = p.parse_args()
    from omegaconf import OmegaConf
    task_cfg = OmegaConf.load(ROOT/f"external/dppo/cfg/robomimic/finetune/{args.task}/ft_ppo_diffusion_mlp.yaml")
    episode_chunks = int(task_cfg.env.max_episode_steps)//int(task_cfg.act_steps)
    original_cycle = int(task_cfg.train.n_train_itr)
    training_interactions = 27*int(task_cfg.env.n_envs)*int(task_cfg.train.n_steps)*int(task_cfg.act_steps)
    if args.mode == "pilot":
        if args.arm is None:
            arms = (["upstream"] if args.include_upstream else [])+ARMS
            args.arm = arms[int(os.environ["SLURM_ARRAY_TASK_ID"])]
        args.output = args.output / args.arm
        if args.preparation is None:
            p.error("pilot requires --preparation")
        preparation = json.loads((args.preparation / "campaign.json").read_text())
        assert preparation["status"] == "passed", "Calibration/smoke gate did not pass"
        assert preparation.get("task","can") == args.task, "Preparation belongs to another task"
        calibration = json.loads((args.preparation / "calibration/calibration.json").read_text())
        assert calibration["point_estimate_within_tolerance"] or preparation.get("allow_imperfect_match",False)
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = {"started_utc": datetime.now(timezone.utc).isoformat(), "status": "running", "stages": [],
               "job_id": os.getenv("SLURM_JOB_ID"), "arm": args.arm, "mode": args.mode,
               "device": args.device, "task":args.task, "seed":args.seed,
               "allow_imperfect_match":args.allow_imperfect_match,
               "source_bundle": os.getenv("DPPO_SOURCE_BUNDLE")}
    def save():
        (args.output / "campaign.json").write_text(json.dumps(receipt, indent=2)+"\n")
    def run(name, command):
        row = {"name": name, "command": command, "status": "running"}
        receipt["stages"].append(row)
        save()
        print(f"Controlled campaign: {name}", flush=True)
        result = subprocess.run(command, cwd=ROOT)
        row.update(status="passed" if result.returncode == 0 else "failed", returncode=result.returncode)
        save()
        result.check_returncode()
    def experiment(name, mode, *options):
        run(name, [sys.executable, str(ROOT / "scripts/experiment.py"), mode,
                   "--suite", "robomimic", "--task", args.task, "--run-dir", str(args.output/name),
                   "--override", f"device={args.device}", *options])
    try:
        save()
        if args.mode == "prepare":
            run("model-checks", [sys.executable, str(ROOT/"checks/correlated_ppo.py"),"--task",args.task])
            for arm in args.smoke_arms:
                name = f"smoke-{arm}"
                experiment(name, "smoke", "--noise-arm", arm, "--noise-scale", "1.075" if arm == "scaled" else "1")
                run(f"verify-{name}", [sys.executable, str(ROOT/"checks/verify_training.py"), str(args.output/name)])
                experiment(f"reload-{arm}", "eval", "--seed", "9000", "--checkpoint", str(args.output/name/"checkpoint/state_3.pt"),
                            "--ft-denoising-steps", "10", "--override", "env.n_envs=2", "--override", f"n_steps={episode_chunks}")
                run(f"verify-reload-{arm}", [sys.executable, str(ROOT/"checks/verify_eval.py"),
                                           str(args.output/f"reload-{arm}"/"result.npz"), "--episodes", "2"])
            # Exercise the richer evaluation path once before the larger audit.
            run("audit-smoke",[sys.executable,str(ROOT/"scripts/audit_checkpoints.py"),
                    "--task",args.task,"--run-dir",str(args.output/f"smoke-{args.smoke_arms[0]}"),
                    "--output",str(args.output/"audit-smoke"),"--iterations","3","--episodes","2",
                    "--n-envs","2","--branch-repeats","2","--device",args.device])
            manifest = json.loads((args.output/f"smoke-{args.smoke_arms[0]}"/"provenance/manifest.json").read_text())
            bc_checkpoint = next(a["path"] for a in manifest["assets"] if a["kind"]=="checkpoint")
            experiment("bc-evaluation","eval","--seed","10000","--checkpoint",bc_checkpoint,
                        "--ft-denoising-steps","0","--override",f"n_steps={episode_chunks*4}")
            run("verify-bc-evaluation",[sys.executable,str(ROOT/"checks/verify_eval.py"),
                                        str(args.output/"bc-evaluation/result.npz"),"--episodes","200"])
            run("calibration", [sys.executable, str(ROOT/"scripts/calibrate_noise.py"),"--task",args.task,
                                "--output", str(args.output/"calibration"), "--device", args.device,
                                *(["--allow-imperfect-match"] if args.allow_imperfect_match else [])])
        else:
            scale = calibration["selected_scale"] if args.arm == "scaled" else 1.
            receipt.update(noise_scale=scale, calibration=calibration,
                           training_primitive_interactions=training_interactions, evaluation_seed=10000)
            # Same rollout size and first 31 iterations as the released baseline.
            noise_options = [] if args.arm=="upstream" else ["--noise-arm",args.arm,"--noise-scale",str(scale)]
            experiment("training", "finetune", "--seed", str(args.seed), *noise_options,
                        "--override", "train.n_train_itr=31", "--override", "train.save_model_freq=10",
                        "--override", f"train.actor_lr_scheduler.first_cycle_steps={original_cycle}",
                        "--override", f"train.critic_lr_scheduler.first_cycle_steps={original_cycle}")
            run("verify-training", [sys.executable, str(ROOT/"checks/verify_training.py"),
                                    str(args.output/"training"), "--iteration", "30"])
            experiment("evaluation", "eval", "--seed", "10000", "--checkpoint", str(args.output/"training/checkpoint/state_30.pt"),
                        "--ft-denoising-steps", "10")
            run("verify-evaluation", [sys.executable, str(ROOT/"checks/verify_eval.py"), str(args.output/"evaluation/result.npz"),
                                      "--episodes", "200"])
            if args.audit_episodes:
                run("paired-checkpoint-audit",[sys.executable,str(ROOT/"scripts/audit_checkpoints.py"),
                        "--task",args.task,"--run-dir",str(args.output/"training"),"--arm",args.arm,
                        "--output",str(args.output/"paired-audit"),"--episodes",str(args.audit_episodes),
                        "--device",args.device])
        receipt["status"] = "passed"
    except BaseException as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == "__main__":
    main()
