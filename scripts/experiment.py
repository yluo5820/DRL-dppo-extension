#!/usr/bin/env python3
"""Resolve upstream configs, stage assets, or run a recorded baseline experiment."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external/dppo"
EXPECTED_SHA = "cc7234ad7ff39a8f32de3af903606723a16f0648"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "smoke", "finetune", "eval", "pretrain"])
    parser.add_argument("--suite", choices=["gym", "robomimic"], default="robomimic")
    parser.add_argument("--task", default="can", help="robomimic: can/square; gym: hopper")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage", choices=["finetune", "eval", "pretrain"], default="finetune", help="Config stage for prepare")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--ft-denoising-steps", type=int, help="Required for eval: 0 for BC or the training value")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--dry-run", action="store_true", help="Resolve and print only; no files/downloads/launch")
    parser.add_argument("--wandb-entity", help="Enable W&B training metrics for this team (project from task config)")
    parser.add_argument("--noise-arm", choices=["iid", "correlated", "permuted", "scaled", "matched-iid",
                                               "fixed-late", "learned-shared", "learned-per-step"],
                        help="Use the covariance-aware controlled PPO implementation")
    parser.add_argument("--noise-scale", type=float, default=1., help="Fixed innovation scale for the calibrated scaled arm")
    parser.add_argument("--kl-budget", type=float, help="Actor update cap on mean exact conditional KL")
    parser.add_argument("--kl-reference-bank", type=Path, help="Fixed shared denoising probe; diagnostics only")
    args = parser.parse_args()
    allowed = {"gym": {"hopper"}, "robomimic": {"can", "square"}}
    if args.task not in allowed[args.suite]:
        parser.error(f"Supported tasks for {args.suite}: {sorted(allowed[args.suite])}")
    stage = args.stage if args.mode == "prepare" else ("finetune" if args.mode == "smoke" else args.mode)
    if args.wandb_entity and args.mode not in ("finetune", "smoke", "pretrain"):
        parser.error("--wandb-entity applies to training runs")
    if stage == "eval" and (args.checkpoint is None or args.ft_denoising_steps is None):
        parser.error("eval requires --checkpoint and --ft-denoising-steps (use 0 for a BC checkpoint)")
    if args.noise_arm and stage != "finetune":
        parser.error("Noise arms apply to training; evaluation uses the common original sampler")
    if args.noise_scale != 1 and args.noise_arm != "scaled":
        parser.error("Only the scaled independent-noise arm accepts a nonunit scale")
    if args.kl_budget is not None and (args.noise_arm not in ("correlated", "permuted") or
                                      not math.isfinite(args.kl_budget) or args.kl_budget <= 0):
        parser.error("--kl-budget requires natural/permuted correlation and a finite positive value")
    if args.kl_reference_bank and args.kl_budget is None:
        parser.error("--kl-reference-bank requires --kl-budget")
    return args, stage


def config_for(args, stage):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    os.environ.setdefault("DPPO_DATA_DIR", str(ROOT / "data"))
    os.environ.setdefault("DPPO_LOG_DIR", str(ROOT / "log"))
    os.environ.setdefault("DPPO_WANDB_ENTITY", "disabled")
    OmegaConf.register_new_resolver("eval", eval, replace=True)  # Trusted upstream configs only.
    OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
    OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
    task_dir = args.task
    if args.suite == "gym":
        task_dir = "hopper-medium-v2" if stage == "pretrain" else "hopper-v2"
    config_name = {"finetune": "ft_ppo_diffusion_mlp", "pretrain": "pre_diffusion_mlp", "eval": "eval_diffusion_mlp"}[stage]
    source = UPSTREAM / "cfg" / args.suite / stage / task_dir
    overrides = [f"seed={args.seed}"]
    if stage != "eval" and not getattr(args, "wandb_entity", None):
        overrides.append("wandb=null")
    overrides.extend(args.override)
    with initialize_config_dir(config_dir=str(source), version_base=None):
        cfg = compose(config_name=config_name, overrides=overrides)
    if getattr(args, "wandb_entity", None):
        cfg.wandb.entity = args.wandb_entity
    if args.checkpoint is not None:
        cfg.base_policy_path = str(args.checkpoint.expanduser().resolve())
    if args.ft_denoising_steps is not None:
        cfg.ft_denoising_steps = args.ft_denoising_steps
    if stage == "eval":
        # Released YAML references a nonexistent diffusion_eval_ft module.
        # BC must load EMA weights, as training does; the RL evaluation class
        # loads actor/actor_ft from the fine-tuned checkpoint's model dictionary.
        cfg.model._target_ = ("experiments.evaluation.BCEvalDiffusion" if args.ft_denoising_steps == 0
                              else "model.diffusion.diffusion_eval.DiffusionEval")
    if args.mode == "smoke":
        # Keep model and diffusion settings; deliberately shrink the run, not a result replication.
        cfg.env.n_envs = 2
        cfg.train.n_steps = math.ceil(cfg.env.max_episode_steps / cfg.act_steps)
        cfg.train.n_train_itr = 4  # iteration 0 evaluates; 1--3 perform actor/critic updates
        cfg.train.n_critic_warmup_itr = 0
        cfg.train.batch_size = 128
        cfg.train.update_epochs = 1
        cfg.train.save_model_freq = 1
        cfg.train.val_freq = 10
        for scheduler in [cfg.train.actor_lr_scheduler, cfg.train.critic_lr_scheduler]:
            scheduler.first_cycle_steps = 4
            scheduler.warmup_steps = 0
        cfg.env.save_video = False
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir = args.run_dir or Path(os.environ["DPPO_LOG_DIR"]) / "launches" / f"{args.mode}-{args.suite}-{args.task}-s{args.seed}-{timestamp}"
    cfg.logdir = str(run_dir.expanduser().resolve())
    if getattr(args, "noise_arm", None):
        from omegaconf import open_dict
        with open_dict(cfg.model):
            cfg.model._target_ = "experiments.correlated_ppo.CorrelatedPPODiffusion"
            cfg.model.noise_rho = .1 if args.noise_arm in ("correlated", "permuted") else 0.
            cfg.model.noise_permuted = args.noise_arm == "permuted"
            cfg.model.noise_scale = args.noise_scale
            cfg.model.diagnostics_path = str(Path(cfg.logdir) / "update-diagnostics.jsonl")
        if args.noise_arm in ("matched-iid", "fixed-late", "learned-shared", "learned-per-step"):
            cfg._target_ = "experiments.learned_rho.LearnedRhoAgent"
            cfg.model._target_ = "experiments.learned_rho.LearnedRhoDiffusion"
            with open_dict(cfg.model):
                cfg.model.rho_mode = args.noise_arm
    if getattr(args, "kl_budget", None) is not None:
        from omegaconf import open_dict
        cfg._target_ = "experiments.kl_budget_agent.KLBudgetAgent"
        cfg.train.target_kl = None
        with open_dict(cfg.model):
            cfg.model._target_ = "experiments.kl_budget.KLBudgetDiffusion"
            cfg.model.kl_budget = args.kl_budget
            cfg.model.kl_reference_bank = str(args.kl_reference_bank.resolve()) if args.kl_reference_bank else None
    OmegaConf.resolve(cfg)
    return cfg, source / f"{config_name}.yaml"


def required_assets(cfg):
    spec = importlib.util.spec_from_file_location("dppo_download_urls", UPSTREAM / "script/download_url.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assets = []
    if "train_dataset_path" in cfg:
        assets.append({"kind": "dataset", "path": cfg.train_dataset_path, "url": module.get_dataset_download_url(cfg), "folder": True})
    if "normalization_path" in cfg:
        assets.append({"kind": "normalization", "path": cfg.normalization_path, "url": module.get_normalization_download_url(cfg), "folder": False})
    if "base_policy_path" in cfg:
        if not cfg.base_policy_path:
            raise ValueError("A nonempty checkpoint path is required.")
        assets.append({"kind": "checkpoint", "path": cfg.base_policy_path, "url": module.get_checkpoint_download_url(cfg), "folder": False})
    return assets


def stage_assets(assets):
    import gdown
    for asset in assets:
        path = Path(asset["path"])
        if not path.is_file() or path.stat().st_size == 0:
            if not asset["url"]:
                raise FileNotFoundError(f"Custom checkpoint missing and has no official download URL: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            if asset["folder"]:
                gdown.download_folder(url=asset["url"], output=str(path.parent), use_cookies=False)
            else:
                partial = path.with_name(path.name + ".part")
                result = gdown.download(url=asset["url"], output=str(partial), fuzzy=True, use_cookies=False)
                if result is None or not partial.is_file() or partial.stat().st_size == 0:
                    raise RuntimeError(f"Download failed: {asset['url']}")
                partial.replace(path)
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Expected asset absent after download: {path}")
        asset["sha256"] = sha256(path)
        asset["size_bytes"] = path.stat().st_size
    # These are observed local hashes; upstream does not publish reference hashes.
    return assets


def main():
    args, stage = parse_args()
    cfg, source = config_for(args, stage)
    from omegaconf import OmegaConf
    assets = required_assets(cfg)
    if args.dry_run:
        print(json.dumps({"mode": args.mode, "source_config": str(source), "assets": assets,
                          "resolved_config": OmegaConf.to_container(cfg)}, indent=2))
        return 0
    if args.mode == "prepare":
        assets = stage_assets(assets)
        directory = Path(os.environ["DPPO_DATA_DIR"]) / "manifests"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{args.suite}-{args.task}-{stage}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')}.json"
        path.write_text(json.dumps({"assets": assets, "source_config": str(source), "hash_type": "observed SHA256, not upstream-authenticated"}, indent=2) + "\n")
        print(f"Assets ready; manifest: {path}")
        return 0
    missing = [a["path"] for a in assets if not Path(a["path"]).is_file() or Path(a["path"]).stat().st_size == 0]
    if missing:
        raise FileNotFoundError("Stage assets on an internet-enabled node using prepare before launching: " + ", ".join(missing))
    run_dir = Path(cfg.logdir)
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata_dir = run_dir / "provenance"
    metadata_dir.mkdir()
    # Save the resolved config used for this exact launch; no second timestamp resolution.
    OmegaConf.save(cfg, metadata_dir / "config.yaml")
    command = [sys.executable, str(UPSTREAM / "script/run.py"), "--config-dir", str(metadata_dir), "--config-name", "config", f"hydra.run.dir={cfg.logdir}"]
    sha = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    diff = subprocess.check_output(["git", "-C", str(UPSTREAM), "diff", "HEAD"], text=True)
    status = subprocess.check_output(["git", "-C", str(UPSTREAM), "status", "--short", "--untracked-files=normal"], text=True)
    (metadata_dir / "upstream.patch").write_text(diff)
    (metadata_dir / "pip-freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    for asset in assets:
        asset["sha256"] = sha256(asset["path"])
    metadata = {"command": command, "source_config": str(source), "seed": cfg.seed, "mode": args.mode,
                "upstream_sha": sha, "expected_upstream_sha": EXPECTED_SHA, "upstream_has_diff": bool(diff), "upstream_status": status,
                "python": sys.version, "platform": platform.platform(), "assets": assets,
                "started_utc": datetime.now(timezone.utc).isoformat(), "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID")}
    try:
        metadata["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError):
        metadata["nvidia_smi"] = "unavailable"
    path = metadata_dir / "manifest.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    print("Launching:", shlex.join(command), flush=True)
    with (run_dir / "console.log").open("w") as output:
        child_env = os.environ.copy()
        child_env["PYTHONPATH"] = str(ROOT) + (os.pathsep + child_env["PYTHONPATH"] if child_env.get("PYTHONPATH") else "")
        process = subprocess.Popen(command, cwd=UPSTREAM, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end="", flush=True)
            output.write(line)
            output.flush()
        returncode = process.wait()
    metadata.update(finished_utc=datetime.now(timezone.utc).isoformat(), returncode=returncode)
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
