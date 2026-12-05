#!/usr/bin/env python3
"""Prepare or run the fixed six-run Square KL-budget experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"external/dppo")]
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.square_crossover import (actor_digest, condition_summary, continuation, load_npz,
    load_policy, make_env, set_sampler, sha, utc, verify_loading, write_json, SAMPLERS)


def verify_manifest(manifest):
    assert manifest["budget"] == .05 and manifest["seeds"] == [0, 1, 2]
    assert manifest["arms"] == ["correlated", "permuted"]
    selection_path = ROOT/manifest["budget_selection"]["path"]
    assert sha(selection_path) == manifest["budget_selection"]["sha256"]
    assert json.loads(selection_path.read_text())["budget_nats"] == manifest["budget"]
    for item in manifest["inputs"].values():
        assert sha(item["path"]) == item["sha256"], item["path"]
    reference = json.loads(Path(manifest["inputs"]["reference_manifest"]["path"]).read_text())
    receipt = json.loads(Path(manifest["inputs"]["reference_receipt"]["path"]).read_text())
    assert receipt["status"] == "passed"
    assert receipt["bank_sha256"] == manifest["inputs"]["reference_bank"]["sha256"]
    assert reference["branch_steps"] == [80,200] and reference["repeats"] == 8
    assert reference["env_seeds"] == list(range(900000,900020))
    return reference


@torch.no_grad()
def common_continuations(training, output, manifest, reference, device, smoke=False):
    output.mkdir(exist_ok=False)
    bank = load_npz(manifest["inputs"]["reference_bank"]["path"])
    normalization = load_npz(manifest["inputs"]["normalization"]["path"])
    weights = [{"label": f"checkpoint-{i}", "checkpoint": str(training/f"checkpoint/state_{i}.pt"),
                "sha256": sha(training/f"checkpoint/state_{i}.pt"), "ft_steps": 10} for i in ([3] if smoke else [10,30])]
    loading = verify_loading({**reference, "weights": weights}, device)
    report = {"status": "running", "bank_sha256": manifest["inputs"]["reference_bank"]["sha256"],
              "loading": loading, "conditions": {}, "continuations": 0}
    venv, _ = make_env(reference, device)
    try:
        for weight in weights:
            model = load_policy(reference, weight, device)
            before = actor_digest(model)
            for sampler in (["correlated"] if smoke else SAMPLERS):
                set_sampler(model, sampler)
                key = f"{weight['label']}-{sampler}"
                folder = output/key; folder.mkdir()
                batches = []
                for step in ([200] if smoke else [80,200]):
                    for repeat in range(1 if smoke else 8):
                        data = continuation(venv, model, bank, step, (960100 if smoke else 940000)+repeat,
                                            device, normalization)
                        np.savez_compressed(folder/f"step-{step}-repeat-{repeat}.npz", **data)
                        batches.append(data); report["continuations"] += 20
                assert actor_digest(model) == before
                report["conditions"][key] = {"weight": weight, "sampler": sampler,
                                              "summary": condition_summary(batches), "actor_sha256_unchanged": True}
                write_json(output/"receipt.json", report)
                print(f"Completed common-state condition {key}", flush=True)
            del model
        assert report["continuations"] == (20 if smoke else 1920)
        report["total_primitive_interactions_including_prefix_replay"] = report["continuations"]*400
        report["status"] = "passed"
    finally:
        venv.close()
        write_json(output/"receipt.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run"])
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--preparation", type=Path)
    p.add_argument("--arm", choices=["correlated", "permuted"])
    p.add_argument("--seed", type=int, choices=[0,1,2], default=0)
    p.add_argument("--device", default=os.getenv("DPPO_DEVICE", "cuda:0"))
    args = p.parse_args()
    if args.mode == "run" and (not args.arm or not args.preparation):
        p.error("run requires --arm and --preparation")
    args.output = args.output.resolve(); args.manifest = args.manifest.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    manifest = json.loads(args.manifest.read_text())
    report = {"status": "running", "mode": args.mode, "started_utc": utc(), "arm": args.arm, "seed": args.seed,
              "job_id": os.getenv("SLURM_JOB_ID"), "array_task_id": os.getenv("SLURM_ARRAY_TASK_ID"),
              "manifest_sha256": sha(args.manifest), "source_bundle_sha256": sha(os.environ["DPPO_SOURCE_BUNDLE"]),
              "budget": manifest["budget"], "stages": []}
    def save(): write_json(args.output/"receipt.json", report)
    def run(name, command):
        record = {"name": name, "command": list(map(str, command)), "status": "running", "started_utc": utc()}
        report["stages"].append(record); save()
        print(f"KL-budget campaign: {name}", flush=True)
        with (args.output/f"{name}.log").open("w") as handle:
            result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
        record.update(status="passed" if result.returncode == 0 else "failed", returncode=result.returncode, finished_utc=utc()); save()
        if result.returncode:
            print((args.output/f"{name}.log").read_text()[-6000:], flush=True)
        result.check_returncode()
    def train(name, arm, smoke):
        run(name, [sys.executable, ROOT/"scripts/experiment.py", "smoke" if smoke else "finetune",
                   "--suite", "robomimic", "--task", "square", "--seed", str(args.seed),
                   "--run-dir", args.output/name, "--noise-arm", arm, "--kl-budget", str(manifest["budget"]),
                   "--kl-reference-bank", manifest["inputs"]["denoising_bank"]["path"],
                   "--checkpoint", manifest["inputs"]["bc_checkpoint"]["path"],
                   "--override", f"normalization_path={manifest['inputs']['normalization']['path']}",
                   "--override", f"device={args.device}",
                   *([] if smoke else ["--override", "train.n_train_itr=31", "--override", "train.save_model_freq=10",
                                       "--override", "train.actor_lr_scheduler.first_cycle_steps=201",
                                       "--override", "train.critic_lr_scheduler.first_cycle_steps=201"])])
        run(f"verify-{name}", [sys.executable, ROOT/"checks/verify_training.py", args.output/name,
                               "--iteration", "3" if smoke else "30"])
        run(f"verify-budget-{name}", [sys.executable, ROOT/"checks/verify_kl_budget.py", args.output/name,
                                      *(["--smoke"] if smoke else [])])
    try:
        save()
        reference = verify_manifest(manifest)
        if args.mode == "prepare":
            run("model-checks", [sys.executable, ROOT/"checks/kl_budget.py"])
            for arm in manifest["arms"]:
                name = f"smoke-{arm}"
                train(name, arm, True)
                report[f"common-smoke-{arm}"] = common_continuations(args.output/name, args.output/f"common-smoke-{arm}",
                                                                    manifest, reference, args.device, smoke=True)
                save()
        else:
            prep = json.loads((args.preparation/"receipt.json").read_text())
            assert prep["status"] == "passed"
            for key in ["manifest_sha256", "source_bundle_sha256", "budget"]:
                assert prep[key] == report[key]
            train("training", args.arm, False)
            report["training_primitive_interactions"] = 2160000
            run("evaluation", [sys.executable, ROOT/"scripts/experiment.py", "eval", "--suite", "robomimic",
                               "--task", "square", "--seed", "10000", "--checkpoint", args.output/"training/checkpoint/state_30.pt",
                               "--ft-denoising-steps", "10", "--run-dir", args.output/"evaluation", "--override", f"device={args.device}"])
            run("verify-evaluation", [sys.executable, ROOT/"checks/verify_eval.py", args.output/"evaluation/result.npz", "--episodes", "200"])
            run("paired-audit", [sys.executable, ROOT/"scripts/audit_checkpoints.py", "--task", "square",
                                 "--run-dir", args.output/"training", "--arm", args.arm, "--output", args.output/"paired-audit",
                                 "--episodes", "500", "--device", args.device])
            report["common_continuations"] = common_continuations(args.output/"training", args.output/"common-continuations",
                                                                  manifest, reference, args.device)
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["finished_utc"] = utc(); save()


if __name__ == "__main__":
    main()
