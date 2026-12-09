#!/usr/bin/env python3
"""Distill the Square DPPO teacher and run a paired teacher/student evaluation."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external/dppo"
sys.path[:0] = [str(ROOT), str(UPSTREAM)]

import hydra
import numpy as np
import torch

from env.gym_utils import make_async
from experiments.one_step import SquareStudent, chamfer_loss
from model.diffusion.diffusion import Sample
from scripts.audit_checkpoints import evaluate
from scripts.experiment import config_for, sha256
from scripts.frozen_diagnostics import batched_observation

SAMPLES = 16
BATCH_SIZE = 128


@torch.no_grad()
def collect(venv, teacher, cfg, seed, batches):
    states = []
    torch.manual_seed(seed)
    for batch in range(batches):
        first_seed = seed + batch * cfg.env.n_envs
        options = [{"seed": first_seed + index} for index in range(cfg.env.n_envs)]
        obs = batched_observation(venv.reset_arg(options_list=options))
        steps = cfg.env.max_episode_steps // cfg.act_steps
        for step in range(steps):
            state = torch.as_tensor(obs["state"], device=cfg.device, dtype=torch.float32)
            states.append(state[:, 0].clone())
            actions = teacher({"state": state}, deterministic=True).trajectories
            obs, _, terminated, truncated, _ = venv.step(actions.cpu().numpy())
            if not np.all((terminated | truncated) == (step == steps - 1)):
                raise RuntimeError("Unexpected Square episode boundary")
            obs = batched_observation(obs)
        print(f"Collected batch {batch + 1}/{batches} from reset seed {first_seed}", flush=True)

    states = torch.cat(states)
    targets = []
    for batch in states.split(BATCH_SIZE):
        condition = batch.repeat_interleave(SAMPLES, dim=0).unsqueeze(1)
        actions = teacher({"state": condition}, deterministic=True).trajectories
        targets.append(actions.unflatten(0, (len(batch), SAMPLES)))
    return states, torch.cat(targets)


def candidates(student, states, noise):
    return student(states.unsqueeze(1).expand(-1, SAMPLES, -1), noise)


def fit(student, train, validation, epochs):
    states, targets = train
    validation_states, validation_targets = validation
    generator = torch.Generator(device=states.device).manual_seed(0)
    validation_noise = torch.randn(len(validation_states), SAMPLES, 28,
                                   device=states.device, generator=generator)
    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4)
    validation_loss = []
    for epoch in range(epochs + 1):
        if epoch:
            for rows in torch.randperm(len(states), device=states.device, generator=generator).split(BATCH_SIZE):
                noise = torch.randn(len(rows), SAMPLES, 28, device=states.device, generator=generator)
                loss = chamfer_loss(candidates(student, states[rows], noise), targets[rows])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            loss = chamfer_loss(candidates(student, validation_states, validation_noise), validation_targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        validation_loss.append(float(loss))
        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch}/{epochs}, validation Chamfer {loss.item():.4f}", flush=True)
    return validation_loss


@torch.no_grad()
def time_policy(policy, state):
    cond = {"state": state}
    samples = []
    for index in range(110):
        if state.is_cuda:
            torch.cuda.synchronize(state.device)
        start = time.perf_counter()
        policy(cond, deterministic=True)
        if state.is_cuda:
            torch.cuda.synchronize(state.device)
        if index >= 10:
            samples.append(1000 * (time.perf_counter() - start))
    return {"median_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--rollout-batches", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--n-envs", type=int, default=20)
    args = parser.parse_args()
    if min(args.epochs, args.episodes, args.n_envs, args.rollout_batches) < 1 or args.episodes % args.n_envs:
        parser.error("counts must be positive and episodes must be a multiple of n-envs")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    args.env_seed, args.sample_seed = 600000, 620000
    config_args = SimpleNamespace(suite="robomimic", task="square", seed=args.env_seed, mode="eval",
                                  checkpoint=args.teacher, ft_denoising_steps=10, run_dir=args.output,
                                  override=[f"device={args.device}", f"env.n_envs={args.n_envs}",
                                            "+env.wrappers.multi_step.pass_full_observations=true"])
    cfg, _ = config_for(config_args, "eval")
    torch.set_num_threads(1)
    os.chdir(UPSTREAM)
    venv = make_async(cfg.env_name, num_envs=args.n_envs, wrappers=cfg.env.wrappers,
                      obs_dim=cfg.obs_dim, action_dim=cfg.action_dim,
                      robomimic_env_cfg_path=cfg.robomimic_env_cfg_path)
    try:
        teacher = hydra.utils.instantiate(cfg.model).eval().requires_grad_(False)
        train = collect(venv, teacher, cfg, 500000, args.rollout_batches)
        validation = collect(venv, teacher, cfg, 550000, 1)
        torch.manual_seed(0)
        student = SquareStudent().to(args.device)
        history = fit(student, train, validation, args.epochs)
        student.eval()
        torch.save(student.state_dict(), args.output / "student.pt")

        def sample_student(cond, deterministic=True):
            state = cond["state"][:, 0]
            noise = torch.randn(len(state), 28, device=state.device)
            return Sample(student(state, noise), None)

        teacher_dir = args.output / "teacher"
        student_dir = args.output / "student"
        teacher_dir.mkdir()
        student_dir.mkdir()
        teacher_metrics, initial = evaluate(venv, teacher, cfg, args, teacher_dir, None)
        student_metrics, _ = evaluate(venv, sample_student, cfg, args, student_dir, initial)
        state = torch.as_tensor(initial[:1], device=args.device, dtype=torch.float32)
        summary = {"teacher_sha256": sha256(cfg.model.network_path),
                   "normalization_sha256": sha256(cfg.normalization_path),
                   "parameters": vars(args), "samples_per_observation": SAMPLES,
                   "validation_chamfer": history, "teacher": teacher_metrics, "student": student_metrics,
                   "teacher_latency": time_policy(teacher, state),
                   "student_latency": time_policy(sample_student, state)}
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=str, allow_nan=False) + "\n")
    finally:
        venv.close()


if __name__ == "__main__":
    main()
