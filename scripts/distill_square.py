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


def rollin_policy(teacher, student, device, seed, student_probability):
    rng = torch.Generator(device=device).manual_seed(seed)

    def sample(state):
        noise = torch.randn(len(state), 28, device=device, generator=rng)
        actions = student(state[:, 0], noise)
        if student_probability == 1:
            return actions
        intervene = torch.rand(len(state), device=device, generator=rng) >= student_probability
        if student_probability == 0.5:
            # Preserve the teacher's full batched sampling in the two initial roll-ins.
            expert = teacher({"state": state}, deterministic=True).trajectories
            return torch.where(intervene[:, None, None], expert, actions)
        if intervene.any():
            actions[intervene] = teacher({"state": state[intervene]}, deterministic=True).trajectories
        return actions

    return sample


@torch.no_grad()
def collect(venv, teacher, cfg, seed, batches, rollin=None, through_success=False):
    states = []
    torch.manual_seed(seed)
    if rollin is None:
        def rollin(state):
            return teacher({"state": state}, deterministic=True).trajectories

    for batch in range(batches):
        first_seed = seed + batch * cfg.env.n_envs
        options = [{"seed": first_seed + index} for index in range(cfg.env.n_envs)]
        obs = batched_observation(venv.reset_arg(options_list=options))
        steps = cfg.env.max_episode_steps // cfg.act_steps
        frames, keep = [], []
        solved = np.zeros(cfg.env.n_envs, dtype=bool)
        for step in range(steps):
            state = torch.as_tensor(obs["state"], device=cfg.device, dtype=torch.float32)
            frames.append(state[:, 0].clone())
            actions = rollin(state)
            obs, reward, terminated, truncated, _ = venv.step(actions.cpu().numpy())
            if not np.all((terminated | truncated) == (step == steps - 1)):
                raise RuntimeError("Unexpected Square episode boundary")
            if through_success:
                keep.append(~solved)
                solved |= np.asarray(reward) / cfg.act_steps >= cfg.env.best_reward_threshold_for_success
            obs = batched_observation(obs)
        if through_success:
            mask = torch.as_tensor(np.stack(keep), device=cfg.device)
            states.append(torch.stack(frames)[mask])
        else:
            states.extend(frames)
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


def fit(student, train, validation, epochs, action_scale=None):
    states, targets = train
    validation_states, validation_targets = validation
    generator = torch.Generator(device=states.device).manual_seed(0)
    validation_noise = torch.randn(len(validation_states), SAMPLES, 28,
                                   device=states.device, generator=generator)
    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4)
    loss_for = chamfer_loss
    if action_scale is not None:
        def loss_for(samples, targets):
            return chamfer_loss(samples * action_scale, targets * action_scale)

    validation_loss = []
    for epoch in range(epochs + 1):
        if epoch:
            for rows in torch.randperm(len(states), device=states.device, generator=generator).split(BATCH_SIZE):
                noise = torch.randn(len(rows), SAMPLES, 28, device=states.device, generator=generator)
                loss = loss_for(candidates(student, states[rows], noise), targets[rows])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            loss = loss_for(candidates(student, validation_states, validation_noise), validation_targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        validation_loss.append(float(loss))
        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch}/{epochs}, validation Chamfer {loss.item():.4f}", flush=True)
    return validation_loss


def aggregate(venv, teacher, student, cfg, train, validation, args):
    # The last round visits states without teacher intervention and focuses on
    # reaching the first success in each episode.
    schedule = [(0.5, 1, args.epochs), (0.5, 1, args.epochs),
                (0.9, 4, args.epochs + args.epochs // 5), (1.0, 6, args.epochs)]
    action_scale = None
    reports = []
    for index, (probability, batches, epochs) in enumerate(schedule, start=1):
        seed = 500000 + 10000 * index
        student.eval()
        policy = rollin_policy(teacher, student, cfg.device, seed, probability)
        data = collect(venv, teacher, cfg, seed, batches * args.rollout_batches, policy,
                       through_success=probability == 1)
        train = tuple(torch.cat((old, new)) for old, new in zip(train, data))
        if probability == 0.9:
            action_scale = train[1].std(dim=(0, 1, 2)).reciprocal()
            action_scale /= action_scale.square().mean().sqrt()
        student.train()
        history = fit(student, train, validation, epochs, action_scale)
        reports.append({"student_probability": probability, "new_states": len(data[0]),
                        "epochs": epochs, "validation_chamfer": history})
    return reports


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
    parser.add_argument("--env-seed", type=int, default=600000)
    parser.add_argument("--aggregate", action="store_true", help="Distill on increasingly student-led rollouts")
    args = parser.parse_args()
    if min(args.epochs, args.episodes, args.n_envs, args.rollout_batches) < 1 or args.episodes % args.n_envs:
        parser.error("counts must be positive and episodes must be a multiple of n-envs")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    args.sample_seed = args.env_seed + 20000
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
        student = SquareStudent(width=1480 if args.aggregate else 256).to(args.device)
        history = fit(student, train, validation, args.epochs)
        aggregation = aggregate(venv, teacher, student, cfg, train, validation, args) if args.aggregate else []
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
        if aggregation:
            summary["aggregation"] = aggregation
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=str, allow_nan=False) + "\n")
    finally:
        venv.close()


if __name__ == "__main__":
    main()
