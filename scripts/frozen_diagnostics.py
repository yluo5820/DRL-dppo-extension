#!/usr/bin/env python3
"""Paired frozen-BC rollouts, conditional action diversity, and noise interventions.

All policies share the released checkpoint. Only reverse-process noise changes.
This is a diagnostic pilot, not a test of fine-tuned policy performance.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external/dppo"
sys.path[:0] = [str(ROOT), str(UPSTREAM)]
import numpy as np
import torch
from experiments.noise import sample_frozen, temporal_covariance

VARIANTS = [("bc_eval", "eval", 0.), ("upstream", "upstream", 0.), ("iid", "iid", 0.),
            ("corr_05", "correlated", .5), ("perm_05", "permuted", .5), ("corr_08", "correlated", .8),
            ("corr_01", "correlated", .1), ("late_corr_05", "late_correlated", .5),
            ("late_perm_05", "late_permuted", .5)]
DEFAULT_VARIANTS = [v[0] for v in VARIANTS[:6]]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def batched_observation(observation):
    # Upstream reset_arg returns one dict per worker; step returns a dict of
    # batched arrays. This matches TrainAgent/EvalAgent.reset_env_all.
    if isinstance(observation, list):
        return {key: np.stack([item[key] for item in observation]) for key in observation[0]}
    return observation


def wilson(success):
    n, p, z = len(success), float(np.mean(success)), 1.96
    center = (p + z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    return [float(center-half), float(center+half)]


def rollout(venv, model, cfg, args, name, variant, rho, reference_initial=None):
    """Explicit reset seeds pair episodes; terminal observations exclude reset jumps."""
    batches = []
    steps = cfg.env.max_episode_steps // cfg.act_steps
    norm = np.load(cfg.normalization_path)
    obs_scale = (norm["obs_max"] - norm["obs_min"] + 1e-6) / 2
    def eef(obs):
        return (obs[..., :3] + 1) * obs_scale[:3] + norm["obs_min"][:3]
    for batch in range(args.batches):
        seeds = np.arange(args.n_envs) + args.env_seed + batch * args.n_envs
        obs = batched_observation(venv.reset_arg(options_list=[{"seed": int(seed)} for seed in seeds]))
        initial = obs["state"].copy()
        if reference_initial is not None:
            np.testing.assert_allclose(initial, reference_initial[batch], rtol=0, atol=1e-6,
                                       err_msg="Episode initial observations are not paired")
        sample_seed = args.sample_seed + batch
        torch.manual_seed(sample_seed)
        generator = torch.Generator(device=args.device).manual_seed(sample_seed)
        observations, rewards, actions, motions = [initial[:, -1]], [], [], []
        for step in range(steps):
            cond = {"state": torch.as_tensor(obs["state"], dtype=torch.float32, device=args.device)}
            with torch.no_grad():
                action = (model(cond, deterministic=True).trajectories if variant == "eval" else
                          sample_frozen(model, cond, variant=variant, rho=rho, generator=generator).actions)
            action = action[:, :cfg.act_steps].cpu().numpy()
            if not np.isfinite(action).all():
                raise FloatingPointError("Nonfinite sampled action")
            nxt, reward, terminated, truncated, infos = venv.step(action)
            nxt = batched_observation(nxt)
            done = terminated | truncated
            # Can uses fixed 300-step episodes; fail instead of silently mixing resets.
            assert np.all(done == (step == steps - 1)), (step, done)
            final = np.stack([info["final_obs"]["state"][-1] if done[i] else nxt["state"][i, -1]
                              for i, info in enumerate(infos)])
            primitive = np.stack([info["full_obs"]["state"] for info in infos])
            assert primitive.shape[1] == cfg.act_steps
            track = np.concatenate([obs["state"][:, -1:, :], primitive], axis=1)
            motions.append(np.linalg.norm(np.diff(eef(track), axis=1), axis=-1))
            observations.append(final)
            rewards.append(reward)
            actions.append(action)
            obs = nxt
        batches.append({"initial": initial, "seeds": seeds,
                        "obs": np.stack(observations, axis=1), "rewards": np.stack(rewards, axis=1),
                        "actions": np.stack(actions, axis=1), "eef_step_distance": np.stack(motions, axis=1)})
        print(f"Frozen {name}: batch {batch+1}/{args.batches}, {args.n_envs} complete episodes", flush=True)
    data = {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}
    best = data["rewards"].max(axis=1) / cfg.act_steps
    data["success"] = best >= cfg.env.best_reward_threshold_for_success
    data["any_positive_reward"] = data["rewards"].max(axis=1) > 0
    data["eef_net_distance"] = np.linalg.norm(eef(data["obs"][:, -1]) - eef(data["obs"][:, 0]), axis=-1)
    data["eef_path_length"] = data["eef_step_distance"].sum(axis=(1, 2))
    np.savez_compressed(args.output / f"rollouts-{name}.npz", **data)
    flattened_actions = data["actions"].reshape(-1, cfg.horizon_steps, cfg.action_dim)
    controller_input = (flattened_actions + 1) / 2 * (norm["action_max"]-norm["action_min"]) + norm["action_min"]
    result = {"episodes": len(best), "success_rate": float(data["success"].mean()),
              "success_wilson_95": wilson(data["success"]),
              "any_positive_reward_rate": float(data["any_positive_reward"].mean()),
              "mean_episode_reward": float(data["rewards"].sum(axis=1).mean()),
              "mean_eef_net_distance_m": float(data["eef_net_distance"].mean()),
              "mean_eef_path_length_m": float(data["eef_path_length"].mean()),
              "mean_within_chunk_action_difference_sq": float(np.diff(flattened_actions, axis=1).var() + np.diff(flattened_actions, axis=1).mean()**2),
              "normalized_action_outside_unit_fraction": float((np.abs(flattened_actions) > 1).mean()),
              "controller_input_outside_unit_fraction": float((np.abs(controller_input) > 1).mean()),
              "visited_normalized_state_variance_trace": float(data["obs"].reshape(-1, cfg.obs_dim).var(axis=0).sum()),
              "initial_observation_sha256": digest(data["initial"])}
    return data, result, [batch["initial"] for batch in batches]


@torch.no_grad()
def conditional_probes(model, bank, args):
    """Same observations and underlying white draws for every stochastic variant."""
    states, samples = len(bank), args.samples
    cond = {"state": torch.as_tensor(np.repeat(bank, samples, axis=0), dtype=torch.float32, device=args.device)}
    shape = (states*samples, model.horizon_steps, model.action_dim)
    generator = torch.Generator(device=args.device).manual_seed(args.sample_seed + 10000)
    latent = torch.randn(shape, generator=generator, device=args.device)
    whites = torch.randn((model.denoising_steps, *shape), generator=generator, device=args.device)
    replacement = torch.randn(shape, generator=generator, device=args.device)
    results = {}
    for name, variant, rho in VARIANTS[1:]:
        if name not in args.variants:
            continue
        output = sample_frozen(model, cond, variant, rho, return_chain=True, initial_noise=latent, step_noises=whites)
        actions = output.actions.reshape(states, samples, model.horizon_steps, model.action_dim)
        centered = actions - actions.mean(dim=1, keepdim=True)
        cov = torch.einsum("nshd,nsjd->nhj", centered, centered) / ((samples-1)*model.action_dim)
        per_state_trace = cov.diagonal(dim1=-2, dim2=-1).sum(-1) * model.action_dim
        variances = cov.diagonal(dim1=-2, dim2=-1).clamp(min=1e-12)
        corr = cov / torch.sqrt(variances[:, :, None]*variances[:, None, :])
        chain = output.chain.reshape(states, samples, model.denoising_steps+1, model.horizon_steps, model.action_dim)
        stage_trace = chain.var(dim=1).sum(dim=(-2, -1)).mean(dim=0)
        covariance = temporal_covariance(model.horizon_steps, rho, variant.endswith("permuted"), device=args.device)
        # Intervention: replace exactly one reverse-stage white draw, holding all
        # other white draws and the initial latent fixed. This measures influence,
        # not an additive variance decomposition or a universal retained fraction.
        sensitivity = []
        for stage in sorted(set([0, model.denoising_steps//4, model.denoising_steps//2,
                                 3*model.denoising_steps//4, model.denoising_steps-1])):
            changed_whites = whites.clone()
            changed_whites[stage] = replacement
            changed = sample_frozen(model, cond, variant, rho, initial_noise=latent, step_noises=changed_whites).actions
            final_sq = (changed-output.actions).square().sum(dim=(-2,-1)).mean()
            t = model.denoising_steps-1-stage
            std = torch.exp(.5*model.ddpm_logvar_clipped[t]).clamp(min=model.get_min_sampling_denoising_std())
            delta_white = replacement-whites[stage]
            if variant == "upstream":
                delta_noise = replacement.clamp(-model.randn_clip_value, model.randn_clip_value)-whites[stage].clamp(-model.randn_clip_value, model.randn_clip_value)
            elif variant.startswith("late_") and t >= model.ft_denoising_steps:
                delta_noise = delta_white
            else:
                delta_noise = torch.einsum("ij,bjd->bid", torch.linalg.cholesky(covariance), delta_white)
            injected_sq = (std*delta_noise).square().sum(dim=(-2,-1)).mean()
            sensitivity.append({"reverse_stage": stage, "diffusion_t": t,
                                "final_action_delta_sq": float(final_sq), "injected_delta_sq": float(injected_sq),
                                "mean_square_gain": float(final_sq/injected_sq)})
        result = {"states": states, "samples_per_state": samples,
                  "final_conditional_variance_trace": float(per_state_trace.mean()),
                  "centered_adjacent_correlation": float(corr.diagonal(offset=1, dim1=-2, dim2=-1).mean()),
                  "centered_within_chunk_difference_sq": float(centered.diff(dim=2).square().mean()),
                  "total_within_chunk_difference_sq": float(actions.diff(dim=2).square().mean()),
                  "stage_conditional_variance_trace": stage_trace.cpu().tolist(),
                  "stage_replacement_influence": sensitivity,
                  "nominal_injected_covariance_trace": float(torch.trace(covariance)),
                  "nominal_injected_covariance_logdet": float(torch.logdet(covariance)),
                  "correlation_applied_at_denoising_t": list(range(model.ft_denoising_steps if variant.startswith("late_") else model.denoising_steps)) if rho else [],
                  "injected_noise_clipped": variant=="upstream"}
        np.savez_compressed(args.output / f"conditional-{name}.npz", actions=actions.cpu().numpy(),
                            per_state_variance_trace=per_state_trace.cpu().numpy(), covariance=cov.cpu().numpy())
        results[name] = result
        write_json(args.output / "conditional-summary.json", results)
        print(f"Conditional probes completed: {name}", flush=True)
    return results


def paired_effects(output, selected=None):
    """Episode-paired pilot uncertainty; no claims about training-seed variance."""
    pairs = [("iid", "upstream"), ("corr_05", "iid"), ("perm_05", "iid"),
             ("corr_05", "perm_05"), ("corr_08", "corr_05"), ("corr_01", "iid"),
             ("late_corr_05", "iid"), ("late_perm_05", "iid"), ("late_corr_05", "late_perm_05"),
             ("late_corr_05", "corr_05")]
    selected = DEFAULT_VARIANTS if selected is None else selected
    results = {}
    rng = np.random.default_rng(8811)
    for treatment, control in pairs:
        if treatment not in selected or control not in selected:
            continue
        with np.load(output / f"rollouts-{treatment}.npz") as a, np.load(output / f"rollouts-{control}.npz") as b:
            np.testing.assert_array_equal(a["seeds"], b["seeds"])
            np.testing.assert_allclose(a["initial"], b["initial"], rtol=0, atol=1e-6)
            intervals = {}
            for metric in ["success", "any_positive_reward", "eef_net_distance", "eef_path_length"]:
                delta = a[metric].astype(float) - b[metric].astype(float)
                draws = rng.integers(0, len(delta), size=(5000, len(delta)))
                intervals[metric] = {"mean_difference": float(delta.mean()),
                                     "paired_bootstrap_95": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()}
            results[f"{treatment}_minus_{control}"] = intervals
    return results


@torch.no_grad()
def branch_probes(venv, model, cfg, args):
    """Repeat short rollouts from the same initial states with different noise.

This isolates within-initial-state motion diversity from differences in starting
poses. It is local exploration, not a measure of task usefulness by itself.
"""
    seeds = np.arange(args.n_envs) + args.env_seed + 100000
    norm = np.load(cfg.normalization_path)
    scale = (norm["obs_max"]-norm["obs_min"]+1e-6)/2
    reference = None
    results = {}
    for name, variant, rho in VARIANTS[1:]:
        if name not in args.variants:
            continue
        endpoints, returns, action_energy = [], [], []
        for repeat in range(args.branch_repeats):
            obs = batched_observation(venv.reset_arg(options_list=[{"seed": int(seed)} for seed in seeds]))
            if reference is None:
                reference = obs["state"].copy()
            np.testing.assert_allclose(obs["state"], reference, rtol=0, atol=1e-6)
            generator = torch.Generator(device=args.device).manual_seed(args.sample_seed+20000+repeat)
            reward_sum, energy = np.zeros(args.n_envs), np.zeros(args.n_envs)
            for step in range(args.branch_steps):
                cond = {"state": torch.as_tensor(obs["state"], dtype=torch.float32, device=args.device)}
                action = sample_frozen(model, cond, variant, rho, generator=generator).actions[:, :cfg.act_steps].cpu().numpy()
                obs, reward, terminated, truncated, _ = venv.step(action)
                obs = batched_observation(obs)
                assert not (terminated | truncated).any(), "Branch probes must finish before episode timeout"
                energy += np.square(action).sum(axis=(1,2))
                reward_sum += reward
            endpoints.append(obs["state"][:, -1].copy())
            returns.append(reward_sum)
            action_energy.append(energy)
        endpoints = np.stack(endpoints, axis=1)  # initial state, repeated noise draw, state coordinate
        physical = (endpoints+1)*scale + norm["obs_min"]
        eef_variance = physical[:, :, :3].var(axis=1, ddof=1).sum(axis=-1)
        state_variance = endpoints.var(axis=1, ddof=1).sum(axis=-1)
        np.savez_compressed(args.output / f"branches-{name}.npz", initial=reference, seeds=seeds,
                            endpoints=endpoints, returns=np.stack(returns, axis=1),
                            normalized_action_energy=np.stack(action_energy, axis=1),
                            eef_variance_trace=eef_variance, state_variance_trace=state_variance)
        results[name] = {"initial_states": args.n_envs, "noise_repeats": args.branch_repeats,
                         "physical_steps": args.branch_steps*cfg.act_steps,
                         "mean_conditional_eef_variance_trace_m2": float(eef_variance.mean()),
                         "mean_conditional_normalized_state_variance_trace": float(state_variance.mean()),
                         "any_positive_reward_rate": float((np.stack(returns)>0).mean())}
        print(f"Same-start branching probes completed: {name}", flush=True)
        write_json(args.output / "branch-summary.json", results)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n-envs", type=int, default=20)
    p.add_argument("--batches", type=int, default=5)
    p.add_argument("--bank-states", type=int, default=64)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--env-seed", type=int, default=20000)
    p.add_argument("--sample-seed", type=int, default=30000)
    p.add_argument("--variants", nargs="+", choices=[v[0] for v in VARIANTS], default=DEFAULT_VARIANTS)
    p.add_argument("--branch-repeats", type=int, default=8)
    p.add_argument("--branch-steps", type=int, default=10, help="Chunk decisions per short branch")
    p.add_argument("--bank", type=Path, help="Run conditional probes only on a saved (N,1,23) observation bank")
    args = p.parse_args()
    args.output = args.output.resolve()
    if args.bank:
        args.bank = args.bank.resolve()
    assert args.n_envs > 0 and args.batches > 0 and args.samples > 1 and args.bank_states > 0
    assert args.branch_repeats > 1 and 0 < args.branch_steps < 75
    assert args.bank or "bc_eval" in args.variants, "Include BC evaluation to collect the shared observation bank"
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("DPPO_DATA_DIR", str(ROOT / "data"))
    os.environ.setdefault("DPPO_LOG_DIR", str(ROOT / "log"))
    os.environ.setdefault("DPPO_WANDB_ENTITY", "disabled")
    os.chdir(UPSTREAM)
    from omegaconf import OmegaConf
    import hydra
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(UPSTREAM / "cfg/robomimic/finetune/can/ft_ppo_diffusion_mlp.yaml")
    cfg.device, cfg.wandb = args.device, None
    cfg.logdir = str(args.output)
    cfg.env.n_envs = args.n_envs
    cfg.env.wrappers.multi_step.pass_full_observations = True
    OmegaConf.save(cfg, args.output / "config.yaml", resolve=True)
    random.seed(args.sample_seed)
    np.random.seed(args.sample_seed)
    torch.set_num_threads(1)
    # Fork simulator workers before initializing CUDA.
    venv = None
    if args.bank is None:
        from env.gym_utils import make_async
        venv = make_async(cfg.env_name, num_envs=args.n_envs, wrappers=cfg.env.wrappers,
                          obs_dim=cfg.obs_dim, action_dim=cfg.action_dim,
                          robomimic_env_cfg_path=cfg.robomimic_env_cfg_path)
    model = hydra.utils.instantiate(cfg.model).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    checkpoint = torch.load(cfg.base_policy_path, map_location=args.device, weights_only=True)["ema"]
    count = 0
    for name, value in checkpoint.items():
        if name.startswith("network."):
            suffix = name.removeprefix("network.")
            assert torch.equal(model.actor.state_dict()[suffix], value)
            assert torch.equal(model.actor_ft.state_dict()[suffix], value)
            count += 1
    assert count > 0
    report = {"started_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
              "scope": "conditional probes on supplied bank; no environment rollout" if args.bank else "frozen released BC, Can state observations; diagnostic pilot",
              "checkpoint_sha256": hashlib.sha256(Path(cfg.base_policy_path).read_bytes()).hexdigest(),
              "verified_checkpoint_tensors": count,
              "upstream_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "parameters": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
              "rollouts": {}, "caveats": ["State variance and motion are descriptive, not proof of useful exploration.",
              "Confidence intervals describe this checkpoint's episodes, not variation across training seeds.",
              "Injected-noise entropy is not final-action entropy.",
              "Stage replacement gains are coupled interventions, not an additive variance decomposition."]}
    start = time.monotonic()
    try:
        reference = None
        for name, variant, rho in ([] if args.bank else [v for v in VARIANTS if v[0] in args.variants]):
            data, result, initials = rollout(venv, model, cfg, args, name, variant, rho, reference)
            if reference is None:
                reference = initials
                pool = data["obs"][:, :-1].reshape(-1, 1, cfg.obs_dim)
                inds = np.random.default_rng(12345).choice(len(pool), min(args.bank_states, len(pool)), replace=False)
                bank = pool[inds]
                np.save(args.output / "observation-bank.npy", bank)
            report["rollouts"][name] = result
            write_json(args.output / "summary.json", report)
        if args.bank:
            bank = np.load(args.bank.resolve())
        else:
            report["paired_effects"] = paired_effects(args.output, args.variants)
            report["branches"] = branch_probes(venv, model, cfg, args)
        assert bank.ndim == 3 and bank.shape[1:] == (cfg.cond_steps, cfg.obs_dim)
        report["conditional"] = conditional_probes(model, bank, args)
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if venv is not None:
            venv.close()
        report["elapsed_seconds"] = time.monotonic()-start
        write_json(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
