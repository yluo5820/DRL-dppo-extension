#!/usr/bin/env python3
"""Frozen covariance crossover with paired prefix replay and common-state probes.

All paths/checkpoint hashes and scientific cohorts are frozen in a manifest.
prepare verifies loading, creates/replays a common bank, and probes denoising.
run evaluates one of 13 weight settings under all three samplers, with no updates.
"""
import argparse
from datetime import datetime, timezone
import hashlib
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
from omegaconf import OmegaConf
import torch

from experiments.episode_metrics import episode_metrics
from experiments.noise import temporal_covariance
from scripts.experiment import config_for
from scripts.frozen_diagnostics import batched_observation

SAMPLERS = {"correlated": (.1, False, 1.), "permuted": (.1, True, 1.), "scaled": (0., False, 1.1)}


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def actor_digest(model):
    digest = hashlib.sha256()
    for prefix in ["actor", "actor_ft"]:
        for name, tensor in sorted(getattr(model, prefix).state_dict().items()):
            digest.update((prefix + "." + name).encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_inputs(manifest):
    for item in [manifest["bc"], manifest["reference"], *manifest["probe_weights"]]:
        assert sha(item["checkpoint"]) == item["sha256"], item["checkpoint"]
    assert sha(manifest["template_config"]) == manifest["template_config_sha256"]
    assert sha(manifest["normalization"]) == manifest["normalization_sha256"]
    assert len(manifest["weights"]) == 13 and len(manifest["probe_weights"]) == 24
    assert manifest["branch_steps"] == [80, 200] and manifest["repeats"] == 8
    assert manifest["env_seeds"] == list(range(900000, 900020))


def load_policy(manifest, weight, device):
    cfg = OmegaConf.load(manifest["template_config"])
    cfg.model.device = device
    cfg.model.network_path = weight["checkpoint"]
    cfg.model.diagnostics_path = None
    cfg.model.noise_rho = 0.
    cfg.model.noise_permuted = False
    cfg.model.noise_scale = 1.
    model = hydra.utils.instantiate(cfg.model).eval().requires_grad_(False)
    assert model.ft_denoising_steps == 10 and model.denoising_steps == 20
    assert model.horizon_steps == 4 and model.action_dim == 7
    assert model.min_sampling_denoising_std == .1
    return model


def set_sampler(model, name):
    rho, permuted, scale = SAMPLERS[name]
    model.noise_rho, model.noise_permuted, model.noise_scale = rho, permuted, scale
    covariance = temporal_covariance(4, rho, permuted, device=model.noise_chol.device,
                                     dtype=model.noise_chol.dtype)
    model.noise_chol.copy_(torch.linalg.cholesky(covariance))


def evaluation_config(weight, device, n_envs=20):
    args = SimpleNamespace(suite="robomimic", task="square", seed=900000,
                           override=[f"device={device}", f"env.n_envs={n_envs}",
                                     "+env.wrappers.multi_step.pass_full_observations=true"],
                           checkpoint=Path(weight["checkpoint"]), ft_denoising_steps=weight["ft_steps"],
                           mode="eval", run_dir=None)
    cfg, _ = config_for(args, "eval")
    return cfg


@torch.no_grad()
def verify_loading(manifest, device):
    """Check learned actor tensors against file and action parity against evaluator."""
    torch.manual_seed(930001)
    cond = {"state": torch.randn(4, 1, 23, device=device)}
    checks = []
    for weight in manifest["weights"]:
        model = load_policy(manifest, weight, device)
        checkpoint = torch.load(weight["checkpoint"], map_location="cpu", weights_only=True)
        if weight["ft_steps"]:
            expected = {k.split("actor_ft.", 1)[1]: v for k, v in checkpoint["model"].items() if k.startswith("actor_ft.")}
            assert len(expected) == len(model.actor_ft.state_dict())
            for name, value in model.actor_ft.state_dict().items():
                torch.testing.assert_close(value.cpu(), expected[name], rtol=0, atol=0)
        else:
            for name, value in model.actor_ft.state_dict().items():
                torch.testing.assert_close(value, model.actor.state_dict()[name], rtol=0, atol=0)
        cfg = evaluation_config(weight, device)
        evaluator = hydra.utils.instantiate(cfg.model).eval().requires_grad_(False)
        torch.manual_seed(930002)
        expected_action = evaluator(cond, deterministic=True).trajectories
        torch.manual_seed(930002)
        actual_action = model(cond, deterministic=True).trajectories
        torch.testing.assert_close(actual_action, expected_action, rtol=0, atol=0)
        digest = actor_digest(model)
        actions = {}
        for sampler in SAMPLERS:
            set_sampler(model, sampler)
            torch.manual_seed(930003)
            actions[sampler] = model(cond, deterministic=False, return_chain=False).trajectories
            torch.manual_seed(930003)
            repeated = model(cond, deterministic=False, return_chain=False).trajectories
            torch.testing.assert_close(repeated, actions[sampler], rtol=0, atol=0)
            assert actor_digest(model) == digest
        assert not torch.equal(actions["correlated"], actions["permuted"])
        checks.append({"weight": weight["label"], "actor_sha256": digest,
                       "checkpoint_sha256": sha(weight["checkpoint"]), "evaluation_parity": True,
                       "all_sampler_weights_identical": True, "paired_sampling_repeatable": True})
        del evaluator, model, checkpoint
    return checks


def make_env(manifest, device):
    cfg = evaluation_config(manifest["reference"], device)
    assert cfg.act_steps == 4 and cfg.env.max_episode_steps == 400
    os.chdir(UPSTREAM)
    from env.gym_utils import make_async
    return make_async(cfg.env_name, num_envs=20, wrappers=cfg.env.wrappers,
                      obs_dim=cfg.obs_dim, action_dim=cfg.action_dim,
                      robomimic_env_cfg_path=cfg.robomimic_env_cfg_path), cfg


def reset(venv, seeds):
    return batched_observation(venv.reset_arg(options_list=[{"seed": int(s)} for s in seeds]))


@torch.no_grad()
def build_bank(venv, manifest, device, output):
    model = hydra.utils.instantiate(evaluation_config(manifest["reference"], device).model).eval()
    obs = reset(venv, manifest["env_seeds"])
    initial = obs["state"].copy()
    torch.manual_seed(manifest["reference_sample_seed"])
    observations, actions, rewards = [initial], [], []
    for step in range(50):
        cond = {"state": torch.as_tensor(obs["state"], dtype=torch.float32, device=device)}
        action = model(cond, deterministic=True).trajectories.cpu().numpy()
        nxt, reward, terminated, truncated, _ = venv.step(action)
        assert not (terminated | truncated).any()
        obs = batched_observation(nxt)
        observations.append(obs["state"].copy()); actions.append(action); rewards.append(reward)
    bank = {"seeds": np.array(manifest["env_seeds"]), "observations": np.stack(observations, axis=1),
            "actions": np.stack(actions, axis=1), "rewards": np.stack(rewards, axis=1),
            "branch_steps": np.array(manifest["branch_steps"])}
    np.savez_compressed(output / "bank.npz", **bank)
    del model
    return bank


def replay(venv, bank, branch_step):
    chunks = branch_step // 4
    obs = reset(venv, bank["seeds"])
    np.testing.assert_allclose(obs["state"], bank["observations"][:, 0], rtol=0, atol=1e-6)
    for k in range(chunks):
        nxt, reward, terminated, truncated, _ = venv.step(bank["actions"][:, k])
        assert not (terminated | truncated).any()
        obs = batched_observation(nxt)
        np.testing.assert_allclose(obs["state"], bank["observations"][:, k+1], rtol=0, atol=1e-6)
        np.testing.assert_allclose(reward, bank["rewards"][:, k], rtol=0, atol=1e-8)
    return obs


@torch.no_grad()
def continuation(venv, model, bank, branch_step, sample_seed, device, normalization):
    obs = replay(venv, bank, branch_step)
    torch.manual_seed(sample_seed)
    obs_scale = (normalization["obs_max"]-normalization["obs_min"]+1e-6)/2
    def eef(state):
        return (state[..., :3]+1)*obs_scale[:3]+normalization["obs_min"][:3]
    rewards, actions, tracks = [], [], [eef(obs["state"][:, -1])]
    chunks = (400-branch_step)//4
    for k in range(chunks):
        cond = {"state": torch.as_tensor(obs["state"], dtype=torch.float32, device=device)}
        action = model(cond, deterministic=False, return_chain=False).trajectories.cpu().numpy()
        nxt, reward, terminated, truncated, infos = venv.step(action)
        done = terminated | truncated
        assert np.all(done == (k == chunks-1))
        nxt = batched_observation(nxt)
        final = np.stack([info["final_obs"]["state"][-1] if done[j] else nxt["state"][j, -1]
                          for j, info in enumerate(infos)])
        assert np.isfinite(action).all() and np.isfinite(final).all()
        rewards.append(reward); actions.append(action); tracks.append(eef(final))
        obs = nxt
    rewards, actions = np.stack(rewards, axis=1), np.stack(actions, axis=1)
    prior_success = (bank["rewards"][:, :branch_step//4] >= 4).any(axis=1)
    return {"seeds": bank["seeds"], "sample_seed": np.full(len(prior_success), sample_seed),
            "prefix_success": prior_success, "branch_step": np.full(len(prior_success), branch_step),
            "rewards": rewards, "actions": actions, "eef_positions": np.stack(tracks, axis=1),
            **episode_metrics(rewards, actions, 4)}


def masked_mean(values, mask):
    return float(values[mask].mean()) if mask.any() else None


def condition_summary(batches):
    result = {}
    for branch_step in [80, 200]:
        chosen = [b for b in batches if b["branch_step"][0] == branch_step]
        if not chosen:
            continue
        merged = {k: np.concatenate([b[k] for b in chosen]) for k in chosen[0] if k not in ["actions", "rewards", "eef_positions"]}
        early = ~merged["prefix_success"]
        tracks = np.stack([b["eef_positions"] for b in chosen], axis=1)
        variances = {}
        if len(chosen) >= 2:
            for offset in [40, 80, 160]:
                if offset <= 400-branch_step:
                    variances[str(offset)] = float(tracks[:, :, offset//4].var(axis=1, ddof=1).sum(axis=-1).mean())
        result[str(branch_step)] = {
            "continuations": len(early), "noise_draws": len(chosen), "reference_states": 20,
            "prefix_unsuccessful_states": int(early.sum()//len(chosen)),
            "acquisition_success_rate": masked_mean(merged["success"], early),
            "acquisition_mean_return": masked_mean(merged["episode_return"], early),
            "acquisition_capped_time": masked_mean(merged["success_time_capped_steps"], early),
            "maintenance_final_success_rate": masked_mean(merged["final_chunk_success"], ~early),
            "maintenance_last_five_success_rate": masked_mean(merged["last_five_chunks_success"], ~early),
            "all_mean_return": float(merged["episode_return"].mean()),
            "full_sequence_roughness": float(merged["full_sequence_roughness"].mean()),
            "action_outside_unit_fraction": float(merged["action_outside_unit_fraction"].mean()),
            "eef_variance_trace_m2_by_offset": variances}
    return result


def metric_summary(values):
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "p95": float(np.quantile(values, .95)), "p99": float(np.quantile(values, .99)),
            "maximum": float(np.max(values)), "count": int(values.size)}


@torch.no_grad()
def denoising_probe(manifest, bank, device, output):
    observations = np.concatenate([bank["observations"][:, t//4] for t in [80, 200]], axis=0)
    cond = {"state": torch.as_tensor(observations, dtype=torch.float32, device=device)}
    bc = load_policy(manifest, manifest["bc"], device)
    previous, stds, times = [], [], []
    for repeat in range(8):
        torch.manual_seed(950000+repeat)
        x = torch.randn(40, 4, 7, device=device)
        for t in reversed(range(20)):
            ts = torch.full((40,), t, dtype=torch.long, device=device)
            mean, logvar, _ = bc.p_mean_var(x, ts, cond)
            std = logvar.mul(.5).exp().clamp(min=.1)
            if t < 10:
                previous.append(x.detach().cpu().numpy()); stds.append(std.detach().cpu().numpy())
                times.append(t)
            x = mean + std*torch.randn_like(x)
    previous, stds = np.stack(previous), np.stack(stds)
    np.savez_compressed(output/"denoising-bank.npz", observations=observations, previous=previous,
                        std=stds, denoising_times=np.array(times), branch_steps=np.repeat([80, 200], 20))
    means = {}
    weights = [manifest["bc"], *manifest["probe_weights"]]
    for weight in weights:
        model = bc if weight["label"] == "bc" else load_policy(manifest, weight, device)
        series = []
        for prev, t in zip(previous, times):
            x = torch.as_tensor(prev, device=device)
            ts = torch.full((40,), t, dtype=torch.long, device=device)
            mu, logvar, _ = model.p_mean_var(x, ts, cond)
            np.testing.assert_allclose(logvar.mul(.5).exp().clamp(min=.1).cpu().numpy(), stds[len(series)], rtol=0, atol=0)
            series.append(mu.cpu().numpy())
        means[weight["label"]] = np.stack(series)
        if model is not bc:
            del model
    for w in manifest["probe_weights"]:
        if w["iteration"] == 0:
            np.testing.assert_allclose(means[w["label"]], means["bc"], rtol=0, atol=0)
    np.savez_compressed(output/"denoising-means.npz", **means)
    covariances = {"iid": np.eye(4), "correlated": temporal_covariance(4, .1, False).numpy().astype(float),
                   "permuted": temporal_covariance(4, .1, True).numpy().astype(float)}
    contrasts = []
    for w in manifest["probe_weights"]:
        if w["iteration"] == 0:
            continue
        for reference in ["bc", f"{w['arm']}-s{w['seed']}-i{w['iteration']-10}"]:
            delta = ((means[w["label"]]-means[reference])/stds).astype(np.float64)
            for metric, covariance in covariances.items():
                value = .5*np.einsum("ntia,ij,ntja->nt", delta, np.linalg.inv(covariance), delta)
                contrasts.append({"weight": w["label"], "reference": reference, "metric": metric,
                                  "overall": metric_summary(value),
                                  "by_branch_step": {str(t): metric_summary(value[:, j*20:(j+1)*20]) for j,t in enumerate([80,200])},
                                  "by_denoising_time": {str(t): metric_summary(value[np.array(times)==t]) for t in range(10)}})
    write_json(output/"denoising-summary.json", {"status": "passed", "contrasts": contrasts,
               "scope": "Checkpoint mean changes on common BC/iid noisy inputs under fixed metrics, not historical per-update or marginal action KL."})
    return {"observations": 40, "draws": 8, "trainable_stages": 10, "weights": len(weights),
            "zero_iteration_matches_bc": True, "contrasts": len(contrasts)}


def prepare(args, manifest, report):
    output = Path(args.output)
    report["loading"] = verify_loading(manifest, args.device)
    write_json(output/"receipt.json", report)
    venv, cfg = make_env(manifest, args.device)
    try:
        OmegaConf.save(cfg, output/"evaluation-config.yaml")
        bank = build_bank(venv, manifest, args.device, output)
        for branch_step in manifest["branch_steps"]:
            replay(venv, bank, branch_step)
        report["replay_all_prefix_observations_and_rewards"] = "passed"
        # A separate engineering draw checks terminal handling and throughput.
        weight = manifest["weights"][1]
        model = load_policy(manifest, weight, args.device)
        set_sampler(model, "permuted")
        start = time.monotonic()
        sample = continuation(venv, model, bank, 200, 960000, args.device, load_npz(manifest["normalization"]))
        elapsed = time.monotonic()-start
        np.savez_compressed(output/"smoke-continuation.npz", **sample)
        report["smoke"] = {"status": "passed", "weight": weight["label"], "seconds": elapsed,
                           "total_primitive_interactions": 8000, "projected_seconds_per_weight_excluding_setup": elapsed*48,
                           "summary": condition_summary([sample])}
        del model
    finally:
        venv.close()
    report["bank_sha256"] = sha(output/"bank.npz")
    report["denoising_probe"] = denoising_probe(manifest, bank, args.device, output)


def run_weight(args, manifest, report):
    preparation = Path(args.preparation)
    receipt = json.loads((preparation/"receipt.json").read_text())
    assert receipt["status"] == "passed"
    assert receipt["manifest_sha256"] == sha(args.manifest)
    assert receipt["source_bundle_sha256"] == report["source_bundle_sha256"]
    assert receipt["bank_sha256"] == sha(preparation/"bank.npz")
    bank = load_npz(preparation/"bank.npz")
    weight = manifest["weights"][args.weight_index]
    report["weight"] = weight
    model = load_policy(manifest, weight, args.device)
    before = actor_digest(model)
    expected = next(r for r in receipt["loading"] if r["weight"] == weight["label"])
    assert before == expected["actor_sha256"]
    report["actor_sha256"] = before
    report["bank_sha256"] = receipt["bank_sha256"]
    report["conditions"] = {}
    venv, _ = make_env(manifest, args.device)
    try:
        for sampler in SAMPLERS:
            set_sampler(model, sampler)
            folder = Path(args.output)/sampler
            folder.mkdir()
            batches = []
            for branch_step in manifest["branch_steps"]:
                for repeat in range(manifest["repeats"]):
                    start = time.monotonic()
                    data = continuation(venv, model, bank, branch_step, manifest["continuation_sample_seed"]+repeat,
                                        args.device, load_npz(manifest["normalization"]))
                    np.savez_compressed(folder/f"step-{branch_step}-repeat-{repeat}.npz", **data)
                    batches.append(data)
                    print(f"{weight['label']} {sampler}: branch={branch_step} repeat={repeat} seconds={time.monotonic()-start:.1f}", flush=True)
            assert actor_digest(model) == before
            report["conditions"][sampler] = {"status": "passed", "summary": condition_summary(batches),
                                            "actor_sha256_unchanged": True, "continuations": 320,
                                            "continuation_interactions": 83200, "prefix_replay_interactions": 44800}
            write_json(folder/"summary.json", report["conditions"][sampler])
            write_json(Path(args.output)/"receipt.json", report)
            del batches
    finally:
        venv.close()
    report["continuations"] = 960
    report["total_primitive_interactions_including_replay"] = 384000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run"])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preparation", type=Path)
    parser.add_argument("--weight-index", type=int)
    parser.add_argument("--device", default=os.getenv("DPPO_DEVICE", "cuda:0"))
    args = parser.parse_args()
    if args.mode == "run" and (args.preparation is None or args.weight_index is None or not 0 <= args.weight_index < 13):
        parser.error("run requires --preparation and --weight-index 0..12")
    args.manifest, args.output = args.manifest.resolve(), args.output.resolve()
    args.preparation = args.preparation.resolve() if args.preparation else None
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    manifest = json.loads(args.manifest.read_text())
    report = {"status": "running", "mode": args.mode, "started_utc": utc(),
              "job_id": os.getenv("SLURM_JOB_ID"), "array_task_id": os.getenv("SLURM_ARRAY_TASK_ID"),
              "manifest_sha256": sha(args.manifest), "device": args.device,
              "source_bundle_sha256": sha(os.environ["DPPO_SOURCE_BUNDLE"])}
    try:
        verify_inputs(manifest)
        if args.mode == "prepare":
            prepare(args, manifest, report)
        else:
            run_weight(args, manifest, report)
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["finished_utc"] = utc()
        write_json(args.output/"receipt.json", report)


if __name__ == "__main__":
    main()
