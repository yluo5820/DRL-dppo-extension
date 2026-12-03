#!/usr/bin/env python3
"""Exercise official DPPO sampling and one PPO update on synthetic CPU inputs.

This checks model plumbing only; it does not run a simulator or measure return.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external" / "dppo"
sys.path.insert(0, str(UPSTREAM))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="cfg/robomimic/finetune/can/ft_ppo_diffusion_mlp.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Optional downloaded BC checkpoint; no auto-download")
    args = parser.parse_args()

    import torch
    import hydra
    from omegaconf import OmegaConf

    torch.manual_seed(42)
    torch.set_num_threads(2)
    os.environ.setdefault("DPPO_DATA_DIR", str(ROOT / "data"))
    os.environ.setdefault("DPPO_LOG_DIR", str(ROOT / "log"))
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(UPSTREAM / args.config)
    cfg.device = "cpu"
    cfg.wandb = None
    cfg.model.network_path = str(args.checkpoint.resolve()) if args.checkpoint else None
    model = hydra.utils.instantiate(cfg.model)
    loaded_keys = 0
    if args.checkpoint:
        weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        assert "ema" in weights, "This check expects a BC checkpoint with EMA weights"
        state = model.state_dict()
        for key, value in weights["ema"].items():
            if key.startswith("network."):
                assert key in state and torch.equal(state[key], value), key
                loaded_keys += 1
        assert loaded_keys > 0, "No pretrained network parameters matched"
    batch = 8
    obs = {"state": torch.randn(batch, cfg.cond_steps, cfg.obs_dim)}
    sample = model(obs, deterministic=False, return_chain=True)
    expected = (batch, cfg.ft_denoising_steps + 1, cfg.horizon_steps, cfg.action_dim)
    assert tuple(sample.chains.shape) == expected
    assert torch.isfinite(sample.chains).all()
    inds = torch.arange(batch) % cfg.ft_denoising_steps
    rows = torch.arange(batch)
    prev, nxt = sample.chains[rows, inds], sample.chains[rows, inds + 1]
    with torch.no_grad():
        oldlogprobs = model.get_logprobs_subsample(obs, prev, nxt, inds)
        oldvalues = model.critic(obs).view(-1)
    advantages = torch.linspace(-1.0, 1.0, batch)
    losses = model.loss(
        obs, prev, nxt, inds, oldvalues + advantages,
        oldvalues, advantages.clone(), oldlogprobs, reward_horizon=cfg.act_steps,
    )
    policy_loss, _, value_loss, _, approximate_kl, ratio, _, _ = losses
    assert abs(ratio - 1.0) < 1e-6, ratio
    assert abs(approximate_kl) < 1e-6, approximate_kl
    total_loss = policy_loss + 0.5 * value_loss
    assert torch.isfinite(total_loss)
    actor_params = list(model.actor_ft.parameters())
    before = [p.detach().clone() for p in actor_params]
    optimizer = torch.optim.Adam(actor_params + list(model.critic.parameters()), lr=1e-4)
    optimizer.zero_grad()
    total_loss.backward()
    assert all(p.grad is None for p in model.actor.parameters())
    gradients = [p.grad for p in actor_params if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    optimizer.step()
    changed = any(not torch.equal(a, b) for a, b in zip(before, actor_params))
    assert changed, "PPO update did not change the fine-tuned actor"
    result = {
        "status": "passed", "scope": "synthetic CPU model check; no simulator",
        "upstream_sha": subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip(),
        "config": args.config, "python": sys.version.split()[0], "torch": torch.__version__,
        "device": "cpu", "chain_shape": list(sample.chains.shape),
        "initial_ratio": ratio, "initial_approximate_kl": approximate_kl,
        "finite_actor_gradients": True, "frozen_actor_unchanged": True,
        "fine_tuned_actor_updated": changed,
        "initialization": "released BC checkpoint" if args.checkpoint else "random weights",
        "verified_pretrained_parameter_tensors": loaded_keys,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
    }
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
