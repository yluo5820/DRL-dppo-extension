"""CPU reference checks for stage indexing, AR(1) density, PPO, KL and reload."""
import argparse
import math
import os
from pathlib import Path
import sys
import tempfile

import hydra
from omegaconf import OmegaConf
import torch
from torch.distributions import MultivariateNormal, kl_divergence

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "external/dppo")]


def reference(mean, std, rho):
    batch, horizon, dim = mean.shape
    positions = torch.arange(horizon)
    distances = (positions[:, None] - positions).abs()
    temporal = rho[:, None, None] ** distances
    covariance = torch.einsum("bij,df->bidjf", temporal, torch.eye(dim, dtype=mean.dtype))
    covariance = covariance.reshape(batch, horizon * dim, horizon * dim)
    return MultivariateNormal(mean.flatten(1), covariance_matrix=std.reshape(-1, 1, 1).square() * covariance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("can", "square"), default="can")
    task = parser.parse_args().task
    torch.set_num_threads(1)
    torch.manual_seed(42)
    os.environ.setdefault("DPPO_LOG_DIR", str(ROOT / "log"))
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(ROOT / f"external/dppo/cfg/robomimic/finetune/{task}/ft_ppo_diffusion_mlp.yaml")
    cfg.device = "cpu"
    cfg.model._target_ = "experiments.correlated_ppo.CorrelatedPPODiffusion"
    iid = hydra.utils.instantiate(cfg.model)
    cfg.model._target_ = "experiments.learned_rho.LearnedRhoDiffusion"
    for mode in ("matched-iid", "fixed-late", "learned-shared"):
        control = hydra.utils.instantiate(cfg.model, rho_mode=mode)
        target = 0.1 if mode == "fixed-late" else 0.0
        torch.testing.assert_close(control.rho, torch.full_like(control.rho, target))
        assert control.raw_rho.numel() == 1
        assert control.raw_rho.requires_grad == (mode == "learned-shared")
        white = torch.randn(3, cfg.horizon_steps, cfg.action_dim)
        torch.testing.assert_close(control._sample_noise(white, control.ft_denoising_steps, False), white)
        if mode == "learned-shared":
            control.rho.sum().backward()
            torch.testing.assert_close(control.raw_rho.grad, torch.tensor([0.95 * cfg.ft_denoising_steps]))
        else:
            assert "raw_rho" not in dict(control.named_parameters())
    model = hydra.utils.instantiate(cfg.model)
    k = model.ft_denoising_steps
    cond = {"state": torch.randn(k, 1, cfg.obs_dim)}
    torch.manual_seed(71)
    starting_chain = iid(cond).chains
    torch.manual_seed(71)
    torch.testing.assert_close(model(cond).chains, starting_chain, atol=0, rtol=0)
    with torch.no_grad():
        model.raw_rho.copy_(torch.linspace(-0.7, 0.8, k))

    # Replay the whole sampler with independent dense Cholesky transforms.
    torch.manual_seed(72)
    sample = model(cond)
    torch.manual_seed(72)
    x = torch.randn(k, cfg.horizon_steps, cfg.action_dim)
    expected_chain = []
    with torch.no_grad():
        for t in reversed(range(model.denoising_steps)):
            times = torch.full((k,), t)
            mean, logvar, _ = model.p_mean_var(x, times, cond)
            std = (logvar * 0.5).exp().clamp(min=model.min_sampling_denoising_std)
            white = torch.randn_like(x)
            if t < k:
                factor = reference(torch.zeros_like(x), torch.ones_like(std), model.rho[t].expand(k)).scale_tril
                white = (factor @ white.flatten(1).unsqueeze(-1)).reshape_as(x)
            x = mean + std * white
            if t <= k:
                expected_chain.append(x)
        torch.testing.assert_close(sample.chains, torch.stack(expected_chain, dim=1), atol=7e-5, rtol=3e-5)
        old = model.get_logprobs(cond, sample.chains).reshape_as(sample.chains[:, 1:]).clone()

    idx = torch.arange(k)
    times = k - 1 - idx
    prev, nxt = sample.chains[idx, idx], sample.chains[idx, idx + 1]
    mean, std, _ = model._transition(cond, prev, idx)
    old_dist = reference(mean.detach().double(), std.double(), model.rho[times].detach().double())
    dense = reference(mean.double(), std.double(), model.rho[times].double())
    terms = model.get_logprobs_subsample(cond, prev, nxt, idx)
    logp = terms.sum((-1, -2))
    expected = dense.log_prob(nxt.double().flatten(1))
    torch.testing.assert_close(logp.double(), expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(terms, old[idx, idx], atol=2e-5, rtol=2e-5)
    actual_grads = torch.autograd.grad(model._density_terms(nxt, mean, std, idx).sum(), (mean, model.raw_rho))
    ref_grads = torch.autograd.grad(expected.sum(), (mean, model.raw_rho))
    for actual, ref in zip(actual_grads, ref_grads):
        torch.testing.assert_close(actual, ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(-model._entropy_loss(None, std, idx).double(), dense.entropy().mean(), atol=2e-5, rtol=2e-5)
    returns, values, adv = torch.randn(3, k)
    loss_args = (cond, prev, nxt, idx, returns, values, adv, old[idx, idx])
    assert math.isclose(model.loss(*loss_args)[5], 1, abs_tol=1e-6)
    with torch.no_grad():
        model.raw_rho.add_(0.04)
        new_dist = reference(mean.double(), std.double(), model.rho[times].double())
        kl = model.conditional_kl(cond, prev, idx)
        torch.testing.assert_close(kl, kl_divergence(old_dist, new_dist), atol=1e-9, rtol=1e-7)
        assert (kl > 0).all()
        delta = new_dist.log_prob(nxt.double().flatten(1)) - old_dist.log_prob(nxt.double().flatten(1))
        expected_ratio = (delta / (cfg.horizon_steps * cfg.action_dim)).exp().mean().item()
        assert math.isclose(model.loss(*loss_args)[5], expected_ratio, abs_tol=2e-6)
    actor_loss = model.loss(*loss_args)[0]
    actor_loss.backward()
    assert torch.isfinite(model.raw_rho.grad).all() and model.raw_rho.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.actor_ft.parameters())

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "stage-rho.pt"
        torch.save({"model": model.state_dict()}, path)
        restored = hydra.utils.instantiate(cfg.model, network_path=str(path))
        torch.testing.assert_close(restored.raw_rho, model.raw_rho, atol=0, rtol=0)
        for deterministic in (False, True):
            torch.manual_seed(84)
            actions = restored(cond, deterministic=deterministic).trajectories
            torch.manual_seed(84)
            # Same denoiser weights as iid throughout this model-only check.
            target = iid if deterministic else model
            torch.testing.assert_close(actions, target(cond, deterministic=deterministic).trajectories, atol=0, rtol=0)
    print(f"Passed {task} CPU checks for {k} learned correlations and the normalized PPO ratio.")


if __name__ == "__main__":
    main()
