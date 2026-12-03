#!/usr/bin/env python3
"""Check covariance, exact density, permutation controls, and upstream sampler parity."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "external/dppo")]

import torch
import hydra
from omegaconf import OmegaConf
from experiments.noise import temporal_covariance, gaussian_joint_log_prob, sample_frozen


def main():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    covariance = temporal_covariance(4, 0.5, dtype=torch.float64)
    permuted = temporal_covariance(4, 0.5, True, dtype=torch.float64)
    assert torch.allclose(torch.linalg.eigvalsh(covariance), torch.linalg.eigvalsh(permuted))
    assert not torch.equal(covariance, permuted)
    white = torch.randn(60000, 4, dtype=torch.float64)
    colored = white @ torch.linalg.cholesky(covariance).T
    empirical_error = (torch.cov(colored.T) - covariance).abs().max().item()
    assert empirical_error < 0.02, empirical_error
    mean = torch.randn(8, 4, 3, dtype=torch.float64, requires_grad=True)
    value = torch.randn_like(mean)
    std = torch.linspace(0.2, 0.6, 8, dtype=torch.float64)
    actual = gaussian_joint_log_prob(value, mean, std, covariance)
    joint = torch.kron(covariance, torch.eye(3, dtype=torch.float64))
    expected = torch.distributions.MultivariateNormal(mean.flatten(1), covariance_matrix=std[:, None, None] ** 2 * joint).log_prob(value.flatten(1))
    assert torch.allclose(actual, expected, atol=1e-9)
    actual.sum().backward()
    assert torch.isfinite(mean.grad).all()
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(ROOT / "external/dppo/cfg/robomimic/finetune/can/ft_ppo_diffusion_mlp.yaml")
    cfg.device = "cpu"
    cfg.model.network_path = None
    model = hydra.utils.instantiate(cfg.model).eval()
    cond = {"state": torch.randn(8, 1, 23)}
    torch.manual_seed(101)
    reference = model(cond, deterministic=False, return_chain=True, use_base_policy=True)
    torch.manual_seed(101)
    candidate = sample_frozen(model, cond, "upstream", return_chain=True)
    parity_error = (reference.trajectories - candidate.actions).abs().max().item()
    assert parity_error == 0, parity_error
    a = sample_frozen(model, cond, "iid", generator=torch.Generator().manual_seed(20), return_chain=True)
    b = sample_frozen(model, cond, "correlated", rho=0, generator=torch.Generator().manual_seed(20), return_chain=True)
    assert torch.equal(a.chain, b.chain)
    for variant in ("correlated", "permuted"):
        result = sample_frozen(model, cond, variant, rho=0.8)
        assert torch.isfinite(result.actions).all()
    gen = torch.Generator().manual_seed(20)
    latent = torch.randn(8, 4, 7, generator=gen)
    draws = torch.stack([torch.randn(8, 4, 7, generator=gen) for _ in range(20)])
    explicit = sample_frozen(model, cond, "iid", initial_noise=latent, step_noises=draws)
    assert torch.equal(explicit.actions, a.actions), "Explicit white draws changed sampling"
    replaced = draws.clone()
    replaced[-1] = torch.randn(8, 4, 7, generator=gen)
    changed = sample_frozen(model, cond, "iid", initial_noise=latent, step_noises=replaced)
    expected_delta = model.get_min_sampling_denoising_std() * (replaced[-1]-draws[-1])
    assert torch.allclose(changed.actions-explicit.actions, expected_delta, atol=2e-7)
    late = sample_frozen(model, cond, "late_correlated", rho=.5, initial_noise=latent, step_noises=draws, return_chain=True)
    independent = sample_frozen(model, cond, "iid", initial_noise=latent, step_noises=draws, return_chain=True)
    first_changed = model.denoising_steps-model.ft_denoising_steps+1
    assert torch.equal(late.chain[:, :first_changed], independent.chain[:, :first_changed])
    assert not torch.equal(late.chain[:, first_changed], independent.chain[:, first_changed])
    output = {"status":"passed", "empirical_covariance_max_error":empirical_error,
              "log_density_matches_multivariate_normal":True, "finite_density_gradient":True,
              "permutation_preserves_spectrum":True, "upstream_sampler_max_error":parity_error,
              "rho_zero_matches_iid":True, "explicit_white_draw_parity":True,
              "final_stage_intervention_matches_known_delta":True,
              "late_covariance_preserves_frozen_early_stages":True,
              "scope":"CPU mathematical/sampler checks, no simulator"}
    path = ROOT / "checks/results/noise-checks.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
