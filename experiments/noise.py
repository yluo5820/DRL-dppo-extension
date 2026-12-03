"""Frozen DDPM samplers and covariance-aware densities.

These samplers are for diagnostics. They do not silently replace DPPO's PPO loss.
Correlation is along action time inside one chunk; initial latent and subsequent
white draws remain independent across decisions and denoising stages.
"""
from dataclasses import dataclass
import math

import torch


def temporal_covariance(horizon, rho=0.0, permuted=False, *, device="cpu", dtype=torch.float32):
    if horizon < 1 or not 0 <= rho < 1:
        raise ValueError("Require horizon >= 1 and 0 <= rho < 1")
    positions = torch.arange(horizon, device=device)
    covariance = rho ** (positions[:, None] - positions[None, :]).abs().to(dtype)
    if permuted:
        if horizon != 4:
            raise ValueError("The preregistered permutation [0,2,1,3] requires horizon=4")
        permutation = torch.tensor([0, 2, 1, 3], device=device)
        covariance = covariance[permutation][:, permutation]
    return covariance


def gaussian_joint_log_prob(value, mean, std, covariance):
    """Log density of N(mean, std² (C_time ⊗ I_action)); scalar std per batch.

No noise truncation, probability clipping, or coordinate averaging. This is a
density utility for validation/future controlled variants, not the upstream loss.
"""
    if value.ndim != 3 or value.shape != mean.shape:
        raise ValueError("Expected equal (batch, horizon, action_dim) tensors")
    batch, horizon, action_dim = value.shape
    scale = torch.as_tensor(std, dtype=value.dtype, device=value.device)
    if scale.numel() not in (1, batch):
        raise ValueError("std must be scalar or one scalar per batch element")
    scale = scale.reshape(-1, 1, 1)
    if torch.any(scale <= 0):
        raise ValueError("std must be positive")
    chol = torch.linalg.cholesky(covariance)
    white = torch.linalg.solve_triangular(chol, (value - mean) / scale, upper=False)
    logdet = 2 * torch.diagonal(chol).log().sum()
    normalizer = horizon * action_dim * math.log(2 * math.pi)
    normalizer = normalizer + action_dim * logdet + 2 * horizon * action_dim * scale.flatten().log()
    return -0.5 * (white.square().sum(dim=(-2, -1)) + normalizer)


@dataclass
class FrozenSample:
    actions: torch.Tensor
    chain: torch.Tensor | None


@torch.no_grad()
def sample_frozen(policy, cond, variant="iid", rho=0.0, generator=None, return_chain=False,
                  initial_noise=None, step_noises=None, noise_scale=1.0):
    if policy.use_ddim:
        raise ValueError("Initial study is restricted to the released DDPM configuration")
    if variant not in ("upstream", "iid", "correlated", "permuted", "late_correlated", "late_permuted"):
        raise ValueError(variant)
    if variant in ("upstream", "iid") and rho != 0:
        raise ValueError("Independent-noise controls require rho=0")
    if not math.isfinite(noise_scale) or noise_scale <= 0:
        raise ValueError("noise_scale must be finite and positive")
    if variant == "upstream" and noise_scale != 1:
        raise ValueError("The upstream reference must retain its original scale")
    device = policy.betas.device
    batch = len(cond["state"])
    shape = (batch, policy.horizon_steps, policy.action_dim)
    x = torch.randn(shape, device=device, generator=generator) if initial_noise is None else initial_noise.clone()
    if tuple(x.shape) != shape or x.device != device:
        raise ValueError("initial_noise must match policy batch/shape/device")
    if step_noises is not None and tuple(step_noises.shape) != (policy.denoising_steps, *shape):
        raise ValueError("step_noises must be (reverse-stage, batch, horizon, action)")
    covariance = temporal_covariance(policy.horizon_steps, rho, variant.endswith("permuted"), device=device, dtype=x.dtype)
    chol = torch.linalg.cholesky(covariance)
    chain = [x.clone()] if return_chain else None
    floor = policy.get_min_sampling_denoising_std()
    for stage, t in enumerate(reversed(range(policy.denoising_steps))):
        time = torch.full((batch,), t, dtype=torch.long, device=device)
        mean, logvar, _ = policy.p_mean_var(x, time, cond, use_base_policy=True, deterministic=False)
        std = torch.exp(0.5 * logvar).clamp(min=floor)
        white = torch.randn(shape, device=device, generator=generator) if step_noises is None else step_noises[stage]
        if variant == "upstream":
            noise = white.clamp(-policy.randn_clip_value, policy.randn_clip_value)
        elif variant.startswith("late_") and t >= policy.ft_denoising_steps:
            noise = white
        else:
            noise = torch.einsum("ij,bjd->bid", chol, white)
        x = mean + std * noise_scale * noise
        if policy.final_action_clip_value is not None and t == 0:
            x = x.clamp(-policy.final_action_clip_value, policy.final_action_clip_value)
        if return_chain:
            chain.append(x.clone())
    return FrozenSample(x, torch.stack(chain, dim=1) if return_chain else None)
