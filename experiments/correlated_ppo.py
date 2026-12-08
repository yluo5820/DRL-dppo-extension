"""Fixed temporal covariance for a controlled Can DPPO experiment.

Unbounded Gaussian innovations; no log-density clamps. Cholesky innovation
terms sum to the exact joint transition density. The PPO surrogate retains
DPPO's division of the joint log ratio by H*A. It is therefore a tempered
surrogate, NOT the ordinary joint-likelihood PPO ratio. All pilot arms share it.
Evaluation uses the original low-noise DPPO sampler for every arm.
"""
import json
import math
from pathlib import Path

import torch

from experiments.noise import temporal_covariance
from model.diffusion.diffusion import Sample
from model.diffusion.diffusion_ppo import PPODiffusion
from model.diffusion.sampling import extract


class CorrelatedPPODiffusion(PPODiffusion):
    def __init__(self, noise_rho=0., noise_permuted=False, noise_scale=1.,
                 diagnostics_path=None, **kwargs):
        super().__init__(**kwargs)
        if self.use_ddim or self.learn_eta or self.final_action_clip_value is not None:
            raise ValueError("This experiment requires DDPM, fixed variance, and unclipped final actions")
        if self.ft_denoising_steps < 1 or self.ft_denoising_steps_d:
            raise ValueError("A fixed, positive fine-tuning horizon is required")
        if not isinstance(self.min_sampling_denoising_std, float):
            raise ValueError("Annealed sampling variance is outside this experiment")
        if self.min_sampling_denoising_std != self.min_logprob_denoising_std:
            raise ValueError("Sampling and scoring standard deviations must match")
        if not math.isfinite(noise_scale) or noise_scale <= 0:
            raise ValueError("noise_scale must be finite and positive")
        self.noise_rho, self.noise_permuted, self.noise_scale = noise_rho, noise_permuted, noise_scale
        covariance = temporal_covariance(self.horizon_steps, noise_rho, noise_permuted, device=self.device)
        # Config is authoritative; preserve compatibility with upstream checkpoint evaluation.
        self.register_buffer("noise_chol", torch.linalg.cholesky(covariance), persistent=False)
        self.diagnostics_path = Path(diagnostics_path) if diagnostics_path else None
        self._old_actor_state = None
        self._iteration = 0
        self._reset_metrics()

    def _reset_metrics(self):
        self._loss_calls = 0
        self._metric_rows = []
        self._kl_bank = []
        self._kl_sum = torch.zeros(self.ft_denoising_steps, device=self.device, dtype=torch.float64)
        self._kl_count = torch.zeros_like(self._kl_sum)

    @torch.no_grad()
    def forward(self, cond, deterministic=False, return_chain=True, use_base_policy=False):
        if deterministic:
            # A common evaluation sampler isolates learned policy quality.
            return super().forward(cond, deterministic=True, return_chain=return_chain,
                                   use_base_policy=use_base_policy)
        batch = len(cond["state"])
        x = torch.randn(batch, self.horizon_steps, self.action_dim, device=self.device)
        chain = [x] if return_chain and self.ft_denoising_steps == self.denoising_steps else []
        for t in reversed(range(self.denoising_steps)):
            times = torch.full((batch,), t, dtype=torch.long, device=self.device)
            mean, logvar, _ = self.p_mean_var(x, times, cond, use_base_policy=use_base_policy)
            std = logvar.mul(.5).exp().clamp(min=self.min_sampling_denoising_std) * self.noise_scale
            white = torch.randn_like(x)
            x = mean + std * self._sample_noise(white, t, use_base_policy)
            if return_chain and t <= self.ft_denoising_steps:
                chain.append(x)
        return Sample(x, torch.stack(chain, dim=1) if return_chain else None)

    def _transition(self, cond, previous, indices, use_base_policy=False):
        times = self.ft_denoising_steps - 1 - indices
        mean, logvar, eta = self.p_mean_var(previous, times, cond, use_base_policy=use_base_policy)
        std = logvar.mul(.5).exp().clamp(min=self.min_sampling_denoising_std) * self.noise_scale
        return mean, std, eta

    def _sample_noise(self, white, t, use_base_policy):
        return torch.einsum("ij,bjd->bid", self.noise_chol, white)

    def _density_terms(self, value, mean, std, indices=None, use_base_policy=False):
        white = torch.linalg.solve_triangular(self.noise_chol, (value-mean)/std, upper=False)
        # Conditional innovation factors, not marginal coordinate densities.
        return -.5 * (white.square() + math.log(2*math.pi)) - std.log() - self.noise_chol.diag().log()[None, :, None]

    def get_logprobs(self, cond, chains, get_ent=False, use_base_policy=False):
        if not use_base_policy and self._old_actor_state is None:
            self._old_actor_state = {k: v.detach().clone() for k, v in self.actor_ft.state_dict().items()}
        batch, steps = chains.shape[0], self.ft_denoising_steps
        if chains.shape[1] != steps + 1:
            raise ValueError("Training chains must contain exactly the fine-tuning transitions")
        repeated = {k: v.repeat_interleave(steps, dim=0) for k, v in cond.items()}
        indices = torch.arange(steps, device=chains.device).repeat(batch)
        if not use_base_policy:
            # Deterministic spread across each rollout split; no extra RNG draws.
            selected = torch.linspace(0, batch*steps-1, min(128,batch*steps), device=chains.device).long()
            self._kl_bank.append(({k:v[selected].detach().clone() for k,v in repeated.items()},
                                  chains[:,:-1].flatten(0,1)[selected].detach().clone(),
                                  indices[selected].detach().clone()))
        return self.get_logprobs_subsample(repeated, chains[:, :-1].flatten(0, 1),
                                          chains[:, 1:].flatten(0, 1), indices, get_ent, use_base_policy)

    def get_logprobs_subsample(self, cond, chains_prev, chains_next, denoising_inds,
                              get_ent=False, use_base_policy=False):
        mean, std, eta = self._transition(cond, chains_prev, denoising_inds, use_base_policy)
        terms = self._density_terms(chains_next, mean, std, denoising_inds, use_base_policy)
        return (terms, eta) if get_ent else terms

    @torch.no_grad()
    def conditional_kl(self, cond, previous, indices, current_mean=None, std=None):
        """Exact KL(old || current) at sampled old-chain states."""
        if self._old_actor_state is None:
            raise RuntimeError("Score rollout log probabilities before computing update KL")
        times = self.ft_denoising_steps - 1 - indices
        prediction = torch.func.functional_call(self.actor_ft, self._old_actor_state,
                                                (previous, times), {"cond": cond})
        reconstructed = (extract(self.sqrt_recip_alphas_cumprod, times, previous.shape)*previous
                         - extract(self.sqrt_recipm1_alphas_cumprod, times, previous.shape)*prediction
                         if self.predict_epsilon else prediction)
        if self.denoised_clip_value is not None:
            reconstructed = reconstructed.clamp(-self.denoised_clip_value, self.denoised_clip_value)
        old_mean = (extract(self.ddpm_mu_coef1, times, previous.shape)*reconstructed
                    + extract(self.ddpm_mu_coef2, times, previous.shape)*previous)
        if current_mean is None:
            current_mean, std, _ = self._transition(cond, previous, indices)
        return self._transition_kl((current_mean-old_mean)/std, indices)

    def _transition_kl(self, standardized_delta, indices):
        delta = torch.linalg.solve_triangular(self.noise_chol, standardized_delta, upper=False)
        return .5 * delta.square().sum(dim=(-1, -2))

    def _entropy_loss(self, eta, std, indices):
        return -eta.mean()

    def loss(self, obs, chains_prev, chains_next, denoising_inds, returns, oldvalues,
             advantages, oldlogprobs, use_bc_loss=False, reward_horizon=4):
        if use_bc_loss or reward_horizon != self.horizon_steps:
            raise ValueError("Pilot uses no BC regularizer and executes the entire action chunk")
        mean, std, eta = self._transition(obs, chains_prev, denoising_inds)
        newlogprobs = self._density_terms(chains_next, mean, std, denoising_inds)
        joint_logratio = (newlogprobs-oldlogprobs).sum(dim=(-1, -2))
        logratio = joint_logratio / (self.horizon_steps*self.action_dim)
        ratio = logratio.exp()
        if not torch.isfinite(ratio).all():
            raise FloatingPointError("Nonfinite PPO ratio")
        if self.norm_adv:
            advantages = (advantages-advantages.mean()) / (advantages.std()+1e-8)
        advantages = advantages.clamp(torch.quantile(advantages, self.clip_advantage_lower_quantile),
                                      torch.quantile(advantages, self.clip_advantage_upper_quantile))
        advantages = advantages * self.gamma_denoising ** (self.ft_denoising_steps-denoising_inds-1)
        fraction = denoising_inds.float() / max(self.ft_denoising_steps-1, 1)
        clip = self.clip_ploss_coef_base + (self.clip_ploss_coef-self.clip_ploss_coef_base) * (
            (self.clip_ploss_coef_rate*fraction).exp()-1) / math.expm1(self.clip_ploss_coef_rate)
        pg_loss = torch.maximum(-advantages*ratio, -advantages*ratio.clamp(1-clip, 1+clip)).mean()
        values = self.critic(obs).view(-1)
        errors = (values-returns).square()
        if self.clip_vloss_coef is not None:
            clipped = oldvalues + (values-oldvalues).clamp(-self.clip_vloss_coef, self.clip_vloss_coef)
            errors = torch.maximum(errors, (clipped-returns).square())
        v_loss = .5*errors.mean()
        with torch.no_grad():
            approx_kl = ((ratio-1)-logratio).mean()
            clipfrac = ((ratio-1).abs() > clip).float().mean()
            self._metric_rows.append(torch.stack([approx_kl, clipfrac, joint_logratio.square().mean()]).detach())
            # Deterministic subsampling adds no random draws to training.
            if self._old_actor_state is not None and self._loss_calls % 10 == 0:
                kl = self.conditional_kl(obs, chains_prev, denoising_inds, mean, std)
                self._kl_sum.scatter_add_(0, denoising_inds, kl.double())
                self._kl_count.scatter_add_(0, denoising_inds, torch.ones_like(kl, dtype=torch.float64))
            self._loss_calls += 1
        return pg_loss, self._entropy_loss(eta, std, denoising_inds), v_loss, clipfrac.item(), approx_kl.item(), ratio.mean().item(), 0, eta.mean().item()

    def _noise_metrics(self):
        return {"noise_rho": self.noise_rho, "noise_scale": self.noise_scale,
                "noise_permuted": self.noise_permuted}

    def step(self):
        if self.diagnostics_path:
            with torch.no_grad():
                drift = sum((a-b).square().sum() for a,b in zip(self.actor_ft.parameters(), self.actor.parameters())).sqrt()
                grad = sum(p.grad.square().sum() for p in self.actor_ft.parameters() if p.grad is not None)
                row = {"iteration": self._iteration, "loss_calls": self._loss_calls,
                       "actor_parameter_l2_from_bc": float(drift),
                       "last_minibatch_actor_gradient_l2": float(grad.sqrt()) if torch.is_tensor(grad) else None,
                       **self._noise_metrics()}
                if self._kl_bank:
                    endpoint = torch.cat([self.conditional_kl(cond,previous,indices) for cond,previous,indices in self._kl_bank])
                    row["end_update_conditional_kl"] = {
                        "samples":len(endpoint), "mean":float(endpoint.mean()),
                        "median":float(endpoint.median()), "p95":float(torch.quantile(endpoint,.95)),
                        "p99":float(torch.quantile(endpoint,.99)), "max":float(endpoint.max()),
                        "bank":"Deterministically spaced transitions from each current rollout split; held fixed across this update only."}
                if self._metric_rows:
                    values = torch.stack(self._metric_rows).mean(dim=0).cpu().tolist()
                    row.update(zip(["tempered_approx_kl", "clip_fraction", "joint_logratio_mean_square"], values))
                    row["exact_conditional_kl_by_reverse_train_stage"] = [
                        float(s/n) if n else None for s,n in zip(self._kl_sum, self._kl_count)]
                    row["exact_kl_sample_counts"] = self._kl_count.cpu().tolist()
                self.diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
                with self.diagnostics_path.open("a") as output:
                    output.write(json.dumps(row, allow_nan=False)+"\n")
        self._old_actor_state = None
        self._reset_metrics()
        self._iteration += 1
        super().step()
