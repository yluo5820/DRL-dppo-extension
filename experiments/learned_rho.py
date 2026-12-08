"""Learn a stationary AR(1) correlation for each fine-tuned DDPM transition."""
import math

import torch

from agent.finetune.train_ppo_diffusion_agent import TrainPPODiffusionAgent
from experiments.correlated_ppo import CorrelatedPPODiffusion


class LearnedRhoDiffusion(CorrelatedPPODiffusion):
    def __init__(self, network_path=None, rho_mode="learned-per-step", **kwargs):
        super().__init__(network_path=None, **kwargs)
        if self.noise_rho != 0 or self.noise_permuted or self.noise_scale != 1:
            raise ValueError("Learned rho requires a unit-scale iid starting policy")
        self.rho_mode = rho_mode
        if rho_mode in ("learned-per-step", "learned-shared"):
            size = self.ft_denoising_steps if rho_mode == "learned-per-step" else 1
            self.raw_rho = torch.nn.Parameter(torch.zeros(size, device=self.device))
        elif rho_mode in ("fixed-late", "matched-iid"):
            rho = 0.1 if rho_mode == "fixed-late" else 0.
            self.register_buffer("raw_rho", torch.tensor([math.atanh(rho / 0.95)], device=self.device))
        else:
            raise ValueError(f"Unknown correlation mode: {rho_mode}")
        self._old_rho = None
        self.wandb_run = None
        # Load after registering rho. A top-level key also lets the released
        # evaluation loader extract the original actor and actor_ft weights.
        if network_path is not None:
            checkpoint = torch.load(network_path, map_location=self.device, weights_only=True)
            if "ema" in checkpoint:
                self.load_state_dict(checkpoint["ema"], strict=False)
                self.actor_ft.load_state_dict(self.actor.state_dict())
            else:
                state = checkpoint["model"]
                self.load_state_dict({"raw_rho": self.raw_rho.detach(), **state})

    @property
    def rho(self):
        # Indexed by physical DDPM timestep t; t=0 is the last transition.
        return (0.95 * self.raw_rho.tanh()).expand(self.ft_denoising_steps)

    def _sample_noise(self, white, t, use_base_policy):
        if use_base_policy or t >= self.ft_denoising_steps:
            return white
        rho = self.rho[t]
        scale = (1 - rho.square()).sqrt()
        steps = [white[:, 0]]
        for innovation in white[:, 1:].unbind(dim=1):
            steps.append(rho * steps[-1] + scale * innovation)
        return torch.stack(steps, dim=1)

    def _density_terms(self, value, mean, std, indices, use_base_policy=False):
        residual = (value - mean) / std
        if use_base_policy:
            return -0.5 * (residual.square() + math.log(2 * math.pi)) - std.log()
        t = self.ft_denoising_steps - 1 - indices
        rho = self.rho[t, None, None]
        variance = 1 - rho.square()
        innovation = residual[:, 1:] - rho * residual[:, :-1]
        quadratic = torch.cat((residual[:, :1].square(),
                               innovation.square() / variance + variance.log()), dim=1)
        return -0.5 * (quadratic + math.log(2 * math.pi)) - std.log()

    def get_logprobs(self, cond, chains, get_ent=False, use_base_policy=False):
        if not use_base_policy and self._old_actor_state is None:
            self._old_rho = self.rho.detach().clone()
        return super().get_logprobs(cond, chains, get_ent, use_base_policy)

    def _transition_kl(self, standardized_delta, indices):
        t = self.ft_denoising_steps - 1 - indices
        old = self._old_rho[t].double()
        new = self.rho[t].double()
        variance = 1 - new.square()
        delta = standardized_delta.double()
        innovation = delta[:, 1:] - new[:, None, None] * delta[:, :-1]
        mean_term = delta[:, 0].square().sum(-1) + innovation.square().sum((1, 2)) / variance
        # Expected conditional-normal KL for each of the (H-1)*D AR links.
        log_v_ratio = torch.log1p(-old.square()) - torch.log1p(-new.square())
        covariance_term = log_v_ratio.expm1() - log_v_ratio + (old - new).square() / variance
        return 0.5 * (mean_term + (self.horizon_steps - 1) * self.action_dim * covariance_term)

    def _entropy_loss(self, eta, std, indices):
        t = self.ft_denoising_steps - 1 - indices
        n = self.horizon_steps * self.action_dim
        # std is a scalar per DDPM transition; entropy uses log(std).
        iid_entropy = n * (0.5 * math.log(2 * math.pi * math.e) + std.flatten().log())
        correction = 0.5 * (self.horizon_steps - 1) * self.action_dim * torch.log1p(-self.rho[t].square())
        return -(iid_entropy + correction).mean()

    def _noise_metrics(self):
        grad = self.raw_rho.grad
        return {"rho_by_ddpm_t": self.rho.tolist(),
                "last_minibatch_raw_rho_grad_norm": None if grad is None else grad.norm().item()}

    def step(self):
        if self.wandb_run is not None:
            metrics = {f"rho/t{t}": value for t, value in enumerate(self.rho.detach().tolist())}
            if self.raw_rho.grad is not None and self._loss_calls:
                metrics["rho/grad_norm"] = self.raw_rho.grad.norm().item()
            self.wandb_run.log(metrics, step=self._iteration, commit=False)
        super().step()


class LearnedRhoAgent(TrainPPODiffusionAgent):
    def __init__(self, cfg):
        super().__init__(cfg)
        if self.use_wandb:
            import wandb
            self.model.wandb_run = wandb.run
        if self.act_steps != self.horizon_steps or self.reward_horizon != self.horizon_steps:
            raise ValueError("Learned rho scores and executes the entire action chunk")
        # Share the actor's AdamW settings, warm-up and scheduler.
        parameters = self.actor_optimizer.param_groups[0]["params"]
        if self.model.raw_rho.requires_grad:
            parameters.append(self.model.raw_rho)
        if self.max_grad_norm is not None:
            # Upstream clips only actor_ft. Clip both together before AdamW instead.
            max_norm = self.max_grad_norm
            self.max_grad_norm = None

            def clip_actor(optimizer, args, kwargs):
                torch.nn.utils.clip_grad_norm_(parameters, max_norm)

            self.actor_optimizer.register_step_pre_hook(clip_actor)
