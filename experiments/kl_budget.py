"""Actor-only empirical conditional-KL cap; the original PPO loop is unchanged."""
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.correlated_ppo import CorrelatedPPODiffusion
from model.diffusion.sampling import extract


class ActorKLGuard:
    """Backtrack the first over-budget Adam proposal, then stop actor steps.

    A feasible fractional proposal keeps the Adam moments computed from the
    current gradient, as with a smaller learning rate. A rejected proposal
    restores both parameters and optimizer state. Critic work is independent.
    """

    def __init__(self, optimizer, prepare, measure, budget, refinements=12):
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("KL budget must be finite and positive")
        self.optimizer, self.prepare, self.measure = optimizer, prepare, measure
        self.original_step = optimizer.step
        self.parameters = [p for group in optimizer.param_groups for p in group["params"]]
        self.budget, self.refinements = float(budget), refinements
        self.reset()

    def reset(self):
        self.stopped = False
        self.skipped = 0
        self.events = []

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("Closure-based optimizers are outside this experiment")
        if self.stopped:
            self.skipped += 1
            return None
        self.prepare()
        before = [p.detach().clone() for p in self.parameters]
        optimizer_before = copy.deepcopy(self.optimizer.state_dict())
        self.original_step()
        proposal = [p.detach().clone() for p in self.parameters]
        if not all(torch.isfinite(p).all() for p in proposal):
            raise FloatingPointError("Nonfinite actor proposal")
        proposed_kl = float(self.measure())
        if not math.isfinite(proposed_kl):
            raise FloatingPointError("Nonfinite candidate KL")
        accepted_fraction, accepted_kl = 1., proposed_kl
        measurements = 1
        if proposed_kl > self.budget:
            self.stopped = True
            low, high, accepted_fraction = 0., 1., 0.
            # Every saved candidate is explicitly feasible; no global
            # monotonicity assumption about a neural network is required.
            for _ in range(self.refinements):
                fraction = (low+high)/2
                for p, start, end in zip(self.parameters, before, proposal):
                    p.copy_(start + fraction*(end-start))
                value = float(self.measure()); measurements += 1
                if not math.isfinite(value):
                    raise FloatingPointError("Nonfinite backtracking KL")
                if value <= self.budget:
                    low, accepted_fraction, accepted_kl = fraction, fraction, value
                else:
                    high = fraction
            if accepted_fraction:
                for p, start, end in zip(self.parameters, before, proposal):
                    p.copy_(start + accepted_fraction*(end-start))
            else:
                for p, start in zip(self.parameters, before):
                    p.copy_(start)
                self.optimizer.load_state_dict(optimizer_before)
            accepted_kl = float(self.measure()); measurements += 1
        if not math.isfinite(accepted_kl) or accepted_kl > self.budget:
            raise AssertionError("Accepted actor exceeds its empirical KL budget")
        self.events.append({"proposal": len(self.events)+1, "proposed_own_kl_mean": proposed_kl,
                            "accepted_own_kl_mean": accepted_kl, "fraction": accepted_fraction,
                            "measurements": measurements})
        return None


def summary(values, stages):
    return {"samples": len(values), "mean": float(values.mean()), "median": float(values.median()),
            "p95": float(torch.quantile(values, .95)), "p99": float(torch.quantile(values, .99)),
            "max": float(values.max()),
            "by_reverse_train_stage": [float(values[stages == k].mean()) if (stages == k).any() else None
                                       for k in range(10)]}


class KLBudgetDiffusion(CorrelatedPPODiffusion):
    def __init__(self, kl_budget=.05, kl_reference_bank=None, **kwargs):
        super().__init__(**kwargs)
        if self.noise_scale != 1. or self.noise_rho != .1 or self.ft_denoising_steps != 10:
            raise ValueError("KL study requires rho .1, unit scale, and ten trained stages")
        if not math.isfinite(kl_budget) or kl_budget <= 0:
            raise ValueError("Invalid KL budget")
        self.kl_budget = float(kl_budget)
        self.kl_guard = None
        self._audit_bank = []
        self._budget_banks = None
        self._reference = None
        self.reference_sha256 = None
        if kl_reference_bank:
            path = Path(kl_reference_bank)
            self.reference_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as z:
                previous = torch.as_tensor(z["previous"], device=self.device, dtype=torch.float32)
                n_draws, n_states = previous.shape[:2]
                observations = torch.as_tensor(z["observations"], device=self.device, dtype=torch.float32).repeat(n_draws, 1, 1)
                indices = torch.as_tensor(9-z["denoising_times"], device=self.device).repeat_interleave(n_states)
                self._reference = ({"state": observations}, previous.flatten(0, 1), indices)

    def attach_optimizer(self, optimizer):
        self.kl_guard = ActorKLGuard(optimizer, self.prepare_budget_banks,
                                     self.control_kl_mean, self.kl_budget)
        def guarded_step(*args, **kwargs):
            return self.kl_guard.step(*args, **kwargs)
        # The saved original step retains the scheduler's optimizer-call hook.
        guarded_step._wrapped_by_lr_sched = True
        optimizer.step = guarded_step

    def get_logprobs(self, cond, chains, get_ent=False, use_base_policy=False):
        result = super().get_logprobs(cond, chains, get_ent, use_base_policy)
        if not use_base_policy:
            n = len(chains)*self.ft_denoising_steps
            count = min(128, n)
            control = torch.linspace(0, n-1, count, device=chains.device).long()
            candidate = (control + max(1, n//(2*count))).clamp(max=n-1).unique()
            selected = candidate[~torch.isin(candidate, control)]
            if len(selected):
                repeated = {k: v.repeat_interleave(self.ft_denoising_steps, dim=0) for k,v in cond.items()}
                indices = torch.arange(self.ft_denoising_steps, device=chains.device).repeat(len(chains))
                self._audit_bank.append(({k:v[selected].detach().clone() for k,v in repeated.items()},
                                         chains[:, :-1].flatten(0, 1)[selected].detach().clone(), indices[selected]))
        return result

    @torch.no_grad()
    def old_mean(self, cond, previous, indices):
        # Same fixed-variance DDPM transition as CorrelatedPPODiffusion's KL.
        times = self.ft_denoising_steps-1-indices
        prediction = torch.func.functional_call(self.actor_ft, self._old_actor_state,
                                                (previous, times), {"cond": cond})
        reconstructed = (extract(self.sqrt_recip_alphas_cumprod, times, previous.shape)*previous
                         - extract(self.sqrt_recipm1_alphas_cumprod, times, previous.shape)*prediction
                         if self.predict_epsilon else prediction)
        if self.denoised_clip_value is not None:
            reconstructed = reconstructed.clamp(-self.denoised_clip_value, self.denoised_clip_value)
        return (extract(self.ddpm_mu_coef1, times, previous.shape)*reconstructed
                + extract(self.ddpm_mu_coef2, times, previous.shape)*previous)

    @torch.no_grad()
    def prepare_budget_banks(self):
        if self._budget_banks is not None:
            return
        if self._old_actor_state is None or not self._kl_bank:
            raise RuntimeError("Missing old-policy rollout bank")
        self._budget_banks = {}
        for name, source in [("control", self._kl_bank), ("heldout", self._audit_bank),
                             ("shared", [self._reference] if self._reference else [])]:
            cached = []
            for cond, previous, indices in source:
                # Chunk the shared 3,200-transition probe to limit peak memory.
                for start in range(0, len(previous), 512):
                    c = {k:v[start:start+512] for k,v in cond.items()}
                    x, ix = previous[start:start+512], indices[start:start+512]
                    mean = self.old_mean(c, x, ix)
                    _, std, _ = self._transition(c, x, ix)
                    cached.append((c, x, ix, mean.detach(), std.detach()))
            self._budget_banks[name] = cached

    @torch.no_grad()
    def bank_values(self, name, retain=False):
        own, iid, stages, old_means, new_means, stds = [], [], [], [], [], []
        for cond, previous, indices, old, std in self._budget_banks[name]:
            current, current_std, _ = self._transition(cond, previous, indices)
            torch.testing.assert_close(current_std, std, rtol=0, atol=0)
            delta = (current-old)/std
            white = torch.linalg.solve_triangular(self.noise_chol, delta, upper=False)
            own.append(.5*white.square().sum((-1, -2)))
            iid.append(.5*delta.square().sum((-1, -2)))
            stages.append(indices)
            if retain:
                old_means.append(old); new_means.append(current); stds.append(std)
        if not own:
            return None
        result = {"own_kl": torch.cat(own), "iid_metric": torch.cat(iid), "stages": torch.cat(stages)}
        if retain:
            result.update(old_mean=torch.cat(old_means), new_mean=torch.cat(new_means), std=torch.cat(stds))
        return result

    def control_kl_mean(self):
        return self.bank_values("control")["own_kl"].mean().item()

    def step(self):
        if self.diagnostics_path:
            row = {"iteration": self._iteration, "budget": self.kl_budget,
                   "metric": "mean exact own-covariance transition KL on the current rollout control bank",
                   "reference_bank_sha256": self.reference_sha256,
                   "actor_proposals": self.kl_guard.events if self.kl_guard else [],
                   "actor_steps_skipped": self.kl_guard.skipped if self.kl_guard else 0,
                   "critic_minibatches": self._loss_calls, "banks": {}}
            if self._kl_bank:
                self.prepare_budget_banks()
                arrays = {"noise_chol": self.noise_chol.detach().cpu().numpy()}
                for name in self._budget_banks:
                    values = self.bank_values(name, retain=True)
                    if values is None:
                        continue
                    row["banks"][name] = {k: summary(values[k], values["stages"]) for k in ["own_kl", "iid_metric"]}
                    for key, value in values.items():
                        if not torch.isfinite(value).all():
                            raise FloatingPointError(f"Nonfinite {name}/{key}")
                        arrays[f"{name}_{key}"] = value.detach().cpu().numpy()
                if row["banks"]["control"]["own_kl"]["mean"] > self.kl_budget:
                    raise AssertionError("Endpoint control KL exceeds budget")
                folder = self.diagnostics_path.parent/"kl-budget-arrays"
                folder.mkdir(exist_ok=True, parents=True)
                path = folder/f"iteration-{self._iteration}.npz"
                np.savez_compressed(path, **arrays)
                row["arrays_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            self.diagnostics_path.parent.mkdir(exist_ok=True, parents=True)
            with (self.diagnostics_path.parent/"kl-budget-diagnostics.jsonl").open("a") as handle:
                handle.write(json.dumps(row, allow_nan=False)+"\n")
        super().step()
        self._audit_bank = []
        self._budget_banks = None
        if self.kl_guard:
            self.kl_guard.reset()
