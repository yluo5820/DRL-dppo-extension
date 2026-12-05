#!/usr/bin/env python3
"""Check the constraint, Adam rollback, no-op parity, and real diffusion KL."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"external/dppo")]
os.environ.setdefault("DPPO_DATA_DIR", str(ROOT/"data"))
os.environ.setdefault("DPPO_LOG_DIR", str(ROOT/"log"))
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from experiments.kl_budget import ActorKLGuard


def same(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a: same(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x,y in zip(a,b): same(x,y)
    else:
        assert a == b


def guard_checks():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1., weight_decay=0)
    guard = ActorKLGuard(opt, lambda: None, lambda: .5*p.square().sum().item(), .05)
    p.grad = torch.tensor([-1.])
    rng = torch.random.get_rng_state().clone()
    guard.step()
    assert .049 < .5*p.square().item() <= .05 and guard.stopped
    after, state = p.clone(), copy.deepcopy(opt.state_dict())
    guard.step()
    same(after, p); same(state, opt.state_dict()); same(rng, torch.random.get_rng_state())
    # Force rejection after Adam has moments: both values and moments roll back.
    guard = ActorKLGuard(opt, lambda: None, lambda: .5*(p-after).square().sum().item(), 1e-25)
    p.grad = torch.tensor([-1.]); guard.step()
    assert guard.events[-1]["fraction"] == 0
    same(after, p); same(state, opt.state_dict())
    # An inactive cap is exactly the same Adam trajectory and RNG stream.
    a, b = torch.nn.Parameter(torch.zeros(3)), torch.nn.Parameter(torch.zeros(3))
    oa, ob = [torch.optim.AdamW([v], lr=.001, weight_decay=.01) for v in [a,b]]
    guard = ActorKLGuard(ob, lambda: None, lambda: .5*b.square().sum().item(), 100.)
    for _ in range(3):
        a.grad = b.grad = torch.tensor([.2, -.5, .7])
        oa.step(); guard.step()
    same(a, b); same(oa.state_dict(), ob.state_dict())
    return {"feasible_backtrack": True, "actor_stops": True, "adam_rejection_rollback": True,
            "inactive_cap_bitwise_parity": True, "no_added_random_draws": True}


def model_checks():
    torch.set_num_threads(1)
    torch.manual_seed(98127)
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(ROOT/"external/dppo/cfg/robomimic/finetune/square/ft_ppo_diffusion_mlp.yaml")
    cfg.device = "cpu"
    cfg.model._target_ = "experiments.kl_budget.KLBudgetDiffusion"
    result = {}
    for arm in ["correlated", "permuted"]:
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp)/"reference.npz"
            generator = np.random.default_rng(451)
            np.savez_compressed(reference, observations=generator.normal(size=(4, 1, 23)),
                                previous=generator.normal(size=(10, 4, 4, 7)).astype(np.float32),
                                denoising_times=np.arange(9, -1, -1))
            model = hydra.utils.instantiate(cfg.model, noise_rho=.1, noise_permuted=arm == "permuted",
                                           kl_budget=.0001, kl_reference_bank=str(reference),
                                           diagnostics_path=str(Path(tmp)/"update.jsonl"))
            cond = {"state": torch.randn(32, 1, 23)}
            with torch.no_grad():
                samples = model(cond)
                logp = model.get_logprobs(cond, samples.chains).reshape(32, 10, 4, 7)
            opt = torch.optim.AdamW(model.actor_ft.parameters(), lr=.001)
            model.attach_optimizer(opt)
            rows, ix = torch.arange(32), torch.arange(32) % 10
            prev, nxt = samples.chains[rows, ix], samples.chains[rows, ix+1]
            old, std, _ = model._transition(cond, prev, ix)
            old = old.detach()
            model.prepare_budget_banks()
            assert model.control_kl_mean() < 1e-10
            for _ in range(3):
                loss = model.loss(cond, prev, nxt, ix, torch.randn(32), torch.randn(32),
                                  torch.randn(32), logp[rows, ix])
                opt.zero_grad(); loss[0].backward(); opt.step()
            assert model.kl_guard.stopped and model.kl_guard.skipped > 0
            assert 0 < model.control_kl_mean() <= model.kl_budget
            # Independent full 28-dimensional Gaussian reference.
            current, _, _ = model._transition(cond, prev, ix)
            cov = torch.kron(model.noise_chol @ model.noise_chol.T, torch.eye(7))
            covariance = std.detach().flatten()[:, None, None].square()*cov
            a = torch.distributions.MultivariateNormal(old.double().flatten(1), covariance_matrix=covariance.double())
            b = torch.distributions.MultivariateNormal(current.double().flatten(1), covariance_matrix=covariance.double())
            torch.testing.assert_close(model.conditional_kl(cond, prev, ix).double(), torch.distributions.kl_divergence(a,b), atol=1e-9, rtol=2e-4)
            model.step()
            row = json.loads((Path(tmp)/"kl-budget-diagnostics.jsonl").read_text())
            assert row["critic_minibatches"] == 3 and row["banks"]["heldout"]["own_kl"]["samples"] > 0
            assert row["banks"]["shared"]["own_kl"]["samples"] == 40
            with np.load(Path(tmp)/"kl-budget-arrays/iteration-0.npz", allow_pickle=False) as z:
                for bank in ["control", "heldout", "shared"]:
                    delta = ((z[f"{bank}_new_mean"]-z[f"{bank}_old_mean"])/z[f"{bank}_std"]).astype(float)
                    reference_kl = .5*(np.linalg.solve(z["noise_chol"].astype(float), delta)**2).sum(axis=(-1,-2))
                    np.testing.assert_allclose(reference_kl, z[f"{bank}_own_kl"], rtol=2e-5, atol=1e-7)
            assert model._old_actor_state is None and not model.kl_guard.stopped
            result[arm] = {"mean_control_kl": row["banks"]["control"]["own_kl"]["mean"],
                           "actor_proposals": len(row["actor_proposals"]), "skipped": row["actor_steps_skipped"],
                           "full_gaussian_kl_agreement": True, "iteration_reset": True}
    return result


if __name__ == "__main__":
    result = {"status": "passed", "guard": guard_checks(), "models": model_checks()}
    print(json.dumps(result, indent=2))
