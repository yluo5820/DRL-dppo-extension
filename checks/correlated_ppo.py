#!/usr/bin/env python3
"""Exercise sampling, density/gradients, PPO ratios, exact KL, and reload parity."""
import json
import argparse
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "external/dppo")]
os.environ.setdefault("DPPO_DATA_DIR", str(ROOT / "data"))
os.environ.setdefault("DPPO_LOG_DIR", str(ROOT / "log"))
import hydra
import torch
from omegaconf import OmegaConf
from experiments.noise import sample_frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["can", "square"], default="can")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(1902)
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(ROOT / f"external/dppo/cfg/robomimic/finetune/{args.task}/ft_ppo_diffusion_mlp.yaml")
    cfg.device = "cpu"
    cfg.model._target_ = "experiments.correlated_ppo.CorrelatedPPODiffusion"
    results = {}
    for name, rho, permuted, scale in [("iid", 0., False, 1.), ("corr", .1, False, 1.),
                                      ("perm", .1, True, 1.), ("scaled", 0., False, 1.075)]:
        model = hydra.utils.instantiate(cfg.model, noise_rho=rho, noise_permuted=permuted, noise_scale=scale)
        cond = {"state": torch.randn(32, 1, 23)}
        torch.manual_seed(861)
        sample = model(cond)
        torch.manual_seed(861)
        frozen = sample_frozen(model, cond, "permuted" if permuted else "correlated", rho,
                               noise_scale=scale, return_chain=True)
        torch.testing.assert_close(sample.trajectories, frozen.actions, rtol=0, atol=0)
        torch.testing.assert_close(sample.chains, frozen.chain[:, -11:], rtol=0, atol=0)
        with torch.no_grad():
            old = model.get_logprobs(cond, sample.chains).reshape(32, 10, 4, 7)
        indices = torch.arange(32) % 10
        rows = torch.arange(32)
        previous, nxt = sample.chains[rows, indices], sample.chains[rows, indices+1]
        terms = model.get_logprobs_subsample(cond, previous, nxt, indices)
        torch.testing.assert_close(terms, old[rows, indices], atol=1e-5, rtol=1e-5)
        mean, std, _ = model._transition(cond, previous, indices)
        cov = torch.kron(model.noise_chol @ model.noise_chol.T, torch.eye(7))
        reference = torch.distributions.MultivariateNormal(mean.flatten(1),
                            covariance_matrix=std.flatten()[:, None, None].square()*cov)
        torch.testing.assert_close(terms.sum((-1,-2)), reference.log_prob(nxt.flatten(1)), atol=3e-5, rtol=1e-5)
        # Compare density gradients independently, in float64.
        m = torch.randn(3, 4, 7, dtype=torch.float64, requires_grad=True)
        v = torch.randn_like(m)
        s = torch.tensor([.1,.2,.3], dtype=torch.float64)[:,None,None]
        actual = model._density_terms(v, m, s).sum()
        expected = torch.distributions.MultivariateNormal(m.flatten(1), covariance_matrix=s.flatten()[:,None,None]**2*cov.double()).log_prob(v.flatten(1)).sum()
        ga, = torch.autograd.grad(actual, m, retain_graph=True)
        ge, = torch.autograd.grad(expected, m)
        torch.testing.assert_close(ga, ge, rtol=2e-6, atol=2e-5)
        # Analytic KL is zero before updates and agrees with MVN after a real update.
        torch.testing.assert_close(model.conditional_kl(cond, previous, indices), torch.zeros(32), atol=1e-10, rtol=0)
        old_mean = mean.detach().clone()
        returns, oldvalues, advantages = torch.randn(3, 32)
        optimizer = torch.optim.Adam(model.actor_ft.parameters(), lr=1e-4)
        for update in range(2):
            loss = model.loss(cond, previous, nxt, indices, returns, oldvalues, advantages, old[rows, indices])
            if update == 0:
                assert abs(loss[5]-1) < 1e-7
            optimizer.zero_grad()
            loss[0].backward()
            assert all(torch.isfinite(p.grad).all() for p in model.actor_ft.parameters() if p.grad is not None)
            optimizer.step()
        new_mean, new_std, _ = model._transition(cond, previous, indices)
        old_dist = torch.distributions.MultivariateNormal(old_mean.flatten(1), covariance_matrix=std.flatten()[:,None,None]**2*cov)
        new_dist = torch.distributions.MultivariateNormal(new_mean.flatten(1), covariance_matrix=new_std.flatten()[:,None,None]**2*cov)
        exact = model.conditional_kl(cond, previous, indices)
        torch.testing.assert_close(exact, torch.distributions.kl_divergence(old_dist, new_dist), atol=3e-5, rtol=1e-4)
        assert exact.mean() > 0
        newterms = model.get_logprobs_subsample(cond, previous, nxt, indices)
        expected_ratio = ((newterms-old[rows, indices]).sum((-1,-2))/28).exp().mean().item()
        actual_ratio = model.loss(cond, previous, nxt, indices, returns, oldvalues, advantages, old[rows, indices])[5]
        assert abs(expected_ratio-actual_ratio) < 1e-7
        # IID factors reduce to ordinary coordinate Gaussian log densities.
        if rho == 0:
            torch.testing.assert_close(newterms, torch.distributions.Normal(new_mean, new_std).log_prob(nxt), atol=2e-5, rtol=1e-5)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            torch.save({"model": model.state_dict()}, path)
            restored = hydra.utils.instantiate(cfg.model, noise_rho=rho, noise_permuted=permuted,
                                               noise_scale=scale, network_path=str(path))
            for deterministic in [False, True]:
                torch.manual_seed(993)
                expected = model(cond, deterministic=deterministic).trajectories
                torch.manual_seed(993)
                actual = restored(cond, deterministic=deterministic).trajectories
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            model.diagnostics_path = Path(temporary) / "metrics.jsonl"
            model.step()
            row = json.loads(model.diagnostics_path.read_text())
            assert row["loss_calls"] == 3
            end_kl = row["end_update_conditional_kl"]
            assert end_kl["samples"]>0 and end_kl["mean"]>0
            assert end_kl["max"]>=end_kl["p99"]>=end_kl["p95"]>=end_kl["median"]>=0
        results[name] = {"sampler_parity": True, "joint_density_and_gradient": True,
                         "old_new_ratio_and_update": True, "analytic_kl": True,
                         "reload_sampler_parity": True, "mean_update_kl": float(exact.mean())}
    result = {"status": "passed", "task": args.task, "scope": "mathematical and model integration checks; no simulator", "arms": results}
    (ROOT / "checks/results").mkdir(exist_ok=True)
    (ROOT / f"checks/results/correlated-ppo-{args.task}.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
