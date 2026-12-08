#!/usr/bin/env python3
"""Require a completed run, finite weights, a frozen base, and an updated actor."""
import argparse
import json
from pathlib import Path
import torch
from omegaconf import OmegaConf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--iteration", type=int, default=3)
    args = p.parse_args()
    manifest = json.loads((args.run / "provenance/manifest.json").read_text())
    assert manifest["returncode"] == 0
    assert manifest["upstream_sha"] == manifest["expected_upstream_sha"]
    assert not manifest["upstream_has_diff"]
    cfg = OmegaConf.load(args.run / "provenance/config.yaml")
    original = torch.load(cfg.base_policy_path, map_location="cpu", weights_only=True)["ema"]
    checkpoint = args.run / f"checkpoint/state_{args.iteration}.pt"
    trained = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    assert all(torch.isfinite(v).all() for v in trained.values() if torch.is_tensor(v))
    count, changed = 0, 0
    for name, value in original.items():
        if not name.startswith("network."):
            continue
        suffix = name.removeprefix("network.")
        assert torch.equal(trained["actor." + suffix], value), f"Frozen actor changed: {suffix}"
        changed += not torch.equal(trained["actor_ft." + suffix], value)
        count += 1
    assert count > 0 and changed > 0, "No verified actor update"
    result = {"status": "passed", "checkpoint": str(checkpoint), "finite_weights": True,
              "frozen_base_tensors": count, "changed_actor_tensors": changed, "iteration": args.iteration}
    if cfg.model._target_ == "experiments.learned_rho.LearnedRhoDiffusion":
        raw = trained["raw_rho"]
        mode = cfg.model.get("rho_mode", "learned-per-step")
        assert raw.shape == (cfg.ft_denoising_steps if mode == "learned-per-step" else 1,)
        initial = torch.load(args.run / "checkpoint/state_0.pt", map_location="cpu", weights_only=True)
        changed_rho = (raw != initial["model"]["raw_rho"]).count_nonzero().item()
        rho = (0.95 * raw.tanh()).expand(cfg.ft_denoising_steps)
        if mode in ("matched-iid", "fixed-late"):
            assert changed_rho == 0
            torch.testing.assert_close(rho, torch.full_like(rho, .1 if mode == "fixed-late" else 0.))
        else:
            assert changed_rho > 0, "Covariance parameters did not update"
        result.update(changed_rho_steps=changed_rho if raw.numel() > 1 else int(bool(changed_rho)) * len(rho),
                      rho_by_ddpm_t=rho.tolist())
    (args.run / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
