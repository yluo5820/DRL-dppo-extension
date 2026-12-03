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
    (args.run / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
