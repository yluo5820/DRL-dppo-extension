#!/usr/bin/env python3
"""Recompute constraint diagnostics from saved transition means after training."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def verify(run, smoke=False):
    rows = [json.loads(s) for s in (run/"kl-budget-diagnostics.jsonl").read_text().splitlines()]
    legacy = [json.loads(s) for s in (run/"update-diagnostics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in rows] == list(range(4 if smoke else 31))
    assert len(legacy) == len(rows)
    total_proposals = total_skipped = 0
    capped = []
    for row, old in zip(rows, legacy):
        assert row["budget"] == .05 and row["reference_bank_sha256"]
        proposals = row["actor_proposals"]
        total_proposals += len(proposals); total_skipped += row["actor_steps_skipped"]
        if row["banks"]:
            path = run/f"kl-budget-arrays/iteration-{row['iteration']}.npz"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["arrays_sha256"]
            with np.load(path, allow_pickle=False) as z:
                chol = z["noise_chol"].astype(float)
                for bank in ["control", "heldout", "shared"]:
                    delta = ((z[f"{bank}_new_mean"]-z[f"{bank}_old_mean"])/z[f"{bank}_std"]).astype(float)
                    own = .5*(np.linalg.solve(chol, delta)**2).sum(axis=(-1,-2))
                    iid = .5*(delta**2).sum(axis=(-1,-2))
                    for key, values in [("own_kl", own), ("iid_metric", iid)]:
                        np.testing.assert_allclose(values, z[f"{bank}_{key}"], rtol=2e-5, atol=1e-7)
                        np.testing.assert_allclose(values.mean(), row["banks"][bank][key]["mean"], rtol=2e-5, atol=1e-7)
            endpoint = row["banks"]["control"]["own_kl"]["mean"]
            assert endpoint <= .05
            np.testing.assert_allclose(endpoint, old["end_update_conditional_kl"]["mean"], rtol=1e-5, atol=1e-8)
        if proposals:
            for event in proposals:
                assert 0 <= event["fraction"] <= 1 and event["accepted_own_kl_mean"] <= .05
            assert len(proposals)+row["actor_steps_skipped"] == row["critic_minibatches"]
            if proposals[-1]["fraction"] < 1:
                capped.append(row["iteration"])
            if not smoke:
                assert row["critic_minibatches"] == 200
                assert row["banks"]["control"]["own_kl"]["samples"] == 256
                assert row["banks"]["shared"]["own_kl"]["samples"] == 3200
    expected = 3 if smoke else 26
    assert sum(bool(r["actor_proposals"]) for r in rows) == expected
    assert total_proposals > 0
    result = {"status": "passed", "actor_update_rounds": expected, "actor_proposals": total_proposals,
              "skipped_actor_minibatches": total_skipped, "budget_limited_iterations": capped,
              "recomputed_all_banks": True, "critic_schedule_preserved": True}
    (run/"kl-budget-verification.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path); p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    print(json.dumps(verify(args.run, args.smoke), indent=2))
