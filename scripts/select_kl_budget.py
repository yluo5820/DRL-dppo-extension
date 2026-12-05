#!/usr/bin/env python3
"""Freeze the v13 budget from the six completed v11 update series, without rewards."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def select():
    source = ROOT/"checks/results/square-screen/mechanisms/analysis.json"
    data = json.loads(source.read_text())
    runs, pooled, inputs = [], [], []
    for seed in range(3):
        for arm in ["correlated", "permuted"]:
            saved = next(r for r in data["optimization"] if r["seed"] == seed and r["arm"] == arm)
            prefix = f"/square-pilot-v11-s{seed}/{arm}/" if seed < 2 else f"/recovery/{arm}/"
            artifact = next(a for a in data["source_artifacts"] if prefix in a["path"] and a["path"].endswith("update-diagnostics.jsonl"))
            path = ROOT/artifact["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact["sha256"]
            raw = [json.loads(line) for line in path.read_text().splitlines()]
            selected = [r for r in raw if r["iteration"] >= 2 and r.get("end_update_conditional_kl")]
            assert len(selected) == 26
            values = [r["end_update_conditional_kl"]["mean"] for r in selected]
            np.testing.assert_array_equal(values, [r["mean"] for r in saved["series"]])
            pooled.extend(values); inputs.append(artifact)
            runs.append({"arm": arm, "seed": seed, "updates": len(values),
                         "median_endpoint_kl": float(np.median(values)), "values": values})
    median = float(np.median(pooled))
    budget = round(median, 2)
    assert len(pooled) == 156 and budget == .05
    return {"status": "frozen", "budget_nats": budget, "pooled_median": median,
            "rule": "Pool the 156 actor-update endpoint mean exact conditional KL values from all six v11 natural/permuted runs; round the median to two decimals. No reward or success values enter selection.",
            "metric": "Joint 4x7 denoising-transition KL, averaged over the 256-transition rollout bank; no division by 28 or sum over ten stages.",
            "selection_is_retrospective_to_v11_and_before_v13": True,
            "mechanism_analysis_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "runs": runs, "source_artifacts": inputs}


if __name__ == "__main__":
    output = ROOT/"checks/results/square-screen/kl-budget-setup/budget-selection.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(select(), indent=2)+"\n")
    print(output)
