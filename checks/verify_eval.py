#!/usr/bin/env python3
"""Verify a held-out evaluation actually finished the expected episodes."""
import argparse
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("result", type=Path)
p.add_argument("--episodes", type=int, required=True)
args = p.parse_args()
with np.load(args.result) as data:
    result = {k: v.item() for k, v in data.items()}
assert result["num_episode"] == args.episodes, result
assert all(np.isfinite(v) for v in result.values()), result
assert 0 <= result["eval_success_rate"] <= 1
print(json.dumps({"status": "passed", **result}))
