#!/usr/bin/env python3
"""Fetch the pinned DPPO source without changing an existing checkout."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    pin = json.loads((ROOT / "UPSTREAM.json").read_text())
    target = ROOT / pin["path"]
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", pin["repository"], str(target)], check=True)
        subprocess.run(["git", "-C", str(target), "checkout", "--detach", pin["commit"]], check=True)
    head = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
    if head != pin["commit"]:
        raise SystemExit(f"Existing upstream is at {head}, expected {pin['commit']}; checkout left unchanged.")
    dirty = subprocess.check_output(["git", "-C", str(target), "status", "--porcelain", "--untracked-files=no"], text=True)
    if dirty.strip():
        raise SystemExit("Upstream has tracked changes; checkout left unchanged. Inspect them before running experiments.")
    print(f"Pinned upstream ready: {target} at {head}")


if __name__ == "__main__":
    main()
