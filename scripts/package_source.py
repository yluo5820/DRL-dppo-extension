#!/usr/bin/env python3
"""Package a small immutable cluster source snapshot, omitting assets and caches."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    excluded = {".codegraph", "__pycache__", ".DS_Store", ".cache", "resolved"}
    def filt(info):
        if info.name == "checks/results" or info.name.startswith("checks/results/"):
            return None
        if any(part in excluded for part in Path(info.name).parts):
            return None
        return info
    with tarfile.open(args.output, "w:gz") as archive:
        for name in ["UPSTREAM.json", "README.md", "scripts", "environment", "checks", "docs", "experiments", "external/dppo"]:
            path = ROOT / name
            if path.exists():
                archive.add(path, arcname=name, filter=filt)
    print(json.dumps({"path": str(args.output.resolve()), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(), "bytes": args.output.stat().st_size}))


if __name__ == "__main__":
    main()
