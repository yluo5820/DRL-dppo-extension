#!/usr/bin/env bash
# Immutable source bundle -> node-local checkout, with persistent data/results.
# Submit with explicit Slurm resources and absolute bundle + campaign paths.
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -d "${TMPDIR:-}" ]] || { echo 'Slurm and node TMPDIR required.' >&2; exit 2; }
[[ $# -ge 2 ]] || { echo 'Usage: ice_payload.sh SOURCE.tar.gz CAMPAIGN_DIR [experiment args...]' >&2; exit 2; }
bundle=$1
campaign=$2
shift 2
source_root=$(mktemp -d "${TMPDIR%/}/dppo-source.XXXXXX")
tar -xzf "$bundle" -C "$source_root"
export DPPO_PROJECT_DIR="$source_root"
export DPPO_DATA_DIR="$campaign/data"
export DPPO_LOG_DIR="$campaign/log"
export DPPO_CAMPAIGN_DIR="$campaign"
export DPPO_SOURCE_BUNDLE="$bundle"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
receipt="$campaign/log/cluster-provenance/$SLURM_JOB_ID"
mkdir -p "$receipt"
sha256sum "$bundle" > "$receipt/source-bundle.sha256"
printf '%s\n' "$source_root" > "$receipt/node-source-path.txt"
finish() {
  code=$?
  if [[ -d "$source_root/environment/resolved" ]]; then
    cp -R "$source_root/environment/resolved" "$receipt/"
  fi
  printf '%s\n' "$code" > "$receipt/exit-code.txt"
}
trap finish EXIT
bash "$source_root/scripts/ice_job.sh" "$@"
