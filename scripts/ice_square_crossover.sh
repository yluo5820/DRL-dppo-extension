#!/usr/bin/env bash
# One checkpoint per task; each task evaluates all three fixed samplers.
set -euo pipefail
[[ $# -eq 2 ]] || { echo 'Usage: ice_square_crossover.sh SOURCE.tar.gz CAMPAIGN_ROOT' >&2; exit 2; }
[[ "${SLURM_ARRAY_TASK_ID:-}" =~ ^([0-9]|1[0-2])$ ]] || { echo 'Expected array index 0..12' >&2; exit 2; }
source_bundle=$1
campaign_root=$2
exec bash "$campaign_root/bundles/ice_payload.sh" "$source_bundle" "$campaign_root" \
  crossover run --manifest "$campaign_root/manifest.json" \
  --preparation "$campaign_root/log/preparation" --weight-index "$SLURM_ARRAY_TASK_ID" \
  --output "$campaign_root/log/weights/task-$SLURM_ARRAY_TASK_ID" --device "${DPPO_DEVICE:-cuda:0}"
