#!/usr/bin/env bash
# Array 0-9: five unchanged Square arms for training seeds 1 and 2.
# Submit with --array=0-9%2 and explicit allocation resources.
set -euo pipefail
[[ $# -eq 3 ]] || { echo 'Usage: ice_square_replicates.sh SOURCE.tar.gz CAMPAIGN_DIR PREPARATION_DIR' >&2; exit 2; }
[[ "${SLURM_ARRAY_TASK_ID:-}" =~ ^[0-9]$ ]] || { echo 'Expected array task ID 0 through 9.' >&2; exit 2; }
bundle=$1
campaign=$2
preparation=$3
arms=(upstream iid correlated permuted scaled)
replication_seed=$((SLURM_ARRAY_TASK_ID / 5 + 1))
arm=${arms[$((SLURM_ARRAY_TASK_ID % 5))]}
exec bash "$campaign/bundles/ice_payload.sh" "$bundle" "$campaign" \
  controlled pilot --task square --arm "$arm" --seed "$replication_seed" \
  --device "${DPPO_DEVICE:-cuda:0}" --audit-episodes 500 \
  --preparation "$preparation" --output "$campaign/log/square-pilot-v11-s${replication_seed}"
