#!/usr/bin/env bash
# Array 0-5: natural/permuted pairs for seeds 0, 1, 2. At most two GPUs.
set -euo pipefail
[[ $# -eq 3 ]] || { echo 'Usage: ice_kl_budget.sh SOURCE.tar.gz CAMPAIGN_DIR MANIFEST.json' >&2; exit 2; }
[[ "${SLURM_ARRAY_TASK_ID:-}" =~ ^[0-5]$ ]] || { echo 'Expected array task ID 0 through 5.' >&2; exit 2; }
bundle=$1
campaign=$2
manifest=$3
arms=(correlated permuted)
training_seed=$((SLURM_ARRAY_TASK_ID / 2))
arm=${arms[$((SLURM_ARRAY_TASK_ID % 2))]}
exec bash "$campaign/bundles/ice_payload.sh" "$bundle" "$campaign" \
  kl-budget run --manifest "$manifest" --arm "$arm" --seed "$training_seed" \
  --device "${DPPO_DEVICE:-cuda:0}" --preparation "$campaign/log/preparation" \
  --output "$campaign/log/seed-${training_seed}-${arm}"
