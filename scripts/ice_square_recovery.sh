#!/usr/bin/env bash
# Array 0-5: recover original DPPO evaluation, then four seed-2 training runs.
# The original immutable training bundle and failed-attempt records are retained.
set -euo pipefail
[[ $# -eq 3 ]] || { echo 'Usage: ice_square_recovery.sh SOURCE.tar.gz ORIGINAL_ROOT RECOVERY_ROOT' >&2; exit 2; }
[[ "${SLURM_ARRAY_TASK_ID:-}" =~ ^[0-5]$ ]] || { echo 'Expected array task ID 0 through 5.' >&2; exit 2; }
bundle=$1
original=$2
recovery=$3
payload="$original/bundles/ice_payload.sh"
output="$recovery/log/square-pilot-v11-s2"
training="$original/log/square-pilot-v11-s2/upstream/training"
device=${DPPO_DEVICE:-cuda:0}
case "$SLURM_ARRAY_TASK_ID" in
  0)
    exec bash "$payload" "$bundle" "$recovery" eval --suite robomimic --task square \
      --run-dir "$output/upstream/evaluation" --seed 10000 --override "device=$device" \
      --checkpoint "$training/checkpoint/state_30.pt" --ft-denoising-steps 10
    ;;
  1)
    exec bash "$payload" "$bundle" "$recovery" audit --task square --arm upstream \
      --run-dir "$training" --output "$output/upstream/paired-audit" \
      --episodes 500 --device "$device"
    ;;
  *)
    arms=(iid correlated permuted scaled)
    arm=${arms[$((SLURM_ARRAY_TASK_ID - 2))]}
    exec bash "$payload" "$bundle" "$recovery" controlled pilot --task square \
      --arm "$arm" --seed 2 --device "$device" --audit-episodes 500 \
      --preparation "$original/log/square-prep-v11" --output "$output"
    ;;
esac
