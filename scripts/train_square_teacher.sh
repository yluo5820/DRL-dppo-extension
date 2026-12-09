#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 1 ]] || { echo 'Usage: bash scripts/train_square_teacher.sh RUN_DIR' >&2; exit 2; }
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
python_bin="${DPPO_PYTHON:-python}"
experiment="$DPPO_PROJECT_DIR/scripts/experiment.py"

"$python_bin" "$experiment" prepare --task square
"$python_bin" "$experiment" finetune --task square --seed 0 --run-dir "$1" \
  --override train.n_train_itr=31 --override train.save_model_freq=10 \
  --override train.actor_lr_scheduler.first_cycle_steps=201 \
  --override train.critic_lr_scheduler.first_cycle_steps=201
"$python_bin" "$DPPO_PROJECT_DIR/checks/verify_training.py" "$1" --iteration 30
