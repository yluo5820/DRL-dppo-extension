#!/usr/bin/env bash
# Source from any directory. Does not edit shell startup files.
DPPO_PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DPPO_PROJECT_DIR
export DPPO_DATA_DIR="${DPPO_DATA_DIR:-${DPPO_PROJECT_DIR}/data}"
export DPPO_LOG_DIR="${DPPO_LOG_DIR:-${DPPO_PROJECT_DIR}/log}"
export DPPO_WANDB_ENTITY="${DPPO_WANDB_ENTITY:-disabled}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export D4RL_SUPPRESS_IMPORT_ERROR=1
if [[ -d "${DPPO_PROJECT_DIR}/external/mujoco210" ]]; then
  export MUJOCO_PY_MUJOCO_PATH="${DPPO_PROJECT_DIR}/external/mujoco210"
  export LD_LIBRARY_PATH="${MUJOCO_PY_MUJOCO_PATH}/bin${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
