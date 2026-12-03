#!/usr/bin/env bash
# Example submission (supply your school's actual account/partition/resources):
# sbatch --account=YOUR_ACCOUNT --partition=YOUR_PARTITION --gres=gpu:1 \
#   --cpus-per-task=50 --mem=64G --time=04:00:00 --array=0-2 \
#   --output=slurm-%A_%a.out scripts/slurm_job.sh finetune --suite robomimic --task can
# Activate the tested environment before sbatch; or export DPPO_PYTHON=/absolute/env/bin/python.
# Resource values above are starting requests, not measured runtime estimates.
set -euo pipefail
# Slurm executes a spool copy, so BASH_SOURCE is not the project's scripts path.
project_dir="${DPPO_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-}}"
[[ -n "$project_dir" && -f "$project_dir/scripts/paths.sh" ]] || { echo 'Submit from the project root or export DPPO_PROJECT_DIR.' >&2; exit 2; }
source "$project_dir/scripts/paths.sh"
seed="${SLURM_ARRAY_TASK_ID:-0}"
"${DPPO_PYTHON:-python}" "${DPPO_PROJECT_DIR}/scripts/preflight.py" --suite "${DPPO_PREFLIGHT_SUITE:-robomimic}" --require-cuda
exec "${DPPO_PROJECT_DIR}/scripts/run_experiment.sh" "$@" --seed "$seed"
