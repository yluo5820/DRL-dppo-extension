#!/usr/bin/env bash
# Submit from the persistent project root: sbatch scripts/ice_job.sh
# Optional run arguments: sbatch scripts/ice_job.sh finetune --suite robomimic --task can --seed 0
# The environment is rebuilt in node-local storage on each allocation; stage assets beforehand.
#SBATCH --job-name=dppo-can
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=50
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=dppo-%j.out

set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Run this script inside a Slurm allocation.' >&2; exit 2; }
[[ -n "${TMPDIR:-}" && -d "$TMPDIR" && -w "$TMPDIR" ]] || { echo 'A writable node-local TMPDIR is required; refusing a persistent-storage fallback.' >&2; exit 2; }
project_dir="${DPPO_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-}}"
[[ -n "$project_dir" && -f "$project_dir/scripts/paths.sh" ]] || { echo 'Submit from the project root or export DPPO_PROJECT_DIR.' >&2; exit 2; }
source "$project_dir/scripts/paths.sh"
export OPENBLAS_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
dppo_conda_base="${DPPO_CONDA_BASE:-${HOME}/anaconda3}"
conda_init="${dppo_conda_base}/etc/profile.d/conda.sh"
[[ -r "$conda_init" ]] || { echo "Conda initialization is missing: $conda_init" >&2; exit 2; }
source "$conda_init"
export PATH="${dppo_conda_base}/bin:${PATH}"

dppo_node_dir="$(mktemp -d "${TMPDIR%/}/dppo-${SLURM_JOB_ID}.XXXXXX")"
export DPPO_CONDA_PREFIX="${dppo_node_dir}/env"
export CONDA_PKGS_DIRS="${dppo_node_dir}/conda-pkgs"
export PIP_CACHE_DIR="${dppo_node_dir}/pip-cache"
export TMPDIR="${dppo_node_dir}/tmp"
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR" "$DPPO_DATA_DIR" "$DPPO_LOG_DIR"
echo "Building disposable environment in $dppo_node_dir; data: $DPPO_DATA_DIR; logs: $DPPO_LOG_DIR"
bash "${DPPO_PROJECT_DIR}/scripts/bootstrap_cluster.sh" robomimic
conda activate "$DPPO_CONDA_PREFIX"
export DPPO_PYTHON="${DPPO_CONDA_PREFIX}/bin/python"
preflight_args=(--suite robomimic)
if [[ "${DPPO_DEVICE:-cuda:0}" != cpu ]]; then preflight_args+=(--require-cuda); fi
"$DPPO_PYTHON" "${DPPO_PROJECT_DIR}/scripts/preflight.py" "${preflight_args[@]}"
if [[ $# -eq 0 ]]; then
  set -- smoke --suite robomimic --task can --seed 0
fi
if [[ "$1" == campaign ]]; then
  shift
  exec "$DPPO_PYTHON" "${DPPO_PROJECT_DIR}/scripts/campaign.py" "$@"
fi
if [[ "$1" == diagnostics ]]; then
  shift
  exec "$DPPO_PYTHON" "${DPPO_PROJECT_DIR}/scripts/frozen_diagnostics.py" "$@"
fi
if [[ "$1" == controlled ]]; then
  shift
  exec "$DPPO_PYTHON" "${DPPO_PROJECT_DIR}/scripts/controlled_campaign.py" "$@"
fi
if [[ "$1" == audit ]]; then
  shift
  exec "$DPPO_PYTHON" "${DPPO_PROJECT_DIR}/scripts/audit_checkpoints.py" "$@"
fi
if [[ "$1" == crossover ]]; then
  shift
  exec "$DPPO_PYTHON" "${DPPO_PROJECT_DIR}/scripts/square_crossover.py" "$@"
fi
if [[ "$1" == kl-budget ]]; then
  shift
  exec "$DPPO_PYTHON" "${DPPO_PROJECT_DIR}/scripts/kl_budget_campaign.py" "$@"
fi
exec bash "${DPPO_PROJECT_DIR}/scripts/run_experiment.sh" "$@"
