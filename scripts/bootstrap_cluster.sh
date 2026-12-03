#!/usr/bin/env bash
# Candidate Linux environment, to be validated on the actual compute node.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
suite="${1:-robomimic}"
if [[ "$suite" != gym && "$suite" != robomimic ]]; then
  echo 'Usage: bash scripts/bootstrap_cluster.sh [gym|robomimic]' >&2; exit 2
fi
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo 'This environment targets Linux x86_64. Use environment/local-tools.txt for Mac checks.' >&2; exit 2
fi
command -v conda >/dev/null || { echo 'Load the cluster Conda module first.' >&2; exit 2; }
prefix="${DPPO_CONDA_PREFIX:-${DPPO_PROJECT_DIR}/.conda-dppo}"
if [[ -e "$prefix" ]]; then
  echo "Refusing to change an existing environment: $prefix. Activate it or choose a fresh DPPO_CONDA_PREFIX." >&2; exit 2
fi
conda create --prefix "$prefix" python=3.10 pip -y
constraints=(-c "${DPPO_PROJECT_DIR}/environment/constraints.txt")
if [[ "$suite" == robomimic && -r "${DPPO_PROJECT_DIR}/environment/ice-validated-transitive-constraints.txt" ]]; then
  constraints+=(-c "${DPPO_PROJECT_DIR}/environment/ice-validated-transitive-constraints.txt")
fi
conda run --prefix "$prefix" python -m pip install "${constraints[@]}" 'pip==24.0' 'setuptools==69.5.1' 'wheel==0.43.0' cmake
package="${DPPO_PROJECT_DIR}/external/dppo"
if [[ "$suite" == gym ]]; then package="${package}[gym]"; fi
conda run --prefix "$prefix" python -m pip install "${constraints[@]}" -e "$package"
if [[ "$suite" == robomimic ]]; then
  # v0.3 plus its official next-day MuJoCo import fix. The Can/Robosuite 1.4.1
  # route uses the modern mujoco binding; do not install unrelated D4RL/mujoco-py.
  conda run --prefix "$prefix" python -m pip install "${constraints[@]}" \
    'robomimic @ git+https://github.com/ARISE-Initiative/robomimic.git@8c0f8109becece637d80c3819effc48a920fcd7d' \
    'robosuite @ git+https://github.com/ARISE-Initiative/robosuite.git@c848ca848020d0c4ccdd10c5056bd06f2a195ba2'
fi
conda run --prefix "$prefix" python -m pip check
mkdir -p "${DPPO_PROJECT_DIR}/environment/resolved"
conda run --prefix "$prefix" python -m pip freeze > "${DPPO_PROJECT_DIR}/environment/resolved/${suite}-pip-freeze.txt"
echo "Created $prefix. Activate it with: conda activate '$prefix'"
echo 'For Gym, install the MuJoCo 2.1 binary using scripts/install_mujoco.sh.'
echo 'Compiler and OpenGL/GLEW/OSMesa system libraries must be supplied by cluster modules.'
echo "Then run: python scripts/preflight.py --suite $suite --require-cuda"
