#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
exec "${DPPO_PYTHON:-python}" "${DPPO_PROJECT_DIR}/scripts/experiment.py" "$@"
