#!/usr/bin/env bash
# Install only the official legacy MuJoCo binary needed by d4rl / mujoco-py.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo 'Linux x86_64 only.' >&2; exit 2; }
target="${DPPO_PROJECT_DIR}/external/mujoco210"
[[ ! -e "$target" ]] || { echo "$target already exists; leaving it unchanged."; exit 0; }
archive="$(mktemp "${TMPDIR:-/tmp}/dppo-mujoco.XXXXXX")"
trap 'rm -f "$archive"' EXIT
curl --fail --location --retry 3 https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz -o "$archive"
tar -xzf "$archive" -C "${DPPO_PROJECT_DIR}/external"
mkdir -p "${DPPO_PROJECT_DIR}/environment/resolved"
sha256sum "$archive" > "${DPPO_PROJECT_DIR}/environment/resolved/mujoco210-download.sha256"
echo "Installed $target. Run: source scripts/paths.sh"
