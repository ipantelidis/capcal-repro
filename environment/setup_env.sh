#!/usr/bin/env bash
# One-time environment setup on Snellius (run from a login node, which has internet):
#
#     bash environment/setup_env.sh                 # rebuild from environment/requirements.lock.txt
#     bash environment/setup_env.sh --refresh-lock  # resolve fresh versions and rewrite the lock file
#
# Creates the virtual environment inside the repository (.venv/, git-ignored), installs the
# pinned packages from the lock file and the project in editable mode. With --refresh-lock
# it resolves the dependencies of pyproject.toml anew and records the result in the lock file.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${CAPCAL_VENV:-${REPO_ROOT}/.venv}"
LOCK="${REPO_ROOT}/environment/requirements.lock.txt"
PYTHON_MODULE="${CAPCAL_PYTHON_MODULE:-Python/3.12.3-GCCcore-13.3.0}"
REFRESH_LOCK=0
[[ "${1:-}" == "--refresh-lock" ]] && REFRESH_LOCK=1

if command -v module >/dev/null 2>&1; then
  module purge
  module load 2025
  module load "${PYTHON_MODULE}"
fi

echo "[setup] python: $(command -v python) ($(python --version))"
if [[ ! -f "${VENV}/bin/activate" ]]; then
  echo "[setup] creating venv at ${VENV}"
  python -m venv "${VENV}"
fi
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

pip install --upgrade pip wheel setuptools
if [[ "${REFRESH_LOCK}" == "0" && -f "${LOCK}" ]]; then
  echo "[setup] installing pinned packages from ${LOCK}"
  pip install -r "${LOCK}"
  pip install --no-deps -e "${REPO_ROOT}"
else
  echo "[setup] resolving dependencies from pyproject.toml"
  pip install -e "${REPO_ROOT}[dev,upstream]"
  pip freeze --exclude-editable > "${LOCK}"
  echo "[setup] wrote ${LOCK}"
fi

python - <<'PY'
import torch, transformers
print(f"[setup] torch {torch.__version__} (CUDA build {torch.version.cuda}), "
      f"transformers {transformers.__version__}")
PY
echo "[setup] done. Use:  source environment/activate.sh"
