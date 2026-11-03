#!/usr/bin/env bash
# One-time environment setup on Snellius (run from a login node, which has internet):
#
#     bash environment/setup_env.sh
#
# Creates the virtual environment, installs the project in editable mode together
# with its development extras, and records the exact resolved package versions in
# environment/requirements.lock.txt so the environment can be rebuilt bit-for-bit.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${CAPCAL_VENV:-${HOME}/venvs/capcal}"
PYTHON_MODULE="${CAPCAL_PYTHON_MODULE:-Python/3.12.3-GCCcore-13.3.0}"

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
pip install -e "${REPO_ROOT}[dev,upstream]"

pip freeze --exclude-editable > "${REPO_ROOT}/environment/requirements.lock.txt"
echo "[setup] wrote environment/requirements.lock.txt"

python - <<'PY'
import torch, transformers
print(f"[setup] torch {torch.__version__} (CUDA build {torch.version.cuda}), "
      f"transformers {transformers.__version__}")
PY
echo "[setup] done. Use:  source environment/activate.sh"
