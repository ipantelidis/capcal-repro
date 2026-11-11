#!/usr/bin/env bash
# Source this file (do not execute it) to get a working shell on Snellius:
#
#     source environment/activate.sh
#
# It loads the software modules the project is pinned to, activates the Python
# virtual environment and exports the environment variables that the code and
# the SLURM scripts rely on. Every job script sources this file too, so the
# interactive shell and the batch jobs always see the same environment.

# --- resolve repository root (works whether sourced from anywhere) ---------------
_CAPCAL_THIS="${BASH_SOURCE[0]:-$0}"
export CAPCAL_REPO_ROOT="$(cd -- "$(dirname -- "${_CAPCAL_THIS}")/.." && pwd)"
unset _CAPCAL_THIS

# --- software stack (Snellius 2025 toolchain) --------------------------------------
export CAPCAL_PYTHON_MODULE="${CAPCAL_PYTHON_MODULE:-Python/3.12.3-GCCcore-13.3.0}"
export CAPCAL_CUDA_MODULE="${CAPCAL_CUDA_MODULE:-CUDA/12.8.0}"
if command -v module >/dev/null 2>&1; then
  module purge >/dev/null 2>&1
  module load 2025 >/dev/null 2>&1
  module load "${CAPCAL_PYTHON_MODULE}" >/dev/null 2>&1
  # CUDA toolkit is only needed for custom kernels; torch wheels ship their own runtime.
  module load "${CAPCAL_CUDA_MODULE}" >/dev/null 2>&1 || true
fi

# --- virtual environment -------------------------------------------------------------
export CAPCAL_VENV="${CAPCAL_VENV:-${HOME}/venvs/capcal}"
if [[ -f "${CAPCAL_VENV}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${CAPCAL_VENV}/bin/activate"
else
  echo "[capcal] virtual environment not found at ${CAPCAL_VENV}; run environment/setup_env.sh" >&2
fi

# --- project paths -------------------------------------------------------------------
# Large, non-versioned artefacts live under CAPCAL_DATA_ROOT (default: <repo>/data,
# which is git-ignored). Override it to point at another filesystem if needed.
export CAPCAL_DATA_ROOT="${CAPCAL_DATA_ROOT:-${CAPCAL_REPO_ROOT}/data}"
export CAPCAL_RESULTS_ROOT="${CAPCAL_RESULTS_ROOT:-${CAPCAL_REPO_ROOT}/results}"
mkdir -p "${CAPCAL_DATA_ROOT}" "${CAPCAL_RESULTS_ROOT}"

# Hugging Face caches (models, hub datasets) and ir_datasets cache live next to the data.
export HF_HOME="${CAPCAL_DATA_ROOT}/hf"
export HF_HUB_DISABLE_TELEMETRY=1
export IR_DATASETS_HOME="${CAPCAL_DATA_ROOT}/ir_datasets"
export TOKENIZERS_PARALLELISM=false
# Offline by default inside batch jobs (compute nodes have restricted internet);
# set CAPCAL_ONLINE=1 to allow downloads from an interactive/login shell.
if [[ -z "${CAPCAL_ONLINE:-}" && -n "${SLURM_JOB_ID:-}" ]]; then
  export HF_HUB_OFFLINE=1
fi

# --- reproducibility knobs ------------------------------------------------------------
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

# Import this checkout's package, not the one the shared venv was installed from (worktrees).
export PYTHONPATH="${CAPCAL_REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

echo "[capcal] repo=${CAPCAL_REPO_ROOT} data=${CAPCAL_DATA_ROOT} python=$(command -v python)"
