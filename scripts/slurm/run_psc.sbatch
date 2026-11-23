#!/bin/bash
# One (model, dataset) PSC job. Resources and the time limit are given on the command line:
#
#   DATASET=dl19-qrels [MODEL=qwen3-0.6b] [EXTRA="--limit 5"] sbatch --partition=gpu_mig \
#     --gpus=1 --mem=40G --cpus-per-task=8 --time=03:00:00 --export=ALL scripts/slurm/run_psc.sbatch
#
#SBATCH --job-name=psc
#SBATCH --account=gisr137992
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/slurm
# This worktree has no data of its own; it reads the data of the main checkout.
export CAPCAL_DATA_ROOT="${CAPCAL_DATA_ROOT:-${HOME}/capcal-repro/data}"
source environment/activate.sh

: "${DATASET:?set DATASET}"
MODEL="${MODEL:-qwen3-0.6b}"
echo "job ${SLURM_JOB_ID} on $(hostname) | $(date) | model=${MODEL} dataset=${DATASET} extra=${EXTRA:-}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# shellcheck disable=SC2086  # EXTRA is intentionally word-split
python -m reproduction.experiments.run_psc --model "${MODEL}" --dataset "${DATASET}" ${EXTRA:-}

echo "finished | $(date)"
