#!/bin/bash
# Shuffled-list reading for the RQ6 prior, one model (reproduction.experiments.run_shuffle_prior).
#
#   MODEL=first-zephyr-7b [DATASETS="dl19 dl20"] [EXTRA="--limit 3"] \
#   sbatch --partition=gpu_h100 --gpus=1 --mem=120G --cpus-per-task=16 --time=01:00:00 \
#          --export=ALL scripts/slurm/run_shuffle_prior.sbatch
#
#SBATCH --job-name=shuffle-prior
#SBATCH --account=gisr137992
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/slurm
source environment/activate.sh

: "${MODEL:?set MODEL (key of configs/models/<key>.yaml)}"
EXPERIMENT="${EXPERIMENT:-rq6-prior}"

echo "job ${SLURM_JOB_ID} on $(hostname) | $(date) | model=${MODEL} datasets=${DATASETS:-config} extra=${EXTRA:-}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# shellcheck disable=SC2086  # DATASETS and EXTRA are intentionally word-split
python -m reproduction.experiments.run_shuffle_prior \
  --experiment "${EXPERIMENT}" --model "${MODEL}" \
  ${DATASETS:+--datasets ${DATASETS}} ${EXTRA:-}

echo "finished | $(date)"
