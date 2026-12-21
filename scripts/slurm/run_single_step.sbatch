#!/bin/bash
# Single-step ranking jobs for one model and one or more datasets (reproduction.experiments.run_single_step).
#
#   MODEL=first-zephyr-7b DATASET="dl19-qrels dl20-qrels" [VARIANTS="first-adaptive"] [EXTRA="--limit 5"] \
#   sbatch --partition=gpu_h100 --gpus=1 --mem=120G --cpus-per-task=16 --time=01:00:00 \
#          --export=ALL scripts/slurm/run_single_step.sbatch
#
#SBATCH --job-name=single-step
#SBATCH --account=gisr137992
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/slurm
source environment/activate.sh

: "${MODEL:?set MODEL (key of configs/models/<key>.yaml)}"
: "${DATASET:?set DATASET (key of the dataset registry)}"
EXPERIMENT="${EXPERIMENT:-rq6}"

echo "job ${SLURM_JOB_ID} on $(hostname) | $(date) | model=${MODEL} dataset=${DATASET} variants=${VARIANTS:-all} extra=${EXTRA:-}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

for ds in ${DATASET}; do  # DATASET may list several keys, run in sequence
  # shellcheck disable=SC2086  # VARIANTS and EXTRA are intentionally word-split
  python -m reproduction.experiments.run_single_step \
    --experiment "${EXPERIMENT}" --model "${MODEL}" --dataset "${ds}" \
    ${VARIANTS:+--variants ${VARIANTS}} ${EXTRA:-}
done

echo "finished | $(date)"
