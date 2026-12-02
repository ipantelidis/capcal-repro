#!/bin/bash
# One (model, dataset) reranking job with the authors' code via reproduction.experiments.run_upstream.
#
# Resources differ per model, so partition/gpus/mem/cpus/time are given on the command line
# (scripts/slurm/submit_table1.py does this from configs/models/*.yaml). Parameters come
# from environment variables:
#
#   MODEL=qwen3-0.6b DATASET=covid [VARIANTS="fixed-1.5 adaptive"] [EXTRA="--limit 5"] \
#   sbatch --partition=gpu_a100 --gpus=1 --mem=40G --cpus-per-task=8 --time=01:00:00 \
#          --export=ALL scripts/slurm/run_upstream.sbatch
#
#SBATCH --job-name=upstream
#SBATCH --account=gisr137992
# Defaults; options on the sbatch command line (as submit_table1.py passes them) override these.
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/slurm
source environment/activate.sh

: "${MODEL:?set MODEL (key of configs/models/<key>.yaml)}"
: "${DATASET:?set DATASET (key of the dataset registry)}"
EXPERIMENT="${EXPERIMENT:-table1}"

echo "job ${SLURM_JOB_ID} on $(hostname) | $(date) | model=${MODEL} dataset=${DATASET} variants=${VARIANTS:-all} extra=${EXTRA:-}"
echo "allocated: partition=${SLURM_JOB_PARTITION:-?} gpus=${SLURM_GPUS:-${SLURM_GPUS_ON_NODE:-?}} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# shellcheck disable=SC2086  # VARIANTS and EXTRA are intentionally word-split
python -m reproduction.experiments.run_upstream \
  --experiment "${EXPERIMENT}" --model "${MODEL}" --dataset "${DATASET}" \
  ${VARIANTS:+--variants ${VARIANTS}} ${EXTRA:-}

echo "finished | $(date)"
