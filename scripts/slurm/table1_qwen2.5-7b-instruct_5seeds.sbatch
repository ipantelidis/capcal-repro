#!/usr/bin/env bash
#SBATCH --job-name=table1-qwen2.5-7b
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --mem=120G
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --array=0-49%3
#SBATCH --output=logs/slurm/%x-%A_%a.out
#SBATCH --error=logs/slurm/%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source environment/activate.sh

SEEDS=(1 2 3 4 5)
DATASETS=(
  dl19-qrels
  dl20-qrels
  dl21
  dl22
  dl23
  covid-authors
  climate-fever-authors
  nfcorpus-authors
  arguana-authors
  fiqa
)

task_id="${SLURM_ARRAY_TASK_ID:?submit this file as a Slurm array}"
seed_index=$((task_id / ${#DATASETS[@]}))
dataset_index=$((task_id % ${#DATASETS[@]}))
seed="${SEEDS[seed_index]}"
dataset="${DATASETS[dataset_index]}"

echo "model=qwen2.5-7b-instruct dataset=${dataset} seed=${seed}"
python -m reproduction.experiments.run_upstream \
  --experiment table1 \
  --model qwen2.5-7b-instruct \
  --dataset "${dataset}" \
  --variants adaptive \
  --num-queries 500 \
  --seed "${seed}"
