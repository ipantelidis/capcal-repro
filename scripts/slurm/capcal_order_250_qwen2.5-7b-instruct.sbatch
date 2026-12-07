#!/usr/bin/env bash
#SBATCH --job-name=capcal-order-250-qwen2.5-7b
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --mem=120G
#SBATCH --cpus-per-task=16
#SBATCH --time=05:00:00
#SBATCH --array=0-59%2
#SBATCH --output=logs/slurm/%x-%A_%a.out

set -euo pipefail
exec bash "$SLURM_SUBMIT_DIR/scripts/slurm/capcal_order_study_task.sh" qwen2.5-7b-instruct --sample-250