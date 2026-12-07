#!/usr/bin/env bash
#SBATCH --job-name=capcal-order-250-qwen3-0.6b
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --array=0-59%4
#SBATCH --output=logs/slurm/%x-%A_%a.out

set -euo pipefail
exec bash "$SLURM_SUBMIT_DIR/scripts/slurm/capcal_order_study_task.sh" qwen3-0.6b --sample-250
