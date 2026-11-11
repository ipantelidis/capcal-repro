#!/bin/bash
# Generic single-GPU job that runs one Python command inside the project environment.
#
#   CMD="python -m reproduction.experiments.check_faithfulness --limit 10" \
#   sbatch --partition=gpu_a100 --gpus=1 --mem=40G --cpus-per-task=8 --time=01:00:00 \
#          --export=ALL scripts/slurm/python_job.sbatch
#
#SBATCH --job-name=pyjob
#SBATCH --account=gisr137992
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/slurm
source environment/activate.sh
: "${CMD:?set CMD to the command to run}"

echo "job ${SLURM_JOB_ID} on $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1
echo "+ ${CMD}"
eval "${CMD}"
echo "finished | $(date)"
