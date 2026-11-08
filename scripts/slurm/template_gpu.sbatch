#!/bin/bash
# Template for a single-GPU job on Snellius. Copy, adapt the resource lines and the
# command at the bottom; every experiment script sources environment/activate.sh so
# jobs run in exactly the same environment as the interactive shell.
#
# Submit:   sbatch scripts/slurm/template_gpu.sbatch
# Monitor:  squeue -u $USER   |   tail -f logs/slurm/<jobname>-<jobid>.out
#
#SBATCH --job-name=capcal
#SBATCH --account=gisr137992
#SBATCH --partition=gpu_a100          # gpu_a100 (40GB) | gpu_h100 (94GB) | gpu_mig (20GB slice, small models)
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/slurm
source environment/activate.sh

echo "job ${SLURM_JOB_ID} on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# ---- replace with the actual experiment command ----------------------------------
# python -m reproduction.experiments.run_rerank --config configs/experiments/example.yaml
echo "done, $(date)"
