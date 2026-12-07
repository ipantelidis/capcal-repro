#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source environment/activate.sh

model="${1:?model is required}"
query_args=()
if [[ "${2:-}" == --sample-250 ]]; then
  datasets=(dl19-qrels dl20-qrels dl21 dl22 dl23 covid-authors climate-fever-authors nfcorpus-authors arguana-authors fiqa)
  query_args=(--query-cap 250)
else
  datasets=(dl19-qrels covid-authors)
  if [[ -n "${2:-}" ]]; then
    query_args=(--limit "$2")
  fi
fi
task="${SLURM_ARRAY_TASK_ID:?submit this file as a Slurm array}"
if ((task < 0 || task >= 6 * ${#datasets[@]})); then
  echo "Task $task is outside this experiment's array" >&2
  exit 2
fi
dataset="${datasets[task % ${#datasets[@]}]}"
seed=$((task / ${#datasets[@]}))
args=(run --model "$model" --dataset "$dataset" "${query_args[@]}")
if ((seed > 0)); then
  args+=(--order-seed "$seed")
fi
python -m reproduction.experiments.capcal_order_study "${args[@]}"