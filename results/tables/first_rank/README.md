# Which input position is ranked first

Qwen3-0.6B on TREC DL 2019-2023. The probability panels are the mean probability of each
identifier at the first decoding step, normalised over the 20 identifiers, from the traces of
all 308 queries in their original order. With real passages, position 1 is also BM25's top
candidate on DL21-DL23, so part of its probability reflects relevance. The figure shows three
of the panels (real, empty, code default); the paper-string and passage[1] panels are extra.
The shuffled panels count selections, not probabilities: ten shuffles of each of the 302
evaluated queries, base and CapCal (from the PSC runs, committed under
`results/tables/shuffled_position_bias/`).

## Command

Run from the repository root on `main`, with the run folders below under the git-ignored
`results/runs/`:

```bash
python -m reproduction.analysis.exports first_rank
```

## Files

- `first_rank.csv`: long format: one row per panel and input position (20 each), with the value, the number of queries and, for the shuffled panels, rankings
- `first_rank.pdf`: Figure: first-rank probability by input position
- `first_rank.png`: PNG of the same figure
- `runs.csv`: every run folder read: model, variant, dataset, queries, failed queries, GPU, GPU-hours of decoding and SBU (H100 at 192 SBU per GPU-hour; blank for other GPUs, whose rate the repository does not record)

## Inputs

- `results/runs/ablation-alpha/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl23}/norm-b10/seed42`
- `results/runs/table3/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl23}/empty/seed42`
- `results/runs/table3/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl23}/fixed-string-paper/seed42`
- `results/runs/table3/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl23}/passage1/seed42`

- ablation-alpha: 5 run folders, 0 failed queries, 2.2 GPU-hours of decoding; 5 runs on other or unrecorded GPUs have no SBU
- table3: 15 run folders, 0 failed queries, 6.7 GPU-hours of decoding; 15 runs on other or unrecorded GPUs have no SBU

Model loading is not included. Details per folder: `runs.csv`.

Committed exports read:

- `results/tables/shuffled_position_bias/qwen3-0.6b/{base,capcal}_{dl19-qrels,dl20-qrels,dl21,dl22-authors,dl23-authors}_counts.csv`
- `results/tables/shuffled_position_bias/qwen3-0.6b/{base,capcal}_summary.json`
