# Placeholder content and length

Qwen3-0.6B, the authors' adaptive alpha, TREC DL 2019-2023 (302 queries, pool scorer).
`fixed-string` is our Table 1 run, which uses the released code's string ("This is a
placeholder passage for bias testing"); `fixed-string-paper` uses the paper's "This is a
placeholder". As in `placeholder_ablation.tex`, the paper's "Fixed String" row is set beside
the code-default run, and `fixed-string-paper` has no paper value. Lengths are counted in
tokens and random placeholders use random word tokens; the paper specifies neither.

## Command

Run from the repository root on `main`, with the run folders below under the git-ignored
`results/runs/`:

```bash
python -m reproduction.analysis.exports placeholders
```

## Files

- `placeholders.csv`: per placeholder and DL set (and the mean): base and CapCal nDCG@10, the gain, and the paper's base and CapCal values where it reports them
- `placeholder_ablation.tex`: Table: placeholder content and length
- `runs.csv`: every run folder read: model, variant, dataset, queries, failed queries, GPU, GPU-hours of decoding and SBU (H100 at 192 SBU per GPU-hour; blank for other GPUs, whose rate the repository does not record)

## Inputs

- `results/runs/table3/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22-authors,dl23-authors}/empty/seed42`
- `results/runs/table3/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22-authors,dl23-authors}/fixed-string-paper/seed42`
- `results/runs/table3/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22-authors,dl23-authors}/passage1/seed42`
- `results/runs/table3/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22-authors,dl23-authors}/random-len1/seed42`
- `results/runs/table3/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22-authors,dl23-authors}/random-x20/seed42`
- `results/runs/table3/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22-authors,dl23-authors}/space-len1/seed42`
- `results/runs/table3/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22-authors,dl23-authors}/space-leni/seed42`
- `results/runs/table3/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22-authors,dl23-authors}/space-x20/seed42`

- table3: 40 run folders, 0 failed queries, 8.7 GPU-hours of decoding; 24 runs on other or unrecorded GPUs have no SBU

Model loading is not included. Details per folder: `runs.csv`.

Committed exports read:

- `results/tables/main_reproduction/pool_restricted/qwen3-0.6b_adaptive_pool_seed42.csv`
