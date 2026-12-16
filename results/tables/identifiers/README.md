# Identifier format and scoring

Qwen3-0.6B, the authors' adaptive alpha, TREC DL 2019-2023 (302 queries, pool scorer).
Letters need a scoring rule the released code lacks, so we score the full label including the
closing bracket, P(label, "]"), and apply the same rule to numbers (`numeric-sequence`) to
separate the identifier alphabet from the scoring rule. The released rule for numbers adds the
closing bracket only for [1]-[9]. Paper values: Table 1 for numbers with the authors' rule,
Table 4 for letters. The letter rows on the `rq6-debiasfirst` branch are for FIRST and
DebiasFirst, not for Qwen3-0.6B.

## Command

Run from the repository root on `main`, with the run folders below under the git-ignored
`results/runs/`:

```bash
python -m reproduction.analysis.exports identifiers
```

## Files

- `identifiers.csv`: per identifier format, scoring rule and DL set (and the mean): base and CapCal nDCG@10, the gain and the paper's values where it reports them
- `identifier_ablation.tex`: Table: identifier format
- `runs.csv`: every run folder read: model, variant, dataset, queries, failed queries, GPU, GPU-hours of decoding and SBU (H100 at 192 SBU per GPU-hour; blank for other GPUs, whose rate the repository does not record)

## Inputs

- `results/runs/table4/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22-authors,dl23-authors}/alpha-ids/seed42`
- `results/runs/table4/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22-authors,dl23-authors}/numeric-sequence/seed42`

- table4: 10 run folders, 0 failed queries, 2.5 GPU-hours of decoding; 6 runs on other or unrecorded GPUs have no SBU

Model loading is not included. Details per folder: `runs.csv`.

Committed exports read:

- `results/tables/main_reproduction/pool_restricted/qwen3-0.6b_adaptive_pool_seed42.csv`
