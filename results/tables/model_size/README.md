# Position bias and CapCal gain per Qwen3 size

Qwen3-0.6B, 1.7B, 4B and 8B with the authors' prompt and adaptive alpha, each with the
released doubled bracket (`authors`) and with a single `[` (`single-bracket`). Gains: nDCG@10
over the 302 DL19-DL23 queries (pool scorer), bootstrap 95% CI, paired t-test with Holm
correction over the eight model/context pairs. These DL-only gains differ from the
ten-dataset gains in `gain_vs_size.json`. Bias: DL19 and DL20 only (97 queries,
candidates in document-id order): share of rankings with input position 1 first (Wilson
95% CI) and total variation of P(output rank | input position); random rankings give
TV 0.176. Placeholder prior of [1] at the first step and the share of steps at
the alpha cap come from the traces of all 308 queries. In `size_bias_by_model`, the grey band
is 10.5 +/- 1.15, the 95% range of one position's mean rank under random rankings.

## Command

Run from the repository root on `main`, with the run folders below under the git-ignored
`results/runs/`:

```bash
python -m reproduction.analysis.exports model_size
```

## Files

- `size_bias.json`: everything behind the tables and both figures, per model and context
- `size_bias_summary.csv`: one row per model and context: nDCG@10 base and CapCal, gain with CI, p and Holm p; [1]-first share with Wilson CI and TV, base and CapCal; TV of random rankings; placeholder prior of [1]; share of steps at the alpha cap
- `size_bias_mean_rank.csv`: mean output rank of each input position, per model, context and system (the `authors` rows are plotted in `size_bias_by_model`)
- `model_size_gain.tex`: Table: CapCal gain per size and scoring context
- `model_size_bias.tex`: Table: position bias per size and scoring context
- `gain_vs_size.json`: not written by this command: ten-dataset gains from `python scripts/plots/gain_vs_size.py`
- `size_bias.pdf`: Figure: (a) gain, (b) [1] ranked first, (c) TV, per size
- `size_bias.png`: PNG of the same figure
- `size_bias_by_model.pdf`: Figure: mean output rank per input position, per size
- `size_bias_by_model.png`: PNG of the same figure
- `gain_vs_size.pdf`: not written by this command: `scripts/plots/gain_vs_size.py`
- `gain_vs_size.png`: PNG of the same figure
- `runs.csv`: every run folder read: model, variant, dataset, queries, failed queries, GPU, GPU-hours of decoding and SBU (H100 at 192 SBU per GPU-hour; blank for other GPUs, whose rate the repository does not record)

## Inputs

- `results/runs/size-bias/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/authors/seed42`
- `results/runs/size-bias/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/single-bracket/seed42`
- `results/runs/size-bias/qwen3-1.7b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/authors/seed42`
- `results/runs/size-bias/qwen3-1.7b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/single-bracket/seed42`
- `results/runs/size-bias/qwen3-4b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/authors/seed42`
- `results/runs/size-bias/qwen3-4b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/single-bracket/seed42`
- `results/runs/size-bias/qwen3-8b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/authors/seed42`
- `results/runs/size-bias/qwen3-8b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/single-bracket/seed42`

- size-bias: 56 run folders, 0 failed queries, 18.6 GPU-hours of decoding, 805 SBU on H100; 30 runs on other or unrecorded GPUs have no SBU

Model loading is not included. Details per folder: `runs.csv`.
