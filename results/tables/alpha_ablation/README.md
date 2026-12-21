# Calibration strength and bracket ablation

Qwen3-0.6B on TREC DL 2019-2023 (302 queries for nDCG@10, the authors' pool scorer and query
sets; traces from the full DL22/DL23 runs, 308 queries). `calibration_strength.csv` averages the five
dataset means, as Table 1 does; `bracket.csv` averages over the 302 queries, as
`bracket_ablation.tex` does, so its means differ slightly (base 49.64 against 49.35). Every row uses the code-default
placeholder. The fixed alpha = 2 and authors' rule rows are our Table 1 runs; their p-values
come from the ablation-alpha `norm-b10` run (beta = 10). Base is the uncalibrated ranking of
the same decoding; p is a paired t-test over the 302 queries.

## Checks on the beta = 5 runs

`verification.json` (written by `python scripts/verify_alpha_bracket.py`) checks the
claims above on the traces and per-query scores of the released rule itself (beta = 5,
the `size-bias` runs of Qwen3-0.6B):

- beta = 10 applies alpha = 2 at all 5,852 decoding steps, so `norm-b10` is a fixed
  alpha = 2 run; its nDCG@10 equals the fixed alpha = 2 Table 1 export on every dataset.
  The p-value of the fixed alpha = 2 row is therefore the test of that run.
- The released rule (beta = 5) is at its cap of 2 in 5,800 of 5,852 steps (99.1%).
  Replaying its traces with a fixed alpha = 2 gives the same ranking for 305 of 308 queries.
- On the beta = 5 run, CapCal against base gives p = 6.8e-8 (the table shows the
  beta = 10 value, 6.6e-8).
- Bracket, with beta = 5 on both sides: doubled `[[` gains +.058 (p < .001), a single `[`
  gains +.012 (p = .14), and the gains differ by .046 (p < .001, paired t-test over the
  302 queries). `bracket.csv` uses the beta = 10 run for the doubled bracket; its gain
  differs from the beta = 5 gain by less than .001.

## Command

Run from the repository root on `main`, with the run folders below under the git-ignored
`results/runs/`:

```bash
python -m reproduction.analysis.exports alpha_ablation
```

## Files

- `calibration_strength.csv`: one row per strength rule: mean alpha applied over all decoding steps, nDCG@10 per DL set and mean, difference to base and p; the last two rows are the single-bracket runs (difference and p against their own base)
- `alpha_saturation.json`: share of decoding steps where min(5 H / log N, 2) is at its cap (`steps`, `capped_steps`, `share_capped`), the normalised-entropy percentiles per step behind `alpha_saturation`, and the mean alpha per schedule
- `bracket.csv`: doubled `[[` (released code) against a single `[`: mean nDCG@10, difference, paired t-test and Wilcoxon p
- `top10_by_position.csv`: share of passages that reach the top 10, by relevance and input position group, for the three systems in `top10_by_position`
- `calibration_strength_ablation.tex`: Table: calibration strength (compact)
- `calibration_strength_ablation_full.tex`: Table: calibration strength per dataset
- `bracket_ablation.tex`: Table: effect of the scoring context
- `alpha_sweep.pdf`: Figure: nDCG@10 against the mean alpha applied (also `.png`)
- `alpha_sweep.png`: PNG of the same figure
- `alpha_saturation.pdf`: Figure: normalised entropy per decoding step against the cap threshold (also `.png`)
- `alpha_saturation.png`: PNG of the same figure
- `top10_by_position.pdf`: Figure: top-10 share by input position and relevance
- `top10_by_position.png`: PNG of the same figure
- `verification.json`: the beta = 5 checks above (not written by the command below; see `scripts/verify_alpha_bracket.py`)
- `runs.csv`: every run folder read: model, variant, dataset, queries, failed queries, GPU, GPU-hours of decoding and SBU (H100 at 192 SBU per GPU-hour; blank for other GPUs, whose rate the repository does not record)

## Inputs

- `results/runs/ablation-alpha/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/adaptive-single-bracket/seed42`
- `results/runs/ablation-alpha/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/fixed-0.5/seed42`
- `results/runs/ablation-alpha/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/fixed-1.0/seed42`
- `results/runs/ablation-alpha/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/fixed-3.0/seed42`
- `results/runs/ablation-alpha/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/norm-b10/seed42`
- `results/runs/ablation-alpha/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/norm-b2.5/seed42`
- `results/runs/ablation-alpha/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/norm-b5-nocap/seed42`
- `results/runs/ablation-alpha/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/raw-b0.5/seed42`
- `results/runs/ablation-alpha/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/raw-b1.0/seed42`

- ablation-alpha: 63 run folders, 0 failed queries, 19.7 GPU-hours of decoding; 45 runs on other or unrecorded GPUs have no SBU

Model loading is not included. Details per folder: `runs.csv`.

Committed exports read:

- `results/tables/main_reproduction/pool_restricted/qwen3-0.6b_{adaptive,fixed-2.0}_pool_seed42.csv`
