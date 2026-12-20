# Calibration strength and bracket ablation

Qwen3-0.6B on TREC DL 2019-2023 (302 queries for nDCG@10, the authors' pool scorer and query
sets; traces from the full DL22/DL23 runs, 308 queries). `calibration_strength.csv` averages the five
dataset means, as Table 1 does; `bracket.csv` averages over the 302 queries, as
`bracket_ablation.tex` does, so its means differ slightly (base 49.64 against 49.35). Every row uses the code-default
placeholder. The fixed alpha = 2 and authors' rule rows are our Table 1 runs; their p-values
come from the ablation-alpha `norm-b10` run (beta = 10), whose rankings match the authors' rule
on 305 of 308 queries, because both sit at the cap of 2 almost everywhere. Base is the
uncalibrated ranking of the same decoding; p is a paired t-test over the 302 queries.

## Verification qualifications (20 December 2026)

The 305/308 agreement statement above refers to norm-b10 versus the authors' beta=5
rule; it is not a direct fixed-alpha=2 comparison verified in this consolidation.
The fixed-alpha=2 and adaptive row p-values are proxies from norm-b10 and must not be
presented as tests recomputed from those exact runs. Saturation is the beta=5 cap
criterion evaluated along beta=10 trajectories (5,800/5,852 eligible steps), not a direct
count from beta=5 traces. The doubled/single-bracket comparison uses beta=10/beta=5,
respectively, so it is not an exactly isolated bracket intervention. Original traces and
per-query ablation records were unavailable on the inspected IR2/GitHub sources.

See [remaining evidence and corrective actions](../../VERIFICATION.md). Numeric
exports are preserved; no missing p-values or raw records were invented.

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
