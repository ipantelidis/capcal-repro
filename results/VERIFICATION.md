# Verification of the reported results

This file records how the numbers in the report were checked against the stored runs,
and which evidence is not in the repository. The checks below read stored run outputs
and exports. They do not rerun language-model inference.

## Where the verified results are

| Result | Files | How it was checked |
|---|---|---|
| Candidate-order robustness | [summary](tables/order_robustness/summary.csv), [coverage](tables/order_robustness/run_coverage.csv), [snapshot](tables/order_robustness/snapshot.json), [figures](figures/order_robustness/) | Recomputed from the raw query scores, rankings and candidate lists; source hashes verified |
| Added sizes (Qwen3-1.7B, 4B), standard setting, ten datasets | [long table](tables/main_reproduction/aggregate/added_sizes_standard.csv), [dataset-level statistics](tables/main_reproduction/aggregate/added_sizes_standard_summary.csv) | Combined from the aggregate exports; DL21-DL23 rows equal the means of the per-query runs |
| Added sizes, query-level tests | [six datasets](tables/main_reproduction/significance/), [DL21-DL23](tables/size-bias-significance/) | Paired t-tests on the per-query scores; FiQA missing (see below) |
| Calibration strength and bracket | [verification.json](tables/alpha_ablation/verification.json) | Recomputed from the beta = 5 and beta = 10 traces and per-query scores by `scripts/verify_alpha_bracket.py` |
| Shuffled-list bias, base against CapCal | [pooled and macro](tables/shuffled_position_bias/qwen3-0.6b/comparison.csv), [per dataset](tables/shuffled_position_bias/qwen3-0.6b/comparison_per_dataset.csv) | TV and first-position share recomputed from the count matrices; Kendall from the stored summaries |
| DL query sets | [query IDs, counts, filters and checksums](verification/query_cohorts.json) | Loaded from the stored candidate lists and qrels |
| Provenance of the combined tables | [sources](tables/main_reproduction/aggregate/consolidation_provenance.json) | Source commits and paths kept |

## Main findings of the checks

### Standard setting for the two added sizes

| Model | Base | CapCal | Mean gain | Paired p over the ten dataset means |
|---|---:|---:|---:|---:|
| Qwen3-1.7B | .3405 | .3569 | +.0164 | .032 |
| Qwen3-4B | .4136 | .4097 | -.0039 | .59 |

The six datasets that differ between the two settings were run separately. DL21-DL23 and
FiQA use the same candidate lists in both settings, so their standard-scorer rows come from
the main runs. The DL21-DL23 query-level tests in `tables/size-bias-significance/` read the
same runs and reproduce the committed means to 15 decimals. FiQA is present as a dataset
mean only: .1579 → .1601 for Qwen3-1.7B and .2268 → .2139 for Qwen3-4B. The complete
Qwen3-0.6B standard results use a fixed alpha = 2; its adaptive standard export is partial.

### Candidate-order runs

All 140 raw order-run folders were inspected. 136 have complete query coverage; four
Qwen2.5-7B ArguAna conditions miss the same query, so the comparison uses the same 249
ArguAna queries for every model and order. All 60 three-shuffle rows (30 model-dataset
pairs, two scorers) match a recalculation from the raw scores, and all 840 recorded
source-file hashes match the raw files. One Qwen3-8B FiQA run has a different repository
commit; its model, data, configuration and upstream fields agree, and the inference and
scoring code it used is unchanged (see `snapshot.json`).

| Model | DL gain, original → shuffled | BEIR gain, original → shuffled |
|---|---:|---:|
| Qwen3-0.6B | +.0576 → +.0708 | +.0523 → +.0253 |
| Qwen3-8B | +.0212 → +.0213 | +.0165 → +.0278 |
| Qwen2.5-7B | +.0038 → +.0064 | +.0141 → +.0131 |

Pool-scorer gains, each dataset weighted equally. The CSV holds both scorers.

### Query counts and bias

The filtered DL query set has 43+54+53+75+77 = **302** queries and is used for nDCG@10.
The full set has 43+54+53+76+82 = **308** queries and is used for trace diagnostics
(first-step probabilities, entropy, alpha).

For the 302 queries and ten shuffles each (3,020 rankings per system):

| System | TV, pooled | TV, mean of datasets | Position 1 ranked first | Kendall |
|---|---:|---:|---:|---:|
| Random rankings | .0315 | .0722 | 5% | .50 |
| Released code, no calibration | .4648 | .4696 | 92.2% | .477 |
| Released code, CapCal | .2586 | .2679 | 36.5% | .433 |

The report uses the mean over datasets (.47 → .27, random .07). Do not combine a pooled
TV with the macro reference or the other way round. The full-label (`sequence-ids`) run
covers DL19 only; compare it with the DL19 rows of `comparison_per_dataset.csv`.

### Calibration strength and scoring context

From `tables/alpha_ablation/verification.json`:

- The released rule, min(5 H / log N, 2), is at its cap in 5,800 of 5,852 decoding steps
  (99.1%). Replaying its traces with a fixed alpha = 2 gives the same ranking for 305 of
  308 queries.
- The beta = 10 run applies alpha = 2 at every step, so it is a fixed alpha = 2 run. Its
  nDCG@10 equals the fixed alpha = 2 Table 1 export on every dataset, and the p-value
  taken from it is the test of that run.
- With beta = 5 on both sides, the doubled bracket gains +.058 (p < .001), a single
  bracket +.012 (p = .14), and the difference of .046 is significant (p < .001).

## Evidence not in the repository

| Gap | Effect on the report |
|---|---|
| FiQA per-query scores for Qwen3-1.7B and 4B, standard setting | The FiQA mean is reported; its per-dataset test is missing (n/a in the per-dataset appendix table). |
| Raw run folders (`results/runs/`: per-query scores, rankings, traces) | Not committed because of their size. The team keeps them; the exports name the run folder each number comes from. |
| Per-query shuffle records of the PSC and bias runs | TV and first-position share are verified from the count matrices; Kendall and the exact pairing of queries and permutations are not recomputed. |

## Regeneration

```bash
python scripts/export_verified_results.py     # added-size standard tables, bias comparisons
python scripts/verify_alpha_bracket.py        # needs results/runs/size-bias and ablation-alpha
```

`export_verified_results.py` needs numpy and scipy, checks that its inputs are complete
and unique, and runs no model.
