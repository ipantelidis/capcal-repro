# Verified result consolidation and remaining evidence gaps

Updated 20 December 2026. This is the current results status; older planning snapshots in
README/EXPERIMENTS should be read in light of this verification. This update concerns the
course artifact, not conference formatting. No language-model inference was rerun.

## Canonical locations

| Result | Current main-branch artifact | Evidence level |
|---|---|---|
| Completed order robustness | [summary](tables/order_robustness/summary.csv), [coverage](tables/order_robustness/run_coverage.csv), [snapshot](tables/order_robustness/snapshot.json), [figures](figures/order_robustness/) | Recomputed from raw IR2 query scores/rankings/candidate lists; source hashes verified |
| Added-size standard results, all ten datasets | [long table](tables/main_reproduction/aggregate/added_sizes_standard.csv), [dataset-level statistics](tables/main_reproduction/aggregate/added_sizes_standard_summary.csv), per-model CSV/Markdown/LaTeX in the same folder | Reconstructed from existing aggregate exports; not raw per-query reproduction |
| Baseline versus CapCal bias | [pooled/macro comparisons](tables/shuffled_position_bias/qwen3-0.6b/comparison.csv), [per-dataset comparison](tables/shuffled_position_bias/qwen3-0.6b/comparison_per_dataset.csv) | TV/top-1 recomputed from count matrices; Kendall from saved summaries |
| DL query cohorts | [exact query IDs, counts, filters and checksums](verification/query_cohorts.json) | Loaded from stored IR2 candidates and qrels, without inference |
| Consolidation provenance | [sources and verification scope](tables/main_reproduction/aggregate/consolidation_provenance.json) | Original source commits and paths retained |

## What was recovered

### Standard-protocol results for the two added sizes

The newer six-dataset exports had reappeared under `tables/table1/` after the descriptive
directory rename. They have been consolidated into `tables/main_reproduction/aggregate/`.
The original records are preserved in Git history at commit
`5f270fe80a77ab7226eec51e7ca8d14406596675`; there is no second active partial table.
DL21-DL23 and FiQA standard-scorer rows already existed in the all-runs export under
`pool_restricted/`. Read each row's scorer and candidate-pool name, not just its directory.

| Model | Base | CapCal | Mean gain | Paired p across ten dataset means |
|---|---:|---:|---:|---:|
| Qwen3-1.7B | .340542889 | .356895695 | +.016352805 | .032064951 |
| Qwen3-4B | .413589312 | .409730607 | -.003858705 | .594653167 |

FiQA is present at the aggregate level: .157918044 -> .160121299 for Qwen3-1.7B,
and .226816090 -> .213886046 for Qwen3-4B. This does not recover the query-level
distribution needed for a paired FiQA test or bootstrap CI. Existing significance files
remain partial and have not been filled with invented tests. Complete Qwen3-0.6B standard
results use fixed alpha=2; do not silently relabel them adaptive.

### Completed candidate-order runs

The final export was on `results/presentation-results` at
`074e9adc86c5d7613abb7e3814ade8f020cca530`, while main and the IR2 export were stale.
Its tables, figures, coverage manifest and snapshot are now together on main. This is a
scoped result transfer, not a merge of unrelated code from the extension branches.

All 140 raw order-run folders were inspected: 136 have complete query coverage and four
Qwen2.5/ArguAna conditions each miss the same query. The published common-seed comparison
uses the same 249 ArguAna queries across all models/orders. All 60 three-shuffle rows
(30 model/dataset combinations, two scorers) match raw-score recalculation. All 840
recorded source-file hashes match the current raw files.

The final Qwen3-8B FiQA seed3 run has a different repo commit. Relevant model/data/config/
upstream manifest fields agree; source inspection confirms the native upstream inference
and scoring path used here is unchanged. The compatibility note is in snapshot.json;
original raw manifests were not rewritten.

| Model | DL original -> shuffled gain | BEIR original -> shuffled gain |
|---|---:|---:|
| Qwen3-0.6B | +.057614 -> +.070799 | +.052274 -> +.025339 |
| Qwen3-8B | +.021248 -> +.021265 | +.016497 -> +.027755 |
| Qwen2.5-7B | +.003844 -> +.006421 | +.014094 -> +.013122 |

These are pool-scorer gains with equal dataset weighting. `comparison.md`/`.tex` and
the corresponding figures default to full-qrels scoring on authors' candidate pools.
The CSV contains both scorers; neither changes the retrieval inputs to standard BM25.

### Query counts and bias

The filtered DL cohort is 43+54+53+75+77 = **302** queries. The full cohort is
43+54+53+76+82 = **308**. Effectiveness uses the former; some first-step/entropy
diagnostics use full traces from the latter. The 308-trace diagnostic still uses
qrels-order DL19/DL20 lists, so it is not the complete standard-protocol experiment.

For 302 queries and ten shuffles each, the pooled bias comparison is:

| System | TV | First input position ranked first | Kendall |
|---|---:|---:|---:|
| Random-ranking reference | .031546 | 5% expected | .50 expected |
| Released baseline | .464768 | 92.2185% | .477194 |
| Released CapCal | .258642 | 36.5232% | .432594 |

The TV reduction is **44.35%**. The alternative equal-dataset mean gives TV
**.469601 -> .267928**, with random TV reference **.072212**. Both are legitimate;
do not combine pooled scores with the macro null. The full-label baseline covers
DL19 only and must be separated or compared with DL19-only released rows. The new
per-dataset CSV provides the released baseline and CapCal values for that comparison.

## What is still missing or needs correction

"Not found" below means absent from the authorized IR2 archive and the four inspected
GitHub branch trees, not proven lost from every collaborator's storage.

| Priority | Missing evidence / reporting problem | What closes it |
|---|---|---|
| P0 | Qwen3-1.7B/4B FiQA per-query scores/rankings unavailable | Export the 500 paired query records and run/model/data manifests for each. Dataset means already exist; do not rerun only to recover those means. |
| P0 | Added-size standard DL21-DL23 query-level tests cannot be regenerated from inspected artifacts; main's standard significance CSVs each cover only six datasets | Supply matching per-query standard scores for the remaining datasets, then regenerate complete ten-dataset significance/CI exports with an explicit correction family. |
| P0 | Alpha-ablation and bracket raw runs/traces unavailable | Recover `ablation-alpha/.../{per_query.jsonl,rankings.jsonl,trace.jsonl.gz,metrics.json,manifest.json}` and configs before certifying those exact tests. |
| P0 | Fixed-alpha=2 and beta=5 adaptive ablation rows borrow p-values from `norm-b10` | Recompute each p-value on its own paired query scores, or explicitly label the proxy. The numbers were not silently changed in this consolidation. |
| P0 | The reported 305/308 agreement belongs to beta=10 versus beta=5, not a direct fixed-alpha=2 comparison | Recover rankings and count the intended comparison on matched query IDs; otherwise correct/remove the exact claim. |
| P0 | 99.1% saturation is beta=5's cap criterion evaluated on beta=10 trajectories | Label this conditional diagnostic or export actual beta=5 traces and recount. Existing JSON reports 5,800/5,852 eligible steps across 308 queries. |
| P0 | Doubled-bracket comparator uses beta=10 while single-bracket uses beta=5 | Label the substitution; for a bracket-only effect, use matched beta=5 conditions and test the difference in gains. |
| P1 | Baseline/CapCal `shuffles.jsonl` files unavailable | Export query IDs, permutations, preferences and manifests for both on the same 302 queries/ten shuffles. Count matrices verify TV/top-1 but not exact query pairing, Kendall recomputation, or query-cluster bootstrap CIs. |
| P1 | Family/size/placeholder/PSC diagnostic source runs are not all available in IR2 or GitHub | Collect their raw scores/traces/manifests in a shareable archive, linked by checksum. Existing summaries are not proof those runs are absent elsewhere. |
| P1 | Raw order runs exist on IR2 but are git-ignored | For an externally reproducible artifact, publish an appropriate archive or documented access path with the existing checksums; they are not missing experiment results. |

The nine available per-dataset p-values printed for each added size in the draft cannot
all be independently certified from the six-dataset standard significance exports.
The paired tests over ten **dataset means** above are separately verified and remain valid
as those specific tests; they are not substitutes for query-level tests.

Broader experiments such as a controlled Qwen3 position intervention are optional ways
to strengthen the mechanism claim. They are distinct from the missing artifacts needed
to substantiate already reported results. Recover existing records before scheduling new
inference; if records cannot be recovered, narrow the claim or explicitly mark its limits.

## Regeneration and validation

```bash
python scripts/export_verified_results.py
```

This regenerates the added-size standard tables and pooled/macro bias CSVs from the
consolidated all-runs export and existing bias matrices/summaries. It requires numpy and
scipy, checks complete/unique inputs, and runs no models. A full environment plus raw
records is still needed for the original inference pipelines.

The order-study CSV is the already verified completed branch export. Regenerating it
from raw runs uses the existing exporter and its documented commit-compatibility step;
this consolidation preserves that source export rather than altering manifests.

Scope of checks: raw order coverage, candidate identities and permutations, paired query
sets, stored-score/metric agreement, 60 comparison rows and 840 hashes; independent
aggregate-statistic recalculation; loader query cohorts; bias count-matrix arithmetic;
and source-code provenance of the alpha diagnostics. Language-model inference and the
evaluation implementation itself were not independently rerun.
