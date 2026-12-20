# Candidate-order robustness

The summary and three model figures were regenerated from saved Snellius runs
on 18 December 2026 (local time) using the existing order-study exporter and 10,000 bootstrap
resamples per interval. The source checkout commit and job queue are recorded
in `snapshot.json`.

The export copied completed run files into a temporary snapshot and verified
their SHA-256 hashes before and after the copy. `run_coverage.csv` records those
hashes, the source paths and the successful-query counts for all 140 expected
conditions across the three models.

At this snapshot, 136 conditions completed every query. Four Qwen2.5-7B-Instruct
ArguAna conditions completed 249 of 250 queries each. Qwen3-8B completed all
40 conditions with every query successful.

The summary matches successful query IDs across the original and shuffled
conditions and the usable models. Thus the three-model ArguAna comparison has
249 paired queries per model. FiQA has 250 matched queries per model.

The [readable comparison](comparison.md) and [Overleaf table source](comparison.tex)
contain per-dataset scores and gains for all three models, plus unweighted
ten-dataset macro means. The LaTeX source requires the `booktabs` package.

The main comparison uses shuffle seeds 1–3. The separate Qwen3-0.6B comparison
uses seeds 1–5. Both full-qrels and pool-restricted scorers are exported.
The [figures](../../figures/order_robustness/) show the main comparison with the
full-qrels scorer.

Generate a later export with the commands in the repository
[README](../../../README.md#candidate-order-robustness).

## FiQA provenance

The final Qwen3-8B FiQA shuffle records repository commit `163a182`, while its
other conditions record `3dc1021`. Model, dataset, experiment settings, upstream
commit and seed metadata agree. The order-study runner, upstream adapter,
query loader, metric code, utility code and model/experiment configurations
were checked across those commits. The executed `run_variant` and
`cached_revision` functions also match. Changes in the extended decoder and
the runner's command-line entry point concern paths outside this experiment.

The strict exporter checks repository-commit equality. For this export, the
temporary analysis copy of that one manifest uses the reference commit after
the compatibility check. `run_coverage.csv` records each original run commit
and original source-file hashes. `snapshot.json` records the compatibility
decision. A later regeneration with the strict exporter requires the same
compatibility check and temporary-manifest adjustment.

The nine non-FiQA dataset exports were retained after all six source-file
hashes per condition matched the preceding export. FiQA was recomputed for
all models. All three PNGs were regenerated from the completed summary.
