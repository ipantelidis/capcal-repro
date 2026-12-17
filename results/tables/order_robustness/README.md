# Candidate-order robustness

The summary and three model figures were regenerated from saved Snellius runs
on 17 December 2026 using the existing order-study exporter and 10,000 bootstrap
resamples per interval. The source checkout commit and job queue are recorded
in `snapshot.json`.

The export copied completed run files into a temporary snapshot and verified
their SHA-256 hashes before and after the copy. `run_coverage.csv` records those
hashes, the source paths and the successful-query counts for all 140 expected
conditions across the three models.

At this snapshot, 135 conditions completed every query. Four Qwen2.5-7B-Instruct
ArguAna conditions completed 249 of 250 queries each. Qwen3-8B completed 39 of
40 conditions, with the final FiQA shuffle still running.

The summary matches successful query IDs across the original and shuffled
conditions and the usable models. Thus the three-model ArguAna comparison has
249 paired queries per model. The unfinished Qwen3-8B FiQA comparison is marked
`incomplete_runs`. FiQA comparisons for the other two models remain available.

The main comparison uses shuffle seeds 1–3. The separate Qwen3-0.6B comparison
uses seeds 1–5. Both full-qrels and pool-restricted scorers are exported.
The [figures](../../figures/order_robustness/) show the main comparison with the
full-qrels scorer.

Generate a later export with the commands in the repository
[README](../../../README.md#candidate-order-robustness).
