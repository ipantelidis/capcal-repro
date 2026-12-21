# Shuffled position bias: verified comparisons

`comparison.csv` contains the released baseline and CapCal on the five-DL 302-query
cohort (ten shuffles, 3,020 rankings each), using two clearly separated aggregations.
`comparison_per_dataset.csv` gives the five component datasets for both systems.

- Pooled TV: .464768 -> .258642; random-reference TV .031546.
- Equal-dataset mean TV: .469601 -> .267928; mean random-reference TV .072212.
- Pooled first-position selection: 92.2185% -> 36.5232%.

TV and first-position rates are recomputed from existing 20x20 count matrices. Kendall
values are aggregated from stored summaries, not recomputed from raw shuffles. The
per-query shuffle records are not in this repository, so the exact pairing of queries and
permutations is not re-verified here.

`sequence-ids_*` covers **DL19 only**; do not substitute that row for the released
five-DL baseline. Compare it with the DL19 rows of `comparison_per_dataset.csv`.

Regenerate these comparisons using `python scripts/export_verified_results.py`.
`python scripts/plots/shuffled_bias.py` draws Figure 1 of the report from the `*_summary.json`
files (`../../../figures/shuffled_position_bias/qwen3-0.6b/mean_rank_panels.*`).
See [verification](../../../VERIFICATION.md).
