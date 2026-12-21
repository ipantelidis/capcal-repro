# Main reproduction aggregate exports

The added Qwen3-1.7B and Qwen3-4B standard-protocol results now cover all ten datasets.
Use `added_sizes_standard.csv` for dataset rows, `added_sizes_standard_summary.csv` for
the macro means and paired tests over dataset means, or the per-model CSV/Markdown/LaTeX
tables. These are reconstructions from existing aggregate exports, not new inference.

`all_runs.csv` preserves the old aggregate records, incorporates the six-dataset exports
that had reappeared in `tables/table1/`, and adds the four standard-scorer datasets per
added model recovered from the pool-restricted all-runs export. Original source commit
and path information is in `consolidation_provenance.json`. The obsolete partial `table1/`
directory is removed; its original records remain in Git history.

Read `dataset`, `scorer`, `variant`, and `seed` on each row. A standard scorer on an
authors' pool is not the same experiment as standard BM25 inputs. Complete Qwen3-0.6B
standard evaluation uses fixed alpha=2; the adaptive export remains partial.

Query-level tests in the standard setting for the added sizes: six datasets in
`../significance/qwen3-{1.7b,4b}_adaptive_standard.csv`, DL21-DL23 in
`../../size-bias-significance/qwen3-{1.7b,4b}_authors_standard.csv` (the same runs; their
means equal the rows here). FiQA has no query-level test, because its per-query scores for
these two models are not in the repository. See [verification](../../../VERIFICATION.md).

Regenerate consolidated added-size tables with `python scripts/export_verified_results.py`.
Do not fill unavailable significance tests from aggregate means.
