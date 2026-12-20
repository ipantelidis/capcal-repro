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

[Verification and missing evidence](../../../VERIFICATION.md) distinguishes complete
aggregate means from incomplete query-level significance records.

Regenerate consolidated added-size tables with `python scripts/export_verified_results.py`.
Do not fill unavailable significance tests from aggregate means.
