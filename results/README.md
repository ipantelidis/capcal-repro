# Results

**Verified status (20 December 2026):** see [consolidation and missing evidence](VERIFICATION.md).
The completed order study, complete added-size standard aggregates, and matched-coverage
bias comparisons are now on main. Query-level gaps remain explicit.

Export directories describe the experiment rather than a paper table or research-question
number. Config IDs (`table1`, `table5`, etc.) and existing saved-run paths are unchanged.
Result values and figure contents were preserved during the rename.

| Experiment | Tables and supporting data | Figures |
|---|---|---|
| Main reproduction: pool-restricted exports | [main_reproduction/pool_restricted](tables/main_reproduction/pool_restricted/) | — |
| Main reproduction: general aggregates | [main_reproduction/aggregate](tables/main_reproduction/aggregate/) | — |
| Main reproduction: significance tests | [main_reproduction/significance](tables/main_reproduction/significance/) | — |
| Five query-sampling seeds | [query_sampling_seeds](tables/query_sampling_seeds/) | [query_sampling_seeds](figures/query_sampling_seeds/) |
| Permutation self-consistency (PSC) | [psc](tables/psc/) | — |
| Zephyr and RankZephyr | [zephyr_rerankers](tables/zephyr_rerankers/) | — |
| Shuffled-list position bias | [shuffled_position_bias](tables/shuffled_position_bias/) | [shuffled_position_bias](figures/shuffled_position_bias/) |
| Model size | [model_size](tables/model_size/) | [model_size](figures/model_size/) |
| Candidate-order robustness | [order_robustness](tables/order_robustness/) | [order_robustness](figures/order_robustness/) |

The general aggregate directory includes both pool and full-qrels exports; read the scorer
in each filename. The five-seed summary uses full-qrels scoring on authors' pools, so its
directory does not imply standard BM25 inputs. Coverage limitations remain as documented
in [EXPERIMENTS.md](../EXPERIMENTS.md).

## Rename map

Paths below are relative to `results/`. Old exports remain available in Git history
(the pre-rename `main` commit is `3dc1021f624c6390a708e29723c66693ca405418`).

| Previous path | Current path |
|---|---|
| `tables/table1/` | `tables/main_reproduction/aggregate/` |
| `tables/table1-exact/` | `tables/main_reproduction/pool_restricted/` |
| `tables/table1-significance/` | `tables/main_reproduction/significance/` |
| `tables/table1-standard/table1_standard.csv` | `tables/query_sampling_seeds/summary.csv` |
| `figures/table1-standard/table1_standard*.svg` | `figures/query_sampling_seeds/query_sampling_seeds*.svg` |
| `tables/table5/` | `tables/psc/` |
| `tables/table6/` | `tables/zephyr_rerankers/` |
| `tables/rq3/<model>/*.{csv,json,md}` | `tables/shuffled_position_bias/<model>/` |
| `tables/rq3/<model>/*.{pdf,png}` | `figures/shuffled_position_bias/<model>/` |
| `figures/rq5/gain_vs_size.{pdf,png}` | `figures/model_size/gain_vs_size.{pdf,png}` |
| `figures/rq5/gain_vs_size.json` | `tables/model_size/gain_vs_size.json` |
| `tables/capcal_order_robustness.csv` | `tables/order_robustness/summary.csv` |

`figures/order_robustness/` already had a descriptive name. Model, dataset, method, scorer
and seed components of other filenames are retained. The analysis report generators now
also use descriptive asset names such as `placeholder_ablation` and `identifier_ablation`;
their Python module and config names have not changed.

This rename applies to `main`. Exports on `rq6-debiasfirst` and `bias-per-family` keep
their existing paths until those branches are integrated. Local ArguAna diagnostic files
are not published by this change. For Overleaf, update any manually copied filenames or
`\includegraphics` paths when replacing those assets.

## Generating exports

The existing commands still read the same run directories. Their default table outputs
now use the names above; explicit `--out` paths remain supported. For example:

```bash
python -m reproduction.experiments.aggregate --experiment table1 --scorer standard
python -m reproduction.experiments.aggregate --experiment table1 --scorer pool \
  --out results/tables/main_reproduction/pool_restricted
python -m reproduction.evaluation.significance --runs table1 --variant adaptive
python plot_order_robustness.py
```

Position-bias analysis writes tables and figures into their respective directories.
Its explicit `--out` option retains the previous behavior of placing both together in
the requested custom directory. The robustness plotters default to
`tables/order_robustness/summary.csv` and `figures/order_robustness/` under this directory;
explicit CSV and `--output-dir` arguments remain supported.

## Large run outputs

* `results/runs/` (git-ignored): one directory per run, including per-query scores and
  manifests. Do not rename these during export cleanup.
* `results/raw/` (git-ignored): outputs of the authors' code run through the adapter.
* `results/tables/` (versioned): generated CSV, Markdown, LaTeX and supporting JSON data.
* `results/figures/` (versioned): generated PDF, PNG and SVG figures.

Regenerate numeric exports from saved results rather than editing them by hand.
