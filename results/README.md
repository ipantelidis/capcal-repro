# Results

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
| Placeholder content and length | [placeholders](tables/placeholders/) | — |
| Identifier scoring | [identifiers](tables/identifiers/) | — |
| Calibration strength and brackets | [alpha_ablation](tables/alpha_ablation/) | [alpha_ablation](figures/alpha_ablation/) |
| Original-order first-rank diagnostic | [first_rank](tables/first_rank/) | [first_rank](figures/first_rank/) |
| Model-family bias | [family_bias](tables/family_bias/) | [family_bias](figures/family_bias/) |
| Trained rerankers | [trained_rerankers](tables/trained_rerankers/) | — |
| ArguAna accuracy by input position | [arguana_position_accuracy](tables/arguana_position_accuracy/) | [arguana_position_accuracy](figures/arguana_position_accuracy/) |
| Presentation chart snapshots | [source list](figures/presentation/sources.json) | [presentation](figures/presentation/) |

The [order-study coverage](tables/order_robustness/run_coverage.csv) records the
completion and successful-query counts for each model, dataset and candidate order.
The [snapshot metadata](tables/order_robustness/snapshot.json) records the export
time, source commit and job queue. The summary matches completed queries across
the usable models for each dataset. A dataset with an unfinished order remains
marked as unavailable for that model until all required orders are saved.
The completed comparison is also available as [Markdown](tables/order_robustness/comparison.md)
and [LaTeX](tables/order_robustness/comparison.tex).

The presentation charts retain the 12 December snapshot recorded in their source
list. Regenerate them with
`python scripts/plots/plot_capcal_figures.py --snapshot`.
The experiment directories above contain the current available exports.

Controlled-position and shuffle-prior exports are also available on
[`rq6-debiasfirst`](https://github.com/ipantelidis/capcal-repro/tree/3426c533bef5e9415dd030c121b3c49409c4a89b/results/tables).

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
their existing paths until those branches are integrated. For Overleaf, update any manually copied filenames or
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
