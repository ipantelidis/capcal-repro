# Results

Exported tables and figures for every experiment in the report. Each experiment folder under
`tables/` has a README that gives its setting, the command that writes it, its files and the
run folders it reads. [VERIFICATION.md](VERIFICATION.md) records how the reported numbers
were checked and which evidence is not in the repository.

| Experiment | Tables | Figures |
|---|---|---|
| Main reproduction, authors' setting | [main_reproduction/pool_restricted](tables/main_reproduction/pool_restricted/) | — |
| Main reproduction, both scorers and the standard setting | [main_reproduction/aggregate](tables/main_reproduction/aggregate/) | — |
| Main reproduction, significance tests | [main_reproduction/significance](tables/main_reproduction/significance/), [size-bias-significance](tables/size-bias-significance/) | — |
| Five query-sampling seeds | [query_sampling_seeds](tables/query_sampling_seeds/) | [query_sampling_seeds](figures/query_sampling_seeds/) |
| Candidate-order robustness | [order_robustness](tables/order_robustness/) | [order_robustness](figures/order_robustness/) |
| Permutation self-consistency (PSC) | [psc](tables/psc/) | — |
| Zephyr-7B-beta and RankZephyr, numeric identifiers | [zephyr_rerankers](tables/zephyr_rerankers/) | — |
| FIRST and DebiasFirst, full decoding and single step | [trained_rerankers](tables/trained_rerankers/) | — |
| Placeholder content and length | [placeholders](tables/placeholders/) | — |
| Identifier format and scoring | [identifiers](tables/identifiers/) | — |
| Calibration strength and scoring context | [alpha_ablation](tables/alpha_ablation/) | [alpha_ablation](figures/alpha_ablation/) |
| Position bias on shuffled lists | [shuffled_position_bias](tables/shuffled_position_bias/) | [shuffled_position_bias](figures/shuffled_position_bias/) |
| First-rank probability per input position | [first_rank](tables/first_rank/) | [first_rank](figures/first_rank/) |
| Controlled position test | [rq6-position](tables/rq6-position/) | [rq6-position](figures/rq6-position/) |
| Shuffle prior (extra, not in the report) | [rq6-prior](tables/rq6-prior/) | [rq6-prior](figures/rq6-prior/) |
| Model families | [family_bias](tables/family_bias/) | [family_bias](figures/family_bias/) |
| Model size | [model_size](tables/model_size/) | [model_size](figures/model_size/) |

Two things to read on every row of an export:

- **Setting and scorer.** `pool` is the scorer of the released code (ideal ranking from the
  20 candidates), `standard` is TREC evaluation with the full qrels. Dataset names ending in
  `-authors`, and `dl19-qrels`/`dl20-qrels`, are the candidate lists of the authors' loaders;
  the plain names are the standard BM25 lists. The aggregate folder holds both scorers, and
  a standard scorer on an authors' list is not the standard setting.
- **Query set.** DL22 and DL23 have 76 and 82 queries; the authors' filter keeps 75 and 77
  (`dl22-authors`, `dl23-authors`). nDCG@10 on DL19-DL23 therefore uses 302 queries, while
  trace diagnostics use all 308.

## Generating the exports

All commands run from the repository root and read the run folders under the git-ignored
`results/runs/`. They do not run a model.

```bash
python -m reproduction.experiments.aggregate --experiment table1 --scorer pool \
  --out results/tables/main_reproduction/pool_restricted
python -m reproduction.experiments.aggregate --experiment table1 --scorer standard
python -m reproduction.evaluation.significance --runs table1 --model qwen3-8b --variant adaptive
python -m reproduction.analysis.exports {placeholders,identifiers,alpha_ablation,first_rank,model_size,family_bias}
python scripts/plots/plot_order_robustness.py
python scripts/plots/gain_vs_size.py
python scripts/plots/shuffled_bias.py          # Figure 1 of the report, from the committed tables
python scripts/export_verified_results.py
python scripts/verify_alpha_bracket.py
```

The order-robustness, PSC, bias, controlled-position and shuffle-prior commands are in the
main [README](../README.md).

## Raw runs

`results/runs/` (git-ignored) holds one folder per run:
`<experiment>/<model>/<dataset>/<variant>/seed<seed>/` with `per_query.jsonl`,
`rankings.jsonl`, `metrics.json`, `manifest.json` (resolved config, model revision, data
checksums, code commits) and, for extended runs, `trace.jsonl.gz` with the per-step
probabilities, entropy and alpha. They are not committed because of their size.
