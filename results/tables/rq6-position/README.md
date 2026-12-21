# Controlled position test

FIRST, DebiasFirst and Zephyr-7B-beta on TREC DL 2019-2023 (`configs/experiments/rq6-position.yaml`).
For each query, one relevant passage (the highest-graded one in the BM25 top 100) and the 19
highest-ranked non-relevant judged passages in BM25 order; the relevant passage is moved
through input positions 1 to 20, which leaves 163 queries. Each model is read in a single
step (`reproduction.reranking.single_step`), with CapCal applied once to the identifier
distribution (`capcal-adaptive`: the authors' adaptive alpha; `capcal-fixed`: alpha = 2).

## Command

With the run folders under the git-ignored `results/runs/rq6-position/`:

```bash
python -m reproduction.experiments.eval_position_test
```

## Files

- `summary.csv`, `summary.md`: per model and method: mean nDCG@10 of the relevant passage over the 20 positions, the worst and best position, their gap (`spread`), a Friedman test over positions, and the difference to base with a paired t-test over queries
- `per_position.csv`: nDCG@10 per position with bootstrap 95% CI, the share ranked first and the mean output rank
- `../../figures/rq6-position/position_test.{pdf,png}`: the figure in the report's appendix; `position_test.json` holds the plotted values
