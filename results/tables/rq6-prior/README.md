# Shuffle prior (extra experiment, not in the report)

FIRST, DebiasFirst and Zephyr-7B-beta read in a single step (`configs/experiments/rq6-prior.yaml`).
Instead of the placeholder prompt, the prior is estimated on real passages: every BM25
top-20 list is shuffled ten times, the identifier probabilities are averaged, and the prior
for one DL dataset is estimated on the other four (no relevance labels are used). The BEIR
sets use the prior from the DL shuffles. Two corrections are compared: CapCal's subtraction,
and division by the prior.

## Command

With the `rq6-exact` and `rq6-prior` run folders under the git-ignored `results/runs/`:

```bash
python -m reproduction.experiments.eval_shuffle_prior
```

## Files

- `summary.md`: all tables below in one file
- `priors.csv`: the placeholder and shuffle priors per model and letter
- `prior_bias.csv`: their total variation from uniform and their most likely letters
- `main_summary.csv`: pool nDCG@10 per correction, mean over the ten datasets, against base and against the placeholder prior, with the number of datasets significant after Holm
- `main_per_dataset.csv`: the same per dataset, with paired t-tests over queries
- `main_ablation.csv`: the same summary for the corrections at alpha 0.25, 0.5 and 1.0
- `position_summary.csv`, `position_per_position.csv`: the corrections on the controlled position test
- `../../figures/rq6-prior/`: the priors and the position test with these corrections
