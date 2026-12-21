# CapCal on trained rerankers (FIRST, DebiasFirst, Zephyr, RankZephyr)

`single_step/` and `full_decoding/` are the significance tables written by the commands
below (their default output folders are `results/tables/rq6-significance/` and
`results/tables/rq6-decoding-significance/`; the files were moved here unchanged). The run
folders are not in this repository.

nDCG@10 with the authors' pool scorer on TREC DL 2019-2023 (302 queries, DL22/DL23 the
authors' query sets). Each table has, per dataset, base and CapCal nDCG@10, the difference
with a bootstrap 95% CI, a paired t-test, wins and losses, and Holm-corrected p over the five
datasets. `.md` and `.csv` hold the same numbers.

## Files

- `single_step/<model>_<variant>_exact.{csv,md}`: ranking from the first identifier token,
  the reader of FIRST and DebiasFirst (`configs/experiments/rq6.yaml`), for
  `first-zephyr-7b`, `debiasfirst-zephyr-7b`, `zephyr-7b-beta` and `rank-zephyr-7b`, with a
  one-step CapCal on the letter distribution. The reader keeps the 30 most likely tokens;
  letters outside them get no score. Variants:
  - `first-adaptive`: the DebiasFirst prompt through the model's chat template, adaptive
    alpha (the main result: FIRST .7335 → .6153, DebiasFirst .7547 → .7150);
  - `first-fixed`: the same prompt, alpha = 2;
  - `capcal-adaptive`: the authors' RankLLM prompt with literal role tags and letter labels,
    adaptive alpha.
- `full_decoding/<model>_alpha-ids_exact.{csv,md}`: the authors' step-by-step decoder with
  letter identifiers (`configs/experiments/rq6-decoding.yaml`), for FIRST and DebiasFirst
  (FIRST .7402 → .7405, DebiasFirst .7526 → .7517).

The Table 6 reproduction of Zephyr-7B-beta and RankZephyr with the authors' decoder and
numeric identifiers is a different setting and stays in `../zephyr_rerankers/`.

## Command

With the `rq6` and `rq6-decoding` run folders under `results/runs/`:

```bash
for m in first-zephyr-7b debiasfirst-zephyr-7b zephyr-7b-beta rank-zephyr-7b; do
  for v in first-adaptive first-fixed capcal-adaptive; do
    python -m reproduction.evaluation.significance --runs rq6 --model $m --variant $v
  done
done
for m in first-zephyr-7b debiasfirst-zephyr-7b; do
  python -m reproduction.evaluation.significance --runs rq6-decoding --model $m --variant alpha-ids
done
```

These write `results/tables/rq6-significance/` and `results/tables/rq6-decoding-significance/`;
move their files to `single_step/` and `full_decoding/`.
