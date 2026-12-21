# Per-dataset significance tests, Qwen3 sizes on TREC DL

Paired t-tests over queries for the Qwen3-0.6B, 1.7B, 4B and 8B runs of the size study with
the released decoding (`configs/experiments/size-bias.yaml`, variant `authors`). Each file
has, per dataset, base and CapCal nDCG@10, the difference with a bootstrap 95% CI, the
p-value, wins and losses, and `p_holm`, the Holm correction over the datasets **in that
file**. The report corrects over the ten datasets of Table 1; recompute `p_holm` from `p`
when combining files.

- `<model>_authors_authors`: pool scorer, DL19-DL23 with the full DL22/DL23 query sets
- `<model>_authors_exact`: pool scorer, the authors' query sets (`dl22-authors`, `dl23-authors`)
- `<model>_authors_standard`: full-qrels scorer on DL21-DL23, whose candidate lists are the
  same in both settings. These complete the standard-setting tests of Qwen3-1.7B and 4B in
  `../main_reproduction/significance/`; their means equal the rows of
  `../main_reproduction/aggregate/added_sizes_standard.csv`.

## Command

With the run folders under the git-ignored `results/runs/size-bias/`:

```bash
for m in qwen3-0.6b qwen3-1.7b qwen3-4b qwen3-8b; do
  python -m reproduction.evaluation.significance --runs size-bias --model $m --variant authors
done
```
