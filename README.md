# capcal-repro

Reproducibility study of

> Hang Lv, Hongchao Gu, Ruiqing Yang, Liangyue Li, Zulong Chen, Defu Lian, Hao Wang, Enhong Chen.
> **Learning from Emptiness: De-biasing Listwise Rerankers with Content-Agnostic Probability Calibration.**
> ACL 2026 (short). [arXiv:2604.10150](https://arxiv.org/abs/2604.10150) ·
> [original code](https://github.com/USTC-StarTeam/CapCal)

CapCal estimates the position prior of a generative listwise reranker by prompting it
with placeholder passages, and subtracts that prior from the identifier probabilities
during constrained decoding. This repository runs the authors' original code, unchanged,
on candidate lists rebuilt exactly as their loaders build them, and evaluates every run
with both the authors' scorer and standard TREC evaluation.

Course project for *Information Retrieval 2* (MSc AI, University of Amsterdam, 2026–27).

## Status

| milestone | state |
|---|---|
| environment, data and model acquisition | done |
| adapter around the authors' code, faithfulness check | done |
| Table 1 (main results, three models, ten datasets) | done |
| Table 5 (comparison with PSC) | in progress |
| Table 6 (Zephyr and RankZephyr) | in progress |
| extension | planned |
| report (acmart, 10 pages) | planned |

## Table 1 results

nDCG@10 with the authors' scorer, adaptive calibration, averaged over the five TREC DL
sets (in-domain) and the five BEIR sets (out-of-domain). Paper values in parentheses.

| model | Base in-domain | CapCal in-domain | Base out-of-domain | CapCal out-of-domain |
|---|---|---|---|---|
| Qwen3-0.6B | .4935 (.4985) | .5517 (.5493) | .2968 (.2969) | .3441 (.3560) |
| Qwen3-8B | .6655 (.6675) | .6868 (.6870) | .4061 (.4061) | .4174 (.4177) |
| Qwen2.5-7B-Instruct | .6592 (.6603) | .6633 (.6623) | .3891 (.3950) | .4069 (.4157) |

- Both Qwen3 baselines equal the paper to four decimals on 6 of 10 datasets.
- CapCal improves the mean over the ten datasets for every model (paired t-test,
  p ≤ 0.011), and the gain shrinks with model size.
- With BM25 pools and standard evaluation the gains are about half as large, and
  Qwen2.5-7B is no longer significant.
- ArguAna's large gain depends on keeping each query's own document in the pool.

Per-dataset tables: `results/tables/table1-exact/` (authors' setup),
`results/tables/table1/` (standard setup), `results/tables/table1-significance/`.

### What "the authors' setup" means

| datasets | candidates (top 20 are reranked) |
|---|---|
| DL19, DL20 (`dl19-qrels`, `dl20-qrels`) | the first 20 judged passages of each query, in qrels file order: their loader finds no retrieval run |
| DL21 to DL23 (`dl21`, `dl22-authors`, `dl23-authors`) | official TREC BM25 top 100; DL22 and DL23 drop queries without a relevant passage in it |
| TREC-COVID, Climate-FEVER, NFCorpus, ArguAna (`*-authors`) | the pre-built BM25 files their loader reads; passage text is title, newline, text; NFCorpus drops queries without results; ArguAna keeps the query's own document |
| FiQA (`fiqa`) | our Pyserini BM25 pool, identical to their file |

Climate-FEVER, ArguAna and FiQA are sampled to 500 queries with `random.sample` after
seeding with 42, as their scripts do.

## Quick start (Snellius)

```bash
git clone --recurse-submodules https://github.com/ipantelidis/capcal-repro.git
cd capcal-repro
bash environment/setup_env.sh        # once: venv + editable install + lock file
source environment/activate.sh       # every session
pytest -m "not gpu and not data"
```

Large artefacts (candidate pools, qrels, model weights) are stored under `data/`, which is
git-ignored; their provenance and checksums are recorded in `data/MANIFEST.json`.
Compute nodes have no internet access, so run all downloads from a login node;
`environment/activate.sh` switches Hugging Face to offline mode inside jobs.

## Reproducing Table 1

```bash
# 1. data and models (login node; the DL19/DL20 pools also fetch the MS MARCO
#    passage collection through ir_datasets, about 1 GB plus a 13-minute index build)
repro-download all
repro-download candidates --datasets dl19-qrels dl20-qrels covid-authors \
    climate-fever-authors nfcorpus-authors arguana-authors

# 2. runs: one Slurm job per (model, dataset); finished runs are skipped
D="dl19-qrels dl20-qrels dl21 dl22 dl23 covid-authors climate-fever-authors nfcorpus-authors arguana-authors fiqa"
python scripts/slurm/submit_table1.py --models qwen3-0.6b --datasets $D --variants adaptive \
    --num-queries 500 --partition gpu_mig --seconds-per-query 36
python scripts/slurm/submit_table1.py --models qwen3-8b --datasets $D --variants adaptive \
    --num-queries 500 --seconds-per-query 40
python scripts/slurm/submit_table1.py --models qwen2.5-7b-instruct --datasets $D --variants adaptive \
    --num-queries 500 --seconds-per-query 31

# 3. after the jobs finish: DL22/DL23 query filters, tables, significance tests
python -m reproduction.experiments.derive_filtered
python -m reproduction.experiments.aggregate --experiment table1 --scorer pool \
    --datasets dl19-qrels dl20-qrels dl21 dl22-authors dl23-authors covid-authors \
    climate-fever-authors nfcorpus-authors arguana-authors fiqa --out results/tables/table1-exact
python -m reproduction.evaluation.significance --model qwen3-8b --variant adaptive
```

Add `--dry-run` to `submit_table1.py` to print the jobs and their time limits first.
Without `--datasets`, it runs the standard BM25 pools instead. The job scripts charge the
Slurm account in their `#SBATCH --account` line; change it to your own budget.
Expect about 1,300 SBU for Qwen3-0.6B on MIG and 3,000 to 4,200 SBU for each 7B/8B
model on H100.

## Design choices: Tables 3 and 4, alpha ablation

The authors' release fixes the placeholder, the identifiers and the alpha rule.
`src/reproduction/reranking/extended.py` subclasses their adaptive class and makes those
choices configurable (`experiment_type: extended` in an experiment config); with default
settings it returns exactly their rankings (`tests/test_extended.py`). Extended runs also
write `trace.jsonl.gz`: per decoding step P(d | x), P(d | x_empty), entropy and alpha.

| config | contents |
|---|---|
| `table3` | nine placeholders (fixed string, passage 1, empty, spaces / random tokens of fixed or passage length) |
| `table4` | alphabetical identifiers, plus numeric identifiers under the same scoring rule |
| `ablation-alpha` | fixed alpha, other betas, uncapped and raw-entropy alpha, single `[` scoring context |

```bash
D="dl19-qrels dl20-qrels dl21 dl22 dl23"
python scripts/slurm/submit_table1.py --experiment table3 --models qwen3-0.6b --datasets $D \
    --partition gpu_mig --seconds-per-query 36
python -m reproduction.experiments.derive_filtered --runs table3
python -m reproduction.experiments.aggregate --experiment table3 --scorer pool \
    --datasets dl19-qrels dl20-qrels dl21 dl22-authors dl23-authors
```

Their code scores identifiers after `[[` (it feeds `[` into the cache and again as the
scoring input) and assumes that numbers split into one token per digit; `extended` keeps
the former switchable (`double_bracket`) and refuses tokenizers that violate the latter
unless `id_scoring: sequence` is set.

## Repository layout

```
third_party/capcal_upstream/   authors' code, pinned submodule (commit 4dcba97), never modified
src/reproduction/
  data/                        dataset registry, downloads, loaders, the authors' candidate lists
  experiments/                 adapter around their code, runners, aggregation, filtered runs
  evaluation/                  pool and standard scorers, paired significance tests
configs/                       models (pinned revisions, Slurm resources) and experiments (one per table)
scripts/slurm/                 job scripts and submitters
tests/                         unit tests; `gpu` and `data` markers for the heavier ones
results/tables/                aggregated tables (raw runs under results/runs are git-ignored)
```

`docs/` holds the working notes and the reproduction log; it is git-ignored.
Configs never contain paths: locations are resolved from the environment by
`reproduction.paths`, and every run stores its resolved config in `manifest.json`.

## License

Our code is released under the MIT license (see `LICENSE`). The authors' code in
`third_party/capcal_upstream` is included as a submodule and has no license of its own.
