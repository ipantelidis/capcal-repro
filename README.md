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
| model size: Qwen3-1.7B and Qwen3-4B added to Table 1 (not in the paper) | done |
| Table 5 (comparison with PSC) | done |
| Table 6 (Zephyr and RankZephyr) | done; the rerank-trained Qwen3-0.6B row is not reproducible |
| extension | planned |
| report (acmart, 10 pages) | planned |

## Table 1 results

nDCG@10 with the authors' scorer, adaptive calibration, averaged over the five TREC DL
sets (in-domain) and the five BEIR sets (out-of-domain). Paper values in parentheses.

| model | Base in-domain | CapCal in-domain | Base out-of-domain | CapCal out-of-domain |
|---|---|---|---|---|
| Qwen3-0.6B | .4935 (.4985) | .5517 (.5493) | .2968 (.2969) | .3441 (.3560) |
| Qwen3-1.7B | .5552 | .5890 | .3420 | .3528 |
| Qwen3-4B | .6900 | .6914 | .4346 | .4114 |
| Qwen3-8B | .6655 (.6675) | .6868 (.6870) | .4061 (.4061) | .4174 (.4177) |
| Qwen2.5-7B-Instruct | .6592 (.6603) | .6633 (.6623) | .3891 (.3950) | .4069 (.4157) |

- Both Qwen3 baselines equal the paper to four decimals on 6 of 10 datasets.
- CapCal improves the mean over the ten datasets for every model (paired t-test,
  p ≤ 0.011), and the gain shrinks with model size.
- With BM25 pools and standard evaluation the gains are about half as large, and
  Qwen2.5-7B is no longer significant.
- ArguAna's large gain depends on keeping each query's own document in the pool.
- Qwen3-1.7B and Qwen3-4B are our additions; the paper reports only 0.6B and 8B.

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

## Model size

The paper's claim that "the gain shrinks with model size" rests on two Qwen3 sizes. Adding
Qwen3-1.7B and Qwen3-4B shows that it does not shrink smoothly:

| model | mean gain over ten datasets | 95% interval | p |
|---|---|---|---|
| Qwen3-0.6B | +0.053 | +0.033 to +0.075 | 0.001 |
| Qwen3-1.7B | +0.022 | +0.008 to +0.036 | 0.015 |
| Qwen3-4B | -0.011 | -0.025 to +0.001 | 0.15 |
| Qwen3-8B | +0.016 | +0.010 to +0.024 | 0.002 |

![CapCal gain by Qwen3 model size](results/figures/rq5/gain_vs_size.png)

- Qwen3-4B is the strongest baseline of the four, above 8B on both averages, and CapCal does
  not help it: no gain in-domain, -0.023 out-of-domain, significant only on ArguAna (-0.059).
- The authors' released fixed-strength script for Qwen3-4B sets the calibration strength to 0.
- Qwen3-1.7B runs on MIG ran out of memory on long ArguAna prompts; ArguAna and NFCorpus for
  1.7B were rerun on H100 with no failed queries.

Figure: `python scripts/plots/gain_vs_size.py` (reads the runs, writes `results/figures/rq5/`).

## Table 5 results

Qwen3-0.6B, nDCG@10 with the authors' scorer. PSC (permutation self-consistency) reranks 10
shuffles of each candidate list and aggregates them; the paper reports CapCal ahead of PSC
on 9 of 10 datasets.

| dataset | paper PSC | our PSC (Borda) | our CapCal | paper CapCal |
|---|---|---|---|---|
| DL19 | .5382 | .5962 | .5511 | .5454 |
| DL20 | .4074 | .4472 | .4219 | .4126 |
| DL21 | .6937 | .7041 | .6567 | .6666 |
| DL22 | .5246 | .5675 | .5549 | .5457 |
| DL23 | .5264 | .5585 | .5737 | .5762 |
| TREC-COVID | .5842 | .6575 | .6337 | .6400 |
| Climate-FEVER | .1892 | .2038 | .1997 | .2086 |
| NFCorpus | .4047 | .3789 | .4324 | .4504 |
| ArguAna | .1910 | .1882 | .2361 | .2448 |
| FiQA | .1637 | .1730 | .2187 | .2364 |

- CapCal and PSC tie on average: CapCal minus PSC is +0.0004 over the ten datasets
  (paired t-test, p = 0.98). PSC leads on 6 datasets; after Holm correction CapCal is
  significantly better only on NFCorpus, ArguAna and FiQA.
- PSC's mean gain over Base (+0.052, p = 0.012) equals CapCal's, at ten reranking passes per
  query instead of two.
- The paper does not describe its PSC setup. Ours decodes each shuffle with the authors'
  constrained Base decoding and stores every ranking, so the aggregation can be swapped
  offline: Borda is the main method, reciprocal rank fusion and Kemeny are reported too.

Tables, including the per-dataset significance tests: `results/tables/table5/`.

## Table 6 results

Zephyr-7B-beta and RankZephyr on TREC DL 2019-2023, adaptive calibration, nDCG@10 with the
authors' scorer, averaged over the five sets. Paper values in parentheses.

| model | Base | CapCal |
|---|---|---|
| Zephyr-7B-beta | .4836 (.4835) | .5128 (.5060) |
| RankZephyr | .7591 (.7570) | .7545 (.7530) |

- The paper's conclusion reproduces: calibration helps the untrained model (+.029, paper +.023)
  and slightly hurts RankZephyr, which was fine-tuned on permuted inputs (-.005, paper -.004).
- The released decoder cannot score identifiers with these tokenizers, which write "1" as a
  space token followed by the digit; every digit then maps to the space token and all
  candidates score zero. `strip_digit_space_tokens` removes that token from the identifier
  table before decoding (enabled per model config). The authors do not describe their fix.
- The rerank-trained Qwen3-0.6B row of Table 6 cannot be reproduced: neither the weights nor
  the training recipe were released. The untrained Qwen3-0.6B row is the Table 1 run.

Tables: `results/tables/table6/`.

## Quick start (Snellius)

```bash
git clone --recurse-submodules https://github.com/ipantelidis/capcal-repro.git
cd capcal-repro
bash environment/setup_env.sh        # once: .venv/ in the repo, pinned packages from the lock file
source environment/activate.sh       # every session
pytest -m "not gpu and not data"
```

The virtual environment lives in `.venv/` (git-ignored). A second checkout, for example a git
worktree, can reuse it with `export CAPCAL_VENV=/path/to/capcal-repro/.venv` before sourcing
`environment/activate.sh`.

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

# Five seeds across all ten datasets for each Qwen model reported in the paper.
# Each array has 50 tasks (10 datasets x 5 seeds), capped at 3 concurrent tasks.
mkdir -p logs/slurm
sbatch scripts/slurm/table1_qwen3-0.6b_5seeds.sbatch
sbatch scripts/slurm/table1_qwen3-8b_5seeds.sbatch
sbatch scripts/slurm/table1_qwen2.5-7b-instruct_5seeds.sbatch

# 3. after the jobs finish: DL22/DL23 query filters, tables, significance tests
python -m reproduction.experiments.derive_filtered
for seed in 1 2 3 4 5; do
  python -m reproduction.experiments.aggregate --experiment table1 --scorer pool --seed "$seed" \
      --datasets dl19-qrels dl20-qrels dl21 dl22-authors dl23-authors covid-authors \
      climate-fever-authors nfcorpus-authors arguana-authors fiqa --out results/tables/table1-exact
done
python -m reproduction.evaluation.significance --model qwen3-8b --variant adaptive
```

For Qwen3-1.7B use `--partition gpu_mig --seconds-per-query 45`, but run ArguAna on H100: its
prompts exceed the 20 GB of a MIG slice. Qwen3-4B needs H100 (`--seconds-per-query 35`).

Add `--dry-run` to `submit_table1.py` to print the jobs and their time limits first.
Without `--datasets`, it runs the standard BM25 pools instead. The job scripts charge the
Slurm account in their `#SBATCH --account` line; change it to your own budget.
Expect about 1,300 SBU for Qwen3-0.6B on MIG and 3,000 to 4,200 SBU for each 7B/8B
model on H100.

## Reproducing Table 5

PSC needs Base and CapCal from the Table 1 runs of Qwen3-0.6B (adaptive), on the same queries.

```bash
# runs: one Slurm job per dataset, 10 shuffles per query; finished queries are kept on restart
for d in dl19-qrels dl20-qrels dl21 dl22-authors dl23-authors covid-authors \
         climate-fever-authors nfcorpus-authors arguana-authors fiqa; do
  DATASET=$d sbatch --job-name=table5-psc-$d --partition=gpu_mig --gpus=1 --mem=40G \
      --cpus-per-task=8 --time=32:00:00 --export=ALL scripts/slurm/run_psc.sbatch
done

# after the jobs finish: aggregation, comparison with the paper, significance tests
python -m reproduction.experiments.eval_psc
python -m reproduction.experiments.table5_report --capcal-runs results/runs/table1
```

Use shorter time limits for the TREC DL sets (about 90 s per query on MIG). Expect about
3,900 SBU for all ten datasets. `table5_report` refuses to run if PSC and the Table 1 runs
do not cover exactly the same queries.

## Reproducing Table 6

```bash
repro-download models --models zephyr-7b-beta rank-zephyr-7b   # 14.5 GB each
D="dl19-qrels dl20-qrels dl21 dl22-authors dl23-authors"
python scripts/slurm/submit_table1.py --experiment table6 --models zephyr-7b-beta rank-zephyr-7b \
    --datasets $D --variants adaptive --seconds-per-query 25
python -m reproduction.experiments.derive_filtered --runs table6
python -m reproduction.experiments.aggregate --experiment table6 --scorer pool --datasets $D \
    --out results/tables/table6
```

Both models run at fp32 on H100 at about 21 s per query; the ten jobs cost about 750 SBU.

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

## Position bias, measured (RQ3)

The paper illustrates position bias but never measures it. `reproduction.analysis.position_bias`
measures it on shuffled candidate lists: with the input order randomised, a passage's input
position carries no information about its relevance, so any dependence of its output rank on
that position is bias. The input is the stored rankings of `run_psc` (10 shuffles per query).

| measure | meaning | no bias |
|---|---|---|
| TV | total variation of P(output rank \| input position) from uniform, with a permutation null | about 0.01 |
| Kendall | permutation sensitivity: Kendall tau distance between the outputs for two shuffles of one query | 0 |
| top-1 from position 1 | how often the passage shown first is ranked first | 0.05 |

Qwen3-0.6B on DL19 to DL23, same shuffles for both rankers:

| ranker | TV | Kendall | top-1 from position 1 |
|---|---|---|---|
| Base (their decoding) | 0.47 | 0.48 | 0.92 |
| CapCal (adaptive) | 0.26 | 0.43 | 0.36 |

Calibration removes about half of the measured bias and the "[1] first" effect, but two shuffles of
the same query still disagree on 43% of passage pairs. With their identifier scoring the bias forms
blocks ([1], then [10]-[20], then [2]-[9]) because the closing bracket is scored for one-digit
identifiers only; the `sequence-ids` variant scores it for all identifiers and leaves a smooth
primacy bias of the same strength.

```bash
for d in dl19-qrels dl20-qrels dl21 dl22-authors dl23-authors; do
  DATASET=$d EXTRA="--variant capcal" sbatch --job-name=rq3-capcal-$d --partition=gpu_mig \
      --gpus=1 --mem=40G --cpus-per-task=8 --time=08:00:00 --export=ALL scripts/slurm/run_psc.sbatch
done
python -m reproduction.analysis.position_bias --shuffles-root results/runs/table5                 # Base
python -m reproduction.analysis.position_bias --shuffles-root results/runs/table5 \
    --run-name psc-k10-capcal --label capcal                                                    # CapCal
```

Outputs (heatmaps, mean rank per position, summary tables): `results/tables/rq3/<model>/`.
CapCal on the five DL sets costs about 900 SBU on MIG.

## Model families

Does CapCal hold beyond Qwen, and what does position bias look like in other families? One
instruction-tuned model of about 4B per family runs in exactly the size-bias setting: the
same prompt for every model, the same pools, fp32, top-20, the same placeholder and seed
(`configs/experiments/family-bias.yaml`).

| model | identifiers 10 to 20 | variants run |
|---|---|---|
| Qwen3-4B | one token per digit | `sequence` (`authors` comes from `runs/size-bias`) |
| Llama-3.2-3B-Instruct | one token per number | `sequence` only |
| Gemma-3-4B-it | one token per digit | `authors`, `sequence`, `sequence-single` |
| Mistral-7B-Instruct-v0.3 | one token per digit, after a space marker | `authors`, `sequence` |

`authors` is the authors' decoding. Their identifier scoring adds up digit probabilities, so
it is only valid when numbers split into digits; Llama 3 writes "12" as one token and is
refused. `sequence` scores P(label tokens, "]") and compares all four families on equal
terms. Mistral writes "1" as a space marker plus the digit; `strip_digit_space_token` in its
model config removes the marker from their table, as for Zephyr in Table 6, and the extended
class scores the tokens the prompt really contains (`label_token_ids`, checked on the real
tokenizers on 2026-12-05).

The analysis (`reproduction.analysis.family_bias`) uses the measures of the size-bias
analysis and adds one: at the first decoding step on DL19 and DL20, the probability the model
gives each input position with the real passages next to the placeholder prior. CapCal
subtracts the prior, so it can only remove the bias the two profiles share.

### How to run it (handover)

Run everything in the checkout that already holds `results/runs/size-bias`, on a login node
unless a step says otherwise. Costs are on `gpu_h100` at 192 SBU per GPU hour. The `sequence`
timing is an estimate until the pilot measures it.

```bash
# 0. code
git fetch && git checkout bias-per-family && source environment/activate.sh

# 1. access (once). On the Hub, request access to google/gemma-3-4b-it and
#    meta-llama/Llama-3.2-3B-Instruct (manual approval, can take hours).
#    Then log in with a read token. It is stored in data/hf/, which git ignores.
hf auth login

# 2. weights, about 30 GB in data/hf, plus 8 GB for Qwen3-4B if it is not there yet.
#    Downloads the revisions pinned in configs/models/.
repro-download models --models qwen3-4b llama-3.2-3b-instruct gemma-3-4b-it mistral-7b-instruct-v0.3

# 3. checks on CPU, no GPU time. Must end with "all checks passed".
python scripts/check_family_models.py

# 4. pilot: 6 jobs, DL19, 5 queries each, at most 1 h each, about 100 to 170 SBU
python scripts/slurm/submit_family_bias.py --stage pilot --dry-run
python scripts/slurm/submit_family_bias.py --stage pilot
python scripts/slurm/submit_family_bias.py --stage pilot --status

# 5. main runs: 30 jobs on DL19 to DL23 (308 queries), about 3,300 to 4,500 SBU
python scripts/slurm/submit_family_bias.py --stage dl --dry-run
python scripts/slurm/submit_family_bias.py --stage dl
python scripts/slurm/submit_family_bias.py --stage dl --status

# 6. after all 30 runs are done: DL22/DL23 query filters, then the analysis
python -m reproduction.experiments.derive_filtered --runs family-bias
python -m reproduction.analysis.family_bias
```

What to look for.

- Step 3 prints, per model, the label tokens and bracket tokens the GPU job will use and the
  longest prompt (about 6,200 tokens for Mistral; the limit is 8,192). `authors` for Llama is
  listed as `n/a`. That is expected.
- Step 4 is fine when all 6 runs say `done`, `fail` is 0 and nDCG@10 is well above 0. If
  seconds per query differ a lot from 30 (`authors`) or 45 (`sequence`), update `SECONDS` in
  `scripts/slurm/submit_family_bias.py` before step 5. It sets the wall time only.
- Step 5 can be run again at any time. Finished runs are skipped, so it resubmits only runs
  that failed or timed out.
- Step 6 writes `results/paper/tables/table_family_gain.tex`, `table_family_bias.tex`,
  `results/paper/figures/family_bias_*.pdf` and `results/paper/family_bias.json`, and lists
  any (model, variant) it skipped because runs were missing. Every row names the run folder
  it was read from.

Later, optional: `--stage beir` runs the five BEIR sets with 500 sampled queries each, about
10,000 SBU. The analysis then also writes `table_family_beir.tex`.

#### Gemma with a single bracket

The authors' decoding scores identifiers after a doubled bracket `[[`. Gemma-3-4B almost never
writes `]` there: at the first step its 20 identifiers get a total probability of about 0.001
(below 0.001 on 290 of 308 queries with `sequence`; Qwen3-4B 0.70, Mistral 0.68), so its
first pick is made on noise. `sequence-single` scores after one `[`, as `single-bracket` does
in the size-bias study. Only Gemma runs it; the other runs are skipped because they exist.

```bash
# pilot: 1 job, 5 queries, about 10 SBU
python scripts/slurm/submit_family_bias.py --stage pilot --models gemma-3-4b-it
# when it is done: first-step probability on the identifiers, per query (should be far above 0.001)
python -c "import gzip,json; p='results/runs/family-bias-limit5/gemma-3-4b-it/dl19-qrels/sequence-single/seed42/trace.jsonl.gz'; print([round(sum(json.loads(l)['capcal'][0]['real']),3) for l in gzip.open(p,'rt')])"
# main: 5 jobs on DL19 to DL23, about 600 SBU; then steps 6 again
python scripts/slurm/submit_family_bias.py --stage dl --models gemma-3-4b-it
```

The analysis adds a row "sequence, one [" to both tables and a panel "Gemma-3-4B, one [" to the
per-family figures; `family_bias.json` records the first-step mass per row (`real_mass_first`).

Common errors. "cached revision ... config pins": run step 2 again. "set
strip_digit_space_token": the model config lacks the flag. "not one token per digit": the
`authors` variant was asked for a tokenizer that cannot use it; use `sequence`.

## Repository layout

```
third_party/capcal_upstream/   authors' code, pinned submodule (commit 4dcba97), never modified
src/reproduction/
  data/                        dataset registry, downloads, loaders, the authors' candidate lists
  experiments/                 adapter around their code, Table 1 and PSC runners, aggregation, reports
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
