# Calibration or Correction? Reproducing CapCal

Code, configurations and results for our reproducibility study of

> Hang Lv, Hongchao Gu, Ruiqing Yang, Liangyue Li, Zulong Chen, Defu Lian, Hao Wang, Enhong Chen.
> **Learning from Emptiness: De-biasing Listwise Rerankers with Content-Agnostic Probability Calibration.**
> ACL 2026 (short). [arXiv:2604.10150](https://arxiv.org/abs/2604.10150) ·
> [original code](https://github.com/USTC-StarTeam/CapCal)

Arthur van Campenhout, Mauro Dieters and Ippokratis Pantelidis. Course project for
*Information Retrieval 2*, MSc Artificial Intelligence, University of Amsterdam, 2026–27.

CapCal estimates the position prior of a generative listwise reranker by prompting it with
placeholder passages, and subtracts that prior from the identifier probabilities during
constrained decoding. We run the authors' released code unchanged (pinned as a submodule) on
candidate lists rebuilt as their loaders build them. We also evaluate it in a standard
setting, run ablations of its design choices, and measure the position bias it is meant to
remove.

## Main findings

- **The main table reproduces in the authors' setting.** Every average is within .012 of
  the paper, and the gain is significant for all three models of the paper (+.053, +.016,
  +.011 over ten datasets, p ≤ .011).
- **The gains are smaller in a standard setting** (RankLLM BM25 lists, full qrels): +.019,
  +.010 and +.004. On ArguAna the gain changes sign.
- **We find no significant difference between CapCal and permutation self-consistency (PSC)**
  on Qwen3-0.6B (+.0004, p = .98), where the paper reports CapCal ahead on nine of ten
  datasets.
- **Much of the gain comes from the scoring context of the released code.** With a single
  `[` instead of the doubled `[[`, the gain on Qwen3-0.6B falls from +.058 to +.012.
- **The placeholder prior does not match the bias the model shows on real passages.**
  CapCal lowers the total variation of the output rank given the input position from .47
  to .27 (random: .07), so about half of the bias remains.
- **The gain does not shrink steadily with model size** (+.053, +.022, −.011 and +.016 for
  Qwen3 0.6B, 1.7B, 4B and 8B). Of Llama-3.2-3B, Gemma-3-4B and Mistral-7B, only Mistral
  gains significantly, and only under the authors' digit scoring rule. Zephyr-based
  rerankers trained for ranking (RankZephyr, FIRST, DebiasFirst) change by at most .005,
  none of it significant.

[results/VERIFICATION.md](results/VERIFICATION.md) records how these numbers were checked
against the stored runs, and which evidence is not in the repository.

## Repository layout

```
third_party/capcal_upstream/   authors' code, pinned submodule (commit 4dcba97), never modified
src/reproduction/
  data/                        dataset registry, downloads, loaders, the authors' candidate lists
  experiments/                 adapter around their code, runners, aggregation, reports
  reranking/                   extended decoder (placeholders, identifiers, alpha, bracket) and
                               the single-step reader of FIRST and DebiasFirst
  evaluation/                  pool and standard scorers, paired significance tests
  analysis/                    position bias, controlled position test, shuffle prior, exports
configs/models/                one file per model: Hub id, pinned revision, Slurm resources
configs/experiments/           one file per experiment (variants, datasets, decoding settings)
scripts/slurm/                 job scripts and submitters for the Snellius cluster
scripts/plots/                 figures that are not written by an export command
scripts/                       checks and verification scripts
tests/                         unit tests; `gpu` and `data` markers for the heavier ones
results/tables/, figures/      exported tables and figures, one folder per experiment
```

Configs contain no paths. Locations are resolved by `reproduction.paths`, and every run
stores its resolved config, model revision, data checksums and code commits in
`manifest.json`.

## Setup

```bash
git clone --recurse-submodules https://github.com/ipantelidis/capcal-repro.git
cd capcal-repro
```

On Snellius:

```bash
bash environment/setup_env.sh        # once: .venv/ in the repo, pinned packages from the lock file
source environment/activate.sh       # every session; sets offline mode for compute nodes
```

Elsewhere, with Python 3.11 or later:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Run the tests that need no GPU and no downloaded data:

```bash
pytest -m "not gpu and not data"
```

Data and model weights go to `data/` (git-ignored). Their provenance and checksums are
recorded in `data/MANIFEST.json`. Run downloads on a login node:

```bash
repro-download all                   # candidate lists, qrels and model weights
repro-download candidates --datasets dl19-qrels dl20-qrels covid-authors \
    climate-fever-authors nfcorpus-authors arguana-authors
```

Gated models (Llama-3.2-3B, Gemma-3-4B) need an accepted licence on the Hugging Face Hub
and `hf auth login` first. The job scripts charge the Slurm account in their
`#SBATCH --account` line; change it to your own budget.

## From the report to the code

RQ and Q numbers refer to the sections of the report. Each results folder has a README with
its command, files and input runs.

| Report | Config | Code | Results |
|---|---|---|---|
| Table 1 and per-dataset appendix table (Q1.1, Q1.2, Q5.1) | `table1` | `experiments/run_upstream.py`, `experiments/aggregate.py`, `evaluation/significance.py` | `main_reproduction/`, `size-bias-significance/` |
| Five query-sampling seeds (not in the report) | `table1` | `scripts/plots/analyze_table_1.py` | `query_sampling_seeds/` |
| Candidate order, appendix table (Q1.3) | `table1` | `experiments/capcal_order_study.py`, `experiments/export_order_robustness.py` | `order_robustness/` |
| CapCal against PSC, appendix table (Q1.4) | `table5` | `experiments/run_psc.py`, `experiments/eval_psc.py`, `experiments/table5_report.py` | `psc/` |
| Zephyr-based rerankers (Q1.5) | `table6`, `rq6-decoding` | `experiments/upstream.py` (tokenizer fixes) | `zephyr_rerankers/`, `trained_rerankers/full_decoding/` |
| Calibration strength, appendix table and figures (Q2.1) | `ablation-alpha` | `reranking/extended.py`, `analysis/exports.py`, `scripts/verify_alpha_bracket.py` | `alpha_ablation/` |
| Scoring context (Q2.2) | `ablation-alpha`, `size-bias` | as above | `alpha_ablation/bracket.csv`, `alpha_ablation/verification.json` |
| Placeholders (Q2.3) | `table3` | `reranking/extended.py`, `analysis/exports.py` | `placeholders/` |
| Identifiers (Q2.4) | `table4` | as above | `identifiers/` |
| Figure 1 and bias appendix tables (Q3.1) | `table5` | `experiments/run_psc.py`, `analysis/position_bias.py`, `scripts/plots/shuffled_bias.py` | `shuffled_position_bias/` |
| Top-10 share by input position (Q3.1) | `ablation-alpha` | `analysis/exports.py` | `alpha_ablation/top10_by_position.*` |
| Figure 2, first-rank probability (Q3.2) | `ablation-alpha` | `analysis/exports.py` | `first_rank/` |
| Controlled position test (Q3.3) | `rq6-position`, `rq6` | `reranking/single_step.py`, `analysis/position_test.py` | `rq6-position/`, `trained_rerankers/single_step/` |
| Model families, table and figures (RQ4) | `family-bias` | `analysis/family_bias.py`, `analysis/exports.py` | `family_bias/` |
| Model size, figures (RQ5) | `size-bias`, `table1` | `analysis/size_bias.py`, `scripts/plots/gain_vs_size.py` | `model_size/` |
| Shuffle prior (not in the report) | `rq6-prior` | `analysis/shuffle_prior.py` | `rq6-prior/` |

Code paths are under `src/reproduction/`, configs under `configs/experiments/`, results
under `results/tables/` and `results/figures/`.

## Reproducing the experiments

All runs are greedy and deterministic. Base and CapCal are produced in one run, and finished
runs are skipped on resubmission. `submit_table1.py --dry-run` prints the jobs and their time
limits first. Costs are in Snellius SBU (H100: 192 SBU per GPU hour).

### Main table (Q1.1, Q1.2)

```bash
D="dl19-qrels dl20-qrels dl21 dl22 dl23 covid-authors climate-fever-authors nfcorpus-authors arguana-authors fiqa"
python scripts/slurm/submit_table1.py --models qwen3-0.6b --datasets $D --variants adaptive \
    --num-queries 500 --partition gpu_mig --seconds-per-query 36
python scripts/slurm/submit_table1.py --models qwen3-8b --datasets $D --variants adaptive \
    --num-queries 500 --seconds-per-query 40
python scripts/slurm/submit_table1.py --models qwen2.5-7b-instruct --datasets $D --variants adaptive \
    --num-queries 500 --seconds-per-query 31
# standard setting: the same command without --datasets uses the RankLLM BM25 lists

# after the jobs: DL22/DL23 query filters, tables, tests
python -m reproduction.experiments.derive_filtered
python -m reproduction.experiments.aggregate --experiment table1 --scorer pool \
    --datasets dl19-qrels dl20-qrels dl21 dl22-authors dl23-authors covid-authors \
    climate-fever-authors nfcorpus-authors arguana-authors fiqa \
    --out results/tables/main_reproduction/pool_restricted
python -m reproduction.evaluation.significance --model qwen3-8b --variant adaptive
```

Qwen3-1.7B runs on MIG (`--partition gpu_mig --seconds-per-query 45`) except ArguAna, whose
prompts exceed a 20 GB slice; Qwen3-4B needs an H100 (`--seconds-per-query 35`). Expect about
1,300 SBU for Qwen3-0.6B on MIG and 3,000 to 4,200 SBU for each 7B/8B model.

| Datasets | Candidates in the authors' setting (top 20 are reranked) |
|---|---|
| DL19, DL20 (`dl19-qrels`, `dl20-qrels`) | the first 20 judged passages of each query, in qrels order: their loader finds no retrieval run |
| DL21 to DL23 (`dl21`, `dl22-authors`, `dl23-authors`) | official TREC BM25 top 100; DL22 and DL23 drop queries without a relevant passage in it |
| TREC-COVID, Climate-FEVER, NFCorpus, ArguAna (`*-authors`) | the pre-built BM25 files their loader reads; NFCorpus drops queries without results; ArguAna keeps the query's own document |
| FiQA (`fiqa`) | our Pyserini BM25 list, identical to theirs |

Climate-FEVER, ArguAna and FiQA are sampled to 500 queries with `random.sample` after
seeding with 42, as their scripts do. `python -m reproduction.experiments.check_faithfulness`
runs their `main.py` and our adapter on the same queries and compares the rankings.

### Candidate order (Q1.3)

A fixed sample of up to 250 queries per dataset (seed 42) is reranked in its original order
and in random orders of the same candidates (three shuffle seeds; five for Qwen3-0.6B).

```bash
mkdir -p logs/slurm
sbatch scripts/slurm/capcal_order_250_qwen3-0.6b.sbatch
sbatch scripts/slurm/capcal_order_250_qwen3-8b.sbatch
sbatch scripts/slurm/capcal_order_250_qwen2.5-7b-instruct.sbatch

python -m reproduction.experiments.export_order_robustness results/runs/table1-order/sample250-seed42 \
    > results/tables/order_robustness/summary.csv
python scripts/plots/plot_order_robustness.py
```

### PSC and position bias on shuffled lists (Q1.4, Q3.1)

PSC decodes ten shuffles of every candidate list with the authors' baseline decoding and
aggregates them by Borda count (reciprocal rank fusion and Kemeny are also evaluated). The
stored shuffles give the bias measurements.

```bash
for d in dl19-qrels dl20-qrels dl21 dl22-authors dl23-authors covid-authors \
         climate-fever-authors nfcorpus-authors arguana-authors fiqa; do
  DATASET=$d sbatch --job-name=psc-$d --partition=gpu_mig --gpus=1 --mem=40G \
      --cpus-per-task=8 --time=32:00:00 --export=ALL scripts/slurm/run_psc.sbatch
done
python -m reproduction.experiments.eval_psc
python -m reproduction.experiments.table5_report --capcal-runs results/runs/table1

# CapCal on the same shuffles (DL only), then the bias measures for both
for d in dl19-qrels dl20-qrels dl21 dl22-authors dl23-authors; do
  DATASET=$d EXTRA="--variant capcal" sbatch --job-name=bias-capcal-$d --partition=gpu_mig \
      --gpus=1 --mem=40G --cpus-per-task=8 --time=08:00:00 --export=ALL scripts/slurm/run_psc.sbatch
done
python -m reproduction.analysis.position_bias --shuffles-root results/runs/table5
python -m reproduction.analysis.position_bias --shuffles-root results/runs/table5 \
    --run-name psc-k10-capcal --label capcal
python scripts/plots/shuffled_bias.py
```

PSC costs about 3,900 SBU for the ten datasets, CapCal on the shuffles about 900 SBU.

### Zephyr-based rerankers (Q1.5)

```bash
repro-download models --models zephyr-7b-beta rank-zephyr-7b first-zephyr-7b debiasfirst-zephyr-7b
D="dl19-qrels dl20-qrels dl21 dl22-authors dl23-authors"
python scripts/slurm/submit_table1.py --experiment table6 --models zephyr-7b-beta rank-zephyr-7b \
    --datasets $D --variants adaptive --seconds-per-query 25
python scripts/slurm/submit_table1.py --experiment rq6-decoding --models first-zephyr-7b \
    debiasfirst-zephyr-7b --variants alpha-ids --seconds-per-query 25
python -m reproduction.experiments.derive_filtered --runs table6
python -m reproduction.experiments.aggregate --experiment table6 --scorer pool --datasets $D \
    --out results/tables/zephyr_rerankers
python -m reproduction.evaluation.significance --runs rq6-decoding --model first-zephyr-7b --variant alpha-ids
```

The released decoder cannot score identifiers with these tokenizers, which write "1" as a
space token followed by the digit. `strip_digit_space_tokens` and `use_bare_label_tokens`
(enabled by `strip_digit_space_token` in the model config) remove that token from the
identifier tables. The paper does not describe its fix. The rerank-trained Qwen3-0.6B of the
paper's Table 6 is not released and is not reproduced.

### Design choices (RQ2)

`src/reproduction/reranking/extended.py` subclasses the authors' adaptive class and makes
the placeholder, the identifiers, the alpha rule and the scoring context configurable
(`experiment_type: extended`). With default settings it returns exactly their rankings
(`tests/test_extended.py`), and it writes `trace.jsonl.gz` with P(d | x), P(d | x_empty),
entropy and alpha per decoding step.

| Config | Variants |
|---|---|
| `table3` | nine placeholders: fixed strings, passage 1, empty, spaces or random tokens of fixed or passage length |
| `table4` | letter identifiers, and numeric identifiers under the same full-label scoring rule |
| `ablation-alpha` | fixed alpha, other betas, uncapped and raw-entropy alpha, a single `[` |

```bash
D="dl19-qrels dl20-qrels dl21 dl22 dl23"
for e in table3 table4 ablation-alpha; do
  python scripts/slurm/submit_table1.py --experiment $e --models qwen3-0.6b --datasets $D \
      --partition gpu_mig --seconds-per-query 36
  python -m reproduction.experiments.derive_filtered --runs $e
done
python -m reproduction.analysis.exports placeholders identifiers alpha_ablation first_rank
python scripts/verify_alpha_bracket.py      # beta = 5 checks; needs the size-bias runs below
```

The released code scores identifiers after `[[` (it feeds `[` into the cache and again as
the scoring input), and scores the closing bracket only for one-digit identifiers. It
assumes that numbers split into one token per digit; `extended` refuses tokenizers that
violate this unless `id_scoring: sequence` is set.

### Controlled position test (Q3.3)

One relevant passage and the 19 highest-ranked non-relevant judged passages; the relevant
passage moves through positions 1 to 20 (163 DL queries). Models are read in a single step,
as FIRST does, with CapCal applied once to the identifier distribution.

```bash
for m in first-zephyr-7b debiasfirst-zephyr-7b zephyr-7b-beta rank-zephyr-7b; do
  MODEL=$m DATASET="dl19-qrels dl20-qrels dl21 dl22-authors dl23-authors" \
      sbatch --job-name=single-$m --partition=gpu_h100 --gpus=1 --mem=120G --cpus-per-task=16 \
      --time=00:20:00 --export=ALL scripts/slurm/run_single_step.sbatch
done
for m in first-zephyr-7b debiasfirst-zephyr-7b zephyr-7b-beta; do
  MODEL=$m sbatch --job-name=pos-$m --partition=gpu_h100 --gpus=1 --mem=120G --cpus-per-task=16 \
      --time=01:00:00 --export=ALL scripts/slurm/run_position_test.sbatch
done
python -m reproduction.experiments.eval_position_test
for m in first-zephyr-7b debiasfirst-zephyr-7b zephyr-7b-beta rank-zephyr-7b; do
  for v in first-adaptive first-fixed capcal-adaptive; do
    python -m reproduction.evaluation.significance --runs rq6 --model $m --variant $v
  done
done
```

The shuffle-prior experiment (`rq6-prior`, not part of the report) estimates the prior from
shuffled real lists and applies it by subtraction or by division. It needs the `rq6-exact`
runs (single step, full-precision probabilities, also on the BEIR sets), then
`scripts/slurm/run_shuffle_prior.sbatch` and `python -m reproduction.experiments.eval_shuffle_prior`.

### Model families and model size (RQ4, RQ5)

Both use the authors' prompt, FP32, the top 20 and the same placeholder for every model.
`sequence` scores the full label followed by `]`, which treats all tokenizers alike; Gemma is
run with a single `[` because it puts almost no probability on the identifiers after `[[`.

```bash
python scripts/check_family_models.py                    # CPU only; ends with "all checks passed"
python scripts/slurm/submit_family_bias.py --stage dl    # 30 jobs, about 3,300-4,500 SBU
python scripts/slurm/submit_family_bias.py --stage dl --models gemma-3-4b-it   # single bracket
python scripts/slurm/submit_table1.py --experiment size-bias --models qwen3-0.6b qwen3-1.7b \
    qwen3-4b qwen3-8b --datasets dl19-qrels dl20-qrels dl21 dl22 dl23
python -m reproduction.experiments.derive_filtered --runs family-bias
python -m reproduction.experiments.derive_filtered --runs size-bias
python -m reproduction.analysis.exports family_bias model_size
python scripts/plots/gain_vs_size.py
```

## Limitations

- The ablations and the PSC comparison use Qwen3-0.6B only, and the ablations the five DL
  datasets only.
- The family and size bias measurements use one ranking per query on DL19 and DL20 (97
  queries). The shuffled-list measurements cover Qwen3-0.6B only.
- Raw run folders (`results/runs/`) are not committed because of their size; the exports
  name the run folder each number comes from.
- FiQA has no query-level test in the standard setting for Qwen3-1.7B and 4B; the dataset
  means are reported.

## License

Our code is released under the MIT license (see `LICENSE`). The authors' code in
`third_party/capcal_upstream` is included as a submodule and has no license of its own.
