# CapCal experiments and paper checklist

Updated: 9 December 2026. Team: Arthur van Campenhout, Mauro Dieters and Ippokratis Pantelidis.

Results update, 17 December 2026. The ablation, placeholder, identifier, family,
first-rank and model-size exports are now available on `main` through the
[result index](results/README.md). The refreshed
[order-study summary](results/tables/order_robustness/summary.csv),
[coverage](results/tables/order_robustness/run_coverage.csv) and
[snapshot metadata](results/tables/order_robustness/snapshot.json) record the
completed reruns. Qwen3-8B now has 39 of 40 saved conditions, with the final FiQA
shuffle still running at the check. The inventory below retains the earlier
9 December evidence assessment.

This overview connects our experiments to their code, branches, results and remaining paper tasks. The main work now is to reconcile protocols and result exports, then finish the figures and claims. Code being present does not establish that a run finished; an absent GitHub export does not establish that an experiment was never run.

Result links for `main` use the renamed export directories described in [results/README.md](results/README.md). Config IDs and saved-run names retain their original names. Links into the two experiment branches retain those branches' existing paths.

## Branches and evidence status

The experiment snapshots below were checked against GitHub on 9 December. Code links use these exact commits so the evidence stays reproducible if a branch changes. Result links on `main` follow the renamed layout; the result contents and recorded experiment sources are unchanged.

| Branch | Checked commit | Main contents |
|---|---|---|
| [main][main-branch] | [4f4bc65][main-commit] | Main reproduction, model sizes, PSC, shuffled-list bias, five-seed summaries and candidate-order robustness |
| [rq6-debiasfirst][rq6-branch] | [3426c53][rq6-commit] | FIRST and DebiasFirst, single-step versus full decoding, controlled positions, shuffle priors and transfer experiments |
| [bias-per-family][family-branch] | [188e918][family-commit] | Llama, Gemma and Mistral experiments, tokenizer checks and family-bias analysis |

`rq6-debiasfirst` and `bias-per-family` contain work outside the checked `main` snapshot. Older branch names such as `table1`, `table5`, `table6`, `rq3-bias` and `rq5-model-size` occur in the cached history; their earlier contributions are already represented in `main`.

Status labels:

- **Export available:** code and a committed result export are available. This is not a fresh reproduction of the raw inference.
- **Partial:** some results are available, but coverage or provenance still needs reconciliation.
- **Code and draft results:** code is available and the PDF reports results, but the corresponding aggregate export was not found in the checked branches.
- **Local only:** analysis exists in Mauro's workspace and is not part of the checked GitHub branches.
- **Not verified:** no completed output for the stated experiment was identified in the checked evidence.

Raw runs under `results/runs/`, weights and candidate data are git-ignored. Share compact result exports and a run manifest rather than assuming every raw file belongs in GitHub.

## Experiment inventory

Paper references below use the current 10-page draft. Its research-question numbering is inconsistent, so experiment IDs are used here for coordination.

| ID | Experiment | Branch | Evidence status | Paper location |
|---|---|---|---|---|
| E00 | Adapter and decoder faithfulness | main | Code and tests available; archive the real-model check evidence | Sections 4.1 and 4.5 |
| E01 | Main three-model reproduction, authors' protocol | main | Export available | Table 2, Section 5.1 |
| E02 | Standard BM25 protocol and full-judgment scoring | main | Partial | Table 2, Std. column; Section 5.1 |
| E03 | Five-seed Table 1 study | main | Partial: exported summary covers two models | Section 4.3; proposed uncertainty reporting |
| E04 | Placeholder content and length | main | Code and draft results | Table 3 |
| E05 | Alphabetical and full-sequence identifiers | main | Code and draft results | Table 4 |
| E06 | Calibration strength and single-bracket ablation | main | Code and draft results | Tables 5 and 9; Figures 1 and 2 |
| E07 | Qwen3 model size and decoding context | main | Table 1 size exports available; bias/traces need export | Figures 5, 10 and 11; Table 2 |
| E08 | Permutation self-consistency | main | Export available | Table 6 |
| E09 | Position bias on shuffled candidate lists | main | Export available; some rows have different coverage | Table 7; Figure 6 |
| E10 | Zephyr and RankZephyr reproduction | main | Export available; rerank-trained Qwen row unavailable | Table 8 |
| E11 | FIRST and DebiasFirst under full and single-step decoding | rq6-debiasfirst | Export available | Table 8; Section 5.6 |
| E12 | Controlled relevant-passage position test | rq6-debiasfirst | Export available for three Zephyr-based models; Qwen3 comparison not verified | Figure 8 |
| E13 | Shuffle prior, subtraction versus division and BEIR transfer | rq6-debiasfirst | Export available | Repository extension; current draft proposes omitting most of it |
| E14 | Bias and calibration across model families | bias-per-family | Code and draft results | Figures 3, 4 and 5 |
| E15 | Candidate-order robustness on a fixed query sample | main | Export available; Qwen3-8B BEIR coverage insufficient | Not yet integrated clearly into the draft |
| E16 | ArguAna accuracy by position and output self-match filtering | Local only | Local graphs, CSVs and filtered ranking copies available | Possible supplementary diagnostic |

### E00 Adapter and faithfulness checks

- Code: [`check_faithfulness.py`][faithfulness], [`upstream.py`][upstream] and [`test_extended.py`][extended-tests].
- The adapter supplies the inputs to the pinned upstream code and records rankings. The faithfulness script compares the native and adapter paths for BEIR inputs. The extended-decoder tests check default equivalence using a toy model.
- Paper task: record which real model, dataset, variant and query count passed the native comparison. Distinguish the unchanged upstream source from the identifier-table corrections required for Zephyr tokenizers.

### E01 Main reproduction

- Code and settings: [`table1.yaml`][table1-config], [`run_upstream.py`][run-upstream].
- Setting: Qwen3-0.6B, Qwen3-8B and Qwen2.5-7B-Instruct; ten datasets; top 20 candidates; FP32; adaptive CapCal. The authors' protocol uses their candidate pools and pool-restricted scoring. Large BEIR sets use up to 500 queries for the original seed-42 comparison.
- Results: [`results/tables/main_reproduction/pool_restricted/`][table1-exact] and [`results/tables/main_reproduction/significance/`][table1-significance].
- Paper task: choose the authoritative export for every headline number and record its sample and seed. Do not silently substitute the later robustness sample or five-seed mean.

### E02 Standard retrieval protocol and alternative scoring

- Code: [`significance.py`][significance] defines separate `exact`, `authors` and `standard` settings. [`metrics.py`][metrics] implements the scorer distinction.
- Results: [`results/tables/main_reproduction/aggregate/`][table1-results] and the `*_adaptive_standard.csv` files in [the significance directory][table1-significance].
- Coverage issue: the checked Qwen3-0.6B standard significance export covers seven datasets: DL19-DL23, COVID and FiQA. Qwen3-8B and Qwen2.5-7B exports cover ten. Some aggregate Table 1 exports are also incomplete or stale.
- Paper task: locate the remaining existing runs and regenerate consistent exports, or state the verified coverage. Do not infer completion from the configuration alone.

### E03 Five-seed study

- Launch code: the `table1_*_5seeds.sbatch` scripts in [`scripts/slurm/`][slurm]. They run seeds 1-5 with `--num-queries 500`.
- Results: [`summary.csv`][five-seed-results], with 20 model-dataset rows for Qwen3-0.6B and Qwen2.5-7B-Instruct. No Qwen3-8B five-seed summary is included there.
- Meaning: the seed changes inference seeding and query sampling where the cap applies. On datasets below the cap, the query set stays the same and repeated deterministic runs may have zero variation.
- Important: this file uses full-judgment scoring but includes authors' candidate-pool names, such as `arguana-authors`. It is not evidence that the standard BM25 candidate pools were used.
- Paper task: decide how these summaries enter the paper; keep sampling variation distinct from candidate-order variation and query-bootstrap intervals.

### E04 Placeholders

- Code and settings: [`table3.yaml`][table3-config], [`extended.py`][extended] and the [`paper.py` analysis][paper-analysis].
- Variants: code-default string, the shorter paper string, passage 1, an empty space, fixed-length spaces/random text and passage-length variants. Lengths and random-text construction are implementation choices that need stating.
- Evidence: Table 3 in the PDF contains results; no corresponding aggregate export was found in the checked branches.
- Paper task: obtain the CSV/LaTeX export and its run manifests. Fix the claim that the code-default string is best: the draft reports 55.17 for it and 55.30 for the shorter paper string.

### E05 Identifiers

- Code and settings: [`table4.yaml`][table4-config] and [`extended.py`][extended].
- Comparison: letters A-T with full-sequence scoring versus numeric identifiers under the same full-sequence rule. The original numeric rule is a separate reference because it omits the closing bracket for two-digit identifiers.
- Evidence: Table 4 in the PDF; aggregate exports were not found in the checked branches.
- Paper task: preserve the numeric full-sequence control so changes in identifier alphabet are not confused with changes in scoring.

### E06 Alpha and decoding context

- Code and settings: [`ablation-alpha.yaml`][alpha-config], [`extended.py`][extended] and [`paper.py`][paper-analysis].
- Variants: fixed alpha; alternative normalized-entropy strengths; uncapped and raw-entropy schedules; a single `[` instead of the released doubled-bracket scoring context.
- Evidence: Tables 5 and 9 and Figures 1 and 2 in the PDF. Aggregate exports were not found in the checked branches.
- Paper tasks: attach exports and trace-derived saturation counts; check significance against the actual compared runs. Describe the adaptive rule as effectively fixed in the measured setting, not mathematically identical to fixed alpha in every step. Similar mean alpha does not establish identical schedules.

### E07 Model size

- Code and settings: [`size-bias.yaml`][size-config], [`size_bias.py`][size-analysis] and [`gain_vs_size.py`][size-plot].
- Results: Qwen3-1.7B and 4B appear with the other sizes in [the exact-protocol exports][table1-exact]. The committed [gain-versus-size summary][size-results] supports the ten-dataset comparison. Size-bias traces and their aggregate exports were not found in the checked result folders.
- Paper task: distinguish the ten-dataset effectiveness comparison from the DL-only figures. The size/family bias code uses the original document-ID-sorted DL19/DL20 lists, not the ten-shuffle design of E09; label that scope and control limitation.

### E08 Permutation self-consistency

- Code and settings: [`table5.yaml`][psc-config], [`run_psc.py`][run-psc], [`psc.py`][psc-methods] and [`table5_report.py`][psc-report].
- Design: ten permutations per query, the authors' uncalibrated decoding, Borda as the main aggregation; RRF and Kemeny can be evaluated from the saved rankings. The report checks matching query IDs against baseline and CapCal.
- Results: [`results/tables/psc/`][psc-results].
- Paper task: use "no detected average difference" rather than claiming statistical equivalence. The committed data give CapCal minus PSC about +0.00039 nDCG@10, with a dataset-bootstrap interval approximately [-0.0214, +0.0234]. The original paper specifies ten shuffles; the missing detail is the complete implementation/aggregation setup.

### E09 Shuffled-list position bias

- Code: the `base`, `capcal` and `sequence-ids` variants in [`table5.yaml`][psc-config]; [`position_bias.py`][position-analysis].
- Results: [`results/tables/shuffled_position_bias/qwen3-0.6b/`][position-results]. Baseline outputs cover ten datasets; the committed CapCal outputs cover five DL datasets. The committed sequence-scoring result covers DL19 only.
- Matched calculation from the five DL count matrices: 302 queries, ten shuffles each, 3,020 rankings per system. Pooled TV is 0.4648 for baseline and 0.2586 for CapCal. The first input passage is selected first in 92.2% and 36.5% of rankings, respectively. The simulated random-ranking TV reference for this sample is about 0.0315, not 0.01.
- Paper task: regenerate Table 7 and Figure 6 with matching coverage and aggregation; distinguish a random-ranking Kendall reference of 0.5 from an order-invariant reference of 0. Report the DL19-only sequence-scoring row separately unless more existing outputs are supplied.

### E10 Zephyr and RankZephyr

- Code and settings: [`table6.yaml`][zephyr-config] and [`strip_digit_space_tokens` in upstream.py][upstream].
- Results: [`results/tables/zephyr_rerankers/`][zephyr-results]. Reported mean pool nDCG@10 is 0.4836 to 0.5128 for Zephyr and 0.7591 to 0.7545 for RankZephyr.
- Limitation: the rerank-trained Qwen3-0.6B checkpoint/recipe needed for that original-paper row is not available in the checked setup.
- Paper task: state the tokenizer correction and the unavailable row explicitly. Avoid describing instruction-tuned Zephyr as entirely untrained; it is not trained specifically as the reranker under comparison.

### E11 FIRST and DebiasFirst

- Full decoding: [`rq6-decoding.yaml`][rq6-decoding-config], using the extended letter decoder. Results: [`rq6-decoding-significance/`][rq6-decoding-results].
- Single-step: [`rq6.yaml`][rq6-config], [`rq6-exact.yaml`][rq6-exact-config], [`single_step.py`][single-step] and [`run_single_step.py`][run-single-step]. The native-style reader scores letters at one step, keeps the top-30 token support and appends unscored identifiers in input order. Exact runs retain probabilities at full precision for offline analysis.
- Results: [`rq6-significance/`][rq6-results] and the [branch README][rq6-readme]. Full decoding reports no significant average effect on FIRST or DebiasFirst. Native-style single-step CapCal lowers their reported five-DL-set means from 0.7335 to 0.6153 and 0.7547 to 0.7150.
- Paper task: keep these two inference methods separate. One-step CapCal is an adaptation to the native reader, not the identical full decoding used in the original reproduction. Record the prompt, token support, precision and treatment of unscored letters.

### E12 Controlled positions

- Code and settings: [`rq6-position.yaml`][controlled-config], [`position_test.py`][controlled-cases], [`run_position_test.py`][run-controlled] and [`eval_position_test.py`][eval-controlled].
- Design: standard BM25 top-100 pools; one highest-grade relevant passage, grade at least 2, and 19 judged grade-0 negatives. Move the relevant passage through positions 1-20 while keeping the negatives in their order. The verified export covers 163 queries and FIRST, DebiasFirst and Zephyr in single-step mode.
- Results: [`rq6-position/summary.csv`][controlled-results], [`per_position.csv`][controlled-per-position] and [the position figure][controlled-figure].
- Paper task: use these results for the controlled-bias claim. The planned Qwen3-0.6B baseline/CapCal comparison is not among the verified exports; obtain any existing result before deciding whether a new run is necessary or whether to narrow Figure 8.

### E13 Shuffle priors and correction forms

- Code and settings: [`rq6-prior.yaml`][prior-config], [`run_shuffle_prior.py`][run-prior], [`shuffle_prior.py`][prior-analysis] and [`eval_shuffle_prior.py`][eval-prior].
- Design: ten shuffles of real BM25 lists. For a DL target dataset, estimate the prior from the other four DL datasets. Compare placeholder and shuffle priors, subtraction and division. The BEIR evaluation transfers the DL prior; it does not estimate a new BEIR shuffle prior.
- Results: [`results/tables/rq6-prior/`][prior-results], including `main_summary.csv`, `main_per_dataset.csv`, `main_ablation.csv`, `position_summary.csv` and `prior_bias.csv`.
- Paper task: decide whether this extension belongs in the paper or only the supplement/repository. Do not claim that a real-content prior universally fixes calibration: the recorded transfer results are mixed.

### E14 Model families

- Code and settings: [`family-bias.yaml`][family-config], [`submit_family_bias.py`][family-submitter], [`family_bias.py`][family-analysis] and [`test_family_bias.py`][family-tests].
- Models: Qwen3-4B, Llama-3.2-3B-Instruct, Gemma-3-4B-it and Mistral-7B-Instruct-v0.3. Full-sequence label scoring allows the tokenizer comparison; the original digit rule cannot be used unchanged for every tokenizer.
- Evidence: family figures appear in the PDF, but the aggregate family-result exports were not found in the checked branches. The code includes a Gemma single-bracket variant because the doubled-bracket setting gives very low identifier probability mass.
- Paper tasks: collect the per-model exports and manifests; label the non-native prompt and bracket setting. Do not draw a broad architectural conclusion from a setting with near-zero valid-identifier probability mass. The optional BEIR family stage is not verified as completed.

### E15 Candidate-order robustness

- Code: [`capcal_order_study.py`][order-study], [`export_order_robustness.py`][order-export], the array scripts in [`scripts/slurm/`][slurm] and [`plot_order_robustness.py`][order-plot].
- Design: up to 250 queries, a fixed query-sampling seed of 42, original order plus shuffled orders. Inference seed remains 42. The common comparison uses shuffle seeds 1-3; the separate Qwen3-0.6B analysis can use 1-5. Exports match successful queries across order conditions and usable models.
- Results: [`summary.csv`][order-results] and [`results/figures/order_robustness/`][order-figures].
- Coverage: all three models have usable five-DL-set rows. Qwen3-8B has insufficient BEIR coverage in the checked CSV: no completed COVID/Climate-FEVER comparisons and only 52/250, 8/250 and 1/250 paired queries on NFCorpus, ArguAna and FiQA. Those are coverage failures, not zero gains.
- Paper tasks: add a clearly scoped robustness result if it serves the argument; state the matched sample and missing coverage. This study tests sensitivity to candidate order, not a controlled sweep of the same relevant passage through every position. It differs from E03.

### E16 Local ArguAna position and self-match analysis

- Status: local only in Mauro's workspace; the plotting script, graphs, CSVs and filtered ranking copies are not included in this repository update.
- Design: the same 190 matched ArguAna queries with their one relevant passage among the original 20 candidates; three shuffles give 570 observations per model. The two models are Qwen3-0.6B and Qwen2.5-7B-Instruct. Accuracy means the relevant passage is ranked first, grouped by its original input position.
- Filtering removes the query-ID document from each saved output ranking and promotes the remaining documents. Inputs and their original position labels stay unchanged. No inference was rerun.
- Local artifacts to request if used: `plot_passage_position_accuracy.py`, `arguana_position_accuracy.png`, `arguana_position_accuracy_self_removed.png`, `arguana_position_accuracy_self_removed.csv` and `arguana_rankings_self_removed.jsonl`.
- Paper task: use only as a supplementary output-filtering diagnostic, not as evidence for behaviour with self-matches removed from the model input. Share selected artifacts if the team decides to include this analysis.

## Protocols and metrics to keep separate

| Label | Candidates | Evaluation / interpretation |
|---|---|---|
| Authors' protocol | Authors' rebuilt pools, including qrels-order DL19/DL20 and authors' BEIR pools | Pool-restricted nDCG@10 for comparison with the published numbers |
| Full judgments on authors' pools | Same authors' candidates | Full-qrels scorer; changing the scorer does not change the input pool |
| Standard retrieval protocol | Standard BM25 candidate pools | Full-qrels evaluation; standard ArguAna removes the query's own document before truncation |
| Five-seed variation | Original candidate order; query sample varies where capped | Sampling variation, not passage-order robustness |
| Shuffled-order robustness | Fixed query/candidate set, random permutations | Sensitivity to passage order |
| Controlled positions | Fixed relevant passage and fixed judged negatives per query | Tests the same query at every relevant-passage position |
| Output self-match filtering | Saved model outputs; self-match deleted afterward | Post-processing effect, not a new inference experiment |

"First input passage selected first" is a position-preference statistic. "Relevant passage ranked first" is top-1 accuracy. nDCG@10 also rewards relevant passages below rank 1. Do not label these three measurements interchangeably.

## Findings we can use with the right scope

| Finding | Evidence | Wording and limit |
|---|---|---|
| CapCal reduces but leaves substantial Qwen3-0.6B position dependence | E09 matched DL shuffles | Pooled TV 0.4648 to 0.2586; first-position selection 92.2% to 36.5%. Does not establish removal of all bias. |
| Less position dependence can accompany worse ranking | E12 FIRST | Mean nDCG@10 0.8222 to 0.8070 while best-worst position gap shrinks 0.1472 to 0.0842. |
| CapCal can increase position dependence in a trained model | E12 DebiasFirst | Mean 0.8660 to 0.8470; position gap grows 0.0439 to 0.1124. Baseline is less biased, not perfectly unbiased. |
| PSC superiority is not established by our comparison | E08 | No detected average difference; not a statistical equivalence result. |
| Gains are not monotonic in Qwen3 size | E07 | Keep dataset scope and decoding context attached to each comparison; do not infer a general causal law from four sizes. |
| Removing self-matches improves saved-output accuracy | E16 | Qwen3-0.6B: baseline 3.9% to 4.4%, CapCal 5.1% to 6.5%. Qwen2.5-7B: baseline 1.6% to 7.4%, CapCal 1.8% to 8.9%. No new model behaviour was measured. |

The working paper claim can be: CapCal improves effectiveness under some evaluated settings, but those gains do not establish reliable removal of position dependence. Avoid the stronger claim that every gain has been causally explained as a scoring artifact.

## Paper checklist

Priority: **P0** affects the correctness of a claim or comparison; **P1** completes the evidence and presentation; **P2** is optional scope. Owners are intentionally unassigned until the team agrees them. Nothing below submits or schedules a compute job.

| Task | Priority | Experiments | What we still need | Done when | Owner |
|---|---|---|---|---|---|
| T01 | P0 | All | Freeze the result source for every table/figure | Each points to a commit, config, protocol, cohort, seed and output file | Unassigned |
| T02 | P0 | E01-E03 | Reconcile standard scoring versus standard BM25 inputs | Table 2's Std. column is backed by the intended complete protocol; missing coverage is explicit | Unassigned |
| T03 | P0 | E09 | Correct Table 7's aggregation, sample-size reference and sequence-scoring coverage | Same five-DL cohort used for baseline/CapCal; null reference about 0.032; DL19-only row labeled | Unassigned |
| T04 | P0 | E11-E12 | Correct claims about trained models | Full versus single-step decoding separated; no "nothing left", "no interference" or perfectly unbiased claim | Unassigned |
| T05 | P0 | E08, E11 | Replace non-significance-as-equivalence language | Means, uncertainty and test unit are stated; "no detected difference" replaces unsupported equivalence | Unassigned |
| T06 | P0 | E04-E07, E14 | Collect missing existing exports and manifests from experiment owners | Every numerical PDF result can be located beyond the figure or prose; unavailable results are narrowed or omitted | Unassigned |
| T07 | P1 | E00 | Archive real-model faithfulness evidence | Model, variant, dataset, count and matching-ranking outcome are recorded separately from toy tests | Unassigned |
| T08 | P1 | E03, E15 | Decide how seed and robustness studies enter the paper | Query sampling, shuffle seeds, bootstrap intervals and failure coverage are explained separately | Unassigned |
| T09 | P1 | E04-E06 | Reconcile placeholder and alpha tables | Best-string wording corrected; significance uses the actual runs; saturation denominator and counts are stated | Unassigned |
| T10 | P1 | E12 | Resolve the planned Qwen3 controlled-position comparison | Existing output is found, or Figure 8 is scoped to verified models; a new run is a separate team decision | Unassigned |
| T11 | P1 | E07, E14 | Make family/size bias claims conditional on the design | Unshuffled document-ID-sorted versus shuffled inputs, prompt format, tokenization and identifier mass are labeled | Unassigned |
| T12 | P1 | All | Finish the manuscript structure and figures | Research questions are renumbered; missing figures filled from verified data; planning notes, placeholder fields and Table 8 overflow removed | Unassigned |
| T13 | P1 | All | Correct statements about the original paper | Explicit ten-shuffle PSC setting, published placeholder text and published prompt distinguished from genuine omissions/code mismatches | Unassigned |
| T14 | P1 | All | Complete reproducibility and compute reporting | Failed-query counts, hardware, precision, model revisions, compute cost and unavailable original checkpoints are recorded | Unassigned |
| T15 | P2 | E13 | Decide how much prior-estimation work fits | Main paper versus supplement decision made; mixed BEIR transfer findings retained if extension is discussed | Unassigned |
| T16 | P2 | E16 | Decide whether to include the local self-match diagnostic | Labeled as output filtering; selected plots/data shared with the team if used | Unassigned |

### Minimum handover for each result

The person handing over an experiment should fill this record for the exact result used in the paper. Keep raw runs in their existing storage and include a durable location or archive reference.

| Field | Fill in |
|---|---|
| Experiment ID and owner | |
| Paper table / figure / claim | |
| Branch and exact commit | |
| Experiment config and variant | |
| Model revision, tokenizer, precision and decoding method | |
| Candidate source, filtering and scorer | |
| Query selection, query IDs or cohort digest, and seed meaning | |
| Number attempted, complete and excluded; failure reasons | |
| Raw run / manifest location | |
| Export and plotting code / output paths | |
| Statistical unit, interval and multiple-testing correction | |

## How to update this overview

Assign owners together; do not infer them from commit authorship. Start by collecting existing exports before planning more inference. Update status only for the coverage a result actually supports. Keep original-author reproduction, modified decoding, native single-step ranking and post-processing results distinguishable. Use the existing result-generation code rather than editing numeric tables by hand.

### Sources

- Shared repository snapshots listed above, including their configuration files, analysis code and committed tables.
- Current draft: *Calibration or Correction? A Reproducibility Study of Content-Agnostic Probability Calibration for LLM Rerankers*, 10-page raw PDF supplied by the team. Table and figure numbers remain provisional.
- [Original CapCal paper][original-paper], especially Appendices A.2, A.4 and B, for the placeholder, PSC and prompt descriptions.
- E09 pooled statistics and E08 dataset-bootstrap interval were recalculated from committed aggregate outputs. E16 was recalculated from existing saved rankings. Neither calculation reran model inference.

[main-branch]: https://github.com/ipantelidis/capcal-repro/tree/main
[main-commit]: https://github.com/ipantelidis/capcal-repro/commit/4f4bc6543f661571a8b79da47b634c9007fa1a97
[rq6-branch]: https://github.com/ipantelidis/capcal-repro/tree/rq6-debiasfirst
[rq6-commit]: https://github.com/ipantelidis/capcal-repro/commit/3426c533bef5e9415dd030c121b3c49409c4a89b
[family-branch]: https://github.com/ipantelidis/capcal-repro/tree/bias-per-family
[family-commit]: https://github.com/ipantelidis/capcal-repro/commit/188e91805ca4939ca016f72293bb5cbd7815f628
[faithfulness]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/src/reproduction/experiments/check_faithfulness.py
[upstream]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/src/reproduction/experiments/upstream.py
[extended-tests]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/tests/test_extended.py
[table1-config]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/configs/experiments/table1.yaml
[run-upstream]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/src/reproduction/experiments/run_upstream.py
[table1-exact]: results/tables/main_reproduction/pool_restricted/
[table1-significance]: results/tables/main_reproduction/significance/
[significance]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/src/reproduction/evaluation/significance.py
[metrics]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/src/reproduction/evaluation/metrics.py
[table1-results]: results/tables/main_reproduction/aggregate/
[slurm]: https://github.com/ipantelidis/capcal-repro/tree/4f4bc6543f661571a8b79da47b634c9007fa1a97/scripts/slurm
[five-seed-results]: results/tables/query_sampling_seeds/summary.csv
[table3-config]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/configs/experiments/table3.yaml
[extended]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/src/reproduction/reranking/extended.py
[paper-analysis]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/src/reproduction/analysis/paper.py
[table4-config]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/configs/experiments/table4.yaml
[alpha-config]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/configs/experiments/ablation-alpha.yaml
[size-config]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/configs/experiments/size-bias.yaml
[size-analysis]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/src/reproduction/analysis/size_bias.py
[size-plot]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/scripts/plots/gain_vs_size.py
[size-results]: results/tables/model_size/gain_vs_size.json
[psc-config]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/configs/experiments/table5.yaml
[run-psc]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/src/reproduction/experiments/run_psc.py
[psc-methods]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/src/reproduction/experiments/psc.py
[psc-report]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/src/reproduction/experiments/table5_report.py
[psc-results]: results/tables/psc/
[position-analysis]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/src/reproduction/analysis/position_bias.py
[position-results]: results/tables/shuffled_position_bias/qwen3-0.6b/
[zephyr-config]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/configs/experiments/table6.yaml
[zephyr-results]: results/tables/zephyr_rerankers/
[rq6-decoding-config]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/configs/experiments/rq6-decoding.yaml
[rq6-decoding-results]: https://github.com/ipantelidis/capcal-repro/tree/3426c533bef5e9415dd030c121b3c49409c4a89b/results/tables/rq6-decoding-significance
[rq6-config]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/configs/experiments/rq6.yaml
[rq6-exact-config]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/configs/experiments/rq6-exact.yaml
[single-step]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/src/reproduction/reranking/single_step.py
[run-single-step]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/src/reproduction/experiments/run_single_step.py
[rq6-results]: https://github.com/ipantelidis/capcal-repro/tree/3426c533bef5e9415dd030c121b3c49409c4a89b/results/tables/rq6-significance
[rq6-readme]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/README.md
[controlled-config]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/configs/experiments/rq6-position.yaml
[controlled-cases]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/src/reproduction/analysis/position_test.py
[run-controlled]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/src/reproduction/experiments/run_position_test.py
[eval-controlled]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/src/reproduction/experiments/eval_position_test.py
[controlled-results]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/results/tables/rq6-position/summary.csv
[controlled-per-position]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/results/tables/rq6-position/per_position.csv
[controlled-figure]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/results/figures/rq6-position/position_test.png
[prior-config]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/configs/experiments/rq6-prior.yaml
[run-prior]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/src/reproduction/experiments/run_shuffle_prior.py
[prior-analysis]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/src/reproduction/analysis/shuffle_prior.py
[eval-prior]: https://github.com/ipantelidis/capcal-repro/blob/3426c533bef5e9415dd030c121b3c49409c4a89b/src/reproduction/experiments/eval_shuffle_prior.py
[prior-results]: https://github.com/ipantelidis/capcal-repro/tree/3426c533bef5e9415dd030c121b3c49409c4a89b/results/tables/rq6-prior
[family-config]: https://github.com/ipantelidis/capcal-repro/blob/188e91805ca4939ca016f72293bb5cbd7815f628/configs/experiments/family-bias.yaml
[family-submitter]: https://github.com/ipantelidis/capcal-repro/blob/188e91805ca4939ca016f72293bb5cbd7815f628/scripts/slurm/submit_family_bias.py
[family-analysis]: https://github.com/ipantelidis/capcal-repro/blob/188e91805ca4939ca016f72293bb5cbd7815f628/src/reproduction/analysis/family_bias.py
[family-tests]: https://github.com/ipantelidis/capcal-repro/blob/188e91805ca4939ca016f72293bb5cbd7815f628/tests/test_family_bias.py
[order-study]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/src/reproduction/experiments/capcal_order_study.py
[order-export]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/src/reproduction/experiments/export_order_robustness.py
[order-plot]: https://github.com/ipantelidis/capcal-repro/blob/4f4bc6543f661571a8b79da47b634c9007fa1a97/plot_order_robustness.py
[order-results]: results/tables/order_robustness/summary.csv
[order-figures]: results/figures/order_robustness/
[original-paper]: https://aclanthology.org/2026.acl-short.68.pdf
