# Position bias and CapCal gain per model family

Qwen3-4B, Llama-3.2-3B-Instruct, Gemma-3-4B-it and Mistral-7B-Instruct-v0.3 with the
authors' prompt, FP32, top 20. Gains: nDCG@10 over the 302 DL19-DL23 queries (pool scorer),
bootstrap 95% CI, paired t-test with Holm correction over all rows. Bias: DL19 and DL20 only
(97 queries, candidates in document-id order), share of rankings with input position 1 first
and total variation of P(output rank | input position) against random rankings. `digits` is
the authors' scoring rule, `sequence` scores the full label. Gemma puts almost no probability
on the identifiers after the authors' doubled bracket, so its `sequence-single` run (one `[`)
gets its own table row and replaces its `[[` runs in every figure. Llama cannot use the
digits rule (it writes 10-20 as one token). Qwen3-4B with the digits rule and the grey Qwen3
size points come from the size-bias runs. `family_bias.json` lists every (model, variant)
pair without runs under `missing`.

## Command

Run from the repository root on `main`, with the run folders below under the git-ignored
`results/runs/`:

```bash
python -m reproduction.analysis.exports family_bias
```

## Files

- `family_bias.json`: everything behind the tables and figures: per row the nDCG@10 gain with CI and p, bias (first share with Wilson CI, TV), mean output rank per position, relevant-passage positions, placeholder prior and real first-step profile with their correlation, share of steps at the alpha cap; plus the random-ranking TV, the Qwen3 size points and the missing rows
- `table_family_gain.tex`: Table: nDCG@10 and CapCal gain per family and scoring
- `table_family_bias.tex`: Table: position bias per family and scoring
- `family_bias_by_model_sequence.pdf`: Figure: mean output rank per input position, before and after CapCal, one panel per family (sequence scoring; Gemma after one `[`)
- `family_bias_by_model_sequence.png`: PNG of the same figure
- `family_bias_prior_sequence.pdf`: Figure: first-step probability per input position with real passages and with placeholders, one panel per family
- `family_bias_prior_sequence.png`: PNG of the same figure
- `family_bias_relevant_position_sequence.pdf`: Figure: where the relevant passages end up, by input position
- `family_bias_relevant_position_sequence.png`: PNG of the same figure
- `family_bias_gain_vs_bias.pdf`: Figure: CapCal gain against base position bias (TV), with the Qwen3 sizes in grey
- `family_bias_gain_vs_bias.png`: PNG of the same figure
- `family_bias_ndcg_vs_bias.pdf`: Figure: nDCG@10 against position bias, base and CapCal
- `family_bias_ndcg_vs_bias.png`: PNG of the same figure
- `runs.csv`: every run folder read: model, variant, dataset, queries, failed queries, GPU, GPU-hours of decoding and SBU (H100 at 192 SBU per GPU-hour; blank for other GPUs, whose rate the repository does not record)

## Inputs

- `results/runs/family-bias/gemma-3-4b-it/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/authors/seed42`
- `results/runs/family-bias/gemma-3-4b-it/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/sequence/seed42`
- `results/runs/family-bias/gemma-3-4b-it/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/sequence-single/seed42`
- `results/runs/family-bias/llama-3.2-3b-instruct/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/sequence/seed42`
- `results/runs/family-bias/mistral-7b-instruct-v0.3/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/authors/seed42`
- `results/runs/family-bias/mistral-7b-instruct-v0.3/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/sequence/seed42`
- `results/runs/family-bias/qwen3-4b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/sequence/seed42`
- `results/runs/size-bias/qwen3-0.6b/{dl19-qrels,dl20-qrels,dl21,dl22-authors,dl23-authors}/authors/seed42`
- `results/runs/size-bias/qwen3-1.7b/{dl19-qrels,dl20-qrels,dl21,dl22-authors,dl23-authors}/authors/seed42`
- `results/runs/size-bias/qwen3-4b/{dl19-qrels,dl20-qrels,dl21,dl22,dl22-authors,dl23,dl23-authors}/authors/seed42`
- `results/runs/size-bias/qwen3-8b/{dl19-qrels,dl20-qrels,dl21,dl22-authors,dl23-authors}/authors/seed42`

- family-bias: 49 run folders, 0 failed queries, 16.1 GPU-hours of decoding, 3,081 SBU on H100
- size-bias: 22 run folders, 0 failed queries, 6.2 GPU-hours of decoding, 206 SBU on H100; 11 runs on other or unrecorded GPUs have no SBU

Model loading is not included. Details per folder: `runs.csv`.
