# Results

* `results/runs/` (git-ignored): one directory per run, written by the experiment CLIs:
  `run.trec`, `per_query.jsonl`, `diagnostics.jsonl`, `manifest.json`.
* `results/raw/` (git-ignored): outputs of the authors' code run through the adapter.
* `results/tables/` (versioned): small aggregated CSV / Markdown / LaTeX tables generated
  by `python -m reproduction.experiments.aggregate`. Never edited by hand.
