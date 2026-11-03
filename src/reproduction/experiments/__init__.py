"""Command-line entry points.

Planned contents:

- ``run_rerank.py``   run one (model, dataset, method, config) and write a self-describing
                      run directory (TREC run, per-query metrics, diagnostics, manifest).
- ``run_upstream.py`` adapter that executes the authors' classes from
                      ``third_party/capcal_upstream`` on our ``RankingInstance`` objects.
- ``aggregate.py``    collect run directories into tables (Markdown / LaTeX) and plots.
"""
