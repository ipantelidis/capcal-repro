# capcal-repro

Reproducibility study and extensions of

> Hang Lv, Hongchao Gu, Ruiqing Yang, Liangyue Li, Zulong Chen, Defu Lian, Hao Wang, Enhong Chen.
> **Learning from Emptiness: De-biasing Listwise Rerankers with Content-Agnostic Probability Calibration.**
> ACL 2026 (short). [arXiv:2604.10150](https://arxiv.org/abs/2604.10150) ·
> [original code](https://github.com/USTC-StarTeam/CapCal)

CapCal estimates the position prior of a generative listwise reranker by prompting it
with placeholder passages and subtracts that prior from the identifier probabilities
during constrained decoding. This repository re-implements the method from the paper,
runs the authors' original code on identical inputs, evaluates both with standard
tooling, and adds analyses and extensions.

Course project for *Information Retrieval 2* (MSc AI, University of Amsterdam, 2026–27).

## Status

| milestone | state |
|---|---|
| environment, data and model acquisition | in progress |
| faithful re-implementation + upstream adapter | planned |
| reproduction of Table 1 / Table 5 | planned |
| analysis and extensions | planned |
| report (acmart, 10 pages) | planned |

## Quick start (Snellius)

```bash
git clone --recurse-submodules https://github.com/ipantelidis/capcal-repro.git
cd capcal-repro
bash environment/setup_env.sh        # once: venv + editable install + lock file
source environment/activate.sh       # every session
repro-download all                  # once, from a login node (~50 GB)
repro-inspect-data                  # BM25 baselines as a sanity check
pytest -m "not gpu and not data"
```

Large artefacts (candidate pools, qrels, model weights) are stored under `data/`, which is
git-ignored; their provenance and checksums are recorded in `data/MANIFEST.json` by
`repro-download`. Compute nodes have no internet access, so run the downloads from a
login node; `environment/activate.sh` switches Hugging Face to offline mode inside jobs.

## Repository layout

```
third_party/capcal_upstream/   authors' code, pinned submodule, never modified
src/reproduction/              our package: data · models · reranking · evaluation · experiments
configs/                       experiment definitions
scripts/slurm/                 batch job scripts
tests/                         unit, faithfulness and data tests
results/                       aggregated tables (raw runs are git-ignored)
paper/                         LaTeX sources
```

## License

Our code is released under the MIT license (see `LICENSE`). The authors' code in
`third_party/capcal_upstream` is included as a submodule and has no license of its own.
