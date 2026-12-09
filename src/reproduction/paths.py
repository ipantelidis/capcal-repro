"""Central resolution of filesystem locations.

Nothing else in the package hard-codes a path. Everything large and non-versioned
(candidate pools, qrels, model weights, raw run files) lives under ``CAPCAL_DATA_ROOT``
and ``CAPCAL_RESULTS_ROOT``; both default to git-ignored folders inside the repository
and can be redirected with environment variables (see environment/activate.sh).
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT: Path = REPO_ROOT / "third_party" / "capcal_upstream"
CONFIGS_ROOT: Path = REPO_ROOT / "configs"


def data_root() -> Path:
    return Path(os.environ.get("CAPCAL_DATA_ROOT", REPO_ROOT / "data")).expanduser()


def results_root() -> Path:
    return Path(os.environ.get("CAPCAL_RESULTS_ROOT", REPO_ROOT / "results")).expanduser()


def tables_dir(experiment: str) -> Path:
    """Descriptive export paths; existing config and saved-run names stay unchanged."""
    name = {
        "table1": "main_reproduction/aggregate",
        "table1-exact": "main_reproduction/pool_restricted",
        "table1-significance": "main_reproduction/significance",
        "table1-standard": "query_sampling_seeds",
        "table5": "psc",
        "table6": "zephyr_rerankers",
    }.get(experiment, experiment)
    return results_root() / "tables" / name


def candidates_dir() -> Path:
    """First-stage (BM25) candidate pools with passage text, one JSONL file per dataset."""
    return data_root() / "candidates"


def qrels_dir() -> Path:
    """Relevance judgements in TREC qrels format, one file per dataset."""
    return data_root() / "qrels"


def queries_dir() -> Path:
    """Queries as TSV (query_id <tab> text), one file per dataset."""
    return data_root() / "queries"


def hf_home() -> Path:
    """Hugging Face cache (model weights). Mirrors the HF_HOME exported by activate.sh."""
    return Path(os.environ.get("HF_HOME", data_root() / "hf")).expanduser()


def manifest_path() -> Path:
    """JSON manifest describing every downloaded artefact (checksums, revisions)."""
    return data_root() / "MANIFEST.json"


def ensure_dirs() -> None:
    for p in (candidates_dir(), qrels_dir(), queries_dir(), hf_home(), results_root()):
        p.mkdir(parents=True, exist_ok=True)
