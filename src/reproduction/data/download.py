"""Download every external artefact the experiments need and record it in a manifest.

Usage (from a login node with internet access, after ``source environment/activate.sh``)::

    capcal-download candidates            # BM25 top-100 pools with passage text (~0.7 GB)
    capcal-download qrels                 # queries + qrels from ir_datasets -> TREC text files
    capcal-download models                # Qwen checkpoints into the HF cache (~45 GB)
    capcal-download all

Every step is idempotent: existing files are verified against the manifest and skipped.
``data/MANIFEST.json`` records sizes, SHA-256 checksums and resolved model revisions so
that a run can always be traced back to the exact bytes it used.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import shutil
import sys
from pathlib import Path

from reproduction import paths
from reproduction.data.registry import RANK_LLM_REPO_ID, DatasetSpec, get_dataset, paper_order
from reproduction.utils import get_logger, sha256_of_file, write_json
from reproduction.utils.io import read_json

log = get_logger(__name__)

# Model checkpoints evaluated in the paper (Table 1 uses 0.6B, 8B and Qwen2.5-7B;
# the authors' scripts additionally cover 1.7B and 4B). Revisions are resolved to commit
# hashes at download time and written to the manifest.
MODELS: dict[str, str] = {
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-4b": "Qwen/Qwen3-4B",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "zephyr-7b-beta": "HuggingFaceH4/zephyr-7b-beta",
    "rank-zephyr-7b": "castorini/rank_zephyr_7b_v1_full",
    # family-bias experiment (gated: accept each licence on the Hub, then log in)
    "llama-3.2-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "gemma-3-4b-it": "google/gemma-3-4b-it",
    "mistral-7b-instruct-v0.3": "mistralai/Mistral-7B-Instruct-v0.3",
    "first-zephyr-7b": "rryisthebest/First_Model",
    "debiasfirst-zephyr-7b": "JFJFJFen/DebiasFirst-Zephyr7B",
}

# Only weights in safetensors format plus tokenizer/config files; skips duplicate
# .bin weights and large auxiliary files some repositories ship.
_MODEL_ALLOW_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.txt",
    "*.model",
    "*.tiktoken",
    "merges.txt",
    "vocab.json",
    "tokenizer*",
    "LICENSE*",
    "README.md",
]


# ----------------------------------------------------------------------------- manifest
def _load_manifest() -> dict:
    p = paths.manifest_path()
    if p.exists():
        return read_json(p)
    return {"candidates": {}, "qrels": {}, "queries": {}, "models": {}}


def _save_manifest(manifest: dict) -> None:
    """Merge our entries into the on-disk manifest and write it atomically.

    Several ``repro-download`` processes may run concurrently (e.g. models and qrels);
    merging section by section instead of overwriting prevents one process from
    discarding what another recorded in the meantime.
    """
    on_disk = _load_manifest()
    for section, entries in manifest.items():
        if isinstance(entries, dict):
            on_disk.setdefault(section, {}).update(entries)
    on_disk["updated_at"] = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
    target = paths.manifest_path()
    tmp = target.with_suffix(".json.tmp")
    write_json(tmp, on_disk)
    tmp.replace(target)
    manifest.clear()
    manifest.update(on_disk)


def _record_file(manifest: dict, section: str, key: str, path: Path, **extra) -> None:
    manifest.setdefault(section, {})[key] = {
        "path": str(path.relative_to(paths.data_root())),
        "bytes": path.stat().st_size,
        "sha256": sha256_of_file(path),
        **extra,
    }


def _is_recorded(manifest: dict, section: str, key: str, path: Path) -> bool:
    entry = manifest.get(section, {}).get(key)
    return bool(entry and path.exists() and entry.get("bytes") == path.stat().st_size)


# --------------------------------------------------------------------------- candidates
def download_candidates(specs: list[DatasetSpec], depth: int, force: bool = False) -> None:
    from huggingface_hub import hf_hub_download

    manifest = _load_manifest()
    out_dir = paths.candidates_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        if spec.candidates_of:
            log.info("candidates %-24s reuses the file of %s", spec.name, spec.candidates_of)
            continue
        key = f"{spec.name}_top{depth}"
        target = out_dir / f"{key}.jsonl"
        if not force and _is_recorded(manifest, "candidates", key, target):
            log.info("candidates %-24s already present, skipping", key)
            continue
        if spec.pool == "qrels-order":
            from reproduction.data.loaders import load_queries
            from reproduction.data.qrels_pool import build_qrels_order_pool

            log.info("candidates %-24s building from %s", key, spec.pool_repo)
            provenance = build_qrels_order_pool(spec, depth, target, load_queries(spec.name))
            _record_file(manifest, "candidates", key, target, **provenance)
            _save_manifest(manifest)
            continue
        if spec.pool == "authors-beir":
            from reproduction.data.authors_pool import build_authors_pool

            log.info("candidates %-24s building from %s", key, spec.pool_repo)
            provenance = build_authors_pool(spec, depth, target)
            _record_file(manifest, "candidates", key, target, **provenance)
            _save_manifest(manifest)
            continue
        log.info("candidates %-24s downloading %s", key, spec.rank_llm_filename(depth))
        cached = hf_hub_download(
            repo_id=RANK_LLM_REPO_ID,
            repo_type="dataset",
            filename=spec.rank_llm_filename(depth),
        )
        shutil.copyfile(cached, target)
        _record_file(
            manifest,
            "candidates",
            key,
            target,
            source=f"hf://datasets/{RANK_LLM_REPO_ID}/{spec.rank_llm_filename(depth)}",
            retriever="BM25 (Pyserini, via RankLLM)",
            depth=depth,
        )
        _save_manifest(manifest)
    log.info("candidate pools stored under %s", out_dir)


# -------------------------------------------------------------------------------- qrels
def download_qrels(specs: list[DatasetSpec], force: bool = False) -> None:
    """Export queries and qrels from ir_datasets into plain TREC-format text files.

    We materialise them so that (a) nobody needs ir_datasets at experiment time,
    (b) the exact judgement files are inspectable and checksummed in the manifest.
    """
    import ir_datasets

    manifest = _load_manifest()
    qdir, qrdir = paths.queries_dir(), paths.qrels_dir()
    qdir.mkdir(parents=True, exist_ok=True)
    qrdir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        q_path = qdir / f"{spec.name}.tsv"
        qr_path = qrdir / f"{spec.name}.txt"
        if (
            not force
            and _is_recorded(manifest, "queries", spec.name, q_path)
            and _is_recorded(manifest, "qrels", spec.name, qr_path)
        ):
            log.info("qrels      %-24s already present, skipping", spec.name)
            continue
        log.info("qrels      %-24s exporting from ir_datasets:%s", spec.name, spec.ir_datasets_id)
        ds = ir_datasets.load(spec.ir_datasets_id)

        n_qrels = 0
        judged: set[str] = set()
        with open(qr_path, "w", encoding="utf-8") as fh:
            for qrel in ds.qrels_iter():
                fh.write(f"{qrel.query_id} {qrel.iteration} {qrel.doc_id} {qrel.relevance}\n")
                judged.add(qrel.query_id)
                n_qrels += 1

        n_queries = 0
        with open(q_path, "w", encoding="utf-8") as fh:
            for query in ds.queries_iter():
                if query.query_id not in judged:
                    continue  # keep only judged queries (standard for TREC DL)
                text = " ".join(query.text.split())  # normalise whitespace / newlines
                fh.write(f"{query.query_id}\t{text}\n")
                n_queries += 1

        _record_file(
            manifest, "qrels", spec.name, qr_path, source=spec.ir_datasets_id, rows=n_qrels
        )
        _record_file(
            manifest, "queries", spec.name, q_path, source=spec.ir_datasets_id, rows=n_queries
        )
        _save_manifest(manifest)
        log.info("qrels      %-24s %d queries, %d judgements", spec.name, n_queries, n_qrels)


# ------------------------------------------------------------------------------- models
def _ensure_main_ref(local_path: str, revision: str) -> None:
    """Write ``refs/main`` -> revision so that a revision-less ``from_pretrained`` (as the
    authors' code calls it) resolves offline to the pinned snapshot. The hub only writes
    this pointer when downloading by branch name, not by commit hash."""
    ref = Path(local_path).parent.parent / "refs" / "main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    if not ref.exists() or ref.read_text().strip() != revision:
        ref.write_text(revision)


def _model_cache_ready(repo_id: str, revision: str) -> Path | None:
    """Return the current HF cache snapshot if it contains the pinned model revision."""
    repo_dir = paths.hf_home() / "hub" / f"models--{repo_id.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / revision
    if not snapshot.is_dir():
        return None
    ref = repo_dir / "refs" / "main"
    if not ref.exists() or ref.read_text().strip() != revision:
        return None
    return snapshot


def _pinned_revision(key: str) -> str | None:
    """The revision configs/models/<key>.yaml pins, so the runner's revision check passes."""
    from reproduction.config import load_model

    try:
        return load_model(key)["revision"]
    except FileNotFoundError:
        return None


def download_models(keys: list[str], force: bool = False) -> None:
    from huggingface_hub import HfApi, snapshot_download

    os.environ.setdefault("HF_HOME", str(paths.hf_home()))
    manifest = _load_manifest()
    api = HfApi()
    for key in keys:
        repo_id = MODELS[key]
        entry = manifest.get("models", {}).get(key)
        if entry and not force:
            cached_snapshot = _model_cache_ready(repo_id, entry["revision"])
            if cached_snapshot is not None:
                entry["local_path"] = str(cached_snapshot)
                _save_manifest(manifest)
                log.info(
                    "model      %-24s already present (%s), skipping", key, entry["revision"][:12]
                )
                continue
        revision = _pinned_revision(key) or api.model_info(repo_id).sha
        log.info("model      %-24s downloading %s @ %s", key, repo_id, revision[:12])
        local_path = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            allow_patterns=_MODEL_ALLOW_PATTERNS,
            # Mistral ships the same weights twice; transformers reads the sharded files
            ignore_patterns=["consolidated*"],
        )
        _ensure_main_ref(local_path, revision)
        size = sum(p.stat().st_size for p in Path(local_path).rglob("*") if p.is_file())
        manifest.setdefault("models", {})[key] = {
            "repo_id": repo_id,
            "revision": revision,
            "local_path": local_path,
            "bytes": size,
        }
        _save_manifest(manifest)
        log.info("model      %-24s done (%.1f GB)", key, size / 1e9)


# ---------------------------------------------------------------------------------- CLI
def _parse_datasets(values: list[str] | None) -> list[DatasetSpec]:
    if not values or values == ["all"]:
        return paper_order()  # alternative pools (e.g. dl19-qrels) are requested by name
    return [get_dataset(v) for v in values]


def _parse_models(values: list[str] | None) -> list[str]:
    if not values or values == ["all"]:
        return list(MODELS)
    unknown = [v for v in values if v not in MODELS]
    if unknown:
        raise SystemExit(f"unknown model key(s) {unknown}; known: {sorted(MODELS)}")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="capcal-download", description=__doc__.split("Usage")[0])
    sub = parser.add_subparsers(dest="what", required=True)

    p = sub.add_parser("candidates", help="BM25 candidate pools (RankLLM / Pyserini)")
    p.add_argument("--datasets", nargs="*", default=["all"])
    p.add_argument("--depth", type=int, default=100, choices=[100, 1000])
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("qrels", help="queries and qrels via ir_datasets")
    p.add_argument("--datasets", nargs="*", default=["all"])
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("models", help="model checkpoints into the Hugging Face cache")
    p.add_argument("--models", nargs="*", default=["all"], help=f"keys: {sorted(MODELS)}")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("all", help="candidates + qrels + models")
    p.add_argument("--datasets", nargs="*", default=["all"])
    p.add_argument("--models", nargs="*", default=["all"])
    p.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    os.environ.setdefault("HF_HOME", str(paths.hf_home()))
    paths.ensure_dirs()
    log.info("data root: %s", paths.data_root())

    if args.what in {"candidates", "all"}:
        download_candidates(_parse_datasets(args.datasets), getattr(args, "depth", 100), args.force)
    if args.what in {"qrels", "all"}:
        download_qrels(_parse_datasets(args.datasets), args.force)
    if args.what in {"models", "all"}:
        download_models(_parse_models(args.models), args.force)
    log.info("manifest: %s", paths.manifest_path())
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
