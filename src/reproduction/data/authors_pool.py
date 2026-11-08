"""Build the BEIR candidate lists exactly as the authors' loader produces them.

``dataloader/beir_dataloader.py`` reads a pre-built ``beir-eval-bm25-top100/<name>.jsonl`` file.
The Hugging Face dataset of that name has the record format the loader documents. That it is
the authors' copy is inferred, not stated by them. Our RankLLM pools hold the same documents,
but the loader differs from our defaults in three ways that this module reproduces:

* passage text is ``title + newline + text``;
* queries with no retrieved document are dropped;
* the query's own document stays in the pool (ArguAna).

The result is written in the RankLLM format, so the rest of the pipeline is unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from reproduction.data.registry import DatasetSpec
from reproduction.utils import get_logger

log = get_logger(__name__)

AUTHORS_BEIR_REVISION = "22ddb297d609e442f6c70edabc6276ef172b6a28"


def passage_text(result: dict[str, Any]) -> str:
    """The string the authors' loader shows the model for one retrieved document."""
    text, title = result.get("text", ""), result.get("title", "")
    return f"{title}\n{text}".strip() if title else text


def convert_record(record: dict[str, Any], depth: int) -> dict[str, Any] | None:
    """One line of their file as one line of ours; ``None`` if their loader drops the query."""
    candidates = []
    for result in record.get("bm25_results", [])[:depth]:
        doc_id = result.get("pid")
        if not doc_id or not result.get("text"):
            continue  # the loader has no corpus to fall back on, so it skips these
        text = passage_text(result)
        if text != text.strip():
            raise ValueError(f"passage {doc_id} would be altered by Candidate.content()")
        candidates.append(
            {"docid": str(doc_id), "score": result.get("bm25_score"), "doc": {"text": text}}
        )
    if not candidates:
        return None
    return {
        "query": {"qid": str(record["qid"]), "text": record["q_text"]},
        "candidates": candidates,
    }


def build_authors_pool(spec: DatasetSpec, depth: int, target: Path) -> dict:
    """Write ``target`` and return provenance for the manifest."""
    from huggingface_hub import hf_hub_download

    if spec.pool != "authors-beir":
        raise ValueError(f"{spec.name} is not an authors-beir pool")
    cached = hf_hub_download(
        repo_id=spec.pool_repo,
        repo_type="dataset",
        filename=spec.pool_file,
        revision=AUTHORS_BEIR_REVISION,
    )
    n_written = n_dropped = 0
    with open(cached, encoding="utf-8") as fh, open(target, "w", encoding="utf-8") as out:
        for line in fh:
            converted = convert_record(json.loads(line), depth)
            if converted is None:
                n_dropped += 1
                continue
            out.write(json.dumps(converted, ensure_ascii=False) + "\n")
            n_written += 1
    log.info("%s: %d queries written, %d dropped", spec.name, n_written, n_dropped)
    return {
        "source": f"hf://datasets/{spec.pool_repo}/{spec.pool_file}@{AUTHORS_BEIR_REVISION}",
        "retriever": "pre-built BM25 file read by the authors' loader",
        "depth": depth,
        "queries": n_written,
        "dropped_queries": n_dropped,
    }
