"""Build the authors' DL19/DL20 candidate lists ("qrels-order" pools).

The upstream loader (``dataloader/dl_19_20DataLoader.py``) declares the Hugging Face dataset
``whybe-choi/trec-dl-{19,20}`` the only data source for TREC DL 2019/2020. The published
repositories (``whybe-choi/trec-dl-2019`` and ``-2020``) hold only the corpus, the queries
and the official qrels, no retrieval run. The loader therefore builds each query's candidate
list from the qrels rows *in file order* and the experiment reranks the first ``depth``
of them. This module reproduces that list in the RankLLM file format our loaders read, so the
rest of the pipeline is unchanged. Passage texts come from ``ir_datasets`` (MS MARCO v1).
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from reproduction.data.registry import DatasetSpec
from reproduction.utils import get_logger

log = get_logger(__name__)

QRELS_FILENAME = "qrels/test.jsonl"


def group_qrels_rows(rows: Iterable[dict], depth: int) -> dict[str, list[tuple[str, int]]]:
    """Group ``{"query-id", "corpus-id", "score"}`` rows per query, keeping file order.

    Returns, per query, the first ``depth`` ``(doc_id, grade)`` pairs, exactly as the
    upstream loader keeps them (no sorting, no filtering of grade-0 rows).
    """
    per_query: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for row in rows:
        per_query[str(row["query-id"])].append((str(row["corpus-id"]), int(row["score"])))
    return {qid: docs[:depth] for qid, docs in per_query.items()}


def build_qrels_order_pool(
    spec: DatasetSpec, depth: int, target: Path, queries: dict[str, str]
) -> dict:
    """Write ``target`` (RankLLM format) and return provenance for the manifest."""
    import ir_datasets
    from huggingface_hub import HfApi, hf_hub_download

    if spec.pool != "qrels-order":
        raise ValueError(f"{spec.name} is not a qrels-order pool")
    info = HfApi().dataset_info(spec.pool_repo)
    cached = hf_hub_download(
        repo_id=spec.pool_repo, repo_type="dataset", filename=QRELS_FILENAME, revision=info.sha
    )
    with open(cached, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    pools = group_qrels_rows(rows, depth)

    corpus_id = spec.ir_datasets_id.split("/")[0]  # e.g. msmarco-passage
    docs = ir_datasets.load(corpus_id).docs_store()
    n_written = 0
    with open(target, "w", encoding="utf-8") as out:
        for qid, candidates in pools.items():
            if qid not in queries:
                log.warning("%s: query %s has no text, skipped", spec.name, qid)
                continue
            record = {
                "query": {"qid": qid, "text": queries[qid]},
                "candidates": [
                    {"docid": doc_id, "score": None, "doc": {"text": docs.get(doc_id).text}}
                    for doc_id, _ in candidates
                ],
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            n_written += 1
    log.info(
        "%s: %d queries, first %d qrels rows each, from %s",
        spec.name,
        n_written,
        depth,
        spec.pool_repo,
    )
    return {
        "source": f"hf://datasets/{spec.pool_repo}/{QRELS_FILENAME}@{info.sha}",
        "retriever": "none: qrels rows in file order (upstream dl_19_20DataLoader behaviour)",
        "corpus": corpus_id,
        "depth": depth,
        "queries": n_written,
    }
