"""Turn the downloaded files into :class:`RankingInstance` objects.

Three sources are combined per dataset:

* ``data/candidates/<name>_top<depth>.jsonl``: RankLLM retrieve-results format, one query
  per line with its ordered BM25 candidates and their text;
* ``data/qrels/<name>.txt``: TREC qrels (``qid iteration docid grade``), *all* judged docs;
* ``data/queries/<name>.tsv``: judged queries (used for text when the candidates file
  carries none, and to decide which queries are evaluable).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from reproduction import paths
from reproduction.data.registry import DatasetSpec, get_dataset
from reproduction.data.schema import Candidate, RankingInstance
from reproduction.utils import get_logger, read_jsonl

log = get_logger(__name__)

# Keys under which RankLLM / Pyserini store the passage body, in order of preference.
_TEXT_KEYS = ("text", "passage", "segment", "contents", "content", "body")


# ----------------------------------------------------------------------------- parsing
def _doc_text_and_title(doc: Any) -> tuple[str, str]:
    """Extract (text, title) from a candidate's ``doc`` payload, whatever its shape."""
    if doc is None:
        return "", ""
    if isinstance(doc, str):
        return doc, ""
    if not isinstance(doc, dict):
        return str(doc), ""
    title = str(doc.get("title") or "")
    for key in _TEXT_KEYS:
        value = doc.get(key)
        if isinstance(value, str) and value.strip():
            return value, title
    # Pyserini "raw" documents are sometimes nested as a JSON string under "raw".
    raw = doc.get("raw")
    if isinstance(raw, str) and raw.strip():
        return raw, title
    return "", title


def parse_rank_llm_record(record: dict[str, Any]) -> tuple[str, str, list[Candidate]]:
    """Parse one line of a RankLLM retrieve-results file.

    Expected shape::

        {"query": {"text": ..., "qid": ...},
         "candidates": [{"docid": ..., "score": ..., "doc": {...}}, ...]}

    Returns ``(query_id, query_text, candidates)`` with candidates in file order.
    """
    query = record.get("query", {})
    if isinstance(query, dict):
        query_id = str(query.get("qid", query.get("query_id", "")))
        query_text = str(query.get("text", query.get("query", "")))
    else:  # very old format: {"query": "...", "hits": [...]}
        query_id = str(record.get("qid", record.get("query_id", "")))
        query_text = str(query)

    raw_candidates = record.get("candidates", record.get("hits", []))
    candidates: list[Candidate] = []
    for rank, item in enumerate(raw_candidates, start=1):
        doc_id = str(item.get("docid", item.get("doc_id", item.get("pid", ""))))
        text, title = _doc_text_and_title(item.get("doc", item.get("content")))
        score = item.get("score", item.get("bm25_score"))
        candidates.append(
            Candidate(
                doc_id=doc_id,
                text=text,
                title=title,
                score=float(score) if score is not None else None,
                rank=int(item.get("rank", rank)),
            )
        )
    if not query_id:
        raise ValueError("record without query id")
    return query_id, query_text, candidates


# ------------------------------------------------------------------------------ readers
def load_qrels(name: str, path: Path | None = None) -> dict[str, dict[str, int]]:
    spec = get_dataset(name)
    path = path or paths.qrels_dir() / f"{spec.judgements_name}.txt"
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 4:
                continue
            qid, _, doc_id, grade = parts[0], parts[1], parts[2], parts[3]
            if int(grade) < 0:
                continue  # negative grades mark withdrawn judgements (TREC-COVID); treat as unjudged
            qrels[qid][doc_id] = int(grade)
    return dict(qrels)


def load_queries(name: str, path: Path | None = None) -> dict[str, str]:
    spec = get_dataset(name)
    path = path or paths.queries_dir() / f"{spec.judgements_name}.tsv"
    queries: dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            qid, _, text = line.partition("\t")
            queries[qid] = text
    return queries


def candidates_path(spec: DatasetSpec, depth: int) -> Path:
    return paths.candidates_dir() / f"{spec.candidates_name}_top{depth}.jsonl"


def load_instances(
    name: str,
    *,
    depth: int = 100,
    top_k: int | None = None,
    require_judged: bool = True,
    query_ids: set[str] | None = None,
) -> list[RankingInstance]:
    """Load a dataset as a list of :class:`RankingInstance`.

    Args:
        name: dataset key or alias (see :mod:`reproduction.data.registry`).
        depth: which downloaded pool to read (100 or 1000 candidates per query).
        top_k: if given, truncate each candidate list to its first ``top_k`` entries
            (the paper reranks the top 20).
        require_judged: drop queries without any relevance judgement (standard practice
            for TREC DL; all retained queries are then evaluable).
        query_ids: optional explicit subset of queries to keep.

    Instances are returned in file order, which is deterministic.
    """
    spec = get_dataset(name)
    cand_path = candidates_path(spec, depth)
    if not cand_path.exists():
        raise FileNotFoundError(
            f"{cand_path} not found; run `repro-download candidates --datasets {spec.name} --depth {depth}`"
        )
    qrels = load_qrels(spec.name)
    queries_path = paths.queries_dir() / f"{spec.judgements_name}.tsv"
    queries = load_queries(spec.name) if queries_path.exists() else {}

    instances: list[RankingInstance] = []
    skipped_unjudged = 0
    dropped_no_relevant = 0
    for record in read_jsonl(cand_path):
        qid, qtext, candidates = parse_rank_llm_record(record)
        if query_ids is not None and qid not in query_ids:
            continue
        if require_judged and qid not in qrels:
            skipped_unjudged += 1
            continue
        if not qtext:
            qtext = queries.get(qid, "")
        if spec.drop_self_candidate:
            # BEIR convention (ignore_identical_ids): the query's own document is not a
            # valid result. Done before truncation so the pool keeps its intended size.
            candidates = [c for c in candidates if c.doc_id != qid]
        if spec.drop_queries_without_relevant and not any(
            qrels.get(qid, {}).get(c.doc_id, 0) > 0 for c in candidates
        ):
            # The authors' DL21-23 loader: judged on the whole pool, before truncation.
            dropped_no_relevant += 1
            continue
        if top_k is not None:
            candidates = candidates[:top_k]
        instances.append(
            RankingInstance(
                dataset=spec.name,
                query_id=qid,
                query_text=qtext,
                candidates=candidates,
                qrels=dict(qrels.get(qid, {})),
            )
        )
    if skipped_unjudged:
        log.info("%s: skipped %d unjudged queries", spec.name, skipped_unjudged)
    if dropped_no_relevant:
        log.info("%s: dropped %d queries with no relevant passage", spec.name, dropped_no_relevant)
    log.info(
        "%s: loaded %d queries x up to %d candidates (pool depth %d)",
        spec.name,
        len(instances),
        top_k or depth,
        depth,
    )
    return instances
