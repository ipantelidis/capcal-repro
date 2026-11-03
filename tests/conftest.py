"""Shared fixtures: a tiny on-disk dataset in RankLLM / TREC formats."""

import json

import pytest


def make_record(qid: str, n: int) -> dict:
    """One line of a RankLLM retrieve-results file with ``n`` candidates."""
    return {
        "query": {"text": f"query {qid}", "qid": qid},
        "candidates": [
            {
                "docid": f"{qid}-d{i}",
                "score": 10.0 - i,
                "doc": {"title": "T", "text": f"passage {i}"},
            }
            for i in range(n)
        ],
    }


@pytest.fixture
def tiny_dataset(tmp_path, monkeypatch):
    """A fake 'dl19' with two judged queries and one unjudged, wired via CAPCAL_DATA_ROOT.

    Query 1: candidate d3 is highly relevant, d0 marginally, and one relevant document
    lies outside the pool. Query 2: nothing relevant inside the pool.
    """
    monkeypatch.setenv("CAPCAL_DATA_ROOT", str(tmp_path))
    (tmp_path / "candidates").mkdir()
    (tmp_path / "qrels").mkdir()
    (tmp_path / "queries").mkdir()
    with open(tmp_path / "candidates" / "dl19_top100.jsonl", "w") as fh:
        for qid in ("1", "2", "unjudged"):
            fh.write(json.dumps(make_record(qid, 5)) + "\n")
    with open(tmp_path / "qrels" / "dl19.txt", "w") as fh:
        fh.write("1 0 1-d3 3\n1 0 1-d0 1\n1 0 1-outside 2\n")
        fh.write("2 0 2-outside 2\n")
    with open(tmp_path / "queries" / "dl19.tsv", "w") as fh:
        fh.write("1\tquery 1\n2\tquery 2\n")
    return tmp_path
