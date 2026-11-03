import json

import pytest

from reproduction.data.loaders import load_instances, parse_rank_llm_record
from reproduction.data.schema import Candidate, RankingInstance
from tests.conftest import make_record


def test_parse_rank_llm_record_keeps_order_and_fields():
    qid, text, cands = parse_rank_llm_record(make_record("7", 3))
    assert (qid, text) == ("7", "query 7")
    assert [c.doc_id for c in cands] == ["7-d0", "7-d1", "7-d2"]
    assert cands[0].content() == "T passage 0"
    assert cands[0].content(include_title=False) == "passage 0"
    assert cands[2].rank == 3


def test_parse_accepts_alternative_payload_keys():
    record = make_record("1", 1)
    record["candidates"][0]["doc"] = {"pid": "x", "passage": "body via passage key"}
    _, _, cands = parse_rank_llm_record(record)
    assert cands[0].text == "body via passage key"
    record["candidates"][0]["doc"] = {"contents": "body via contents key"}
    _, _, cands = parse_rank_llm_record(record)
    assert cands[0].text == "body via contents key"


def test_load_instances_filters_unjudged_and_truncates(tiny_dataset):
    insts = load_instances("dl19", top_k=3)
    assert [i.query_id for i in insts] == ["1", "2"]
    assert all(len(i) == 3 for i in insts)
    assert insts[0].qrels == {"1-d3": 3, "1-d0": 1, "1-outside": 2}
    assert insts[0].candidate_relevance == [1, 0, 0]
    assert insts[0].num_relevant() == 3


def test_arguana_drops_the_query_document(tmp_path, monkeypatch):
    """BEIR's ignore_identical_ids: a candidate whose id equals the query id is removed."""
    monkeypatch.setenv("CAPCAL_DATA_ROOT", str(tmp_path))
    (tmp_path / "candidates").mkdir()
    (tmp_path / "qrels").mkdir()
    record = make_record("q1", 4)
    record["candidates"][0]["docid"] = "q1"  # the query itself ranked first by BM25
    with open(tmp_path / "candidates" / "arguana_top100.jsonl", "w") as fh:
        fh.write(json.dumps(record) + "\n")
    with open(tmp_path / "qrels" / "arguana.txt", "w") as fh:
        fh.write("q1 0 q1-d2 1\n")
    (inst,) = load_instances("arguana", top_k=3)
    assert "q1" not in inst.doc_ids
    assert inst.doc_ids == ["q1-d1", "q1-d2", "q1-d3"]  # filtered before truncation


def test_reordered_validates_permutation():
    inst = RankingInstance(
        dataset="x",
        query_id="q",
        query_text="t",
        candidates=[Candidate(doc_id=f"d{i}", text="") for i in range(3)],
    )
    assert inst.reordered([2, 1, 0]).doc_ids == ["d2", "d1", "d0"]
    with pytest.raises(ValueError):
        inst.reordered([0, 0, 1])
