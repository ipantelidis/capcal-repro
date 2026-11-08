"""The authors' exact protocol: passage text, query filters and derived runs."""

import json

import pytest

from reproduction.data.authors_pool import convert_record, passage_text
from reproduction.data.loaders import load_instances, parse_rank_llm_record
from reproduction.data.registry import get_dataset
from reproduction.experiments.derive_filtered import derive_run
from reproduction.utils import write_jsonl


def _result(pid="d1", text="body", title="", score=1.5):
    return {"pid": pid, "text": text, "title": title, "bm25_score": score}


def test_passage_text_joins_title_with_newline():
    assert passage_text(_result(title="Head")) == "Head\nbody"
    assert passage_text(_result()) == "body"


def test_convert_record_produces_the_string_the_model_should_see():
    record = {"qid": 44, "q_text": "q", "bm25_results": [_result(title="Head")]}
    qid, text, candidates = parse_rank_llm_record(convert_record(record, 100))
    assert (qid, text) == ("44", "q")
    assert candidates[0].content() == "Head\nbody"


def test_convert_record_skips_empty_text_before_counting_candidates():
    results = [_result("a", text=""), _result("b"), _result("c")]
    converted = convert_record({"qid": 1, "q_text": "q", "bm25_results": results}, 100)
    assert [c["docid"] for c in converted["candidates"]] == ["b", "c"]


def test_convert_record_applies_depth_before_skipping():
    results = [_result("a", text=""), _result("b"), _result("c")]
    converted = convert_record({"qid": 1, "q_text": "q", "bm25_results": results}, 2)
    assert [c["docid"] for c in converted["candidates"]] == ["b"]


def test_convert_record_drops_query_without_results():
    assert convert_record({"qid": 1, "q_text": "q", "bm25_results": []}, 100) is None


def test_convert_record_keeps_the_querys_own_document():
    record = {"qid": "same", "q_text": "q", "bm25_results": [_result("same"), _result("x")]}
    assert [c["docid"] for c in convert_record(record, 100)["candidates"]] == ["same", "x"]


def test_convert_record_refuses_text_that_content_would_change():
    with pytest.raises(ValueError):
        convert_record({"qid": 1, "q_text": "q", "bm25_results": [_result(text=" padded ")]}, 100)


def test_authors_pools_do_not_remove_the_own_document():
    assert get_dataset("arguana").drop_self_candidate
    assert not get_dataset("arguana-authors").drop_self_candidate


def test_filter_uses_whole_pool_not_the_truncated_list(tiny_dataset, monkeypatch):
    spec = get_dataset("dl22-authors")
    monkeypatch.setattr(
        "reproduction.data.loaders.get_dataset",
        lambda _: type(spec)(
            **{**spec.__dict__, "qrels_of": "dl19", "candidates_of": "dl19", "name": "x"}
        ),
    )
    # Query 1's only in-pool positives are at ranks 1 and 4; query 2 has none in the pool.
    assert [i.query_id for i in load_instances("x", top_k=1)] == ["1"]


def _write_run(path, rows, dataset="dl22"):
    path.mkdir(parents=True)
    per_query = [
        {
            "query_id": q,
            "pool_base_nDCG@10": b,
            "pool_capcal_nDCG@10": c,
        }
        for q, b, c in rows
    ]
    write_jsonl(path / "per_query.jsonl", per_query)
    write_jsonl(path / "rankings.jsonl", [{"query_id": q} for q, _, _ in rows])
    metrics = {
        "pool": {
            "base": {"nDCG@10": sum(r[1] for r in rows) / len(rows)},
            "capcal": {"nDCG@10": sum(r[2] for r in rows) / len(rows)},
        }
    }
    (path / "metrics.json").write_text(
        json.dumps({"dataset": dataset, "n_queries": len(rows), "metrics": metrics})
    )


def test_derive_run_restricts_every_file_and_recomputes_means(tmp_path):
    source, target = tmp_path / "s", tmp_path / "t"
    _write_run(source, [("a", 0.0, 0.0), ("b", 0.5, 0.75), ("c", 1.0, 0.25)])
    derived = derive_run(source, target, "dl22-authors", {"b", "c"})
    assert derived["n_queries"] == 2
    assert derived["dropped_query_ids"] == ["a"]
    assert derived["metrics"]["pool"]["base"]["nDCG@10"] == pytest.approx(0.75)
    assert derived["metrics"]["pool"]["capcal"]["nDCG@10"] == pytest.approx(0.5)
    assert len((target / "per_query.jsonl").read_text().splitlines()) == 2
    assert len((target / "rankings.jsonl").read_text().splitlines()) == 2


def test_derive_run_refuses_inconsistent_source(tmp_path):
    source = tmp_path / "s"
    _write_run(source, [("a", 0.5, 0.5)])
    summary = json.loads((source / "metrics.json").read_text())
    summary["metrics"]["pool"]["base"]["nDCG@10"] = 0.9
    (source / "metrics.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="disagrees"):
        derive_run(source, tmp_path / "t", "dl22-authors", {"a"})


def test_derive_run_refuses_a_missing_query(tmp_path):
    source = tmp_path / "s"
    _write_run(source, [("a", 0.5, 0.5)])
    with pytest.raises(ValueError, match="requested"):
        derive_run(source, tmp_path / "t", "dl22-authors", {"a", "z"})
