"""CPU tests of the bridge to the authors' code (no model weights needed)."""

import logging

import pytest

from reproduction.config import load_experiment, load_model
from reproduction.data.schema import Candidate, RankingInstance
from reproduction.experiments.upstream import (
    RecordingMetrics,
    build_experiment_config,
    identifiers_to_positions,
    load_upstream,
    to_base_query,
)


def test_identifiers_to_positions_mirrors_upstream_normalisation():
    assert identifiers_to_positions([3, 1, 2], 3) == [2, 0, 1]
    # out of range and duplicates dropped, missing candidates not appended
    assert identifiers_to_positions([2, 2, 7, 1], 3) == [1, 0]
    assert identifiers_to_positions([], 3) == []


def test_recording_metrics_captures_rankings_and_delegates():
    class Inner:
        default_measures = ["x"]

        def compare_orders(self, a, b, rel, k=None):
            return {"original": {"a": 1.0}, "corrected": {"a": 2.0}, "improvements": {}}

    rec = RecordingMetrics(Inner())
    out = rec.compare_orders([1, 2], [2, 1], [0, 1])
    assert out["corrected"] == {"a": 2.0}
    assert rec.take() == ([1, 2], [2, 1])
    assert rec.take() is None  # cleared after reading
    assert rec.default_measures == ["x"]  # attribute access delegated


def test_configs_load_and_agree_on_revisions():
    exp = load_experiment("table1")
    assert set(exp["variants"]) == {"fixed-1.5", "fixed-2.0", "adaptive"}
    for key in exp["models"]:
        cfg = load_model(key)
        assert cfg["key"] == key
        assert len(cfg["revision"]) == 40
    # The paper reports 0.6B, 8B and Qwen2.5-7B; the 1.7B and 4B rows are our additions.
    assert set(exp["paper"]) == {"qwen3-0.6b", "qwen3-8b", "qwen2.5-7b-instruct"}
    assert set(exp["paper"]) <= set(exp["models"])
    for paper in exp["paper"].values():
        assert set(paper) == {"base", "capcal"}
        assert set(paper["base"]) == set(exp["datasets"])


@pytest.mark.filterwarnings("ignore")
def test_upstream_config_matches_released_scripts(tmp_path):
    api = load_upstream()  # imports torch/transformers; a few seconds, no weights
    exp = load_experiment("table1")
    cfg = build_experiment_config(
        api,
        repo_id="Qwen/Qwen3-0.6B",
        reranking=exp["reranking"],
        variant=exp["variants"]["fixed-1.5"],
        num_queries=10,
        seed=42,
        run_dir=tmp_path,
    )
    # values run_qwen_suite.sh passes to main.py
    assert cfg.model.max_length == 8192
    assert cfg.model.cache_use is True
    assert cfg.model.device == "auto"
    assert cfg.experiment.passages_per_query == 20
    assert cfg.experiment.bias_rate == 1.5
    assert cfg.experiment.experiment_type == "fixed"
    assert cfg.experiment.seed == 42
    assert cfg.experiment.same_passage_text == "This is a placeholder passage for bias testing"
    assert "You are RankLLM" in cfg.model.prompt_format  # their template, untouched
    # what we deliberately set differently from their defaults, and why
    assert cfg.model.local_files_only is True  # offline, pinned snapshot
    assert cfg.log.level == logging.WARNING  # their INFO logs both prompts per query
    assert cfg.log.resolve_path().is_relative_to(tmp_path)  # never into the submodule
    assert api.experiment_class("adaptive") is api.LLMExp_AdaptiveBias


def test_to_base_query_uses_title_plus_text():
    api = load_upstream()
    inst = RankingInstance(
        dataset="x", query_id="q", query_text="t",
        candidates=[Candidate(doc_id="d1", text="body", title="Title"), Candidate(doc_id="d2", text="b2")],
        qrels={"d2": 2},
    )  # fmt: skip
    q = to_base_query(api, inst)
    assert q.query_id == "q"
    assert list(q.passages) == ["Title body", "b2"]
    assert list(q.passage_ids) == ["d1", "d2"]
    assert list(q.relevance_scores) == [0, 2]
