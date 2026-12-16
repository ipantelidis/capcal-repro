"""The family-bias analysis on a synthetic run tree (no GPU, no real runs).

The key check: on the same runs, every measure equals the one ``size_bias`` computes, so the
family table and the size table are directly comparable.
"""

import gzip
import json

import numpy as np
import pytest

pytest.importorskip("scipy")

from reproduction.analysis import family_bias as fb  # noqa: E402
from reproduction.analysis import rq2_rq3 as r  # noqa: E402
from reproduction.analysis import size_bias as sb  # noqa: E402

N = 20
SETS = list(dict.fromkeys(r.EVAL_SETS + r.TRACE_SETS))


def _write_run(root, exp, model, dataset, variant, *, seed, n_queries=6, first_bias=0.0):
    """One run folder with per-query scores, full rankings and first/second-step traces."""
    rng = np.random.default_rng(seed)
    d = root / "runs" / exp / model / dataset / variant / "seed42"
    d.mkdir(parents=True)
    per_query, rankings, traces = [], [], []
    for q in range(n_queries):
        qid = f"{dataset}-{q}"
        base = rng.permutation(N) + 1
        if rng.random() < first_bias:  # position 1 moved to the top
            base = np.concatenate([[1], base[base != 1]])
        capcal = rng.permutation(N) + 1
        per_query.append(
            {"query_id": qid, "pool_base_nDCG@10": float(rng.random()),
             "pool_capcal_nDCG@10": float(rng.random())}
        )  # fmt: skip
        rankings.append(
            {"query_id": qid, "base_identifiers": base.tolist(),
             "capcal_identifiers": capcal.tolist(),
             "base_doc_ids": [f"{qid}-p{i}" for i in base],
             "capcal_doc_ids": [f"{qid}-p{i}" for i in capcal]}
        )  # fmt: skip
        real, same = rng.random(N) + 0.01, rng.random(N) + 0.01
        steps = [
            {"candidates": list(range(1, N + 1)), "real": real.tolist(), "same": same.tolist(),
             "alpha": float(rng.choice([1.2, 2.0])), "entropy": 1.0, "chosen": int(capcal[0])},
            {"candidates": [1, 2], "real": [0.5, 0.5], "same": [0.5, 0.5], "alpha": 2.0,
             "entropy": 0.7, "chosen": 1},
            {"candidates": [2], "real": [1.0], "same": [1.0], "alpha": 0.0, "entropy": 0.0,
             "chosen": 2},
        ]  # fmt: skip
        traces.append({"query_id": qid, "base": [], "capcal": steps})
    with open(d / "per_query.jsonl", "w") as fh:
        fh.writelines(json.dumps(x) + "\n" for x in per_query)
    with open(d / "rankings.jsonl", "w") as fh:
        fh.writelines(json.dumps(x) + "\n" for x in rankings)
    with gzip.open(d / "trace.jsonl.gz", "wt") as fh:
        fh.writelines(json.dumps(x) + "\n" for x in traces)
    (d / "metrics.json").write_text("{}")


def _write_row(root, exp, model, variant, seed, **kw):
    for k, dataset in enumerate(SETS):
        _write_run(root, exp, model, dataset, variant, seed=seed * 100 + k, **kw)


@pytest.fixture
def results(tmp_path, monkeypatch):
    """Results root, and qrels where the passages at input positions 1 (grade 3) and 7
    (grade 1, not counted as relevant) of every DL19/DL20 query are judged."""
    monkeypatch.setenv("CAPCAL_RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("CAPCAL_DATA_ROOT", str(tmp_path / "data"))
    (tmp_path / "data" / "qrels").mkdir(parents=True)
    for dataset, name in (("dl19-qrels", "dl19"), ("dl20-qrels", "dl20")):
        judged = ((1, 3), (7, 1))
        lines = [f"{dataset}-{q} 0 {dataset}-{q}-p{p} {g}\n" for q in range(6) for p, g in judged]
        (tmp_path / "data" / "qrels" / f"{name}.txt").write_text("".join(lines))
    return tmp_path


def test_measures_equal_size_bias(results):
    _write_row(results, "size-bias", "qwen3-4b", "authors", seed=1, first_bias=0.5)
    dirs = fb.locate("qwen3-4b", "authors", SETS)

    ours = fb.effectiveness(dirs, r.EVAL_SETS)
    theirs = sb.effectiveness("qwen3-4b", "authors")
    for key in ("n", "base", "capcal", "gain", "ci", "p"):
        assert ours[key] == pytest.approx(theirs[key])
    for system in sb.SYSTEMS:
        ours_b = fb.ranking_bias(dirs, system)
        theirs_b = sb.ranking_bias("qwen3-4b", "authors", system)
        for key in ("n", "first", "ci", "tv"):
            assert ours_b[key] == pytest.approx(theirs_b[key])
        assert fb.mean_output_rank(dirs, system) == pytest.approx(
            sb.mean_output_rank("qwen3-4b", "authors", system).tolist()
        )
    t_ours, t_theirs = fb.trace_stats(dirs), sb.traces("qwen3-4b", "authors")
    assert t_ours["prior_first"] == pytest.approx(t_theirs["prior_first"])
    assert t_ours["alpha_capped"] == pytest.approx(t_theirs["alpha_capped"])


def test_profiles_are_normalised_first_step_probabilities(results):
    _write_row(results, "family-bias", "gemma-3-4b-it", "sequence", seed=2)
    t = fb.trace_stats(fb.locate("gemma-3-4b-it", "sequence", SETS))
    assert sum(t["real_profile"]) == pytest.approx(1.0)
    assert sum(t["prior_profile"]) == pytest.approx(1.0)
    assert -1.0 <= t["profile_r"] <= 1.0
    assert t["real_mass_first"] > 0.2  # 20 identifiers of 0.01 to 1.01 each
    assert t["real_mass_first_below_0.001"] == 0
    # one capped step (alpha 2.0 at step 2) out of two steps with more than one candidate,
    # plus step 1 capped about half the time
    assert 0.5 <= t["alpha_capped"] <= 1.0


def test_collect_skips_incomplete_rows_and_prefers_family_runs(results):
    _write_row(results, "size-bias", "qwen3-4b", "authors", seed=3)
    _write_row(results, "family-bias", "qwen3-4b", "sequence", seed=4)
    _write_row(results, "family-bias", "gemma-3-4b-it", "authors", seed=5, first_bias=1.0)
    _write_row(results, "family-bias", "gemma-3-4b-it", "sequence", seed=6)
    _write_row(results, "size-bias", "gemma-3-4b-it", "sequence", seed=7)  # must be ignored
    for dataset in SETS[:-1]:  # Mistral sequence is incomplete: one set missing
        _write_run(results, "family-bias", "mistral-7b-instruct-v0.3", dataset, "sequence", seed=8)

    data = fb.collect()
    got = {(row["model"], row["variant"]): row for row in data["rows"]}
    assert set(got) == {
        ("qwen3-4b", "authors"),
        ("qwen3-4b", "sequence"),
        ("gemma-3-4b-it", "authors"),
        ("gemma-3-4b-it", "sequence"),
    }
    assert got["qwen3-4b", "authors"]["source"] == "size-bias"
    assert got["gemma-3-4b-it", "sequence"]["source"] == "family-bias"
    assert got["gemma-3-4b-it", "authors"]["bias"]["base"]["first"] == 1.0
    assert any("mistral-7b-instruct-v0.3/sequence" in m and SETS[-1] in m for m in data["missing"])
    assert all(0 <= row["ndcg"]["p_holm"] <= 1 for row in data["rows"])
    assert data["beir"] == []


def test_relevant_by_position_is_single_passage_ndcg(results):
    # position 1 is always moved to the top of the base ranking: nDCG@10 = 1 / log2(2) = 1
    _write_row(results, "family-bias", "llama-3.2-3b-instruct", "sequence", seed=13,
               first_bias=1.0)  # fmt: skip
    data = fb.collect()
    rel = data["rows"][0]["relevant"]
    assert rel["base"]["n"] == [12] + [0] * (N - 1)  # 2 sets x 6 queries, grade 1 not counted
    assert rel["base"]["mean"][0] == pytest.approx(1.0)
    assert rel["base"]["all"] == pytest.approx(1.0)
    capcal = rel["capcal"]["mean"][0]  # random rank: 1 / log2(1 + rank) within the top 10
    assert 0.0 <= capcal < 1.0


def test_single_bracket_run_replaces_the_family_in_figures_not_tables(results):
    _write_row(results, "family-bias", "gemma-3-4b-it", "authors", seed=10)
    _write_row(results, "family-bias", "gemma-3-4b-it", "sequence", seed=11)
    _write_row(results, "family-bias", "gemma-3-4b-it", "sequence-single", seed=12)
    _write_row(results, "family-bias", "mistral-7b-instruct-v0.3", "authors", seed=13)
    data = fb.collect()
    variants = ["authors", "sequence", "sequence-single"]
    assert [row["variant"] for row in data["rows"]] == [*variants, "authors"]
    panels = fb._panels(data, "sequence")
    assert [name for name, _ in panels] == [
        "Qwen3-4B", "Llama-3.2-3B", "Gemma-3-4B", "Mistral-7B",
    ]  # fmt: skip
    assert panels[2][1]["variant"] == "sequence-single"
    # scatter figures: Gemma only with one bracket; other families keep every variant
    assert [(row["model"][:5], row["variant"]) for row in fb._figure_rows(data)] == [
        ("gemma", "sequence-single"), ("mistr", "authors"),
    ]  # fmt: skip
    assert fb._marker(panels[2][1])["label"] == "Gemma-3-4B, sequence"
    gain = fb.table_gain(data)  # the tables keep all three Gemma rows
    for cells in ("Gemma-3-4B & digits &", " & sequence & ", r" & sequence, one \texttt{[} & "):
        assert cells in gain
    assert r"single \texttt{[}" in gain


def test_collect_fails_clearly_without_runs(results):
    with pytest.raises(fb.MissingRunsError, match="no complete"):
        fb.collect()


def test_main_writes_tables_figures_and_json(results, tmp_path):
    pytest.importorskip("matplotlib")
    _write_row(results, "family-bias", "gemma-3-4b-it", "sequence", seed=9)
    _write_row(results, "family-bias", "llama-3.2-3b-instruct", "sequence", seed=10)
    out = tmp_path / "paper"
    assert fb.main(["--out", str(out)]) == 0
    for name in ("table_family_gain", "table_family_bias"):
        tex = (out / "tables" / f"{name}.tex").read_text()
        assert "Gemma-3-4B" in tex and "Llama-3.2-3B" in tex
    assert not (out / "tables" / "table_family_beir.tex").exists()
    for name in ("family_bias_by_model_sequence", "family_bias_prior_sequence",
                 "family_bias_gain_vs_bias", "family_bias_ndcg_vs_bias",
                 "family_bias_relevant_position_sequence"):  # fmt: skip
        assert (out / "figures" / f"{name}.pdf").exists()
    data = json.loads((out / "family_bias.json").read_text())
    assert len(data["rows"]) == 2
