"""Position-bias measures on shuffled rankings."""

import numpy as np
import pytest

from reproduction.analysis.position_bias import (
    kendall_distance,
    position_rank_counts,
    spearman_input_output,
    summarise,
    tv_from_uniform,
    tv_null,
)


def _rows(ranker, n=20, k=10, n_queries=60, seed=0):
    """Fake shuffles.jsonl rows: ``ranker(permutation)`` returns candidates best first."""
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_queries):
        perms = [rng.permutation(n).tolist() for _ in range(k)]
        rows.append({"query_id": str(q), "n_candidates": n, "permutations": perms,
                     "preferences": [ranker(p) for p in perms]})  # fmt: skip
    return rows


def copy_input(permutation):
    """Maximal position bias: output is the input order."""
    return list(permutation)


def by_content(permutation):
    """No position bias: always the same order of candidates, whatever the input order."""
    return sorted(permutation)


def test_kendall_distance_bounds():
    assert kendall_distance([0, 1, 2, 3], [0, 1, 2, 3]) == 0
    assert kendall_distance([0, 1, 2, 3], [3, 2, 1, 0]) == 1
    assert kendall_distance([0, 1, 2], [1, 0, 2]) == pytest.approx(1 / 3)


def test_spearman_of_copying_is_one_and_of_reversal_is_minus_one():
    perm = [3, 0, 2, 1]
    assert spearman_input_output(perm, perm) == pytest.approx(1)
    assert spearman_input_output(perm, perm[::-1]) == pytest.approx(-1)


def test_counts_of_copying_ranker_are_diagonal():
    counts = position_rank_counts(_rows(copy_input, n_queries=3))
    assert np.array_equal(counts, np.diag(np.diag(counts)))
    assert counts.sum() == 3 * 10 * 20


def test_counts_skip_lists_of_other_length():
    rows = _rows(copy_input, n_queries=2) + _rows(copy_input, n=5, n_queries=2)
    assert position_rank_counts(rows).sum() == 2 * 10 * 20


def test_copying_ranker_is_maximally_biased():
    s = summarise(_rows(copy_input))
    assert s["tv"] == pytest.approx(0.95)
    assert s["spearman"] == pytest.approx(1)
    assert s["kendall"] > 0.4
    assert s["top1_from_first_position"] == pytest.approx(1)


def test_content_ranker_shows_no_bias():
    s = summarise(_rows(by_content, n_queries=400))
    assert s["kendall"] == 0
    assert abs(s["spearman"]) < 3 * s["spearman_se"] + 1e-9
    assert s["tv"] <= s["tv_null_p95"] * 1.5


def test_tv_null_is_seeded_and_small():
    a, b = tv_null(500, n_sim=20, seed=1), tv_null(500, n_sim=20, seed=1)
    assert np.array_equal(a, b)
    assert a.mean() < 0.1


def test_tv_of_uniform_counts_is_zero():
    assert tv_from_uniform(np.ones((20, 20))) == 0


@pytest.mark.parametrize("custom_output", [False, True])
def test_cli_separates_exports_and_preserves_out_override(monkeypatch, tmp_path, custom_output):
    import json

    from reproduction.analysis import position_bias

    monkeypatch.setenv("CAPCAL_RESULTS_ROOT", str(tmp_path / "results"))
    run = tmp_path / "runs" / "qwen3-0.6b" / "dl19" / "psc-k10" / "seed42"
    run.mkdir(parents=True)
    (run / "shuffles.jsonl").write_text(
        "\n".join(json.dumps(row) for row in _rows(copy_input, n_queries=2)) + "\n"
    )
    figures = []
    monkeypatch.setattr(position_bias, "plot_heatmaps", lambda data, path, title: figures.append(path))
    monkeypatch.setattr(position_bias, "plot_mean_rank", lambda data, path, title: figures.append(path))
    args = ["--shuffles-root", str(tmp_path / "runs")]
    if custom_output:
        args += ["--out", str(tmp_path / "custom")]
    assert position_bias.main(args) == 0
    tables = tmp_path / "custom" if custom_output else tmp_path / "results/tables/shuffled_position_bias/qwen3-0.6b"
    expected_figures = tmp_path / "custom" if custom_output else tmp_path / "results/figures/shuffled_position_bias/qwen3-0.6b"
    assert (tables / "base_dl19_counts.csv").exists()
    assert (tables / "base_summary.json").exists()
    assert figures == [expected_figures / "base_heatmaps.png", expected_figures / "base_mean_rank.png"]
    assert expected_figures.is_dir()
