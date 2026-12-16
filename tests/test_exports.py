"""The export helpers on a synthetic run tree: GPU time and SBU per run, and the README check
that every exported file is described (no GPU, no real runs)."""

import csv
import json

import pytest

from reproduction.analysis import exports as ex


def _run(root, dataset, *, seconds, gpu=None, derived=None):
    d = root / "runs" / "size-bias" / "qwen3-8b" / dataset / "authors" / "seed42"
    d.mkdir(parents=True)
    metrics = {"experiment": "size-bias", "model": "qwen3-8b", "dataset": dataset,
               "variant": "authors", "n_queries": 43, "n_failed": 1, "seconds_total": seconds}  # fmt: skip
    if derived:
        metrics["derived_from"] = derived
    (d / "metrics.json").write_text(json.dumps(metrics))
    if gpu:
        (d / "manifest.json").write_text(json.dumps({"hardware": {"gpu": gpu}}))
    return d


@pytest.fixture
def results(tmp_path, monkeypatch):
    root = tmp_path / "results"
    monkeypatch.setenv("CAPCAL_RESULTS_ROOT", str(root))
    return root


def test_run_rows_counts_gpu_time_once_and_sbu_only_on_h100(results):
    dirs = [
        _run(results, "dl22", seconds=1800, gpu="NVIDIA H100"),
        _run(results, "dl22-authors", seconds=1800, derived="dl22"),  # re-scored, no decoding
        _run(results, "dl21", seconds=3600, gpu="NVIDIA A100-SXM4-40GB MIG 3g.20gb"),
    ]
    rows = {row["dataset"]: row for row in ex.run_rows(dirs + dirs[:1])}  # duplicates collapse
    assert len(rows) == 3
    assert rows["dl22"]["folder"] == "results/runs/size-bias/qwen3-8b/dl22/authors/seed42"
    assert (rows["dl22"]["gpu_hours"], rows["dl22"]["sbu"]) == (0.5, 96)
    assert (rows["dl22-authors"]["gpu_hours"], rows["dl22-authors"]["sbu"]) == (0.0, "")
    assert (rows["dl21"]["gpu_hours"], rows["dl21"]["sbu"]) == (1.0, "")  # no MIG rate on record
    assert rows["dl21"]["failed_queries"] == 1


def test_readme_needs_a_description_for_every_file(results):
    runs = ex.run_rows([_run(results, "dl22", seconds=3600, gpu="NVIDIA H100")])
    tables, figures = results / "tables" / "study", results / "figures" / "study"
    tables.mkdir(parents=True)
    figures.mkdir(parents=True)
    (tables / "data.csv").write_text("a\n1\n")
    (figures / "plot.png").write_bytes(b"")
    with pytest.raises(ValueError, match="plot.png"):
        ex.write_readme(tables, figures, "study", "T", "about", {"data.csv": "the data"}, runs)

    ex.write_readme(
        tables, figures, "study", "T", "about", {"data.csv": "the data", "plot.png": "a plot"}, runs
    )
    readme = (tables / "README.md").read_text()
    assert "python -m reproduction.analysis.exports study" in readme
    assert "- `data.csv`: the data" in readme and "- `runs.csv`:" in readme
    assert "results/runs/size-bias/qwen3-8b/{dl22}/authors/seed42" in readme
    assert "1.0 GPU-hours of decoding, 192 SBU on H100" in readme
    assert "../../tables/study/README.md" in (figures / "README.md").read_text()
    with open(tables / "runs.csv") as fh:
        assert [row["dataset"] for row in csv.DictReader(fh)] == ["dl22"]


def test_unknown_study_is_rejected():
    with pytest.raises(SystemExit):
        ex.main(["no-such-study"])
