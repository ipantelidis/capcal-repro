"""Export names change without renaming config IDs or saved-run directories."""

import pytest

from reproduction import paths


@pytest.mark.parametrize("experiment,relative", [
    ("table1", "main_reproduction/aggregate"),
    ("table1-exact", "main_reproduction/pool_restricted"),
    ("table1-significance", "main_reproduction/significance"),
    ("table1-standard", "query_sampling_seeds"),
    ("table5", "psc"),
    ("table6", "zephyr_rerankers"),
    ("custom-smoke-run", "custom-smoke-run"),
])
def test_export_paths_respect_results_root(monkeypatch, tmp_path, experiment, relative):
    monkeypatch.setenv("CAPCAL_RESULTS_ROOT", str(tmp_path))
    assert paths.tables_dir(experiment) == tmp_path / "tables" / relative
