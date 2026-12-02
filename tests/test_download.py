from reproduction.data import download


def test_model_cache_ready_is_scoped_to_hf_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("CAPCAL_DATA_ROOT", str(tmp_path))

    repo_id = "Qwen/Qwen3-0.6B"
    revision = "c1899de289a04d12100db370d81485cdf75e47ca"
    repo_dir = tmp_path / "hub" / "models--Qwen--Qwen3-0.6B"
    snapshot = repo_dir / "snapshots" / revision
    snapshot.mkdir(parents=True)

    assert download._model_cache_ready(repo_id, revision) is None

    ref = repo_dir / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text(revision)

    assert download._model_cache_ready(repo_id, revision) == snapshot
