from pathlib import Path

import pytest

from backend.app.services import dataset_files


def test_dataset_file_prefers_existing_local_copy(tmp_path, monkeypatch):
    local = tmp_path / "data/features/sample.csv"
    local.parent.mkdir(parents=True)
    local.write_text("x\n1\n")
    monkeypatch.setattr(dataset_files, "ROOT", tmp_path)
    monkeypatch.delenv("VOLATILITYLAB_HF_DATASET_ID", raising=False)
    assert dataset_files.get_dataset_file("data/features/sample.csv") == local


def test_remote_read_requests_only_exact_file(tmp_path, monkeypatch):
    requested = {}
    remote = tmp_path / "cached.parquet"
    remote.write_bytes(b"test-fixture")

    def download(**kwargs):
        requested.update(kwargs)
        return str(remote)

    monkeypatch.setattr(dataset_files, "ROOT", tmp_path / "empty")
    monkeypatch.setattr(dataset_files, "hf_hub_download", download)
    monkeypatch.setenv("VOLATILITYLAB_HF_DATASET_ID", "example/volatilitylab-data")
    monkeypatch.setenv("VOLATILITYLAB_DATA_CACHE", str(tmp_path / "cache"))
    result = dataset_files.get_dataset_file("data/processed/options_clean/expiry=2024-01-01/part-0.parquet", required=True)
    assert result == remote
    assert requested["repo_id"] == "example/volatilitylab-data"
    assert requested["filename"] == "data/processed/options_clean/expiry=2024-01-01/part-0.parquet"
    assert requested["repo_type"] == "dataset"
    assert "token" in requested and requested["token"] is None


@pytest.mark.parametrize("name", ["../secret.env", "/etc/passwd", "data/paper_trading/db.sqlite3"])
def test_unapproved_data_paths_are_rejected(name):
    with pytest.raises(ValueError):
        dataset_files.get_dataset_file(name)
