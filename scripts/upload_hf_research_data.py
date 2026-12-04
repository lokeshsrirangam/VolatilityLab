"""Publish only the approved NIFTY research artifacts to a Hugging Face dataset."""
from __future__ import annotations

import os
from pathlib import Path
from getpass import getpass

from huggingface_hub import HfApi

from scripts.build_hf_dataset_manifest import ROOT, build_manifest

REPO_ID = os.environ.get("VOLATILITYLAB_HF_DATASET_ID", "lokesh7722/volatilitylab-data")
ALLOW_PATTERNS = [
    "data/features/**",
    "data/raw/index/NIFTY.parquet",
    "data/raw/spot/nifty_50_daily.csv",
    "data/processed/options_clean/**",
]
CARD = ROOT / "data/HF_DATASET_CARD.md"


def upload() -> None:
    if not CARD.is_file():
        raise FileNotFoundError(f"Dataset card missing: {CARD}")
    build_manifest()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HF_HUB_TOKEN")
    if not token:
        token = getpass("Fine-grained Hugging Face write token (input hidden): ")
    if not token.strip():
        raise RuntimeError("A Hugging Face write token is required for this one-time upload")
    api = HfApi(token=token)
    api.whoami()
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=False, exist_ok=True,
                    token=token)
    api.upload_file(path_or_fileobj=str(CARD), path_in_repo="README.md", repo_id=REPO_ID,
                    repo_type="dataset", commit_message="Add dataset card and attribution", token=token)
    api.upload_file(path_or_fileobj=str(ROOT / "reports/options_strategy_robustness.md"),
                    path_in_repo="reports/options_strategy_robustness.md", repo_id=REPO_ID,
                    repo_type="dataset", commit_message="Add saved strategy robustness report", token=token)
    api.upload_folder(folder_path=str(ROOT), repo_id=REPO_ID, repo_type="dataset",
                      allow_patterns=ALLOW_PATTERNS,
                      commit_message="Publish cleaned NIFTY research data and saved features",
                      token=token)
    print(f"Published approved research data to https://huggingface.co/datasets/{REPO_ID}")


if __name__ == "__main__":
    upload()
