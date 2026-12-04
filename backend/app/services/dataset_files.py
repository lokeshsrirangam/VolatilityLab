"""Local-first, lazy access to the public VolatilityLab Hugging Face dataset."""
from __future__ import annotations

import logging
import os
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download

logger = logging.getLogger("volatilitylab.dataset")
ROOT = Path(__file__).resolve().parents[3]
_CACHE = Path(os.environ.get("VOLATILITYLAB_DATA_CACHE", "/tmp/volatilitylab-dataset-cache"))


def _safe_name(name: str) -> str:
    path = PurePosixPath(str(name).replace("\\", "/"))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("Dataset file path must be a relative path without parent traversal")
    normalized = path.as_posix()
    allowed = normalized.startswith(("data/features/", "data/raw/index/", "data/raw/spot/", "data/processed/options_clean/", "reports/"))
    if not allowed:
        raise ValueError("This data path is not available through the hosted dataset adapter")
    return normalized


def local_path(name: str) -> Path:
    return ROOT / _safe_name(name)


def get_dataset_file(name: str, *, required: bool = False) -> Path | None:
    """Return a local file or fetch its exact path once into the Hub disk cache."""
    relative = _safe_name(name)
    local = ROOT / relative
    if local.is_file():
        return local
    repo_id = os.environ.get("VOLATILITYLAB_HF_DATASET_ID", "").strip()
    if not repo_id:
        if required:
            raise FileNotFoundError(f"{relative} is missing locally and VOLATILITYLAB_HF_DATASET_ID is not configured")
        return None
    token = os.environ.get("HF_TOKEN") or os.environ.get("HF_HUB_TOKEN") or None
    try:
        return Path(hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=relative,
            token=token,
            cache_dir=str(_CACHE),
        ))
    except Exception as exc:
        logger.warning("Dataset file unavailable (%s): %s", relative, type(exc).__name__)
        if required:
            raise FileNotFoundError(f"Could not retrieve {relative} from configured dataset {repo_id}") from exc
        return None


def dataset_status() -> dict:
    repo_id = os.environ.get("VOLATILITYLAB_HF_DATASET_ID", "").strip()
    return {
        "configured": bool(repo_id),
        "repo_id": repo_id or None,
        "repo_type": "dataset",
        "access": "public_or_token_authenticated" if repo_id else "not_configured",
        "cache_directory": str(_CACHE),
        "cache_persistent": False,
        "note": "Render Free local cache is ephemeral; files are fetched on demand and retained for the current instance lifetime.",
    }
