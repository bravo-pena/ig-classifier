"""Load the Paso 2 model from a local directory or the Hugging Face Hub.

The published model is a joblib pickle of :class:`ig_classifier.model.Paso2Baseline`
(TF-IDF + logistic regression, ~27 MB) plus a ``meta.json`` with training
metadata. Only load pickles from the official repo or a directory you trust.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib

from .model import Paso2Baseline

DEFAULT_MODEL_REF = "bravo-pena/ig-classifier-1.0"
ENV_VAR = "IG_CLASSIFIER_MODEL"

_JOBLIB_NAME = "paso2_baseline.joblib"
_META_NAME = "meta.json"


def _looks_like_local_path(ref: str) -> bool:
    return (
        "\\" in ref
        or ":" in ref
        or ref.startswith((".", "/", "~"))
        or ref.count("/") != 1
    )


def _read_meta(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def load_model(ref: str | None = None) -> tuple[Paso2Baseline, dict]:
    """Resolve `ref` (arg > IG_CLASSIFIER_MODEL env var > official repo).

    A local directory must contain ``paso2_baseline.joblib``; anything that
    is not an existing path is treated as a Hugging Face repo id.
    Returns ``(model, meta)`` — ``meta`` is ``{}`` when meta.json is absent.
    """
    ref = ref or os.environ.get(ENV_VAR) or DEFAULT_MODEL_REF
    path = Path(ref)
    if path.is_dir():
        if not (path / _JOBLIB_NAME).exists():
            raise FileNotFoundError(
                f"Model directory {path} does not contain {_JOBLIB_NAME}"
            )
        return Paso2Baseline.load(path), _read_meta(path / _META_NAME)
    if _looks_like_local_path(ref):
        raise FileNotFoundError(
            f"Model directory not found: {ref!r} (expected a directory with "
            f"{_JOBLIB_NAME}, or a Hugging Face repo id like {DEFAULT_MODEL_REF!r})"
        )

    from huggingface_hub import hf_hub_download

    joblib_path = hf_hub_download(repo_id=ref, filename=_JOBLIB_NAME)
    model: Paso2Baseline = joblib.load(joblib_path)
    try:
        meta = _read_meta(Path(hf_hub_download(repo_id=ref, filename=_META_NAME)))
    except Exception:
        meta = {}
    return model, meta


def model_version_string(ref: str | None, meta: dict) -> str:
    """Human-readable provenance string for the output columns."""
    from . import __version__

    ref = ref or os.environ.get(ENV_VAR) or DEFAULT_MODEL_REF
    name = Path(ref).name if _looks_like_local_path(str(ref)) else ref
    date = meta.get("date")
    return f"ig-classifier-{__version__} [{name}]" + (f" ({date})" if date else "")
