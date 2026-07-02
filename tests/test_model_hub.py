import json

import pytest

from ig_classifier.model import Paso2Baseline
from ig_classifier.model_hub import ENV_VAR, load_model, model_version_string


@pytest.fixture()
def saved_model_dir(tiny_model, tmp_path):
    model_dir = tmp_path / "tiny"
    tiny_model.save(model_dir)
    (model_dir / "meta.json").write_text(
        json.dumps({"date": "2026-07-01", "taxonomy_version": "V4.0"}),
        encoding="utf-8")
    return model_dir


def test_load_from_local_directory(saved_model_dir):
    model, meta = load_model(str(saved_model_dir))
    assert isinstance(model, Paso2Baseline)
    assert meta["date"] == "2026-07-01"
    assert model.taxonomy.version == "V4.0"


def test_env_var_provides_default_ref(saved_model_dir, monkeypatch):
    monkeypatch.setenv(ENV_VAR, str(saved_model_dir))
    model, meta = load_model(None)
    assert isinstance(model, Paso2Baseline)


def test_missing_local_path_raises_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model directory not found"):
        load_model(str(tmp_path / "does_not_exist"))


def test_directory_without_joblib_raises(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="does not contain"):
        load_model(str(empty))


def test_model_version_string(saved_model_dir):
    s = model_version_string(str(saved_model_dir), {"date": "2026-07-01"})
    assert s.startswith("ig-classifier-")
    assert "tiny" in s and "2026-07-01" in s
