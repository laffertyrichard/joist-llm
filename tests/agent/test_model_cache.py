from pathlib import Path

import pytest

from joist_llm.agent.model_cache import ModelCache, ModelCacheError


def _partial_model(root: Path, model_id: str) -> Path:
    model = root / ("models--" + model_id.replace("/", "--"))
    (model / "blobs").mkdir(parents=True)
    (model / "blobs" / "weights.incomplete").write_bytes(b"partial")
    return model


def test_incomplete_model_cache_is_a_remove_candidate(tmp_path):
    cache_root = tmp_path / "hub"
    _partial_model(cache_root, "mlx-community/half-model")

    entry = ModelCache(cache_root).scan()[0]

    assert entry.model_id == "mlx-community/half-model"
    assert entry.status == "partial"
    assert entry.classification == "REMOVE_CANDIDATE"
    assert entry.disk_size == 7
    assert entry.runtime_memory_estimate is None


def test_active_model_cannot_be_removed(tmp_path):
    cache_root = tmp_path / "hub"
    _partial_model(cache_root, "mlx-community/active")
    cache = ModelCache(cache_root, active_model_ids={"mlx-community/active"})
    entry = cache.get("mlx-community/active")
    assert entry is not None and entry.classification == "KEEP"

    with pytest.raises(ModelCacheError, match="active model cannot be removed"):
        cache.remove(
            entry.model_id,
            expected_fingerprint=entry.fingerprint,
            allow_partial=True,
        )
    assert Path(entry.path).exists()
