"""Integrity checks for the packaged and on-demand weight paths."""

import hashlib
from pathlib import Path

import gdown
import pytest

import model_store as store


@pytest.fixture
def weight_store(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    weights.mkdir()
    content = b"expected model bytes"
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(store, "MODEL_DIR", weights)
    monkeypatch.setattr(store, "MODEL_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(store, "load_results", lambda: {})
    monkeypatch.setattr(store, "MODEL_REMOTE_GDRIVE", {"DeepLabV3+": {"id": "test", "sha256": digest}})
    return weights / store.MODEL_FILES["DeepLabV3+"], content


def test_verified_local_weights_work_offline(weight_store, monkeypatch):
    path, content = weight_store
    path.write_bytes(content)
    monkeypatch.setattr(gdown, "download", lambda **kwargs: pytest.fail("unexpected download"))
    assert store.resolve_model_path("DeepLabV3+") == path


def test_failed_download_can_be_retried(weight_store, monkeypatch):
    path, content = weight_store
    path.write_bytes(b"partial local copy")
    attempts = iter([b"incomplete download", content])

    def download(*, output, **kwargs):
        Path(output).write_bytes(next(attempts))
        return output

    monkeypatch.setattr(gdown, "download", download)
    with pytest.raises(OSError, match="verify"):
        store.resolve_model_path("DeepLabV3+")
    assert list(store.MODEL_CACHE_DIR.iterdir()) == []
    cached = store.resolve_model_path("DeepLabV3+")
    assert cached.read_bytes() == content
    assert store.resolve_model_path("DeepLabV3+") == cached


def test_detector_ranking_uses_eligible_validation_sensitivity():
    def record(sensitivity, met, iou):
        return {
            "screening": {
                "validation_target_met": met,
                "validation": {"pooled": {"sensitivity": sensitivity}},
            },
            "calibrated_validation": {"iou": iou},
        }

    # The test score and an ineligible model's high sensitivity must never choose the default.
    sensitive = record(0.7, True, 0.25)
    selective = record(0.5, True, 0.85)
    ineligible = record(0.9, False, 0.9)
    ineligible["test_metrics"] = {"iou": 1.0}
    assert max([sensitive, selective, ineligible], key=store.validation_rank) is sensitive
    assert store.validation_rank(record(0.7, True, 0.30)) > store.validation_rank(sensitive)
    assert store.validation_rank({"calibrated_validation": {"iou": 0.4}}) > store.validation_rank({"val_ious": [0.8]})


def test_packaged_full_data_run_is_internally_consistent():
    from models import get_model_for_checkpoint
    from retraining import load_verified_checkpoint

    assert store.compact_available()
    for name, record in store.load_compact_results().items():
        checkpoint = store.MODEL_DIR / "compact" / store.MODEL_FILES[name]
        model, digest = load_verified_checkpoint(
            checkpoint, None, record["checkpoint_sha256"],
            model_from_state=lambda state: get_model_for_checkpoint(name, state),
        )
        assert model.family == name
        assert record["screening"]["checkpoint_sha256"] == digest
        assert record["test_metrics"]["images"] == sum(
            metrics["images"] for source, metrics in record["test_by_source"].items()
            if source != "clean_water"
        )
