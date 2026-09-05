"""Regression tests for the versioned Deep-SAR SOS source."""

from pathlib import Path

import pytest

import dataset


def _touch_layout(root: Path, *, legacy: bool = False):
    if legacy:
        directories = (
            root / "images" / "train",
            root / "masks" / "train",
            root / "images" / "val",
            root / "masks" / "val",
        )
    else:
        directories = tuple(
            root / "dataset" / split / sensor / kind
            for split in ("train", "test")
            for sensor in dataset.DEEP_SAR_SENSORS
            for kind in ("image", "label")
        )
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "sample.png").touch()


def test_resolve_versioned_deep_sar_layout(tmp_path):
    _touch_layout(tmp_path)
    assert dataset._resolve_deep_sar_root(str(tmp_path)) == str(
        tmp_path / "dataset"
    )


def test_reject_incomplete_deep_sar_layout(tmp_path):
    (tmp_path / "dataset" / "train" / "palsar" / "image").mkdir(
        parents=True
    )
    with pytest.raises(RuntimeError, match="expected version-1"):
        dataset._resolve_deep_sar_root(str(tmp_path))


def test_legacy_layout_remains_supported(tmp_path):
    _touch_layout(tmp_path, legacy=True)
    assert dataset._has_legacy_deep_sar_layout(str(tmp_path))


def test_builds_both_sensor_domains_without_copying(monkeypatch, tmp_path):
    _touch_layout(tmp_path)
    root = tmp_path / "dataset"
    monkeypatch.setattr(dataset, "download_dataset", lambda _data_dir: str(root))

    train, holdout, counts = dataset._deep_sar_datasets(target_size=64)

    assert len(train) == 2
    assert len(holdout) == 2
    assert counts == {
        "palsar_train": 1,
        "sentinel_train": 1,
        "palsar_holdout": 1,
        "sentinel_holdout": 1,
    }
