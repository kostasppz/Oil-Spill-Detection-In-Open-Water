"""Tests for the safe, validation-led in-app retraining engine."""

from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import retraining as rt


def _png_bytes(value, rgb=True):
    array = np.full((12, 12, 3) if rgb else (12, 12), value, dtype=np.uint8)
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def _dataset_zip(extra_member=None):
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for split, count in (("train", 4), ("val", 2), ("test", 1)):
            for index in range(count):
                archive.writestr(
                    f"study/images/{split}/sample_{index}.png", _png_bytes(80 + index)
                )
                archive.writestr(
                    f"study/masks/{split}/sample_{index}.png",
                    _png_bytes(255 if index % 2 else 0, rgb=False),
                )
        if extra_member:
            archive.writestr(extra_member, b"unsafe")
    return buffer.getvalue()


def test_uploaded_dataset_is_extracted_discovered_and_audited(tmp_path):
    root = rt.extract_dataset_archive(_dataset_zip(), tmp_path / "dataset")
    pairs = rt.discover_dataset_pairs(root)
    audit = rt.audit_dataset(pairs)

    assert len(pairs["train"]) == 4
    assert len(pairs["validation"]) == 2
    assert len(pairs["test"]) == 1
    assert audit.train_positive == 2
    assert audit.train_clean == 2
    assert len(audit.fingerprint) == 16


def test_archive_path_traversal_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unsafe file path"):
        rt.extract_dataset_archive(_dataset_zip("../escape.txt"), tmp_path / "data")
    assert not (tmp_path / "escape.txt").exists()


def test_robust_loss_is_finite_and_differentiable():
    logits = torch.randn(3, 1, 16, 16, requires_grad=True)
    prediction = torch.sigmoid(logits)
    target = torch.zeros_like(prediction)
    target[0, :, 4:12, 5:13] = 1.0
    loss = rt.robust_segmentation_loss(prediction, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


class _TinySegmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Conv2d(3, 1, 1)

    def forward(self, inputs):
        return torch.sigmoid(self.layer(inputs))


def test_candidate_training_calibrates_and_serializes_checkpoint():
    images = torch.rand(8, 3, 16, 16)
    masks = torch.zeros(8, 1, 16, 16)
    masks[:4, :, 4:12, 4:12] = 1.0
    loader = DataLoader(TensorDataset(images, masks), batch_size=4, shuffle=False)
    config = rt.TrainingConfig(
        model_name="tiny", epochs=2, batch_size=4, patience=0,
        max_minutes=1, use_amp=False,
    )
    result = rt.train_candidate(
        _TinySegmenter(), loader, loader, config, device=torch.device("cpu")
    )

    assert result["epochs_completed"] == 2
    assert result["best_threshold"] in rt.THRESHOLD_GRID
    assert 0.0 <= result["best_metrics"]["iou"] <= 1.0
    state = torch.load(BytesIO(rt.checkpoint_bytes(result["model"])), weights_only=True)
    assert set(state) == set(result["model"].state_dict())

