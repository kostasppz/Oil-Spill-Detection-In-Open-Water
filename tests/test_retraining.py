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


def _png_bytes(value, rgb=True, size=12):
    array = np.full((size, size, 3) if rgb else (size, size), value, dtype=np.uint8)
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def _dataset_zip(
    extra_member=None, *, all_clean=False, corrupt_image=False,
    mismatched_mask=False, clean_validation=False,
):
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for split, count in (("train", 4), ("val", 2), ("test", 1)):
            for index in range(count):
                archive.writestr(
                    f"study/images/{split}/sample_{index}.png",
                    (b"not an image" if corrupt_image and split == "train" and index == 0
                     else _png_bytes(80 + index)),
                )
                archive.writestr(
                    f"study/masks/{split}/sample_{index}.png",
                    _png_bytes(
                        (0 if all_clean or (clean_validation and split == "val")
                         else (255 if index % 2 else 0)),
                        rgb=False,
                        size=(8 if mismatched_mask and split == "train" and index == 0
                              else 12),
                    ),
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


def test_uploaded_dataset_rejects_all_empty_oil_masks(tmp_path):
    root = rt.extract_dataset_archive(
        _dataset_zip(all_clean=True), tmp_path / "dataset"
    )
    pairs = rt.discover_dataset_pairs(root)

    with pytest.raises(ValueError, match="Every training mask is empty"):
        rt.audit_dataset(pairs)


def test_uploaded_dataset_rejects_validation_without_oil_masks(tmp_path):
    root = rt.extract_dataset_archive(
        _dataset_zip(clean_validation=True), tmp_path / "dataset"
    )
    pairs = rt.discover_dataset_pairs(root)

    with pytest.raises(ValueError, match="Every validation mask is empty"):
        rt.audit_dataset(pairs)


def test_uploaded_dataset_rejects_corrupt_images_before_training(tmp_path):
    root = rt.extract_dataset_archive(
        _dataset_zip(corrupt_image=True), tmp_path / "dataset"
    )
    pairs = rt.discover_dataset_pairs(root)

    with pytest.raises(ValueError, match="Unreadable image/mask pair"):
        rt.audit_dataset(pairs)


def test_uploaded_dataset_rejects_misaligned_mask_dimensions(tmp_path):
    root = rt.extract_dataset_archive(
        _dataset_zip(mismatched_mask=True), tmp_path / "dataset"
    )
    pairs = rt.discover_dataset_pairs(root)

    with pytest.raises(ValueError, match="dimensions differ"):
        rt.audit_dataset(pairs)


def test_uploaded_subset_rejects_selection_without_positive_masks(tmp_path):
    root = rt.extract_dataset_archive(_dataset_zip(), tmp_path / "dataset")
    pairs = rt.discover_dataset_pairs(root)
    audit = rt.audit_dataset(pairs)

    with pytest.raises(ValueError, match="selected training subset"):
        rt.build_uploaded_loaders(
            pairs,
            target_size=16,
            batch_size=1,
            max_train=1,
            seed=42,
            audit=audit,
        )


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


def test_candidate_training_rejects_empty_loaders():
    empty = DataLoader(
        TensorDataset(torch.empty(0, 3, 16, 16), torch.empty(0, 1, 16, 16)),
        batch_size=2,
        shuffle=False,
    )
    images = torch.rand(2, 3, 16, 16)
    masks = torch.zeros(2, 1, 16, 16)
    masks[0, :, 4:12, 4:12] = 1.0
    populated = DataLoader(TensorDataset(images, masks), batch_size=2)
    config = rt.TrainingConfig(model_name="tiny", epochs=1, use_amp=False)

    with pytest.raises(ValueError, match="non-empty training"):
        rt.train_candidate(
            _TinySegmenter(), empty, populated, config, device=torch.device("cpu")
        )


def test_training_reports_batch_progress():
    images = torch.rand(4, 3, 16, 16)
    masks = torch.zeros(4, 1, 16, 16)
    masks[:2, :, 3:10, 3:10] = 1.0
    loader = DataLoader(TensorDataset(images, masks), batch_size=2)
    updates = []
    result = rt.train_candidate(
        _TinySegmenter(), loader, loader,
        rt.TrainingConfig(model_name="tiny", epochs=1, patience=0, use_amp=False),
        batch_progress_callback=lambda *values: updates.append(values),
        device=torch.device("cpu"),
    )

    assert len(updates) == len(loader)
    assert updates[-1][2:4] == (len(loader), len(loader))
    assert result["confirmation_threshold"] == result["best_threshold"]


def test_checkpoint_is_atomic_and_strictly_reloadable(tmp_path):
    model = _TinySegmenter().eval()
    payload = rt.checkpoint_bytes(model)
    path, digest = rt.write_candidate_checkpoint(payload, tmp_path, "tiny")
    loaded, verified_digest = rt.load_verified_checkpoint(
        path, _TinySegmenter, expected_sha256=digest
    )

    assert verified_digest == digest
    assert path.is_file()
    assert not list(tmp_path.glob("*.tmp"))
    assert set(loaded.state_dict()) == set(model.state_dict())


def test_quality_gate_fails_closed_on_weak_independent_test():
    validation = {"iou": 0.45, "recall": 0.80}
    weak_test = {"iou": 0.12, "recall": 0.70}
    assert rt.candidate_quality_gate(validation, weak_test)["passed"] is False


def test_saturated_half_precision_predictions_have_finite_loss():
    prediction = torch.tensor([[[[0.0, 1.0]]]], dtype=torch.float16, requires_grad=True)
    target = torch.tensor([[[[0.0, 1.0]]]])
    loss = rt.robust_segmentation_loss(prediction, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(prediction.grad).all()


def test_five_step_uploaded_run_has_valid_learning_rate_schedule():
    images = torch.rand(5, 3, 8, 8)
    masks = (images[:, :1] > 0.6).float()
    loader = DataLoader(TensorDataset(images, masks), batch_size=1)
    result = rt.train_candidate(
        _TinySegmenter(), loader, loader,
        rt.TrainingConfig(model_name="tiny", epochs=1, use_amp=False),
        device=torch.device("cpu"),
    )
    assert result["epochs_completed"] == 1
