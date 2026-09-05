"""Tests for detailed inference, quality checks and consensus gating."""

import numpy as np
import torch
from torch import nn

import detection as det


class _MeanModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def forward(self, inputs):
        return (inputs.mean(dim=1, keepdim=True) + self.anchor).clamp(0.0, 1.0)


def test_tiled_prediction_preserves_aspect_and_probability_range():
    image = np.zeros((120, 200, 3), dtype=np.uint8)
    image[30:70, 80:140] = 220
    probability = det.predict_tiled(
        _MeanModel().eval(), image, analysis_max=96, tta_level="off", batch_size=4
    )
    assert probability.shape == (58, 96)
    assert np.isfinite(probability).all()
    assert 0.0 <= probability.min() <= probability.max() <= 1.0


def test_capture_quality_is_bounded_and_explained():
    flat = np.full((64, 64, 3), 127, dtype=np.uint8)
    report = det.assess_image_quality(flat)
    assert 0.0 <= report["score"] <= 100.0
    assert report["grade"] in {"Good", "Usable", "Limited"}
    assert report["warnings"]


def test_low_ensemble_agreement_downgrades_a_positive_signal():
    native = np.zeros((64, 64), dtype=np.float32)
    native[16:48, 16:48] = 0.90
    full = np.kron(native, np.ones((4, 4), dtype=np.float32))
    agreement = np.full_like(full, 0.20)
    decision = det.decide_detection(
        native, full, user_threshold=0.65, agreement=agreement
    )
    assert decision["status"] == det.INCONCLUSIVE
    assert decision["ensemble_agreement"] < 0.55

