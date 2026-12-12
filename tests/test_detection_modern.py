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



def test_broad_candidate_only_reports_a_localized_screening_core():
    probabilities = np.full((64, 64), 0.4, dtype=np.float32)
    probabilities[12:36, 16:40] = 0.79
    result = det.decide_detection(probabilities, probabilities, 0.30,
                                  confirmation_threshold=0.63)
    assert result["candidate_cov"] == 1
    assert result["status"] == det.CONFIRMED_OIL
    assert result["localization_method"] == "screening_core"
    assert 0.12 < result["mask"].mean() < 0.15
    assert np.all(probabilities[result["mask"]] >= 0.63)


def test_uniform_scene_scores_do_not_create_a_full_frame_roi():
    for score, expected_scene_alert in [(0.48, False), (0.79, True)]:
        probabilities = np.full((64, 64), score, dtype=np.float32)
        result = det.decide_detection(probabilities, probabilities, 0.30,
                                      confirmation_threshold=0.63)
        assert result["scene_alert"] == expected_scene_alert
        assert result["status"] == det.INCONCLUSIVE
        assert result["localization_unresolved"]
        assert not result["mask"].any()


def test_mask_cleanup_preserves_water_enclosed_in_a_large_region():
    mask = np.ones((100, 100), dtype=bool)
    mask[30:60, 33:68] = False
    np.testing.assert_array_equal(det.clean_mask(mask), mask)


def test_tile_retry_localizes_a_flat_positive_using_strong_local_scores_only():
    global_scores = np.full((64, 64), 0.79, dtype=np.float32)
    tile_scores = np.full_like(global_scores, 0.50)
    tile_scores[20:40, 15:45] = 0.70
    result = det.decide_detection(
        global_scores, global_scores, 0.30, confirmation_threshold=0.63,
        tiled_probability=lambda: tile_scores,
    )
    assert result["status"] == det.CONFIRMED_OIL
    assert result["localization_method"] == "tiled_support"
    assert 0.14 < result["mask"].mean() < 0.15
    assert np.all(tile_scores[result["mask"]] >= 0.63)


def test_tiling_is_lazy_and_cannot_create_a_scene_alert():
    def unexpected_tile_request():
        raise AssertionError("A bounded screening core or a weak scene needs no tile retry")

    scores = np.full((64, 64), 0.45, dtype=np.float32)
    for peak, expected_method in [(0.8, "screening_core"), (0.50, "unresolved")]:
        scores[24:40, 24:40] = peak
        result = det.decide_detection(
            scores, scores, 0.30, confirmation_threshold=0.63,
            tiled_probability=unexpected_tile_request,
        )
        assert result["localization_method"] == expected_method


def test_a_second_saturated_view_still_abstains():
    scores = np.full((64, 64), 0.79, dtype=np.float32)
    result = det.decide_detection(scores, scores, 0.30, confirmation_threshold=0.63,
                                  tiled_probability=lambda: scores)
    assert result["scene_alert"]
    assert result["status"] == det.INCONCLUSIVE
    assert not result["mask"].any()
