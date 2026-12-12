import numpy as np
import pytest

from calibrate_screening import choose_threshold, summarize


def patch(peak):
    probability = np.zeros((64, 64), dtype=np.float32)
    probability[18:37, 22:41] = peak
    return probability


def test_scene_calibration_uses_clean_validation_and_actual_alerts():
    quiet = patch(0)
    quiet[32, 32] = 1  # A single hot pixel is too small to raise a scene alert.
    validation = {
        "water": [(quiet, False)] * 17 + [(patch(.635), False)] * 2 + [(patch(.87), False)],
        "oil": [(patch(.79), True), (patch(.31), True)],
    }
    cutoff, passed = choose_threshold(validation, .45)
    assert passed and cutoff == .64
    measured = summarize(validation, .45, cutoff)
    assert measured['pooled']['false_alert_rate'] == pytest.approx(.05)
    assert measured['pooled']['sensitivity'] == pytest.approx(.5)
    assert measured['by_source']['oil']['false_alert_rate'] is None


def test_scene_calibration_reports_unattainable_target():
    cutoff, passed = choose_threshold({'water': [(patch(.99), False)]}, .90)
    assert (cutoff, passed) == (.95, False)
