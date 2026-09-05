"""Regression tests for clean-water behavior and detection consistency."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageOps

import detection as det
from models import get_model


ROOT = Path(__file__).resolve().parents[1]
TARGET_SIZE = 64
CLEAN_IMAGES = (
    ROOT / "attached_assets" / "IMG_20260611_114400_1781762749167.jpg",
    ROOT / "attached_assets" / "IMG_20260608_144710_1781762774732.jpg",
)
LOCAL_MODELS = {
    "CNN": ROOT / "saved_models" / "CNN.pth",
    "Hybrid CNN-Transformer": ROOT / "saved_models" / "Hybrid_CNN-Transformer.pth",
}


def _preprocess(path):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    resized = image.resize((TARGET_SIZE, TARGET_SIZE), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return tensor, np.asarray(image)


def _load_local_model(name):
    path = LOCAL_MODELS[name]
    if not path.exists():
        pytest.skip(f"Local checkpoint is not available: {path.name}")
    model = get_model(name)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


@pytest.mark.parametrize("model_name", tuple(LOCAL_MODELS))
@pytest.mark.parametrize("image_path", CLEAN_IMAGES)
def test_clean_water_is_not_confirmed_as_oil(model_name, image_path):
    """Known clean-water controls must not trigger a confirmed alert."""
    model = _load_local_model(model_name)
    tensor, display = _preprocess(image_path)
    probability_small = det.predict_prob(model, tensor, tta_level="high")
    probability_full = det.refine_probability(probability_small, display)
    decision = det.decide_detection(
        probability_small, probability_full, user_threshold=0.65
    )
    assert decision["status"] != det.CONFIRMED_OIL


def test_confirmed_detection_always_has_a_visible_mask():
    """A confirmed result must carry a non-empty aligned segmentation mask."""
    probability_small = np.zeros((64, 64), dtype=np.float32)
    probability_small[20:40, 20:40] = 0.85
    display = np.zeros((256, 256, 3), dtype=np.uint8)
    probability_full = det.refine_probability(probability_small, display)

    for threshold in (0.65, 0.85, 0.90):
        decision = det.decide_detection(
            probability_small, probability_full, user_threshold=threshold
        )
        assert decision["status"] == det.CONFIRMED_OIL
        assert decision["mask"].any()
        assert decision["info"]["coverage_pct"] > 0.0


def test_detailed_mode_uses_whole_scene_confirmation_on_clean_water():
    """A confident local crop cannot override a calm whole-scene assessment."""
    model = _load_local_model("Hybrid CNN-Transformer")
    tensor, display = _preprocess(CLEAN_IMAGES[1])
    detailed_probability = det.predict_tiled(
        model, display, analysis_max=192, tta_level="standard"
    )
    whole_scene_probability = det.predict_prob(model, tensor, tta_level="high")
    probability_full = det.refine_probability(detailed_probability, display)
    decision = det.decide_detection(
        whole_scene_probability, probability_full, user_threshold=0.65
    )
    assert decision["status"] != det.CONFIRMED_OIL
