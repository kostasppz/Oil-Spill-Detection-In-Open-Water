"""Architecture compatibility tests."""

import pytest
import torch

from models import get_model


@pytest.mark.parametrize(
    "model_name",
    ("CNN", "DeepLabV3+", "Hybrid CNN-Transformer"),
)
def test_models_preserve_spatial_shape(model_name):
    model = get_model(model_name).eval()
    sample = torch.rand(1, 3, 64, 64)
    with torch.inference_mode():
        output = model(sample)
    assert output.shape == (1, 1, 64, 64)
    assert torch.isfinite(output).all()
    assert output.min() >= 0.0
    assert output.max() <= 1.0


def test_hybrid_model_accepts_larger_training_tiles():
    model = get_model("Hybrid CNN-Transformer").eval()
    sample = torch.rand(1, 3, 96, 96)
    with torch.inference_mode():
        output = model(sample)
    assert output.shape == (1, 1, 96, 96)


@pytest.mark.parametrize("name", ["CNN", "DeepLabV3+", "Hybrid CNN-Transformer"])
def test_compact_checkpoint_round_trip_preserves_predictions(name):
    from models import get_model_for_checkpoint

    image = torch.rand(2, 3, 73, 65)
    original = get_model(name, profile="compact").eval()
    state = original.state_dict()
    restored = get_model_for_checkpoint(name, state).eval()
    restored.load_state_dict(state, strict=True)
    with torch.inference_mode():
        prediction = restored(image)
        assert prediction.shape == (2, 1, 73, 65)
        torch.testing.assert_close(prediction, original(image))
