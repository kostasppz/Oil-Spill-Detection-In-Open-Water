"""Regression tests for the photo, mask, exported report and session replay."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

import detection as det
from image_input import preprocess_image
from visual_report import overlay_image, report_png


@pytest.mark.parametrize("shape", [(80, 120), (120, 80)])
def test_composite_and_export_align_with_original(shape):
    source = np.zeros((*shape, 3), dtype=np.uint8)
    source[:] = [35, 91, 126]
    mask = np.zeros(shape, dtype=bool)
    mask[17:40, 43:58] = True
    overlay = overlay_image(source, mask, [], det.INCONCLUSIVE)
    annotated = np.asarray(overlay)
    np.testing.assert_array_equal(annotated[~mask], source[~mask])
    assert np.all(np.any(annotated[mask] != source[mask], axis=1))
    with Image.open(BytesIO(report_png(source, overlay, "CNN", "Inconclusive signal"))) as report:
        # The downloadable PNG contains both complete, lossless views.
        assert report.format == "PNG"
        report_pixels = np.asarray(report)
        # Locate both panels by their top-left source colour to verify pixel alignment.
        row, = np.nonzero(np.any(np.all(report_pixels == source[0, 0], axis=2), axis=1))
        first_row = row.min()
        matching = np.flatnonzero(np.all(report_pixels[first_row] == source[0, 0], axis=1))
        starts = matching[np.r_[True, np.diff(matching) > 1]]
        assert len(starts) == 2
        for start, expected in zip(starts, (source, annotated)):
            np.testing.assert_array_equal(report_pixels[first_row:first_row + shape[0],
                                                        start:start + shape[1]], expected)
    empty = overlay_image(source, np.zeros(shape), [], det.NO_SIGNATURE)
    np.testing.assert_array_equal(np.asarray(empty), source)


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_high_bit_depth_tiff_visible_in_both_preview_and_model_input(dtype):
    raw = np.linspace(3200, 14500, 128 * 64).reshape(128, 64).astype(dtype)
    buf = BytesIO()
    Image.fromarray(raw).save(buf, format="TIFF")
    buf.seek(0)
    photo, tensor = preprocess_image(buf)
    assert photo.size == (64, 128)
    assert np.ptp(np.asarray(photo)) == 255
    assert tensor.std().item() > 0.1


def test_phone_exif_rotation_applies_before_overlay():
    raw = Image.new("RGB", (72, 32), (80, 120, 150))
    orientation = Image.Exif()
    orientation[274] = 6
    stream = BytesIO()
    raw.save(stream, "JPEG", exif=orientation)
    stream.seek(0)
    photo, tensor = preprocess_image(stream)
    assert photo.size == (32, 72)
    assert tensor.shape == (1, 3, 64, 64)


@pytest.mark.parametrize("checkpoint_set", ["Published baseline", "Full-data research run"])
def test_uploaded_roi_renders_and_reopens_from_history(monkeypatch, checkpoint_set):
    # A controlled positive map tests the UI even as the trained weights change.
    probability = np.zeros((64, 64), dtype=np.float32)
    probability[18:47, 21:40] = 0.99
    monkeypatch.setattr(det, "predict_prob", lambda *args, **kwargs: probability)
    source = Image.new("RGB", (95, 70), (52, 94, 120))
    upload = BytesIO()
    source.save(upload, format="PNG")
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=60).run()
    app.selectbox(key="checkpoint_set").set_value(checkpoint_set).run()
    model_picker = next(widget for widget in app.selectbox if "CNN" in widget.options)
    model_picker.set_value("CNN")
    app.file_uploader[0].set_value(("water.png", upload.getvalue(), "image/png")).run()
    assert not app.exception
    images = [item.proto.imgs[0] for item in app.get("image")]
    original = next(item for item in images if item.caption == "Original image")
    overlay = next(item for item in images if item.caption.startswith("Region of interest"))
    assert overlay.url and overlay.url != original.url
    assert "Suspected oil" in overlay.caption
    entry = app.session_state["scan_history"][0]
    if checkpoint_set == "Published baseline":
        assert entry["checkpoints"] == checkpoint_set
    else:
        from model_store import load_compact_results
        digest = load_compact_results()["CNN"]["checkpoint_sha256"]
        assert entry["checkpoints"] == f"{checkpoint_set} · CNN {digest[:12]}"
    report = entry["thumb"]
    with Image.open(BytesIO(report)) as decoded:
        assert decoded.format == "PNG"
        assert decoded.info["Checkpoints"] == entry["checkpoints"]
        decoded.verify()
    app.radio[0].set_value("Scan History").run()
    assert not app.exception
    assert any(image.proto.imgs[0].caption == "Saved visual report" for image in app.get("image"))
