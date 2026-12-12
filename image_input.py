"""Decode imagery consistently for the detector and its visual report."""

import numpy as np
from PIL import Image, ImageOps
import torch

from detection import INPUT_SIZE


MAX_UPLOAD_MB = 20
MAX_INPUT_DIM = 4096
MAX_INPUT_PIXELS = 50_000_000


class ImageTooLargeError(ValueError):
    """The upload exceeds the detector's file or image-size limit."""


def to_display_rgb(image):
    """Map high-bit-depth single-band scenes into visible intensities."""
    if image.mode not in {"I", "F"} and not image.mode.startswith("I;16"):
        return image.convert("RGB")

    values = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("This image contains no finite intensity values.")
    intensities = values[finite]
    low, high = np.percentile(intensities, (2, 98))
    if high <= low:
        low, high = float(intensities.min()), float(intensities.max())
    scaled = np.zeros(values.shape, dtype=np.uint8)
    if high > low:
        # Use float64 endpoints to safely handle the full range of float TIFFs.
        unit_values = (intensities.astype(np.float64) - low) / (high - low)
        scaled[finite] = (np.clip(unit_values, 0, 1) * 255).round().astype(np.uint8)
    else:
        scaled[finite] = np.uint8(np.clip(low, 0, 255))
    return Image.fromarray(scaled).convert("RGB")


def preprocess_image(upload):
    """Return one oriented image and the model tensor derived from that image."""
    size_bytes = getattr(upload, "size", None)
    if size_bytes is not None and size_bytes > MAX_UPLOAD_MB * 1024 * 1024:
        raise ImageTooLargeError(
            f"File is {size_bytes / (1024*1024):.1f} MB. Upload an image under {MAX_UPLOAD_MB} MB."
        )
    try:
        with Image.open(upload) as source:
            width, height = source.size
            if width * height > MAX_INPUT_PIXELS:
                raise ImageTooLargeError(
                    f"Image is {width}×{height}. Upload an image under {MAX_INPUT_PIXELS/1e6:.0f} MP."
                )
            image = ImageOps.exif_transpose(source)
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError("This image exceeds the safe decode limit.") from exc

    image.thumbnail((MAX_INPUT_DIM, MAX_INPUT_DIM), Image.Resampling.BILINEAR)
    image = to_display_rgb(image)
    resized = image.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return image, tensor
