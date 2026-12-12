"""Image-space overlays and self-contained PNG reports for spill screening."""

from io import BytesIO
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin
from scipy.ndimage import binary_erosion

from detection import CONFIRMED_OIL, INCONCLUSIVE
from interpretation import UNRESOLVED_CAPTION, localized_region_name


def overlay_image(display_rgb, mask, slicks, status):
    """Composite the display-resolution mask directly onto the oriented photo."""
    source = Image.fromarray(display_rgb).convert("RGB")
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (source.height, source.width):
        raise ValueError("The region mask and the displayed image must have matching dimensions.")
    if not mask.any():
        return source

    confirmed = status == CONFIRMED_OIL
    tint = (232, 75, 58) if confirmed else (248, 169, 60)
    edge = (255, 221, 110) if confirmed else (255, 193, 81)
    width = max(1, round(min(source.size) / 320))
    boundary = mask & ~binary_erosion(mask, iterations=width)
    tinted = Image.blend(source, Image.new("RGB", source.size, tint), 0.32)
    result = Image.composite(tinted, source, Image.fromarray(mask))
    result.paste(edge, mask=Image.fromarray(boundary))

    if confirmed:
        draw = ImageDraw.Draw(result)
        for index, slick in enumerate(slicks[:4], start=1):
            left, top, right, bottom = slick["bbox"]
            draw.rectangle((left, top, right - 1, bottom - 1), outline=edge, width=width)
            draw.text((left + 2, top + 1), str(index), fill="white",
                      stroke_width=1, stroke_fill="#17232f")
    return result


def region_caption(status, coverage_pct, *, localization_unresolved=False, localization_method=None):
    if localization_unresolved:
        return UNRESOLVED_CAPTION
    region = localized_region_name(localization_method)
    if region:
        return f"{region} covers {coverage_pct:.1f}% of the frame"
    if status == CONFIRMED_OIL:
        return f"Suspected oil covers {coverage_pct:.1f}% of the frame"
    if status == INCONCLUSIVE:
        return "Inconclusive signal"
    return "No clear signature"


def report_png(original, overlay, model_name, caption, checkpoints=""):
    """Export the same two views shown in the app, with labels and model context."""
    width, height = overlay.size
    panel_width = max(width, 256)
    padding = 16
    top = 60
    report_width = panel_width * 2 + padding * 3
    lines = textwrap.wrap(checkpoints, width=(report_width - padding * 2) // 10)
    report = Image.new("RGB", (report_width, top + height + 42 + 20 * len(lines)), "#102533")
    draw = ImageDraw.Draw(report)
    heading = ImageFont.load_default(size=17)
    body = ImageFont.load_default(size=15)
    draw.text((padding, 8), f"SpillScan  /  {model_name}", font=heading, fill="white")
    for index, (photo, label) in enumerate(((Image.fromarray(original), "Original image"),
                                            (overlay, "Region of interest"))):
        start = padding + (panel_width + padding) * index
        draw.text((start, 35), label, font=body, fill="#cee3e8")
        report.paste(photo, (start + (panel_width - width) // 2, top))
    draw.text((padding, top + height + 10), caption, font=body, fill="#cee3e8")
    for index, line in enumerate(lines):
        draw.text((padding, top + height + 32 + 20 * index), line, font=body, fill="#acc6d0")
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Result", caption)
    metadata.add_text("Model", model_name)
    metadata.add_text("Checkpoints", checkpoints)
    buffer = BytesIO()
    report.save(buffer, format="PNG", pnginfo=metadata)
    return buffer.getvalue()
