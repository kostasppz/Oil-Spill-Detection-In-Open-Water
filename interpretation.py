"""Language for research screening results shown on screen and in reports."""

import detection as det


UNRESOLVED_BOUNDARY = "No reliable region boundary"
UNRESOLVED_CAPTION = f"{UNRESOLVED_BOUNDARY} · coverage unavailable"


# The method labels are shared by the live view, downloads and scan history.
LOCALIZED_REGIONS = {
    "screening_core": (
        "Higher-confidence region",
        "Coverage measures the higher-confidence region that reaches the scene cutoff.",
    ),
    "tiled_support": (
        "Tile-supported region",
        "Coverage measures pixels supported by both the whole-scene prediction and overlapping tile predictions.",
    ),
    "corroborated": (
        "Corroborated region",
        "Coverage measures the corroborated region shown on the image.",
    ),
}


def localized_region_name(method):
    region = LOCALIZED_REGIONS.get(method)
    return region[0] if region else None


def status_presentation(status, coverage, *, localization_unresolved=False, localization_method=None):
    """Describe predicted extent within the frame, independent of physical area."""
    if localization_unresolved:
        return ("INCONCLUSIVE", "#FFA502", "alert-warn",
                f"{UNRESOLVED_BOUNDARY}. The original image is shown. Coverage is unavailable.", False)
    if status == det.INCONCLUSIVE:
        return ("INCONCLUSIVE", "#FFA502", "alert-warn",
                "The signal is ambiguous. Review the image and acquisition conditions.", False)
    if status != det.CONFIRMED_OIL:
        return ("NO CLEAR SIGNATURE", "#7AB8FF", "alert-ok",
                "The model found no clear oil-like pattern in this image. Thin slicks may be missed.", False)
    if coverage < 10:
        label, color, style = "LOW", "#7AB8FF", "alert-ok"
    elif coverage < 30:
        label, color, style = "MODERATE", "#FFA502", "alert-warn"
    elif coverage < 60:
        label, color, style = "HIGH", "#FF7F50", "alert-warn"
    else:
        label, color, style = "SEVERE", "#FF747E", "alert-danger"
    if localization_method in LOCALIZED_REGIONS:
        description = LOCALIZED_REGIONS[localization_method][1]
    else:
        description = ("The highlighted region meets the model’s screening threshold. "
                       "Its extent is measured in image pixels.")
    return label, color, style, description, True


def recommended_actions(label):
    if label in {"CLEAR", "CLEAN", "NO CLEAR SIGNATURE"}:
        return ["Review any visible sheen independently, even when the model gives a clear result."]
    if label == "INCONCLUSIVE":
        return ["Review the original image for glare, wakes, shadows or dark calm water.",
                "Compare a second observation of the same location when available."]
    return ["Compare the highlighted region with the source image and a second observation.",
            "Record the acquisition time, sensor and location for expert review.",
            "If field observations indicate pollution, follow the local reporting procedure."]
