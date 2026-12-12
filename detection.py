"""Detection engine for SpillScan.

Inference-time quality upgrades that work with the existing 64x64-trained
weights — no retraining required:

* Dihedral (8-way) test-time augmentation for steadier, more accurate masks.
* Batched overlapping-tile inference blended with a whole-scene view for
  detail-preserving localisation without changing the checkpoint architecture.
* Multi-model ensemble with a per-pixel agreement map (honest uncertainty).
* Guided-filter mask refinement: the coarse 64x64 probability map is
  bicubic-upsampled to display resolution and then *edge-snapped* to the real
  image boundaries, so the highlighted region traces the actual spill instead
  of a blocky low-res square.
* Connected-component analytics for a professional incident summary.
* Capture-quality checks for blur, exposure, glare, contrast and resolution.

Everything here is pure NumPy / SciPy / PyTorch / Pillow — no OpenCV or
scikit-image, to keep the deployment image small and cold-starts fast.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

# Inference input size. The models were trained at 64x64; precision at display
# time comes from refinement, not from feeding a larger tensor (that would be
# out-of-distribution for these weights). Promoting to 128 requires retraining
# every model in lockstep and regenerating results.json.
INPUT_SIZE = 64


# --------------------------------------------------------------------------- #
# Test-time augmentation (dihedral group D4: 4 rotations x optional h-flip)    #
# --------------------------------------------------------------------------- #
def _d4_transforms():
    """Yield (forward, inverse) callables for the 8 dihedral symmetries.

    forward F(x) = hflip^f( rot90^k(x) );  inverse F^-1(y) = rot90^-k( hflip^f(y) ).
    """
    transforms = []
    for k in range(4):
        for f in (0, 1):
            def fwd(x, k=k, f=f):
                y = torch.rot90(x, k, dims=[2, 3])
                if f:
                    y = torch.flip(y, dims=[3])
                return y

            def inv(y, k=k, f=f):
                if f:
                    y = torch.flip(y, dims=[3])
                return torch.rot90(y, -k, dims=[2, 3])

            transforms.append((fwd, inv))
    return transforms


_D4 = _d4_transforms()


def _tta_passes(tta_level):
    if tta_level == "off":
        return _D4[:1]
    if tta_level == "standard":
        return [_D4[index] for index in (0, 1, 2, 3)]
    return _D4


def predict_prob(model, image_tensor, tta_level: str = "high"):
    """Run one model and return a 2-D probability map (H x W, float in [0, 1]).

    tta_level: "off" (1 pass), "standard" (4 flips), "high" (8 dihedral).
    """
    model.eval()
    with torch.no_grad():
        acc = None
        for fwd, inv in _tta_passes(tta_level):
            out = inv(model(fwd(image_tensor)))
            acc = out if acc is None else acc + out
        acc = acc / len(_tta_passes(tta_level))
    return _squeeze2d(acc)


def _predict_batch(model, image_batch, tta_level="standard"):
    """Vectorized TTA for a batch of equally sized image tiles."""
    model.eval()
    passes = _tta_passes(tta_level)
    with torch.inference_mode():
        total = None
        for forward, inverse in passes:
            output = inverse(model(forward(image_batch)))
            total = output if total is None else total + output
    return (total / len(passes)).squeeze(1).detach().cpu().numpy().astype(np.float32)


def _tile_positions(length, tile, stride):
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile + 1, stride))
    if positions[-1] != length - tile:
        positions.append(length - tile)
    return positions


def predict_tiled(
    model,
    image_rgb,
    analysis_max=192,
    tile_size=INPUT_SIZE,
    overlap=0.25,
    tta_level="standard",
    batch_size=16,
    global_weight=0.30,
):
    """Detail-preserving inference with overlapping, batched model-native tiles.

    The published checkpoints were trained on 64 x 64 inputs. Instead of
    stretching a complete high-resolution scene into that small square, this
    function analyses overlapping 64 x 64 regions and blends them with a global
    view. The result retains small local signatures while still considering the
    overall scene. Tiling is bounded to keep Community Cloud inference practical.
    """
    array = np.asarray(image_rgb, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("image_rgb must be an H x W x 3 array")
    array = array[..., :3]
    original_h, original_w = array.shape[:2]
    scale = min(1.0, float(analysis_max) / max(original_h, original_w))
    analysis_h = max(1, int(round(original_h * scale)))
    analysis_w = max(1, int(round(original_w * scale)))
    if (analysis_h, analysis_w) != (original_h, original_w):
        array = np.asarray(
            Image.fromarray(array).resize(
                (analysis_w, analysis_h), Image.Resampling.BILINEAR
            )
        )

    pad_h = max(0, tile_size - analysis_h)
    pad_w = max(0, tile_size - analysis_w)
    padded = np.pad(array, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    padded_h, padded_w = padded.shape[:2]
    stride = max(1, int(round(tile_size * (1.0 - float(overlap)))))
    ys = _tile_positions(padded_h, tile_size, stride)
    xs = _tile_positions(padded_w, tile_size, stride)
    coordinates = [(y, x) for y in ys for x in xs]

    window_1d = np.hanning(tile_size).astype(np.float32)
    window = np.maximum(np.outer(window_1d, window_1d), 0.05)
    accumulated = np.zeros((padded_h, padded_w), dtype=np.float32)
    weights = np.zeros_like(accumulated)

    device = next(model.parameters()).device
    for start in range(0, len(coordinates), max(1, int(batch_size))):
        group = coordinates[start:start + max(1, int(batch_size))]
        tiles = np.stack(
            [padded[y:y + tile_size, x:x + tile_size] for y, x in group]
        ).astype(np.float32) / 255.0
        tensor = torch.from_numpy(tiles).permute(0, 3, 1, 2).to(device)
        probabilities = _predict_batch(model, tensor, tta_level=tta_level)
        for (y, x), probability in zip(group, probabilities):
            accumulated[y:y + tile_size, x:x + tile_size] += probability * window
            weights[y:y + tile_size, x:x + tile_size] += window
    local_probability = accumulated / np.maximum(weights, 1e-6)

    global_image = Image.fromarray(array).resize(
        (tile_size, tile_size), Image.Resampling.BILINEAR
    )
    global_array = np.asarray(global_image, dtype=np.float32) / 255.0
    global_tensor = (
        torch.from_numpy(global_array).permute(2, 0, 1).unsqueeze(0).to(device)
    )
    global_probability = predict_prob(model, global_tensor, tta_level=tta_level)
    global_probability = np.asarray(
        Image.fromarray(global_probability, mode="F").resize(
            (padded_w, padded_h), Image.Resampling.BICUBIC
        ),
        dtype=np.float32,
    )
    fused = (
        (1.0 - float(global_weight)) * local_probability
        + float(global_weight) * global_probability
    )
    return np.clip(fused[:analysis_h, :analysis_w], 0.0, 1.0)


def assess_image_quality(image_rgb):
    """Return an interpretable capture-quality score and corrective guidance."""
    array = np.asarray(image_rgb, dtype=np.float32)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("image_rgb must be an H x W x 3 array")
    gray = (
        0.2126 * array[..., 0] + 0.7152 * array[..., 1] + 0.0722 * array[..., 2]
    ) / 255.0
    contrast = float(np.percentile(gray, 95) - np.percentile(gray, 5))
    sharpness = float(np.var(ndimage.laplace(gray)))
    clipped_high = float((gray >= 0.98).mean())
    clipped_low = float((gray <= 0.02).mean())

    contrast_score = np.clip(contrast / 0.35, 0.0, 1.0)
    sharpness_score = np.clip(sharpness / 0.010, 0.0, 1.0)
    exposure_score = np.clip(1.0 - 3.0 * (clipped_high + clipped_low), 0.0, 1.0)
    resolution_score = np.clip(min(array.shape[:2]) / 256.0, 0.0, 1.0)
    score = float(
        100.0 * (
            0.30 * contrast_score
            + 0.30 * sharpness_score
            + 0.25 * exposure_score
            + 0.15 * resolution_score
        )
    )

    warnings = []
    if contrast < 0.12:
        warnings.append("Low contrast may hide thin slick boundaries.")
    if sharpness < 0.0015:
        warnings.append("The image appears soft or blurred; use a steadier capture.")
    if clipped_high > 0.08:
        warnings.append("Strong glare or overexposure may resemble oil sheen.")
    if clipped_low > 0.12:
        warnings.append("Large underexposed regions may hide dark-water detail.")
    if min(array.shape[:2]) < 128:
        warnings.append("Low spatial resolution can hide small or narrow spills.")
    grade = "Good" if score >= 70 else ("Usable" if score >= 45 else "Limited")
    return {
        "score": score,
        "grade": grade,
        "contrast": contrast,
        "sharpness": sharpness,
        "clipped_high": clipped_high,
        "clipped_low": clipped_low,
        "warnings": warnings,
    }


def predict_ensemble(models, image_tensor, tta_level: str = "high"):
    """Average several models' probability maps.

    Returns (mean_prob, agreement) where both are H x W float arrays.
    `agreement` is 1 - 2*std clipped to [0, 1]: 1 = all models agree, lower =
    models disagree (genuine uncertainty). With a single model agreement is 1.
    """
    probs = []
    for m in models:
        if m is None:
            continue
        probs.append(predict_prob(m, image_tensor, tta_level=tta_level))
    if not probs:
        raise ValueError("No usable models for ensemble prediction.")
    stack = np.stack(probs, axis=0)
    mean_prob = stack.mean(axis=0)
    if stack.shape[0] == 1:
        agreement = np.ones_like(mean_prob)
    else:
        agreement = np.clip(1.0 - 2.0 * stack.std(axis=0), 0.0, 1.0)
    return mean_prob, agreement


def _squeeze2d(t):
    arr = t.squeeze().detach().cpu().numpy().astype(np.float32)
    if arr.ndim != 2:
        arr = arr.reshape(arr.shape[-2], arr.shape[-1])
    return np.clip(arr, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Guided-filter mask refinement                                               #
# --------------------------------------------------------------------------- #
def _box(img, r):
    return ndimage.uniform_filter(img, size=2 * r + 1, mode="reflect")


def guided_filter(guide, src, radius=4, eps=1e-3):
    """Edge-preserving guided filter (He et al. 2010), grayscale guide.

    Pulls the soft probability `src` toward the structure of `guide` (the real
    image luminance), so mask edges snap to actual image edges.
    """
    guide = guide.astype(np.float32)
    src = src.astype(np.float32)
    mean_g = _box(guide, radius)
    mean_s = _box(src, radius)
    corr_g = _box(guide * guide, radius)
    corr_gs = _box(guide * src, radius)
    var_g = corr_g - mean_g * mean_g
    cov_gs = corr_gs - mean_g * mean_s
    a = cov_gs / (var_g + eps)
    b = mean_s - a * mean_g
    mean_a = _box(a, radius)
    mean_b = _box(b, radius)
    return mean_a * guide + mean_b


def refine_probability(prob_small, display_rgb, use_guided=True):
    """Upsample a coarse probability map to the display image size and edge-snap.

    prob_small  : H0 x W0 float [0,1] from the model.
    display_rgb : H x W x 3 uint8 image the overlay will be drawn on.
    Returns an H x W float [0,1] probability map aligned to `display_rgb`.
    """
    H, W = display_rgb.shape[:2]
    pimg = Image.fromarray((np.clip(prob_small, 0, 1) * 255).astype(np.uint8))
    prob_up = np.asarray(pimg.resize((W, H), Image.BICUBIC)).astype(np.float32) / 255.0

    if use_guided:
        gray = np.asarray(
            Image.fromarray(display_rgb).convert("L")
        ).astype(np.float32) / 255.0
        radius = max(2, int(round(min(H, W) * 0.02)))
        prob_up = guided_filter(gray, prob_up, radius=radius, eps=1e-3)

    return np.clip(prob_up, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Mask cleanup + analytics                                                     #
# --------------------------------------------------------------------------- #
# Above this fraction, the ordinary pixel mask gives little evidence of a
# boundary. Inspect the model's higher-confidence region before reporting area.
BROAD_MASK_FRACTION = 0.85


def clean_mask(mask_bool, min_area_frac=0.004):
    """Morphological open/close + remove specks smaller than `min_area_frac`."""
    mask = np.asarray(mask_bool, dtype=bool)
    if not mask.any():
        return mask
    H, W = mask.shape
    # Preserve predicted background, including enclosed stretches of water.
    if mask.mean() >= BROAD_MASK_FRACTION:
        return mask.copy()
    # Gentle smoothing only — the guided filter already produced clean edges, so
    # a couple of iterations remove specks without erasing thin slicks.
    it = max(1, min(3, int(round(min(H, W) / 384))))
    opened = ndimage.binary_opening(mask, iterations=it)
    # Guard against opening wiping out a genuine but thin/wispy slick: if it
    # removes most of the detection, keep the un-opened mask instead.
    if opened.sum() < 0.30 * mask.sum():
        opened = mask
    mask = ndimage.binary_closing(opened, iterations=it)
    labeled, n = ndimage.label(mask)
    if n == 0:
        return np.zeros_like(mask)
    min_area = max(8, int(min_area_frac * H * W))
    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_area
    keep[0] = False  # label zero is background
    return keep[labeled]


def _perimeter(mask):
    if not mask.any():
        return 0
    eroded = ndimage.binary_erosion(mask, border_value=0)
    return int((mask & ~eroded).sum())


def analyze_mask(mask_bool, prob_full, agreement=None):
    """Compute a professional incident summary from a cleaned mask.

    Returns a dict with overall stats and a per-slick breakdown (largest first).
    """
    mask = np.asarray(mask_bool, dtype=bool)
    H, W = mask.shape
    total_px = H * W
    detected_px = int(mask.sum())
    coverage_pct = 100.0 * detected_px / total_px

    labeled, n = ndimage.label(mask)
    slicks = []
    for i, bounds in enumerate(ndimage.find_objects(labeled), start=1):
        m = labeled[bounds] == i
        area = int(m.sum())
        ys, xs = np.where(m)
        y_slice, x_slice = bounds
        x0, x1 = x_slice.start, x_slice.stop
        y0, y1 = y_slice.start, y_slice.stop
        cx, cy = float((xs + x0).mean()), float((ys + y0).mean())
        conf = float(prob_full[bounds][m].mean())
        slicks.append({
            "area_px": area,
            "area_pct": 100.0 * area / total_px,
            "bbox": (x0, y0, x1, y1),
            "centroid": (cx, cy),
            "centroid_rel": (cx / W, cy / H),
            "perimeter_px": _perimeter(m),
            "confidence": conf,
        })
    slicks.sort(key=lambda s: s["area_px"], reverse=True)

    if detected_px:
        mean_conf = float(prob_full[mask].mean())
        # Boundary uncertainty: share of detected pixels whose probability sits
        # in the ambiguous band near 0.5 (model "not sure").
        band = prob_full[mask]
        uncertain_frac = float(((band > 0.35) & (band < 0.65)).mean())
    else:
        mean_conf = 0.0
        uncertain_frac = 0.0
    max_conf = float(prob_full.max())

    # Model agreement (ensemble only) sampled over the detected region.
    if agreement is not None and detected_px:
        mean_agreement = float(agreement[mask].mean())
    elif agreement is not None:
        mean_agreement = float(agreement.mean())
    else:
        mean_agreement = None

    largest_pct = slicks[0]["area_pct"] if slicks else 0.0
    total_perim = sum(s["perimeter_px"] for s in slicks)
    # Fragmentation: how broken-up the contamination is (0 = one clean blob).
    fragmentation = min(1.0, (n - 1) / 8.0) if detected_px else 0.0

    return {
        "n_slicks": int(n),
        "detected_px": detected_px,
        "total_px": total_px,
        "coverage_pct": coverage_pct,
        "largest_pct": largest_pct,
        "mean_confidence": mean_conf,
        "max_confidence": max_conf,
        "uncertain_frac": uncertain_frac,
        "mean_agreement": mean_agreement,
        "total_perimeter_px": int(total_perim),
        "fragmentation": fragmentation,
        "slicks": slicks,
    }


# --------------------------------------------------------------------------- #
# Honest 3-state decision layer                                               #
# --------------------------------------------------------------------------- #
# Default gates for checkpoints without a recorded scene operating point.
# Compact checkpoints can supply a threshold selected on validation scenes.
HICONF_CUTOFF = 0.80              # prob >= this = decisive, model-native signal.
CANDIDATE_FLOOR = 0.60           # never build a candidate mask below this prob.
MIN_CONFIRMED_COVERAGE = 0.005   # >=0.5% of frame at high confidence to confirm.
MIN_CONFIRMED_COMPONENT = 0.0025  # or one high-conf blob >=0.25% of frame.
INCONCLUSIVE_MIN_CANDIDATE = 0.005   # >=0.5% candidate coverage -> worth flagging.
INCONCLUSIVE_MAX_PROB = 0.70         # or a local peak this high -> worth flagging.

CONFIRMED_OIL = "confirmed_oil"
INCONCLUSIVE = "inconclusive"
NO_SIGNATURE = "no_signature"


def _largest_component_frac(mask_bool):
    """Fraction of the frame occupied by the single largest connected blob."""
    mask = np.asarray(mask_bool, dtype=bool)
    if not mask.any():
        return 0.0
    labeled, n = ndimage.label(mask)
    if n == 0:
        return 0.0
    sizes = ndimage.sum(np.ones_like(mask), labeled, range(1, n + 1))
    return float(sizes.max()) / mask.size


def _upscale_mask(mask_small, shape):
    """Nearest-neighbour upscale a small bool mask to a display (H, W) shape.

    Used as a fallback so a CONFIRMED detection always has a non-empty overlay
    mask aligned with the model's native high-confidence region, even if
    display-time smoothing attenuated the refined probabilities.
    """
    mask_small = np.asarray(mask_small, dtype=bool)
    H, W = int(shape[0]), int(shape[1])
    h, w = mask_small.shape
    if h == 0 or w == 0:
        return np.zeros((H, W), dtype=bool)
    ys = np.minimum((np.arange(H) * h) // H, h - 1)
    xs = np.minimum((np.arange(W) * w) // W, w - 1)
    return mask_small[np.ix_(ys, xs)]


def _localize_broad_mask(core, native_coverage, tiled_probability, tile_threshold):
    """Use a localized screening core or corroborate its position with tiles."""
    if core.any() and core.mean() < BROAD_MASK_FRACTION and native_coverage < BROAD_MASK_FRACTION:
        return core, "screening_core"
    if tiled_probability is not None and core.any():
        tiled = tiled_probability()
        if tiled is not None:
            if tiled.shape != core.shape:
                raise ValueError("Tiled scores must align with the display probability map.")
            supported = clean_mask(core & (tiled >= tile_threshold))
            if 0 < supported.mean() < BROAD_MASK_FRACTION:
                return supported, "tiled_support"
    return np.zeros_like(core), "unresolved"


def decide_detection(
    prob_small,
    prob_full,
    user_threshold,
    agreement=None,
    confirmation_threshold=None,
    minimum_ensemble_agreement=0.55,
    tiled_probability=None,
):
    """Three-state oil decision that abstains instead of crying wolf.

    prob_small : the model-native HxW probability map (e.g. 64x64). Confidence
                 GATES are computed on this — it is the model's own output,
                 untouched by display-time guided filtering.
    prob_full  : the refined, display-resolution probability map. Used only for
                 the overlay mask and area analytics (so the highlight lines up
                 with the photo), never to manufacture confidence.
    user_threshold : slider value; the candidate mask uses
                 max(user_threshold, CANDIDATE_FLOOR).

    Returns a dict with:
      status   : CONFIRMED_OIL | INCONCLUSIVE | NO_SIGNATURE
      reason   : short human-readable explanation
      mask     : display-resolution bool mask for the overlay
      info     : analyze_mask(...) summary computed on `mask`
      plus diagnostics (candidate_threshold, hiconf_cov, hiconf_largest,
      candidate_cov, max_prob).
    """
    prob_small = np.asarray(prob_small, dtype=np.float32)
    prob_full = np.asarray(prob_full, dtype=np.float32)

    calibrated = confirmation_threshold is not None
    hiconf_cutoff = float(
        HICONF_CUTOFF if confirmation_threshold is None else confirmation_threshold
    )
    operating_floor = 0.30 if calibrated else CANDIDATE_FLOOR
    hiconf_cutoff = min(0.95, max(operating_floor, hiconf_cutoff))
    candidate_threshold = max(float(user_threshold), operating_floor)
    candidate_mask = clean_mask(prob_full >= candidate_threshold)
    candidate_cov = float(candidate_mask.mean())

    # Decisive, model-native high-confidence signal (NOT display-refined).
    hiconf_mask = clean_mask(prob_small >= hiconf_cutoff)
    hiconf_cov = float(hiconf_mask.mean())
    hiconf_largest = _largest_component_frac(hiconf_mask)
    max_prob = float(prob_small.max())

    confirmed = (hiconf_cov >= MIN_CONFIRMED_COVERAGE
                 or hiconf_largest >= MIN_CONFIRMED_COMPONENT)
    ensemble_agreement = None
    if agreement is not None and confirmed:
        agreement = np.asarray(agreement, dtype=np.float32)
        confirmation_region = prob_full >= hiconf_cutoff
        if confirmation_region.any():
            ensemble_agreement = float(agreement[confirmation_region].mean())
        else:
            ensemble_agreement = float(agreement.mean())
        confirmed = ensemble_agreement >= float(minimum_ensemble_agreement)

    if confirmed:
        status = CONFIRMED_OIL
        # The overlay/analytics mask must always contain the confirming high-
        # confidence signal. The candidate threshold can sit above the 0.80
        # cutoff (slider goes to 0.90), which would otherwise CONFIRM oil yet
        # return an empty mask. Cap the display threshold at HICONF_CUTOFF, and
        # if display-time smoothing still drops the peak below it, fall back to
        # the native high-confidence region upscaled to display resolution.
        confirmed_threshold = min(candidate_threshold, hiconf_cutoff)
        mask = clean_mask(prob_full >= confirmed_threshold)
        if not mask.any():
            mask = _upscale_mask(hiconf_mask, prob_full.shape)
        reason = (f"The model marked {hiconf_cov * 100:.1f}% of the frame "
                  f"at or above its screening threshold of {hiconf_cutoff:.2f}.")
    elif ensemble_agreement is not None:
        status = INCONCLUSIVE
        mask = candidate_mask
        reason = (
            "The models did not agree strongly enough to confirm the signal "
            f"(agreement {ensemble_agreement:.0%}). Treat it as unverified."
        )
    elif candidate_cov >= INCONCLUSIVE_MIN_CANDIDATE or max_prob >= INCONCLUSIVE_MAX_PROB:
        status = INCONCLUSIVE
        mask = candidate_mask
        reason = ("The model produced a weak, ambiguous signal that never "
                  "reaches the confidence required to confirm oil. Treat as "
                  "unverified — not a positive detection.")
    else:
        status = NO_SIGNATURE
        mask = np.zeros_like(candidate_mask)
        reason = ("No oil-like signature stood out from the water. This is not "
                  "proof the water is clean — these research-grade models can "
                  "miss genuine spills.")

    # A positive scene can still have an unreliable segmentation. In particular,
    # a low calibrated pixel cutoff may include water well outside the core that
    # triggered the scene alert. Use the fixed scene cutoff for these broad masks.
    scene_alert = confirmed
    localization_method = "pixel_threshold"
    if mask.mean() >= BROAD_MASK_FRACTION:
        core = clean_mask(prob_full >= hiconf_cutoff)
        mask, localization_method = _localize_broad_mask(
            core if confirmed else np.zeros_like(core),
            hiconf_cov, tiled_probability, max(candidate_threshold, hiconf_cutoff),
        )
        if localization_method == "screening_core":
            reason = (
                f"The pixel threshold covered most of the image. The overlay shows "
                f"only the region reaching the scene cutoff of {hiconf_cutoff:.2f}."
            )
        elif localization_method == "tiled_support":
            reason = (
                "The initial mask covered most of the frame. The highlighted "
                "region has support from both the full image and overlapping tiles."
            )
        else:
            status = INCONCLUSIVE
            mask = np.zeros_like(mask)
            localization_method = "unresolved"
            reason = (
                "The model assigned elevated scores across most of the image and "
                "could not establish a reliable boundary. Coverage is unavailable."
            )

    info = analyze_mask(mask, prob_full, agreement=agreement)
    info["localization_method"] = localization_method
    info["localization_unresolved"] = localization_method == "unresolved"
    return {
        "scene_alert": scene_alert,
        "localization_method": localization_method,
        "localization_unresolved": info["localization_unresolved"],
        "status": status,
        "reason": reason,
        "mask": mask,
        "info": info,
        "candidate_threshold": candidate_threshold,
        "hiconf_cov": hiconf_cov,
        "hiconf_largest": hiconf_largest,
        "candidate_cov": candidate_cov,
        "max_prob": max_prob,
        "confirmation_threshold": hiconf_cutoff,
        "ensemble_agreement": ensemble_agreement,
    }


def location_word(cx_rel, cy_rel):
    """Human-readable position of a slick within the frame."""
    vert = "top" if cy_rel < 0.34 else ("bottom" if cy_rel > 0.66 else "middle")
    horiz = "left" if cx_rel < 0.34 else ("right" if cx_rel > 0.66 else "centre")
    if vert == "middle" and horiz == "centre":
        return "centre"
    return f"{vert}-{horiz}"
