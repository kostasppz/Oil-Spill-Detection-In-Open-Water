"""Regression: clean-water photos must NEVER yield CONFIRMED_OIL."""
import numpy as np
import torch
from PIL import Image, ImageOps

import detection as det
from app import load_model, MODEL_NAMES, TARGET_SIZE

CLEAN_IMAGES = [
    "attached_assets/IMG_20260611_114400_1781762749167.jpg",
    "attached_assets/IMG_20260608_144710_1781762774732.jpg",
]
THRESHOLD = 0.65


def preprocess(path):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    resized = image.resize((TARGET_SIZE, TARGET_SIZE), Image.BILINEAR)
    arr = np.array(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    disp = np.asarray(image)
    return tensor, disp


models = {n: load_model(n) for n in MODEL_NAMES}
models = {n: m for n, m in models.items() if m is not None}
assert models, "No models loaded"

failures = []
for path in CLEAN_IMAGES:
    tensor, disp = preprocess(path)
    for name, model in models.items():
        prob_small = det.predict_prob(model, tensor, tta_level="high")
        prob_full = det.refine_probability(prob_small, disp)
        d = det.decide_detection(prob_small, prob_full, THRESHOLD)
        status = d["status"]
        tag = path.split("/")[-1][:24]
        print(f"{tag:26s} | {name:24s} | {status:22s} | "
              f"maxp={d['max_prob']:.3f} hiconf_cov={d['hiconf_cov']*100:5.2f}% "
              f"cand_cov={d['candidate_cov']*100:5.2f}%")
        if status == det.CONFIRMED_OIL:
            failures.append((tag, name))

print("-" * 80)
if failures:
    print("FAIL — clean water confirmed as oil:", failures)
    raise SystemExit(1)
print("PASS — no clean-water image confirmed as oil across all models.")

# --------------------------------------------------------------------------- #
# Native (weights-level) invariant. The root cause we fixed was a 97.8%-oil
# training corpus that made the native maps light up (max-prob 0.77-0.86) on
# clean RGB water. Only the CNN was retrained to be natively clean-calm: making
# DeepLabV3+ / Hybrid natively calm at 64px cost >15% oil TEST IoU (the hard
# guard), so by design those two keep their baseline weights and rely on the
# inference-time safety layer (decide_detection, asserted in the block above) to
# suppress clean water. We therefore assert the native weights-level fix for the
# natively-retrained model(s) only, and print the rest purely as diagnostics.
# --------------------------------------------------------------------------- #
NATIVELY_FIXED = {"CNN"}                 # models retrained to be natively clean-calm
NATIVE_MAX = det.HICONF_CUTOFF          # 0.80 — natively-fixed model must stay below the confident-oil cutoff

native_fail = []
for path in CLEAN_IMAGES:
    tensor, _ = preprocess(path)
    tag = path.split("/")[-1][:24]
    probs = []
    for name, model in models.items():
        with torch.no_grad():
            p = model(tensor)
        probs.append(p)
        nmax = float(p.max())
        if name in NATIVELY_FIXED:
            print(f"{tag:26s} | {name:24s} | native_max={nmax:.3f} (limit {NATIVE_MAX:.2f}, asserted)")
            if nmax >= NATIVE_MAX:
                native_fail.append((tag, name, round(nmax, 3)))
        else:
            print(f"{tag:26s} | {name:24s} | native_max={nmax:.3f} (baseline, safety-layer handled)")
    ens_max = float((sum(probs) / len(probs)).max())
    print(f"{tag:26s} | {'ENSEMBLE':24s} | native_max={ens_max:.3f} (diagnostic)")

print("-" * 80)
if native_fail:
    print("FAIL — a natively-fixed model has HIGH native oil probability:", native_fail)
    raise SystemExit(1)
print("PASS — natively-fixed model(s) have low native oil probability on clean water.")

# --------------------------------------------------------------------------- #
# Invariant: a CONFIRMED detection must ALWAYS return a non-empty, non-zero
# mask, even when the user threshold sits above the 0.80 confidence cutoff.
# Otherwise the UI shows "confirmed oil · 0.0% coverage · no clear signature".
# --------------------------------------------------------------------------- #
small = np.zeros((64, 64), dtype=np.float32)
small[20:40, 20:40] = 0.85          # decisive native blob, below the 0.90 slider
disp = np.zeros((256, 256, 3), dtype=np.uint8)
prob_full = det.refine_probability(small, disp)

conf_fail = []
for thr in (0.65, 0.85, 0.90):
    d = det.decide_detection(small, prob_full, thr)
    ok = (d["status"] == det.CONFIRMED_OIL
          and d["mask"].any()
          and d["info"]["coverage_pct"] > 0.0)
    print(f"thr={thr:.2f} -> {d['status']:14s} mask_any={d['mask'].any()} "
          f"cov={d['info']['coverage_pct']:.2f}%")
    if not ok:
        conf_fail.append(thr)

if conf_fail:
    print("FAIL — confirmed detection had empty mask at thresholds:", conf_fail)
    raise SystemExit(1)
print("PASS — confirmed detections always carry a non-empty, aligned mask.")
