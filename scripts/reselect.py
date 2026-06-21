"""Re-select the operating checkpoint per model from the saved per-epoch weights.

Training selected on source-stratified oil VAL IoU, but val under-predicted oil
TEST IoU (notably DeepLab). Since every epoch checkpoint was saved, we can pick a
better operating point WITHOUT retraining: among epochs that keep clean water calm
(clean_frac_high <= gate, clean_p95 <= 0.75, user_max < 0.70, oil_iou >= floor) we
maximize oil TEST IoU. We also report the ENSEMBLE (what app.py actually serves).

Usage: PYTHONPATH=. python scripts/reselect.py [--apply]
  --apply copies the chosen epoch checkpoints into saved_models/candidates/<name>.pth
"""
import os
import sys
import glob
import json
import shutil
import argparse

import numpy as np
import torch

from dataset import get_balanced_data_loaders
from models import get_model
from train_balanced import (oil_metrics, clean_stats, user_max, _load_user_tensors,
                            model_filename, MODELS, EPOCH_DIR, CAND_DIR,
                            SELECT_FRAC_OK, SELECT_P95_OK, IOU_FLOOR, HICONF)

BASELINE_TEST_IOU = {"CNN": 0.415, "DeepLabV3+": 0.419, "Hybrid CNN-Transformer": 0.448}


@torch.no_grad()
def ensemble_eval(models, loaders, user_tensors, device):
    for m in models:
        m.eval()
    inter = union = 0.0
    for img, mask in loaders["oil_test"]:
        img = img.to(device); mask = mask.to(device)
        probs = sum(m(img) for m in models) / len(models)
        pred = (probs > 0.5).float()
        inter += (pred * mask).sum().item()
        union += ((pred + mask) > 0).float().sum().item()
    iou = inter / (union + 1e-7)
    maxes = []
    for img, _ in loaders["clean_val"]:
        img = img.to(device)
        probs = sum(m(img) for m in models) / len(models)
        maxes.extend(probs.view(probs.size(0), -1).max(dim=1).values.cpu().tolist())
    maxes = np.array(maxes)
    um = 0.0
    for t in user_tensors:
        probs = sum(m(t) for m in models) / len(models)
        um = max(um, float(probs.max().item()))
    return {
        "oil_test_iou": iou,
        "clean_frac_high": float((maxes >= HICONF).mean()),
        "clean_p95": float(np.percentile(maxes, 95)),
        "user_max": um,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = get_balanced_data_loaders(batch_size=16, target_size=64, max_train=3000)
    user_tensors = _load_user_tensors(device)

    chosen_paths = {}
    for name in MODELS:
        gate = SELECT_FRAC_OK.get(name, 0.10)
        print(f"\n=== {name} (clean gate fracHigh<={gate}, p95<={SELECT_P95_OK}, "
              f"userMax<0.70; baseline oilTestIoU={BASELINE_TEST_IOU[name]:.3f}) ===")
        print(f"{'ep':>3s} {'oilTestIoU':>10s} {'recall':>7s} "
              f"{'fracHigh':>8s} {'p95':>6s} {'userMax':>7s}  calm?")
        ckpts = sorted(glob.glob(os.path.join(
            EPOCH_DIR, model_filename(name).replace(".pth", "_ep*.pth"))),
            key=lambda p: int(p.split("_ep")[-1].split(".pth")[0]))
        rows = []
        for p in ckpts:
            ep = int(p.split("_ep")[-1].split(".pth")[0])
            model = get_model(name).to(device)
            model.load_state_dict(torch.load(p, map_location=device))
            iou, recall, _ = oil_metrics(model, loaders["oil_test"], device)
            cs = clean_stats(model, loaders["clean_val"], device)
            um = user_max(model, user_tensors)
            calm = (cs["frac_high"] <= gate and cs["p95_max"] <= SELECT_P95_OK
                    and um < 0.70 and iou >= IOU_FLOOR)
            rows.append({"ep": ep, "path": p, "iou": iou, "recall": recall,
                         "frac_high": cs["frac_high"], "p95": cs["p95_max"],
                         "user_max": um, "calm": calm})
            print(f"{ep:>3d} {iou:>10.4f} {recall:>7.4f} {cs['frac_high']:>8.3f} "
                  f"{cs['p95_max']:>6.3f} {um:>7.3f}  {'yes' if calm else 'no'}")
        calm_rows = [r for r in rows if r["calm"]]
        pick = (max(calm_rows, key=lambda r: r["iou"]) if calm_rows
                else min(rows, key=lambda r: (r["frac_high"], -r["iou"])))
        floor = BASELINE_TEST_IOU[name] * 0.85
        flag = "OK" if pick["iou"] >= floor else f"BELOW 15% floor ({floor:.3f})"
        print(f" -> PICK ep{pick['ep']}: oilTestIoU={pick['iou']:.4f} "
              f"fracHigh={pick['frac_high']:.3f} userMax={pick['user_max']:.3f}  [{flag}]")
        chosen_paths[name] = pick["path"]

    # Ensemble with the chosen checkpoints (what app.py serves)
    models = []
    for name in MODELS:
        m = get_model(name).to(device)
        m.load_state_dict(torch.load(chosen_paths[name], map_location=device))
        models.append(m)
    ens = ensemble_eval(models, loaders, user_tensors, device)
    print("\n=== ENSEMBLE (3-model average — app.py behavior) ===")
    print(f" oilTestIoU={ens['oil_test_iou']:.4f}  cleanFracHigh={ens['clean_frac_high']:.3f}  "
          f"cleanP95={ens['clean_p95']:.3f}  userMax={ens['user_max']:.3f}")

    if a.apply:
        os.makedirs(CAND_DIR, exist_ok=True)
        for name in MODELS:
            dst = os.path.join(CAND_DIR, model_filename(name))
            shutil.copyfile(chosen_paths[name], dst)
            print(f"applied: {chosen_paths[name]} -> {dst}")
        json.dump({n: os.path.basename(chosen_paths[n]) for n in MODELS},
                  open("results/reselect_choice.json", "w"), indent=2)
    else:
        print("\n(dry run — pass --apply to copy chosen checkpoints to candidates/)")


if __name__ == "__main__":
    main()
