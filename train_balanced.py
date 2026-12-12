"""Train the three segmentation networks and evaluate the selected checkpoints.

Use --all-data for a complete pass over each eligible training image per epoch.
Checkpoint selection and threshold calibration use validation data. Each test
source is evaluated at that fixed threshold and reported separately.
"""
import os
import hashlib
import json
import time
import random
import argparse

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import ConcatDataset, DataLoader

from dataset import get_balanced_data_loaders
from models import get_model, count_parameters
from retraining import (
    candidate_quality_gate,
    checkpoint_bytes,
    evaluate_thresholds,
    load_verified_checkpoint,
    robust_segmentation_loss,
    write_candidate_checkpoint,
)

MODELS = ["CNN", "DeepLabV3+", "Hybrid CNN-Transformer"]
CAND_DIR = "saved_models/candidates"
HICONF = 0.80          # native prob >= this = "confident oil" (matches detection.py)
IOU_FLOOR = 0.20       # don't select a near-degenerate epoch just for clean calm

# Constrained-selection gates: keep clean water calm, then maximize oil IoU.
# Keep the original experiment's per-family validation tolerances for comparison.
SELECT_FRAC_OK = {"CNN": 0.15, "DeepLabV3+": 0.10, "Hybrid CNN-Transformer": 0.10}
SELECT_P95_OK = 0.75

USER_CLEAN = [
    "attached_assets/IMG_20260611_114400_1781762749167.jpg",
    "attached_assets/IMG_20260608_144710_1781762774732.jpg",
]


def model_filename(name):
    return name.replace("+", "plus").replace(" ", "_") + ".pth"


def report_path(name, profile):
    prefix = "compact" if profile == "compact" else "retrain"
    return os.path.join("results", f"{prefix}_{model_filename(name)[:-4]}.json")


def balanced_loss(pred, mask, lambda_clean, topk_frac):
    """Combine class-aware overlap supervision with difficult clean-water pixels."""
    return robust_segmentation_loss(
        pred, mask, clean_penalty=lambda_clean, hard_negative_fraction=topk_frac
    )


@torch.no_grad()
def oil_metrics(model, loader, device, threshold=0.5):
    model.eval()
    inter = union = tp = fp = fn = 0.0
    for img, mask in loader:
        img = img.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        pred = (model(img) >= float(threshold)).float()
        inter += (pred * mask).sum().item()
        union += ((pred + mask) > 0).float().sum().item()
        tp += (pred * mask).sum().item()
        fp += (pred * (1 - mask)).sum().item()
        fn += ((1 - pred) * mask).sum().item()
    iou = inter / (union + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    dice = 2 * tp / (2 * tp + fp + fn + 1e-7)
    return iou, recall, dice


@torch.no_grad()
def clean_stats(model, loader, device):
    """Per-image native max probability on clean water — the false-positive rate."""
    model.eval()
    maxes = []
    for img, _ in loader:
        img = img.to(device, non_blocking=True)
        out = model(img)
        m = out.view(out.size(0), -1).max(dim=1).values.cpu().numpy()
        maxes.extend(m.tolist())
    if not maxes:
        raise ValueError("Clean-water validation requires a non-empty dataset.")
    maxes = np.asarray(maxes)
    return {
        "mean_max": float(maxes.mean()),
        "p95_max": float(np.percentile(maxes, 95)),
        "frac_high": float((maxes >= HICONF).mean()),
        "n": int(len(maxes)),
    }


def _load_user_tensors(device, target_size):
    tens = []
    for p in USER_CLEAN:
        if not os.path.exists(p):
            continue
        with Image.open(p) as photo:
            img = ImageOps.exif_transpose(photo).convert("RGB").resize(
                (target_size, target_size), Image.Resampling.BILINEAR
            )
        arr = np.array(img, dtype=np.float32) / 255.0
        tens.append(torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device))
    return tens


@torch.no_grad()
def user_max(model, tensors):
    """Worst-case native max-prob across the user's real clean photos (monitoring)."""
    if not tensors:
        return 0.0
    model.eval()
    return max(float(model(t).max().item()) for t in tensors)


def select_epoch(name, history):
    """Constrained selection: among calm-enough epochs, maximize oil IoU."""
    frac_ok = SELECT_FRAC_OK.get(name, 0.10)
    elig = [h for h in history
            if h["clean_frac_high"] <= frac_ok
            and h["clean_p95_max"] <= SELECT_P95_OK
            and h["oil_iou"] >= IOU_FLOOR]
    if elig:
        chosen = max(elig, key=lambda item: (item["oil_iou"], item["oil_recall"]))
        return chosen, "validation-max-iou-with-clean-water-constraints"
    chosen = min(history, key=lambda h: (h["clean_frac_high"], -h["oil_iou"]))
    return chosen, "fallback-calmest"


def evaluate_holdouts(model, loaders, device, batch_size):
    """Calibrate on validation, then measure each independent test source."""
    validation_loader = DataLoader(
        ConcatDataset(
            [loaders["oil_val"].dataset, loaders["clean_val"].dataset]
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    calibrated, _ = evaluate_thresholds(model, validation_loader, device)
    calibrated_threshold = calibrated["threshold"]
    pooled, _ = evaluate_thresholds(
        model, loaders["oil_test"], device, thresholds=(calibrated_threshold,)
    )
    pooled["images"] = len(loaders["oil_test"].dataset)
    test_by_source = {}
    for source, loader in loaders["test_by_source"].items():
        metrics, _ = evaluate_thresholds(
            model, loader, device, thresholds=(calibrated_threshold,)
        )
        test_by_source[source] = {"images": len(loader.dataset), **metrics}
    return calibrated, pooled, test_by_source


def train_one(name, loaders, args, device, logf):
    user_tensors = _load_user_tensors(device, args.target_size)
    model = get_model(name, profile=args.profile).to(device, memory_format=torch.channels_last)
    initialization = "scratch"
    if args.init_from:
        ipath = os.path.join(args.init_from, model_filename(name))
        if os.path.exists(ipath):
            model.load_state_dict(
                torch.load(ipath, map_location=device, weights_only=True)
            )
            initialization = ipath
            print(f"[{name}] warm-start from {ipath}", flush=True)
        else:
            print(f"[{name}] WARN: init-from missing, training from scratch: {ipath}",
                  flush=True)
    lr = args.cnn_lr if name == "CNN" else args.lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history = []
    os.makedirs(CAND_DIR, exist_ok=True)
    t0 = time.time()
    best_score = -float("inf")
    epochs_without_improvement = 0

    if not len(loaders["train"]):
        raise ValueError("Training requires at least one batch.")

    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        tl = 0.0
        nb = 0
        for img, mask in loaders["train"]:
            img = img.to(device, memory_format=torch.channels_last, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=amp_enabled or (device.type == "cpu" and args.cpu_bf16)
            ):
                loss = balanced_loss(
                    model(img), mask, args.lambda_clean, args.topk_frac
                )
            if not torch.isfinite(loss):
                raise ValueError(f"{name} produced a non-finite loss at epoch {ep}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * img.shape[0]
            nb += img.shape[0]
        sched.step()

        iou, recall, dice = oil_metrics(model, loaders["oil_val"], device)
        cs = clean_stats(model, loaders["clean_val"], device)
        umax = user_max(model, user_tensors)
        rec = {
            "epoch": ep, "train_loss": tl / max(nb, 1),
            "oil_iou": iou, "oil_recall": recall, "oil_dice": dice,
            "clean_mean_max": cs["mean_max"], "clean_p95_max": cs["p95_max"],
            "clean_frac_high": cs["frac_high"], "user_max": umax,
        }
        history.append(rec)
        selected, _ = select_epoch(name, history)
        if selected["epoch"] == ep:
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        line = (f"[{name}] ep{ep}/{args.epochs} loss={rec['train_loss']:.4f} "
                f"oilIoU={iou:.4f} recall={recall:.4f} "
                f"cleanMeanMax={cs['mean_max']:.4f} cleanP95={cs['p95_max']:.4f} "
                f"cleanFracHigh={cs['frac_high']:.3f} userMax={umax:.3f}")
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

        # Optimize oil IoU while penalizing clean-water false-positive behavior.
        # This keeps early stopping aligned with the constrained checkpoint rule.
        score = iou - 0.50 * cs["frac_high"] - 0.10 * cs["p95_max"]
        if score > best_score + args.min_delta:
            best_score = score
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if args.patience and epochs_without_improvement >= args.patience:
            stop = f"[{name}] early stop at epoch {ep}; no validation gain"
            print(stop, flush=True)
            logf.write(stop + "\n"); logf.flush()
            break

    dt = time.time() - t0
    chosen, reason = select_epoch(name, history)
    best_epoch = chosen["epoch"]
    model.load_state_dict(best_state)
    calibrated, pooled, test_by_source = evaluate_holdouts(
        model, loaders, device, args.batch_size
    )
    calibrated_threshold = calibrated["threshold"]
    t_iou, t_recall, t_dice = pooled["iou"], pooled["recall"], pooled["dice"]
    model = model.cpu().eval()
    cand_path, checkpoint_sha = write_candidate_checkpoint(
        checkpoint_bytes(model), CAND_DIR, name
    )
    model, verified_sha = load_verified_checkpoint(
        cand_path, lambda: get_model(name, profile=args.profile), checkpoint_sha
    )
    quality_gate = candidate_quality_gate(
        calibrated,
        {"iou": t_iou, "recall": t_recall},
    )

    summary = {
        "model": name, "profile": args.profile, "best_epoch": best_epoch, "selection": reason,
        "best_val": chosen,
        "oil_test_iou": t_iou, "oil_test_recall": t_recall, "oil_test_dice": t_dice,
        "train_time": dt, "num_parameters": count_parameters(model),
        "lr": lr, "weight_decay": args.weight_decay,
        "lambda_clean": args.lambda_clean, "topk_frac": args.topk_frac,
        "target_size": args.target_size, "batch_size": args.batch_size,
        "amp": amp_enabled, "epochs_completed": len(history),
        "best_threshold": calibrated_threshold,
        "confirmation_threshold": calibrated_threshold,
        "checkpoint_sha256": verified_sha,
        "checkpoint_reload_verified": True,
        "quality_gate": quality_gate,
        "protocol": "validation-selected-source-holdouts-v4",
        "seed": args.seed, "training_data": loaders["info"],
        "test_by_source": test_by_source, "test_metrics": pooled,
        "cpu_bf16": args.cpu_bf16 and device.type == "cpu",
        "initialization": initialization,
        "calibrated_validation": calibrated,
        "history": history,
    }
    os.makedirs("results", exist_ok=True)
    out = report_path(name, args.profile)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    final = (f"DONE {name}: {reason} best_ep{best_epoch} testIoU={t_iou:.4f} "
             f"testRecall={t_recall:.4f} cleanFracHigh={chosen['clean_frac_high']:.3f} "
             f"cleanP95={chosen['clean_p95_max']:.4f} userMax={chosen['user_max']:.3f} "
             f"time={dt:.0f}s")
    print(final, flush=True)
    logf.write(final + "\n"); logf.flush()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--epochs", type=int, default=8)
    samples = ap.add_mutually_exclusive_group()
    samples.add_argument("--max-train", type=int, default=3000)
    samples.add_argument("--all-data", action="store_true",
                         help="include every eligible real training image each epoch")
    ap.add_argument("--profile", choices=("compact", "original"), default="original")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu-bf16", action="store_true",
                    help="use CPU bfloat16 for convolutions on supported processors")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--target-size", type=int, choices=(64, 96, 128), default=64)
    ap.add_argument(
        "--workers", type=int, default=max(0, min(4, (os.cpu_count() or 2) - 1))
    )
    ap.add_argument("--neg-frac", type=float, default=0.50)
    ap.add_argument("--synth-frac", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--cnn-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lambda-clean", type=float, default=0.5)
    ap.add_argument("--topk-frac", type=float, default=0.03)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--min-delta", type=float, default=1e-4)
    ap.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=True,
        help="use CUDA mixed precision when a GPU is available",
    )
    ap.add_argument("--init-from", type=str, default="",
                    help="warm-start each model from <dir>/<model>.pth (e.g. saved_models)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    names = a.models if a.models else MODELS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if any(name not in MODELS for name in names):
        ap.error(f"model names must be chosen from {MODELS}")
    if a.epochs < 1:
        ap.error("--epochs must be positive")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    torch.set_float32_matmul_precision("high")

    print("Building balanced loaders...", flush=True)
    loaders = get_balanced_data_loaders(
        batch_size=a.batch_size, target_size=a.target_size,
        max_train=None if a.all_data else a.max_train, neg_frac=a.neg_frac, seed=a.seed,
        synth_frac=a.synth_frac, num_workers=a.workers,
    )
    print("Mix:", loaders["info"], flush=True)

    os.makedirs(CAND_DIR, exist_ok=True)
    os.makedirs("results", exist_ok=True)
    progress_log = os.path.join(CAND_DIR, "training.log")
    with open(progress_log, "a", encoding="utf-8") as logf:
        logf.write(f"\n=== run {time.strftime('%Y-%m-%d %H:%M:%S')} "
                   f"models={names} epochs={a.epochs} "
                   f"lambda_clean={a.lambda_clean} wd={a.weight_decay} "
                   f"lr={a.lr} cnn_lr={a.cnn_lr} "
                   f"target_size={a.target_size} batch={a.batch_size} "
                   f"workers={a.workers} amp={a.amp} "
                   f"init_from={a.init_from or 'scratch'} "
                   f"mix={loaders['info']} ===\n")
        logf.flush()
        for name in names:
            cand = os.path.join(CAND_DIR, model_filename(name))
            if os.path.exists(cand) and not a.force:
                report = report_path(name, a.profile)
                if not os.path.isfile(report):
                    ap.error(f"{cand} exists without its report. Use --force to retrain.")
                with open(report, encoding="utf-8") as handle:
                    previous = json.load(handle)
                with open(cand, "rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                if previous.get("checkpoint_sha256") != digest:
                    ap.error(f"{report} and {cand} disagree. Use --force to retrain.")
                previous_data = previous.get("training_data", {})
                if previous_data.get("full_corpus") != a.all_data:
                    ap.error(f"{cand} used a different data scope. Use --force to retrain.")
                msg = f"skip {name}: matching checkpoint and report exist; use --force to rerun"
                print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
                continue
            train_one(name, loaders, a, device, logf)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
