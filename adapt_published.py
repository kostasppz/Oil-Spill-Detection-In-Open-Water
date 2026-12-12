"""Fit the pixel classifier on each archived backbone using every training image.

Run evaluate_published.py first to supply the frozen validation comparator.
The adapted checkpoints and their reports are written separately from the
original and compact models.
"""

import argparse
import json
from pathlib import Path
import time

import torch

from dataset import get_balanced_data_loaders
from evaluate_published import CHECKPOINT_HASHES, ORIGINAL_COMMIT
from models import get_model
from retraining import (
    checkpoint_bytes, load_verified_checkpoint, robust_segmentation_loss,
    write_candidate_checkpoint,
)
from train_balanced import evaluate_holdouts, model_filename


SEED = 42
BATCH_SIZE = 32
LEARNING_RATE = 0.001


def fit_head(model, train_loader, cpu_bf16):
    """Update only the output convolution, with fixed backbone statistics."""
    torch.manual_seed(SEED)
    model.to(memory_format=torch.channels_last).eval().requires_grad_(False)
    head = model.final_conv
    head.requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    seen = 0
    loss_sum = 0.
    for images, masks in train_loader:
        optimizer.zero_grad(set_to_none=True)
        images = images.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=cpu_bf16):
            probabilities = model(images)
        loss = robust_segmentation_loss(probabilities.float(), masks, clean_penalty=0.5)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        seen += len(images)
        loss_sum += len(images) * loss.item()
        if seen % 3200 == 0:
            print(f"Processed {seen:,}/{len(train_loader.dataset):,}", flush=True)
    if seen != len(train_loader.dataset):
        raise RuntimeError(f"Expected {len(train_loader.dataset)} training images, saw {seen}")
    return {"images_seen": seen, "mean_loss": loss_sum / seen,
            "trainable_parameters": sum(p.numel() for p in head.parameters())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=Path("saved_models"))
    parser.add_argument("--baselines", type=Path, default=Path("results/published_baselines.json"))
    parser.add_argument("--cpu-bf16", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("saved_models/candidates/adapted"))
    parser.add_argument("--report-dir", type=Path, default=Path("results/candidate_adaptation"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    baselines = json.loads(args.baselines.read_text(encoding="utf-8"))
    loaders = get_balanced_data_loaders(
        max_train=None, batch_size=BATCH_SIZE, target_size=64, seed=SEED,
        synth_frac=0, neg_frac=0.5,
    )
    args.report_dir.mkdir(parents=True, exist_ok=True)
    for name, expected_sha in CHECKPOINT_HASHES.items():
        baseline = baselines["models"][name]
        if baseline["checkpoint_sha256"] != expected_sha or baselines["seed"] != SEED:
            raise ValueError(f"{name}: baseline comparison needs the archived checkpoint and split")
        print(f"Adapting {name}", flush=True)
        model, _ = load_verified_checkpoint(
            args.weights_dir / model_filename(name), lambda: get_model(name), expected_sha
        )
        initial_state = {k: v.clone() for k, v in model.state_dict().items()}
        started = time.monotonic()
        stats = fit_head(model, loaders["train"], args.cpu_bf16)
        training_seconds = time.monotonic() - started
        changed = [key for key, tensor in model.state_dict().items()
                   if not torch.equal(tensor, initial_state[key])]
        if set(changed) != {"final_conv.weight", "final_conv.bias"}:
            raise RuntimeError(f"Unexpected parameter changes: {changed}")
        path, digest = write_candidate_checkpoint(checkpoint_bytes(model), args.output_dir, name)
        model, _ = load_verified_checkpoint(path, lambda: get_model(name), digest)
        validation, pooled, by_source = evaluate_holdouts(
            model, loaders, torch.device("cpu"), BATCH_SIZE
        )
        baseline_score = baseline["calibrated_validation"]["selection_score"]
        result = {
            "model": name, "profile": "original", "adaptation": "final_conv",
            "initial_commit": ORIGINAL_COMMIT, "initial_checkpoint_sha256": expected_sha,
            "checkpoint_sha256": digest, "checkpoint_reload_verified": True,
            "protocol": baselines["protocol"], "limitation": baselines["limitation"],
            "epochs": 1, "batch_size": BATCH_SIZE, "seed": SEED, "target_size": 64,
            "optimizer": "AdamW", "learning_rate": LEARNING_RATE, "weight_decay": 1e-4,
            "clean_penalty": 0.5, "grad_clip": 1.0, "cpu_bf16": args.cpu_bf16,
            "training_seconds": training_seconds, "training_data": loaders["info"],
            "changed_state_keys": changed, **stats,
            "baseline_validation_score": baseline_score, "calibrated_validation": validation,
            "best_threshold": validation["threshold"],
            "preferred_on_validation": (
                "adapted" if validation["selection_score"] > baseline_score else "original"
            ),
            "test_metrics": pooled, "test_by_source": by_source,
        }
        report = args.report_dir / f"{path.stem}.json"
        report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{name}: saved {report}", flush=True)


if __name__ == "__main__":
    main()
