"""Re-score the original bundled checkpoints with the current training protocol.

Run from the repository root with the archived weights from commit a39ff2a3
in --weights-dir. The full-data experiment uses the same evaluate_holdouts
function to calibrate thresholds and score the fixed test partitions.
"""

import argparse
import json
from pathlib import Path

import torch

from dataset import get_balanced_data_loaders
from models import get_model
from retraining import load_verified_checkpoint
from train_balanced import evaluate_holdouts, model_filename


ORIGINAL_COMMIT = "a39ff2a3ec99efebfe47730dc69ef72287523f1d"
CHECKPOINT_HASHES = {
    "CNN": "da00e4103b3082f7a4e24f2d7685908e18d8824053ca144326e2f2205745d82c",
    "Hybrid CNN-Transformer": "d476f007a2cbf16fadfd93945c5a10de666766606ab7b0e13f4310443a83bdfe",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=Path("saved_models"))
    parser.add_argument("--output", type=Path, default=Path("results/published_baselines.json"))
    args = parser.parse_args()

    seed = 42
    batch_size = 32
    device = torch.device("cpu")
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    loaders = get_balanced_data_loaders(
        max_train=None, batch_size=batch_size, target_size=64, seed=seed,
        synth_frac=0, neg_frac=0.5,
    )
    report = {
        "checkpoint_commit": ORIGINAL_COMMIT,
        "protocol": "validation-selected-source-holdouts-v4",
        "seed": seed,
        "target_size": 64,
        "evaluation": "Validation-calibrated, single-pass native segmentation.",
        "limitation": (
            "The historical pipeline used samples from the Deep-SAR and Intel official "
            "test splits for validation. These measurements use the same test images "
            "and scoring rules as the new experiment. Prior exposure limits their "
            "interpretation as independent evidence for the historical models."
        ),
        "validation_images": {
            "oil_sources": len(loaders["oil_val"].dataset),
            "clean_water": len(loaders["clean_val"].dataset),
        },
        "models": {},
    }
    for name, expected_sha in CHECKPOINT_HASHES.items():
        path = args.weights_dir / model_filename(name)
        model, digest = load_verified_checkpoint(path, lambda: get_model(name), expected_sha)
        validation, pooled, by_source = evaluate_holdouts(
            model, loaders, device, batch_size
        )
        report["models"][name] = {
            "checkpoint_sha256": digest,
            "calibrated_validation": validation,
            "oil_test": pooled,
            "test_by_source": by_source,
        }
        print(f"{name}: validation threshold {validation['threshold']:.2f}, oil test IoU {pooled['iou']:.3f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
