"""Calibrate single-model scene alerts and score the fixed source test sets.

Run with the original, version-pinned data so scene labels reflect the full
annotations even when a small slick disappears during resizing to 64 × 64.
"""

import argparse
from collections import Counter
import json
from math import ceil, floor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Subset

from dataset import get_balanced_data_loaders
import detection
from image_input import preprocess_image
from model_store import MODEL_FILES
from models import get_model
from retraining import load_verified_checkpoint


MAX_FALSE_ALERT_RATE = 0.05


def scene_manifest(dataset):
    """Keep the split's exact indices and the original annotation-presence flag."""
    if isinstance(dataset, Subset):
        rows = scene_manifest(dataset.dataset)
        return [rows[index] for index in dataset.indices]
    if isinstance(dataset, ConcatDataset):
        return [row for child in dataset.datasets for row in scene_manifest(child)]
    return list(zip(dataset.image_paths, dataset.mask_flags, strict=True))


def predict_scenes(model, loaders, batch_size):
    output = {}
    for source, loader in loaders.items():
        rows = scene_manifest(loader.dataset)
        predictions = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            tensors = [preprocess_image(path)[1] for path, _ in batch]
            probabilities = detection._predict_batch(model, torch.cat(tensors), tta_level="high")
            if not np.isfinite(probabilities).all():
                raise ValueError(f"Non-finite model probabilities on {source}")
            predictions.extend(
                (prob, oil) for prob, (_, oil) in zip(probabilities, batch, strict=True)
            )
        output[source] = predictions
    return output


def is_alert(probability, pixel_threshold, scene_threshold):
    # Single-model confirmation depends entirely on the native probability map.
    # The display-resolution argument affects overlays and abstention wording.
    decision = detection.decide_detection(
        probability, probability, pixel_threshold, confirmation_threshold=scene_threshold
    )
    return decision['status'] == detection.CONFIRMED_OIL


def choose_threshold(validation, pixel_threshold):
    negatives = sorted(
        (prob for rows in validation.values() for prob, oil in rows if not oil),
        key=lambda prob: float(prob.max()), reverse=True,
    )
    if not negatives:
        raise ValueError('Scene calibration requires labeled clean validation images.')
    allowed = floor(MAX_FALSE_ALERT_RATE * len(negatives))
    # Try every admissible 0.01 increment in ascending order. The morphology
    # can switch behavior as a component thins, so avoid a monotonicity assumption.
    for percent in range(ceil(100 * max(0.30, pixel_threshold) - 1e-8), 96):
        threshold = percent / 100
        alerts = 0
        for prob in negatives:
            if prob.max() < threshold:
                break  # Lower peaks cannot reach the threshold on any pixel.
            alerts += int(is_alert(prob, pixel_threshold, threshold))
            if alerts > allowed:
                break
        if alerts <= allowed:
            return threshold, True
    return 0.95, False


def rates(counts):
    true_alerts = counts[True, True]
    false_alerts = counts[False, True]
    missed = counts[True, False]
    quiet_negatives = counts[False, False]
    positive = true_alerts + missed
    negative = false_alerts + quiet_negatives
    return {
        "scenes": positive + negative,
        "positive_scenes": positive,
        "negative_scenes": negative,
        "true_alerts": true_alerts,
        "missed_positive_scenes": missed,
        "false_alerts": false_alerts,
        "correct_negative_scenes": quiet_negatives,
        "sensitivity": true_alerts / positive if positive else None,
        "false_alert_rate": false_alerts / negative if negative else None,
    }


def summarize(predictions, pixel_threshold, scene_threshold):
    pooled = Counter()
    by_source = {}
    for source, rows in predictions.items():
        counts = Counter(
            (oil, is_alert(prob, pixel_threshold, scene_threshold)) for prob, oil in rows
        )
        by_source[source] = rates(counts)
        pooled.update(counts)
    return {"pooled": rates(pooled), "by_source": by_source}


def evaluate_model(name, weights_dir, results_dir, loaders, batch_size):
    filename = MODEL_FILES[name]
    path = results_dir / f"compact_{Path(filename).stem}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record['seed'] != 42 or not record['training_data']['full_corpus']:
        raise ValueError('Screening evaluation requires the matching seed-42 full-data split.')
    model, digest = load_verified_checkpoint(
        weights_dir / filename,
        lambda: get_model(name, profile="compact"),
        record["checkpoint_sha256"],
    )
    pixel_threshold = record['best_threshold']
    validation = predict_scenes(model, loaders['val_by_source'], batch_size)
    threshold, met = choose_threshold(validation, pixel_threshold)
    val_scores = summarize(validation, pixel_threshold, threshold)
    # The test sources are first scored after validation selection is complete.
    test = predict_scenes(model, loaders['test_by_source'], batch_size)
    return {
        'checkpoint_sha256': digest, 'pixel_threshold': pixel_threshold,
        'confirmation_threshold': threshold, 'validation_target_met': met,
        'validation': val_scores, 'test': summarize(test, pixel_threshold, threshold),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-dir', type=Path, default=Path('saved_models/compact'))
    parser.add_argument('--results-dir', type=Path, default=Path('results/full_data'))
    parser.add_argument(
        '--output', type=Path, default=Path('results/full_data/compact_screening.json')
    )
    parser.add_argument('--models', nargs='+', choices=MODEL_FILES, default=list(MODEL_FILES))
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    loaders = get_balanced_data_loaders(
        max_train=None, seed=42, synth_frac=0, batch_size=args.batch_size
    )
    report = {
        'protocol': 'full-data-native-scene-screening-v1', 'seed': 42,
        'mode': 'Single model, 8-view D4 average, CPU float32, 64x64 app input',
        'clean_validation_target': MAX_FALSE_ALERT_RATE,
        'selection': ('Lowest 0.01 confirmation threshold from the pixel threshold through 0.95 '
                      'with at most 5% confirmed alerts among all validation negatives pooled. '
                      'If the target cannot be reached, record 0.95 and flag the failure.'),
        'labels': ('An image is positive if its original-resolution label contains oil, '
                   'regardless of the number of oil pixels after resampling. Intel sea images '
                   'are presumed negative. Scene sensitivity counts any confirmed alert in a '
                   'positive scene, even if the localization differs from the reference.'),
        'outcome': ('Confirmed oil is an alert. Inconclusive and no signature are both '
                    'counted as unconfirmed. Single-model confirmation uses only the native '
                    'probability map; display refinement does not affect the alert.'),
        'models': {},
    }
    for name in args.models:
        metrics = evaluate_model(name, args.weights_dir, args.results_dir, loaders, args.batch_size)
        report['models'][name] = metrics
        cutoff = metrics["confirmation_threshold"]
        print(f"{name} cutoff {cutoff:.2f} | test {metrics['test']['pooled']}", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
