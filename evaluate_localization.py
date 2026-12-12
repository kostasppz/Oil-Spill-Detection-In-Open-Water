"""Score visible detector regions on the four original-resolution test sources.

To compare with the previous release, first export its detector module with
`git show 452568e:detection.py > /tmp/spillscan_previous_detection.py`, then run
`python evaluate_localization.py --previous-detector /tmp/spillscan_previous_detection.py`.
Use the pinned original data, or set SPILLSCAN_DATA_ROOT to its extracted roots.
"""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import ConcatDataset, Subset

from dataset import _oil_mask, _read_yolo_polygons, get_balanced_data_loaders
import detection
from image_input import preprocess_image
from model_store import MODEL_FILES
from models import get_model
from retraining import load_verified_checkpoint


MODEL_NAME = 'DeepLabV3+'
DISPLAY_MAX = 768


def test_manifest(dataset):
    if isinstance(dataset, Subset):
        rows = test_manifest(dataset.dataset)
        return [rows[idx] for idx in dataset.indices]
    if isinstance(dataset, ConcatDataset):
        return [row for child in dataset.datasets for row in test_manifest(child)]
    if hasattr(dataset, 'pairs'):
        return dataset.pairs
    return [(path, None) for path in dataset.image_paths]


def ground_truth(source, label, size):
    if label is None:
        return np.zeros((size[1], size[0]), dtype=bool), False
    if source == 'uav':
        mask = Image.new('1', size)
        polygons = _read_yolo_polygons(label)
        draw = ImageDraw.Draw(mask)
        for polygon in polygons:
            draw.polygon([(x * size[0], y * size[1]) for x, y in polygon], fill=1)
        return np.asarray(mask, dtype=bool), bool(polygons)
    with Image.open(label) as annotated:
        mask = _oil_mask(annotated, sentinel_palette=(source == 'aerial'))
    positive = mask.getbbox() is not None
    aligned = mask.resize(size, Image.Resampling.NEAREST)
    return np.asarray(aligned, dtype=bool), positive


def measure(decision, truth, positive):
    mask = decision['mask']
    alert = decision['status'] == detection.CONFIRMED_OIL
    ref_count = int(np.count_nonzero(truth))
    selected = int(np.count_nonzero(mask))
    intersection = int(np.count_nonzero(mask & truth))
    coverage = selected / mask.size
    reference_coverage = ref_count / mask.size
    union = selected + ref_count - intersection
    return Counter({
        'scenes': 1,
        'positive': int(positive),
        'confirmed_positive': int(alert and positive),
        'confirmed_negative': int(alert and not positive),
        'localized': int(selected > 0),
        'unresolved': int(decision.get('localization_unresolved', False)),
        'screening_core': int(decision.get('localization_method') == 'screening_core'),
        'tiled_support': int(decision.get('localization_method') == 'tiled_support'),
        'whole_frame': int(coverage >= .90),
        'whole_frame_on_clean': int(coverage >= .90 and not positive),
        'whole_frame_on_partial_or_clean': int(coverage >= .90 and reference_coverage < .50),
        'pixels': mask.size,
        'selected_pixels': selected,
        'reference_pixels': ref_count,
        'intersection': intersection,
        'union': union,
        'visible_positive': int(ref_count > 0),
        'positive_iou_sum': intersection / union if ref_count else 0.0,
        'coverage_sum': coverage,
        'reference_coverage_sum': reference_coverage,
        'coverage_error_sum': abs(coverage - reference_coverage),
    })


def summarize(counts):
    n = counts['scenes']
    positive = counts['positive']
    negative = n - positive
    return {
        'scenes': n, 'positive_scenes': positive, 'negative_scenes': negative,
        'confirmed_positive': counts['confirmed_positive'],
        'confirmed_negative': counts['confirmed_negative'],
        'sensitivity': counts['confirmed_positive'] / positive if positive else None,
        'false_alert_rate': counts['confirmed_negative'] / negative if negative else None,
        'scenes_with_visible_roi': counts['localized'],
        'unresolved_localizations': counts['unresolved'],
        'localized_with_screening_core': counts['screening_core'],
        'localized_with_tiled_support': counts['tiled_support'],
        'near_whole_frame_masks': counts['whole_frame'],
        'near_whole_frame_on_clean': counts['whole_frame_on_clean'],
        'near_whole_frame_with_reference_below_half': counts['whole_frame_on_partial_or_clean'],
        'pooled_roi_iou': counts['intersection'] / counts['union'] if counts['union'] else None,
        'pooled_roi_precision': (counts['intersection'] / counts['selected_pixels']
                                 if counts['selected_pixels'] else None),
        'pooled_roi_recall': (counts['intersection'] / counts['reference_pixels']
                              if counts['reference_pixels'] else None),
        'mean_positive_scene_iou': (counts['positive_iou_sum'] / counts['visible_positive']
                                    if counts['visible_positive'] else None),
        'mean_predicted_coverage': counts['coverage_sum'] / n,
        'mean_reference_coverage': counts['reference_coverage_sum'] / n,
        'mean_absolute_coverage_error': counts['coverage_error_sum'] / n,
    }


def evaluate_source(source, rows, probabilities, detector, pixel_threshold, scene_threshold,
                    refinement_model):
    counts = Counter()
    for (image_path, label), native in zip(rows, probabilities, strict=True):
        rgb, _ = preprocess_image(image_path)
        rgb.thumbnail((DISPLAY_MAX, DISPLAY_MAX), Image.Resampling.BILINEAR)
        truth, positive = ground_truth(source, label, rgb.size)
        display = np.asarray(rgb)
        full = detector.refine_probability(native, display)
        options = {"confirmation_threshold": scene_threshold}
        if refinement_model is not None:
            def tiled_probability():
                local = detector.predict_tiled(
                    refinement_model, display, analysis_max=192, tta_level="standard", batch_size=16
                )
                return detector.refine_probability(local, display)

            options["tiled_probability"] = tiled_probability
        decision = detector.decide_detection(native, full, pixel_threshold, **options)
        counts.update(measure(decision, truth, positive))
    return counts


def predict(model, rows):
    for start in range(0, len(rows), 32):
        tensors = [preprocess_image(path)[1] for path, _ in rows[start:start + 32]]
        yield from detection._predict_batch(model, torch.cat(tensors), tta_level='high')


def load_previous_detector(path):
    spec = importlib.util.spec_from_file_location('previous_detector', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(sources, detectors, operating_point, model):
    records = {name: {} for name in detectors}
    pooled_counts = {name: Counter() for name in detectors}
    for source, rows, probabilities in sources:
        for name, detector in detectors.items():
            counts = evaluate_source(source, rows, probabilities, detector,
                                     operating_point['pixel_threshold'],
                                     operating_point['confirmation_threshold'],
                                     model if name == 'current' else None)
            records[name][source] = summarize(counts)
            pooled_counts[name].update(counts)
        print(f'Scored {source}: {len(rows)} test scenes', flush=True)
    comparison = {}
    for name, detector in detectors.items():
        comparison[name] = {
            'detector_sha256': hashlib.sha256(Path(detector.__file__).read_bytes()).hexdigest(),
            'pooled': summarize(pooled_counts[name]),
            'by_source': records[name],
        }
    return {
        'protocol': 'eight-view-display-localization-v1',
        'model': MODEL_NAME,
        'checkpoint_sha256': operating_point['checkpoint_sha256'],
        'pixel_threshold': operating_point['pixel_threshold'],
        'scene_confirmation_threshold': operating_point['confirmation_threshold'],
        'split': 'Official four-source tests with the existing UAV lineage filtering; seed 42.',
        'roi': ('A visible region is the returned mask at app display resolution (long edge at '
                'most 768 pixels), including unverified candidate overlays. An absent region '
                'has zero coverage. Pooled IoU sums pixel intersections and unions. Positive-scene '
                'IoU gives each visible positive reference equal weight.'),
        'coverage': ('Fractions of displayed image area. Near-whole-frame masks cover at '
                     'least 90%. Potentially spurious whole-frame masks have under 50% '
                     'reference coverage. A clean frame has no oil in its original annotation.'),
        'scene_outcome': 'Only a final confirmed decision counts as a scene alert.',
        'results': comparison,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-detector', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results/full_data/localization.json'))
    args = parser.parse_args()
    detectors = {
        'current': detection,
        'previous': load_previous_detector(args.previous_detector),
    }
    point = json.loads(Path('results/full_data/compact_screening.json').read_text())['models'][MODEL_NAME]
    model, _ = load_verified_checkpoint(Path('saved_models/compact') / MODEL_FILES[MODEL_NAME],
                                        lambda: get_model(MODEL_NAME, profile='compact'),
                                        point['checkpoint_sha256'])
    loaders = get_balanced_data_loaders(max_train=None, seed=42, synth_frac=0)

    def sources():
        for source, loader in loaders['test_by_source'].items():
            rows = test_manifest(loader.dataset)
            yield source, rows, list(predict(model, rows))

    result = evaluate(sources(), detectors, point, model)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
