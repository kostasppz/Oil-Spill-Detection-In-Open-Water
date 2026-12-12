"""Resolve published SpillScan weights and experimental records for inference."""

import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "saved_models"
RESULTS_DIR = ROOT / "results"
MODEL_FILES = {
    "CNN": "CNN.pth",
    "DeepLabV3+": "DeepLabV3plus.pth",
    "Hybrid CNN-Transformer": "Hybrid_CNN-Transformer.pth",
}
MODEL_NAMES = list(MODEL_FILES)
MODEL_REMOTE_GDRIVE = {
    "DeepLabV3+": {
        "id": "19lyQ-IJt3AEggySgcEIqUiaHMIv2xY1t",
        "sha256": "0c033c65460c420771f500fdd2ab63671335099e465f58a1607b6c6b7ae1c69b",
    }
}
MODEL_CACHE_DIR = Path(tempfile.gettempdir()) / "spillscan_model_cache"
LOGGER = logging.getLogger("spillscan")


def load_results():
    try:
        return json.loads((RESULTS_DIR / "results.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        LOGGER.exception("Could not read the published experimental record.")
        return None


def is_model_available(model_name):
    """List local weights and architectures configured for on-demand download."""
    return (MODEL_DIR / MODEL_FILES[model_name]).is_file() or model_name in MODEL_REMOTE_GDRIVE


def _matches(path, expected):
    if not path.is_file():
        return False
    if not expected:
        return True
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def resolve_model_path(model_name):
    """Prefer a local checkpoint matching the record, then a verified remote copy."""
    local_path = MODEL_DIR / MODEL_FILES[model_name]
    remote = MODEL_REMOTE_GDRIVE.get(model_name)
    record = (load_results() or {}).get(model_name, {})
    expected = record.get("checkpoint_sha256") or (remote and remote["sha256"])
    if _matches(local_path, expected):
        return local_path
    if not remote or remote["sha256"] != expected:
        return None

    cache_path = MODEL_CACHE_DIR / local_path.name
    if _matches(cache_path, expected):
        return cache_path

    import gdown

    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=MODEL_CACHE_DIR, delete=False) as stream:
        staging = Path(stream.name)
    try:
        downloaded = gdown.download(id=remote["id"], output=str(staging), quiet=True)
        if downloaded and _matches(staging, expected):
            os.replace(staging, cache_path)
            return cache_path
        raise OSError(f"Could not verify the downloaded weights for {model_name}")
    finally:
        staging.unlink(missing_ok=True)


def compact_available():
    """Only offer the complete research run once its weights and reports exist."""
    return all(
        (MODEL_DIR / "compact" / filename).is_file()
        and (RESULTS_DIR / "full_data" / f"compact_{Path(filename).stem}.json").is_file()
        for filename in MODEL_FILES.values()
    )


def load_compact_results():
    """Present full-data reports in the same format as the archived run."""
    report_dir = RESULTS_DIR / "full_data"
    screening_path = report_dir / "compact_screening.json"
    screening = json.loads(screening_path.read_text(encoding="utf-8"))["models"] if screening_path.is_file() else {}
    results = {}
    for model_name, filename in MODEL_FILES.items():
        path = report_dir / f"compact_{Path(filename).stem}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        scene_metrics = screening.get(model_name, {})
        if scene_metrics.get("checkpoint_sha256") == record["checkpoint_sha256"]:
            record["screening"] = scene_metrics
        history = record["history"]
        results[model_name] = {
            **record,
            "model_name": model_name,
            "train_losses": [epoch["train_loss"] for epoch in history],
            "val_ious": [epoch["oil_iou"] for epoch in history],
            "val_dices": [epoch["oil_dice"] for epoch in history],
            "training_time": record["train_time"],
        }
    return results


def validation_rank(record):
    """Rank by eligible scene sensitivity, then by calibrated or legacy validation IoU."""
    screening = record.get("screening", {})
    sensitivity = screening.get("validation", {}).get("pooled", {}).get("sensitivity")
    eligible = screening.get("validation_target_met") is True and sensitivity is not None
    iou = record.get("calibrated_validation", {}).get("iou")
    return (
        eligible,
        sensitivity if eligible else 0.0,
        iou is not None,
        iou if iou is not None else max(record.get("val_ious") or [-1.0]),
    )
