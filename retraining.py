"""Reusable, validation-led retraining utilities for SpillScan.

The Streamlit training workspace and command-line experiments share the
functions in this module.  New checkpoints are always treated as candidates:
they are selected on validation data, serialized separately, and never replace
the published model automatically.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
import hashlib
import os
import shutil
import stat
import time
import zipfile

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from image_input import to_display_rgb


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
MAX_ARCHIVE_FILES = 12_000
MAX_ARCHIVE_BYTES = 250 * 1024 * 1024
THRESHOLD_GRID = tuple(round(value, 2) for value in np.arange(0.30, 0.81, 0.05))


@dataclass(frozen=True)
class TrainingConfig:
    """Parameters for one bounded candidate-training run."""

    model_name: str
    epochs: int = 5
    batch_size: int = 8
    target_size: int = 64
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    patience: int = 3
    grad_clip: float = 1.0
    clean_penalty: float = 0.80
    boundary_weight: float = 0.10
    max_minutes: int = 12
    seed: int = 42
    use_amp: bool = True


@dataclass(frozen=True)
class DatasetAudit:
    """Compact dataset inventory shown before a training run starts."""

    train_images: int
    validation_images: int
    test_images: int
    train_positive: int
    train_clean: int
    validation_positive: int
    validation_clean: int
    fingerprint: str


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    return stat.S_ISLNK(mode)


def extract_dataset_archive(payload: bytes, destination: str | Path) -> Path:
    """Safely extract a labelled dataset ZIP and return its root directory.

    Path traversal, symlinks, excessive file counts and decompression bombs are
    rejected.  Only images plus small documentation files are accepted.
    """
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if not payload:
        raise ValueError("The uploaded ZIP file is empty.")

    allowed_text = {".json", ".md", ".txt", ".yaml", ".yml"}
    try:
        archive = zipfile.ZipFile(BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise ValueError("The uploaded file is not a valid ZIP archive.") from exc

    with archive:
        members = [member for member in archive.infolist() if not member.is_dir()]
        if len(members) > MAX_ARCHIVE_FILES:
            raise ValueError(
                f"Archive contains {len(members):,} files; the limit is "
                f"{MAX_ARCHIVE_FILES:,}."
            )
        expanded = sum(max(0, member.file_size) for member in members)
        if expanded > MAX_ARCHIVE_BYTES:
            raise ValueError(
                "The expanded archive is larger than the 250 MB safety limit."
            )

        for member in members:
            normalized = member.filename.replace("\\", "/")
            if "__MACOSX" in Path(normalized).parts or Path(normalized).name == ".DS_Store":
                continue
            if normalized.startswith("/") or ".." in Path(normalized).parts:
                raise ValueError("The ZIP contains an unsafe file path.")
            if _is_symlink(member):
                raise ValueError("Symbolic links are not allowed in dataset ZIP files.")
            suffix = Path(normalized).suffix.lower()
            if suffix not in IMAGE_SUFFIXES | allowed_text:
                raise ValueError(f"Unsupported file in dataset ZIP: {normalized}")

            target = (destination / normalized).resolve()
            if destination != target and destination not in target.parents:
                raise ValueError("The ZIP contains a path outside the dataset directory.")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)

    return destination


def _find_split_dirs(root: Path, split: str) -> tuple[Path, Path] | None:
    """Find matching ``images/<split>`` and ``masks/<split>`` directories."""
    split = split.lower()
    for image_dir in root.rglob("*"):
        if not image_dir.is_dir() or image_dir.name.lower() != split:
            continue
        if image_dir.parent.name.lower() != "images":
            continue
        dataset_root = image_dir.parent.parent
        mask_parent = next(
            (
                child for child in dataset_root.iterdir()
                if child.is_dir() and child.name.lower() == "masks"
            ),
            None,
        )
        if mask_parent is None:
            continue
        mask_dir = next(
            (
                child for child in mask_parent.iterdir()
                if child.is_dir() and child.name.lower() == split
            ),
            None,
        )
        if mask_dir is not None:
            return image_dir, mask_dir
    return None


def _relative_stem(path: Path, base: Path) -> str:
    return str(path.relative_to(base).with_suffix("")).replace("\\", "/").lower()


def pair_images_and_masks(image_dir: str | Path, mask_dir: str | Path):
    """Pair images and masks by case-insensitive relative filename stem."""
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir)
    images = {
        _relative_stem(path, image_dir): path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    masks = {
        _relative_stem(path, mask_dir): path
        for path in mask_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    missing_masks = sorted(set(images) - set(masks))
    missing_images = sorted(set(masks) - set(images))
    if missing_masks or missing_images:
        details = []
        if missing_masks:
            details.append(f"{len(missing_masks)} image(s) without a mask")
        if missing_images:
            details.append(f"{len(missing_images)} mask(s) without an image")
        raise ValueError("Dataset pairing failed: " + ", ".join(details) + ".")
    return [(images[key], masks[key]) for key in sorted(images)]


def discover_dataset_pairs(root: str | Path):
    """Discover train/validation/test pairs in an extracted dataset."""
    root = Path(root)
    found = {}
    aliases = {
        "train": ("train", "training"),
        "validation": ("validation", "val", "valid"),
        "test": ("test", "testing"),
    }
    for canonical, names in aliases.items():
        for name in names:
            dirs = _find_split_dirs(root, name)
            if dirs:
                found[canonical] = pair_images_and_masks(*dirs)
                break
    if not found.get("train"):
        raise ValueError(
            "No training split was found. Expected images/train and masks/train."
        )
    if not found.get("validation"):
        raise ValueError(
            "No validation split was found. Expected images/val and masks/val."
        )
    if len(found["train"]) < 4 or len(found["validation"]) < 2:
        raise ValueError("Use at least 4 training and 2 validation image/mask pairs.")
    return found


def _inspect_image_mask_pair(image_path: Path, mask_path: Path) -> bool:
    """Fully decode one uploaded pair, verify alignment and report oil pixels."""
    if image_path.stat().st_size <= 0 or mask_path.stat().st_size <= 0:
        raise ValueError(
            f"Zero-byte image or mask found in pair: {image_path.name}."
        )
    try:
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image)
            image.load()
            image_size = image.size
        with Image.open(mask_path) as mask:
            mask_size = mask.size
            mask_array = np.asarray(mask.convert("L"))
    except (OSError, SyntaxError, ValueError) as exc:
        raise ValueError(
            f"Unreadable image/mask pair {image_path.name}: {exc}"
        ) from exc
    if min(image_size) <= 0 or min(mask_size) <= 0:
        raise ValueError(f"Invalid image dimensions in pair: {image_path.name}.")
    if image_size != mask_size:
        raise ValueError(
            f"Image and mask dimensions differ for {image_path.name}: "
            f"{image_size} versus {mask_size}."
        )
    return bool(np.any(mask_array > 0))


def audit_dataset(pairs) -> DatasetAudit:
    """Decode, align and inventory every uploaded pair before model training."""
    train = pairs["train"]
    validation = pairs["validation"]
    test = pairs.get("test", [])
    positivity = {}
    for split_name, split in (
        ("train", train), ("validation", validation), ("test", test)
    ):
        positivity[split_name] = [
            _inspect_image_mask_pair(image, mask) for image, mask in split
        ]
    train_positive = sum(positivity["train"])
    val_positive = sum(positivity["validation"])
    if train_positive == 0:
        raise ValueError(
            "Every training mask is empty. Add correctly labelled oil examples "
            "before retraining."
        )
    if val_positive == 0:
        raise ValueError(
            "Every validation mask is empty. A positive validation example is "
            "required for IoU, recall and threshold calibration."
        )
    digest = hashlib.sha256()
    for split in (train, validation, test):
        for image, mask in split:
            for path in (image, mask):
                details = path.stat()
                digest.update(path.name.encode("utf-8", errors="replace"))
                digest.update(str(details.st_size).encode("ascii"))
    return DatasetAudit(
        train_images=len(train),
        validation_images=len(validation),
        test_images=len(test),
        train_positive=train_positive,
        train_clean=len(train) - train_positive,
        validation_positive=val_positive,
        validation_clean=len(validation) - val_positive,
        fingerprint=digest.hexdigest()[:16],
    )


class PairedSegmentationDataset(Dataset):
    """Flexible RGB/binary-mask dataset used by the upload workflow."""

    def __init__(self, pairs, target_size: int, augment: bool = False):
        self.pairs = list(pairs)
        self.target_size = int(target_size)
        self.augment = bool(augment)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as image:
            image = to_display_rgb(ImageOps.exif_transpose(image))
            image = image.resize(
                (self.target_size, self.target_size), Image.Resampling.BILINEAR
            )
            image_array = np.asarray(image, dtype=np.float32) / 255.0
        with Image.open(mask_path) as mask:
            mask = mask.convert("L").resize(
                (self.target_size, self.target_size), Image.Resampling.NEAREST
            )
            mask_array = (np.asarray(mask) > 0).astype(np.float32)

        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)

        if self.augment:
            if torch.rand(()) < 0.5:
                image_tensor = torch.flip(image_tensor, (2,))
                mask_tensor = torch.flip(mask_tensor, (2,))
            if torch.rand(()) < 0.5:
                image_tensor = torch.flip(image_tensor, (1,))
                mask_tensor = torch.flip(mask_tensor, (1,))
            rotations = int(torch.randint(0, 4, ()).item())
            if rotations:
                image_tensor = torch.rot90(image_tensor, rotations, (1, 2))
                mask_tensor = torch.rot90(mask_tensor, rotations, (1, 2))
            if torch.rand(()) < 0.35:
                contrast = 0.80 + 0.40 * float(torch.rand(()))
                brightness = -0.08 + 0.16 * float(torch.rand(()))
                image_tensor = image_tensor * contrast + brightness
            if torch.rand(()) < 0.25:
                image_tensor = image_tensor + torch.randn_like(image_tensor) * 0.02
            image_tensor = image_tensor.clamp(0.0, 1.0)
        return image_tensor, mask_tensor


def _loader(dataset, batch_size: int, shuffle: bool, workers: int, seed: int):
    if dataset is None or len(dataset) <= 0:
        raise ValueError("Cannot construct a training loader from an empty dataset.")
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be greater than zero")
    workers = max(0, int(workers))
    kwargs = {
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "generator": torch.Generator().manual_seed(seed),
    }
    if workers:
        kwargs.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(dataset, **kwargs)


def build_uploaded_loaders(
    pairs,
    target_size: int,
    batch_size: int,
    max_train: int | None = None,
    workers: int = 0,
    seed: int = 42,
    audit: DatasetAudit | None = None,
):
    """Build deterministic loaders from an audited uploaded dataset."""
    audit = audit or audit_dataset(pairs)
    if audit.train_images <= 0 or audit.validation_images <= 0:
        raise ValueError("Training and validation datasets must not be empty.")
    if audit.train_positive <= 0 or audit.validation_positive <= 0:
        raise ValueError(
            "Training and validation must each contain labelled oil pixels."
        )
    if max_train is not None and int(max_train) <= 0:
        raise ValueError("max_train must be greater than zero")
    selected_train_pairs = list(pairs["train"])
    if max_train and len(selected_train_pairs) > int(max_train):
        indices = torch.randperm(
            len(selected_train_pairs), generator=torch.Generator().manual_seed(seed)
        )[: int(max_train)].tolist()
        selected_train_pairs = [selected_train_pairs[index] for index in indices]
    if not any(
        _inspect_image_mask_pair(image, mask)
        for image, mask in selected_train_pairs
    ):
        raise ValueError(
            "The selected training subset contains no labelled oil pixels. "
            "Increase the maximum training images or rebalance the split."
        )
    train_dataset = PairedSegmentationDataset(
        selected_train_pairs, target_size=target_size, augment=True
    )
    validation_dataset = PairedSegmentationDataset(
        pairs["validation"], target_size=target_size, augment=False
    )
    test_dataset = (
        PairedSegmentationDataset(pairs["test"], target_size, augment=False)
        if pairs.get("test")
        else None
    )
    return {
        "train": _loader(train_dataset, batch_size, True, workers, seed),
        "validation": _loader(
            validation_dataset, batch_size, False, workers, seed + 1
        ),
        "test": (
            _loader(test_dataset, batch_size, False, workers, seed + 2)
            if test_dataset is not None
            else None
        ),
    }


def robust_segmentation_loss(
    prediction,
    target,
    clean_penalty: float = 0.35,
    boundary_weight: float = 0.10,
    smooth: float = 1.0,
    hard_negative_fraction: float = 0.03,
):
    """Class-aware BCE + focal Tversky + boundary and clean-water penalties.

    The loss gives false negatives more weight than false positives, while the
    clean-image top-k term suppresses isolated high-confidence false alarms.
    """
    if not 0 < hard_negative_fraction <= 1:
        raise ValueError("hard_negative_fraction must be in (0, 1]")
    # Half precision rounds 1 - 1e-6 up to 1, making log(1 - p) infinite.
    prediction = prediction.float().clamp(1e-6, 1.0 - 1e-6)
    target = target.float()
    positive = target.sum()
    negative = target.numel() - positive
    positive_weight = (negative / (positive + 1.0)).clamp(1.0, 8.0)
    bce = -(
        positive_weight * target * torch.log(prediction)
        + (1.0 - target) * torch.log(1.0 - prediction)
    ).mean()

    pred_flat = prediction.flatten(1)
    target_flat = target.flatten(1)
    true_positive = (pred_flat * target_flat).sum(1)
    false_positive = (pred_flat * (1.0 - target_flat)).sum(1)
    false_negative = ((1.0 - pred_flat) * target_flat).sum(1)
    tversky = (true_positive + smooth) / (
        true_positive + 0.30 * false_positive + 0.70 * false_negative + smooth
    )
    focal_tversky = torch.pow((1.0 - tversky).clamp_min(1e-7), 0.75).mean()

    boundary = prediction.new_tensor(0.0)
    if boundary_weight > 0:
        pred_edge = torch.abs(
            prediction - F.avg_pool2d(prediction, 3, stride=1, padding=1)
        )
        target_edge = torch.abs(
            target - F.avg_pool2d(target, 3, stride=1, padding=1)
        )
        boundary = F.l1_loss(pred_edge, target_edge)

    clean_peak = prediction.new_tensor(0.0)
    clean_rows = target_flat.sum(1) == 0
    if clean_penalty > 0 and bool(clean_rows.any()):
        clean_prob = pred_flat[clean_rows]
        top_count = max(1, int(hard_negative_fraction * clean_prob.shape[1]))
        clean_peak = clean_prob.topk(top_count, dim=1).values.square().mean()

    return (
        0.55 * bce
        + 0.45 * focal_tversky
        + float(boundary_weight) * boundary
        + float(clean_penalty) * clean_peak
    )


def _metric_record(tp, fp, fn, tn, clean_total, clean_false_positive):
    eps = 1e-7
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    dice = 2.0 * tp / (2.0 * tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + fp + fn + tn + eps)
    specificity = tn / (tn + fp + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    f2 = 5.0 * precision * recall / (4.0 * precision + recall + eps)
    clean_image_fpr = (
        clean_false_positive / clean_total if clean_total else None
    )
    clean_score = 1.0 - clean_image_fpr if clean_image_fpr is not None else specificity
    selection_score = 0.50 * iou + 0.35 * f2 + 0.15 * clean_score
    return {
        "accuracy": float(accuracy),
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1_score": float(f1),
        "f2_score": float(f2),
        "clean_image_fpr": (
            float(clean_image_fpr) if clean_image_fpr is not None else None
        ),
        "selection_score": float(selection_score),
    }


@torch.inference_mode()
def evaluate_thresholds(model, loader, device, thresholds=THRESHOLD_GRID):
    """Evaluate several thresholds in one validation pass."""
    if loader is None or len(loader) <= 0 or len(loader.dataset) <= 0:
        raise ValueError("Threshold evaluation requires a non-empty dataset.")
    model.eval()
    thresholds = tuple(float(value) for value in thresholds)
    totals = {
        threshold: {"tp": 0.0, "fp": 0.0, "fn": 0.0, "tn": 0.0,
                    "clean_total": 0, "clean_fp": 0}
        for threshold in thresholds
    }
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        probabilities = model(images)
        truth = masks >= 0.5
        clean_rows = truth.flatten(1).sum(1) == 0
        for threshold in thresholds:
            predicted = probabilities >= threshold
            values = totals[threshold]
            values["tp"] += (predicted & truth).sum().item()
            values["fp"] += (predicted & ~truth).sum().item()
            values["fn"] += (~predicted & truth).sum().item()
            values["tn"] += (~predicted & ~truth).sum().item()
            if bool(clean_rows.any()):
                clean_predictions = predicted[clean_rows].flatten(1).any(1)
                values["clean_total"] += int(clean_rows.sum().item())
                values["clean_fp"] += int(clean_predictions.sum().item())

    records = {}
    for threshold, values in totals.items():
        records[threshold] = _metric_record(
            values["tp"], values["fp"], values["fn"], values["tn"],
            values["clean_total"], values["clean_fp"],
        )
        records[threshold]["threshold"] = threshold
    best = max(
        records.values(),
        key=lambda record: (
            record["selection_score"], record["recall"], record["precision"]
        ),
    )
    return best, records


def train_candidate(
    model,
    train_loader,
    validation_loader,
    config: TrainingConfig,
    progress_callback=None,
    batch_progress_callback=None,
    device=None,
):
    """Train and restore the best validation-selected candidate checkpoint."""
    if train_loader is None or len(train_loader) <= 0 or len(train_loader.dataset) <= 0:
        raise ValueError("Candidate training requires a non-empty training dataset.")
    if (validation_loader is None or len(validation_loader) <= 0
            or len(validation_loader.dataset) <= 0):
        raise ValueError("Candidate training requires a non-empty validation dataset.")
    if int(config.epochs) <= 0:
        raise ValueError("epochs must be greater than zero")
    if float(config.learning_rate) <= 0:
        raise ValueError("learning_rate must be greater than zero")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
        torch.set_float32_matmul_precision("high")

    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    steps_per_epoch = max(1, len(train_loader))
    total_steps = config.epochs * steps_per_epoch
    # A OneCycle warm-up ending at step zero has no valid interval. Tiny
    # uploaded datasets can have five or fewer optimizer steps in total.
    if total_steps <= 5:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps
        )
    else:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.learning_rate,
            total_steps=total_steps,
            pct_start=0.20,
            anneal_strategy="cos",
        )
    amp_enabled = bool(config.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history = []
    best_score = -float("inf")
    best_epoch = 0
    best_threshold = 0.50
    best_metrics = None
    best_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    stale_epochs = 0
    started = time.monotonic()
    stop_reason = "completed"

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0
        for batch_index, (images, masks) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            if images.ndim != 4 or masks.ndim != 4 or images.shape[0] != masks.shape[0]:
                raise RuntimeError("Training stopped because a batch has invalid dimensions.")
            if not bool(torch.isfinite(images).all() and torch.isfinite(masks).all()):
                raise RuntimeError("Training stopped because a batch contains non-finite values.")
            if float(masks.min()) < 0.0 or float(masks.max()) > 1.0:
                raise RuntimeError("Training masks must contain values in [0, 1].")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                prediction = model(images)
                loss = robust_segmentation_loss(
                    prediction,
                    masks,
                    clean_penalty=config.clean_penalty,
                    boundary_weight=config.boundary_weight,
                )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Training stopped because the loss became non-finite.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.detach().cpu())
            batches += 1
            if batch_progress_callback is not None:
                batch_progress_callback(
                    epoch, config.epochs, batch_index, steps_per_epoch,
                    running_loss / batches,
                )
            if config.max_minutes and (time.monotonic() - started) / 60.0 >= config.max_minutes:
                stop_reason = "time_limit"
                break

        if batches == 0:
            raise RuntimeError("Training loader produced no batches.")

        metrics, _ = evaluate_thresholds(model, validation_loader, device)
        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, batches),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            **metrics,
        }
        history.append(record)

        if metrics["selection_score"] > best_score + 1e-4:
            best_score = metrics["selection_score"]
            best_epoch = epoch
            best_threshold = metrics["threshold"]
            best_metrics = dict(metrics)
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1

        if progress_callback is not None:
            progress_callback(record, epoch, config.epochs)

        elapsed_minutes = (time.monotonic() - started) / 60.0
        if config.max_minutes and elapsed_minutes >= config.max_minutes:
            stop_reason = "time_limit"
            break
        if config.patience and stale_epochs >= config.patience:
            stop_reason = "early_stopping"
            break

    model.load_state_dict(best_state)
    model = model.to("cpu").eval()
    duration = time.monotonic() - started
    return {
        "model": model,
        "model_name": config.model_name,
        "best_epoch": best_epoch,
        "best_threshold": float(best_threshold),
        # Inference must use the operating point selected on validation data.
        "confirmation_threshold": float(best_threshold),
        "best_metrics": best_metrics or {},
        "history": history,
        "epochs_completed": len(history),
        "duration_seconds": float(duration),
        "stop_reason": stop_reason,
        "device": str(device),
        "amp": amp_enabled,
        "config": asdict(config),
    }


def checkpoint_bytes(model) -> bytes:
    """Serialize a model state dict in the format used by saved_models/*.pth."""
    buffer = BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getvalue()


def write_candidate_checkpoint(payload: bytes, directory: str | Path, model_name: str):
    """Atomically write a session candidate and return path plus SHA-256."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    safe_name = model_name.replace("+", "plus").replace(" ", "_") + ".pth"
    final_path = directory / safe_name
    temporary = directory / f".{safe_name}.{os.getpid()}.tmp"
    digest = hashlib.sha256(payload).hexdigest()
    try:
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, final_path)
        directory_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)
    if hashlib.sha256(final_path.read_bytes()).hexdigest() != digest:
        raise IOError("Checkpoint verification failed after atomic save.")
    return final_path, digest


def load_verified_checkpoint(path, model_factory, expected_sha256=None, *, model_from_state=None):
    """Strictly reload a checkpoint and smoke-test its inference output."""
    path = Path(path)
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise IOError("Saved checkpoint SHA-256 does not match the serialized model.")
    state = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError("Checkpoint does not contain a model state dictionary.")
    if any(not bool(torch.isfinite(value).all()) for value in state.values() if torch.is_tensor(value)):
        raise ValueError("Checkpoint contains non-finite model parameters.")
    model = (model_from_state(state) if model_from_state else model_factory()).cpu().eval()
    model.load_state_dict(state, strict=True)
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 64, 64))
    if output.shape != (1, 1, 64, 64) or not bool(torch.isfinite(output).all()):
        raise ValueError("Reloaded checkpoint failed the inference smoke test.")
    return model, digest


def candidate_quality_gate(validation_metrics, test_metrics=None):
    """Fail closed unless a candidate has useful overlap and oil recall."""
    checks = {
        "validation_iou": float(validation_metrics.get("iou", 0.0)) >= 0.20,
        "validation_recall": float(validation_metrics.get("recall", 0.0)) >= 0.50,
    }
    if test_metrics is not None:
        checks.update({
            "test_iou": float(test_metrics.get("iou", 0.0)) >= 0.20,
            "test_recall": float(test_metrics.get("recall", 0.0)) >= 0.50,
        })
    return {"passed": all(checks.values()), "checks": checks}
