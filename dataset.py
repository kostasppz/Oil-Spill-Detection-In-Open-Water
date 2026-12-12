import os
import glob
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset, random_split
from PIL import Image, ImageDraw

from image_input import to_display_rgb

try:
    import kagglehub
    HAS_KAGGLEHUB = True
except ImportError:
    HAS_KAGGLEHUB = False


DEEP_SAR_DATASET = (
    "bitsandlayers/sar-oil-spill-segmentation-dataset-sos/versions/1"
)
DEEP_SAR_SENSORS = ("palsar", "sentinel")
AERIAL_DATASET = "sanikakulk/oil-spill/versions/1"
UAV_DATASET = "youssefahmedd03/oil-spill/versions/1"
CLEAN_WATER_DATASET = "puneet6060/intel-image-classification/versions/2"

# These immutable Kaggle versions were inventoried against their public file
# manifests. Exact counts make a partial or stale cache fail before training.
DEEP_SAR_EXPECTED_COUNTS = {
    ("train", "palsar"): 3_101,
    ("train", "sentinel"): 3_354,
    ("test", "palsar"): 776,
    ("test", "sentinel"): 839,
}
AERIAL_EXPECTED_COUNTS = {"train": 1_002, "test": 110}
UAV_EXPECTED_COUNTS = {"train": 9_374, "valid": 181, "test": 56}
CLEAN_WATER_EXPECTED_COUNTS = {"train": 2_274, "test": 510}
UAV_DEVELOPMENT_CASES = {
    "__opt__aboutcom__coeus__resources__content_migration__mnn__images__2019__08__"
    "oilspillinoceanboatnearby_socialpromo-26552406ce3f4cd78d8b8f8a051a1bff_jpg"
}

# Roboflow's crop augmentation can leave a polygon vertex just outside the
# normalized image canvas. Version 1 of the pinned UAV corpus contains values
# from about -0.33 to 1.35. Those polygons are clipped geometrically to the
# visible image; values outside this wider envelope are treated as corruption.
YOLO_CROP_MARGIN = 0.5
POLYGON_AREA_EPSILON = 1e-12


class DatasetValidationError(RuntimeError):
    """Raised when downloaded training data fails a preflight invariant."""


def _examples(values, limit=3):
    sample = sorted(values)[:limit]
    return ", ".join(sample) + (" …" if len(values) > limit else "")


def _index_files(directory, suffixes, source, role):
    """Return a case-insensitive stem index for one flat dataset directory."""
    root = Path(directory)
    if not root.is_dir():
        raise DatasetValidationError(
            f"{source}: required {role} directory was not found: {root}"
        )
    suffixes = {suffix.lower() for suffix in suffixes}
    files = sorted(
        path for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in suffixes
    )
    if not files:
        raise DatasetValidationError(
            f"{source}: {role} directory contains no supported files: {root}"
        )

    indexed = {}
    duplicates = []
    for path in files:
        key = path.stem.casefold()
        if key in indexed:
            duplicates.append(path.name)
        else:
            indexed[key] = path
    if duplicates:
        raise DatasetValidationError(
            f"{source}: duplicate {role} filename stems: {_examples(duplicates)}"
        )
    return indexed


def _paired_manifest(
    image_dir,
    label_dir,
    *,
    image_suffixes,
    label_suffixes,
    source,
    expected_count=None,
):
    """Build an exact one-to-one image/label manifest and reject omissions."""
    images = _index_files(image_dir, image_suffixes, source, "image")
    labels = _index_files(label_dir, label_suffixes, source, "label")
    missing = set(images) - set(labels)
    orphaned = set(labels) - set(images)
    if missing or orphaned:
        details = []
        if missing:
            details.append(
                f"{len(missing)} image(s) without labels ({_examples(missing)})"
            )
        if orphaned:
            details.append(
                f"{len(orphaned)} label(s) without images ({_examples(orphaned)})"
            )
        raise DatasetValidationError(f"{source}: " + "; ".join(details))

    if expected_count is not None and len(images) != int(expected_count):
        raise DatasetValidationError(
            f"{source}: expected {int(expected_count):,} image/label pairs from "
            f"the pinned dataset version, but found {len(images):,}. Clear the "
            "KaggleHub cache and retry."
        )
    return tuple((str(images[key]), str(labels[key])) for key in sorted(images))


def _sample_indices(length, maximum=12):
    """Deterministic, evenly distributed indices for inexpensive decode checks."""
    if length <= maximum:
        return set(range(length))
    return {
        int(round(index * (length - 1) / (maximum - 1)))
        for index in range(maximum)
    }


def _oil_mask(mask, *, sentinel_palette=False):
    """Decode benchmark labels before computing inventories or resizing."""
    if sentinel_palette:
        # MKLab's Sentinel-1 benchmark encodes oil in cyan. Red look-alikes,
        # brown ships and green land are hard negatives (m4d.iti.gr).
        rgb = np.asarray(mask.convert("RGB"))
        oil = (rgb[..., 0] == 0) & (rgb[..., 1] == 255) & (rgb[..., 2] == 255)
        return Image.fromarray(oil)
    gray = mask.convert("L")
    # SOS contains anti-aliased grayscale boundaries. Legacy binary masks
    # may use either 0/1 or 0/255.
    cutoff = 1 if gray.getextrema()[1] <= 1 else 128
    return gray.point(lambda intensity: 255 if intensity >= cutoff else 0)


@lru_cache(maxsize=64)
def _raster_manifest(
    image_dir,
    label_dir,
    image_suffixes,
    label_suffixes,
    source,
    expected_count=None,
    sentinel_palette=False,
):
    """Validate raster pairs and return their positive/clean-mask inventory."""
    pairs = _paired_manifest(
        image_dir,
        label_dir,
        image_suffixes=image_suffixes,
        label_suffixes=label_suffixes,
        source=source,
        expected_count=expected_count,
    )
    verify_images = _sample_indices(len(pairs))
    positive = 0
    clean = 0
    mask_flags = []
    for index, (image_path, mask_path) in enumerate(pairs):
        if os.path.getsize(image_path) <= 0 or os.path.getsize(mask_path) <= 0:
            raise DatasetValidationError(
                f"{source}: zero-byte image or mask in pair {Path(image_path).name}."
            )
        try:
            with Image.open(image_path) as image:
                image_size = image.size
                if min(image_size) <= 0:
                    raise ValueError("image has invalid dimensions")
                if index in verify_images:
                    image.verify()
            with Image.open(mask_path) as mask:
                mask_size = mask.size
                extrema = _oil_mask(mask, sentinel_palette=sentinel_palette).getextrema()
        except (OSError, SyntaxError, ValueError) as exc:
            raise DatasetValidationError(
                f"{source}: unreadable image/mask pair {Path(image_path).name}: {exc}"
            ) from exc
        if image_size != mask_size:
            raise DatasetValidationError(
                f"{source}: image and mask dimensions differ for "
                f"{Path(image_path).name} ({image_size} versus {mask_size})."
            )
        has_oil = bool(extrema and extrema[1] > 0)
        mask_flags.append(has_oil)
        positive += int(has_oil)
        clean += int(not has_oil)

    if positive == 0:
        raise DatasetValidationError(
            f"{source}: all {len(pairs):,} segmentation masks are empty."
        )
    return pairs, positive, clean, tuple(mask_flags)


def _clip_polygon_to_unit_square(polygon):
    """Clip a polygon to ``[0, 1] x [0, 1]`` with Sutherland-Hodgman."""

    def clip_edge(points, inside, intersection):
        if not points:
            return []
        output = []
        start = points[-1]
        start_inside = inside(start)
        for end in points:
            end_inside = inside(end)
            if end_inside:
                if not start_inside:
                    output.append(intersection(start, end))
                output.append(end)
            elif start_inside:
                output.append(intersection(start, end))
            start = end
            start_inside = end_inside
        return output

    def at_x(start, end, boundary):
        scale = (boundary - start[0]) / (end[0] - start[0])
        return boundary, start[1] + scale * (end[1] - start[1])

    def at_y(start, end, boundary):
        scale = (boundary - start[1]) / (end[1] - start[1])
        return start[0] + scale * (end[0] - start[0]), boundary

    clipped = list(polygon)
    clipped = clip_edge(
        clipped, lambda point: point[0] >= 0.0,
        lambda start, end: at_x(start, end, 0.0),
    )
    clipped = clip_edge(
        clipped, lambda point: point[0] <= 1.0,
        lambda start, end: at_x(start, end, 1.0),
    )
    clipped = clip_edge(
        clipped, lambda point: point[1] >= 0.0,
        lambda start, end: at_y(start, end, 0.0),
    )
    clipped = clip_edge(
        clipped, lambda point: point[1] <= 1.0,
        lambda start, end: at_y(start, end, 1.0),
    )

    # Floating-point intersections can land a few ulps beyond a boundary.
    bounded = []
    for x, y in clipped:
        point = (min(1.0, max(0.0, x)), min(1.0, max(0.0, y)))
        if not bounded or any(
            abs(current - previous) > POLYGON_AREA_EPSILON
            for current, previous in zip(point, bounded[-1])
        ):
            bounded.append(point)
    if len(bounded) > 1 and all(
        abs(first - last) <= POLYGON_AREA_EPSILON
        for first, last in zip(bounded[0], bounded[-1])
    ):
        bounded.pop()
    return tuple(bounded)


def _polygon_area(polygon):
    if len(polygon) < 3:
        return 0.0
    return abs(
        sum(
            x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2) in zip(
                polygon, polygon[1:] + polygon[:1]
            )
        )
    ) / 2.0


@lru_cache(maxsize=32_768)
def _read_yolo_annotation(label_path, allowed_classes=(0,)):
    """Parse, validate and boundary-clip one YOLO segmentation label."""
    path = Path(label_path)
    if not path.is_file():
        raise DatasetValidationError(f"UAV oil-spill: missing label file: {path}")

    polygons = []
    clipped_polygons = 0
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise DatasetValidationError(
            f"UAV oil-spill: unreadable label {path.name}: {exc}"
        ) from exc
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 7 or (len(parts) - 1) % 2:
            raise DatasetValidationError(
                f"UAV oil-spill: malformed polygon in {path.name}, line "
                f"{line_number}. Expected class plus at least three x/y pairs."
            )
        try:
            class_value = float(parts[0])
            coordinates = tuple(float(value) for value in parts[1:])
        except ValueError as exc:
            raise DatasetValidationError(
                f"UAV oil-spill: non-numeric label value in {path.name}, "
                f"line {line_number}."
            ) from exc
        if not class_value.is_integer() or int(class_value) not in allowed_classes:
            raise DatasetValidationError(
                f"UAV oil-spill: unsupported class {parts[0]!r} in {path.name}, "
                f"line {line_number}; the pinned corpus defines only class 0 (oilspill)."
            )
        if any(not math.isfinite(value) for value in coordinates):
            raise DatasetValidationError(
                f"UAV oil-spill: coordinates must be finite values "
                f"in {path.name}, line {line_number}."
            )
        lower_bound = -YOLO_CROP_MARGIN
        upper_bound = 1.0 + YOLO_CROP_MARGIN
        if any(value < lower_bound or value > upper_bound
               for value in coordinates):
            raise DatasetValidationError(
                f"UAV oil-spill: coordinates exceed the repairable crop bounds "
                f"[{lower_bound:g}, {upper_bound:g}] in {path.name}, line "
                f"{line_number}."
            )

        polygon = tuple(zip(coordinates[0::2], coordinates[1::2]))
        needs_clipping = any(
            x < 0.0 or x > 1.0 or y < 0.0 or y > 1.0
            for x, y in polygon
        )
        clipped = _clip_polygon_to_unit_square(polygon)
        if len(clipped) < 3 or _polygon_area(clipped) <= POLYGON_AREA_EPSILON:
            raise DatasetValidationError(
                f"UAV oil-spill: polygon has no visible area after boundary "
                f"clipping in {path.name}, line {line_number}."
            )
        polygons.append(clipped)
        clipped_polygons += int(needs_clipping)
    return tuple(polygons), clipped_polygons


def _read_yolo_polygons(label_path, allowed_classes=(0,)):
    """Return validated, canvas-clipped polygons for one UAV label file."""
    return _read_yolo_annotation(label_path, allowed_classes)[0]


@lru_cache(maxsize=16)
def _yolo_manifest(image_dir, label_dir, source, expected_count=None):
    """Validate every UAV label and a distributed sample of source images."""
    pairs = _paired_manifest(
        image_dir,
        label_dir,
        image_suffixes=(".jpg", ".jpeg", ".png"),
        label_suffixes=(".txt",),
        source=source,
        expected_count=expected_count,
    )
    verify_images = _sample_indices(len(pairs))
    positive = 0
    polygons = 0
    clipped_polygons = 0
    mask_flags = []
    for index, (image_path, label_path) in enumerate(pairs):
        if os.path.getsize(image_path) <= 0:
            raise DatasetValidationError(
                f"{source}: zero-byte image: {Path(image_path).name}."
            )
        if index in verify_images:
            try:
                with Image.open(image_path) as image:
                    if min(image.size) <= 0:
                        raise ValueError("image has invalid dimensions")
                    image.verify()
            except (OSError, SyntaxError, ValueError) as exc:
                raise DatasetValidationError(
                    f"{source}: unreadable image {Path(image_path).name}: {exc}"
                ) from exc
        parsed, clipped_count = _read_yolo_annotation(label_path)
        mask_flags.append(bool(parsed))
        positive += int(bool(parsed))
        polygons += len(parsed)
        clipped_polygons += clipped_count
    if positive == 0:
        raise DatasetValidationError(
            f"{source}: every YOLO label is empty; no oil polygons were found."
        )
    return (
        pairs,
        positive,
        len(pairs) - positive,
        polygons,
        clipped_polygons,
        tuple(mask_flags),
    )


@lru_cache(maxsize=16)
def _clean_image_manifest(image_dir, source, expected_count=None):
    """Validate a clean-water image directory before constructing zero masks."""
    indexed = _index_files(
        image_dir, (".jpg", ".jpeg", ".png"), source, "clean-water image"
    )
    paths = tuple(str(indexed[key]) for key in sorted(indexed))
    if expected_count is not None and len(paths) != int(expected_count):
        raise DatasetValidationError(
            f"{source}: expected {int(expected_count):,} images from the pinned "
            f"dataset version, but found {len(paths):,}. Clear the KaggleHub "
            "cache and retry."
        )
    for index in _sample_indices(len(paths)):
        path = paths[index]
        if os.path.getsize(path) <= 0:
            raise DatasetValidationError(
                f"{source}: zero-byte clean-water image: {Path(path).name}."
            )
        try:
            with Image.open(path) as image:
                if min(image.size) <= 0:
                    raise ValueError("image has invalid dimensions")
                image.verify()
        except (OSError, SyntaxError, ValueError) as exc:
            raise DatasetValidationError(
                f"{source}: unreadable clean-water image {Path(path).name}: {exc}"
            ) from exc
    return paths


def _has_legacy_deep_sar_layout(data_dir):
    """Return whether an already-downloaded legacy SOS corpus is usable."""
    required = (
        os.path.join(data_dir, "images", "train"),
        os.path.join(data_dir, "masks", "train"),
        os.path.join(data_dir, "images", "val"),
        os.path.join(data_dir, "masks", "val"),
    )
    return all(
        os.path.isdir(path) and glob.glob(os.path.join(path, "*.png"))
        for path in required
    )


def _resolve_deep_sar_root(download_path):
    """Validate and return the versioned Kaggle SOS dataset root."""
    candidates = (
        os.path.join(download_path, "dataset"),
        download_path,
    )
    for root in candidates:
        required = []
        for split in ("train", "test"):
            for sensor in DEEP_SAR_SENSORS:
                required.extend(
                    (
                        os.path.join(root, split, sensor, "image"),
                        os.path.join(root, split, sensor, "label"),
                    )
                )
        if all(
            os.path.isdir(path) and glob.glob(os.path.join(path, "*.png"))
            for path in required
        ):
            return root
    raise RuntimeError(
        "The Deep-SAR SOS download completed, but its expected version-1 "
        "train/test image and label directories were not found."
    )


def _local_source(name):
    """Resolve an optional offline mirror with the same versioned layouts."""
    root = os.getenv("SPILLSCAN_DATA_ROOT")
    if not root:
        return None
    source = Path(root) / name
    if not source.is_dir():
        raise DatasetValidationError(f"Dataset directory is missing: {source}")
    return str(source)


def download_dataset(data_dir="data"):
    """Return a stable local root for the Deep-SAR SOS corpus.

    Existing local copies using the historical ``images``/``masks`` layout
    remain supported. New installations use the immutable public Kaggle
    version instead of the former Google Drive file, whose permissions and
    quota could change independently of the application.
    """
    local = _local_source("sar")
    if local:
        return _resolve_deep_sar_root(local)
    if _has_legacy_deep_sar_layout(data_dir):
        return os.path.abspath(data_dir)
    if not HAS_KAGGLEHUB:
        raise ImportError(
            "kagglehub is required to download the Deep-SAR SOS dataset. "
            "Install the training requirements and try again."
        )
    try:
        path = kagglehub.dataset_download(DEEP_SAR_DATASET)
    except Exception as exc:
        raise RuntimeError(
            "The public Deep-SAR SOS dataset could not be downloaded from "
            "Kaggle. Check network access and available temporary storage, "
            "then retry the run."
        ) from exc
    return _resolve_deep_sar_root(path)


def download_kaggle_dataset():
    local = _local_source("aerial")
    if local:
        return os.path.join(local, "oil-spill")
    if not HAS_KAGGLEHUB:
        raise ImportError("kagglehub is not installed. Run: pip install kagglehub")
    try:
        path = kagglehub.dataset_download(AERIAL_DATASET)
    except Exception as exc:
        raise RuntimeError(
            "The pinned MKLab Sentinel-1 oil-spill dataset could not be downloaded from "
            "Kaggle. Check network access and temporary storage, then retry."
        ) from exc
    root = os.path.join(path, "oil-spill")
    if not os.path.exists(root):
        root = path
    return root


class KaggleOilSpillDataset(Dataset):
    """Kaggle sanikakulk/oil-spill dataset.

    The mirror of the MKLab Sentinel-1 benchmark uses RGB annotations.
    Only cyan denotes oil in the publisher's five-class legend.
    """

    def __init__(
        self,
        image_dir,
        label_dir,
        target_size=64,
        *,
        source_name="MKLab Sentinel-1",
        expected_count=None,
    ):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.target_size = target_size
        pairs, positive, clean, mask_flags = _raster_manifest(
            os.path.abspath(image_dir),
            os.path.abspath(label_dir),
            (".jpg", ".jpeg"),
            (".png",),
            source_name,
            expected_count,
            sentinel_palette=True,
        )
        self.pairs = pairs
        self.image_paths = [image_path for image_path, _ in pairs]
        self.mask_flags = mask_flags
        self.audit = {
            "pairs": len(pairs),
            "positive_masks": positive,
            "clean_masks": clean,
        }

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path, label_path = self.pairs[idx]
        with Image.open(image_path) as source_image:
            image = to_display_rgb(source_image).resize(
                (self.target_size, self.target_size), Image.Resampling.BILINEAR
            )
        with Image.open(label_path) as source_mask:
            mask = _oil_mask(source_mask, sentinel_palette=True).resize(
                (self.target_size, self.target_size), Image.Resampling.NEAREST
            )

        image_array = np.array(image, dtype=np.float32) / 255.0
        mask_array = (np.array(mask, dtype=np.float32) > 0).astype(np.float32)

        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)
        return image_tensor, mask_tensor


def download_uav_dataset():
    local = _local_source("uav")
    if local:
        return local
    if not HAS_KAGGLEHUB:
        raise ImportError("kagglehub is not installed. Run: pip install kagglehub")
    try:
        return kagglehub.dataset_download(UAV_DATASET)
    except Exception as exc:
        raise RuntimeError(
            "The pinned UAV oil-spill dataset could not be downloaded from "
            "Kaggle. Check network access and temporary storage, then retry."
        ) from exc


class UAVOilSpillDataset(Dataset):
    """Roboflow UAV oil-spill dataset (youssefahmedd03/oil-spill).

    Labels are YOLO segmentation .txt files: each line is
    `class x1 y1 x2 y2 ...` with normalized polygon coordinates.
    The pinned corpus defines class 0 as ``oilspill``; every polygon is parsed
    strictly and rasterized into a binary mask. Crop-augmented polygons that
    cross the image canvas are geometrically clipped to the visible boundary;
    non-finite, extreme or non-visible polygons are rejected.
    """

    def __init__(
        self,
        image_dir,
        label_dir,
        target_size=64,
        *,
        source_name="UAV oil-spill",
        expected_count=None,
    ):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.target_size = target_size
        (
            pairs,
            positive,
            clean,
            polygon_count,
            clipped_polygon_count,
            mask_flags,
        ) = _yolo_manifest(
            os.path.abspath(image_dir),
            os.path.abspath(label_dir),
            source_name,
            expected_count,
        )
        self.pairs = pairs
        self.image_paths = [image_path for image_path, _ in pairs]
        self.mask_flags = mask_flags
        self.audit = {
            "pairs": len(pairs),
            "positive_masks": positive,
            "clean_masks": clean,
            "polygons": polygon_count,
            "boundary_clipped_polygons": clipped_polygon_count,
        }

    def __len__(self):
        return len(self.image_paths)

    def _polygons_to_mask(self, label_path, size):
        mask = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(mask)
        for polygon in _read_yolo_polygons(label_path):
            points = [(x * size, y * size) for x, y in polygon]
            draw.polygon(points, fill=255)
        return mask

    def __getitem__(self, idx):
        image_path, label_path = self.pairs[idx]
        with Image.open(image_path) as source_image:
            image = to_display_rgb(source_image).resize(
                (self.target_size, self.target_size), Image.Resampling.BILINEAR
            )
        mask = self._polygons_to_mask(label_path, self.target_size)

        image_array = np.array(image, dtype=np.float32) / 255.0
        mask_array = (np.array(mask, dtype=np.float32) > 0).astype(np.float32)

        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)
        return image_tensor, mask_tensor


class OilSpillDataset(Dataset):
    def __init__(
        self,
        image_dir,
        mask_dir,
        transform=None,
        target_size=64,
        *,
        source_name="Deep-SAR oil-spill",
        expected_count=None,
    ):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.target_size = target_size
        pairs, positive, clean, mask_flags = _raster_manifest(
            os.path.abspath(image_dir),
            os.path.abspath(mask_dir),
            (".png",),
            (".png",),
            source_name,
            expected_count,
        )
        self.pairs = pairs
        self.image_paths = [image_path for image_path, _ in pairs]
        self.mask_flags = mask_flags
        self.audit = {
            "pairs": len(pairs),
            "positive_masks": positive,
            "clean_masks": clean,
        }
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path, mask_path = self.pairs[idx]
        with Image.open(image_path) as source_image:
            image = to_display_rgb(source_image).resize(
                (self.target_size, self.target_size), Image.Resampling.BILINEAR
            )
        with Image.open(mask_path) as source_mask:
            mask = _oil_mask(source_mask).resize(
                (self.target_size, self.target_size), Image.Resampling.NEAREST
            )
        
        image_array = np.array(image, dtype=np.float32) / 255.0
        mask_array = np.array(mask, dtype=np.float32)
        mask_array = (mask_array > 0).astype(np.float32)
        
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)
        
        if self.transform:
            image_tensor = self.transform(image_tensor)
        
        return image_tensor, mask_tensor


def _deep_sar_datasets(data_dir="data", target_size=64):
    """Build the official SOS train and holdout datasets.

    The versioned Kaggle mirror preserves the two original sensor domains.
    They are combined lazily, so files are not copied into a second directory.
    """
    root = download_dataset(data_dir)
    legacy_images = os.path.join(root, "images")
    if os.path.isdir(legacy_images):
        train = OilSpillDataset(
            os.path.join(root, "images", "train"),
            os.path.join(root, "masks", "train"),
            target_size=target_size,
            source_name="Legacy Deep-SAR train",
        )
        holdout = OilSpillDataset(
            os.path.join(root, "images", "val"),
            os.path.join(root, "masks", "val"),
            target_size=target_size,
            source_name="Legacy Deep-SAR validation",
        )
        source_counts = {
            "legacy_train": len(train),
            "legacy_holdout": len(holdout),
        }
    else:
        train_sources = [
            OilSpillDataset(
                os.path.join(root, "train", sensor, "image"),
                os.path.join(root, "train", sensor, "label"),
                target_size=target_size,
                source_name=f"Deep-SAR train/{sensor}",
                expected_count=DEEP_SAR_EXPECTED_COUNTS[("train", sensor)],
            )
            for sensor in DEEP_SAR_SENSORS
        ]
        holdout_sources = [
            OilSpillDataset(
                os.path.join(root, "test", sensor, "image"),
                os.path.join(root, "test", sensor, "label"),
                target_size=target_size,
                source_name=f"Deep-SAR test/{sensor}",
                expected_count=DEEP_SAR_EXPECTED_COUNTS[("test", sensor)],
            )
            for sensor in DEEP_SAR_SENSORS
        ]
        train = ConcatDataset(train_sources)
        holdout = ConcatDataset(holdout_sources)
        source_counts = {
            **{
                f"{sensor}_train": len(dataset)
                for sensor, dataset in zip(DEEP_SAR_SENSORS, train_sources)
            },
            **{
                f"{sensor}_holdout": len(dataset)
                for sensor, dataset in zip(DEEP_SAR_SENSORS, holdout_sources)
            },
        }
    if not len(train) or len(holdout) < 2:
        raise RuntimeError(
            "The Deep-SAR SOS dataset has no usable training or holdout pairs."
        )
    return train, holdout, source_counts


def get_data_loaders(data_dir="data", batch_size=16, target_size=64, max_train=2000, max_val=500):
    train_full_dataset, val_full_dataset, source_counts = _deep_sar_datasets(
        data_dir=data_dir, target_size=target_size
    )
    
    if max_train and len(train_full_dataset) > max_train:
        train_dataset, _ = random_split(
            train_full_dataset,
            [max_train, len(train_full_dataset) - max_train],
            generator=torch.Generator().manual_seed(42)
        )
    else:
        train_dataset = train_full_dataset
    
    val_total = len(val_full_dataset)
    if max_val and val_total > max_val:
        test_size = min(200, val_total - max_val)
        val_size = max_val
        remainder = val_total - val_size - test_size
        val_dataset, test_dataset, _ = random_split(
            val_full_dataset,
            [val_size, test_size, remainder],
            generator=torch.Generator().manual_seed(42)
        )
    else:
        test_size = int(val_total * 0.1)
        val_size = val_total - test_size
        val_dataset, test_dataset = random_split(
            val_full_dataset,
            [val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )

    selected_audit = {
        "train": _require_mask_inventory(
            train_dataset, "Deep-SAR training", require_positive=True
        ),
        "validation": _require_mask_inventory(
            val_dataset, "Deep-SAR validation", require_positive=True
        ),
        "test": _require_mask_inventory(
            test_dataset, "Deep-SAR test", require_positive=True
        ),
    }
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, {
        'train': len(train_dataset),
        'val': len(val_dataset),
        'test': len(test_dataset),
        'source': DEEP_SAR_DATASET,
        'source_counts': source_counts,
        'preflight': {'status': 'passed', 'selected': selected_audit},
    }


class _AugmentWrapper(Dataset):
    """Sensor-aware augmentation applied to the training split only.

    Geometric operations are synchronized between image and mask. Mild
    intensity, grayscale and noise perturbations are applied only to the image
    to reduce sensitivity to illumination, sea state and sensor modality.
    """

    def __init__(self, base, photometric=True):
        self.base = base
        self.photometric = photometric

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, mask = self.base[idx]
        if torch.rand(1).item() < 0.5:
            img = torch.flip(img, dims=[2]); mask = torch.flip(mask, dims=[2])
        if torch.rand(1).item() < 0.5:
            img = torch.flip(img, dims=[1]); mask = torch.flip(mask, dims=[1])
        k = int(torch.randint(0, 4, (1,)).item())
        if k:
            img = torch.rot90(img, k, dims=[1, 2]); mask = torch.rot90(mask, k, dims=[1, 2])

        if self.photometric:
            if torch.rand(1).item() < 0.35:
                contrast = 0.80 + 0.40 * torch.rand(1).item()
                brightness = -0.08 + 0.16 * torch.rand(1).item()
                img = img * contrast + brightness
            if torch.rand(1).item() < 0.20:
                gray = img.mean(dim=0, keepdim=True)
                blend = 0.55 + 0.45 * torch.rand(1).item()
                img = blend * gray.expand_as(img) + (1.0 - blend) * img
            if torch.rand(1).item() < 0.25:
                noise_std = 0.005 + 0.025 * torch.rand(1).item()
                img = img + torch.randn_like(img) * noise_std
            img = img.clamp_(0.0, 1.0)
        return img, mask


def _dataset_mask_flags(dataset):
    """Resolve preflight mask-presence flags through dataset wrappers."""
    if hasattr(dataset, "mask_flags"):
        return tuple(bool(value) for value in dataset.mask_flags)
    if isinstance(dataset, _AugmentWrapper):
        return _dataset_mask_flags(dataset.base)
    if isinstance(dataset, Subset):
        base = _dataset_mask_flags(dataset.dataset)
        if base is None:
            return None
        return tuple(base[int(index)] for index in dataset.indices)
    if isinstance(dataset, ConcatDataset):
        combined = []
        for child in dataset.datasets:
            flags = _dataset_mask_flags(child)
            if flags is None:
                return None
            combined.extend(flags)
        return tuple(combined)
    return None


def _require_mask_inventory(
    dataset, split_name, *, require_positive=False, require_clean=False
):
    """Fail when a selected split cannot support its intended evaluation role."""
    flags = _dataset_mask_flags(dataset)
    if flags is None:
        raise DatasetValidationError(
            f"{split_name}: mask inventory is unavailable for preflight validation."
        )
    if not flags:
        raise DatasetValidationError(f"{split_name}: selected dataset is empty.")
    positive = sum(flags)
    clean = len(flags) - positive
    if require_positive and positive == 0:
        raise DatasetValidationError(
            f"{split_name}: selected samples contain no positive oil masks."
        )
    if require_clean and clean == 0:
        raise DatasetValidationError(
            f"{split_name}: selected samples contain no clean-water masks."
        )
    return {"samples": len(flags), "positive_masks": positive, "clean_masks": clean}


def _source_balanced_subset(datasets, total, seed, source_names=None):
    """Sample an approximately equal number of items from each source.

    A plain random subset of a concatenated corpus lets the largest dataset
    dominate. Equal source quotas preserve Deep-SAR, MKLab and UAV representation,
    while unused quota is redistributed when a source is too small.
    """
    if not datasets:
        raise DatasetValidationError("No dataset sources were supplied.")
    available = [len(dataset) for dataset in datasets]
    names = list(
        source_names
        or [f"source {index + 1}" for index in range(len(datasets))]
    )
    if len(names) != len(datasets):
        raise ValueError("source_names must contain one name for each dataset")
    empty = [name for name, size in zip(names, available) if size <= 0]
    if empty:
        raise DatasetValidationError(
            "Required dataset source(s) are empty: " + ", ".join(empty) + "."
        )
    requested = (
        sum(available) if total is None or int(total) <= 0
        else min(int(total), sum(available))
    )
    if requested < len(datasets):
        raise DatasetValidationError(
            f"A source-balanced subset needs at least {len(datasets)} samples; "
            f"only {requested} were requested."
        )
    counts = [0] * len(datasets)
    remaining = requested

    while remaining:
        active = [i for i, size in enumerate(available) if counts[i] < size]
        if not active:
            break
        share = max(1, remaining // len(active))
        progressed = False
        for i in active:
            take = min(share, available[i] - counts[i], remaining)
            counts[i] += take
            remaining -= take
            progressed = progressed or take > 0
            if remaining == 0:
                break
        if not progressed:
            break

    subsets = [
        _subset(dataset, count, seed + i * 997)
        for i, (dataset, count) in enumerate(zip(datasets, counts))
        if count > 0
    ]
    if not subsets or any(count <= 0 for count in counts):
        raise DatasetValidationError(
            "Source-balanced sampling failed to retain every required source."
        )
    return ConcatDataset(subsets), counts


def _make_loader(dataset, batch_size, shuffle, num_workers=0):
    """Construct a portable DataLoader with optional parallel prefetching."""
    if len(dataset) <= 0:
        raise DatasetValidationError(
            "Cannot construct a DataLoader from an empty dataset."
        )
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be greater than zero")
    workers = max(0, int(num_workers))
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if workers:
        kwargs.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(**kwargs)


def get_combined_data_loaders(data_dir="data", batch_size=16, target_size=64,
                              max_train=2000, max_val=500, num_workers=0,
                              seed=42):
    """Build source-balanced loaders from the Deep-SAR, MKLab and UAV datasets."""
    deep_sar_train, deep_sar_holdout, deep_sar_counts = _deep_sar_datasets(
        data_dir=data_dir, target_size=target_size
    )
    kaggle_root = download_kaggle_dataset()
    uav_root = download_uav_dataset()

    kg_train = KaggleOilSpillDataset(
        os.path.join(kaggle_root, "train", "images"),
        os.path.join(kaggle_root, "train", "labels"),
        target_size=target_size,
        source_name="MKLab Sentinel-1 train",
        expected_count=AERIAL_EXPECTED_COUNTS["train"],
    )
    kg_test = KaggleOilSpillDataset(
        os.path.join(kaggle_root, "test", "images"),
        os.path.join(kaggle_root, "test", "labels"),
        target_size=target_size,
        source_name="MKLab Sentinel-1 test",
        expected_count=AERIAL_EXPECTED_COUNTS["test"],
    )
    uav_train = UAVOilSpillDataset(
        os.path.join(uav_root, "train", "images"),
        os.path.join(uav_root, "train", "labels"),
        target_size=target_size,
        source_name="UAV oil-spill train",
        expected_count=UAV_EXPECTED_COUNTS["train"],
    )
    uav_valid = UAVOilSpillDataset(
        os.path.join(uav_root, "valid", "images"),
        os.path.join(uav_root, "valid", "labels"),
        target_size=target_size,
        source_name="UAV oil-spill validation",
        expected_count=UAV_EXPECTED_COUNTS["valid"],
    )
    uav_test = UAVOilSpillDataset(
        os.path.join(uav_root, "test", "images"),
        os.path.join(uav_root, "test", "labels"),
        target_size=target_size,
        source_name="UAV oil-spill test",
        expected_count=UAV_EXPECTED_COUNTS["test"],
    )

    partitions = _uav_lineage_partitions(uav_train, uav_valid, uav_test)
    train_base, train_counts = _source_balanced_subset(
        [deep_sar_train, kg_train, partitions["train"]], max_train, seed,
        source_names=("Deep-SAR", "MKLab Sentinel-1", "UAV"),
    )
    val_dataset, val_counts = _source_balanced_subset(
        [deep_sar_holdout, partitions["validation"]], max_val, seed + 10,
        source_names=("Deep-SAR holdout", "UAV validation"),
    )
    test_dataset, test_counts = _source_balanced_subset(
        [kg_test, partitions["test"]], 200, seed + 20,
        source_names=("MKLab Sentinel-1 test", "UAV test"),
    )
    train_dataset = _AugmentWrapper(train_base)

    selected_audit = {
        "train": _require_mask_inventory(
            train_dataset, "Combined training", require_positive=True
        ),
        "validation": _require_mask_inventory(
            val_dataset, "Combined validation", require_positive=True
        ),
        "test": _require_mask_inventory(
            test_dataset, "Combined test", require_positive=True
        ),
    }

    train_loader = _make_loader(
        train_dataset, batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = _make_loader(
        val_dataset, batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = _make_loader(
        test_dataset, batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, val_loader, test_loader, {
        'train': len(train_dataset),
        'val': len(val_dataset),
        'test': len(test_dataset),
        'sources': {
            'deep_sar_train': len(deep_sar_train),
            'deep_sar_holdout': len(deep_sar_holdout),
            'deep_sar_domains': deep_sar_counts,
            'kaggle_train': len(kg_train),
            'kaggle_test': len(kg_test),
            'uav_train': len(uav_train),
            'uav_valid': len(uav_valid),
            'uav_test': len(uav_test),
        },
        'selected_sources': {
            'train': dict(zip(('deep_sar', 'kaggle', 'uav'), train_counts)),
            'val': dict(zip(('deep_sar', 'uav'), val_counts)),
            'test': dict(zip(('kaggle', 'uav'), test_counts)),
        },
        'preflight': {'status': 'passed', 'selected': selected_audit},
    }


def download_clean_water_dataset():
    """Real RGB clean-water photos (Intel image-classification 'sea' class).

    These are ordinary RGB ocean/sea photos with NO oil — the negative
    examples the oil-only training corpus lacks, and the domain that the app's
    users actually upload. Returns the dataset root; the sea images live under
    seg_train/seg_train/sea and seg_test/seg_test/sea.
    """
    local = _local_source("intel")
    if local:
        return local
    if not HAS_KAGGLEHUB:
        raise ImportError("kagglehub is not installed. Run: pip install kagglehub")
    try:
        return kagglehub.dataset_download(CLEAN_WATER_DATASET)
    except Exception as exc:
        raise RuntimeError(
            "The pinned clean-water dataset could not be downloaded from Kaggle. "
            "Check network access and temporary storage, then retry."
        ) from exc


def clean_water_dirs():
    """(train_dir, holdout_dir) of real clean-water 'sea' images."""
    root = download_clean_water_dataset()
    return (
        os.path.join(root, "seg_train", "seg_train", "sea"),
        os.path.join(root, "seg_test", "seg_test", "sea"),
    )


class CleanWaterDataset(Dataset):
    """Real RGB clean-water photos as oil-spill NEGATIVES (all-zero masks)."""

    def __init__(
        self,
        image_dir,
        target_size=64,
        *,
        source_name="Clean-water controls",
        expected_count=None,
    ):
        self.image_dir = image_dir
        self.target_size = target_size
        self.image_paths = _clean_image_manifest(
            os.path.abspath(image_dir), source_name, expected_count
        )
        self.mask_flags = (False,) * len(self.image_paths)
        self.audit = {"images": len(self.image_paths), "mask_policy": "all-zero"}

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        with Image.open(self.image_paths[idx]) as source_image:
            image = to_display_rgb(source_image).resize(
                (self.target_size, self.target_size), Image.Resampling.BILINEAR
            )
        arr = np.array(image, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(arr).permute(2, 0, 1)
        mask_t = torch.zeros(1, self.target_size, self.target_size, dtype=torch.float32)
        return img_t, mask_t


_WATER_PALETTES = [
    (0.10, 0.30, 0.50), (0.18, 0.40, 0.52), (0.30, 0.46, 0.52),  # blue / teal
    (0.42, 0.46, 0.47), (0.52, 0.56, 0.57), (0.62, 0.66, 0.68),  # gray
    (0.20, 0.36, 0.30), (0.34, 0.42, 0.32),                      # green
    (0.32, 0.28, 0.22), (0.44, 0.38, 0.30),                      # brown / turbid
]


def _rand_water_color(rng):
    base = np.array(_WATER_PALETTES[rng.integers(len(_WATER_PALETTES))], dtype=np.float32)
    base = base + rng.normal(0, 0.05, 3).astype(np.float32)
    return np.clip(base, 0.0, 1.0)


def _synth_clean_water(rng, size=64):
    """Procedurally generate a diverse clean-water RGB image (no oil).

    Supplements real photos so the negative set isn't a single visual mode:
    varied water colours, a vertical gradient, ripples, sun glint, foam streaks,
    brightness/contrast jitter and sensor noise. Returns HxWx3 float32 in [0,1].
    """
    h = w = size
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    c_top = _rand_water_color(rng)
    c_bot = _rand_water_color(rng)
    img = np.empty((h, w, 3), dtype=np.float32)
    for ch in range(3):
        img[..., ch] = c_top[ch] * (1.0 - yy) + c_bot[ch] * yy

    ripple = np.zeros((h, w), dtype=np.float32)
    for _ in range(int(rng.integers(1, 4))):
        fx = rng.uniform(2.0, 10.0)
        fy = rng.uniform(0.0, 6.0)
        phase = rng.uniform(0.0, 2 * np.pi)
        amp = rng.uniform(0.01, 0.06)
        ripple += amp * np.sin(2 * np.pi * (fx * xx + fy * yy) + phase)
    img += ripple[..., None]

    if rng.random() < 0.6:  # sun glint
        for _ in range(int(rng.integers(1, 4))):
            cx, cy = rng.uniform(0, 1), rng.uniform(0, 0.6)
            sx, sy = rng.uniform(0.03, 0.15), rng.uniform(0.02, 0.10)
            g = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
            img += rng.uniform(0.10, 0.40) * g[..., None]

    if rng.random() < 0.4:  # foam streaks
        for _ in range(int(rng.integers(1, 3))):
            row = int(rng.integers(0, h))
            thick = int(rng.integers(1, 3))
            img[max(0, row - thick):row + thick, :, :] += rng.uniform(0.05, 0.20)

    img = img * rng.uniform(0.8, 1.2) + rng.uniform(-0.1, 0.1)
    img += rng.normal(0, rng.uniform(0.005, 0.03), (h, w, 3)).astype(np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


class SyntheticCleanWaterDataset(Dataset):
    """Procedural clean-water NEGATIVES (all-zero masks), deterministic per index."""

    def __init__(self, n, target_size=64, seed=1234):
        self.n = int(n)
        if self.n < 0:
            raise ValueError("Synthetic dataset size must not be negative")
        self.target_size = target_size
        self.seed = seed
        self.mask_flags = (False,) * self.n

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed + idx)
        img = _synth_clean_water(rng, self.target_size)
        img_t = torch.from_numpy(img).permute(2, 0, 1)
        mask_t = torch.zeros(1, self.target_size, self.target_size, dtype=torch.float32)
        return img_t, mask_t


def _subset(ds, n, seed):
    """Deterministic random Subset of size n (or the whole dataset if n>=len)."""
    n = int(n)
    if n <= 0:
        return Subset(ds, [])
    if n >= len(ds):
        return ds
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n].tolist()
    return Subset(ds, idx)


def _sample_exact(ds, n, seed):
    """Select exactly ``n`` items, cycling with reshuffles when oversampling."""
    n = int(n)
    if n <= 0:
        return Subset(ds, [])
    available = len(ds)
    if available <= 0:
        raise DatasetValidationError(
            "Cannot sample requested examples from an empty dataset."
        )
    generator = torch.Generator().manual_seed(seed)
    indices = []
    while len(indices) < n:
        take = min(available, n - len(indices))
        indices.extend(torch.randperm(available, generator=generator)[:take].tolist())
    return Subset(ds, indices)


def _roboflow_lineage(path):
    """Stable source-image identity, independent of Roboflow export hash."""
    stem = Path(path).stem.lower()
    return stem.split(".rf.", 1)[0]


def _uav_lineage_partitions(train, validation, test):
    """Remove source-image leakage and isolate disclosed regression cases."""
    development = [
        index for index, path in enumerate(test.image_paths)
        if _roboflow_lineage(path) in UAV_DEVELOPMENT_CASES
    ]
    development_lineages = {
        _roboflow_lineage(test.image_paths[index]) for index in development
    }
    test_indices, test_lineages = [], set()
    for index, path in enumerate(test.image_paths):
        lineage = _roboflow_lineage(path)
        if lineage in development_lineages or lineage in test_lineages:
            continue
        test_indices.append(index)
        test_lineages.add(lineage)
    reserved_lineages = test_lineages | development_lineages
    validation_indices, validation_lineages = [], set()
    for index, path in enumerate(validation.image_paths):
        lineage = _roboflow_lineage(path)
        if lineage in reserved_lineages or lineage in validation_lineages:
            continue
        validation_indices.append(index)
        validation_lineages.add(lineage)
    reserved_lineages.update(validation_lineages)
    train_indices = [
        index for index, path in enumerate(train.image_paths)
        if _roboflow_lineage(path) not in reserved_lineages
    ]
    if not all((train_indices, validation_indices, test_indices, development)):
        raise DatasetValidationError(
            "UAV lineage isolation produced an empty train, validation, test, "
            "or development partition."
        )
    return {
        "train": Subset(train, train_indices),
        "validation": Subset(validation, validation_indices),
        "test": Subset(test, test_indices),
        "development": Subset(test, development),
        "removed": {
            "train": len(train) - len(train_indices),
            "validation": len(validation) - len(validation_indices),
            "test_duplicates": len(test) - len(test_indices) - len(development),
        },
    }


def _split_holdout(ds, n_holdout, seed):
    """Deterministically split a dataset into (holdout, remainder) Subsets."""
    n = len(ds)
    n_holdout = int(n_holdout)
    if n < 2 or n_holdout <= 0 or n_holdout >= n:
        raise DatasetValidationError(
            "A holdout split requires at least one sample on both sides."
        )
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return Subset(ds, perm[:n_holdout]), Subset(ds, perm[n_holdout:])


def get_balanced_data_loaders(data_dir="data", batch_size=16, target_size=64,
                              max_train=2500, neg_frac=0.35, synth_frac=0.30,
                              max_clean_val=200, max_oil_test=200,
                              oil_val_per_source=150, kg_val_holdout=250,
                              seed=42, num_workers=0):
    """Build the four-source segmentation corpus with independent test sets.

    A sample budget uses a source-balanced subset. With max_train=None every
    eligible real training record is used once, plus optional synthetic clean
    controls. In full mode the real data determines the oil-to-clean ratio.
    """
    full_corpus = max_train is None
    if not full_corpus and int(max_train) < 6:
        raise DatasetValidationError(
            "Balanced training requires at least 6 requested training images."
        )
    if int(batch_size) <= 0 or int(target_size) <= 0:
        raise ValueError("batch_size and target_size must be greater than zero")
    if not 0.0 < float(neg_frac) < 1.0:
        raise ValueError("neg_frac must be between 0 and 1")
    if not 0.0 <= float(synth_frac) < 1.0:
        raise ValueError("synth_frac must be at least 0 and less than 1")
    if any(int(value) <= 0 for value in (
        max_clean_val, max_oil_test, oil_val_per_source, kg_val_holdout
    )):
        raise ValueError("validation, test and holdout sizes must be positive")

    deep_sar_train, deep_sar_holdout, deep_sar_counts = _deep_sar_datasets(
        data_dir=data_dir, target_size=target_size
    )
    kaggle_root = download_kaggle_dataset()
    uav_root = download_uav_dataset()
    sea_train_dir, sea_holdout_dir = clean_water_dirs()

    kg_train = KaggleOilSpillDataset(
        os.path.join(kaggle_root, "train", "images"),
        os.path.join(kaggle_root, "train", "labels"),
        target_size=target_size,
        source_name="MKLab Sentinel-1 train",
        expected_count=AERIAL_EXPECTED_COUNTS["train"],
    )
    kg_test = KaggleOilSpillDataset(
        os.path.join(kaggle_root, "test", "images"),
        os.path.join(kaggle_root, "test", "labels"),
        target_size=target_size,
        source_name="MKLab Sentinel-1 test",
        expected_count=AERIAL_EXPECTED_COUNTS["test"],
    )
    uav_train = UAVOilSpillDataset(
        os.path.join(uav_root, "train", "images"),
        os.path.join(uav_root, "train", "labels"),
        target_size=target_size,
        source_name="UAV oil-spill train",
        expected_count=UAV_EXPECTED_COUNTS["train"],
    )
    uav_valid = UAVOilSpillDataset(
        os.path.join(uav_root, "valid", "images"),
        os.path.join(uav_root, "valid", "labels"),
        target_size=target_size,
        source_name="UAV oil-spill validation",
        expected_count=UAV_EXPECTED_COUNTS["valid"],
    )
    uav_test = UAVOilSpillDataset(
        os.path.join(uav_root, "test", "images"),
        os.path.join(uav_root, "test", "labels"),
        target_size=target_size,
        source_name="UAV oil-spill test",
        expected_count=UAV_EXPECTED_COUNTS["test"],
    )
    uav_partitions = _uav_lineage_partitions(uav_train, uav_valid, uav_test)
    uav_train_pool = uav_partitions["train"]
    uav_valid_pool = uav_partitions["validation"]
    uav_test_pool = uav_partitions["test"]
    uav_development = uav_partitions["development"]

    clean_train_full = CleanWaterDataset(
        sea_train_dir,
        target_size=target_size,
        source_name="Intel sea-class train",
        expected_count=CLEAN_WATER_EXPECTED_COUNTS["train"],
    )
    clean_holdout = CleanWaterDataset(
        sea_holdout_dir,
        target_size=target_size,
        source_name="Intel sea-class test",
        expected_count=CLEAN_WATER_EXPECTED_COUNTS["test"],
    )

    # Reserve validation from official training pools. The original source
    # test partitions stay intact except for disclosed/duplicate UAV lineages.
    kg_val_slice, kg_train_pool = _split_holdout(kg_train, kg_val_holdout, seed + 7)
    sar_val_slice, sar_train_pool = _split_holdout(
        deep_sar_train, oil_val_per_source, seed + 2
    )
    clean_val_sub, clean_train_pool = _split_holdout(
        clean_train_full, max_clean_val, seed + 3
    )
    training_sources = [sar_train_pool, kg_train_pool, uav_train_pool]
    if full_corpus:
        oil_source_counts = [len(source) for source in training_sources]
        oil_sub = ConcatDataset(training_sources)
        real_sub = clean_train_pool
        n_synth = round(len(real_sub) * synth_frac / (1.0 - synth_frac))
    else:
        n_neg = round(max_train * neg_frac)
        n_oil = max_train - n_neg
        n_synth = round(n_neg * synth_frac)
        n_real = n_neg - n_synth
        if n_oil < 3 or n_real < 1:
            raise DatasetValidationError(
                "The requested mix must retain all three oil sources and at least "
                "one real clean-water example."
            )
        oil_sub, oil_source_counts = _source_balanced_subset(
            training_sources, n_oil, seed,
            source_names=("Deep-SAR", "MKLab Sentinel-1", "UAV"),
        )
        real_sub = _sample_exact(clean_train_pool, n_real, seed + 1)

    synth_sub = SyntheticCleanWaterDataset(n_synth, target_size, seed=seed + 1000)
    train_full = _AugmentWrapper(ConcatDataset([oil_sub, real_sub, synth_sub]))
    if not full_corpus and len(train_full) != max_train:
        raise DatasetValidationError(
            f"Training mix construction produced {len(train_full):,} items instead "
            f"of the requested {max_train:,}."
        )
    train_loader = _make_loader(
        train_full, batch_size, shuffle=True, num_workers=num_workers
    )

    deep_sar_val_s = sar_val_slice
    if full_corpus:
        uav_val_s, kg_val_s = uav_valid_pool, kg_val_slice
    else:
        uav_val_s = _subset(uav_valid_pool, oil_val_per_source, seed + 5)
        kg_val_s = _subset(kg_val_slice, oil_val_per_source, seed + 6)
    oil_val_sub = ConcatDataset([deep_sar_val_s, uav_val_s, kg_val_s])

    validation_sources = {
        "deep_sar": deep_sar_val_s,
        "aerial": kg_val_s,
        "uav": uav_val_s,
        "clean_water": clean_val_sub,
    }
    test_sources = {
        "deep_sar": deep_sar_holdout,
        "aerial": kg_test,
        "uav": uav_test_pool,
        "clean_water": clean_holdout,
    }
    oil_test_sub = ConcatDataset([deep_sar_holdout, kg_test, uav_test_pool])
    if not full_corpus:
        oil_test_sub = _subset(oil_test_sub, max_oil_test, seed + 4)
    selected_audit = {
        "train": _require_mask_inventory(
            train_full,
            "Balanced training",
            require_positive=True,
            require_clean=True,
        ),
        "oil_validation": _require_mask_inventory(
            oil_val_sub, "Oil validation", require_positive=True
        ),
        "clean_validation": _require_mask_inventory(
            clean_val_sub, "Clean-water validation", require_clean=True
        ),
        "oil_test": _require_mask_inventory(
            oil_test_sub, "Oil test", require_positive=True
        ),
    }

    return {
        "train": train_loader,
        "oil_val": _make_loader(
            oil_val_sub, batch_size, shuffle=False, num_workers=num_workers
        ),
        "clean_val": _make_loader(
            clean_val_sub, batch_size, shuffle=False, num_workers=num_workers
        ),
        "oil_test": _make_loader(
            oil_test_sub, batch_size, shuffle=False, num_workers=num_workers
        ),
        "val_by_source": {
            name: _make_loader(source, batch_size, shuffle=False, num_workers=num_workers)
            for name, source in validation_sources.items()
        },
        "test_by_source": {
            name: _make_loader(source, batch_size, shuffle=False, num_workers=num_workers)
            for name, source in test_sources.items()
        },
        "development_cases": _make_loader(
            uav_development, batch_size, shuffle=False, num_workers=num_workers
        ),
        "aerial_test": _make_loader(
            kg_test, batch_size, shuffle=False, num_workers=num_workers
        ),
        "uav_test": _make_loader(
            uav_test_pool, batch_size, shuffle=False, num_workers=num_workers
        ),
        "info": {
            "max_train": max_train, "n_oil": len(oil_sub),
            "training_samples": len(train_full), "full_corpus": full_corpus,
            "oil_train_sources": dict(
                zip(("deep_sar", "kaggle", "uav"), oil_source_counts)
            ),
            "deep_sar_source": DEEP_SAR_DATASET,
            "aerial_source": AERIAL_DATASET,
            "uav_source": UAV_DATASET,
            "clean_water_source": CLEAN_WATER_DATASET,
            "deep_sar_domains": deep_sar_counts,
            "n_real_neg": len(real_sub), "n_synth_neg": len(synth_sub),
            "development_training_views": 0,
            "development_cases": len(uav_development),
            "uav_lineage_isolation": uav_partitions["removed"],
            "neg_frac": (len(real_sub) + n_synth) / len(train_full),
            "synth_frac": synth_frac,
            "test_source_counts": {name: len(source) for name, source in test_sources.items()},
            "oil_val": len(oil_val_sub),
            "oil_val_sources": {
                "deep_sar": len(deep_sar_val_s),
                "uav": len(uav_val_s),
                "kaggle": len(kg_val_s),
            },
            "clean_val": len(clean_val_sub), "oil_test": len(oil_test_sub),
            "clean_train_available": len(clean_train_full),
            "clean_holdout_available": len(clean_holdout),
            "preflight": {
                "status": "passed",
                "selected": selected_audit,
                "aerial_train": kg_train.audit,
                "aerial_test": kg_test.audit,
                "uav_train": uav_train.audit,
                "uav_validation": uav_valid.audit,
                "uav_test": uav_test.audit,
                "clean_train": clean_train_full.audit,
                "clean_holdout": clean_holdout.audit,
            },
        },
    }


def get_dataset_stats(data_dir="data"):
    root = download_dataset(data_dir)
    mask_paths = []
    if os.path.isdir(os.path.join(root, "masks")):
        for split in ("train", "val"):
            mask_paths.extend(
                sorted(
                    glob.glob(
                        os.path.join(root, "masks", split, "*.png")
                    )
                )
            )
    else:
        for split in ("train", "test"):
            for sensor in DEEP_SAR_SENSORS:
                mask_paths.extend(
                    sorted(
                        glob.glob(
                            os.path.join(
                                root, split, sensor, "label", "*.png"
                            )
                        )
                    )
                )
    if not mask_paths:
        raise RuntimeError("No Deep-SAR segmentation masks were found.")
    
    total_images = len(mask_paths)
    images_with_oil = 0
    images_without_oil = 0
    
    for mask_path in mask_paths:
        mask = Image.open(mask_path).convert('L')
        mask_array = np.array(mask)
        
        if np.any(mask_array > 0):
            images_with_oil += 1
        else:
            images_without_oil += 1
    
    return {
        'total_images': total_images,
        'images_with_oil': images_with_oil,
        'images_without_oil': images_without_oil
    }
