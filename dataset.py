import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset, random_split
from PIL import Image, ImageDraw

try:
    import kagglehub
    HAS_KAGGLEHUB = True
except ImportError:
    HAS_KAGGLEHUB = False


DEEP_SAR_DATASET = (
    "bitsandlayers/sar-oil-spill-segmentation-dataset-sos/versions/1"
)
DEEP_SAR_SENSORS = ("palsar", "sentinel")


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


def download_dataset(data_dir="data"):
    """Return a stable local root for the Deep-SAR SOS corpus.

    Existing local copies using the historical ``images``/``masks`` layout
    remain supported. New installations use the immutable public Kaggle
    version instead of the former Google Drive file, whose permissions and
    quota could change independently of the application.
    """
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
    if not HAS_KAGGLEHUB:
        raise ImportError("kagglehub is not installed. Run: pip install kagglehub")
    path = kagglehub.dataset_download("sanikakulk/oil-spill")
    root = os.path.join(path, "oil-spill")
    if not os.path.exists(root):
        root = path
    return root


class KaggleOilSpillDataset(Dataset):
    """Kaggle sanikakulk/oil-spill dataset.

    Images are .jpg; labels are RGB .png masks where any non-zero pixel
    indicates oil (binary segmentation).
    """

    def __init__(self, image_dir, label_dir, target_size=64):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.target_size = target_size
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, "*.jpg")))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        name = os.path.splitext(os.path.basename(image_path))[0]
        label_path = os.path.join(self.label_dir, name + ".png")

        image = Image.open(image_path).convert('RGB')
        mask = Image.open(label_path).convert('L')

        image = image.resize((self.target_size, self.target_size), Image.BILINEAR)
        mask = mask.resize((self.target_size, self.target_size), Image.NEAREST)

        image_array = np.array(image, dtype=np.float32) / 255.0
        mask_array = (np.array(mask, dtype=np.float32) > 0).astype(np.float32)

        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)
        return image_tensor, mask_tensor


def download_uav_dataset():
    if not HAS_KAGGLEHUB:
        raise ImportError("kagglehub is not installed. Run: pip install kagglehub")
    return kagglehub.dataset_download("youssefahmedd03/oil-spill")


class UAVOilSpillDataset(Dataset):
    """Roboflow UAV oil-spill dataset (youssefahmedd03/oil-spill).

    Labels are YOLO segmentation .txt files: each line is
    `class x1 y1 x2 y2 ...` with normalized polygon coordinates.
    We rasterize all polygons (any class) as oil pixels into a binary mask.
    """

    def __init__(self, image_dir, label_dir, target_size=64):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.target_size = target_size
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, "*.jpg")))

    def __len__(self):
        return len(self.image_paths)

    def _polygons_to_mask(self, label_path, size):
        mask = Image.new("L", (size, size), 0)
        if not os.path.exists(label_path):
            return mask
        draw = ImageDraw.Draw(mask)
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 7:
                    continue
                coords = list(map(float, parts[1:]))
                pts = [(coords[i] * size, coords[i + 1] * size)
                       for i in range(0, len(coords) - 1, 2)]
                if len(pts) >= 3:
                    draw.polygon(pts, fill=255)
        return mask

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        name = os.path.splitext(os.path.basename(image_path))[0]
        label_path = os.path.join(self.label_dir, name + ".txt")

        image = Image.open(image_path).convert("RGB").resize(
            (self.target_size, self.target_size), Image.BILINEAR
        )
        mask = self._polygons_to_mask(label_path, self.target_size)

        image_array = np.array(image, dtype=np.float32) / 255.0
        mask_array = (np.array(mask, dtype=np.float32) > 0).astype(np.float32)

        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)
        return image_tensor, mask_tensor


class OilSpillDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None, target_size=64):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.target_size = target_size
        
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, "*.png")))
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image_name = os.path.basename(image_path)
        mask_path = os.path.join(self.mask_dir, image_name)
        
        image = Image.open(image_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        
        image = image.resize((self.target_size, self.target_size), Image.BILINEAR)
        mask = mask.resize((self.target_size, self.target_size), Image.NEAREST)
        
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
        )
        holdout = OilSpillDataset(
            os.path.join(root, "images", "val"),
            os.path.join(root, "masks", "val"),
            target_size=target_size,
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
            )
            for sensor in DEEP_SAR_SENSORS
        ]
        holdout_sources = [
            OilSpillDataset(
                os.path.join(root, "test", sensor, "image"),
                os.path.join(root, "test", sensor, "label"),
                target_size=target_size,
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
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, {
        'train': len(train_dataset),
        'val': len(val_dataset),
        'test': len(test_dataset),
        'source': DEEP_SAR_DATASET,
        'source_counts': source_counts,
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


def _source_balanced_subset(datasets, total, seed):
    """Sample an approximately equal number of items from each source.

    A plain random subset of a concatenated corpus lets the largest dataset
    dominate. Equal source quotas preserve SAR, aerial and UAV representation,
    while unused quota is redistributed when a source is too small.
    """
    available = [len(dataset) for dataset in datasets]
    requested = (
        sum(available) if total is None or int(total) <= 0
        else min(int(total), sum(available))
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
    if not subsets:
        raise ValueError("Cannot create a source-balanced subset from empty datasets")
    return ConcatDataset(subsets), counts


def _make_loader(dataset, batch_size, shuffle, num_workers=0):
    """Construct a portable DataLoader with optional parallel prefetching."""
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
    """Build source-balanced loaders from the SAR, aerial and UAV datasets."""
    deep_sar_train, deep_sar_holdout, deep_sar_counts = _deep_sar_datasets(
        data_dir=data_dir, target_size=target_size
    )
    kaggle_root = download_kaggle_dataset()
    uav_root = download_uav_dataset()

    kg_train = KaggleOilSpillDataset(
        os.path.join(kaggle_root, "train", "images"),
        os.path.join(kaggle_root, "train", "labels"),
        target_size=target_size,
    )
    kg_test = KaggleOilSpillDataset(
        os.path.join(kaggle_root, "test", "images"),
        os.path.join(kaggle_root, "test", "labels"),
        target_size=target_size,
    )
    uav_train = UAVOilSpillDataset(
        os.path.join(uav_root, "train", "images"),
        os.path.join(uav_root, "train", "labels"),
        target_size=target_size,
    )
    uav_valid = UAVOilSpillDataset(
        os.path.join(uav_root, "valid", "images"),
        os.path.join(uav_root, "valid", "labels"),
        target_size=target_size,
    )
    uav_test = UAVOilSpillDataset(
        os.path.join(uav_root, "test", "images"),
        os.path.join(uav_root, "test", "labels"),
        target_size=target_size,
    )

    train_base, train_counts = _source_balanced_subset(
        [deep_sar_train, kg_train, uav_train], max_train, seed
    )
    val_dataset, val_counts = _source_balanced_subset(
        [deep_sar_holdout, uav_valid], max_val, seed + 10
    )
    test_dataset, test_counts = _source_balanced_subset(
        [kg_test, uav_test], 200, seed + 20
    )
    train_dataset = _AugmentWrapper(train_base)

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
    }


def download_clean_water_dataset():
    """Real RGB clean-water photos (Intel image-classification 'sea' class).

    These are ordinary RGB ocean/sea photos with NO oil — the negative
    examples the oil-only training corpus lacks, and the domain that the app's
    users actually upload. Returns the dataset root; the sea images live under
    seg_train/seg_train/sea and seg_test/seg_test/sea.
    """
    if not HAS_KAGGLEHUB:
        raise ImportError("kagglehub is not installed. Run: pip install kagglehub")
    return kagglehub.dataset_download("puneet6060/intel-image-classification")


def clean_water_dirs():
    """(train_dir, holdout_dir) of real clean-water 'sea' images."""
    root = download_clean_water_dataset()
    return (
        os.path.join(root, "seg_train", "seg_train", "sea"),
        os.path.join(root, "seg_test", "seg_test", "sea"),
    )


class CleanWaterDataset(Dataset):
    """Real RGB clean-water photos as oil-spill NEGATIVES (all-zero masks)."""

    def __init__(self, image_dir, target_size=64):
        self.image_dir = image_dir
        self.target_size = target_size
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, "*.jpg")))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB").resize(
            (self.target_size, self.target_size), Image.BILINEAR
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
        self.target_size = target_size
        self.seed = seed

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


def _split_holdout(ds, n_holdout, seed):
    """Deterministically split a dataset into (holdout, remainder) Subsets."""
    n = len(ds)
    n_holdout = min(int(n_holdout), n)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return Subset(ds, perm[:n_holdout]), Subset(ds, perm[n_holdout:])


def get_balanced_data_loaders(data_dir="data", batch_size=16, target_size=64,
                              max_train=2500, neg_frac=0.35, synth_frac=0.30,
                              max_clean_val=200, max_oil_test=200,
                              oil_val_per_source=150, kg_val_holdout=250,
                              seed=42, num_workers=0):
    """Class-balanced loaders that fix clean-water false positives.

    Unlike get_combined_data_loaders (which random-splits a 97.8%-oil corpus and
    keeps only ~2% negatives), this forces the training mix to contain
    `neg_frac` clean-water NEGATIVES (real Intel 'sea' photos + a `synth_frac`
    share of procedural synthetics), so the model learns what is NOT oil.

    Returns a dict of loaders:
      train     : balanced oil + clean mix (geometric-augmented)
      oil_val   : oil-only val, for IoU / recall during checkpoint selection
      clean_val : real clean-water holdout, for native false-positive rate
      oil_test  : held-out oil test, for final IoU guard
    plus `info` describing the realized mix.
    """
    deep_sar_train, deep_sar_holdout, deep_sar_counts = _deep_sar_datasets(
        data_dir=data_dir, target_size=target_size
    )
    kaggle_root = download_kaggle_dataset()
    uav_root = download_uav_dataset()
    sea_train_dir, sea_holdout_dir = clean_water_dirs()

    kg_train = KaggleOilSpillDataset(
        os.path.join(kaggle_root, "train", "images"),
        os.path.join(kaggle_root, "train", "labels"), target_size=target_size)
    kg_test = KaggleOilSpillDataset(
        os.path.join(kaggle_root, "test", "images"),
        os.path.join(kaggle_root, "test", "labels"), target_size=target_size)
    uav_train = UAVOilSpillDataset(
        os.path.join(uav_root, "train", "images"),
        os.path.join(uav_root, "train", "labels"), target_size=target_size)
    uav_valid = UAVOilSpillDataset(
        os.path.join(uav_root, "valid", "images"),
        os.path.join(uav_root, "valid", "labels"), target_size=target_size)
    uav_test = UAVOilSpillDataset(
        os.path.join(uav_root, "test", "images"),
        os.path.join(uav_root, "test", "labels"), target_size=target_size)

    clean_train_full = CleanWaterDataset(sea_train_dir, target_size=target_size)
    clean_holdout = CleanWaterDataset(sea_holdout_dir, target_size=target_size)

    # Carve a Kaggle validation slice OUT of kg_train so the selection signal
    # sees all three oil sources (Deep-SAR/Kaggle/UAV); kg_test stays a clean,
    # fully-independent final test set.
    kg_val_slice, kg_train_pool = _split_holdout(kg_train, kg_val_holdout, seed + 7)

    n_neg = int(round(max_train * neg_frac))
    n_oil = max_train - n_neg
    n_synth = int(round(n_neg * synth_frac))
    n_real = n_neg - n_synth

    oil_sub, oil_source_counts = _source_balanced_subset(
        [deep_sar_train, kg_train_pool, uav_train], n_oil, seed
    )
    real_sub = _subset(clean_train_full, n_real, seed + 1)
    synth_sub = SyntheticCleanWaterDataset(n_synth, target_size, seed=seed + 1000)

    train_full = _AugmentWrapper(ConcatDataset([oil_sub, real_sub, synth_sub]))
    train_loader = _make_loader(
        train_full, batch_size, shuffle=True, num_workers=num_workers
    )

    # Source-stratified oil validation: equal cap per source so no single
    # distribution dominates the checkpoint-selection IoU.
    deep_sar_val_s = _subset(
        deep_sar_holdout, oil_val_per_source, seed + 2
    )
    uav_val_s = _subset(uav_valid, oil_val_per_source, seed + 5)
    kg_val_s = _subset(kg_val_slice, oil_val_per_source, seed + 6)
    oil_val_sub = ConcatDataset([deep_sar_val_s, uav_val_s, kg_val_s])

    clean_val_sub = _subset(clean_holdout, max_clean_val, seed + 3)
    oil_test_sub = _subset(ConcatDataset([kg_test, uav_test]), max_oil_test, seed + 4)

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
        "info": {
            "max_train": max_train, "n_oil": n_oil,
            "oil_train_sources": dict(
                zip(("deep_sar", "kaggle", "uav"), oil_source_counts)
            ),
            "deep_sar_source": DEEP_SAR_DATASET,
            "deep_sar_domains": deep_sar_counts,
            "n_real_neg": n_real, "n_synth_neg": n_synth,
            "neg_frac": neg_frac, "synth_frac": synth_frac,
            "oil_val": len(oil_val_sub),
            "oil_val_sources": {
                "deep_sar": len(deep_sar_val_s),
                "uav": len(uav_val_s),
                "kaggle": len(kg_val_s),
            },
            "clean_val": len(clean_val_sub), "oil_test": len(oil_test_sub),
            "clean_train_available": len(clean_train_full),
            "clean_holdout_available": len(clean_holdout),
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
