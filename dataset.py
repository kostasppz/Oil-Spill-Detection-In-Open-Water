import os
import zipfile
import shutil
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset, random_split
from PIL import Image, ImageDraw
import gdown

try:
    import kagglehub
    HAS_KAGGLEHUB = True
except ImportError:
    HAS_KAGGLEHUB = False


def download_dataset(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)

    images_dir = os.path.join(data_dir, "images")
    masks_dir = os.path.join(data_dir, "masks")

    if os.path.exists(images_dir) and os.path.exists(masks_dir):
        train_images = os.path.join(images_dir, "train")
        val_images = os.path.join(images_dir, "val")
        has_train = os.path.exists(train_images) and len(glob.glob(os.path.join(train_images, "*.png"))) > 0
        has_val = os.path.exists(val_images) and len(glob.glob(os.path.join(val_images, "*.png"))) > 0
        if has_train and has_val:
            return
        num_images = len(glob.glob(os.path.join(images_dir, "*.png")))
        if num_images > 0:
            return

    zip_path = os.path.join(data_dir, "dataset.zip")

    if not os.path.exists(zip_path):
        gdown.download(
            id="1YIC1uj8KXiKPUTgqsaYdVIZFm-RIRuFr",
            output=zip_path,
            quiet=False,
            resume=True
        )

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(data_dir)

    for inner_zip in glob.glob(os.path.join(data_dir, "**", "*.zip"), recursive=True):
        if inner_zip == zip_path:
            continue
        inner_name = os.path.splitext(os.path.basename(inner_zip))[0]
        extract_to = os.path.join(data_dir, inner_name)
        os.makedirs(extract_to, exist_ok=True)
        with zipfile.ZipFile(inner_zip, 'r') as zf:
            zf.extractall(extract_to)
        os.remove(inner_zip)

    for root, dirs, files in os.walk(data_dir):
        if root == data_dir:
            continue
        for d in dirs:
            if d == "images" and os.path.join(data_dir, "images") != os.path.join(root, d):
                src = os.path.join(root, d)
                dst = os.path.join(data_dir, "images")
                if not os.path.exists(dst):
                    os.rename(src, dst)
            if d == "masks" and os.path.join(data_dir, "masks") != os.path.join(root, d):
                src = os.path.join(root, d)
                dst = os.path.join(data_dir, "masks")
                if not os.path.exists(dst):
                    os.rename(src, dst)

    # Flatten accidental double-nesting (e.g. data/images/images/{train,val}),
    # which the rename loop above skips because data/images already exists.
    for base in ("images", "masks"):
        nested = os.path.join(data_dir, base, base)
        if os.path.isdir(nested):
            for child in os.listdir(nested):
                shutil.move(os.path.join(nested, child),
                            os.path.join(data_dir, base, child))
            os.rmdir(nested)

    for root, dirs, files in os.walk(data_dir, topdown=False):
        for d in dirs:
            if d == "__MACOSX":
                shutil.rmtree(os.path.join(root, d), ignore_errors=True)
        for f in files:
            if f == ".DS_Store":
                os.remove(os.path.join(root, f))

    if os.path.exists(zip_path):
        os.remove(zip_path)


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


def get_data_loaders(data_dir="data", batch_size=16, target_size=64, max_train=2000, max_val=500):
    download_dataset(data_dir)
    
    train_image_dir = os.path.join(data_dir, "images", "train")
    train_mask_dir = os.path.join(data_dir, "masks", "train")
    val_image_dir = os.path.join(data_dir, "images", "val")
    val_mask_dir = os.path.join(data_dir, "masks", "val")
    
    train_full_dataset = OilSpillDataset(train_image_dir, train_mask_dir, target_size=target_size)
    val_full_dataset = OilSpillDataset(val_image_dir, val_mask_dir, target_size=target_size)
    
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
        'test': len(test_dataset)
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
    download_dataset(data_dir)
    kaggle_root = download_kaggle_dataset()
    uav_root = download_uav_dataset()

    gd_train = OilSpillDataset(
        os.path.join(data_dir, "images", "train"),
        os.path.join(data_dir, "masks", "train"),
        target_size=target_size,
    )
    gd_val = OilSpillDataset(
        os.path.join(data_dir, "images", "val"),
        os.path.join(data_dir, "masks", "val"),
        target_size=target_size,
    )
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
        [gd_train, kg_train, uav_train], max_train, seed
    )
    val_dataset, val_counts = _source_balanced_subset(
        [gd_val, uav_valid], max_val, seed + 10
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
            'gdrive_train': len(gd_train),
            'gdrive_val': len(gd_val),
            'kaggle_train': len(kg_train),
            'kaggle_test': len(kg_test),
            'uav_train': len(uav_train),
            'uav_valid': len(uav_valid),
            'uav_test': len(uav_test),
        },
        'selected_sources': {
            'train': dict(zip(('gdrive', 'kaggle', 'uav'), train_counts)),
            'val': dict(zip(('gdrive', 'uav'), val_counts)),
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
    download_dataset(data_dir)
    kaggle_root = download_kaggle_dataset()
    uav_root = download_uav_dataset()
    sea_train_dir, sea_holdout_dir = clean_water_dirs()

    gd_train = OilSpillDataset(
        os.path.join(data_dir, "images", "train"),
        os.path.join(data_dir, "masks", "train"), target_size=target_size)
    gd_val = OilSpillDataset(
        os.path.join(data_dir, "images", "val"),
        os.path.join(data_dir, "masks", "val"), target_size=target_size)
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
    # sees all three oil sources (gdrive/Kaggle/UAV); kg_test stays a clean,
    # fully-independent final test set.
    kg_val_slice, kg_train_pool = _split_holdout(kg_train, kg_val_holdout, seed + 7)

    n_neg = int(round(max_train * neg_frac))
    n_oil = max_train - n_neg
    n_synth = int(round(n_neg * synth_frac))
    n_real = n_neg - n_synth

    oil_sub, oil_source_counts = _source_balanced_subset(
        [gd_train, kg_train_pool, uav_train], n_oil, seed
    )
    real_sub = _subset(clean_train_full, n_real, seed + 1)
    synth_sub = SyntheticCleanWaterDataset(n_synth, target_size, seed=seed + 1000)

    train_full = _AugmentWrapper(ConcatDataset([oil_sub, real_sub, synth_sub]))
    train_loader = _make_loader(
        train_full, batch_size, shuffle=True, num_workers=num_workers
    )

    # Source-stratified oil validation: equal cap per source so no single
    # distribution dominates the checkpoint-selection IoU.
    gd_val_s = _subset(gd_val, oil_val_per_source, seed + 2)
    uav_val_s = _subset(uav_valid, oil_val_per_source, seed + 5)
    kg_val_s = _subset(kg_val_slice, oil_val_per_source, seed + 6)
    oil_val_sub = ConcatDataset([gd_val_s, uav_val_s, kg_val_s])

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
                zip(("gdrive", "kaggle", "uav"), oil_source_counts)
            ),
            "n_real_neg": n_real, "n_synth_neg": n_synth,
            "neg_frac": neg_frac, "synth_frac": synth_frac,
            "oil_val": len(oil_val_sub),
            "oil_val_sources": {"gdrive": len(gd_val_s), "uav": len(uav_val_s),
                                "kaggle": len(kg_val_s)},
            "clean_val": len(clean_val_sub), "oil_test": len(oil_test_sub),
            "clean_train_available": len(clean_train_full),
            "clean_holdout_available": len(clean_holdout),
        },
    }


def get_dataset_stats(data_dir="data"):
    download_dataset(data_dir)
    
    mask_paths = []
    for split in ["train", "val"]:
        split_dir = os.path.join(data_dir, "masks", split)
        if os.path.exists(split_dir):
            mask_paths.extend(sorted(glob.glob(os.path.join(split_dir, "*.png"))))
    
    if not mask_paths:
        mask_dir = os.path.join(data_dir, "masks")
        mask_paths = sorted(glob.glob(os.path.join(mask_dir, "*.png")))
    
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
