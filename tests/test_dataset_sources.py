"""Regression tests for the versioned Deep-SAR SOS source."""

from pathlib import Path

from PIL import Image
import pytest
import torch

import dataset


def _touch_layout(root: Path, *, legacy: bool = False):
    if legacy:
        directories = (
            root / "images" / "train",
            root / "masks" / "train",
            root / "images" / "val",
            root / "masks" / "val",
        )
    else:
        directories = tuple(
            root / "dataset" / split / sensor / kind
            for split in ("train", "test")
            for sensor in dataset.DEEP_SAR_SENSORS
            for kind in ("image", "label")
        )
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        is_mask = "label" in directory.parts or "masks" in directory.parts
        image = Image.new("L" if is_mask else "RGB", (12, 12), 255 if is_mask else 80)
        image.save(directory / "sample.png")


def _write_raster_pair(image_dir, mask_dir, name="sample", mask_value=255):
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 12), 80).save(image_dir / f"{name}.png")
    Image.new("L", (12, 12), mask_value).save(mask_dir / f"{name}.png")


def _write_uav_pair(image_dir, label_dir, name="sample", label=None):
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 12), 80).save(image_dir / f"{name}.jpg")
    if label is not None:
        (label_dir / f"{name}.txt").write_text(label, encoding="utf-8")


def _write_aerial_pair(image_dir, mask_dir, name="sample", mask_value=255):
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 12), 80).save(image_dir / f"{name}.jpg")
    Image.new("RGB", (12, 12), (0, mask_value, mask_value)).save(mask_dir / f"{name}.png")


def test_resolve_versioned_deep_sar_layout(tmp_path):
    _touch_layout(tmp_path)
    assert dataset._resolve_deep_sar_root(str(tmp_path)) == str(
        tmp_path / "dataset"
    )


def test_reject_incomplete_deep_sar_layout(tmp_path):
    (tmp_path / "dataset" / "train" / "palsar" / "image").mkdir(
        parents=True
    )
    with pytest.raises(RuntimeError, match="expected version-1"):
        dataset._resolve_deep_sar_root(str(tmp_path))


def test_legacy_layout_remains_supported(tmp_path):
    _touch_layout(tmp_path, legacy=True)
    assert dataset._has_legacy_deep_sar_layout(str(tmp_path))


def test_builds_both_sensor_domains_without_copying(monkeypatch, tmp_path):
    _touch_layout(tmp_path)
    root = tmp_path / "dataset"
    monkeypatch.setattr(dataset, "download_dataset", lambda _data_dir: str(root))
    monkeypatch.setattr(
        dataset,
        "DEEP_SAR_EXPECTED_COUNTS",
        {(split, sensor): 1
         for split in ("train", "test")
         for sensor in dataset.DEEP_SAR_SENSORS},
    )

    train, holdout, counts = dataset._deep_sar_datasets(target_size=64)

    assert len(train) == 2
    assert len(holdout) == 2
    assert counts == {
        "palsar_train": 1,
        "sentinel_train": 1,
        "palsar_holdout": 1,
        "sentinel_holdout": 1,
    }


def test_raster_dataset_rejects_unmatched_labels(tmp_path):
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    _write_raster_pair(images, masks, "paired")
    Image.new("RGB", (12, 12), 80).save(images / "missing.png")

    with pytest.raises(dataset.DatasetValidationError, match="without labels"):
        dataset.OilSpillDataset(images, masks, source_name="test raster")


def test_raster_dataset_rejects_all_empty_masks(tmp_path):
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    _write_raster_pair(images, masks, mask_value=0)

    with pytest.raises(dataset.DatasetValidationError, match="masks are empty"):
        dataset.OilSpillDataset(images, masks, source_name="test raster")


def test_raster_dataset_rejects_dimension_mismatch(tmp_path):
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    _write_raster_pair(images, masks)
    Image.new("L", (8, 8), 255).save(masks / "sample.png")

    with pytest.raises(dataset.DatasetValidationError, match="dimensions differ"):
        dataset.OilSpillDataset(images, masks, source_name="test raster")


def test_uav_dataset_rejects_missing_label_instead_of_making_clean_mask(tmp_path):
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    valid = "0 0.1 0.1 0.9 0.1 0.9 0.9\n"
    _write_uav_pair(images, labels, "paired", valid)
    _write_uav_pair(images, labels, "missing", None)

    with pytest.raises(dataset.DatasetValidationError, match="without labels"):
        dataset.UAVOilSpillDataset(images, labels)


@pytest.mark.parametrize(
    "label, message",
    [
        ("1 0.1 0.1 0.9 0.1 0.9 0.9\n", "unsupported class"),
        (
            "0 0.1 0.1 1.6 0.1 0.9 0.9\n",
            "repairable crop bounds",
        ),
        ("0 0.1 0.1 nan 0.1 0.9 0.9\n", "finite values"),
        ("0 0.1 0.1 0.9 0.1\n", "malformed polygon"),
    ],
)
def test_uav_dataset_rejects_malformed_polygons(tmp_path, label, message):
    images = tmp_path / message.replace(" ", "_") / "images"
    labels = tmp_path / message.replace(" ", "_") / "labels"
    _write_uav_pair(images, labels, label=label)

    with pytest.raises(dataset.DatasetValidationError, match=message):
        dataset.UAVOilSpillDataset(images, labels)


def test_uav_dataset_clips_real_crop_augmented_annotations(tmp_path):
    images = tmp_path / "uav_crop" / "images"
    labels = tmp_path / "uav_crop" / "labels"
    label = (
        "0 0.8527769410990231 0.5408242462684805 "
        "0.9273565860719373 0.9446164323771826 "
        "0.0241411828121727 1.1113352392083675 "
        "-0.05038580500843182 0.7075901134939511\n"
        "0 0.9823362958923099 0.509468965203059 "
        "0.5905912751617279 0.6107393966400533 "
        "0.44027843890000895 0.029265955791167055 "
        "0.8320018837014231 -0.0720012807855879\n"
    )
    _write_uav_pair(
        images,
        labels,
        name="1-10-_jpg.rf.003bedd4cb4f233460c13294add8511d",
        label=label,
    )

    source = dataset.UAVOilSpillDataset(images, labels, target_size=32)
    polygons = dataset._read_yolo_polygons(source.pairs[0][1])
    _, mask = source[0]

    assert source.audit["boundary_clipped_polygons"] == 2
    assert all(
        0.0 <= coordinate <= 1.0
        for polygon in polygons
        for point in polygon
        for coordinate in point
    )
    assert int(mask.sum()) > 0


def test_uav_dataset_rejects_polygon_entirely_outside_canvas(tmp_path):
    images = tmp_path / "outside" / "images"
    labels = tmp_path / "outside" / "labels"
    _write_uav_pair(
        images,
        labels,
        label="0 -0.4 0.1 -0.3 0.1 -0.3 0.2 -0.4 0.2\n",
    )

    with pytest.raises(dataset.DatasetValidationError, match="no visible area"):
        dataset.UAVOilSpillDataset(images, labels)


def test_uav_lineages_are_disjoint_and_development_case_isolated():
    class Source:
        def __init__(self, paths):
            self.image_paths = paths

        def __len__(self):
            return len(self.image_paths)

        def __getitem__(self, index):
            return index

    development = next(iter(dataset.UAV_DEVELOPMENT_CASES))
    train = Source(["a.rf.1.jpg", "train-only.rf.2.jpg"])
    validation = Source(["a.rf.3.jpg", "valid-only.rf.4.jpg"])
    test = Source([
        "a.rf.5.jpg",
        "a.rf.6.jpg",
        "test-only.rf.7.jpg",
        f"{development}.rf.9737.jpg",
    ])

    partitions = dataset._uav_lineage_partitions(train, validation, test)

    assert len(partitions["train"]) == 1
    assert len(partitions["validation"]) == 1
    assert len(partitions["test"]) == 2
    assert len(partitions["development"]) == 1
    assert partitions["removed"] == {
        "train": 1, "validation": 1, "test_duplicates": 1
    }


def test_clean_water_dataset_rejects_empty_directory(tmp_path):
    empty = tmp_path / "sea"
    empty.mkdir()

    with pytest.raises(dataset.DatasetValidationError, match="contains no"):
        dataset.CleanWaterDataset(empty)


def test_raster_reader_returns_aligned_binary_tensors(tmp_path):
    images = tmp_path / "raster" / "images"
    masks = tmp_path / "raster" / "masks"
    _write_raster_pair(images, masks)

    image, mask = dataset.OilSpillDataset(
        images, masks, target_size=8, source_name="test raster"
    )[0]

    assert image.shape == (3, 8, 8)
    assert mask.shape == (1, 8, 8)
    assert torch.equal(torch.unique(mask), torch.tensor([1.0]))


def test_uav_reader_rasterizes_valid_oilspill_polygon(tmp_path):
    images = tmp_path / "uav" / "images"
    labels = tmp_path / "uav" / "labels"
    _write_uav_pair(
        images,
        labels,
        label="0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n",
    )

    image, mask = dataset.UAVOilSpillDataset(
        images, labels, target_size=16
    )[0]

    assert image.shape == (3, 16, 16)
    assert mask.shape == (1, 16, 16)
    assert 0 < int(mask.sum()) < mask.numel()


def test_clean_water_reader_always_returns_an_empty_mask(tmp_path):
    sea = tmp_path / "sea"
    sea.mkdir()
    Image.new("RGB", (12, 12), 80).save(sea / "water.jpg")

    image, mask = dataset.CleanWaterDataset(sea, target_size=8)[0]

    assert image.shape == (3, 8, 8)
    assert mask.shape == (1, 8, 8)
    assert int(mask.sum()) == 0


def test_all_public_dataset_handles_are_version_pinned():
    handles = (
        dataset.DEEP_SAR_DATASET,
        dataset.AERIAL_DATASET,
        dataset.UAV_DATASET,
        dataset.CLEAN_WATER_DATASET,
    )
    assert all("/versions/" in handle for handle in handles)


def test_selected_split_rejects_an_all_clean_subset(tmp_path):
    images = tmp_path / "selected" / "images"
    masks = tmp_path / "selected" / "masks"
    _write_raster_pair(images, masks, "oil", mask_value=255)
    _write_raster_pair(images, masks, "clean", mask_value=0)
    source = dataset.OilSpillDataset(
        images, masks, source_name="selected source"
    )
    clean_index = next(
        index for index, flag in enumerate(source.mask_flags) if not flag
    )
    selected = dataset.Subset(source, [clean_index])

    with pytest.raises(dataset.DatasetValidationError, match="no positive"):
        dataset._require_mask_inventory(
            selected, "selected validation", require_positive=True
        )


def test_balanced_loader_runs_complete_preflight_and_preserves_mix(
    monkeypatch, tmp_path
):
    deep_root = tmp_path / "deep"
    for split in ("train", "test"):
        for sensor in dataset.DEEP_SAR_SENSORS:
            for index in range(2):
                _write_raster_pair(
                    deep_root / split / sensor / "image",
                    deep_root / split / sensor / "label",
                    name=f"sample_{index}",
                )

    aerial_root = tmp_path / "aerial"
    for split, count in (("train", 4), ("test", 2)):
        for index in range(count):
            _write_aerial_pair(
                aerial_root / split / "images",
                aerial_root / split / "labels",
                name=f"sample_{index}",
            )

    uav_root = tmp_path / "uav"
    polygon = "0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n"
    for split, count in (("train", 3), ("valid", 2), ("test", 2)):
        for index in range(count):
            _write_uav_pair(
                uav_root / split / "images",
                uav_root / split / "labels",
                name=f"{split}_sample_{index}",
                label=polygon,
            )

    clean_train = tmp_path / "clean" / "train"
    clean_test = tmp_path / "clean" / "test"
    for root in (clean_train, clean_test):
        root.mkdir(parents=True)
        for index in range(2):
            Image.new("RGB", (12, 12), 80).save(root / f"water_{index}.jpg")

    monkeypatch.setattr(dataset, "download_dataset", lambda _data_dir: str(deep_root))
    monkeypatch.setattr(dataset, "download_kaggle_dataset", lambda: str(aerial_root))
    monkeypatch.setattr(dataset, "download_uav_dataset", lambda: str(uav_root))
    monkeypatch.setattr(
        dataset, "clean_water_dirs", lambda: (str(clean_train), str(clean_test))
    )
    monkeypatch.setattr(
        dataset,
        "DEEP_SAR_EXPECTED_COUNTS",
        {(split, sensor): 2
         for split in ("train", "test")
         for sensor in dataset.DEEP_SAR_SENSORS},
    )
    monkeypatch.setattr(dataset, "AERIAL_EXPECTED_COUNTS", {"train": 4, "test": 2})
    monkeypatch.setattr(
        dataset, "UAV_EXPECTED_COUNTS", {"train": 3, "valid": 2, "test": 2}
    )
    monkeypatch.setattr(dataset, "UAV_DEVELOPMENT_CASES", {"test_sample_0"})
    monkeypatch.setattr(
        dataset, "CLEAN_WATER_EXPECTED_COUNTS", {"train": 2, "test": 2}
    )

    result = dataset.get_balanced_data_loaders(
        batch_size=2,
        target_size=8,
        max_train=12,
        neg_frac=0.5,
        synth_frac=0.5,
        max_clean_val=1,
        max_oil_test=2,
        oil_val_per_source=1,
        kg_val_holdout=1,
        seed=42,
    )

    assert len(result["train"].dataset) == 12
    full = dataset.get_balanced_data_loaders(
        max_train=None, batch_size=2, target_size=8, synth_frac=0,
        max_clean_val=1, oil_val_per_source=1, kg_val_holdout=1,
    )
    assert full["info"]["oil_train_sources"] == {"deep_sar": 3, "kaggle": 3, "uav": 3}
    assert full["info"]["training_samples"] == 10
    assert full["info"]["development_training_views"] == 0
    assert {name: len(loader.dataset) for name, loader in full["val_by_source"].items()} == {
        "deep_sar": 1, "aerial": 1, "uav": 2, "clean_water": 1,
    }
    assert {name: len(loader.dataset) for name, loader in full["test_by_source"].items()} == {
        "deep_sar": 4, "aerial": 2, "uav": 1, "clean_water": 2,
    }
    assert result["info"]["n_real_neg"] == 3
    assert result["info"]["n_synth_neg"] == 3
    assert result["info"]["preflight"]["status"] == "passed"
    assert result["info"]["preflight"]["selected"]["train"] == {
        "samples": 12,
        "positive_masks": 6,
        "clean_masks": 6,
    }


def test_sentinel1_mask_selects_only_oil_and_inventory_agrees(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    _write_aerial_pair(images, labels, name="oil")
    _write_aerial_pair(images, labels, name="lookalike")
    Image.new("RGB", (12, 12), (255, 0, 0)).save(labels / "lookalike.png")
    mask = Image.new("RGB", (12, 12))
    for x, color in enumerate([(0, 255, 255), (0, 153, 0), (153, 76, 0), (255, 0, 0)]):
        mask.paste(color, (x, 0, x + 1, 12))
    mask.save(labels / "oil.png")
    source = dataset.KaggleOilSpillDataset(images, labels, target_size=12)
    assert source.mask_flags == (False, True)
    assert source[0][1].sum() == 0
    assert source[1][1].sum() == 12
    assert torch.all(source[1][1][0, :, 0] == 1)


def test_soft_sos_mask_uses_midpoint_and_preserves_binary_legacy():
    mask = Image.new("L", (4, 1))
    mask.putdata([0, 1, 127, 128])
    assert list(dataset._oil_mask(mask).tobytes()) == [0, 0, 0, 255]
    binary = Image.new("L", (2, 1))
    binary.putdata([0, 1])
    assert list(dataset._oil_mask(binary).tobytes()) == [0, 255]
