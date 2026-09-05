"""Tests for source-balanced sampling."""

import pytest
import torch
from torch.utils.data import TensorDataset

from dataset import DatasetValidationError, _sample_exact, _source_balanced_subset


def _dataset(length):
    return TensorDataset(torch.arange(length))


def test_source_balancing_prevents_largest_source_from_dominating():
    subset, counts = _source_balanced_subset(
        [_dataset(100), _dataset(1_000), _dataset(10_000)],
        total=90,
        seed=42,
    )
    assert len(subset) == 90
    assert counts == [30, 30, 30]


def test_source_balancing_redistributes_unavailable_quota():
    subset, counts = _source_balanced_subset(
        [_dataset(5), _dataset(100), _dataset(100)], total=60, seed=42
    )
    assert len(subset) == 60
    assert counts[0] == 5
    assert counts[1] + counts[2] == 55
    assert abs(counts[1] - counts[2]) <= 1


def test_source_balancing_rejects_any_required_empty_source():
    with pytest.raises(DatasetValidationError, match="aerial"):
        _source_balanced_subset(
            [_dataset(10), _dataset(0), _dataset(10)],
            total=9,
            seed=42,
            source_names=("Deep-SAR", "aerial", "UAV"),
        )


def test_source_balancing_requires_room_for_every_source():
    with pytest.raises(DatasetValidationError, match="at least 3"):
        _source_balanced_subset(
            [_dataset(10), _dataset(10), _dataset(10)], total=2, seed=42
        )


def test_exact_sampling_preserves_requested_mix_when_oversampling():
    sampled = _sample_exact(_dataset(3), n=8, seed=42)
    assert len(sampled) == 8
    assert set(sampled.indices) == {0, 1, 2}
