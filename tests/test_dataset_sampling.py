"""Tests for source-balanced sampling."""

import torch
from torch.utils.data import TensorDataset

from dataset import _source_balanced_subset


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
