r"""Tests for poseidon.data."""

import pytest
import torch

from poseidon.data import DATASET_DATES_EXCLUDED, C, X, Y
from poseidon.data.dataset import PoseidonDataset, get_dates, untransform


def test_untransform_typical() -> None:
    r"""Determines if the chlorophyll alone comes back from log10, the other variables being unchanged."""

    x = torch.zeros(C, 2, 2)
    out = untransform(x)

    assert torch.allclose(out[32:64], torch.full((32, 2, 2), 1 - 1e-5))
    assert torch.equal(out[:32], x[:32]) and torch.equal(out[64:], x[64:])


def test_get_dates_edge() -> None:
    r"""Determines if the excluded days are left out of the splits."""

    dates = get_dates("training") + get_dates("validation") + get_dates("test")

    assert not set(DATASET_DATES_EXCLUDED) & set(dates)
    assert len(dates) == len(set(dates))


@pytest.mark.integration
def test_dataset_typical() -> None:
    r"""Determines if a state is standardized, 0 on land, and comes back to physical units."""

    dataset = PoseidonDataset("validation")
    x, date = dataset[0]
    raw = PoseidonDataset("validation", standardized=False, fill_with_nans=True)[0][0]
    sea = dataset.mask.bool()

    assert x.shape == (C, Y, X) and date == "2018-01-01"
    assert torch.all(x[~sea] == 0) and not torch.isnan(x).any()
    assert torch.allclose(dataset.standardize(raw)[sea], x[sea])
