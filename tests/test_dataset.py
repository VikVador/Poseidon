r"""Tests for poseidon.data."""

import pytest
import torch

from poseidon.data import DATASET_DATES_EXCLUDED, C, X, Y, Z
from poseidon.data.dataset import PoseidonDataset, get_dates, untransform
from poseidon.data.weights import get_weights_date, get_weights_loss, get_weights_mask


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
    assert torch.allclose(dataset.standardize(raw, date)[sea], x[sea])


def test_get_weights_date_typical() -> None:
    r"""Determines if the dates are encoded on the unit circle, half a year apart being opposite."""

    date = get_weights_date(["2019-01-01", "2019-07-02"])

    assert date.shape == (2, 2)
    assert torch.allclose(date.norm(dim=-1), torch.ones(2))
    assert torch.allclose(date[0], -date[1], atol=0.02)


def test_get_weights_date_edge() -> None:
    r"""Determines if the last day of a leap year stays just before the first day of the next one."""

    last, first = get_weights_date(["2020-12-31", "2021-01-01"])

    assert torch.allclose(last, torch.tensor([0.0, 1.0]), atol=1e-6)
    assert (last - first).norm() < 0.02


@pytest.mark.integration
def test_get_weights_loss_typical() -> None:
    r"""Determines if every weighting sums to 1, is 0 on land, and gives the same weight to every water column."""

    mask = get_weights_mask()
    for kind in ("level", "uniform", "column"):
        weights = get_weights_loss(kind)
        assert torch.isclose(weights.sum(), torch.tensor(1.0))
        assert torch.all(weights[mask == 0] == 0)

    # Column weighting: the columns of the first ocean variable all hold the same total weight
    columns = get_weights_loss("column")[:Z].sum(0)
    values = columns[mask[0] > 0]
    assert torch.allclose(values, values[0])
