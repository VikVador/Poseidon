r"""Tests for poseidon.data."""

import numpy as np
import pytest
import torch

from pathlib import Path

from poseidon.data import DATASET_DATES_EXCLUDED, C, X, Y, Z
from poseidon.data.dataset import PoseidonDataset, get_dates, untransform
from poseidon.data.tools import compute_daily_statistics, create_array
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


def test_create_array_typical(tmp_path: Path) -> None:
    r"""Determines if an array of the right shape and type is created."""

    create_array(tmp_path / "states.npy", (3, 2))
    array = np.load(tmp_path / "states.npy", mmap_mode="r")

    assert array.shape == (3, 2) and array.dtype == np.float32


def test_create_array_edge(tmp_path: Path) -> None:
    r"""Determines if an existing array is refused and left untouched."""

    path = tmp_path / "states.npy"
    np.save(path, np.ones((3, 2), dtype=np.float32))
    before = path.read_bytes()

    with pytest.raises(FileExistsError):
        create_array(path, (3, 2))
    assert path.read_bytes() == before


def test_compute_daily_statistics_typical() -> None:
    r"""Determines if the statistics match NumPy on the valid values, with a circular window."""

    rng = np.random.default_rng(0)
    values = rng.normal(5.0, 2.0, size=(10, 6, 1, 2, 2))
    values[:3, 0, 0, 0, 0] = np.nan
    valid = ~np.isnan(values)
    x = np.nan_to_num(values)
    sea = np.ones((1, 2, 2), dtype=bool)
    moments = valid.sum(0), x.sum(0), (x**2).sum(0)

    mean, std = compute_daily_statistics(*moments, sea, window=1)
    window = values[:, [5, 0, 1]].reshape(-1, 2, 2)

    assert np.allclose(mean[0, 0], np.nanmean(window, 0))
    assert np.isclose(std[0, 0], np.sqrt(np.nanvar(window, 0).mean()))


def test_compute_daily_statistics_edge() -> None:
    r"""Determines if a pixel never valid takes the mean of its level, and the land stays at 0."""

    count = np.ones((4, 1, 1, 3))
    count[..., 0] = 0
    total = 7.0 * count
    sea = np.array([[[True, True, False]]])

    mean, _ = compute_daily_statistics(count, total, total * 7.0, sea, window=1)

    assert np.allclose(mean[:, 0, 0], [7.0, 7.0, 0.0])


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
