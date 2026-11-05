r"""Tests for poseidon.observation."""

import pytest
import torch

from poseidon.data import C, X, Y
from poseidon.data.weights import get_weights_mask
from poseidon.observation import OBSERVATIONS, SatelliteObservation
from poseidon.observation.operator import _coarsen, _sea_fraction


def test_coarsen_typical() -> None:
    r"""Determines if a constant field stays constant on the coarse grid, whatever the land around it."""

    mask = (torch.rand(32, 64) > 0.3).float()
    field = torch.full((2, 32, 64), 7.0) * mask - 100 * (1 - mask)

    coarse = _coarsen(field, mask, (8, 16))

    assert coarse.shape == (2, 8, 16)
    observed = _sea_fraction(mask, (8, 16)) > 0.5

    assert torch.allclose(coarse[:, observed], torch.tensor(7.0), atol=1e-4)


@pytest.mark.integration
def test_satellite_observation_typical() -> None:
    r"""Determines if the observations have the expected size, and go back to their grids with their bias."""

    A = SatelliteObservation(OBSERVATIONS)
    x = torch.zeros(2, C, Y, X)
    y = A(x)
    fields = A.fields(y)

    assert y.shape == (2, A.size())
    assert [f.shape[1:] for f in fields] == [tuple(v["shape"]) for v in OBSERVATIONS.values()]
    for i, f in enumerate(fields):
        expected = A.physical(x, i)[:, 0, 0] + A.biases[i]
        assert torch.allclose(f[:, 0, 0].nan_to_num(expected[0].item()), expected, atol=1e-4)


@pytest.mark.integration
def test_satellite_observation_edge() -> None:
    r"""Determines if the full resolution observes every sea pixel of each variable."""

    A = SatelliteObservation(OBSERVATIONS, full=True)
    sea = int(get_weights_mask()[0].sum())

    assert A.size() == len(OBSERVATIONS) * sea
