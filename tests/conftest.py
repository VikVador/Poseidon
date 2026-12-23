r"""Small synthetic domain shared by the tests, which need neither the simulation nor the model."""

import numpy as np
import pytest
import torch

from poseidon.diagnostics import metrics
from poseidon.diffusion import idealized, operator

Y, X = 24, 32


@pytest.fixture
def domain(monkeypatch):
    r"""Replaces the grid, the mask and the statistics by a sloping seafloor with land in the west."""
    levels = np.clip(np.arange(X) * 2 - 6, 0, 40)
    mask = torch.as_tensor(np.arange(32)[:, None, None] < np.broadcast_to(levels, (Y, X)))
    mask = torch.cat([mask] * 4 + [mask[:1]])
    depth = np.linspace(0.25, 125, 32)
    grid = {
        "latitude": 43.5 + 0.025 * np.arange(Y),
        "longitude": 28.025 + 0.025 * np.arange(X),
        "depth": depth,
        "seafloor": np.where(levels > 0, np.where(levels <= 32, depth[np.clip(levels - 1, 0, 31)], 500), np.nan)
        .repeat(Y)
        .reshape(X, Y)
        .T,
    }
    statistics = torch.arange(129.0)[:, None, None], 1 + torch.arange(129.0)[:, None, None] / 100
    for module in [metrics, idealized, operator]:
        monkeypatch.setattr(module, "load_grid", lambda: grid)
        monkeypatch.setattr(module, "load_mask", lambda: mask)
    for module in [metrics, operator]:
        monkeypatch.setattr(module, "load_statistics", lambda: statistics)
    return grid, mask, statistics
