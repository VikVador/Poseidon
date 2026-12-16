r"""Tests of the summary of an ensemble."""

import numpy as np
import torch

from scipy.stats import wasserstein_distance

from poseidon.diagnostics import HYPOXIA_THRESHOLDS
from poseidon.diagnostics.metrics import add_bottom, compute_detection, compute_spectra, summarize, wasserstein


def test_wasserstein_scipy():
    r"""Determines if the distance is the one of scipy, for samples of different sizes with ties."""
    a, b = torch.randn(1000).round(decimals=1), 0.5 + 2 * torch.randn(370)
    assert np.isclose(wasserstein(a, b).item(), wasserstein_distance(a.numpy(), b.numpy()), rtol=1e-5)


def test_compute_detection(domain):
    r"""Determines if the counts match a direct computation, at a level and at the seafloor."""
    grid, mask, _ = domain
    generator = torch.Generator().manual_seed(0)
    truth = torch.where(mask[:32], 126 * torch.rand(2, *mask[:32].shape, generator=generator), torch.nan)
    truth[0, 3, 5, 20] = torch.nan
    x = 126 * torch.rand(3, *mask[:32].shape, generator=generator)
    counts = compute_detection(x, truth)
    t = HYPOXIA_THRESHOLDS.index(80.0)

    valid = truth[0, 3].isfinite()
    predicted, positive = x[1, 3] < 80, truth[0, 3] < 63
    assert counts["true_positive"][0, 1, 0, t, 3] == (valid & predicted & positive).sum()
    assert counts["false_positive"][0, 1, 0, t, 3] == (valid & predicted & ~positive).sum()
    assert counts["cells"][0, 0, 3] == valid.sum()
    assert np.array_equal(counts["hypoxic"][t, 3], (((x[:, 3] < 80) & mask[3]).sum(dim=0)).numpy())

    # The seafloor only counts the columns that end inside the 32 levels, all of them on the shelf
    columns = (grid["seafloor"] <= grid["depth"][-1]).sum()
    assert counts["cells"][1, 0, 32] == counts["cells"][1, 1, 32] == columns


def test_add_bottom(domain):
    r"""Determines if the last level is the deepest sea cell of each column."""
    _, mask, _ = domain
    x = torch.arange(32.0)[:, None, None].expand(mask[:32].shape)
    bottom = add_bottom(x)[32]
    levels = mask[:32].sum(dim=0)
    inside = bottom.isfinite()
    assert inside.any() and torch.equal(bottom[inside], levels[inside] - 1.0)


def test_compute_spectra(domain):
    r"""Determines if a wave has its power at its own wavelength."""
    _, mask, _ = domain
    waves = torch.sin(2 * torch.pi * torch.arange(32) / 8).expand(1, *mask.shape)
    wavelengths, spectra = compute_spectra(waves)
    assert spectra.shape == (129, len(wavelengths))
    assert abs(wavelengths[spectra[0].argmax()] - 8 * 1.97) < 4


def test_summarize(domain):
    r"""Determines if the summary hides the land and has the expected shapes."""
    _, mask, _ = domain
    x = torch.rand(4, *mask.shape)
    profiles = {"index": np.array([7, 9]), "row": np.array([3, 4]), "column": np.array([10, 20])}
    summary = summarize(x, truth=x[:2], reference=x[:3], profiles=profiles)
    assert np.array_equal(np.isfinite(summary["mean"]), mask.numpy())
    assert summary["columns"].shape == (2, 4, 4, 32)
    assert summary["wasserstein"].shape == (129,)
    assert summary["true_positive"].shape == (2, 4, 2, 9, 33)
