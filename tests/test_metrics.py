r"""Tests for poseidon.diagnostics.metrics."""

import torch

from poseidon.diagnostics.metrics import ensemble_scores, hypoxia_counts, wasserstein


def test_ensemble_scores_typical() -> None:
    r"""Determines if the skill and spread of an ensemble scattered around the truth match its scatter."""

    torch.manual_seed(0)
    x = torch.zeros(2, 32, 32)
    ensemble = x + torch.randn(256, 2, 32, 32)
    mask = torch.ones(2, 32, 32)

    mse, variance = ensemble_scores(x, ensemble, mask)

    assert torch.allclose(variance, torch.ones(2), atol=0.02)
    assert torch.allclose(mse, torch.full((2,), 1 / 256), atol=0.002)


def test_ensemble_scores_edge() -> None:
    r"""Determines if the land never counts in the scores, whatever its values."""

    x = torch.zeros(1, 4, 4)
    ensemble = torch.zeros(8, 1, 4, 4)
    ensemble[:, :, 0] = 1e6
    mask = torch.ones(1, 4, 4)
    mask[:, 0] = 0

    mse, variance = ensemble_scores(x, ensemble, mask)

    assert mse.item() == 0.0 and variance.item() == 0.0


def test_hypoxia_counts_typical() -> None:
    r"""Determines if the members finding the true hypoxic voxels are counted as true positives."""

    x = torch.full((2, 4, 4), 200.0)
    x[1, 0, 0] = 10.0
    ensemble = x.expand(3, -1, -1, -1).clone()
    ensemble[0, 0, 1, 1] = 10.0
    mask = torch.ones(2, 4, 4)

    counts, detected, truth = hypoxia_counts(x, ensemble, mask, [63.0])

    assert counts[0, 1].tolist() == [3, 0, 0, 3 * 15]
    assert counts[0, 0].tolist() == [0, 1, 0, 3 * 16 - 1]
    assert truth[0, 0, 0] and detected[0, 0, 0] == 1.0 and detected[0, 1, 1] == 1 / 3


def test_wasserstein_edge() -> None:
    r"""Determines if the distance between two shifted distributions is their shift, and 0 to themselves."""

    torch.manual_seed(0)
    x = torch.randn(16, 1, 8, 8)
    mask = torch.ones(1, 8, 8)

    assert wasserstein(x, x, mask).item() == 0.0
    assert abs(wasserstein(x + 2.0, x, mask).item() - 2.0) < 1e-5
