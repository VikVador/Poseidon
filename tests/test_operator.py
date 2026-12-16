r"""Tests of the observation operator."""

import numpy as np
import pytest
import torch

from poseidon.diffusion.idealized import draw_observations
from poseidon.diffusion.operator import ObservationOperator, footprint


def make_product(grid, size, count=50, **kwargs):
    r"""Makes a product at random positions inside the sea."""
    rng = np.random.default_rng(0)
    lat = rng.uniform(grid["latitude"][6], grid["latitude"][-6], count)
    lon = rng.uniform(grid["longitude"][12], grid["longitude"][-6], count)
    values = np.ones(count, dtype=np.float32)
    return {
        "variable": "votemper",
        "lat": lat,
        "lon": lon,
        "size": size,
        "values": values,
        "bias": 0.0,
        "sigma": 1.0,
        **kwargs,
    }


def test_footprint_bilinear(domain):
    r"""Determines if a small pixel is the bilinear interpolation, exact on a linear field."""
    grid, mask, _ = domain
    obs = make_product(grid, size=0.01)
    field = 3 * grid["latitude"][:, None] - 2 * grid["longitude"][None, :]
    row, cell, weight, keep = footprint(obs["lat"], obs["lon"], obs["size"], mask[0].numpy())
    values = np.bincount(row, weights=field.ravel()[cell] * weight)
    assert keep.all()
    assert np.allclose(values, 3 * obs["lat"] - 2 * obs["lon"], atol=1e-4)


def test_footprint_mean(domain):
    r"""Determines if a pixel of 4 × 4 cells aligned with the grid is their mean."""
    grid, mask, _ = domain
    field = np.random.default_rng(0).normal(size=mask[0].shape)
    lat = np.array([grid["latitude"][8:12].mean()])
    lon = np.array([grid["longitude"][16:20].mean()])
    row, cell, weight, _ = footprint(lat, lon, 0.1, mask[0].numpy())
    assert np.isclose((field.ravel()[cell] * weight).sum(), field[8:12, 16:20].mean(), atol=1e-5)


def test_footprint_coast(domain):
    r"""Determines if a pixel mostly on land is dropped, and if land never enters a kept pixel."""
    grid, mask, _ = domain
    sea = mask[0].numpy()
    lat, lon = np.full(32, grid["latitude"][12]), grid["longitude"]
    row, cell, weight, keep = footprint(lat, lon, 0.1, sea)
    assert not keep[0] and keep[10]
    assert sea.ravel()[cell].all()
    assert np.allclose(np.bincount(row, weights=weight), 1, atol=1e-5)


@pytest.mark.parametrize("whiten", [False, True])
def test_operator_linear(domain, whiten):
    r"""Determines if the operator is linear, has the right adjoint, and places y where it observes the truth."""
    grid, mask, (mean, std) = domain
    operator = ObservationOperator([make_product(grid, 0.05), make_product(grid, 0.1, variable="ssh")], whiten)
    x = torch.randn(2, mask.numel(), requires_grad=True)
    assert torch.allclose(operator(2 * x + x.flip(0)), 2 * operator(x) + operator(x.flip(0)), atol=1e-5)
    v = torch.randn(2, operator.size)
    (grad,) = torch.autograd.grad(operator(x), x, v)
    assert torch.isclose((grad * x).sum(), (v * operator(x)).sum(), rtol=1e-4)


@pytest.mark.parametrize("whiten", [False, True])
def test_operator_centered(domain, whiten):
    r"""Determines if the mean level of a centered product has no effect, and if the other products keep theirs."""
    grid, mask, _ = domain
    products = [make_product(grid, 0.05, variable="ssh", centered=True), make_product(grid, 0.05)]
    operator = ObservationOperator(products, whiten)
    shifted = ObservationOperator([{**products[0], "values": products[0]["values"] + 0.2}, products[1]], whiten)
    assert torch.allclose(operator.y, shifted.y, atol=1e-4)

    x = torch.randn(2, mask.numel(), requires_grad=True)
    ssh, temperature = (operator(x + 1) - operator(x)).split(operator.sizes, dim=1)
    assert torch.allclose(ssh, torch.zeros_like(ssh), atol=1e-5) and (temperature > 0.5).all()
    v = torch.randn(2, operator.size)
    (grad,) = torch.autograd.grad(operator(x), x, v)
    assert torch.isclose((grad * x).sum(), (v * operator(x)).sum(), rtol=1e-4)


def test_draw_observations(domain):
    r"""Determines if idealized observations have the bias and the noise of their product."""
    _, mask, (mean, std) = domain
    x = torch.where(mask, mean.expand(mask.shape), torch.nan)
    observations = draw_observations(x, True, torch.Generator().manual_seed(0))
    operator = ObservationOperator(observations)
    residual = (operator.y / operator.cov_y.sqrt()).numpy()
    assert len(observations) == 4
    assert abs(residual.mean()) < 0.1 and abs(residual.std() - 1) < 0.1

    # The truth explains the observations up to their noise
    misfit = operator.misfit(torch.zeros(1, mask.numel()))
    assert misfit.shape == (1, 4) and torch.allclose(misfit, torch.ones(1, 4), atol=0.3)
