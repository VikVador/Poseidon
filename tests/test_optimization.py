r"""Tests for poseidon.optimization."""

import numpy as np
import torch

from poseidon.optimization import (
    PowerEMA,
    posthoc_coefficients,
    std_to_exponent,
    warmup_inverse_sqrt,
)


def test_warmup_inverse_sqrt_typical() -> None:
    r"""Determines if the learning rate rises linearly, stays constant, then is halved at 4 times the reference."""

    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    scheduler = warmup_inverse_sqrt(
        optimizer, lr_start=1e-5, lr_peak=1e-3, warmup_steps=10, reference_steps=100
    )
    lrs = []
    for _ in range(401):
        lrs.append(scheduler.get_last_lr()[0])
        optimizer.step()
        scheduler.step()

    assert np.isclose(lrs[0], 1e-5)
    assert np.isclose(lrs[10], 1e-3) and np.isclose(lrs[100], 1e-3)
    assert np.isclose(lrs[400], 5e-4)


def test_warmup_inverse_sqrt_edge() -> None:
    r"""Determines if a schedule without warmup starts at its peak."""

    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    scheduler = warmup_inverse_sqrt(
        optimizer, lr_start=0.0, lr_peak=1e-3, warmup_steps=0, reference_steps=1
    )

    assert np.isclose(scheduler.get_last_lr()[0], 1e-3)


def test_std_to_exponent_typical() -> None:
    r"""Determines if the exponents of the two widths of EDM2 are found (Karras et al., 2024, Section 3.1)."""

    gamma = std_to_exponent(np.array([0.05, 0.10]))

    assert np.allclose(gamma, [16.97, 6.94], atol=0.01)


def test_std_to_exponent_edge() -> None:
    r"""Determines if the width given by the exponent found is the width asked for."""

    for std in (0.01, 0.2):
        gamma = std_to_exponent(std)
        assert np.isclose(((gamma + 1) / ((gamma + 2) ** 2 * (gamma + 3))) ** 0.5, std)


def test_power_ema_typical() -> None:
    r"""Determines if an average rebuilt from the snapshots of two widths matches the direct average of a third."""

    torch.manual_seed(0)
    model = torch.nn.Linear(8, 8)
    ema = PowerEMA(model, stds=(0.05, 0.10))
    direct = PowerEMA(model, stds=(0.07,))
    steps, snapshots = [], []

    # The weights follow a random walk, and both widths are saved every 50 updates
    for step in range(1, 1001):
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p))
        ema.update_parameters(model)
        direct.update_parameters(model)
        if step % 50 == 0:
            for std, average in zip(ema.stds, ema.averages, strict=True):
                steps.append((step, std))
                snapshots.append(average.weight.clone())

    coefficients = posthoc_coefficients([s for s, _ in steps], [w for _, w in steps], 1000, 0.07)
    rebuilt = sum(c * w for c, w in zip(coefficients, snapshots, strict=True))
    target = direct.module.weight

    # The rebuilt average must be much closer to the direct one than the two saved widths are to each other
    assert (rebuilt - target).norm() < 0.1 * (
        ema.averages[0].weight - ema.averages[1].weight
    ).norm()


def test_power_ema_edge() -> None:
    r"""Determines if the first update copies the weights, and if a saved width is rebuilt by its own snapshot."""

    model = torch.nn.Linear(4, 4)
    ema = PowerEMA(model, stds=(0.05,))
    with torch.no_grad():
        model.weight.add_(1.0)
    ema.update_parameters(model)

    coefficients = posthoc_coefficients(
        [500, 1000, 500, 1000], [0.05, 0.05, 0.10, 0.10], 1000, 0.10
    )

    assert torch.equal(ema.module.weight, model.weight)
    assert np.allclose(coefficients, [0, 0, 0, 1], atol=1e-6)
