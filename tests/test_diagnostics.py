r"""Tests for poseidon.diagnostics."""

import pytest
import torch

from azula.denoise import SimpleDenoiser
from azula.noise import VESchedule

from poseidon.data import C, X, Y
from poseidon.diagnostics.generate import generate


class Recorder(torch.nn.Module):
    r"""Creates a backbone predicting a clean state of zeros and recording the noise levels it receives."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.log_sigmas = []

    def forward(self, x_t: torch.Tensor, c_time: torch.Tensor, date: torch.Tensor) -> torch.Tensor:
        r"""Return zeros with the shape of the noisy states."""
        self.log_sigmas.append(c_time.flatten()[0].item())
        return torch.zeros_like(x_t)


@pytest.mark.parametrize("steps", [8, 1])
def test_generate_typical(steps: int) -> None:
    r"""Determines if every step lies between σ = 1e3 and σ = 1e-3, evenly spaced in log σ, training going lower."""

    backbone = Recorder()
    denoiser = SimpleDenoiser(backbone, VESchedule(sigma_min=1e-5, sigma_max=1e3))

    x = generate(denoiser, ["2019-07-15"], steps=steps)
    expected = torch.linspace(3, -3, steps + 1) * torch.log(torch.tensor(10.0))

    assert x.shape == (1, C, Y, X) and torch.isfinite(x).all()
    assert torch.allclose(torch.tensor(backbone.log_sigmas), expected, atol=1e-3)
