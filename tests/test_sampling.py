r"""Tests of the batched sampler and of the posterior."""

import torch

from poseidon.diffusion.denoiser import PoseidonMMPSDenoiser
from poseidon.diffusion.sampler import LMSSampler
from poseidon.diffusion.schedulers import PoseidonNoiseScheduler


class GaussianDenoiser(torch.nn.Module):
    r"""Creates the exact denoiser of a Gaussian prior 𝒩(0, Σ)."""

    def __init__(self, covariance):
        super().__init__()
        self.covariance = covariance

    def forward(self, x_t, sigma_t, cond):
        total = self.covariance + torch.diag_embed(sigma_t.square().expand_as(x_t))
        return torch.linalg.solve(total, x_t.unsqueeze(-1)).squeeze(-1) @ self.covariance


def test_posterior_gaussian():
    r"""Determines if the ensemble has the mean and the covariance of the exact posterior of a Gaussian prior."""
    torch.manual_seed(0)
    L = torch.randn(4, 4, dtype=torch.float64)
    covariance, A = L @ L.T / 4 + 0.1 * torch.eye(4), torch.randn(2, 4, dtype=torch.float64)
    y, cov_y = torch.tensor([1.0, -0.5]).double(), torch.tensor([0.1, 0.2]).double()
    gain = covariance @ A.T @ torch.linalg.inv(A @ covariance @ A.T + torch.diag(cov_y))

    denoiser = PoseidonMMPSDenoiser(GaussianDenoiser(covariance), y, lambda x: x @ A.T, cov_y, iterations=2)
    sampler = LMSSampler(denoiser, PoseidonNoiseScheduler(sigma_min=1e-4, sigma_max=1e4), order=3)
    x = sampler(torch.randn(4096, 4).double(), torch.zeros(4096, 1), steps=128)

    assert torch.allclose(x.mean(dim=0), gain @ y, atol=0.06)
    assert torch.allclose(x.T.cov(), covariance - gain @ A @ covariance, atol=0.08)


def test_sampler_batch():
    r"""Determines if a batch gives the same states as its samples one by one."""
    denoiser = GaussianDenoiser(torch.diag(torch.tensor([1.0, 2.0, 0.5]).double()))
    sampler = LMSSampler(denoiser, PoseidonNoiseScheduler(sigma_min=1e-4, sigma_max=1e4), order=3)
    noise = torch.randn(3, 3).double()
    together = sampler(noise, torch.zeros(3, 1), steps=32)
    apart = torch.cat([sampler(x[None], torch.zeros(1, 1), steps=32) for x in noise])
    assert torch.allclose(together, apart)
