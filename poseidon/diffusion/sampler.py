r"""Diffusion samplers.

From:
  | azula library (François Rozet)
  | https://github.com/francois-rozet/azula
"""

import torch
import torch.nn as nn

from abc import abstractmethod
from torch import Tensor

# isort: split
from poseidon.diffusion.denoiser import PoseidonDenoiser
from poseidon.diffusion.schedulers import PoseidonNoiseScheduler
from poseidon.math import gauss_legendre


class Sampler(nn.Module):
    r"""A diffusion sampler template.

    Mathematics:

            xₛ = xₜ - τ (xₜ - d(xₜ)) + σₛ √τ ε

    where τ is determined by the noise schedule.

    Arguments:
        denoiser: A denoiser model d(xₜ) ≈ E[x | xₜ]
        schedule: A noise schedule.
    """

    def __init__(
        self,
        denoiser: PoseidonDenoiser,
        schedule: nn.Module,
    ):
        super().__init__()

        self.denoiser = denoiser
        self.schedule = schedule

    @abstractmethod
    def forward(self, x1: Tensor) -> Tensor:
        r"""
        Arguments:
            x1: Noisy tensor from p(x₁), with shape (*, D).

        Returns:
            Data tensor from p(x₀ | x₁), with shape (*, D).
        """
        pass


class LMSSampler(Sampler):
    r"""Creates a linear multi-step (LMS) sampler.

    References:
        | k-diffusion (Katherine Crowson)
        | https://github.com/crowsonkb/k-diffusion

    Arguments:
        denoiser: A denoiser model d(xₜ) ≈ E[x | xₜ].
        schedule: A noise schedule.
        order: Order of the multi-step method.
        kwargs: Keyword arguments passed to Sampler.
    """

    def __init__(
        self,
        denoiser: PoseidonDenoiser,
        schedule: PoseidonNoiseScheduler,
        order: int = 3,
    ):
        super().__init__(denoiser=denoiser, schedule=schedule)
        self.order = order

    @staticmethod
    def adams_bashforth(t: Tensor, i: int, order: int = 3) -> Tensor:
        r"""Returns the coefficients of the N-th order Adams-Bashforth method.

        Wikipedia:
            https://wikipedia.org/wiki/Linear_multistep_method

        Arguments:
            t: Integration variable, with shape (T).
            i: Integration step.
            order: Method order N.

        Returns:
            Adams-Bashforth coefficients, with shape (N).
        """

        ti = t[i]
        tj = t[i - order : i]
        tk = torch.cat((tj, tj)).unfold(0, order, 1)[:order, 1:]
        tj_tk = tj[..., None] - tk

        # Lagrange basis
        def lj(t):
            return torch.prod((t[..., None, None] - tk) / tj_tk, dim=-1)

        # Adams-Bashforth coefficients
        return gauss_legendre(lj, tj[-1], ti, n=order // 2 + 1)

    @torch.no_grad()
    def forward(self, x1: Tensor, conditioning: Tensor, steps: int = 256) -> Tensor:
        r"""Samples a batch of states.

        Arguments:
            x1: Standard Gaussian noise, (B, D).
            conditioning: Conditioning tensor of each sample, (B, K).
            steps: Number of steps.

        Returns:
            Samples from p(x₀ | x₁), (B, D).
        """
        time = torch.linspace(1, 0, steps + 1, device=x1.device)
        sigmas = self.schedule(time)
        ratio = sigmas.double()
        xt = sigmas[0] * x1

        # Stores N past derivatives for Adams-Bashforth
        derivatives = []

        for s, sigma_t in enumerate(sigmas[:-1]):
            q_t = self.denoiser(xt, sigma_t.expand(len(xt), 1), conditioning)
            derivatives.append((xt - q_t) / sigma_t)
            if len(derivatives) > self.order:
                derivatives.pop(0)

            coefficients = self.adams_bashforth(ratio, s + 1, order=len(derivatives)).to(xt)
            xt = xt + sum(c * d for c, d in zip(coefficients, derivatives))

        return xt
