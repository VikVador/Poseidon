r"""Generation of states from the prior or from the posterior of the diffusion model."""

__all__ = [
    "load_denoiser",
    "generate",
]

import torch

from azula.denoise import KarrasDenoiser
from azula.guidance import MMPSDenoiser
from azula.linalg.covariance import IsotropicCovariance
from azula.sample import zABSampler
from collections.abc import Callable
from omegaconf import OmegaConf
from shaggy.tools import load_config, load_weights
from torch import Tensor

from poseidon.config import PATH_MODELS
from poseidon.data import C, X, Y
from poseidon.model import create_denoiser


def load_denoiser(checkpoint: str, device: torch.device | str | None = None) -> KarrasDenoiser:
    r"""Load a denoiser, frozen, from a checkpoint.

    Arguments:
        checkpoint : Folder of the checkpoint in PATH_MODELS, e.g. 'PRIOR_hc1024_hb16_ps4__ABCD/ema'.
        device     : Target device, the GPU if there is one when None.

    Returns:
        denoiser : Denoiser in evaluation mode, without gradients for its weights.
    """

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    config = OmegaConf.to_container(load_config(PATH_MODELS / checkpoint))
    denoiser = load_weights(
        create_denoiser(**config), PATH_MODELS / checkpoint, device=str(device)
    )

    return denoiser.requires_grad_(False)


def generate(
    denoiser: KarrasDenoiser,
    members: int,
    steps: int = 256,
    batch_size: int = 16,
    y: Tensor | None = None,
    A: Callable[[Tensor], Tensor] | None = None,
    iterations: int = 1,
    order: int = 3,
) -> Tensor:
    r"""Generate states from the prior p(x), or from the posterior p(x | y) with MMPS.

    Arguments:
        denoiser   : Denoiser of the states.
        members    : Number of states to generate.
        steps      : Number of steps of the Adams-Bashforth sampler.
        batch_size : Number of states generated at once.
        y          : Whitened observations (D,), None for the prior.
        A          : Whitened observation operator, (B, C, Y, X) to (B, D), with y ~ N(A(x), I).
        iterations : Number of GMRES iterations of MMPS.
        order      : Order of the Adams-Bashforth sampler.

    Returns:
        x : Standardized states (members, C, Y, X), in float32 on the device of the denoiser.
    """

    # Security
    assert (y is None) == (A is None), "ERROR - y and A are given together, or not at all."

    device = next(denoiser.parameters()).device
    if y is not None:
        denoiser = MMPSDenoiser(
            denoiser, y=y, A=A, cov_y=IsotropicCovariance(1.0), iterations=iterations
        )

    sampler = zABSampler(denoiser, order=order, steps=steps, silent=True)

    states = []
    for start in range(0, members, batch_size):
        x1 = sampler.init((min(batch_size, members - start), C, Y, X), device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            states.append(sampler(x1).float())

    return torch.cat(states)
