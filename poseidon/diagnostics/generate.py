r"""Generation of states from the prior or from the posterior of the diffusion model."""

__all__ = [
    "load_denoiser",
    "generate",
]

import torch

from azula.denoise import KarrasDenoiser
from azula.guidance import MMPSDenoiser
from azula.linalg.covariance import IsotropicCovariance
from azula.sample import DDIMSampler, PCSampler, zABSampler
from collections.abc import Callable
from omegaconf import OmegaConf
from shaggy.tools import load_config, load_weights
from torch import Tensor

from poseidon.config import PATH_MODELS
from poseidon.data import C, X, Y
from poseidon.data.weights import get_weights_date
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
    dates: list[str],
    steps: int = 256,
    batch_size: int = 16,
    y: Tensor | None = None,
    A: Callable[[Tensor], Tensor] | None = None,
    iterations: int = 1,
    order: int = 3,
    eta: float = 0.0,
    corrections: int = 0,
    delta: float = 0.01,
) -> Tensor:
    r"""Generate states from the prior p(x | d), or from the posterior p(x | y, d) with MMPS.

    Arguments:
        denoiser    : Denoiser of the states.
        dates       : Date string 'YYYY-MM-DD' of each state to generate, one state per date.
        steps       : Number of steps of the Adams-Bashforth sampler.
        batch_size  : Number of states generated at once.
        y           : Whitened observations (D,), None for the prior.
        A           : Whitened observation operator, (B, C, Y, X) to (B, D), with y ~ N(A(x), I).
        iterations  : Number of GMRES iterations of MMPS.
        order       : Order of the Adams-Bashforth sampler.
        eta         : Stochasticity of the DDIM sampler used instead when positive, 1 for DDPM.
        corrections : Langevin corrections per step of the predictor-corrector sampler, used instead if positive.
        delta       : Amplitude of the corrections, in [0, 1].

    Returns:
        x : Standardized states (len(dates), C, Y, X), in float32 on the device of the denoiser.
    """

    # Security
    assert (y is None) == (A is None), "ERROR - y and A are given together, or not at all."

    device = next(denoiser.parameters()).device
    if y is not None:
        denoiser = MMPSDenoiser(
            denoiser, y=y, A=A, cov_y=IsotropicCovariance(1.0), iterations=iterations
        )

    # The deterministic multistep sampler of the paper, or a stochastic one that corrects the errors of the denoiser
    if corrections > 0:
        sampler = PCSampler(
            denoiser, corrections=corrections, delta=delta, steps=steps, silent=True
        )
    elif eta > 0:
        sampler = DDIMSampler(denoiser, eta=eta, steps=steps, silent=True)
    else:
        sampler = zABSampler(denoiser, order=order, steps=steps, silent=True)

    states = []
    for start in range(0, len(dates), batch_size):
        date = get_weights_date(dates[start : start + batch_size], device=device)
        x1 = sampler.init((len(date), C, Y, X), device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            states.append(sampler(x1, date=date).float())

    return torch.cat(states)
