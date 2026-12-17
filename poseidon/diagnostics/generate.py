r"""Generation of states from the prior or from the posterior of the diffusion model."""

__all__ = [
    "load_denoiser",
    "generate",
]

import torch

from azula.denoise import Denoiser
from azula.guidance import MMPSDenoiser
from azula.linalg.covariance import IsotropicCovariance
from azula.sample import zABSampler
from collections.abc import Callable
from torch import Tensor

from poseidon.config import PATH_MODELS
from poseidon.data import C, X, Y
from poseidon.data.weights import get_weights_date
from poseidon.model import create_denoiser, load_checkpoint, noise_time


def load_denoiser(checkpoint: str, device: torch.device | str | None = None) -> Denoiser:
    r"""Load a denoiser, frozen, from a checkpoint.

    Arguments:
        checkpoint : Folder of the checkpoint in PATH_MODELS, e.g. 'PRIOR_hc1024_hb16_ps4__ABCD/ema'.
        device     : Target device, the GPU if there is one when None.

    Returns:
        denoiser : Denoiser in evaluation mode, without gradients for its weights.
    """

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    config, state = load_checkpoint(PATH_MODELS / checkpoint)
    denoiser = create_denoiser(**config)
    denoiser.load_state_dict(state)

    return denoiser.to(device).eval().requires_grad_(False)


def generate(
    denoiser: Denoiser,
    dates: list[str],
    steps: int = 256,
    batch_size: int = 16,
    y: Tensor | None = None,
    A: Callable[[Tensor], Tensor] | None = None,
    iterations: int = 1,
    order: int = 3,
    sigma_min: float = 1e-3,
) -> Tensor:
    r"""Generate states from the prior p(x | d), or from the posterior p(x | y, d) with MMPS.

    Arguments:
        denoiser    : Denoiser of the states.
        dates       : Date string 'YYYY-MM-DD' of each state to generate, one state per date.
        steps       : Number of steps of the Adams-Bashforth sampler, from pure noise to sigma_min.
        batch_size  : Number of states generated at once.
        y           : Whitened observations (D,), None for the prior.
        A           : Whitened observation operator, (B, C, Y, X) to (B, D), with y ~ N(A(x), I).
        iterations  : Number of GMRES iterations of MMPS.
        order       : Order of the Adams-Bashforth sampler.
        sigma_min   : Noise level at which the sampler ends and the clean-state prediction is returned [-].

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

    # Below sigma_min the sampler draws horizontal stripes along the coasts: all its steps are spent above it
    t_min = noise_time(denoiser.schedule, torch.tensor(sigma_min, dtype=torch.float64)).item()
    sampler = zABSampler(denoiser, order=order, start=1.0, stop=t_min, steps=steps, silent=True)

    states = []
    for start in range(0, len(dates), batch_size):
        date = get_weights_date(dates[start : start + batch_size], device=device)
        x1 = sampler.init((len(date), C, Y, X), device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            x_min = sampler(x1, date=date)
            t = torch.tensor(t_min, device=device)
            states.append(denoiser(x_min, t, date=date).mean.float())

    return torch.cat(states)
