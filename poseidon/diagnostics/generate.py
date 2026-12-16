r"""Generation of ensembles with the model of the paper."""

import torch

from torch import Tensor
from typing import Optional

# isort: split
from poseidon.config import PATH_UNET
from poseidon.data.mappings import from_tensor_to_progressive_time
from poseidon.data.states import unstandardize
from poseidon.diffusion.backbone import PoseidonBackbone
from poseidon.diffusion.denoiser import PoseidonDenoiser, PoseidonMMPSDenoiser
from poseidon.diffusion.operator import ObservationOperator
from poseidon.diffusion.sampler import LMSSampler
from poseidon.diffusion.schedulers import PoseidonNoiseScheduler

# Architecture of the U-Net of the paper, see experiments/diffusion/configs
CONFIG_UNET = {
    "kernel_size": [1, 3, 3],
    "mod_features": 64,
    "ffn_factor": 1,
    "hid_blocks": [2, 2, 3, 3],
    "hid_channels": [512, 1024, 1024, 2048],
    "checkpointing": False,
}

# Batch, channels, days, latitude and longitude of a state
DIMENSIONS = (1, 129, 1, 128, 256)


def load_denoiser(device: str = "cuda") -> PoseidonDenoiser:
    r"""Loads the denoiser of the paper, frozen."""
    backbone = PoseidonBackbone(config_nn=CONFIG_UNET, dimensions=DIMENSIONS)
    checkpoint = torch.load(PATH_UNET, weights_only=True, map_location="cpu", mmap=True)
    backbone.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    return PoseidonDenoiser(backbone).eval().requires_grad_(False).to(device)


def generate_ensemble(
    denoiser: PoseidonDenoiser,
    date: str,
    members: int,
    batch_size: int,
    operator: Optional[ObservationOperator] = None,
    iterations: int = 1,
    steps: int = 256,
    seed: int = 0,
) -> Tensor:
    r"""Generates an ensemble from the prior, or from the posterior when there are observations.

    Arguments:
        denoiser: Denoiser of the paper.
        date: Day of the ensemble (YYYY-MM-DD), only its day of the year matters.
        members: Number of members.
        batch_size: Number of members generated at once.
        operator: Observation operator, which holds the observations.
        iterations: Number of iterations of the solver of MMPS.
        steps: Number of steps of the sampler.
        seed: Seed of the initial noise.

    Returns:
        members: States in physical units, on the CPU (members, C, Y, X).
    """
    device = next(denoiser.buffers()).device
    generator = torch.Generator().manual_seed(seed)

    model = denoiser
    if operator is not None:
        operator = operator.to(device)
        model = PoseidonMMPSDenoiser(denoiser, operator.y, operator, operator.cov_y, iterations=iterations).to(device)
    sampler = LMSSampler(model, PoseidonNoiseScheduler(sigma_min=1e-4, sigma_max=1e4), order=3)

    _, C, _, Y, X = DIMENSIONS
    day = from_tensor_to_progressive_time(torch.tensor([[int(v) for v in date.split("-")]])).to(device)
    states = []
    for size in torch.arange(members).split(batch_size):
        x1 = torch.randn(len(size), C * Y * X, generator=generator).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            x0 = sampler(x1, day.expand(len(size), 1), steps=steps)
        states.append(unstandardize(x0.float().unflatten(1, (C, Y, X))).cpu())

    return torch.cat(states)
