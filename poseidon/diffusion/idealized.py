r"""Idealized observations, drawn from the simulation with the grid and the noise of the satellite products."""

import numpy as np
import torch

from torch import Tensor
from typing import Dict, List

# isort: split
from poseidon.data.states import CHANNELS, load_grid, load_mask
from poseidon.diffusion.operator import footprint

# fmt: off
#
# Pixel size [°], bias and standard deviation [physical units] of the observations, from the quality documents of the
# products (chlorophyll, temperature, sea surface height: Copernicus Marine; salinity: Barcelona Expert Center)
IDEALIZED = {
    "CHL"      : {"size": 0.0250, "bias":  0.05, "sigma": 0.47},   # [mg/m³]
    "vosaline" : {"size": 0.2500, "bias": -0.21, "sigma": 0.58},   # [psu]
    "votemper" : {"size": 0.0500, "bias":  0.18, "sigma": 0.47},   # [°C]
    "ssh"      : {"size": 0.0625, "bias":  0.00, "sigma": 0.042},  # [m]
}
# fmt: on


def draw_observations(x: Tensor, high_resolution: bool, generator: torch.Generator) -> List[Dict]:
    r"""Draws idealized observations of the surface of a state.

    Arguments:
        x: State in physical units, (C, Y, X).
        high_resolution: Whether every variable is observed on the grid of the simulation (y*) rather than on the grid
            of its product (y).
        generator: Random generator of the noise, on the CPU.

    Returns:
        observations: One entry per variable, see ObservationOperator.
    """
    grid, mask = load_grid(), load_mask().numpy()
    half = 0.0125
    observations = []

    for var, product in IDEALIZED.items():
        channel, size = CHANNELS[var], 0.025 if high_resolution else product["size"]

        # Regular pixels covering the domain, from its south-west corner
        axes = [
            np.arange(axis[0] - half + size / 2, axis[-1] + half + size / 2 - 1e-4, size)
            for axis in (grid["latitude"].astype(np.float64), grid["longitude"].astype(np.float64))
        ]
        lat, lon = (axis.ravel() for axis in np.meshgrid(*axes, indexing="ij"))

        # An aberrant value of the simulation is not observed
        field = x[channel].numpy()
        row, cell, weight, keep = footprint(lat, lon, size, mask[channel] & np.isfinite(field))
        values = np.bincount(row, weights=field.ravel()[cell] * weight, minlength=keep.sum())
        noise = torch.randn(len(values), generator=generator).numpy()

        observations.append({
            "variable": var,
            "lat": lat[keep],
            "lon": lon[keep],
            "size": size,
            "values": (values + product["bias"] + product["sigma"] * noise).astype(np.float32),
            "bias": product["bias"],
            "sigma": product["sigma"],
        })

    return observations
