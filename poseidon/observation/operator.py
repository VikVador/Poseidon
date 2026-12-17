r"""Observation operator of an idealized satellite."""

__all__ = [
    "SatelliteObservation",
]

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

from poseidon.data import (
    DATASET_VARIABLES_OCEAN,
    DATASET_VARIABLES_SURFACE,
    VARIABLES_LOG10,
    Z,
)
from poseidon.data.weights import get_weights_mask, get_weights_stats


def _channel(var: str) -> int:
    r"""Find the channel of the surface value of a variable in a state.

    Arguments:
        var : Name of the variable.

    Returns:
        channel : Index of its channel (C,).
    """

    if var in DATASET_VARIABLES_OCEAN:
        return DATASET_VARIABLES_OCEAN.index(var) * Z

    return len(DATASET_VARIABLES_OCEAN) * Z + DATASET_VARIABLES_SURFACE.index(var)


def _coarsen(x: Tensor, mask: Tensor, shape: tuple[int, int]) -> Tensor:
    r"""Interpolate bilinearly the sea values of fields onto a coarser grid spanning the same domain.

    Arguments:
        x     : Fields (B, Y, X).
        mask  : Land/sea mask of the fields (Y, X).
        shape : Shape (H, W) of the coarse grid.

    Returns:
        x : Coarse fields (B, H, W), weighted by the sea fraction of each interpolation, so that land never counts.
    """

    def interpolate(v: Tensor) -> Tensor:
        r"""Interpolate fields (B, Y, X) onto the coarse grid (B, H, W)."""
        return F.interpolate(v[:, None], size=shape, mode="bilinear", align_corners=True)[:, 0]

    return interpolate(x * mask) / interpolate(mask[None]).clamp(min=1e-6)


class SatelliteObservation(nn.Module):
    r"""Creates the observation operator of an idealized satellite, whitened by its error.

    A variable v observed with a bias μ_v and an error σ_v gives y_v = (A_v(x) + μ_v + ε - μ_v) / σ_v, where A_v
    maps its surface values in physical units onto the grid of its satellite product, so that y ~ N(A(x) / σ, I).

    Arguments:
        observations : Bias, error and shape of the grid of each observed variable, e.g. OBSERVATIONS.
        full         : Whether every variable is observed on the grid of the model (y* in the paper).
        statistics   : Mean (C, 1, 1) or (C, Y, X) and standard deviation (C, 1, 1) of the standardization of the
                       observed day, from PoseidonDataset.statistics, the global ones of Neptune if None.
    """

    def __init__(
        self,
        observations: dict[str, dict],
        full: bool = False,
        statistics: tuple[Tensor, Tensor] | None = None,
    ) -> None:
        super().__init__()

        mean, std = get_weights_stats() if statistics is None else statistics
        mask = get_weights_mask()[0]

        self.variables = list(observations)
        self.channels = [_channel(var) for var in self.variables]
        self.shapes = [
            mask.shape if full else tuple(observations[var]["shape"]) for var in self.variables
        ]
        self.errors = [observations[var]["std"] for var in self.variables]
        self.biases = [observations[var]["bias"] for var in self.variables]
        self.register_buffer("mask", mask, persistent=False)
        self.register_buffer("mean", mean[self.channels].float(), persistent=False)
        self.register_buffer("std", std[self.channels].float(), persistent=False)

        # A coarse pixel is observed when most of its interpolation lies on sea
        for i, shape in enumerate(self.shapes):
            sea = _sea_fraction(mask, shape)
            self.register_buffer(
                f"observed_{i}", (sea > 0.5).flatten().nonzero()[:, 0], persistent=False
            )

    def observed(self, i: int) -> Tensor:
        r"""Return the flat indices of the observed pixels of the i-th variable on its grid."""
        return getattr(self, f"observed_{i}")

    def physical(self, x: Tensor, i: int) -> Tensor:
        r"""Extract the surface field of the i-th observed variable in physical units.

        Arguments:
            x : Standardized states (B, C, Y, X).
            i : Index of the observed variable.

        Returns:
            field : Surface field (B, Y, X) in physical units.
        """

        field = x[:, self.channels[i]].float() * self.std[i] + self.mean[i]
        if self.variables[i] in VARIABLES_LOG10:
            field = 10**field - VARIABLES_LOG10[self.variables[i]]

        return field

    def forward(self, x: Tensor) -> Tensor:
        r"""Observe states, without error.

        Arguments:
            x : Standardized states (B, C, Y, X).

        Returns:
            y : Whitened observations A(x) / σ (B, D).
        """

        y = [
            _coarsen(self.physical(x, i), self.mask, shape).flatten(1)[:, self.observed(i)] / error
            for i, (shape, error) in enumerate(zip(self.shapes, self.errors, strict=True))
        ]

        return torch.cat(y, dim=-1)

    def observe(self, x: Tensor) -> Tensor:
        r"""Observe states with the satellite error, the bias being known.

        Arguments:
            x : Standardized states (B, C, Y, X).

        Returns:
            y : Whitened noisy observations (B, D).
        """
        return self(x) + torch.randn(len(x), self.size(), device=x.device)

    def size(self) -> int:
        r"""Return the number of observations D."""
        return sum(len(self.observed(i)) for i in range(len(self.variables)))

    def fields(self, y: Tensor) -> list[Tensor]:
        r"""Put whitened observations back on their grids, in physical units and with their bias.

        Arguments:
            y : Whitened observations (B, D).

        Returns:
            fields : Observed field of each variable (B, H, W), NaN where not observed.
        """

        fields, start = [], 0
        for i, shape in enumerate(self.shapes):
            observed = self.observed(i)
            field = y.new_full((len(y), shape[0] * shape[1]), float("nan"))
            field[:, observed] = (
                y[:, start : start + len(observed)] * self.errors[i] + self.biases[i]
            )
            fields.append(field.unflatten(-1, shape))
            start += len(observed)

        return fields


def _sea_fraction(mask: Tensor, shape: tuple[int, int]) -> Tensor:
    r"""Interpolate the land/sea mask onto a coarser grid.

    Arguments:
        mask  : Land/sea mask (Y, X).
        shape : Shape (H, W) of the coarse grid.

    Returns:
        fraction : Fraction of sea of each coarse pixel (H, W).
    """
    return F.interpolate(mask[None, None], size=shape, mode="bilinear", align_corners=True)[0, 0]
