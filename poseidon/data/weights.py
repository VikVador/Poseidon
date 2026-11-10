r"""Spatial mask, mesh, coordinates, statistics and loss weights of the northwestern shelf."""

__all__ = [
    "get_coordinates",
    "get_weights_date",
    "get_weights_mask",
    "get_weights_mesh",
    "get_weights_stats",
    "get_weights_loss",
]

import numpy as np
import torch
import xarray as xr

from collections.abc import Sequence
from datetime import date as Date
from torch import Tensor

from poseidon.config import PATH_MASK, PATH_STATS
from poseidon.data import (
    DATASET_REGION,
    DATASET_VARIABLES_OCEAN,
    DATASET_VARIABLES_SURFACE,
    Z,
)


def _prepare(t: Tensor, dim: int, device: torch.device | str | None) -> Tensor:
    r"""Optionally add a batch dimension to a tensor and move it to a device.

    Arguments:
        t      : Tensor to prepare.
        dim    : Use 2 to add a leading batch dimension, 1 otherwise.
        device : Target device, or None to keep the current one.

    Returns:
        t : Prepared tensor.
    """

    if dim not in {1, 2}:
        raise ValueError(f"ERROR - dim must be 1 or 2, got {dim!r}")
    if dim == 2:
        t = t.unsqueeze(0)
    if device is not None:
        t = t.to(device)

    return t


def _mask_dataarray() -> xr.DataArray:
    r"""Load the cleaned land/sea mask of Neptune, cropped to the domain.

    Returns:
        mask : Binary data array (Z, Y, X), with 1 on sea and 0 on land.
    """

    with xr.open_zarr(PATH_MASK) as ds:
        return ds.mask.isel(
            longitude=DATASET_REGION["x"],
            latitude=DATASET_REGION["y"],
            level=DATASET_REGION["z"],
        ).load()


def _encode_sin_cos(values: Tensor) -> Tensor:
    r"""Rescale a coordinate to [0, π] over its range and encode it with sin/cos.

    Arguments:
        values : Coordinate values of any shape (*).

    Returns:
        encoding : Sine and cosine of the rescaled coordinate (2, *).
    """

    angle = torch.pi * (values - values.min()) / (values.max() - values.min())

    return torch.stack([angle.sin(), angle.cos()])


def get_coordinates() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Load the coordinates of the domain.

    Returns:
        latitude  : Latitudes of the grid rows (Y,) [°N].
        longitude : Longitudes of the grid columns (X,) [°E].
        depth     : Depths of the levels (Z,) [m].
    """

    mask = _mask_dataarray()

    return mask.latitude.values, mask.longitude.values, mask.level.values


def get_weights_date(
    dates: Sequence[str],
    *,
    device: torch.device | str | None = None,
) -> Tensor:
    r"""Encode the progress of the year of dates with sin/cos.

    Arguments:
        dates  : Date strings 'YYYY-MM-DD' (B,).
        device : Target device ("cpu" or "cuda").

    Returns:
        date : Sine and cosine of the progress of the year (B, 2).
    """

    progress = torch.tensor([Date.fromisoformat(d).timetuple().tm_yday / 366 for d in dates])
    angle = 2 * torch.pi * progress

    return torch.stack([angle.sin(), angle.cos()], dim=-1).to(device)


def get_weights_mask(
    *,
    dim: int = 1,
    device: torch.device | str | None = None,
) -> Tensor:
    r"""Load the land/sea mask of every channel of a state.

    Arguments:
        dim    : Use 2 to add a leading batch dimension, 1 otherwise.
        device : Target device ("cpu" or "cuda").

    Returns:
        mask : Binary mask (C, Y, X), with 1 on sea and 0 on land.
    """

    mask = torch.as_tensor(_mask_dataarray().values, dtype=torch.float32)
    mask = torch.cat(
        [mask] * len(DATASET_VARIABLES_OCEAN) + [mask[:1]] * len(DATASET_VARIABLES_SURFACE)
    )

    return _prepare(mask, dim, device)


def get_weights_mesh(
    *,
    dim: int = 1,
    device: torch.device | str | None = None,
) -> Tensor:
    r"""Build the sin/cos encoded latitude and longitude of the grid.

    Arguments:
        dim    : Use 2 to add a leading batch dimension, 1 otherwise.
        device : Target device ("cpu" or "cuda").

    Returns:
        mesh : (sin, cos) of the latitude and of the longitude (4, Y, X).
    """

    latitude, longitude, _ = get_coordinates()
    latitude, longitude = torch.meshgrid(
        torch.tensor(latitude, dtype=torch.float32),
        torch.tensor(longitude, dtype=torch.float32),
        indexing="ij",
    )
    mesh = torch.cat([_encode_sin_cos(latitude), _encode_sin_cos(longitude)])

    return _prepare(mesh, dim, device)


def get_weights_stats(
    *,
    dim: int = 1,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Load the standardization statistics of Neptune (1998-2017, log10 for VARIABLES_LOG10) of every channel.

    Arguments:
        dim    : Use 2 to add a leading batch dimension, 1 otherwise.
        device : Target device ("cpu" or "cuda").

    Returns:
        mean : Mean of each channel (C, 1, 1).
        std  : Standard deviation of each channel (C, 1, 1).
    """

    with xr.open_zarr(PATH_STATS) as ds:
        ocean = [
            ds[var].sel(statistic=["mean", "std"]).isel(depth=DATASET_REGION["z"]).values
            for var in DATASET_VARIABLES_OCEAN
        ]
        surface = [
            ds[var].sel(statistic=["mean", "std"]).values[:, None]
            for var in DATASET_VARIABLES_SURFACE
        ]

    stats = torch.as_tensor(np.concatenate(ocean + surface, axis=1), dtype=torch.float32)

    return _prepare(stats[0, :, None, None], dim, device), _prepare(
        stats[1, :, None, None], dim, device
    )


def get_weights_loss(
    kind: str = "level",
    *,
    dim: int = 1,
    device: torch.device | str | None = None,
) -> Tensor:
    r"""Compute the weight of each sea pixel in the loss.

    Arguments:
        kind   : 'level' (every channel counts the same), 'uniform' (every sea pixel counts the same) or 'column'
                 (every water column of a variable counts the same, whatever its depth).
        dim    : Use 2 to add a leading batch dimension, 1 otherwise.
        device : Target device ("cpu" or "cuda").

    Returns:
        weights : Weights (C, Y, X), 0 on land, summing to 1.
    """

    # Security
    assert kind in ("level", "uniform", "column"), (
        f"ERROR - kind must be level, uniform or column, got {kind}."
    )

    mask = get_weights_mask()
    if kind == "uniform":
        return _prepare(mask / mask.sum(), dim, device)

    # The deep levels hold fewer sea pixels, so their pixels weigh more
    weights = mask / mask.sum((-2, -1), keepdim=True) / len(mask)

    # Each ocean variable keeps its share of the loss, spread equally over its water columns, then over their levels,
    # so that a shallow column near the coast counts as much as a deep one
    if kind == "column":
        for v in range(len(DATASET_VARIABLES_OCEAN)):
            block = mask[v * Z : (v + 1) * Z]
            depth = block.sum(0, keepdim=True)
            columns = (depth > 0).sum()
            weights[v * Z : (v + 1) * Z] = block / depth.clamp(min=1) / columns * Z / len(mask)

    return _prepare(weights, dim, device)
