r"""Tools for handling masks."""

import torch
import xarray as xr

from pathlib import Path
from torch import Tensor
from typing import Dict

# isort: split
from poseidon.config import PATH_MASK_B
from poseidon.data.const import DATASET_REGION, DATASET_VARIABLES_OCEAN


def generate_trajectory_mask(
    trajectory_size: int,
    path: Path = PATH_MASK_B,
    region: Dict[str, slice] = DATASET_REGION,
) -> Tensor:
    r"""Creates the trajectory mask, 1 in the sea and 0 on land and below the seafloor.

    Arguments:
        trajectory_size: Trajectory dimension (T).
        path: Path to the mask of the Black Sea.
        region: Region on which the data is defined.

    Returns:
        mask: (1, C, T, X, Y).
    """

    mask = xr.open_zarr(path)["mask"].isel(**region).transpose("level", "latitude", "longitude")
    mask = torch.as_tensor(mask.load().data.copy(), dtype=torch.float32)

    # Same mask for the variables of the water column, level 0 for the sea surface height
    mask = torch.cat([mask] * len(DATASET_VARIABLES_OCEAN) + [mask[:1]], dim=0)

    return mask.unsqueeze(1).repeat(1, trajectory_size, 1, 1).unsqueeze(0)
