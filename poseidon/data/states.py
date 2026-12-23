r"""Days of the simulation, its grid and the statistics of the paper, for the diagnostics."""

import json
import numpy as np
import torch
import xarray as xr

from functools import lru_cache
from torch import Tensor
from typing import Dict, Sequence, Tuple

# isort: split
from poseidon.config import PATH_MASK_B, PATH_STAT, PATH_STATES
from poseidon.data.const import DATASET_REGION, DATASET_VARIABLES_OCEAN
from poseidon.data.mask import generate_trajectory_mask

# Index of the first channel of each variable in a state (C, Y, X), 32 levels per variable but the sea surface height
CHANNELS = {"DOX": 0, "CHL": 32, "vosaline": 64, "votemper": 96, "ssh": 128}

# The arrays hold log10(CHL + 1e-5), the model of the paper works on CHL
CHL_OFFSET = 1e-5


@lru_cache
def load_dates() -> Dict[str, Tuple[str, int]]:
    r"""Lists the available days of the simulation, as {date: (split, index)}."""
    dates = {}
    for split in ["training", "validation", "test"]:
        for i, date in enumerate(json.loads((PATH_STATES / f"{split}.json").read_text())):
            dates[date] = (split, i)
    return dates


@lru_cache
def load_statistics() -> Tuple[Tensor, Tensor]:
    r"""Loads the mean and the standard deviation of each channel used to train the model of the paper, (C, 1, 1)."""
    ds = xr.open_zarr(PATH_STAT).isel(level=DATASET_REGION["level"])
    statistics = []
    for name in ["mean", "std"]:
        values = ds.sel(statistic=name)
        values = [values[var].values for var in DATASET_VARIABLES_OCEAN] + [values["ssh"].values[:1]]
        statistics.append(torch.as_tensor(np.concatenate(values), dtype=torch.float32)[:, None, None])
    return tuple(statistics)


@lru_cache
def load_mask() -> Tensor:
    r"""Loads the mask of the sea of each channel, (C, Y, X)."""
    return generate_trajectory_mask(trajectory_size=1)[0, :, 0].bool()


@lru_cache
def load_grid() -> Dict[str, np.ndarray]:
    r"""Loads the latitude (Y), the longitude (X), the depth (32) and the depth of the seafloor (Y, X), NaN on land."""
    ds = xr.open_zarr(PATH_MASK_B)
    region = {axis: DATASET_REGION[axis] for axis in ["latitude", "longitude"]}
    sea = ds["mask"].isel(**region).transpose("level", "latitude", "longitude").values > 0
    depth = ds.level.values

    # The seafloor is at the depth of the deepest sea cell, among the 59 levels of the simulation
    bottom = np.where(sea.any(axis=0), depth[np.maximum(sea.sum(axis=0) - 1, 0)], np.nan)

    return {
        "latitude": ds.latitude.values[region["latitude"]],
        "longitude": ds.longitude.values[region["longitude"]],
        "depth": depth[DATASET_REGION["level"]],
        "seafloor": bottom.astype(np.float32),
    }


def standardize(x: Tensor) -> Tensor:
    r"""Standardizes states in physical units, (*, C, Y, X)."""
    mean, std = load_statistics()
    return (x - mean.to(x)) / std.to(x)


def unstandardize(x: Tensor) -> Tensor:
    r"""Converts standardized states to physical units, (*, C, Y, X)."""
    mean, std = load_statistics()
    return x * std.to(x) + mean.to(x)


def load_states(dates: Sequence[str]) -> Tensor:
    r"""Loads days of the simulation in physical units, NaN on land and where a value is aberrant.

    Arguments:
        dates: Dates to load (YYYY-MM-DD).

    Returns:
        states: (len(dates), C, Y, X).
    """
    states = []
    for date in dates:
        split, i = load_dates()[date]
        states.append(np.array(np.load(PATH_STATES / f"{split}.npy", mmap_mode="r")[i]))
    states = torch.as_tensor(np.stack(states))
    chl = slice(CHANNELS["CHL"], CHANNELS["CHL"] + 32)
    states[:, chl] = 10 ** states[:, chl] - CHL_OFFSET
    return states
