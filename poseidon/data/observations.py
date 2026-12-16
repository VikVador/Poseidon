r"""Real observations of the shelf: satellite products and in situ profiles, in the units of the simulation."""

import numpy as np
import xarray as xr

from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple, Union

# isort: split
from poseidon.config import PATH_OBS, PATH_OBSERVATIONS_SATELLITE
from poseidon.data.states import load_grid

PATH_PROFILES = PATH_OBS / "insitu_profiles_2018_2022_shelf.npz"

# Name of each variable in the paths of the products
PRODUCTS = {"CHL": "chlorophyll", "vosaline": "salinity", "votemper": "temperature", "ssh": "sea_surface_height"}

# fmt: off
#
# Bias (satellite minus in situ) and standard deviation of the error, from the documentation of each product
SATELLITE_NOISE = {
    "CHL":      {"L3": ( 0.05, 0.47),  "L4": ( 0.05, 0.47)},  # [mg/m³]
    "vosaline": {"L3": (-0.21, 0.58),  "L4": (-0.19, 0.52)},  # [psu]
    "votemper": {"L3": ( 0.18, 0.47),  "L4": ( 0.20, 0.46)},  # [°C]
    "ssh":      {"L3": ( 0.00, 0.026), "L4": ( 0.00, 0.042)}, # [m]
}

# Values out of these bounds are aberrant
SATELLITE_BOUNDS = {"CHL": (0, 100), "vosaline": (0, 39.9), "votemper": (-2, 35), "ssh": (-2, 2)}
# fmt: on

# The files hold mmol/m³, Copernicus and the simulation mg/m³ (molar mass of chlorophyll-a [g/mol])
CHL_MOLAR_MASS = 893.5

# Mean satellite height above the geoid minus mean height of the simulation, for each month of 1998-2017 [m]
# (see scripts/compute_sea_level_reference.py)
SSH_REFERENCE = (0.232, 0.201, 0.180, 0.169, 0.182, 0.207, 0.228, 0.255, 0.264, 0.275, 0.268, 0.262)

# Distance between two measurements of an altimeter [km]
ALTIMETER_SPACING = 7.0


@lru_cache
def open_satellite(path: Path) -> xr.Dataset:
    r"""Opens a satellite product lazily, once per process."""
    return xr.open_zarr(path)


def average_per_cell(lat: np.ndarray, lon: np.ndarray, values: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Averages observations finer than the simulation over each of its cells, (N,) to (M,) with M cells observed."""
    grid = load_grid()
    size = grid["latitude"][1] - grid["latitude"][0]
    shape = (grid["latitude"].size, grid["longitude"].size)
    row = np.rint((lat - grid["latitude"][0]) / size).astype(int)
    column = np.rint((lon - grid["longitude"][0]) / size).astype(int)
    inside = (row >= 0) & (row < shape[0]) & (column >= 0) & (column < shape[1])
    cell = np.ravel_multi_index((row[inside], column[inside]), shape)
    cells, inverse = np.unique(cell, return_inverse=True)
    mean = np.bincount(inverse, values[inside], cells.size) / np.bincount(inverse, minlength=cells.size)
    row, column = np.unravel_index(cells, shape)
    return grid["latitude"][row], grid["longitude"][column], mean


def load_satellite(date: str, variable: str, level: str) -> Dict[str, Union[str, float, np.ndarray]]:
    r"""Loads the satellite observations of a day over the shelf, in the units of the simulation.

    Arguments:
        date: Date (YYYY-MM-DD).
        variable: Either CHL, vosaline, votemper or ssh.
        level: Processing level of the product, L3 (with gaps) or L4 (without gaps).

    Returns:
        The `variable`, the positions `lat`, `lon` [°] and the `values` of the N observations (empty when there is none
        that day), the `size` of a pixel [°], the `bias` and the standard deviation `sigma` of the observations, and
        whether they are `centered`.
    """
    ds = open_satellite(PATH_OBSERVATIONS_SATELLITE["shelf"][PRODUCTS[variable]][level])
    index = np.flatnonzero(ds.time.values.astype("datetime64[D]") == np.datetime64(date))

    if "latitude" in ds.dims:
        lat, lon = ds.latitude.values, ds.longitude.values
        size = float(np.mean([np.median(np.diff(lat)), np.median(np.diff(lon))]))
        lat, lon = (axis.ravel() for axis in np.meshgrid(lat, lon, indexing="ij"))

        # Some days are stored twice, with the same values
        values = ds[variable].isel(time=index[:1]).values.ravel()
        lat, lon = lat[: values.size], lon[: values.size]
    else:
        # Points along the tracks of the altimeters, sorted in time
        track = ds.isel(time=slice(index.min(), index.max() + 1) if index.size else slice(0, 0))
        lat, lon, values = track.latitude.values, track.longitude.values, track.adt.values
        size = ALTIMETER_SPACING / 111.2

    if variable == "CHL":
        values = values * CHL_MOLAR_MASS
    if variable == "ssh":
        values = values - SSH_REFERENCE[int(date[5:7]) - 1]

    low, high = SATELLITE_BOUNDS[variable]
    keep = (values >= low) & (values <= high)
    lat, lon, values = lat[keep], lon[keep], values[keep]

    if variable == "CHL":
        lat, lon, values = average_per_cell(lat, lon, values)
        size = 0.025

    bias, sigma = SATELLITE_NOISE[variable][level]
    return {
        "variable": variable,
        "lat": lat.astype(np.float32),
        "lon": lon.astype(np.float32),
        "values": values.astype(np.float32),
        "size": size,
        "bias": bias,
        "sigma": sigma,
        # The mean level of the basin varies by several centimetres from day to day, which the simulation does not follow
        "centered": variable == "ssh",
    }


def load_profiles() -> Dict[str, np.ndarray]:
    r"""Loads the in situ profiles of 2018-2022 over the shelf (see scripts/prepare_profiles.py).

    Returns:
        For the P profiles: `date`, `lat`, `lon`, `platform`, cell of the simulation `row` (latitude), `column`
        (longitude), `seafloor` [m], and
        `DOX` [mmol/m³], `votemper` [°C], `vosaline` [psu] on the 32 levels (P, 32), NaN where nothing was measured.
        The measurements of each variable: `<variable>_profile` (index of the profile), `_depth` [m] and `_value`.
    """
    with np.load(PATH_PROFILES) as file:
        return {name: file[name] for name in file.files}
