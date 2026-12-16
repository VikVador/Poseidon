r"""Gathers the in situ profiles of 2018-2022 over the shelf in one table, on the levels of the simulation.

The stored files of the floats (`floats_*.zarr`) number the measurements instead of giving their depth, and hold the
oxygen before its correction. The floats are therefore read from Copernicus, and only the casts made from ships, whose
depths are right, come from these files.
"""

import argparse
import numpy as np
import pandas as pd
import xarray as xr

from pathlib import Path
from typing import Dict, List, Tuple

# isort: split
from poseidon.config import PATH_OBSERVATIONS_FLOATS
from poseidon.data.observations import PATH_PROFILES
from poseidon.data.states import load_grid, load_mask

PERIOD = ("2018-01-01", "2023-01-01")
VARIABLES = {"DOX": "DOX2", "votemper": "TEMP", "vosaline": "PSAL"}

# Quality flags to keep: good, probably good, changed and estimated
GOOD = [1, 2, 5, 8]

# The corrected salinity of this float is 0.57 psu below all the others between 400 and 700 m
SALINITY_EXCLUDED = ["3902005"]

# Mean density of the first 200 m of the Black Sea [kg/m³], to convert pressure into depth and oxygen into mmol/m³
DENSITY = 1014.5
METERS_PER_DBAR = 1e4 / (DENSITY * 9.806)

# Two measurements further apart than this are not interpolated [m]
GAP = 25.0

Cast = Dict[str, Tuple[np.ndarray, np.ndarray]]


def in_domain(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    r"""Determines the positions inside the domain of the simulation."""
    grid = load_grid()
    half = 0.5 * (grid["latitude"][1] - grid["latitude"][0])
    return (
        (lat >= grid["latitude"][0] - half)
        & (lat <= grid["latitude"][-1] + half)
        & (lon >= grid["longitude"][0] - half)
        & (lon <= grid["longitude"][-1] + half)
    )


def to_levels(depth: np.ndarray, values: np.ndarray, levels: np.ndarray, gap: float = GAP) -> np.ndarray:
    r"""Interpolates measurements on the levels, NaN out of the measured depths and in their large gaps.

    Arguments:
        depth: Depths of the measurements [m], in any order.
        values: Values of the measurements.
        levels: Depths of the levels [m], ascending.
        gap: Largest distance between two measurements to interpolate [m].
    """
    depth, inverse = np.unique(depth, return_inverse=True)
    values = np.bincount(inverse, values) / np.bincount(inverse)
    if depth.size < 2:
        return np.full(levels.shape, np.nan)
    after = np.clip(np.searchsorted(depth, levels), 1, depth.size - 1)
    result = np.interp(levels, depth, values, left=np.nan, right=np.nan)
    return np.where(depth[after] - depth[after - 1] <= gap, result, np.nan)


def read_float(path: Path) -> List[Tuple[dict, Cast]]:
    r"""Reads the casts of a float in the domain, with the corrected values when they exist."""
    ds = xr.open_dataset(path)
    time, lat, lon = pd.to_datetime(ds.TIME.values), ds.LATITUDE.values, ds.LONGITUDE.values
    platform = path.stem.split("_")[-1]
    casts = []
    for i in np.flatnonzero((time >= PERIOD[0]) & (time < PERIOD[1]) & in_domain(lat, lon)):

        def read(name: str, i: int = i) -> np.ndarray:
            if name not in ds:
                return np.full(ds.sizes["DEPTH"], np.nan)
            values = ds[name].values[i]
            if name + "_QC" in ds:
                values = np.where(np.isin(ds[name + "_QC"].values[i], GOOD), values, np.nan)
            return values.astype(np.float64)

        pressure = read("PRES_ADJUSTED")
        depth = METERS_PER_DBAR * np.where(np.isfinite(pressure), pressure, read("PRES"))
        cast = {}
        for variable, name in VARIABLES.items():
            if variable == "vosaline" and platform in SALINITY_EXCLUDED:
                continue
            corrected = read(name + "_ADJUSTED")
            values = np.where(np.isfinite(corrected), corrected, read(name))
            if variable == "DOX":
                values = corrected * DENSITY / 1000
            keep = np.isfinite(values) & np.isfinite(depth) & (depth >= 0)
            cast[variable] = (depth[keep], values[keep])
        info = {"date": str(time[i].date()), "lat": float(lat[i]), "lon": float(lon[i]), "platform": platform}
        casts.append((info, cast))
    return casts


def read_ships(floats: pd.DataFrame) -> List[Tuple[dict, Cast]]:
    r"""Reads the temperature and the salinity of the casts which do not come from a float."""
    tables = {}
    for variable, name in (("votemper", "temperature"), ("vosaline", "salinity")):
        table = xr.open_zarr(PATH_OBSERVATIONS_FLOATS["shelf"][name]).load().to_dataframe().reset_index()
        table = table[(table.time >= PERIOD[0]) & (table.time < PERIOD[1])]
        # An integer depth is the number of the measurement, stored in addition to the real cast
        tables[variable] = table[~np.isclose(table.level, table.level.round())]

    days = pd.to_datetime(floats.date)
    casts = []
    for (time, lat, lon), table in tables["votemper"].groupby(["time", "latitude", "longitude"]):
        close = (floats.lat - lat).abs().lt(0.03) & (floats.lon - lon).abs().lt(0.03)
        if (close & ((days - time.normalize()).abs() <= pd.Timedelta("1D"))).any() or not in_domain(lat, lon):
            continue
        salinity = tables["vosaline"]
        salinity = salinity[(salinity.time == time) & (salinity.latitude == lat) & (salinity.longitude == lon)]
        cast = {
            "votemper": (table.level.values, table.votemper.values),
            "vosaline": (salinity.level.values, salinity.vosaline.values),
        }
        casts.append(({"date": str(time.date()), "lat": lat, "lon": lon, "platform": "ship"}, cast))
    return casts


def nearest_sea_cell(lat: float, lon: float) -> Tuple[int, int]:
    r"""Determines the closest sea cell of the simulation (Y, X) to a position."""
    grid, sea = load_grid(), load_mask()[0].numpy()
    distance = (grid["latitude"][:, None] - lat) ** 2 + ((grid["longitude"] - lon) * np.cos(np.deg2rad(lat))) ** 2
    return np.unravel_index(np.argmin(np.where(sea, distance, np.inf)), sea.shape)


def main(folder: Path) -> None:
    r"""Writes the table of the profiles."""
    if PATH_PROFILES.exists():
        raise FileExistsError(f"ERROR - {PATH_PROFILES} exists, it is never overwritten.")

    grid = load_grid()
    casts = [cast for path in sorted(folder.glob("*.nc")) for cast in read_float(path)]
    casts += read_ships(pd.DataFrame([info for info, _ in casts]))

    # A cast is kept when at least one of its variables is measured on a level of the simulation
    profiles = []
    for info, cast in casts:
        levels = {v: to_levels(*cast[v], grid["depth"]) if v in cast else np.full(32, np.nan) for v in VARIABLES}
        if any(np.isfinite(values).any() for values in levels.values()):
            profiles.append((info, cast, levels))
    profiles.sort(key=lambda profile: (profile[0]["date"], profile[0]["platform"]))

    table = {name: np.array([info[name] for info, _, _ in profiles]) for name in ("date", "platform", "lat", "lon")}
    cells = np.array([nearest_sea_cell(info["lat"], info["lon"]) for info, _, _ in profiles])
    table["row"], table["column"] = cells.T
    table["seafloor"] = grid["seafloor"][table["row"], table["column"]]
    for v in VARIABLES:
        raw = [cast.get(v, (np.empty(0), np.empty(0))) for _, cast, _ in profiles]
        table[v] = np.stack([levels[v] for _, _, levels in profiles])
        table[f"{v}_profile"] = np.repeat(np.arange(len(raw)), [len(depth) for depth, _ in raw])
        table[f"{v}_depth"] = np.concatenate([depth for depth, _ in raw])
        table[f"{v}_value"] = np.concatenate([values for _, values in raw])
    table = {k: a.astype(np.float32) if a.dtype == np.float64 else a for k, a in table.items()}
    np.savez_compressed(PATH_PROFILES, **table)

    print(f"{len(profiles)} profiles of {len(casts)} casts, {len(np.unique(table['date']))} days -> {PATH_PROFILES}")
    for v in VARIABLES:
        measured = np.isfinite(table[v]).any(axis=1)
        print(f"{v}: {measured.sum()} profiles, {len(np.unique(table['date'][measured]))} days")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder of the floats (scripts/download_profiles.sh).")
    main(parser.parse_args().folder)
