r"""Gathers the along-track sea level of 2018-2022 (scripts/download_altimetry.sh) in one file of points."""

import argparse
import numpy as np
import xarray as xr

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Optional

# isort: split
from poseidon.config import PATH_OBSERVATIONS_SATELLITE

# Same boxes as the other satellite products: latitude and longitude, (min, max) [°]
REGIONS = {
    "black_sea": ((40.9, 47.33), (27.4, 41.83)),
    "shelf": ((43.4875, 46.6875), (28.0125, 34.4125)),
}

DESCRIPTION = {
    "adt": "Height above the geoid, sla + mean dynamic topography of the product [m]",
    "sla": "Sea level anomaly of each measurement, without along-track filter [m]",
    "sla_filtered": "Sea level anomaly filtered along the track [m]",
}


def read_day(path: Path) -> Optional[Dict[str, np.ndarray]]:
    r"""Reads the measurements of a satellite over the Black Sea during a day, None if there is none."""
    (south, north), (west, east) = REGIONS["black_sea"]
    with xr.open_dataset(path) as ds:
        lat, lon = ds.latitude.values, ds.longitude.values
        keep = (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)
        if not keep.any():
            return None
        ds = ds.isel(time=keep)
        sla, mdt = ds.sla_unfiltered.values, ds.mdt.values
        points = {
            "time": ds.time.values,
            "mission": np.full(keep.sum(), path.name.split("_")[2], dtype="<U8"),
            "latitude": lat[keep].astype(np.float32),
            "longitude": lon[keep].astype(np.float32),
            "adt": (sla + mdt).astype(np.float32),
            "sla": sla.astype(np.float32),
            "sla_filtered": ds.sla_filtered.values.astype(np.float32),
        }
    finite = np.isfinite(points["adt"])
    return {name: values[finite] for name, values in points.items()}


def main(folder: Path, workers: int) -> None:
    r"""Writes the points of the whole Black Sea and of the shelf, sorted in time."""
    for region in REGIONS:
        path = PATH_OBSERVATIONS_SATELLITE[region]["sea_surface_height"]["L3"]
        if path.exists():
            raise FileExistsError(f"ERROR - {path} exists, it is never overwritten.")

    with ProcessPoolExecutor(workers) as pool:
        days = [day for day in pool.map(read_day, sorted(folder.rglob("*.nc")), chunksize=32) if day]
    points = {name: np.concatenate([day[name] for day in days]) for name in days[0]}
    order = np.argsort(points["time"], kind="stable")
    points = {name: values[order] for name, values in points.items()}

    for region, ((south, north), (west, east)) in REGIONS.items():
        lat, lon = points["latitude"], points["longitude"]
        keep = (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)
        ds = xr.Dataset({name: ("time", values[keep]) for name, values in points.items()})
        for name, text in DESCRIPTION.items():
            ds[name].attrs = {"Description": text, "Unit": "m", "Processing": "L3"}
        ds.attrs = {"product": "SEALEVEL_EUR_PHY_L3_MY_008_061", "spacing": "1 Hz, about 7 km"}
        path = PATH_OBSERVATIONS_SATELLITE[region]["sea_surface_height"]["L3"]
        ds.chunk(time=200_000).to_zarr(path, mode="w-")
        print(f"{region}: {keep.sum()} points -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder of the daily files.")
    parser.add_argument("--workers", type=int, default=8, help="Number of processes.")
    args = parser.parse_args()
    main(args.folder, args.workers)
