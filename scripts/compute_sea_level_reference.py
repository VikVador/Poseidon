r"""Compute the mean difference, per month of 1998-2017, between the sea level of the satellites and of the simulation.

The satellites measure the height above the geoid, the simulation the height above its own reference. The difference is
removed from the satellite values (SSH_REFERENCE in poseidon/data/observations.py).
"""

import numpy as np
import xarray as xr

# isort: split
from poseidon.config import PATH_OBSERVATIONS_SATELLITE, PATH_STATES
from poseidon.data.states import CHANNELS, load_dates, load_grid, load_mask

if __name__ == "__main__":
    grid, sea = load_grid(), load_mask()[CHANNELS["ssh"]].numpy()
    satellite = xr.open_zarr(PATH_OBSERVATIONS_SATELLITE["shelf"]["sea_surface_height"]["L4"])["ssh"]
    days = {str(day): i for i, day in enumerate(satellite.time.values.astype("datetime64[D]"))}
    simulation = np.load(PATH_STATES / "training.npy", mmap_mode="r")

    offsets = [[] for _ in range(12)]
    for date, (split, i) in list(load_dates().items())[::3]:
        if split == "training" and date in days:
            observed = satellite.isel(time=days[date]).sel(
                latitude=grid["latitude"], longitude=grid["longitude"], method="nearest", tolerance=0.04
            )
            difference = observed.values[sea] - simulation[i, CHANNELS["ssh"]][sea]
            offsets[int(date[5:7]) - 1].append(np.nanmean(difference))

    print("Days per month:", [len(month) for month in offsets])
    print("Difference [m]:", [round(float(np.mean(month)), 3) for month in offsets])
    print("Standard deviation of the days of a month [m]:", [round(float(np.std(month)), 3) for month in offsets])
