r"""Script to compute the daily statistics of the training states: a mean field and a standard deviation per channel for each day of the year."""

import argparse
import json
import numpy as np

from datetime import date as Date
from dawgz import job, schedule
from pathlib import Path

import poseidon

from poseidon.config import PATH_DAYS
from poseidon.data import C, X, Y
from poseidon.data.tools import compute_daily_statistics
from poseidon.data.weights import get_weights_mask
from poseidon.tools import assert_repository, freeze_modules, load_configuration

# Half width [days] of the window over which the days of the year are pooled
WINDOW = 7
ROOT = Path(__file__).resolve().parents[1]


def compute_climatology() -> None:
    r"""Compute the daily mean fields and standard deviations of the training states, without their NaNs."""

    # Security
    assert_repository(ROOT)
    assert PATH_DAYS.name == "states", f"ERROR - Unexpected output folder {PATH_DAYS}."
    for name in ("climatology_mean.npy", "climatology_std.npy"):
        if (PATH_DAYS / name).exists():
            raise FileExistsError(f"ERROR - {PATH_DAYS / name} exists, remove it first.")

    dates = json.loads((PATH_DAYS / "training.json").read_text())
    array = np.load(PATH_DAYS / "training.npy", mmap_mode="r")
    sea = get_weights_mask().numpy().astype(bool)

    # Double precision, since the variance is the difference of two close moments
    count = np.zeros((366, C, Y, X), dtype=np.float32)
    total = np.zeros((366, C, Y, X))
    squares = np.zeros((366, C, Y, X))
    for t, d in enumerate(dates):
        doy = Date.fromisoformat(d).timetuple().tm_yday - 1
        x = np.asarray(array[t], dtype=np.float64)
        valid = ~np.isnan(x)
        x[~valid] = 0.0
        count[doy] += valid
        total[doy] += x
        squares[doy] += x**2

    mean, std = compute_daily_statistics(count, total, squares, sea, WINDOW)
    np.save(PATH_DAYS / "climatology_mean.npy", mean)
    np.save(PATH_DAYS / "climatology_std.npy", std)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute the daily statistics of the training states."
    )
    parser.add_argument(
        "--config", "-c", type=str, required=True, help="Path to the .yml configuration."
    )
    parser.add_argument(
        "--backend",
        "-b",
        type=str,
        default="slurm",
        choices=["slurm", "async"],
        help="Computation backend.",
    )

    args = parser.parse_args()
    config = load_configuration(args.config)[0]

    @job(**config["Compute"])
    def climatology() -> None:
        r"""Compute the daily statistics."""
        compute_climatology()

    assert_repository(ROOT)
    freeze_modules([poseidon])
    schedule(
        climatology,
        name="POS-CLIM",
        backend=args.backend,
        export="ALL",
        env=[f"export PYTHONPATH={ROOT}"],
    )
