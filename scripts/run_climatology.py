r"""Script to compute the daily statistics of the training states: a mean field and a standard deviation per channel for each day of the year."""

import argparse
import json
import numpy as np

from datetime import date as Date
from dawgz import job, schedule

import poseidon

from poseidon.config import PATH_DAYS
from poseidon.data import C, X, Y
from poseidon.data.weights import get_weights_mask
from poseidon.tools import freeze_modules, load_configuration

# Half width [days] of the window over which the days of the year are pooled
WINDOW = 7


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    r"""Sum values over a circular window of days of the year.

    Arguments:
        values : Values of each day of the year (366, *).
        window : Half width of the window [days].

    Returns:
        values : Sums over the window, same shape.
    """
    return sum(np.roll(values, shift, axis=0) for shift in range(-window, window + 1))


def compute_climatology() -> None:
    r"""Compute the daily mean fields and standard deviations of the training states, standardized by none."""

    dates = json.loads((PATH_DAYS / "training.json").read_text())
    array = np.load(PATH_DAYS / "training.npy", mmap_mode="r")
    sea = get_weights_mask().numpy().astype(bool)

    # Double precision, since the variance is the difference of two close moments
    count = np.zeros((366, 1, 1, 1))
    total = np.zeros((366, C, Y, X))
    squares = np.zeros((366, C, Y, X))
    for t, d in enumerate(dates):
        doy = Date.fromisoformat(d).timetuple().tm_yday - 1
        x = np.nan_to_num(np.asarray(array[t], dtype=np.float64))
        count[doy] += 1
        total[doy] += x
        squares[doy] += x**2

    count, total, squares = smooth(count, WINDOW), smooth(total, WINDOW), smooth(squares, WINDOW)
    mean = total / count

    # One standard deviation per channel and day, pooled over the sea pixels of the anomalies
    variance = np.where(sea, squares / count - mean**2, 0.0).sum((-2, -1)) / sea.sum((-2, -1))
    std = np.sqrt(np.maximum(variance, 1e-12))

    np.save(PATH_DAYS / "climatology_mean.npy", np.where(sea, mean, 0.0).astype(np.float32))
    np.save(PATH_DAYS / "climatology_std.npy", std.astype(np.float32))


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

    freeze_modules([poseidon])
    schedule(climatology, name="POS-CLIM", backend=args.backend, export="ALL")
