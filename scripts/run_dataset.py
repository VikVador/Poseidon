r"""Script to preprocess the states of the northwestern shelf from NEMO into one array per split."""

import argparse
import dask
import json
import numpy as np

from dawgz import after, job, schedule
from pathlib import Path

import poseidon

from poseidon.config import PATH_DAYS
from poseidon.data import C, X, Y
from poseidon.data.dataset import SPLITS, PoseidonDataset, get_dates, load_state
from poseidon.data.tools import create_array, get_paths_by_date
from poseidon.data.weights import get_weights_mask
from poseidon.tools import assert_repository, freeze_modules, load_configuration

ROOT = Path(__file__).resolve().parents[1]


def assert_paths() -> None:
    r"""Assert that the code and the output folder are the ones of this repository."""

    assert_repository(ROOT)
    assert PATH_DAYS.name == "states", f"ERROR - Unexpected output folder {PATH_DAYS}."


def prepare() -> None:
    r"""Create the empty array (T, C, Y, X) and the list of dates of each split."""

    PATH_DAYS.mkdir(parents=True, exist_ok=True)
    paths = get_paths_by_date()

    for split in SPLITS:
        dates = get_dates(split)
        missing = [d for d in dates if d not in paths]
        if missing:
            raise FileNotFoundError(
                f"ERROR - No NEMO file for {len(missing)} dates, e.g. {missing[:3]}."
            )

        create_array(PATH_DAYS / f"{split}.npy", (len(dates), C, Y, X))
        (PATH_DAYS / f"{split}.json").write_text(json.dumps(dates))


def fill(year: int) -> None:
    r"""Load the states of a year from NEMO and write them in the array of their split.

    Arguments:
        year : Year to fill.
    """

    dask.config.set(scheduler="synchronous")
    paths, mask = get_paths_by_date(), get_weights_mask()

    for split in SPLITS:
        dates = json.loads((PATH_DAYS / f"{split}.json").read_text())
        days = [(i, d) for i, d in enumerate(dates) if d[:4] == str(year)]
        if not days:
            continue

        # Each job writes its own days, so that the jobs never write the same bytes
        array = np.load(PATH_DAYS / f"{split}.npy", mmap_mode="r+")
        for i, d in days:
            array[i] = load_state(paths[d], mask).numpy()
        array.flush()


def check() -> None:
    r"""Measure the moments of the standardized states and count the NaNs on sea, for each split and channel."""

    report = {}
    for split in SPLITS:
        dataset = PoseidonDataset(split, fill_with_nans=True)
        array = np.load(PATH_DAYS / f"{split}.npy", mmap_mode="r")
        sea = dataset.mask.numpy().astype(bool)

        # Double precision, since the variance is the difference of two close moments
        count, total, squares, nans = (np.zeros(C) for _ in range(4))
        for t in range(len(array)):
            x = (
                dataset.standardize(dataset.mask.new_tensor(array[t]), dataset.dates[t])
                .numpy()
                .astype(np.float64)
            )
            valid = sea & ~np.isnan(x)
            x = np.where(valid, x, 0.0)
            nans += (sea & ~valid).sum((-2, -1))
            count += valid.sum((-2, -1))
            total += x.sum((-2, -1))
            squares += (x**2).sum((-2, -1))

        mean = total / count
        report[split] = {
            "days": len(array),
            "mean": mean.tolist(),
            "std": np.sqrt(np.maximum(squares / count - mean**2, 0)).tolist(),
            "nans": nans.astype(int).tolist(),
        }

    (PATH_DAYS / "check.json").write_text(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess the states of NEMO into arrays.")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
        help="Path to the dataset .yml configuration file.",
    )
    parser.add_argument(
        "--backend",
        "-b",
        type=str,
        default="slurm",
        choices=["slurm", "async"],
        help="Computation backend, 'slurm' for cluster-based scheduling and 'async' for local execution.",
    )

    args = parser.parse_args()
    config = load_configuration(args.config)[0]
    years = list(range(int(SPLITS["training"][0][:4]), int(SPLITS["test"][1][:4]) + 1))

    @job(**config["Prepare"])
    def preparing() -> None:
        r"""Create the empty arrays and the lists of dates."""
        assert_paths()
        prepare()

    @after(preparing)
    @job(array=len(years), **config["Fill"])
    def filling(i: int) -> None:
        r"""Fill the days of the i-th year.

        Arguments:
            i : Index of the year.
        """
        assert_paths()
        fill(years[i])

    @after(filling)
    @job(**config["Check"])
    def checking() -> None:
        r"""Measure the moments of the standardized states."""
        assert_paths()
        check()

    assert_paths()
    freeze_modules([poseidon])
    schedule(
        checking,
        name="POS-DATA",
        backend=args.backend,
        export="ALL",
        env=[f"export PYTHONPATH={ROOT}"],
    )
