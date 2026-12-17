r"""Dataset."""

__all__ = [
    "load_state",
    "get_dates",
    "PoseidonDataset",
    "get_datasets",
    "untransform",
]

import json
import numpy as np
import torch
import xarray as xr

from datetime import date as Date
from pathlib import Path
from torch import Tensor
from torch.utils.data import Dataset

from poseidon.config import PATH_DAYS
from poseidon.data import (
    DATASET_DATES_EXCLUDED,
    DATASET_DATES_TEST,
    DATASET_DATES_TRAINING,
    DATASET_DATES_VALIDATION,
    DATASET_REGION,
    DATASET_VARIABLES_OCEAN,
    DATASET_VARIABLES_SURFACE,
    VARIABLES_BOUNDS,
    VARIABLES_CLIPPING,
    VARIABLES_LOG10,
)
from poseidon.data.tools import assert_date_format
from poseidon.data.weights import get_weights_mask, get_weights_stats

# fmt: off
#
SPLITS = {
    "training"   : DATASET_DATES_TRAINING,
    "validation" : DATASET_DATES_VALIDATION,
    "test"       : DATASET_DATES_TEST,
}
# fmt: on


def load_state(paths: list[str], mask: Tensor) -> Tensor:
    r"""Load the state of a single day from NEMO, cleaned as in Neptune and cropped to the domain.

    Arguments:
        paths : Paths of the NEMO physics and biogeochemistry files of the day.
        mask  : Land/sea mask of every channel (C, Y, X).

    Returns:
        x : State (C, Y, X), in physical units (log10 for VARIABLES_LOG10), NaN on land and outside the bounds.
    """

    variables = DATASET_VARIABLES_OCEAN + DATASET_VARIABLES_SURFACE

    with xr.open_mfdataset(
        paths,
        combine="by_coords",
        compat="override",
        coords="minimal",
        data_vars="minimal",
    ) as raw:
        ds = raw.drop_vars(["nav_lat", "nav_lon"], errors="ignore")
        missing = [v for v in variables if v not in ds]
        if missing:
            raise KeyError(f"ERROR - Missing required variables: {missing}")

        ds = (
            ds[variables].isel(x=DATASET_REGION["x"], y=DATASET_REGION["y"], time_counter=0).load()
        )

    # Clipping, then values outside the physical bounds become NaN, then log10
    channels = []
    for var in variables:
        da = ds[var]
        if var in VARIABLES_CLIPPING:
            da = da.clip(*VARIABLES_CLIPPING[var])
        if var in DATASET_VARIABLES_OCEAN:
            da = da.isel(deptht=DATASET_REGION["z"])

        xv = torch.as_tensor(da.values.copy(), dtype=torch.float32).reshape(-1, *da.shape[-2:])
        lo, hi = VARIABLES_BOUNDS[var]
        xv = xv.masked_fill((xv < lo) | (xv > hi), float("nan"))
        if var in VARIABLES_LOG10:
            xv = torch.log10(xv + VARIABLES_LOG10[var])
        channels.append(xv)

    return torch.cat(channels).masked_fill(mask == 0, float("nan"))


def get_dates(split: str) -> list[str]:
    r"""Return the dates of a split, without the excluded ones.

    Arguments:
        split : Name of the split, 'training', 'validation' or 'test'.

    Returns:
        dates : Sorted date strings 'YYYY-MM-DD'.
    """

    # Security
    assert split in SPLITS, f"ERROR - split must be one of {list(SPLITS)}, got {split}."

    start, end = SPLITS[split]
    dates = np.arange(np.datetime64(start), np.datetime64(end) + 1).astype(str).tolist()

    return [d for d in dates if d not in set(DATASET_DATES_EXCLUDED)]


class PoseidonDataset(Dataset):
    r"""Creates a dataset of daily states of the northwestern shelf, read from the preprocessed arrays.

    Arguments:
        split          : Name of the split, 'training', 'validation' or 'test'.
        date_start     : First date kept (format: 'YYYY-MM-DD'), the start of the split if None.
        date_end       : Last date kept (format: 'YYYY-MM-DD'), the end of the split if None.
        standardized    : If True, standardize each channel.
        fill_with_nans  : If True, land pixels are NaN instead of 0.
        path            : Folder of the preprocessed arrays, e.g. a copy in memory of PATH_DAYS.
        standardization : 'global', with the statistics of Neptune, or 'daily', with the mean field and the standard
                          deviation of each channel of the day of the year (run_climatology.py), giving anomalies.
    """

    def __init__(
        self,
        split: str,
        date_start: str | None = None,
        date_end: str | None = None,
        standardized: bool = True,
        fill_with_nans: bool = False,
        path: Path = PATH_DAYS,
        standardization: str = "global",
    ) -> None:
        super().__init__()

        # Security
        for d in (date_start, date_end):
            if d is not None:
                assert_date_format(d)
        valid = standardization in ("global", "daily")
        assert valid, (
            f"ERROR - standardization must be 'global' or 'daily', got {standardization}."
        )

        self.split = split
        self.path = Path(path)
        self.standardized = standardized
        self.fill_with_nans = fill_with_nans
        self.mask = get_weights_mask()
        self.standardization = standardization
        self.mean, self.std = get_weights_stats()

        # Each worker opens the arrays at its first sample, the daily mean fields included
        self.array = None
        self.daily = None
        self.dates = json.loads((self.path / f"{split}.json").read_text())
        self.indices = [
            i
            for i, d in enumerate(self.dates)
            if (date_start is None or d >= date_start) and (date_end is None or d <= date_end)
        ]

        # Security
        if len(self) == 0:
            raise ValueError(f"ERROR - No date between {date_start} and {date_end} in {split}.")

    def __len__(self) -> int:
        r"""Return the number of days."""
        return len(self.indices)

    def __getstate__(self) -> dict:
        r"""Drop the opened array, such that each worker opens its own."""
        return self.__dict__ | {"array": None, "daily": None}

    def __getitem__(self, idx: int) -> tuple[Tensor, str]:
        r"""Return the state of a day and its date.

        Arguments:
            idx : Index of the day.

        Returns:
            x    : State (C, Y, X).
            date : Date string 'YYYY-MM-DD'.
        """

        if self.array is None:
            self.array = np.load(self.path / f"{self.split}.npy", mmap_mode="r")

        i = self.indices[idx]
        x = torch.from_numpy(np.array(self.array[i]))

        if self.standardized:
            x = self.standardize(x, self.dates[i])
        if not self.fill_with_nans:
            x = x.nan_to_num(0.0) * self.mask

        return x, self.dates[i]

    def statistics(self, dates: str | list[str]) -> tuple[Tensor, Tensor]:
        r"""Return the statistics standardizing the states of some days.

        Arguments:
            dates : Date string 'YYYY-MM-DD' of a state, or of each state of a batch.

        Returns:
            mean : Mean (C, 1, 1), or mean fields of the days of the year, (C, Y, X) or (B, C, Y, X).
            std  : Standard deviation (C, 1, 1), or of the days of the year, (C, 1, 1) or (B, C, 1, 1).
        """

        if self.standardization == "global":
            return self.mean, self.std

        if self.daily is None:
            self.daily = (
                np.load(PATH_DAYS / "climatology_mean.npy", mmap_mode="r"),
                torch.from_numpy(np.load(PATH_DAYS / "climatology_std.npy")),
            )

        single = isinstance(dates, str)
        days = [
            Date.fromisoformat(d).timetuple().tm_yday - 1 for d in ([dates] if single else dates)
        ]
        mean = torch.from_numpy(np.stack([self.daily[0][day] for day in days]))
        std = self.daily[1][days][..., None, None]

        return (mean[0], std[0]) if single else (mean, std)

    def standardize(self, x: Tensor, dates: str | list[str]) -> Tensor:
        r"""Standardize states, into anomalies to the day of the year for the daily standardization.

        Arguments:
            x     : States (..., C, Y, X), in physical units (log10 for VARIABLES_LOG10).
            dates : Date string 'YYYY-MM-DD' of the state, or of each state of the batch.

        Returns:
            x : Standardized states, same shape.
        """

        mean, std = self.statistics(dates)

        return (x - mean.to(x)) / std.to(x)

    def unstandardize(self, x: Tensor, dates: str | list[str]) -> Tensor:
        r"""Bring standardized states back to physical units, CHL included.

        Arguments:
            x     : Standardized states (..., C, Y, X).
            dates : Date string 'YYYY-MM-DD' of the state, or of each state of the batch.

        Returns:
            x : States in physical units, same shape.
        """

        mean, std = self.statistics(dates)

        return untransform(x * std.to(x) + mean.to(x))


def untransform(x: Tensor) -> Tensor:
    r"""Bring the log-normal variables back from log10 to their physical units.

    Arguments:
        x : States (..., C, Y, X), log10 for VARIABLES_LOG10.

    Returns:
        x : States in physical units, same shape.
    """

    channels = list(x.split(DATASET_REGION["z"].stop, dim=-3))
    for i, var in enumerate(DATASET_VARIABLES_OCEAN):
        if var in VARIABLES_LOG10:
            channels[i] = 10 ** channels[i] - VARIABLES_LOG10[var]

    return torch.cat(channels, dim=-3)


def get_datasets(
    dates: tuple[str, str] | None = None,
    dates_validation: tuple[str, str] | None = None,
    **kwargs,
) -> tuple[PoseidonDataset, PoseidonDataset, PoseidonDataset]:
    r"""Create the training, validation and check datasets.

    Arguments:
        dates            : First and last dates of a part of the training split used by all three datasets, to overfit it.
        dates_validation : First and last dates of another part of the training split used by the validation, with dates.
        kwargs           : Forwarded to PoseidonDataset.

    Returns:
        train : Training dataset.
        val   : Validation dataset.
        check : Training days on which the loss is measured as on the validation days.
    """

    # Security
    assert dates_validation is None or dates is not None, "ERROR - dates_validation needs dates."

    if dates is not None:
        datasets = [PoseidonDataset("training", *dates, **kwargs) for _ in SPLITS]
        # The validation reads other days, e.g. the next year, to see whether the training generalizes
        if dates_validation is not None:
            datasets[1] = PoseidonDataset("training", *dates_validation, **kwargs)
        return tuple(datasets)

    # The test days are never read during the training, the third dataset holds training days for the check
    return (
        PoseidonDataset("training", **kwargs),
        PoseidonDataset("validation", **kwargs),
        PoseidonDataset("training", **kwargs),
    )
