r"""A collection of tools designed for data module."""

__all__ = [
    "assert_date_format",
    "compute_daily_statistics",
    "create_array",
    "get_paths_by_date",
]

import ast
import numpy as np
import re

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from poseidon.config import PATH_GRID_T, PATH_PTRC


def assert_date_format(date_string: str) -> None:
    r"""Assert that a date string follows the expected format.

    Arguments:
        date_string : Date to validate, expected format 'YYYY-MM-DD'.
    """

    pattern = r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$"
    if not re.match(pattern, date_string):
        raise ValueError("ERROR - The format is incorrect, it should be YYYY-MM-DD.")


def compute_daily_statistics(
    count: np.ndarray,
    total: np.ndarray,
    squares: np.ndarray,
    sea: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute a mean field and a standard deviation per channel for each day of the year, pooled over a window.

    Arguments:
        count   : Number of valid values of each day of the year (D, C, Y, X).
        total   : Sum of the valid values (D, C, Y, X).
        squares : Sum of the squares of the valid values (D, C, Y, X).
        sea     : True on sea, False on land (C, Y, X).
        window  : Half width of the circular window of days of the year [days].

    Returns:
        mean : Mean fields (D, C, Y, X), 0 on land.
        std  : Standard deviations of the anomalies over the sea pixels (D, C).
    """

    mean = np.zeros(total.shape, dtype=np.float32)
    std = np.zeros(total.shape[:2], dtype=np.float32)
    for day in range(len(total)):
        days = np.arange(day - window, day + window + 1) % len(total)
        n = count[days].sum(0)
        valid = sea & (n > 0)
        pixels = valid.sum((-2, -1), keepdims=True)

        m = np.where(valid, total[days].sum(0) / np.maximum(n, 1), 0.0)
        variance = np.where(valid, squares[days].sum(0) / np.maximum(n, 1) - m**2, 0.0)
        std[day] = np.sqrt(np.maximum(variance.sum((-2, -1)) / pixels[:, 0, 0], 1e-12))

        # A sea pixel never valid in the window takes the mean of its level
        mean[day] = np.where(valid, m, m.sum((-2, -1), keepdims=True) / pixels) * sea

    return mean, std


def create_array(path: Path, shape: Sequence[int]) -> None:
    r"""Create an empty float32 array on disk, never replacing an existing file.

    Arguments:
        path  : Path of the .npy file.
        shape : Shape of the array.
    """

    # A training may be reading the existing array, which the mode "w+" of NumPy would empty
    path.touch(exist_ok=False)
    np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=tuple(shape))


def get_paths_by_date() -> dict[str, list[str]]:
    r"""Group the paths of the NEMO physics and biogeochemistry files by date.

    Returns:
        paths : Paths of the files of each date 'YYYY-MM-DD'.
    """

    date_to_paths: dict[str, list[str]] = defaultdict(list)
    for path_list in (PATH_GRID_T, PATH_PTRC):
        for paths in ast.literal_eval(path_list.read_text()).values():
            for path in paths:
                match = re.search(r"BS_1d_(\d{8})_", path)
                if match:
                    d = match.group(1)
                    date_to_paths[f"{d[:4]}-{d[4:6]}-{d[6:]}"].append(path)

    return dict(date_to_paths)
