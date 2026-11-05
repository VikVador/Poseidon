r"""A collection of tools designed for data module."""

__all__ = [
    "assert_date_format",
    "get_paths_by_date",
]

import ast
import re

from collections import defaultdict

from poseidon.config import PATH_GRID_T, PATH_PTRC


def assert_date_format(date_string: str) -> None:
    r"""Assert that a date string follows the expected format.

    Arguments:
        date_string : Date to validate, expected format 'YYYY-MM-DD'.
    """

    pattern = r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$"
    if not re.match(pattern, date_string):
        raise ValueError("ERROR - The format is incorrect, it should be YYYY-MM-DD.")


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
