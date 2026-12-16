r"""Tests of the tools."""

import pytest

from pathlib import Path

# isort: split
from poseidon.training.tools import assert_repository


def test_assert_repository(tmp_path: Path) -> None:
    r"""Determines if a copy of poseidon from another repository is refused."""
    assert_repository(Path(__file__).resolve().parents[1])
    with pytest.raises(ImportError):
        assert_repository(tmp_path)
