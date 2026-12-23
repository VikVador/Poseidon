r"""Tests for poseidon.tools."""

import pytest

from pathlib import Path

import poseidon

from poseidon.tools import assert_repository


def test_assert_repository_typical() -> None:
    r"""Determines if the repository poseidon is imported from is accepted."""

    assert_repository(Path(poseidon.__file__).parents[1])


def test_assert_repository_edge(tmp_path: Path) -> None:
    r"""Determines if another repository is refused."""

    with pytest.raises(ImportError):
        assert_repository(tmp_path)
