r"""Tests for poseidon.training."""

from pathlib import Path

from poseidon.training import stale_copies


def test_stale_copies_typical(tmp_path: Path) -> None:
    r"""Determines if it finds the copies of finished jobs and keeps the ones of running jobs."""

    for job in ("101", "102", "103"):
        (tmp_path / f"poseidon-{job}").mkdir()
    (tmp_path / "other-104").mkdir()

    stale = stale_copies(str(tmp_path / "poseidon"), {"102"})

    assert [p.name for p in stale] == ["poseidon-101", "poseidon-103"]


def test_stale_copies_edge(tmp_path: Path) -> None:
    r"""Determines if it finds nothing when the folder of the copies does not exist."""

    assert stale_copies(str(tmp_path / "missing" / "poseidon"), set()) == []
