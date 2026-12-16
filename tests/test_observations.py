r"""Tests for the real observations (satellite products and in situ profiles)."""

import numpy as np
import pytest
import xarray as xr

from poseidon.data import observations
from poseidon.data.observations import CHL_MOLAR_MASS, PRODUCTS, SATELLITE_NOISE, load_profiles, load_satellite
from scripts.prepare_profiles import to_levels


def set_product(monkeypatch, path, variable, level, ds):
    r"""Writes a small product and makes the loader read it."""
    ds.to_zarr(path)
    monkeypatch.setitem(observations.PATH_OBSERVATIONS_SATELLITE["shelf"][PRODUCTS[variable]], level, path)


@pytest.fixture(autouse=True)
def small_grid(request, monkeypatch):
    r"""Replaces the grid of the simulation, absent from the CI, by a small one."""
    if "integration" not in request.keywords:
        grid = {"latitude": 44 + 0.025 * np.arange(4), "longitude": 30 + 0.025 * np.arange(6)}
        monkeypatch.setattr(observations, "load_grid", lambda: grid)


def test_load_satellite_grid(tmp_path, monkeypatch):
    r"""Determines if a gridded product is cleaned, and read once when its days are stored twice."""
    values = np.full((4, 2, 3), 18.0)
    values[:, 0, 0] = np.nan  # gap
    values[:, 1, 2] = 1e3  # aberrant
    values[:, 0, 1] = 17.0
    time = np.array(["2019-01-01", "2019-01-02", "2019-01-01", "2019-01-02"], dtype="datetime64[ns]")
    coords = {"time": time, "latitude": [44.0, 44.25], "longitude": [30.0, 30.25, 30.5]}
    ds = xr.Dataset({"vosaline": (("time", "latitude", "longitude"), values)}, coords)
    set_product(monkeypatch, tmp_path / "salinity.zarr", "vosaline", "L3", ds)

    y = load_satellite("2019-01-02", "vosaline", "L3")

    assert y["values"].tolist() == [17, 18, 18, 18]
    assert (y["lat"][0], y["lon"][0]) == (44.0, 30.25)
    assert (y["variable"], y["size"]) == ("vosaline", 0.25)
    assert (y["bias"], y["sigma"]) == SATELLITE_NOISE["vosaline"]["L3"]
    assert all(y[name].dtype == np.float32 for name in ("lat", "lon", "values"))


def test_load_satellite_chlorophyll(tmp_path, monkeypatch):
    r"""Determines if chlorophyll is in mg/m³, and its valid pixels averaged per cell of the simulation."""
    # Two pixels in the first cell, one valid pixel in the next one, one pixel out of the domain
    values = np.array([[[1.0, 3.0, 5.0, np.nan, 7.0]]], dtype=np.float32) / CHL_MOLAR_MASS
    coords = {"time": np.array(["2019-01-01"], "datetime64[ns]"), "latitude": [44.0]}
    coords["longitude"] = [29.995, 30.005, 30.02, 30.03, 31.0]
    ds = xr.Dataset({"CHL": (("time", "latitude", "longitude"), values)}, coords)
    set_product(monkeypatch, tmp_path / "chl.zarr", "CHL", "L3", ds)

    y = load_satellite("2019-01-01", "CHL", "L3")

    assert np.allclose(y["values"], [2, 5], rtol=1e-5)
    assert np.allclose(y["lon"], [30.0, 30.025])
    assert y["size"] == 0.025


def test_load_satellite_tracks(tmp_path, monkeypatch):
    r"""Determines if only the points of the day are read along the tracks, without the reference height."""
    time = np.array(["2019-01-01T23:59", "2019-01-02T00:01", "2019-01-02T12:00"], dtype="datetime64[ns]")
    points = {"latitude": [44.0, 44.1, 44.2], "longitude": [30.0, 30.1, 30.2], "adt": [0.1, 0.5, 0.6]}
    ds = xr.Dataset({name: ("time", np.float32(v)) for name, v in points.items()}, {"time": time})
    set_product(monkeypatch, tmp_path / "ssh.zarr", "ssh", "L3", ds)
    monkeypatch.setattr(observations, "SSH_REFERENCE", [0.4] + 11 * [1.0])

    y = load_satellite("2019-01-02", "ssh", "L3")

    assert np.allclose(y["values"], [0.1, 0.2], atol=1e-6)
    assert np.allclose(y["lat"], [44.1, 44.2])


@pytest.mark.parametrize("variable", ["vosaline", "ssh"])
def test_load_satellite_empty(tmp_path, monkeypatch, variable):
    r"""Determines if a day without observation gives empty arrays."""
    time = np.array(["2019-01-01"], dtype="datetime64[ns]")
    if variable == "vosaline":
        coords = {"time": time, "latitude": [44.0, 44.5], "longitude": [30.0, 30.5]}
        ds = xr.Dataset({"vosaline": (("time", "latitude", "longitude"), np.ones((1, 2, 2)))}, coords)
    else:
        ds = xr.Dataset({name: ("time", np.ones(1)) for name in ("latitude", "longitude", "adt")}, {"time": time})
    set_product(monkeypatch, tmp_path / "empty.zarr", variable, "L3", ds)

    y = load_satellite("2021-06-01", variable, "L3")

    assert all(y[name].shape == (0,) for name in ("lat", "lon", "values"))


def test_to_levels_typical():
    r"""Determines if measurements are interpolated linearly, with two values at the same depth averaged."""
    values = to_levels(np.array([10.0, 0.0, 20.0, 20.0]), np.array([1.0, 0.0, 1.0, 3.0]), np.array([5.0, 15.0]))

    assert np.allclose(values, [0.5, 1.5])


def test_to_levels_edges():
    r"""Determines if nothing is given out of the measured depths, in a large gap, or from a single measurement."""
    levels = np.array([1.0, 7.0, 30.0, 80.0])

    values = to_levels(np.array([5.0, 10.0, 60.0]), np.array([1.0, 2.0, 3.0]), levels, gap=25)

    assert np.allclose(values, [np.nan, 1.4, np.nan, np.nan], equal_nan=True)
    assert np.isnan(to_levels(np.array([7.0]), np.array([1.0]), levels)).all()


@pytest.mark.integration
@pytest.mark.parametrize("variable", list(SATELLITE_NOISE))
@pytest.mark.parametrize("level", ["L3", "L4"])
def test_load_satellite_real(variable, level):
    r"""Determines if the real products give plausible values inside the domain."""
    y = load_satellite("2019-07-15", variable, level)

    low, high = {
        "votemper": (20, 30),
        "CHL": (0.1, 5),
        "vosaline": (15, 20),
        "ssh": (-0.3, 0.3),
    }[variable]
    assert y["values"].size > 10
    assert low < np.median(y["values"]) < high
    assert (y["lat"] > 43.4).all() and (y["lat"] < 46.8).all()
    assert (y["lon"] > 27.9).all() and (y["lon"] < 34.5).all()


@pytest.mark.integration
def test_load_profiles_real():
    r"""Determines if the table of the profiles is consistent: oxygen vanishes at depth, cells are close."""
    profiles = load_profiles()
    size = profiles["date"].size

    assert all(profiles[v].shape == (size, 32) for v in ("DOX", "votemper", "vosaline"))
    assert all(profiles[f"{v}_profile"].max() < size for v in ("DOX", "votemper", "vosaline"))
    assert np.nanmedian(profiles["DOX"][:, 5]) > 200
    assert np.nanmedian(profiles["DOX"][:, 31]) < 20
    assert np.isfinite(profiles["seafloor"]).all()
