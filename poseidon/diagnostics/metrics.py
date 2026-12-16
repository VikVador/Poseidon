r"""Summary of an ensemble: everything the figures need, so that the members can be discarded."""

import numpy as np
import torch

from torch import Tensor
from typing import Dict, Optional, Tuple

# isort: split
from poseidon.data.states import CHANNELS, load_grid, load_mask, load_statistics
from poseidon.diagnostics import HYPOXIA, HYPOXIA_THRESHOLDS, SHELF_DEPTH

# Size of a cell of the simulation at 45° N [km]
DX, DY = 1.97, 2.78


def wasserstein(a: Tensor, b: Tensor) -> Tensor:
    r"""Computes the 1-Wasserstein distance between two samples, as scipy.stats.wasserstein_distance.

    Arguments:
        a: First sample (N).
        b: Second sample (M).
    """
    a, b = a.sort().values, b.sort().values
    values = torch.cat([a, b]).sort().values
    steps = values.diff().double()
    cdf_a = torch.searchsorted(a, values[:-1], right=True).double() / len(a)
    cdf_b = torch.searchsorted(b, values[:-1], right=True).double() / len(b)
    return ((cdf_a - cdf_b).abs() * steps).sum()


def compute_distances(x: Tensor, reference: Tensor) -> np.ndarray:
    r"""Computes the 1-Wasserstein distance of each channel between two sets of states, over all their sea cells.

    Arguments:
        x: States in physical units (N, C, Y, X).
        reference: States of the simulation in physical units, NaN where they are not valid (M, C, Y, X).

    Returns:
        distances: Distances in units of the standard deviation of each channel (C).
    """
    mask, std = load_mask().to(x.device), load_statistics()[1].flatten()
    distances = []
    for c in range(x.shape[1]):
        a, b = x[:, c][:, mask[c]].flatten(), reference[:, c][:, mask[c]].flatten()
        distances.append(wasserstein(a[a.isfinite()], b[b.isfinite()]).item() / std[c].item())
    return np.array(distances, dtype=np.float32)


def compute_spectra(x: Tensor) -> Tuple[np.ndarray, np.ndarray]:
    r"""Computes the isotropic power spectrum of each channel, averaged over the states.

    Information:
        The mean of the sea is removed and the land is set to zero. The modes are averaged over rings of wavenumber,
        in cycles per km, as the cells are not square.

    Arguments:
        x: States in physical units (N, C, Y, X).

    Returns:
        wavelengths: Wavelengths (K) [km].
        spectra: Mean power of each ring [unit of the channel squared] (C, K).
    """
    Y, X = x.shape[-2:]
    sea = load_mask().to(x.device) & x.isfinite()
    x = torch.where(sea, x, 0.0)
    mean = x.sum(dim=(-2, -1), keepdim=True) / sea.sum(dim=(-2, -1), keepdim=True).clamp(min=1)
    power = torch.fft.rfft2(torch.where(sea, x - mean, 0.0), norm="ortho").abs().square().mean(dim=0).double()

    k = torch.hypot(torch.fft.fftfreq(Y, d=DY)[:, None], torch.fft.rfftfreq(X, d=DX)[None, :])
    width = 1 / min(X * DX, Y * DY)
    ring = (k / width).round().long().flatten().to(x.device)
    count = torch.bincount(ring)
    total = torch.zeros(len(power), len(count), dtype=power.dtype, device=x.device)
    total.index_add_(1, ring, power.flatten(1))

    # The mean and the corners of the spectrum, beyond the Nyquist wavenumber of the largest side, are left out
    rings = torch.arange(1, int(min(1 / (2 * DX), 1 / (2 * DY)) / width) + 1)
    spectra = (total / count)[:, rings.to(x.device)]
    return (1 / (rings * width)).numpy().astype(np.float32), spectra.cpu().numpy().astype(np.float32)


def add_bottom(x: Tensor) -> Tensor:
    r"""Adds the deepest sea cell of each column as a 33rd level, NaN where the seafloor is below the last level.

    Arguments:
        x: Oxygen (*, 32, Y, X).

    Returns:
        x: (*, 33, Y, X).
    """
    grid, mask = load_grid(), load_mask()[:32]
    index = (mask.sum(dim=0) - 1).clamp(min=0).expand(*x.shape[:-3], 1, *x.shape[-2:]).to(x.device)
    inside = torch.as_tensor(grid["seafloor"] <= grid["depth"][-1], device=x.device)
    return torch.cat([x, torch.where(inside, x.gather(-3, index), torch.nan)], dim=-3)


def compute_detection(x: Tensor, truth: Tensor) -> Dict[str, np.ndarray]:
    r"""Counts the hypoxic cells detected by each member, per threshold and level.

    Information:
        The simulation is hypoxic below 63 mmol/m³, whatever the threshold applied to the members. The regions are the
        whole domain, then the shelf. The 33rd level is the seafloor.

    Arguments:
        x: Oxygen of the members (M, 32, Y, X) [mmol/m³].
        truth: Oxygen of the simulation, for R days, NaN where it is not valid (R, 32, Y, X) [mmol/m³].

    Returns:
        hypoxic: Number of members below each threshold (T, 33, Y, X).
        true_positive, false_positive: Cells per day, member, region, threshold and level (R, M, 2, T, 33).
        positive, cells: Hypoxic cells and valid cells of the simulation (R, 2, 33).
    """
    sea = add_bottom(load_mask()[:32].float().to(x.device)) == 1
    truth = add_bottom(truth)
    shelf = torch.as_tensor(load_grid()["seafloor"] <= SHELF_DEPTH, device=x.device)
    region = torch.stack([torch.ones_like(shelf), shelf])[None, :, None]

    valid = (truth.isfinite() & sea)[:, None] & region
    positive = valid & (truth < HYPOXIA)[:, None]
    weights = torch.stack([positive, valid & ~positive]).float().flatten(-2)

    hypoxic, counts = 0, []
    thresholds = torch.tensor(HYPOXIA_THRESHOLDS, device=x.device)[:, None, None, None]
    for member in x:
        below = (add_bottom(member) < thresholds) & sea
        hypoxic = hypoxic + below.to(torch.uint8)
        counts.append(torch.einsum("tlp,krglp->krgtl", below.float().flatten(-2), weights))
    counts = torch.stack(counts, dim=2).round().to(torch.int32).cpu().numpy()

    return {
        "hypoxic": hypoxic.cpu().numpy(),
        "true_positive": counts[0],
        "false_positive": counts[1],
        "positive": positive.sum(dim=(-2, -1)).int().cpu().numpy(),
        "cells": valid.sum(dim=(-2, -1)).int().cpu().numpy(),
    }


def extract_columns(x: Tensor, row: np.ndarray, column: np.ndarray) -> np.ndarray:
    r"""Extracts the water columns of the states at the in situ profiles.

    Arguments:
        x: States in physical units (N, C, Y, X).
        row: Latitude index of the profiles (P).
        column: Longitude index of the profiles (P).

    Returns:
        columns: Oxygen, chlorophyll, salinity and temperature, NaN below the seafloor (P, N, 4, 32).
    """
    mask = load_mask().to(x.device)
    x = torch.where(mask, x, torch.nan)[:, : CHANNELS["ssh"], row, column]
    return x.permute(2, 0, 1).unflatten(-1, (4, 32)).cpu().numpy()


def summarize(
    x: Tensor,
    truth: Optional[Tensor] = None,
    reference: Optional[Tensor] = None,
    profiles: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    r"""Summarizes an ensemble.

    Arguments:
        x: Members in physical units (M, C, Y, X).
        truth: Simulation of the R days to compare with, in physical units (R, C, Y, X).
        reference: Simulation of the same day of the year in the training years, for the prior (N, C, Y, X).
        profiles: Index, row and column of the in situ profiles of the day.

    Returns:
        summary: Arrays to save, see README.md of experiments/diagnostics.
    """
    mask = load_mask().to(x.device)
    wavelengths, spectra = compute_spectra(x)
    summary = {
        "mean": torch.where(mask, x.mean(dim=0), torch.nan).cpu().numpy(),
        "std": torch.where(mask, x.std(dim=0), torch.nan).cpu().numpy(),
        "wavelengths": wavelengths,
        "spectra": spectra,
    }
    if truth is not None:
        summary.update(compute_detection(x[:, :32], truth[:, :32]))
    if reference is not None:
        summary["wasserstein"] = compute_distances(x, reference)
    if profiles is not None and len(profiles["index"]) > 0:
        summary["profile"] = profiles["index"]
        summary["columns"] = extract_columns(x, profiles["row"], profiles["column"])
    return summary
