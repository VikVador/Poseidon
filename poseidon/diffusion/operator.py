r"""Observation operator: each observation is the mean of the simulation over the footprint of a satellite pixel."""

import numpy as np
import torch
import torch.nn as nn

from torch import Tensor
from typing import Dict, List, Tuple

# isort: split
from poseidon.data.states import CHANNELS, load_grid, load_mask, load_statistics

# Smallest fraction of sea in the footprint of an observation
SEA_FRACTION = 0.5


def axis_overlaps(points: np.ndarray, size: float, centers: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    r"""Computes the overlap of boxes with the cells of a regular axis.

    Arguments:
        points: Centers of the boxes (M).
        size: Size of the boxes, at least one cell.
        centers: Centers of the cells of the axis (N).

    Returns:
        index: Index of each cell touched by each box, possibly outside of the axis (M, K).
        overlap: Fraction of the box in each of these cells (M, K).
    """
    step = (centers[-1] - centers[0]) / (len(centers) - 1)
    start = (points - size / 2 - centers[0]) / step + 0.5
    stop = (points + size / 2 - centers[0]) / step + 0.5
    index = np.floor(start).astype(int)[:, None] + np.arange(int(np.ceil(size / step - 1e-6)) + 1)
    overlap = np.minimum(stop[:, None], index + 1) - np.maximum(start[:, None], index)
    return index, np.maximum(overlap, 0) / (size / step)


def footprint(lat: np.ndarray, lon: np.ndarray, size: float, sea: np.ndarray) -> Tuple[np.ndarray, ...]:
    r"""Computes the weight of each cell of the simulation in each observation.

    Information:
        A pixel larger than a cell is the mean of the sea cells that it covers, weighted by their overlap. A pixel
        smaller than a cell takes a footprint of one cell, which is exactly the bilinear interpolation at its center.

    Arguments:
        lat: Latitude of the observations (M) [°].
        lon: Longitude of the observations (M) [°].
        size: Size of the pixels [°].
        sea: Mask of the sea (Y, X).

    Returns:
        row: Index of the observation of each weight, among the kept ones (N).
        cell: Index of the cell of each weight in the flattened field (N).
        weight: Weights, their sum is 1 for each kept observation (N).
        keep: Whether each observation covers enough sea to be used (M).
    """
    grid = load_grid()
    Y, X = sea.shape
    size = max(size, 0.025)
    i, wi = axis_overlaps(lat.astype(np.float64), size, grid["latitude"].astype(np.float64))
    j, wj = axis_overlaps(lon.astype(np.float64), size, grid["longitude"].astype(np.float64))

    # Cells outside of the domain count as land
    i, j, weight = np.broadcast_arrays(i[:, :, None], j[:, None, :], wi[:, :, None] * wj[:, None, :])
    inside = (i >= 0) & (i < Y) & (j >= 0) & (j < X)
    inside[inside] = sea[i[inside], j[inside]]
    weight = np.where(inside, weight, 0)

    fraction = weight.sum(axis=(1, 2))
    keep = fraction >= SEA_FRACTION
    used = (weight > 1e-9) & keep[:, None, None]
    row = np.broadcast_to((np.cumsum(keep) - 1)[:, None, None], used.shape)[used]
    weight = (weight / np.maximum(fraction, 1e-9)[:, None, None])[used]

    return row, (i * X + j)[used], weight.astype(np.float32), keep


class ObservationOperator(nn.Module):
    r"""Creates the linear operator x ↦ Ax between standardized states and standardized observations.

    Information:
        Observations are standardized by the statistics of the observed variable at the surface. The bias of a
        product is removed from its values, so that A is linear and y ~ 𝒩(Ax, diag(cov_y)).

    Arguments:
        observations: One entry per product, with its 'variable' (key of CHANNELS), its 'lat', 'lon' and 'values' (M),
            in physical units, its pixel 'size' [°], its 'bias' and its 'sigma' in physical units. With 'centered', only
            the differences between its observations are used, their mean being removed from both y and Ax.
        whiten: Whether to divide A and y by the standard deviation of the noise, so that cov_y = 1. The posterior is
            the same, but a solver with few iterations then weighs the variables by their noise.
    """

    def __init__(self, observations: List[Dict], whiten: bool = False):
        super().__init__()

        mask, (mean, std) = load_mask().numpy(), load_statistics()
        _, Y, X = mask.shape
        rows, cells, weights, y, cov_y, self.kept, start = [], [], [], [], [], [], 0
        self.centered = [obs.get("centered", False) for obs in observations]

        for obs in observations:
            channel = CHANNELS[obs["variable"]]
            mu, sigma = mean[channel].item(), std[channel].item()
            row, cell, weight, keep = footprint(obs["lat"], obs["lon"], obs["size"], mask[channel])
            rows.append(row + start)
            cells.append(cell + channel * Y * X)
            weights.append(weight)
            y.append((obs["values"][keep] - obs["bias"] - mu) / sigma)
            cov_y.append(np.full(keep.sum(), (obs["sigma"] / sigma) ** 2))
            if whiten:
                weights[-1], y[-1] = (v / (obs["sigma"] / sigma) for v in (weights[-1], y[-1]))
                cov_y[-1] = np.ones_like(cov_y[-1])
            if obs.get("centered", False) and keep.any():
                y[-1] = y[-1] - y[-1].mean()
            self.kept.append(keep)
            start += int(keep.sum())

        assert start > 0, "ERROR - There is no observation to assimilate."

        self.size = start
        self.sizes = [int(keep.sum()) for keep in self.kept]
        self.register_buffer("row", torch.as_tensor(np.concatenate(rows), dtype=torch.int64))
        self.register_buffer("cell", torch.as_tensor(np.concatenate(cells), dtype=torch.int64))
        self.register_buffer("weight", torch.as_tensor(np.concatenate(weights), dtype=torch.float32))
        self.register_buffer("y", torch.as_tensor(np.concatenate(y), dtype=torch.float32))
        self.register_buffer("cov_y", torch.as_tensor(np.concatenate(cov_y), dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        r"""Observes flattened standardized states.

        Arguments:
            x: (B, C * Y * X).

        Returns:
            y: (B, M).
        """
        y = torch.zeros(x.shape[0], self.size, dtype=x.dtype, device=x.device)
        y = y.index_add(1, self.row, x[:, self.cell] * self.weight.to(x.dtype))
        if not any(self.centered):
            return y
        parts = zip(y.split(self.sizes, dim=1), self.centered)
        return torch.cat([p - p.mean(dim=1, keepdim=True) if c and p.shape[1] else p for p, c in parts], dim=1)

    def misfit(self, x: Tensor) -> Tensor:
        r"""Computes the mean squared distance of states to the observations, in units of the noise, for each product.

        Arguments:
            x: Flattened standardized states (B, C * Y * X).

        Returns:
            misfit: Close to 1 when the states explain the observations up to their noise (B, products).
        """
        error = (self.y - self(x)).square() / self.cov_y
        return torch.stack([e.mean(dim=1) for e in error.split(self.sizes, dim=1)], dim=1)
