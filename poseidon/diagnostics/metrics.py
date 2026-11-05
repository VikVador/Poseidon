r"""Metrics of the ensembles of states."""

__all__ = [
    "ensemble_scores",
    "hypoxia_counts",
    "load_mixed_layer",
    "wasserstein",
]

import torch
import xarray as xr

from albus.metrics import skill, spread
from torch import Tensor

from poseidon.data import DATASET_REGION, DATASET_VARIABLES_OCEAN, Z
from poseidon.data.tools import get_paths_by_date


def ensemble_scores(x: Tensor, ensemble: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    r"""Compute the squared skill and spread of an ensemble over the sea, for each channel.

    Arguments:
        x        : True state (C, Y, X), in physical units.
        ensemble : Members of the ensemble (N, C, Y, X), in physical units.
        mask     : Land/sea mask of every channel (C, Y, X).

    Returns:
        mse      : Squared error of the ensemble mean, averaged over the sea (C,).
        variance : Unbiased variance of the members, averaged over the sea (C,).
    """

    # The squares are averaged over days before their square root is taken
    mse = skill(x, ensemble, "N C Y X", "N", "Y X", mask) ** 2
    variance = spread(ensemble, "N C Y X", "N", "Y X", mask) ** 2

    return mse, variance


def hypoxia_counts(
    x: Tensor,
    ensemble: Tensor,
    mask: Tensor,
    thresholds: list[float],
    levels: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Count the hypoxic voxels detected by each member of an ensemble, at each level.

    Arguments:
        x          : True oxygen (Z, Y, X) [mmol/m3].
        ensemble   : Oxygen of the members (N, Z, Y, X) [mmol/m3].
        mask       : Land/sea mask (Z, Y, X).
        thresholds : Detection thresholds [mmol/m3], the oxygen below a threshold being hypoxic.
        levels     : Number of upper levels in which each column is searched for hypoxia, all of them if None.

    Returns:
        counts   : True positives, false positives, false negatives and true negatives of the members (T, Z, 4).
        detected : Fraction of members finding hypoxia in the upper levels of each column (T, Y, X).
        truth    : Whether the truth is hypoxic in the upper levels of each column (T, Y, X).
    """

    sea = mask.bool()
    counts, detected, truth = [], [], []
    for threshold in thresholds:
        true, pred = (x < threshold) & sea, (ensemble < threshold) & sea
        counts.append(
            torch.stack(
                [
                    (pred & true).sum((0, 2, 3)),
                    (pred & ~true & sea).sum((0, 2, 3)),
                    (~pred & true).sum((0, 2, 3)),
                    (~pred & ~true & sea).sum((0, 2, 3)),
                ],
                dim=-1,
            )
        )
        detected.append(pred[:, :levels].any(1).float().mean(0))
        truth.append(true[:levels].any(0))

    return torch.stack(counts), torch.stack(detected), torch.stack(truth)


def load_mixed_layer(date: str, mask: Tensor) -> float:
    r"""Load the mixed layer depth of NEMO averaged over the sea, for a day.

    Arguments:
        date : Date string 'YYYY-MM-DD'.
        mask : Land/sea mask of the surface (Y, X).

    Returns:
        depth : Mean mixed layer depth over the sea [m].
    """

    path = next(p for p in get_paths_by_date()[date] if "grid_T" in p)
    with xr.open_dataset(path) as ds:
        mld = ds["mldr10_1"].isel(x=DATASET_REGION["x"], y=DATASET_REGION["y"], time_counter=0)
        mld = torch.as_tensor(mld.values, dtype=torch.float32)

    return float(mld[mask.bool()].mean())


# Channels of the oxygen in a state
CHANNELS_OXYGEN = slice(
    DATASET_VARIABLES_OCEAN.index("DOX") * Z, (DATASET_VARIABLES_OCEAN.index("DOX") + 1) * Z
)


def wasserstein(x: Tensor, y: Tensor, mask: Tensor, quantiles: int = 1000) -> Tensor:
    r"""Compute the 1-Wasserstein distance between the sea values of two sets of states, for each channel.

    Arguments:
        x         : First set of states (N, C, Y, X).
        y         : Second set of states (M, C, Y, X).
        mask      : Land/sea mask of every channel (C, Y, X).
        quantiles : Number of quantiles comparing the two distributions.

    Returns:
        distance : Mean absolute difference between the quantiles of the two distributions (C,).
    """

    q = torch.linspace(0.0005, 0.9995, quantiles, device=x.device, dtype=torch.float64)
    distances = []
    for c in range(x.shape[1]):
        sea = mask[c].bool()
        a, b = x[:, c][:, sea].flatten().double(), y[:, c][:, sea].flatten().double()
        distances.append((torch.quantile(a, q) - torch.quantile(b, q)).abs().mean())

    return torch.stack(distances).float()
