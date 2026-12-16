r"""From the summaries of the ensembles to the numbers of the figures, one compact file per figure."""

import numpy as np
import torch

from pathlib import Path
from torch import Tensor
from typing import Dict, List, Sequence, Tuple

# isort: split
from poseidon.config import PATH_RESULTS
from poseidon.data.observations import load_profiles
from poseidon.data.states import CHANNELS, load_dates, load_grid, load_states
from poseidon.diagnostics import DIAGNOSTICS_DATES_POSTERIOR, HYPOXIA, HYPOXIA_THRESHOLDS, SHELF_DEPTH
from poseidon.diagnostics.ensemble import list_dates, select_profiles
from poseidon.diagnostics.metrics import add_bottom, compute_distances, compute_spectra

# fmt: off
#
# Months of each season, and months of the hypoxia diagnostics
SEASONS = {"winter": [12, 1, 2], "spring": [3, 4, 5], "summer": [6, 7, 8], "fall": [9, 10, 11]}
MONTHS  = [6, 7, 8, 9]

# Years of the simulation compared with the prior
PERIODS = {"training": (1998, 2017), "validation": (2018, 2020), "test": (2021, 2022)}

# Ensembles of each figure, in the order of their axis in the gathered files
COMPARED = ["prior", "posterior-y", "posterior-ystar"]
PROFILED = ["prior", "posterior-L3", "posterior-L4"]

# How an ensemble becomes hypoxic or not: oxygen of the ensemble mean below the threshold, or of each member alone
RULES = ["mean", "member"]

# Deepest level of the maps, of the main numbers, and limit between the shallow and the deep seafloor [m]
DEPTH_MAPS, DEPTH_MAIN, DEPTH_SHALLOW = 25.0, 80.0, 50.0

# Days of the simulation standing for all seasons, in the Wasserstein distances
DAYS_YEARLY = 512
# fmt: on


def find_summaries(name: str, root: Path = PATH_RESULTS) -> Dict[str, Path]:
    r"""Lists the finished ensembles of an experiment, as {date: path of its summary}."""
    return {path.parent.name: path for path in sorted((root / name).glob("*/summary.npz"))}


def month(date: str) -> int:
    r"""Returns the month of a date, YYYY-MM-DD or MM-DD."""
    return int(date.split("-")[-2])


def season(date: str) -> int:
    r"""Returns the index of the season of a date."""
    return next(i for i, months in enumerate(SEASONS.values()) if month(date) in months)


def divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    r"""Divides two arrays, NaN where the denominator is zero."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def compute_scores(tp: np.ndarray, fp: np.ndarray, positive: np.ndarray, cells: np.ndarray) -> Dict[str, np.ndarray]:
    r"""Computes the detection scores of counts already summed over days, members or levels.

    Arguments:
        tp: Hypoxic cells of the simulation that are predicted hypoxic.
        fp: Other cells that are predicted hypoxic.
        positive: Hypoxic cells of the simulation.
        cells: Cells of the simulation.

    Returns:
        scores: Balanced accuracy, precision, recall and F1, NaN where they are not defined.
    """
    recall, negative = divide(tp, positive), cells - positive
    return {
        "balanced_accuracy": (recall + divide(negative - fp, negative)) / 2,
        "precision": divide(tp, tp + fp),
        "recall": recall,
        "f1": divide(2 * tp, tp + fp + positive),
    }


def compute_crps(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    r"""Computes the fair continuous ranked probability score, the absolute error for a single member.

    Arguments:
        x: Members (M, *).
        y: Observations (*).

    Returns:
        crps: (*).
    """
    M = len(x)
    error = np.abs(x - y).mean(axis=0)
    if M == 1:
        return error
    ranks = (2 * np.arange(1, M + 1) - M - 1).reshape(-1, *[1] * y.ndim)
    return error - (ranks * np.sort(x, axis=0)).sum(axis=0) / (M * (M - 1))


# ----------------------------------------------------------------------------------------------------------------------
# Ensembles against the simulation
# ----------------------------------------------------------------------------------------------------------------------


def compare_day(summary: Dict[str, np.ndarray], r: int, truth: Tensor) -> Dict[str, np.ndarray]:
    r"""Compares an ensemble with one day of the simulation.

    Arguments:
        summary: Summary of the ensemble.
        r: Index of the day among the days of the summary.
        truth: Simulation of the day in physical units, NaN where it is not valid (C, Y, X).

    Returns:
        mse, variance: Squared error of the ensemble mean and unbiased variance, mean over the sea (C).
        counts: True positive, false positive, positive and total cells, per rule, region, threshold and level, in cells
            (member rule: mean of the members) (4, 2, 2, T, 33).
        below: Fraction of the ensemble below each threshold, per rule, NaN where the simulation is (2, T, 33, Y, X).
        hypoxic: Whether the simulation is hypoxic, NaN where it is not valid (33, Y, X).
    """
    mean, M = torch.as_tensor(summary["mean"]), int(summary["members"])
    sea = truth.isfinite() & mean.isfinite()
    size = sea.sum(dim=(1, 2)).clamp(min=1)

    # A member and the mean of M members differ by the variance times (M + 1) / M when the ensemble is reliable
    variance = torch.as_tensor(summary["std"]).square() * (M + 1) / M
    mse, variance = (
        (torch.where(sea, v, 0.0).sum(dim=(1, 2), dtype=torch.float64) / size).numpy()
        for v in ((mean - truth).square(), variance)
    )

    oxygen = add_bottom(truth[:32])
    valid = oxygen.isfinite()
    thresholds = torch.tensor(HYPOXIA_THRESHOLDS)[:, None, None, None]
    below = torch.stack([(add_bottom(mean[:32]) < thresholds).float(), torch.as_tensor(summary["hypoxic"]) / M])
    hypoxic = torch.where(valid, (oxygen < HYPOXIA).float(), torch.nan)

    region = torch.stack([torch.ones(valid.shape[1:]), torch.as_tensor(load_grid()["seafloor"] <= SHELF_DEPTH).float()])
    positive = torch.nan_to_num(hypoxic)
    weights = torch.stack([positive, valid.float() - positive])
    counts = torch.einsum("rtlyx,klyx,gyx->krgtl", below.double(), weights.double(), region.double()).numpy()
    totals = torch.einsum("klyx,gyx->kgl", torch.stack([positive, valid.float()]).double(), region.double()).numpy()
    totals = np.broadcast_to(totals[:, None, :, None], counts.shape)

    return {
        "mse": mse,
        "variance": variance,
        "counts": np.concatenate([counts, totals]),
        "below": torch.where(valid, below, torch.nan).numpy(),
        "hypoxic": hypoxic.numpy(),
    }


def compare(name: str, root: Path = PATH_RESULTS) -> Dict[str, np.ndarray]:
    r"""Compares every ensemble of an experiment with the simulation, over the days of the posteriors.

    Arguments:
        name: Name of the experiment. The ensembles of the prior are compared with the same day of both test years.
        root: Folder of the results.

    Returns:
        dates: Days compared (D).
        mse, variance: See compare_day (D, C).
        counts: See compare_day (D, 4, 2, 2, T, 33).
        maps: Sums over the days of each summer month and over 0-25 m, per rule and threshold: fraction of the ensemble
            below the threshold where the simulation is hypoxic, then everywhere (2, 4, 2, T, Y, X).
        maps_simulation: Hypoxic cells then valid cells of the simulation (2, 4, Y, X).
        bottom, bottom_simulation: The same at the seafloor, over the summer (2, 2, T, Y, X) and (2, Y, X).
    """
    levels = load_grid()["depth"] <= DEPTH_MAPS
    T, C, (Y, X) = len(HYPOXIA_THRESHOLDS), CHANNELS["ssh"] + 1, load_grid()["seafloor"].shape

    # An experiment that is not generated yet counts no day, its scores are then not defined
    dates, days = [], {"mse": [], "variance": [], "counts": []}
    shapes = {"mse": (C,), "variance": (C,), "counts": (4, 2, 2, T, 33)}
    sums = {
        "maps": np.zeros((2, 4, 2, T, Y, X)),
        "maps_simulation": np.zeros((2, 4, Y, X)),
        "bottom": np.zeros((2, 2, T, Y, X)),
        "bottom_simulation": np.zeros((2, Y, X)),
    }

    for path in find_summaries(name, root).values():
        with np.load(path) as file:
            summary = {key: file[key] for key in ["mean", "std", "hypoxic", "members", "truth"]}
        for r, date in enumerate(summary["truth"].tolist()):
            if date not in DIAGNOSTICS_DATES_POSTERIOR:
                continue
            day = compare_day(summary, r, load_states([date])[0])
            dates.append(date)
            for key in days:
                days[key].append(day[key])

            if month(date) in MONTHS:
                below, hypoxic = np.nan_to_num(day["below"]), np.nan_to_num(day["hypoxic"])
                valid = np.isfinite(day["hypoxic"])
                for key, kept in [("maps", np.flatnonzero(levels)), ("bottom", [32])]:
                    both = np.stack([(below * hypoxic)[:, :, kept].sum(axis=2), below[:, :, kept].sum(axis=2)])
                    simulation = np.stack([hypoxic[kept].sum(axis=0), valid[kept].sum(axis=0)])
                    if key == "maps":
                        both, simulation = (
                            np.stack([v if m == month(date) else 0 * v for m in MONTHS], axis=1)
                            for v in (both, simulation)
                        )
                    sums[key] += both
                    sums[f"{key}_simulation"] += simulation

    order = np.argsort(dates).astype(int)
    days = {key: np.array(values).reshape(-1, *shapes[key])[order] for key, values in days.items()}
    return {"dates": np.array(dates, dtype=str)[order], **days, **sums}


def gather_skill(comparisons: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    r"""Gathers the skill, the spread and their ratio, for winter and summer.

    Information:
        The value of a season is the square root of the mean over its days of the squared errors (or of the variances),
        its band holds the quartiles of the daily values.

    Returns:
        values: Season value, then first and last quartile of the days, for the skill, the spread and the ratio, per
            experiment, season (winter, summer) and channel (3, 3, E, 2, C).
    """
    values = np.full((3, 3, len(comparisons), 2, comparisons[0]["mse"].shape[1]), np.nan)
    for e, comparison in enumerate(comparisons):
        seasons = np.array([season(date) for date in comparison["dates"].tolist()])
        for s, index in enumerate([0, 2]):
            mse, variance = (comparison[key][seasons == index] for key in ["mse", "variance"])
            if len(mse) == 0:
                continue
            for m, squares in enumerate([mse, variance]):
                values[0, m, e, s] = np.sqrt(squares.mean(axis=0))
                values[1:, m, e, s] = np.quantile(np.sqrt(squares), [0.25, 0.75], axis=0)
            values[0, 2, e, s] = values[0, 1, e, s] / values[0, 0, e, s]
            values[1:, 2, e, s] = np.quantile(np.sqrt(divide(variance, mse)), [0.25, 0.75], axis=0)
    return {"values": values}


def gather_detection(comparisons: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    r"""Gathers the scores of the summer hypoxia, the best rule and the best second threshold.

    Information:
        The counts are summed over the days, then over the levels above 80 m for the main numbers, before any ratio. The
        rule and the second threshold are those of the highest F1 of the posterior with y, on the shelf, above 80 m.

    Returns:
        balanced_accuracy, precision, recall, f1: Per experiment, rule, region (domain, shelf), threshold and level, the
            33rd level being the seafloor (E, 2, 2, T, 33).
        main_...: The same scores for all the levels above 80 m (E, 2, 2, T).
        positive, cells: Cells of the simulation, per experiment, region and level (E, 2, 33).
        rule, threshold: Indices of the best rule and of the best second threshold.
    """
    counts = np.stack([
        comparison["counts"][[month(date) in MONTHS for date in comparison["dates"].tolist()]].sum(axis=0)
        for comparison in comparisons
    ])
    main = counts[..., :32][..., load_grid()["depth"] <= DEPTH_MAIN].sum(axis=-1)
    scores = compute_scores(*np.moveaxis(counts, 1, 0))
    main_scores = compute_scores(*np.moveaxis(main, 1, 0))

    f1 = np.nan_to_num(main_scores["f1"][COMPARED.index("posterior-y"), :, 1])
    rule, threshold = np.unravel_index(f1.argmax(), f1.shape)
    return {
        **scores,
        **{f"main_{key}": value for key, value in main_scores.items()},
        "positive": counts[:, 2, 0, :, 0],
        "cells": counts[:, 3, 0, :, 0],
        "rule": rule,
        "threshold": threshold,
    }


def gather_maps(comparisons: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    r"""Gathers the monthly maps of 0-25 m, the cells below the seafloor being left out.

    Returns:
        density: Hypoxic cells of the simulation among the valid ones, per month [%] (4, Y, X).
        precision: Precision per experiment, month, rule and threshold, NaN where nothing is predicted hypoxic [%]
            (E, 4, 2, T, Y, X).
    """
    hypoxic, cells = comparisons[COMPARED.index("posterior-y")]["maps_simulation"]
    precision = np.stack([100 * divide(*comparison["maps"]) for comparison in comparisons])
    return {"density": 100 * divide(hypoxic, cells), "precision": precision.astype(np.float32)}


def gather_bottom(comparisons: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    r"""Gathers the hypoxia of the seafloor, where it is above the last level of the simulation (125 m).

    Returns:
        simulation: Hypoxic days of the summer at the seafloor in the simulation [%] (Y, X).
        frequency: The same in each ensemble, per experiment, rule and threshold [%] (E, 2, T, Y, X).
        balanced_accuracy, precision, recall, f1: Per experiment, rule and threshold, for a seafloor shallower than
            50 m, then deeper (E, 2, T, 2).
    """
    hypoxic, cells = comparisons[COMPARED.index("posterior-y")]["bottom_simulation"]
    shallow = load_grid()["seafloor"] < DEPTH_SHALLOW
    frequency, counts = [], []
    for comparison in comparisons:
        tp, predicted = comparison["bottom"]
        totals = np.broadcast_to(comparison["bottom_simulation"][:, None, None], (2, *tp.shape))
        frequency.append(100 * divide(predicted, totals[1]))
        fields = np.stack([tp, predicted - tp, *totals])
        counts.append(np.stack([fields[..., depth].sum(axis=-1) for depth in (shallow, ~shallow)], axis=-1))
    return {
        "simulation": 100 * divide(hypoxic, cells),
        "frequency": np.stack(frequency).astype(np.float32),
        **compute_scores(*np.stack(counts, axis=1)),
    }


# ----------------------------------------------------------------------------------------------------------------------
# Simulation alone
# ----------------------------------------------------------------------------------------------------------------------


def vertical_mean(x: np.ndarray) -> np.ndarray:
    r"""Averages the valid levels of the four ocean variables, NaN on land, (*, C, Y, X) to (*, 4, Y, X)."""
    x = x[..., : CHANNELS["ssh"], :, :].reshape(*x.shape[:-3], 4, 32, *x.shape[-2:])
    valid = np.isfinite(x)
    return divide(np.where(valid, x, 0).sum(axis=-3, dtype=np.float64), valid.sum(axis=-3))


def gather_simulation(dates: Sequence[str] = None, device: str = "cuda") -> Dict[str, np.ndarray]:
    r"""Computes what only depends on the simulation, on the same days of the year as the prior.

    Arguments:
        dates: Days of the year (MM-DD), those of the prior by default.
        device: Device of the distances and of the spectra.

    Returns:
        dates: Days of the year (D).
        wasserstein: Distance between even and odd training years, then between the day and all seasons (D, 2, C).
        spectra, wavelengths: Mean spectra of the training years (D, C, K) and (K).
        seasons: Mean of the water column, per period and season, for the four ocean variables (3, 4, 4, Y, X).
        bottom: Mean oxygen of the summer at the seafloor, per period [mmol/m³] (3, Y, X).
        bottom_hypoxic: Hypoxic days of the summer at the seafloor, per period [%] (3, Y, X).
        climatology: Mean of the training years at the in situ profiles, at the closest day of the year (P, 4, 32).
    """
    dates = list(dates or list_dates("none"))
    training = [date for date, (split, _) in load_dates().items() if split == "training"]
    index = np.linspace(0, len(training) - 1, min(DAYS_YEARLY, len(training))).round().astype(int)
    yearly = load_states([training[i] for i in index]).to(device)
    climatology = np.full((len(load_profiles()["date"]), 4, 32), np.nan, dtype=np.float32)
    distances, spectra, sums = [], [], {}

    def accumulate(key: str, index: Tuple[int, ...], size: Tuple[int, ...], values: np.ndarray) -> None:
        r"""Adds fields to a running mean that ignores the missing values."""
        total, count = sums.setdefault(
            key, (np.zeros((*size, *values.shape[1:])), np.zeros((*size, *values.shape[1:])))
        )
        total[index] += np.nansum(values, axis=0)
        count[index] += np.isfinite(values).sum(axis=0)

    for date in dates:
        for p, (first, last) in enumerate(PERIODS.values()):
            days = [f"{year}-{date}" for year in range(first, last + 1)]
            days = [day for day in days if day in load_dates()]
            x = load_states(days)
            accumulate("seasons", (p, season(date)), (3, 4), vertical_mean(x.numpy()))
            if month(date) in MONTHS:
                bottom = add_bottom(x[:, :32])[:, 32].numpy()
                accumulate("bottom", (p,), (3,), bottom)
                accumulate(
                    "bottom_hypoxic", (p,), (3,), np.where(np.isfinite(bottom), 100.0 * (bottom < HYPOXIA), np.nan)
                )

            if p == 0:
                profiles = select_profiles(date)
                columns = x[:, : CHANNELS["ssh"], profiles["row"], profiles["column"]].numpy()
                mean = divide(np.nansum(columns, axis=0), np.isfinite(columns).sum(axis=0))
                climatology[profiles["index"]] = mean.T.reshape(-1, 4, 32)

                x = x.to(device)
                even = torch.tensor([int(day[:4]) % 2 == 0 for day in days], device=device)
                distances.append(np.stack([compute_distances(x[even], x[~even]), compute_distances(x, yearly)]))
                wavelengths, spectrum = compute_spectra(x)
                spectra.append(spectrum)

    return {
        "dates": np.array(dates),
        "wasserstein": np.stack(distances),
        "spectra": np.stack(spectra),
        "wavelengths": wavelengths,
        "climatology": climatology,
        **{key: divide(total, count).astype(np.float32) for key, (total, count) in sums.items()},
    }


# ----------------------------------------------------------------------------------------------------------------------
# Prior against the simulation, and in situ profiles
# ----------------------------------------------------------------------------------------------------------------------


def gather_prior(simulation: Dict[str, np.ndarray], root: Path = PATH_RESULTS) -> Dict[str, Dict[str, np.ndarray]]:
    r"""Gathers the seasonal means, the distances and the spectra of the prior, next to those of the simulation.

    Returns:
        seasons: 'simulation' per period and season, 'prior' per season, for the ocean variables (3, 4, 4, Y, X) and
            (4, 4, Y, X).
        distributions: 'wasserstein', quartiles over the days of W1, W2 and W3, for winter and summer (3, 3, 2, C), and
            'spectra', of the simulation then of the prior, for winter and summer (2, 2, C, K).
    """
    paths = find_summaries("prior", root)
    dates = [date for date in simulation["dates"].tolist() if date in paths]
    kept = np.isin(simulation["dates"], dates)
    means, distances, spectra = [[] for _ in SEASONS], [], []
    for date in dates:
        with np.load(paths[date]) as file:
            means[season(date)].append(vertical_mean(file["mean"]).astype(np.float32))
            distances.append(file["wasserstein"])
            spectra.append(file["spectra"])

    seasons = np.array([season(date) for date in dates])
    distances = np.concatenate([simulation["wasserstein"][kept], np.stack(distances)[:, None]], axis=1)
    spectra = np.stack([simulation["spectra"][kept], np.stack(spectra)], axis=1)
    shape = simulation["seasons"].shape[-3:]

    return {
        "seasons": {
            "simulation": simulation["seasons"],
            "prior": np.stack([np.mean(m, axis=0) if m else np.full(shape, np.nan) for m in means]).astype(np.float32),
        },
        "distributions": {
            "wasserstein": np.stack(
                [
                    np.quantile(distances[seasons == s], [0.25, 0.5, 0.75], axis=0)
                    if (seasons == s).any()
                    else np.full((3, *distances.shape[1:]), np.nan)
                    for s in (0, 2)
                ],
                axis=2,
            ),
            "spectra": np.stack(
                [
                    spectra[seasons == s].mean(axis=0) if (seasons == s).any() else np.full(spectra.shape[1:], np.nan)
                    for s in (0, 2)
                ],
                axis=1,
            ),
            "wavelengths": simulation["wavelengths"],
        },
    }


def gather_profiles(simulation: Dict[str, np.ndarray], root: Path = PATH_RESULTS) -> Dict[str, np.ndarray]:
    r"""Compares the climatology, the simulation, the prior and the posteriors with the in situ profiles.

    Information:
        The errors only use the depths where every estimate exists, so that all are judged on the same measurements. An
        experiment without any ensemble is left out. The variables are the oxygen, the salinity and the temperature.

    Returns:
        measured: In situ values on the levels (P, 3, 32).
        single: Climatology, then simulation (2, P, 3, 32).
        quantiles: Quartiles of the members of PROFILED (3, E, P, 3, 32).
        rmse, crps: Of the climatology, the simulation, then PROFILED, per variable and level (2 + E, 3, 32).
        main_rmse, main_crps: The same over all the levels (2 + E, 3).
        count: Number of measurements compared (3, 32).
        observed: Whether each surface variable was assimilated: CHL, vosaline, votemper, ssh (E, P, 4).
    """
    profiles = load_profiles()
    names, channels = ["DOX", "vosaline", "votemper"], [0, 2, 3]
    measured = np.stack([profiles[name] for name in names], axis=1)
    P = len(measured)

    truth = np.full((P, 3, 32), np.nan, dtype=np.float32)
    for date in sorted(set(profiles["date"].tolist()) & set(load_dates())):
        index = np.flatnonzero(profiles["date"] == date)
        x = load_states([date])[0, : CHANNELS["ssh"], profiles["row"][index], profiles["column"][index]]
        truth[index] = x.T.reshape(-1, 4, 32)[:, channels].numpy()
    single = np.stack([simulation["climatology"][:, channels], truth])

    quantiles = np.full((3, len(PROFILED), P, 3, 32), np.nan, dtype=np.float32)
    means, scores = np.full((2, len(PROFILED), P, 3, 32), np.nan, dtype=np.float32)
    observed = np.zeros((len(PROFILED), P, 4), dtype=bool)
    for e, name in enumerate(PROFILED):
        for path in find_summaries(name, root).values():
            with np.load(path) as file:
                if "columns" not in file.files:
                    continue
                index, x = file["profile"], np.moveaxis(file["columns"], 1, 0)[:, :, channels]
                observed[e, index] = np.isin(["CHL", "vosaline", "votemper", "ssh"], file["observed"])
            quantiles[:, e, index] = np.quantile(x, [0.25, 0.5, 0.75], axis=0)
            means[e, index] = x.mean(axis=0)
            scores[e, index] = compute_crps(x, measured[index])

    errors = np.concatenate([single, means]) - measured
    scores = np.concatenate([np.abs(errors[:2]), scores])
    valid = np.isfinite(errors) & np.isfinite(scores)
    common = valid[valid.any(axis=(1, 2, 3))].all(axis=0)
    squares, scores = np.where(common, errors, 0.0) ** 2, np.where(common, scores, 0.0)
    count = common.sum(axis=0)
    return {
        "measured": measured,
        "single": single,
        "quantiles": quantiles,
        "rmse": np.sqrt(divide(squares.sum(axis=1), count)),
        "crps": divide(scores.sum(axis=1), count),
        "main_rmse": np.sqrt(divide(squares.sum(axis=(1, 3)), count.sum(axis=-1))),
        "main_crps": divide(scores.sum(axis=(1, 3)), count.sum(axis=-1)),
        "count": count,
        "observed": observed,
    }


def save(name: str, arrays: Dict[str, np.ndarray], root: Path = PATH_RESULTS) -> None:
    r"""Saves the numbers of a figure in the folder of the gathered results."""
    (root / "gathered").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "gathered" / f"{name}.npz", **arrays)


def load(name: str, root: Path = PATH_RESULTS) -> Dict[str, np.ndarray]:
    r"""Loads the numbers of a figure."""
    with np.load(root / "gathered" / f"{name}.npz") as file:
        return {key: file[key] for key in file.files}


def gather(parts: Sequence[str], root: Path = PATH_RESULTS) -> List[str]:
    r"""Gathers the results of the finished ensembles, after the simulation.

    Arguments:
        parts: What to gather among 'comparison', 'prior' and 'profiles'.
        root: Folder of the results.

    Returns:
        names: Names of the files written in root / 'gathered'.
    """
    files = {}
    if "comparison" in parts:
        comparisons = [compare(name, root) for name in COMPARED]
        files["skill"] = gather_skill(comparisons)
        files["detection"] = gather_detection(comparisons)
        files["hypoxia_maps"] = gather_maps(comparisons)
        files["bottom"] = gather_bottom(comparisons)
    if "prior" in parts:
        files.update(gather_prior(load("simulation", root), root))
    if "profiles" in parts:
        files["profiles"] = gather_profiles(load("simulation", root), root)
    for name, arrays in files.items():
        save(name, arrays, root)
    return list(files)
