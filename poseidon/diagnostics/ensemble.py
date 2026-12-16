r"""One ensemble: a date and a kind of observations, from the generation to its summary on disk."""

import numpy as np
import time
import torch
import zlib

from typing import Dict, List, Sequence

# isort: split
from poseidon.config import PATH_RESULTS
from poseidon.data.observations import load_profiles, load_satellite
from poseidon.data.states import load_dates, load_states, standardize
from poseidon.diagnostics import (
    DIAGNOSTICS_DATES_POSTERIOR,
    DIAGNOSTICS_DATES_PRIOR,
    DIAGNOSTICS_DATES_PRIOR_MEAN_VAR,
)
from poseidon.diagnostics.generate import generate_ensemble, load_denoiser
from poseidon.diagnostics.metrics import summarize
from poseidon.diffusion.idealized import draw_observations
from poseidon.diffusion.operator import ObservationOperator

# Kinds of observations: none (prior), idealized (y), idealized on the grid of the simulation (ystar), satellite
OBSERVATIONS = ["none", "y", "ystar", "L3", "L4"]


def day_of_year(date: str) -> int:
    r"""Returns the day of the year of a date (YYYY-MM-DD or MM-DD), without leap days (02-29 counts as 02-28)."""
    month, day = (int(v) for v in date.split("-")[-2:])
    return sum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][: month - 1]) + min(day, 28 if month == 2 else 31)


def list_dates(observations: str) -> List[str]:
    r"""Lists the dates of an experiment: days of the year for the prior (MM-DD), days otherwise (YYYY-MM-DD)."""
    assert observations in OBSERVATIONS, f"ERROR - Unknown observations {observations}."
    if observations == "none":
        return sorted(DIAGNOSTICS_DATES_PRIOR + DIAGNOSTICS_DATES_PRIOR_MEAN_VAR)
    if observations in ["y", "ystar"]:
        return DIAGNOSTICS_DATES_POSTERIOR
    return sorted(set(load_profiles()["date"].tolist()))


def select_profiles(date: str) -> Dict[str, np.ndarray]:
    r"""Selects the in situ profiles of a day, or the ones closest to a day of the year for the prior (MM-DD)."""
    profiles = load_profiles()
    if len(date) == 10:
        selected = profiles["date"] == date
    else:
        days = np.array([day_of_year(d) for d in list_dates("none")])
        closest = [days[np.argmin(np.abs(days - day_of_year(d)))] for d in profiles["date"].tolist()]
        selected = np.array(closest) == day_of_year(date)
    index = np.flatnonzero(selected)
    return {"index": index, "row": profiles["row"][index], "column": profiles["column"][index]}


def load_observations(date: str, kind: str, generator: torch.Generator) -> List[Dict]:
    r"""Gathers the observations of a day.

    Arguments:
        date: Day to observe (YYYY-MM-DD).
        kind: One of OBSERVATIONS but 'none'.
        generator: Random generator of the noise of idealized observations.

    Returns:
        observations: One entry per available variable, see ObservationOperator.
    """
    if kind in ["y", "ystar"]:
        return draw_observations(load_states([date])[0], kind == "ystar", generator)
    products = [load_satellite(date, var, kind) for var in ["CHL", "vosaline", "votemper", "ssh"]]
    return [product for product in products if len(product["values"]) > 0]


def run_ensemble(
    name: str,
    date: str,
    observations: str,
    members: int,
    batch_size: int,
    iterations: int = 1,
    whiten: bool = False,
    kept_dates: Sequence[str] = (),
    kept_members: int = 16,
    steps: int = 256,
) -> None:
    r"""Generates an ensemble, computes its summary, then discards its members but on the kept dates.

    Arguments:
        name: Name of the experiment, the folder of its results.
        date: Day of the ensemble, MM-DD for the prior and YYYY-MM-DD otherwise.
        observations: Kind of observations, one of OBSERVATIONS.
        members: Number of members.
        batch_size: Number of members generated at once.
        iterations: Number of iterations of the solver of MMPS.
        whiten: Whether the solver works on observations divided by their noise.
        kept_dates: Dates whose first members are saved, for the figures of samples.
        kept_members: Number of members saved on these dates.
        steps: Number of steps of the sampler.
    """
    folder = PATH_RESULTS / name / date
    if (folder / "summary.npz").exists():
        print(f"{name} {date}: already done.")
        return

    folder.mkdir(parents=True, exist_ok=True)
    start, prior = time.time(), observations == "none"

    # Same observations and same initial noise whenever the same date is generated again
    seed = zlib.crc32(date.encode())
    operator = None
    if not prior:
        products = load_observations(date, observations, torch.Generator().manual_seed(seed))
        operator = ObservationOperator(products, whiten=whiten)
        arrays = {
            f"{product['variable']}_{key}": product[key][keep]
            for product, keep in zip(products, operator.kept)
            for key in ["lat", "lon", "values"]
        }
        np.savez_compressed(folder / "observations.npz", **arrays)

    x = generate_ensemble(
        denoiser=load_denoiser(),
        date=f"2021-{date}" if prior else date,
        members=members,
        batch_size=batch_size,
        operator=operator,
        iterations=iterations,
        steps=steps,
        seed=seed,
    )
    seconds = time.time() - start

    # The prior is compared with the same day of the two test years, and of every training year
    days = [f"{year}-{date}" for year in range(1998, 2023)] if prior else [date]
    days = [day for day in days if day in load_dates()]
    truth = [day for day in days if not prior or day >= "2021"]
    reference = [day for day in days if prior and day < "2018"]

    summary = summarize(
        x.cuda(),
        truth=load_states(truth).cuda() if truth else None,
        reference=load_states(reference).cuda() if reference else None,
        profiles=select_profiles(date),
    )

    if operator is not None:
        chunks = [operator.misfit(standardize(chunk.cuda()).flatten(1)) for chunk in x.split(16)]
        summary["misfit"] = torch.cat(chunks).cpu().numpy()

    if date in kept_dates:
        np.save(folder / "members.npy", x[:kept_members].numpy())

    # Written under another name first, so that a killed job never leaves a truncated summary
    np.savez_compressed(
        folder / "partial.npz",
        truth=np.array(truth),
        observed=np.array([] if prior else [p["variable"] for p in products]),
        members=members,
        seconds=seconds,
        **summary,
    )
    (folder / "partial.npz").rename(folder / "summary.npz")
    memory = torch.cuda.max_memory_allocated() / 2**30
    print(f"{name} {date}: {members} members in {seconds / 60:.1f} min, {memory:.1f} GB of GPU memory.")
