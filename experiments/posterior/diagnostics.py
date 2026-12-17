r"""Sample the posterior p(x | y, d) of the states given idealized satellite observations, and measure its skill."""

import argparse
import numpy as np
import time
import torch
import wandb

from datetime import date as Date
from dawgz import after, job, schedule
from pathlib import Path
from shaggy.tools import load_config

import poseidon

from poseidon.config import PATH_DIAGNOSTICS, PATH_MODELS
from poseidon.data import DATASET_VARIABLES, DATASET_VARIABLES_OCEAN, Z
from poseidon.data.dataset import PoseidonDataset
from poseidon.data.weights import get_coordinates
from poseidon.diagnostics import NAMES, SEASONS
from poseidon.diagnostics.figures import (
    channel,
    depth_label,
    levels_shown,
    plot_hypoxia,
    plot_hypoxia_maps,
    plot_maps,
    plot_observations,
    plot_scores,
    save,
)
from poseidon.diagnostics.generate import generate, load_denoiser
from poseidon.diagnostics.metrics import (
    CHANNELS_OXYGEN,
    ensemble_scores,
    hypoxia_counts,
    load_mixed_layer,
)
from poseidon.observation import OBSERVATIONS, SatelliteObservation
from poseidon.tools import assert_repository, freeze_modules, load_configuration

# fmt: off
#
# Detection thresholds of the hypoxia [mmol/m3], and depth [m] down to which the maps search the columns for hypoxia
THRESHOLDS    = [63.0, 80.0]
DEPTH_HYPOXIA = 25.0


def get_folder(checkpoint: str, config: dict) -> Path:
    r"""Find the folder of the diagnostics of a checkpoint, for a split and a type of observations.

    Arguments:
        checkpoint : Folder of the checkpoint in PATH_MODELS.
        config     : Evaluation configuration.

    Returns:
        folder : Folder of the diagnostics.
    """
    observations = "full" if config["full"] else "satellite"
    return PATH_DIAGNOSTICS / checkpoint.replace("/", "-") / f"posterior-{config['split']}-{observations}"


def get_days(config: dict) -> list[int]:
    r"""Find the indices of the days of the split that are evaluated, one every stride days.

    Arguments:
        config : Evaluation configuration.

    Returns:
        days : Indices of the days.
    """
    return list(range(0, len(PoseidonDataset(config["split"])), config["stride"]))


def sample_posterior(checkpoint: str, config: dict, days: list[int]) -> None:
    r"""Generate the posterior p(x | y, d) and prior p(x | d) ensembles of each day, and save their scores.

    Arguments:
        checkpoint : Folder of the checkpoint in PATH_MODELS.
        config     : Evaluation configuration.
        days       : Indices of the days of the split.
    """

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    denoiser = load_denoiser(checkpoint, device)
    dataset  = PoseidonDataset(config["split"], standardization=denoiser.standardization)
    mask     = dataset.mask.to(device)
    folder   = get_folder(checkpoint, config)
    levels   = int((get_coordinates()[2] <= DEPTH_HYPOXIA).sum())

    # Hypoxia is searched on the shelf only, the columns reaching the deepest level being in the suboxic open sea
    shelf = mask[CHANNELS_OXYGEN] * (mask[CHANNELS_OXYGEN][-1] == 0)

    for i in days:
        start = time.time()
        x, d = dataset[i]
        x = x.to(device)

        # The noise of the observations and of the sampler depends on the day only
        torch.manual_seed(i)
        A        = SatelliteObservation(OBSERVATIONS, full=config["full"], statistics=dataset.statistics(d)).to(device)
        y        = A.observe(x[None])[0]
        dates    = [d] * config["members"]
        ensemble = generate(denoiser, dates, config["steps"], config["batch_size"], y=y, A=A, iterations=config["iterations"])
        prior    = generate(denoiser, dates, config["steps"], config["batch_size"])

        # Scores in physical units, chlorophyll included
        x_phy, ensemble_phy, prior = dataset.unstandardize(x, d), dataset.unstandardize(ensemble, d), dataset.unstandardize(prior, d)
        scores = [ensemble_scores(x_phy, e, mask) for e in (ensemble_phy, prior)]
        hypoxia = [hypoxia_counts(x_phy[CHANNELS_OXYGEN], e[:, CHANNELS_OXYGEN], shelf, THRESHOLDS, levels) for e in (ensemble_phy, prior)]

        (folder / "days").mkdir(parents=True, exist_ok=True)
        torch.save({
            "date"        : d,
            "members"     : config["members"],
            "mse"         : torch.stack([s[0] for s in scores]).cpu(),
            "variance"    : torch.stack([s[1] for s in scores]).cpu(),
            "counts"      : torch.stack([h[0] for h in hypoxia]).cpu(),
            "detected"    : torch.stack([h[1] for h in hypoxia]).cpu(),
            "truth"       : hypoxia[0][2].cpu(),
            "mixed_layer" : load_mixed_layer(d, mask[0].cpu()),
        }, folder / "days" / f"{d}.pt")

        print(f"{d} | {time.time() - start:.0f} s | {torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else 0:.1f} GB", flush=True)

        # A few days keep their observations and members, for the maps
        if i in config["shown"]:
            torch.save({"x": x.cpu(), "y": y.cpu(), "ensemble": ensemble[: config["shown_members"]].cpu()}, folder / "days" / f"{d}-states.pt")


def aggregate(checkpoint: str, config: dict, config_wandb: dict) -> None:
    r"""Gather the scores of every day, draw the figures of the paper and log them to WandB.

    Arguments:
        checkpoint   : Folder of the checkpoint in PATH_MODELS.
        config       : Evaluation configuration.
        config_wandb : Weights & Biases entity, project and mode.
    """

    folder  = get_folder(checkpoint, config)
    dataset = PoseidonDataset(config["split"], standardization=load_config(PATH_MODELS / checkpoint).get("standardization", "global"))
    mask    = dataset.mask
    days    = [torch.load(f) for f in sorted((folder / "days").glob("????-??-??.pt"))]
    months  = np.array([Date.fromisoformat(d["date"]).month for d in days])
    names   = ["Posterior", "Prior"]
    images  = {}

    for season, selected in {"all": list(range(1, 13)), **SEASONS}.items():
        keep = np.isin(months, selected)
        if not keep.any():
            continue

        # Daily scores, the median and quartiles over the days being drawn
        scores = {}
        for k, name in enumerate(names):
            mse      = torch.stack([d["mse"][k] for d, ok in zip(days, keep, strict=True) if ok]).numpy()
            variance = torch.stack([d["variance"][k] for d, ok in zip(days, keep, strict=True) if ok]).numpy()
            members  = days[0]["members"]
            scores[name] = {
                "skill"  : np.sqrt(mse),
                "spread" : np.sqrt(variance),
                "ratio"  : np.sqrt((members + 1) / members) * np.sqrt(variance / mse),
            }
            np.savez(folder / f"scores_{season}_{name.lower()}.npz", **scores[name])

        mixed_layer = np.quantile([d["mixed_layer"] for d, ok in zip(days, keep, strict=True) if ok], [0.25, 0.75])
        figure = plot_scores(scores, DATASET_VARIABLES_OCEAN, tuple(mixed_layer), title=f"{season.capitalize()} ({keep.sum()} days)")
        save(figure, folder / f"scores_{season}")
        images[f"Posterior/Scores ({season})"] = wandb.Image(str(folder / f"scores_{season}.png"))

    # Detection of the hypoxia from June to September, every member counting as a detection
    summer = np.isin(months, [6, 7, 8, 9])
    if summer.any():
        counts = torch.stack([d["counts"] for d, ok in zip(days, summer, strict=True) if ok]).sum(0).double()
        detection = {}
        for k, name in enumerate(names):
            for t, threshold in enumerate(THRESHOLDS):
                tp, fp, fn, tn = counts[k, t].unbind(-1)
                detection[rf"{name}, {threshold:g} $\mathrm{{mmol\,m^{{-3}}}}$"] = {
                    "precision"         : (tp / (tp + fp)).numpy(),
                    "recall"            : (tp / (tp + fn)).numpy(),
                    "balanced accuracy" : (0.5 * (tp / (tp + fn) + tn / (tn + fp))).numpy(),
                }
        np.savez(folder / "hypoxia.npz", **{f"{n}|{m}": v for n, s in detection.items() for m, v in s.items()})
        save(plot_hypoxia(detection, title=f"June to September, shelf ({summer.sum()} days)"), folder / "hypoxia")
        images["Posterior/Hypoxia"] = wandb.Image(str(folder / "hypoxia.png"))

        # Where hypoxia occurs in the upper water column each month, and how precisely the members find it there
        for t, threshold in enumerate(THRESHOLDS):
            density, precision = {}, {}
            for month in (6, 7, 8, 9):
                keep = [d for d, m in zip(days, months, strict=True) if m == month]
                if not keep:
                    continue
                truth    = torch.stack([d["truth"][t] for d in keep]).float()
                detected = torch.stack([d["detected"][0, t] for d in keep])
                name     = Date(2000, month, 1).strftime("%B")
                outside  = (mask[0] == 0) | (mask[Z - 1] == 1)
                density[name]   = (100 * truth.mean(0)).masked_fill(outside, float("nan")).numpy()
                precision[name] = ((detected * truth).sum(0) / detected.sum(0)).masked_fill(outside, float("nan")).numpy()
            name = f"hypoxia_maps_{threshold:g}"
            save(plot_hypoxia_maps(density, precision, title=rf"Hypoxia on the shelf above {DEPTH_HYPOXIA:g} m (threshold {threshold:g} $\mathrm{{mmol\,m^{{-3}}}}$)"), folder / name)
            images[f"Posterior/Hypoxia maps ({threshold:g})"] = wandb.Image(str(folder / f"{name}.png"))

    # Observations and members of the days kept for the maps
    A = SatelliteObservation(OBSERVATIONS, full=config["full"])
    for path in sorted((folder / "days").glob("*-states.pt")):
        states, d = torch.load(path), path.name[:10]
        fields = dict(zip(A.variables, [f[0] for f in A.fields(states["y"][None])], strict=True))
        save(plot_observations(fields, title=f"Observations ({d})"), folder / f"observations_{d}")
        images[f"Posterior/Observations ({d})"] = wandb.Image(str(folder / f"observations_{d}.png"))

        x = dataset.unstandardize(torch.cat([states["x"][None], states["ensemble"]]), d).masked_fill(mask == 0, float("nan"))
        for var in DATASET_VARIABLES:
            maps = {
                depth_label(var, level): {"Simulation": x[0, channel(var, level)].numpy()}
                | {f"Member #{m}": x[m, channel(var, level)].numpy() for m in range(1, len(x))}
                for level in levels_shown(var)
            }
            save(plot_maps(maps, var, title=f"{NAMES[var]} ({d})"), folder / f"members_{d}_{var}")
            images[f"Posterior/Members {var} ({d})"] = wandb.Image(str(folder / f"members_{d}_{var}.png"))

    wandb.init(**config_wandb, name=f"{checkpoint.replace('/', '-')}-{folder.name}", job_type="diagnostics")
    wandb.log(images)
    wandb.finish()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Sample the posterior given idealized satellite observations, and measure its skill.")
    parser.add_argument("--config", "-c", type=str, required=True, help="Path to the .yml configuration, e.g. configs/diagnostics.yml.")
    parser.add_argument("--checkpoint", "-m", type=str, required=True, help="Folder of the checkpoint in PATH_MODELS, e.g. PRIOR_hc1024_hb16_ps4__ABCD/ema.")
    parser.add_argument("--backend", "-b", type=str, default="slurm", choices=["slurm", "async"], help="Computation backend.")

    args    = parser.parse_args()
    assert_repository(Path(__file__).resolve().parents[2])
    config  = load_configuration(args.config)[0]
    cluster = config["Cluster"]
    days    = get_days(config["Evaluation"])
    chunks  = [days[i : i + config["Evaluation"]["days_per_job"]] for i in range(0, len(days), config["Evaluation"]["days_per_job"])]

    @job(array=len(chunks), **cluster["posterior"])
    def posterior(i: int) -> None:
        r"""Generate the posterior ensembles of the i-th chunk of days."""
        sample_posterior(args.checkpoint, config["Evaluation"], chunks[i])

    @after(posterior)
    @job(**cluster["figures"])
    def figures() -> None:
        r"""Gather the scores and draw the figures."""
        aggregate(args.checkpoint, config["Evaluation"], config["WandB"])

    freeze_modules([poseidon])
    schedule(figures, name="POS-DIAG-POST", backend=args.backend, export="ALL")
