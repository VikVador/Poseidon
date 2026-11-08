r"""Generate states from the diffusion prior p(x | d), compare them with states of the simulation and log the figures to WandB."""

import argparse
import numpy as np
import torch
import wandb

from albus.metrics import power_spectrum
from dawgz import job, schedule

import poseidon

from poseidon.config import PATH_DIAGNOSTICS
from poseidon.data import DATASET_VARIABLES, DATASET_VARIABLES_OCEAN
from poseidon.data.dataset import PoseidonDataset
from poseidon.diagnostics import NAMES, SEASONS
from poseidon.diagnostics.figures import (
    channel,
    depth_label,
    levels_shown,
    plot_distances,
    plot_maps,
    plot_spectra,
    save,
)
from poseidon.diagnostics.generate import generate, load_denoiser
from poseidon.diagnostics.metrics import wasserstein
from poseidon.tools import freeze_modules, load_configuration

# Variables whose panels each get their own colour scale, so that their structures stand out
PER_PANEL = ("DOX", "votemper")


# fmt: off
#
def diagnose_prior(checkpoint: str, config_prior: dict, config_wandb: dict) -> None:
    r"""Generate states from the prior, and draw each variable at several depths next to states of the simulation.

    Arguments:
        checkpoint   : Folder of the checkpoint in PATH_MODELS, e.g. 'PRIOR_hc1024_hb16_ps4__ABCD/ema'.
        config_prior : Number of generated and reference states, sampling steps and batch size.
        config_wandb : Weights & Biases entity, project and mode.
    """

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    denoiser = load_denoiser(checkpoint, device)
    dataset  = PoseidonDataset(config_prior["split"], *(config_prior["dates"] or [None, None]), standardization=denoiser.standardization)
    # The sampler names the folder, the default one (deterministic, 256 steps) keeping the name of the first runs
    corrections = config_prior.get("corrections", 0)
    sampler     = f"eta{config_prior['eta']:g}" + (f"-pc{corrections}" if corrections else "") + ("" if config_prior["steps"] == 256 else f"-s{config_prior['steps']}")
    folder      = PATH_DIAGNOSTICS / checkpoint.replace("/", "-") / f"prior-{sampler}"

    # Two disjoint sets of days of the simulation, drawn at random but always the same, and generated states
    generator = torch.Generator().manual_seed(0)
    days      = torch.randperm(len(dataset), generator=generator)[: 2 * config_prior["members"]].tolist()
    x_true    = torch.stack([dataset[i][0] for i in days]).to(device)
    dates     = [dataset[i][1] for i in days]

    # Each generated state shares the date of a day of the first set, so that both sample p(x | d) at the same dates
    torch.manual_seed(0)
    x_gen = generate(denoiser, dates[: config_prior["members"]], config_prior["steps"], config_prior["batch_size"], eta=config_prior["eta"], corrections=corrections, delta=config_prior.get("delta", 0.01))
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(x_gen.cpu(), folder / "samples.pt")

    # Back to physical units, with NaN on land
    mask   = dataset.mask.to(device)
    x_true = dataset.unstandardize(x_true, dates).masked_fill(mask == 0, float("nan"))
    x_gen  = dataset.unstandardize(x_gen, dates[: config_prior["members"]]).masked_fill(mask == 0, float("nan"))
    x_a, x_b = x_true[: config_prior["members"]], x_true[config_prior["members"] :]

    images = {}

    # Four days of the simulation spread over the dates of the dataset, next to states generated at their dates
    shown      = config_prior["shown"]
    indices    = np.linspace(0, len(dataset) - 1, 4).round().astype(int).tolist()
    days_shown = [dataset[i][1] for i in indices]
    x_shown    = torch.stack([dataset[i][0] for i in indices]).to(device)
    x_shown    = dataset.unstandardize(x_shown, days_shown).masked_fill(mask == 0, float("nan"))
    g_shown    = generate(denoiser, [d for d in days_shown for _ in range(shown)], config_prior["steps"], config_prior["batch_size"], eta=config_prior["eta"], corrections=corrections, delta=config_prior.get("delta", 0.01))
    g_shown    = dataset.unstandardize(g_shown, [d for d in days_shown for _ in range(shown)]).masked_fill(mask == 0, float("nan")).unflatten(0, (len(days_shown), shown))

    for var in DATASET_VARIABLES:
        for level in levels_shown(var)[::2]:
            c = channel(var, level)
            maps = {
                d: {"Simulation": x[c].cpu().numpy()} | {f"Generated #{i + 1}": g[i, c].cpu().numpy() for i in range(shown)}
                for d, x, g in zip(days_shown, x_shown, g_shown, strict=True)
            }
            name = f"samples_{var}_{level}"
            save(plot_maps(maps, var, title=f"{NAMES[var]} ({depth_label(var, level)})", per_panel=var in PER_PANEL), folder / name)
            images[f"Prior/Samples {var} ({depth_label(var, level)})"] = wandb.Image(str(folder / f"{name}.png"))

    # Seasonal means of the generated states and of the days of the simulation, at the same dates
    months = torch.tensor([int(d[5:7]) for d in dates[: config_prior["members"]]])
    means  = {}
    for season, selected in SEASONS.items():
        keep = torch.isin(months, torch.tensor(selected)).to(device)
        if keep.any():
            means[season.capitalize()] = (x_a[keep].mean(0), x_gen[keep].mean(0))

    for var in DATASET_VARIABLES:
        for level in levels_shown(var)[::2]:
            c = channel(var, level)
            maps = {
                season: {"Simulation": a[c].cpu().numpy(), "Generated": g[c].cpu().numpy()}
                for season, (a, g) in means.items()
            }
            name = f"means_{var}_{level}"
            save(plot_maps(maps, var, title=f"{NAMES[var]}, seasonal means ({depth_label(var, level)})"), folder / name)
            images[f"Prior/Seasonal means {var} ({depth_label(var, level)})"] = wandb.Image(str(folder / f"{name}.png"))

    # The distance between two sets of days of the simulation is the target, that of the generated states the error
    distances = {
        "Generated / simulation" : wasserstein(x_gen, x_a, mask).cpu().numpy(),
        "Simulation / simulation": wasserstein(x_b, x_a, mask).cpu().numpy(),
    }
    np.savez(folder / "distances.npz", **distances)
    save(plot_distances(distances, DATASET_VARIABLES_OCEAN), folder / "distances")
    images["Prior/Wasserstein distances"] = wandb.Image(str(folder / "distances.png"))

    spectra = {
        "Simulation": power_spectrum(x_a, "N C Y X", "Y X", mask).cpu().numpy(),
        "Generated" : power_spectrum(x_gen, "N C Y X", "Y X", mask).cpu().numpy(),
    }
    for level in (0, 20):
        save(plot_spectra(spectra, DATASET_VARIABLES, level), folder / f"spectra_{level}")
        images[f"Prior/Power spectra (level {level})"] = wandb.Image(str(folder / f"spectra_{level}.png"))

    wandb.init(**config_wandb, name=f"{checkpoint.replace('/', '-')}-prior-{sampler}", job_type="diagnostics")
    wandb.log(images)
    wandb.finish()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Generate and draw states from the diffusion prior.")
    parser.add_argument("--config", "-c", type=str, required=True, help="Path to the .yml configuration, e.g. configs/diagnostics.yml.")
    parser.add_argument("--checkpoint", "-m", type=str, required=True, help="Folder of the checkpoint in PATH_MODELS, e.g. PRIOR_hc1024_hb16_ps4__ABCD/ema.")
    parser.add_argument("--backend", "-b", type=str, default="slurm", choices=["slurm", "async"], help="Computation backend.")

    args   = parser.parse_args()
    config = load_configuration(args.config)[0]

    @job(**config["Cluster"])
    def prior() -> None:
        r"""Generate and draw states from the prior."""
        diagnose_prior(args.checkpoint, config["Prior"], config["WandB"])

    freeze_modules([poseidon])
    schedule(prior, name="POS-DIAG-PRIOR", backend=args.backend, export="ALL")
