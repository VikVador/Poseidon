r"""Generate states from a checkpoint of the prior and draw them next to the simulation, to follow a training."""

import argparse
import numpy as np
import torch

from pathlib import Path

from poseidon.data import DATASET_VARIABLES
from poseidon.data.dataset import PoseidonDataset
from poseidon.data.weights import get_coordinates
from poseidon.diagnostics import NAMES
from poseidon.diagnostics.figures import channel, depth_label, plot_maps, save
from poseidon.diagnostics.generate import generate, load_denoiser
from poseidon.tools import assert_repository

# fmt: off
#
# One day per season of 2011, the year of the validation, and the depths of the maps [m]
DATES  = ["2011-01-15", "2011-04-15", "2011-07-15", "2011-10-15"]
DEPTHS = [0, 50]

# Every panel gets its own colour scale (2% and 98% quantiles), so that the small structures stand out
PER_PANEL = ("DOX", "CHL", "vosaline", "votemper", "ssh")


def generate_maps(checkpoint: str, folder: Path, members: int = 2, steps: int = 256, year: int = 2011) -> dict[str, np.ndarray]:
    r"""Generate states at fixed dates and seeds, and draw each variable at the surface and at 50 m.

    Arguments:
        checkpoint : Folder of the checkpoint in PATH_MODELS, e.g. 'PRIOR_..._ABCD/snapshots/00010000-0.100'.
        folder     : Folder of the figures, one PNG per variable and depth.
        members    : Number of states generated per date.
        steps      : Number of steps of the sampler.
        year       : Year of the dates, in the training split or, from 2018, in the validation split.

    Returns:
        fields : Drawn fields of the generated states (len(DATES), members, Y, X), keyed by 'var_depth', and of the
                 simulation (len(DATES), Y, X), keyed by 'simulation_var_depth' [physical units].
    """

    # Security
    assert members > 0, f"ERROR - members must be positive, got {members}."

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    denoiser = load_denoiser(checkpoint, device)
    dates    = [d.replace("2011", str(year)) for d in DATES]
    split    = "validation" if year >= 2018 else "training"
    days     = [PoseidonDataset(split, d, d, standardization=denoiser.standardization) for d in dates]
    mask     = days[0].mask.to(device)

    # The same noise at every checkpoint, so that the maps of two checkpoints differ only by the network
    torch.manual_seed(0)
    x_gen  = generate(denoiser, [d for d in dates for _ in range(members)], steps, batch_size=len(dates) * members)
    x_gen  = days[0].unstandardize(x_gen, [d for d in dates for _ in range(members)]).masked_fill(mask == 0, float("nan"))
    x_gen  = x_gen.unflatten(0, (len(dates), members))
    x_true = torch.stack([day[0][0] for day in days]).to(device)
    x_true = days[0].unstandardize(x_true, dates).masked_fill(mask == 0, float("nan"))

    _, _, depth = get_coordinates()
    fields = {}
    for var in DATASET_VARIABLES:
        for target in DEPTHS[: 1 if var == "ssh" else None]:
            level = int(np.abs(depth - target).argmin())
            c     = channel(var, level)
            maps  = {
                date: {"Simulation": x[c].cpu().numpy()} | {f"Generated #{i + 1}": g[i, c].cpu().numpy() for i in range(members)}
                for date, x, g in zip(dates, x_true, x_gen, strict=True)
            }
            save(plot_maps(maps, var, title=f"{NAMES[var]} ({depth_label(var, level)})", per_panel=var in PER_PANEL), folder / f"{var}_{target}m")
            fields[f"{var}_{target}m"] = x_gen[:, :, c].cpu().numpy()
            fields[f"simulation_{var}_{target}m"] = x_true[:, c].cpu().numpy()

    return fields


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Generate states from a checkpoint of the prior and draw them.")
    parser.add_argument("--checkpoint", "-m", type=str, required=True, help="Folder of the checkpoint in PATH_MODELS.")
    parser.add_argument("--folder", "-f", type=str, required=True, help="Folder of the figures.")
    parser.add_argument("--members", type=int, default=2, help="Number of states generated per date.")
    parser.add_argument("--steps", type=int, default=256, help="Number of steps of the sampler.")
    parser.add_argument("--year", type=int, default=2011, help="Year of the 4 dates, 2018 to 2020 for the validation split.")

    args   = parser.parse_args()
    assert_repository(Path(__file__).resolve().parents[2])
    folder = Path(args.folder)
    fields = generate_maps(args.checkpoint, folder, args.members, args.steps, args.year)

    # Only the drawn fields are kept, small enough to compare the checkpoints later, the states being regenerated at will
    np.savez_compressed(folder / "fields.npz", **fields)
