r"""Rollouts of 10 days of the wavelet flow emulator from the first day of each month, as videos of the surface."""

import argparse
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import subprocess
import sys
import torch

from matplotlib.colors import LogNorm, Normalize
from omegaconf import OmegaConf
from pathlib import Path
from shaggy.tools import load_config, load_weights
from torch import Tensor

from poseidon.config import PATH_MODELS
from poseidon.data import Z
from poseidon.data.dataset import PoseidonDataset, untransform
from poseidon.data.weights import get_coordinates, get_weights_date, get_weights_stats
from poseidon.diagnostics import CMAPS, NAMES, UNITS
from poseidon.diagnostics.figures import _map
from poseidon.wavelets.data import CHANNELS, load_period, sea_mask

sys.path.insert(0, str(Path(__file__).parents[2] / "experiments" / "wavelet"))
from train import create_emulator  # noqa: E402

# fmt: off
#
# ----- Surface channel of each emulated variable, and the encoder of the videos
#
SURFACE = {
    "DOX"      : 0 * Z,
    "CHL"      : 1 * Z,
    "vosaline" : 2 * Z,
    "votemper" : 3 * Z,
}
FFMPEG = "/gpfs/home/acad/ulg-mast/vmangele/micromamba/envs/node/bin/ffmpeg"
# fmt: on


def physical(x: Tensor, dates: list[str], standardization: str = "global") -> Tensor:
    r"""Bring standardized ocean states back to physical units.

    Arguments:
        x               : Standardized states (T, C, Y, X), C = CHANNELS.
        dates           : Date of each state, for the daily standardization.
        standardization : 'global' or 'daily', as the training.

    Returns:
        x : States in physical units, same shape.
    """

    if standardization == "daily":
        mean, std = PoseidonDataset("training", standardization="daily").statistics(dates)
    else:
        mean, std = get_weights_stats()
    return untransform(x * std[..., :CHANNELS, :, :].to(x) + mean[..., :CHANNELS, :, :].to(x))


def rollout(
    emulator: torch.nn.Module,
    start: str,
    days: int,
    steps: int,
    order: int,
    standardization: str = "global",
) -> tuple[Tensor, Tensor, list[str]]:
    r"""Emulate a trajectory from the simulated state of a day, and load the simulated trajectory.

    Arguments:
        emulator : Wavelet flow.
        start    : First date (format: 'YYYY-MM-DD').
        days     : Number of emulated days.
        steps    : Number of solver steps per day.
        order    : Order of the Adams-Bashforth solver.
        standardization : 'global' or 'daily', as the training.

    Returns:
        truth     : Simulated states in physical units (days + 1, C, Y, X).
        generated : Emulated states in physical units (days + 1, C, Y, X).
        dates     : Dates of the states.
    """

    end = str(np.datetime64(start) + np.timedelta64(days, "D"))
    states, dates = load_period(start, end, "cuda", standardization)

    # Security
    assert len(dates) == days + 1, f"ERROR - A day of NEMO is missing between {start} and {end}."

    date = get_weights_date(dates[:-1], device="cuda")[:, None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        generated = emulator.rollout(states[:1], date, sea_mask("cuda"), steps, order)[0]

    return (
        physical(states, dates, standardization).cpu(),
        physical(generated, dates, standardization).cpu(),
        dates,
    )


def video(truth: Tensor, generated: Tensor, dates: list[str], path: Path) -> None:
    r"""Draw the simulated and emulated surfaces of a trajectory, day after day, and encode them as a video.

    Arguments:
        truth     : Simulated states in physical units (T, C, Y, X).
        generated : Emulated states in physical units (T, C, Y, X).
        dates     : Dates of the states.
        path      : Path of the video, without suffix.
    """

    latitude, longitude, _ = get_coordinates()
    mask = sea_mask()
    frames = path.parent / f"frames-{path.name}"
    frames.mkdir(parents=True, exist_ok=True)

    # The limits of each variable are those of the simulation over the whole trajectory (2 and 98 % quantiles)
    limits = {}
    for var, c in SURFACE.items():
        sea = truth[:, c][:, mask[c] > 0].numpy()
        limits[var] = np.quantile(sea, [0.02, 0.98])

    # Chlorophyll spans orders of magnitude, it is drawn on a logarithmic scale
    norms = {
        var: LogNorm(*limits[var]) if var == "CHL" else Normalize(*limits[var]) for var in SURFACE
    }

    for t, date in enumerate(dates):
        fig, axes = plt.subplots(
            2, 4, figsize=(13, 4.6), subplot_kw={"projection": ccrs.PlateCarree()}
        )
        for col, (var, c) in enumerate(SURFACE.items()):
            sea = mask[c] > 0
            for row, field in enumerate([truth[t, c], generated[t, c]]):
                ax = axes[row, col]
                image = ax.pcolormesh(
                    longitude,
                    latitude,
                    np.ma.masked_where(~sea.numpy(), field.numpy()),
                    cmap=CMAPS[var],
                    norm=norms[var],
                    shading="auto",
                    rasterized=True,
                )
                _map(ax, latitudes=col == 0, longitudes=row == 1)
                if row == 0:
                    ax.set_title(NAMES[var], fontsize=11, pad=6)
                if row == 1 and t > 0:
                    rmse = float((truth[t, c] - generated[t, c])[sea].square().mean().sqrt())
                    ax.text(
                        0.97,
                        0.94,
                        f"RMSE {rmse:.3g}",
                        transform=ax.transAxes,
                        ha="right",
                        va="top",
                        fontsize=8,
                        bbox={
                            "boxstyle": "round,pad=0.25",
                            "fc": "white",
                            "ec": "none",
                            "alpha": 0.9,
                        },
                    )
            colorbar = fig.colorbar(
                image,
                ax=axes[:, col].tolist(),
                location="bottom",
                aspect=30,
                pad=0.04,
                extend="both",
            )
            colorbar.set_label(f"{NAMES[var]} [{UNITS[var]}]", labelpad=4)
        axes[0, 0].text(
            -0.28,
            0.5,
            "Simulation",
            transform=axes[0, 0].transAxes,
            rotation=90,
            va="center",
            fontsize=11,
        )
        axes[1, 0].text(
            -0.28,
            0.5,
            "Emulator",
            transform=axes[1, 0].transAxes,
            rotation=90,
            va="center",
            fontsize=11,
        )
        fig.suptitle(f"Surface, day {t} of the rollout ({date})", fontsize=12)
        fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08, wspace=0.04, hspace=0.06)
        fig.savefig(frames / f"{t:02d}.png", dpi=160)
        plt.close(fig)

    # One day per second, encoded for browsers (even sizes, yuv420p)
    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            "1",
            "-i",
            str(frames / "%02d.png"),
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=25",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path.with_suffix(".mp4")),
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Videos of 10-day rollouts of the wavelet flow emulator."
    )
    parser.add_argument(
        "--run",
        required=True,
        help="Folder of the model in PATH_MODELS, e.g. 'WFM_haar_J3_hc512__ABCD/best-validation'.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Folder of the videos.")
    parser.add_argument("--days", type=int, default=10, help="Number of emulated days.")
    args = parser.parse_args()

    config = OmegaConf.to_container(load_config(PATH_MODELS / args.run))
    emulator = load_weights(
        create_emulator(config["Wavelet"], config["Model"], config["Data"]),
        PATH_MODELS / args.run,
        device="cuda",
    ).eval()
    training = config["Training"]

    # The first day of each month of the training and validation periods
    for split in ["dates_training", "dates_validation"]:
        start, end = config["Data"][split]
        months = np.arange(np.datetime64(start, "M"), np.datetime64(end, "M") + 1)
        for month in months:
            first = str(month.astype("datetime64[D]"))
            torch.manual_seed(0)
            truth, generated, dates = rollout(
                emulator,
                first,
                args.days,
                training["sampling_steps"],
                training["sampling_order"],
                config["Data"].get("standardization", "global"),
            )
            video(truth, generated, dates, args.output / f"rollout-{first}")
            print(f"{first}: done", flush=True)


if __name__ == "__main__":
    main()
