r"""Animation of one prediction of the wavelet flow emulator: the noise of every scale turning into the next day.

The flow is saved by the training (save_flow), on the GPU; this script only draws it, on a login node.
"""

import argparse
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import subprocess
import torch

from matplotlib.colors import LogNorm, Normalize
from pathlib import Path
from torch import Tensor

from poseidon.data import VARIABLES_LOG10
from poseidon.data.dataset import PoseidonDataset
from poseidon.data.weights import get_coordinates, get_weights_stats
from poseidon.diagnostics import CMAPS, NAMES, UNITS
from poseidon.diagnostics.figures import _map
from poseidon.wavelets.data import sea_mask

# fmt: off
#
# ----- Surface channel of each emulated variable (as SURFACE in train.py), and the encoder of the videos
#
SURFACE = {
    "DOX"      : 0,
    "CHL"      : 32,
    "vosaline" : 64,
    "votemper" : 96,
}
FFMPEG = "/gpfs/home/acad/ulg-mast/vmangele/micromamba/envs/node/bin/ffmpeg"
# fmt: on


def surface_physical(x: Tensor, date: str, standardization: str = "global") -> Tensor:
    r"""Bring the standardized surface of the four variables back to physical units.

    Arguments:
        x               : Standardized surface (..., 4, Y, X), in the order of SURFACE.
        date            : Date of the surface, for the daily standardization.
        standardization : 'global' or 'daily', as the training.

    Returns:
        x : Surface in physical units, same shape.
    """

    if standardization == "daily":
        mean, std = PoseidonDataset("training", standardization="daily").statistics(date)
    else:
        mean, std = get_weights_stats()
    channels = list(SURFACE.values())
    x = x * std[channels] + mean[channels]
    for k, var in enumerate(SURFACE):
        if var in VARIABLES_LOG10:
            x[..., k, :, :] = 10 ** x[..., k, :, :] - VARIABLES_LOG10[var]

    return x


def render(
    flow: Tensor,
    truth: Tensor,
    date: str,
    standardization: str,
    title: str,
    output: Path,
    fps: int = 10,
    estimates: Tensor | None = None,
) -> None:
    r"""Draw the simulation and the flow at every step, then encode the frames as a video.

    Arguments:
        flow   : Standardized surface of the flow at each step, from the noise to the sample (T, 4, Y, X).
        truth  : Standardized surface of the simulated next day (4, Y, X).
        date   : Date of the next day.
        standardization : 'global' or 'daily', as the training.
        title  : Title of the frames, before the flow time.
        output : Path of the video, without suffix.
        fps    : Steps of the flow per second.
        estimates : Next state predicted at each step by following the current velocity to the end (T, 4, Y, X).
    """

    mask = sea_mask()[list(SURFACE.values())] > 0
    truth = surface_physical(truth, date, standardization)
    flow = surface_physical(flow, date, standardization)
    if estimates is not None:
        estimates = surface_physical(estimates, date, standardization)
    latitude, longitude, _ = get_coordinates()

    # The limits are those of the simulated next day (2 and 98 % quantiles), chlorophyll on a log scale
    norms = {}
    for k, var in enumerate(SURFACE):
        low, high = np.quantile(truth[k][mask[k]].numpy(), [0.02, 0.98])
        norms[var] = LogNorm(low, high) if var in VARIABLES_LOG10 else Normalize(low, high)

    frames = output.parent / f"frames-{output.name}"
    frames.mkdir(parents=True, exist_ok=True)
    steps = len(flow) - 1
    labels = ["Simulation", "Flow", "Predicted end"][: 2 if estimates is None else 3]
    for n, field in enumerate(flow):
        fields = [truth, field] + ([] if estimates is None else [estimates[n]])
        fig, axes = plt.subplots(
            len(fields),
            4,
            figsize=(13, 2.15 * len(fields) + 0.3),
            subplot_kw={"projection": ccrs.PlateCarree()},
        )
        for k, var in enumerate(SURFACE):
            sea = mask[k].numpy()
            for row, value in enumerate([f[k] for f in fields]):
                ax = axes[row, k]
                image = ax.pcolormesh(
                    longitude,
                    latitude,
                    np.ma.masked_where(~sea, value.numpy()),
                    cmap=CMAPS[var],
                    norm=norms[var],
                    shading="auto",
                    rasterized=True,
                )
                _map(ax, latitudes=k == 0, longitudes=row == len(fields) - 1)
                if row == 0:
                    ax.set_title(NAMES[var], fontsize=11, pad=6)
            colorbar = fig.colorbar(
                image,
                ax=axes[:, k].tolist(),
                location="bottom",
                aspect=30,
                pad=0.04,
                extend="both",
            )
            colorbar.set_label(f"{NAMES[var]} [{UNITS[var]}]", labelpad=4)
        for row, label in enumerate(labels):
            axes[row, 0].text(
                -0.28,
                0.5,
                label,
                transform=axes[row, 0].transAxes,
                rotation=90,
                va="center",
                fontsize=11,
            )
        fig.suptitle(rf"{title}, flow time $\tau = {n / steps:.2f}$", fontsize=12)
        fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08, wspace=0.04, hspace=0.06)
        fig.savefig(frames / f"{n:03d}.png", dpi=160)
        plt.close(fig)

    # The sample is held for two seconds at the end
    subprocess.run(
        [
            FFMPEG, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frames / "%03d.png"),
            "-vf", "tpad=stop_mode=clone:stop_duration=2,scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=25",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output.with_suffix(".mp4")),
        ],
        check=True,
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description="Animation of a flow saved by the training.")
    parser.add_argument("--flow", type=Path, required=True, help="File saved by save_flow.")
    parser.add_argument(
        "--output", type=Path, required=True, help="Path of the video, without suffix."
    )
    args = parser.parse_args()

    saved = torch.load(args.flow, weights_only=False)
    update = int(args.flow.stem.split("-")[-1])
    day = np.datetime64(saved["date"]) + np.timedelta64(1, "D")
    title = f"Surface of {day} generated from {saved['date']} after {update} updates"
    standardization = saved.get("standardization", "global")
    render(
        saved["flow"].float(),
        saved["truth"].float(),
        str(day),
        standardization,
        title,
        args.output,
        estimates=saved["estimates"].float() if "estimates" in saved else None,
    )


if __name__ == "__main__":
    main()
