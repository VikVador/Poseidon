r"""Animation of one prediction of the wavelet flow emulator: the noise of every scale turning into the next day."""

import argparse
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import subprocess
import torch

from diagnostics import FFMPEG, SURFACE, physical
from matplotlib.colors import LogNorm, Normalize
from omegaconf import OmegaConf
from pathlib import Path
from shaggy.tools import load_config, load_weights
from train import create_emulator

from poseidon.config import PATH_MODELS
from poseidon.data.weights import get_coordinates, get_weights_date
from poseidon.diagnostics import CMAPS, NAMES, UNITS
from poseidon.diagnostics.figures import _map
from poseidon.wavelets.data import load_period, sea_mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Animation of one prediction of the emulator.")
    parser.add_argument("--run", required=True, help="Folder of the model in PATH_MODELS.")
    parser.add_argument(
        "--date", required=True, help="Date of the current state (format: 'YYYY-MM-DD')."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Path of the video, without suffix."
    )
    args = parser.parse_args()

    config = OmegaConf.to_container(load_config(PATH_MODELS / args.run))
    emulator = create_emulator(config["Wavelet"], config["Model"])
    emulator = load_weights(emulator, PATH_MODELS / args.run, device="cuda").eval()
    training = config["Training"]

    end = str(np.datetime64(args.date) + np.timedelta64(1, "D"))
    states, dates = load_period(args.date, end, device="cuda")
    path = []
    torch.manual_seed(0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emulator.sample(
            states[:1],
            get_weights_date(dates[:1], device="cuda"),
            training["sampling_steps"],
            training["sampling_order"],
            path=path,
        )

    mask = sea_mask()
    truth = physical(states[1]).cpu()
    path = [physical(x[0]).cpu() * mask for x in path]
    latitude, longitude, _ = get_coordinates()

    # The limits are those of the simulated next day (2 and 98 % quantiles), chlorophyll on a log scale
    norms = {}
    for var, c in SURFACE.items():
        low, high = np.quantile(truth[c][mask[c] > 0].numpy(), [0.02, 0.98])
        norms[var] = LogNorm(low, high) if var == "CHL" else Normalize(low, high)

    frames = args.output.parent / f"frames-{args.output.name}"
    frames.mkdir(parents=True, exist_ok=True)
    steps = len(path) - 1
    for n, field in enumerate(path):
        fig, axes = plt.subplots(
            2, 4, figsize=(13, 4.6), subplot_kw={"projection": ccrs.PlateCarree()}
        )
        for col, (var, c) in enumerate(SURFACE.items()):
            sea = (mask[c] > 0).numpy()
            for row, value in enumerate([truth[c], field[c]]):
                ax = axes[row, col]
                image = ax.pcolormesh(
                    longitude,
                    latitude,
                    np.ma.masked_where(~sea, value.numpy()),
                    cmap=CMAPS[var],
                    norm=norms[var],
                    shading="auto",
                    rasterized=True,
                )
                _map(ax, latitudes=col == 0, longitudes=row == 1)
                if row == 0:
                    ax.set_title(NAMES[var], fontsize=11, pad=6)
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
            "Flow",
            transform=axes[1, 0].transAxes,
            rotation=90,
            va="center",
            fontsize=11,
        )
        fig.suptitle(
            rf"Surface of {dates[1]} generated from {dates[0]}, flow time $\tau = {n / steps:.2f}$",
            fontsize=12,
        )
        fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08, wspace=0.04, hspace=0.06)
        fig.savefig(frames / f"{n:03d}.png", dpi=160)
        plt.close(fig)

    # Ten steps of the flow per second, the sample then held for two seconds
    subprocess.run(
        [
            FFMPEG, "-y", "-loglevel", "error", "-framerate", "10", "-i", str(frames / "%03d.png"),
            "-vf", "tpad=stop_mode=clone:stop_duration=2,scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=25",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(args.output.with_suffix(".mp4")),
        ],
        check=True,
    )  # fmt: skip


if __name__ == "__main__":
    main()
