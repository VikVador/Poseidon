r"""Figures of the states and of the diagnostics."""

__all__ = [
    "channel",
    "color_limits",
    "plot_distances",
    "plot_hypoxia",
    "plot_observations",
    "plot_scores",
    "plot_spectra",
    "plot_states",
    "save",
]

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.ticker import FormatStrFormatter
from pathlib import Path
from torch import Tensor

from poseidon.data import DATASET_VARIABLES_OCEAN, DATASET_VARIABLES_SURFACE, Z
from poseidon.data.weights import get_coordinates
from poseidon.diagnostics import CMAPS, DEPTHS, NAMES, UNITS

# One size for titles, labels and legends, a little smaller for the ticks, and mathematics in Computer Modern
plt.rcParams.update({
    "font.size": 10,
    "mathtext.fontset": "cm",
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "figure.dpi": 110,
})


def channel(var: str, level: int = 0) -> int:
    r"""Find the channel of a variable at a level in a state.

    Arguments:
        var   : Name of the variable.
        level : Index of the level, ignored for a surface variable.

    Returns:
        channel : Index of the channel (C,).
    """

    if var in DATASET_VARIABLES_SURFACE:
        return len(DATASET_VARIABLES_OCEAN) * Z + DATASET_VARIABLES_SURFACE.index(var)

    return DATASET_VARIABLES_OCEAN.index(var) * Z + level


def color_limits(field: np.ndarray, diverging: bool = False) -> tuple[float, float]:
    r"""Compute the limits of a colormap from the 2% and 98% quantiles of a field, ignoring the land.

    Arguments:
        field     : Field or stack of panels sharing their limits, NaN on land.
        diverging : Whether the field is signed (limits centred on zero).

    Returns:
        vmin : Lower limit of the colormap.
        vmax : Upper limit of the colormap.
    """

    vmin, vmax = np.nanquantile(field, [0.02, 0.98])
    if diverging:
        vmax = max(abs(vmin), abs(vmax))
        vmin = -vmax

    return float(vmin), float(vmax)


def _add_geography(ax: plt.Axes, latitudes: bool, longitudes: bool) -> None:
    r"""Add the coastline and rivers of Natural Earth, and the coordinates of the outer panels.

    Arguments:
        ax         : Map axis, with the projection PlateCarree.
        latitudes  : Whether to label the latitudes (first column).
        longitudes : Whether to label the longitudes (last row).
    """

    for feature in (cfeature.COASTLINE, cfeature.RIVERS):
        ax.add_feature(
            feature.with_scale("10m"), facecolor="none", edgecolor="black", linewidth=0.4
        )

    gridlines = ax.gridlines(draw_labels=True, linewidth=0)
    gridlines.top_labels = gridlines.right_labels = False
    gridlines.left_labels, gridlines.bottom_labels = latitudes, longitudes
    gridlines.xformatter = gridlines.yformatter = FormatStrFormatter("%g")


def plot_states(states: dict[str, Tensor], var: str, title: str | None = None) -> plt.Figure:
    r"""Plot a variable of several states at several depths, one row per depth sharing its colour limits.

    Arguments:
        states : States (C, Y, X) in physical units, NaN on land, keyed by the title of their column.
        var    : Name of the variable.
        title  : Title of the figure.

    Returns:
        figure : Maps of the variable, one column per state.
    """

    latitude, longitude, depth = get_coordinates()
    levels = (
        [0]
        if var in DATASET_VARIABLES_SURFACE
        else sorted({int(np.abs(depth - d).argmin()) for d in DEPTHS})
    )

    columns, rows = len(states), len(levels)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(2.6 * columns + 1.2, 1.55 * rows + 0.8),
        subplot_kw={"projection": ccrs.PlateCarree()},
        squeeze=False,
        constrained_layout=True,
    )

    for r, level in enumerate(levels):
        fields = [x[channel(var, level)].cpu().numpy() for x in states.values()]
        vmin, vmax = color_limits(np.stack(fields), diverging=var == "ssh")

        for c, (name, field) in enumerate(zip(states, fields, strict=True)):
            ax = axes[r, c]
            ax.set_facecolor("lightgray")
            image = ax.pcolormesh(
                longitude,
                latitude,
                np.ma.masked_invalid(field),
                cmap=CMAPS[var],
                vmin=vmin,
                vmax=vmax,
                shading="auto",
                rasterized=True,
                transform=ccrs.PlateCarree(),
            )
            ax.set_extent([longitude.min(), longitude.max(), latitude.min(), latitude.max()])
            _add_geography(ax, latitudes=c == 0, longitudes=r == rows - 1)
            if r == 0:
                ax.set_title(name)

        label = f"{depth[level]:.1f} m" if var not in DATASET_VARIABLES_SURFACE else "Surface"
        clipped = (np.nanmin(fields) < vmin, np.nanmax(fields) > vmax)
        extend = {(0, 0): "neither", (1, 0): "min", (0, 1): "max", (1, 1): "both"}[clipped]
        figure.colorbar(
            image,
            ax=axes[r, :].tolist(),
            label=f"{label} [{UNITS[var]}]",
            extend=extend,
            aspect=12,
        )

    figure.suptitle(title or NAMES[var])

    return figure


def save(figure: plt.Figure, path: Path) -> None:
    r"""Save a figure as PDF and as PNG at 150 dpi, then close it.

    Arguments:
        figure : Figure to save.
        path   : Path without suffix.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_observations(fields: dict[str, Tensor], title: str | None = None) -> plt.Figure:
    r"""Plot the surface observations of a day, each on the grid of its satellite product.

    Arguments:
        fields : Observed field (H, W) in physical units, NaN where not observed, keyed by variable name.
        title  : Title of the figure.

    Returns:
        figure : Maps of the observations, one column per variable.
    """

    latitude, longitude, _ = get_coordinates()
    figure, axes = plt.subplots(
        1,
        len(fields),
        figsize=(3.2 * len(fields), 2.6),
        subplot_kw={"projection": ccrs.PlateCarree()},
        squeeze=False,
        constrained_layout=True,
    )

    for c, (var, field) in enumerate(fields.items()):
        ax, field = axes[0, c], field.cpu().numpy()
        lat = np.linspace(latitude.min(), latitude.max(), field.shape[0])
        lon = np.linspace(longitude.min(), longitude.max(), field.shape[1])
        vmin, vmax = color_limits(field, diverging=var == "ssh")
        ax.set_facecolor("lightgray")
        image = ax.pcolormesh(
            lon,
            lat,
            np.ma.masked_invalid(field),
            cmap=CMAPS[var],
            vmin=vmin,
            vmax=vmax,
            shading="auto",
            rasterized=True,
            transform=ccrs.PlateCarree(),
        )
        ax.set_extent([longitude.min(), longitude.max(), latitude.min(), latitude.max()])
        _add_geography(ax, latitudes=c == 0, longitudes=True)
        ax.set_title(f"{NAMES[var]} ({field.shape[0]} × {field.shape[1]})")
        figure.colorbar(
            image, ax=ax, orientation="horizontal", label=f"[{UNITS[var]}]", extend="both"
        )

    if title is not None:
        figure.suptitle(title)

    return figure


def plot_scores(
    scores: dict[str, dict[str, np.ndarray]],
    variables: list[str],
    mixed_layer: tuple[float, float] | None = None,
    title: str | None = None,
) -> plt.Figure:
    r"""Plot the skill, spread and spread-skill ratio of ensembles against depth, median and quartiles over days.

    Arguments:
        scores      : For each ensemble (e.g. 'Posterior', 'Prior'), the daily 'skill', 'spread' and 'ratio' (days, C).
        variables   : Ocean variables to show, one column each.
        mixed_layer : Quartiles of the mixed layer depth [m], drawn as a grey band, or None.
        title       : Title of the figure.

    Returns:
        figure : One row per score, one column per variable, the first ensemble in colour and the others in grey.
    """

    _, _, depth = get_coordinates()
    metrics = {"skill": "Skill", "spread": "Spread", "ratio": "Spread-skill ratio"}
    colors = ["#0072B2", "#9a9a9a", "#E69F00", "#009E73"]

    figure, axes = plt.subplots(
        len(metrics),
        len(variables),
        figsize=(2.6 * len(variables), 2.4 * len(metrics)),
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )

    for c, var in enumerate(variables):
        channels = [channel(var, level) for level in range(Z)]
        for r, metric in enumerate(metrics):
            ax = axes[r, c]
            for (name, score), color in zip(scores.items(), colors, strict=False):
                values = score[metric][:, channels]
                q25, q50, q75 = np.nanquantile(values, [0.25, 0.5, 0.75], axis=0)
                ax.fill_betweenx(depth, q25, q75, color=color, alpha=0.25, linewidth=0)
                ax.plot(q50, depth, color=color, label=name)
            if mixed_layer is not None:
                ax.axhspan(*mixed_layer, color="black", alpha=0.08, linewidth=0)
            if metric == "ratio":
                ax.axvline(1.0, color="black", linewidth=0.6, linestyle="--")
            ax.set_yscale("log")
            ax.set_ylim(depth.max(), depth.min())
            if c == 0:
                ax.set_ylabel(r"Depth [$\mathrm{m}$]")
            unit = "$-$" if metric == "ratio" else UNITS[var]
            ax.set_xlabel(f"{metrics[metric]} [{unit}]")
            if r == 0:
                ax.set_title(NAMES[var])

    axes[0, -1].legend(frameon=False, loc="lower right")
    if title is not None:
        figure.suptitle(title)

    return figure


def plot_hypoxia(
    scores: dict[str, dict[str, np.ndarray]],
    title: str | None = None,
) -> plt.Figure:
    r"""Plot the balanced accuracy, precision and recall of the detection of hypoxia against depth.

    Arguments:
        scores : For each detection (e.g. 'Satellite, 63 mmol/m3'), the 'balanced accuracy', 'precision' and
                 'recall' at each level (Z,).
        title  : Title of the figure.

    Returns:
        figure : One panel per score, one line per detection.
    """

    _, _, depth = get_coordinates()
    colors = ["#0072B2", "#E69F00", "#009E73", "#D55E00"]
    metrics = ["balanced accuracy", "precision", "recall"]

    figure, axes = plt.subplots(
        1, len(metrics), figsize=(9, 3.2), sharey=True, squeeze=False, constrained_layout=True
    )

    for c, metric in enumerate(metrics):
        ax = axes[0, c]
        for (name, score), color in zip(scores.items(), colors, strict=False):
            ax.plot(score[metric], depth, color=color, label=name)
        ax.set_xlim(0, 1)
        ax.set_ylim(depth.max(), depth.min())
        ax.set_xlabel(f"{metric.capitalize()} [$-$]")
        if c == 0:
            ax.set_ylabel(r"Depth [$\mathrm{m}$]")

    axes[0, -1].legend(frameon=False, loc="lower right")
    if title is not None:
        figure.suptitle(title)

    return figure


def plot_distances(distances: dict[str, np.ndarray], variables: list[str]) -> plt.Figure:
    r"""Plot 1-Wasserstein distances between sets of states against depth, one panel per variable.

    Arguments:
        distances : Distance of each channel (C,), keyed by the pair of sets compared, the first in colour.
        variables : Ocean variables to show, one panel each.

    Returns:
        figure : One line per pair of sets.
    """

    _, _, depth = get_coordinates()
    colors, styles = ["#0072B2", "#9a9a9a", "#9a9a9a"], ["-", "--", ":"]

    figure, axes = plt.subplots(
        1,
        len(variables),
        figsize=(2.6 * len(variables), 3.0),
        sharey=True,
        constrained_layout=True,
    )

    for ax, var in zip(axes, variables, strict=True):
        channels = [channel(var, level) for level in range(Z)]
        for (name, distance), color, style in zip(distances.items(), colors, styles, strict=False):
            ax.plot(distance[channels], depth, color=color, linestyle=style, label=name)
        ax.set_yscale("log")
        ax.set_ylim(depth.max(), depth.min())
        ax.set_xlim(left=0)
        ax.set_xlabel(f"Wasserstein distance [{UNITS[var]}]")
        ax.set_title(NAMES[var])

    axes[0].set_ylabel(r"Depth [$\mathrm{m}$]")
    axes[-1].legend(frameon=False, loc="lower right")

    return figure


def plot_spectra(
    spectra: dict[str, np.ndarray], variables: list[str], level: int = 0
) -> plt.Figure:
    r"""Plot the isotropic power spectra of sets of states at a level, median and quartiles over the states.

    Arguments:
        spectra   : Power spectra (N, C, K) of each set of states, the first in grey and the second in colour.
        variables : Variables to show, one panel each.
        level     : Index of the level of the ocean variables.

    Returns:
        figure : One panel per variable, against the wavenumber.
    """

    _, _, depth = get_coordinates()
    colors = ["#9a9a9a", "#0072B2", "#E69F00"]

    figure, axes = plt.subplots(
        1, len(variables), figsize=(2.6 * len(variables), 2.8), constrained_layout=True
    )

    for ax, var in zip(axes, variables, strict=True):
        c = channel(var, level)
        for (name, spectrum), color in zip(spectra.items(), colors, strict=False):
            q25, q50, q75 = np.quantile(spectrum[:, c, 1:], [0.25, 0.5, 0.75], axis=0)
            k = np.arange(1, spectrum.shape[-1])
            ax.fill_between(k, q25, q75, color=color, alpha=0.25, linewidth=0)
            ax.plot(k, q50, color=color, label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Wavenumber [$-$]")
        ax.set_title(
            NAMES[var] + ("" if var in DATASET_VARIABLES_SURFACE else f" ({depth[level]:.1f} m)")
        )

    axes[0].set_ylabel(r"Power spectral density [$-$]")
    axes[-1].legend(frameon=False, loc="lower left")

    return figure
