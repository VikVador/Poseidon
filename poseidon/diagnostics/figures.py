r"""Figures of the states and of the diagnostics."""

__all__ = [
    "channel",
    "color_limits",
    "depth_label",
    "levels_shown",
    "plot_distances",
    "plot_hypoxia",
    "plot_hypoxia_maps",
    "plot_maps",
    "plot_observations",
    "plot_scores",
    "plot_spectra",
    "save",
]

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmocean.cm as cmo
import matplotlib.pyplot as plt
import numpy as np

from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, NullFormatter
from pathlib import Path
from torch import Tensor

from poseidon.data import DATASET_VARIABLES_OCEAN, DATASET_VARIABLES_SURFACE, Z
from poseidon.data.weights import get_coordinates
from poseidon.diagnostics import CMAPS, COLORS, DEPTHS, GREY, NAMES, UNITS

# One size for titles, labels and legends, a little smaller for the ticks, room between ticks and labels, and
# mathematics in Computer Modern (style of the figure skill)
plt.rcParams.update({
    "font.size": 10,
    "mathtext.fontset": "cm",
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.titlepad": 8,
    "axes.labelpad": 8,
    "xtick.major.pad": 4,
    "ytick.major.pad": 4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "figure.dpi": 110,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.08,
    "figure.constrained_layout.w_pad": 0.08,
    "figure.constrained_layout.hspace": 0.06,
    "figure.constrained_layout.wspace": 0.04,
})

# Variables whose values span orders of magnitude, drawn on a logarithmic colour scale, and variables drawn with a
# diverging colormap centred on their median
LOGARITHMIC = ["CHL"]
DIVERGING = ["vosaline"]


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


def _label(var: str) -> str:
    r"""Name a variable with its unit, e.g. 'Oxygen [mmol m-3]'.

    Arguments:
        var : Name of the variable.

    Returns:
        label : Name and unit in LaTeX.
    """
    return f"{NAMES[var]} [{UNITS[var]}]"


def color_limits(field: np.ndarray, var: str, logarithmic: bool = True) -> Normalize:
    r"""Compute the colour scale of a variable from the 2%, 50% and 98% quantiles of a reference field.

    The diverging colormaps are centred on the median, so that each half of the colours shows half of the values,
    and the log-normal variables get a logarithmic scale.

    Arguments:
        field       : Reference field or stack of panels sharing their limits, NaN on land.
        var         : Name of the variable.
        logarithmic : Whether the log-normal variables get a logarithmic scale (not for noisy observations).

    Returns:
        norm : Colour scale.
    """

    logarithmic = logarithmic and var in LOGARITHMIC
    if logarithmic:
        field = np.log10(np.clip(field, 1e-3, None))

    vmin, vcenter, vmax = np.nanquantile(field, [0.02, 0.5, 0.98])

    if logarithmic:
        return LogNorm(10**vmin, 10**vmax)
    if var == "ssh":
        vmax = max(abs(vmin), abs(vmax))
        return Normalize(-vmax, vmax)
    if var in DIVERGING:
        return TwoSlopeNorm(vcenter, vmin, vmax)

    return Normalize(vmin, vmax)


def _extend(fields: np.ndarray, norm: Normalize) -> str:
    r"""Find the arrows of a colorbar, at the ends where values are clipped.

    Arguments:
        fields : Fields drawn with the colour scale.
        norm   : Colour scale.

    Returns:
        extend : 'neither', 'min', 'max' or 'both'.
    """

    clipped = (np.nanmin(fields) < norm.vmin, np.nanmax(fields) > norm.vmax)

    return {(0, 0): "neither", (1, 0): "min", (0, 1): "max", (1, 1): "both"}[clipped]


def _colorbar(
    figure: plt.Figure,
    image: plt.cm.ScalarMappable,
    axes: list[plt.Axes],
    fields: np.ndarray,
    label: str,
) -> None:
    r"""Add a vertical colorbar of the height of its axes, with readable ticks for every colour scale.

    Arguments:
        figure : Figure.
        image  : Image drawn with the colour scale.
        axes   : Axes the colorbar spans.
        fields : Fields drawn with the colour scale, for the arrows of clipped values.
        label  : Label of the colorbar, with the unit in brackets.
    """

    norm = image.norm
    colorbar = figure.colorbar(
        image, ax=axes, extend=_extend(fields, norm), fraction=0.02, pad=0.01
    )
    colorbar.set_label(label, labelpad=8)

    if isinstance(norm, TwoSlopeNorm):
        colorbar.set_ticks([norm.vmin, norm.vcenter, norm.vmax])
        colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    elif isinstance(norm, LogNorm):
        ticks = [t for t in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30) if norm.vmin <= t <= norm.vmax]
        colorbar.set_ticks(ticks)
        colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        colorbar.ax.yaxis.set_minor_formatter(NullFormatter())


def _map(ax: plt.Axes, latitudes: bool, longitudes: bool) -> None:
    r"""Frame a map on the domain, with the coastline and the coordinates of the outer panels.

    Arguments:
        ax         : Map axis, with the projection PlateCarree.
        latitudes  : Whether to label the latitudes (first column).
        longitudes : Whether to label the longitudes (last row).
    """

    latitude, longitude, _ = get_coordinates()
    ax.set_extent([longitude.min(), longitude.max(), latitude.min(), latitude.max()])
    ax.set_facecolor("#e6e6e6")
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), edgecolor="black", linewidth=0.4)
    ax.spines["geo"].set_linewidth(0.5)

    gridlines = ax.gridlines(draw_labels=True, linewidth=0, xpadding=4, ypadding=4)
    gridlines.top_labels = gridlines.right_labels = False
    gridlines.left_labels, gridlines.bottom_labels = latitudes, longitudes
    gridlines.xlocator = plt.FixedLocator([29, 31, 33])
    gridlines.ylocator = plt.FixedLocator([44, 45, 46])
    gridlines.xformatter = LongitudeFormatter(number_format="g")
    gridlines.yformatter = LatitudeFormatter(number_format="g")
    gridlines.xlabel_style = gridlines.ylabel_style = {"size": 9}


def _maps(rows: int, columns: int) -> tuple[plt.Figure, np.ndarray]:
    r"""Create a grid of maps.

    Arguments:
        rows    : Number of rows.
        columns : Number of columns.

    Returns:
        figure : Figure.
        axes   : Map axes (rows, columns).
    """

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(2.3 * columns + 1.0, 1.35 * rows + 0.7),
        subplot_kw={"projection": ccrs.PlateCarree()},
        squeeze=False,
    )

    return figure, axes


def plot_maps(
    maps: dict[str, dict[str, np.ndarray]],
    var: str,
    title: str | None = None,
    per_panel: bool = False,
) -> plt.Figure:
    r"""Plot fields of a variable on a grid of maps, each row sharing the colour scale of its first panel.

    Arguments:
        maps      : Fields (Y, X) in physical units, NaN on land, keyed by the label of their row (e.g. a date or a
                    depth) and by the title of their column. The first column is the reference (e.g. the simulation).
        var       : Name of the variable.
        title     : Title of the figure.
        per_panel : Whether each panel gets its own colour scale, to show its structures, with its limits written in it.

    Returns:
        figure : Grid of maps, with one colorbar per row (or the limits in each panel).
    """

    latitude, longitude, _ = get_coordinates()
    columns = list(next(iter(maps.values())))

    figure, axes = _maps(len(maps), len(columns))
    for r, (row, panels) in enumerate(maps.items()):
        fields = np.stack(list(panels.values()))
        norm = color_limits(fields[0], var)

        for c, field in enumerate(fields):
            ax = axes[r, c]
            if per_panel:
                norm = color_limits(field, var)
                # The limits go in the top-right corner of the panel, which is land on the northwestern shelf
                ax.text(
                    0.98,
                    0.95,
                    f"{norm.vmin:.3g} – {norm.vmax:.3g}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=9,
                    color="black",
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
                )
            image = ax.pcolormesh(
                longitude,
                latitude,
                np.ma.masked_invalid(field),
                cmap=CMAPS[var],
                norm=norm,
                shading="auto",
                rasterized=True,
                transform=ccrs.PlateCarree(),
            )
            _map(ax, latitudes=c == 0, longitudes=r == len(maps) - 1)
            if r == 0:
                ax.set_title(columns[c])

        # The label of the row (a date or a depth) is written on its left, the colorbar keeping the unit
        axes[r, 0].annotate(
            row, xy=(-0.34, 0.5), xycoords="axes fraction", rotation=90, ha="center", va="center"
        )
        if not per_panel:
            _colorbar(figure, image, axes[r, :].tolist(), fields, f"[{UNITS[var]}]")

    # Without colorbars, the unit goes into the title
    title = title or NAMES[var]
    figure.suptitle(
        f"{title} [{UNITS[var]}], scale of each panel" if per_panel else title, fontsize=11
    )

    return figure


def levels_shown(var: str) -> list[int]:
    r"""Find the levels of a variable drawn in the maps, the closest to DEPTHS.

    Arguments:
        var : Name of the variable.

    Returns:
        levels : Indices of the levels, [0] for a surface variable.
    """

    if var in DATASET_VARIABLES_SURFACE:
        return [0]

    _, _, depth = get_coordinates()

    return sorted({int(np.abs(depth - d).argmin()) for d in DEPTHS})


def depth_label(var: str, level: int) -> str:
    r"""Label the depth of a level of a variable, e.g. '9.4 m' or 'Surface'.

    Arguments:
        var   : Name of the variable.
        level : Index of the level.

    Returns:
        label : Depth of the level.
    """

    if var in DATASET_VARIABLES_SURFACE:
        return "Surface"

    _, _, depth = get_coordinates()

    return f"{depth[level]:.1f} m"


def plot_observations(fields: dict[str, Tensor], title: str | None = None) -> plt.Figure:
    r"""Plot the surface observations of a day, each on the grid of its satellite product.

    Arguments:
        fields : Observed field (H, W) in physical units, NaN where not observed, keyed by variable name.
        title  : Title of the figure.

    Returns:
        figure : Maps of the observations, one column per variable.
    """

    latitude, longitude, _ = get_coordinates()
    figure, axes = _maps(1, len(fields))
    figure.set_size_inches(3.0 * len(fields) + 1.0, 2.4)

    for c, (var, field) in enumerate(fields.items()):
        ax, field = axes[0, c], field.cpu().numpy()
        norm = color_limits(field, var, logarithmic=False)
        image = ax.pcolormesh(
            np.linspace(longitude.min(), longitude.max(), field.shape[1]),
            np.linspace(latitude.min(), latitude.max(), field.shape[0]),
            np.ma.masked_invalid(field),
            cmap=CMAPS[var],
            norm=norm,
            shading="auto",
            rasterized=True,
            transform=ccrs.PlateCarree(),
        )
        _map(ax, latitudes=c == 0, longitudes=True)
        ax.set_title(f"{NAMES[var]} ({field.shape[0]} × {field.shape[1]})")
        _colorbar(figure, image, [ax], field, f"[{UNITS[var]}]")

    if title is not None:
        figure.suptitle(title, fontsize=11)

    return figure


def plot_hypoxia_maps(
    density: dict[str, np.ndarray],
    precision: dict[str, np.ndarray],
    title: str | None = None,
) -> plt.Figure:
    r"""Plot where hypoxia occurs, and the precision of its detection, one column per month.

    Arguments:
        density   : Percentage of the days with hypoxia in each column of the truth (Y, X), keyed by month.
        precision : Fraction of the detections of the members that are true in each column (Y, X), keyed by month.
        title     : Title of the figure.

    Returns:
        figure : Two rows of maps, the density of the truth and the precision of the detections.
    """

    latitude, longitude, _ = get_coordinates()
    rows = {
        r"Hypoxia density [$\%$]": (density, cmo.amp, Normalize(0, 100)),
        r"Precision [$-$]": (precision, "viridis", Normalize(0, 1)),
    }

    figure, axes = _maps(len(rows), len(density))
    for r, (label, (fields, cmap, norm)) in enumerate(rows.items()):
        for c, (month, field) in enumerate(fields.items()):
            ax = axes[r, c]
            image = ax.pcolormesh(
                longitude,
                latitude,
                np.ma.masked_invalid(field),
                cmap=cmap,
                norm=norm,
                shading="auto",
                rasterized=True,
                transform=ccrs.PlateCarree(),
            )
            _map(ax, latitudes=c == 0, longitudes=r == len(rows) - 1)
            if r == 0:
                ax.set_title(month)
        _colorbar(figure, image, axes[r, :].tolist(), np.stack(list(fields.values())), label)

    if title is not None:
        figure.suptitle(title, fontsize=11)

    return figure


def _depth_axis(ax: plt.Axes, depth: np.ndarray, label: bool) -> None:
    r"""Draw depth downwards on a logarithmic axis, with the surface on top.

    Arguments:
        ax    : Axis.
        depth : Depths of the levels [m].
        label : Whether to label the axis (first column).
    """

    ax.set_yscale("log")
    ax.set_ylim(depth.max(), depth.min())
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    if label:
        ax.set_ylabel(r"Depth [$\mathrm{m}$]")


def plot_scores(
    scores: dict[str, dict[str, np.ndarray]],
    variables: list[str],
    mixed_layer: tuple[float, float] | None = None,
    title: str | None = None,
) -> plt.Figure:
    r"""Plot the skill, spread and spread-skill ratio of two ensembles against depth, median and quartiles over days.

    Arguments:
        scores      : Daily 'skill', 'spread' and 'ratio' (days, C) of the posterior (in colour) and of the prior
                      (dashed grey), keyed by their names in this order.
        variables   : Ocean variables to show, one column each.
        mixed_layer : Quartiles of the mixed layer depth [m], drawn as a grey band, or None.
        title       : Title of the figure.

    Returns:
        figure : One row per score, one column per variable.
    """

    _, _, depth = get_coordinates()
    metrics = {"skill": "Skill", "spread": "Spread", "ratio": "Spread-skill ratio [$-$]"}

    figure, axes = plt.subplots(
        len(metrics),
        len(variables),
        figsize=(2.5 * len(variables) + 0.6, 2.3 * len(metrics)),
        sharey=True,
    )

    for c, var in enumerate(variables):
        channels = [channel(var, level) for level in range(Z)]
        for r, metric in enumerate(metrics):
            ax = axes[r, c]
            for k, (name, score) in enumerate(scores.items()):
                color, style = (COLORS[var], "-") if k == 0 else (GREY, "--")
                values = score[metric][:, channels]
                q25, q50, q75 = np.nanquantile(values, [0.25, 0.5, 0.75], axis=0)
                ax.fill_betweenx(depth, q25, q75, color=color, alpha=0.2, linewidth=0)
                ax.plot(q50, depth, color=color, linestyle=style, linewidth=1.4, label=name)
            if mixed_layer is not None:
                ax.axhspan(*mixed_layer, color="black", alpha=0.07, linewidth=0)
            if metric == "ratio":
                ax.axvline(1.0, color="black", linewidth=0.6)
                ax.set_xlim(0, 2)
            else:
                ax.set_xlim(left=0)
            _depth_axis(ax, depth, label=c == 0)
            if r == 0:
                ax.set_title(_label(var))
            if c == len(variables) - 1:
                ax.yaxis.set_label_position("right")
                ax.set_ylabel(metrics[metric], rotation=270, labelpad=14)

    # The colours change with the variable, so the legend shows the styles in black
    handles = [
        Line2D([], [], color="black" if k == 0 else GREY, linestyle="-" if k == 0 else "--")
        for k in range(len(scores))
    ]
    figure.legend(
        handles, list(scores), loc="outside lower center", ncols=len(scores), frameon=False
    )
    if title is not None:
        figure.suptitle(title, fontsize=11)

    return figure


def plot_hypoxia(scores: dict[str, dict[str, np.ndarray]], title: str | None = None) -> plt.Figure:
    r"""Plot the balanced accuracy, precision and recall of the detection of hypoxia against depth.

    Arguments:
        scores : For each detection (e.g. 'Posterior, 63'), the 'balanced accuracy', 'precision' and 'recall' at each
                 level (Z,), the prior ones being drawn dashed in grey.
        title  : Title of the figure.

    Returns:
        figure : One panel per score, one line per detection.
    """

    _, _, depth = get_coordinates()
    metrics = ["balanced accuracy", "precision", "recall"]
    shades = ["#0077B6", "#7FB9DA"]

    figure, axes = plt.subplots(1, len(metrics), figsize=(8.5, 3.2), sharey=True)
    for c, metric in enumerate(metrics):
        ax = axes[c]
        for k, (name, score) in enumerate(scores.items()):
            prior = name.startswith("Prior")
            ax.plot(
                score[metric],
                depth,
                color=GREY if prior else shades[k % len(shades)],
                linestyle="--" if prior else "-",
                linewidth=1.4,
                label=name,
            )
        ax.set_xlim(0, 1)
        ax.set_xlabel(f"{metric.capitalize()} [$-$]")
        _depth_axis(ax, depth, label=c == 0)

    figure.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False
    )
    if title is not None:
        figure.suptitle(title, fontsize=11)

    return figure


def plot_distances(distances: dict[str, np.ndarray], variables: list[str]) -> plt.Figure:
    r"""Plot 1-Wasserstein distances between sets of states against depth, one panel per variable.

    Arguments:
        distances : Distance of each channel (C,) of the generated states (in colour) and between two sets of days
                    of the simulation (dashed grey, the sampling variability), keyed by their names in this order.
        variables : Ocean variables to show, one panel each.

    Returns:
        figure : One line per pair of sets.
    """

    _, _, depth = get_coordinates()
    figure, axes = plt.subplots(
        1, len(variables), figsize=(2.5 * len(variables) + 0.6, 3.0), sharey=True
    )

    for c, (ax, var) in enumerate(zip(axes, variables, strict=True)):
        channels = [channel(var, level) for level in range(Z)]
        for k, (name, distance) in enumerate(distances.items()):
            color, style = (COLORS[var], "-") if k == 0 else (GREY, "--")
            ax.plot(
                distance[channels], depth, color=color, linestyle=style, linewidth=1.4, label=name
            )
        ax.set_xlim(left=0)
        ax.set_xlabel(f"Distance [{UNITS[var]}]")
        ax.set_title(NAMES[var])
        _depth_axis(ax, depth, label=c == 0)

    handles = [
        Line2D([], [], color="black" if k == 0 else GREY, linestyle="-" if k == 0 else "--")
        for k in range(len(distances))
    ]
    axes[0].legend(handles, list(distances), loc="lower right", frameon=False)

    return figure


def plot_spectra(
    spectra: dict[str, np.ndarray], variables: list[str], level: int = 0
) -> plt.Figure:
    r"""Plot the isotropic power spectra of sets of states at a level, median and quartiles over the states.

    Arguments:
        spectra   : Power spectra (N, C, K) of the simulation (grey) and of the generated states (in colour).
        variables : Variables to show, one panel each.
        level     : Index of the level of the ocean variables.

    Returns:
        figure : One panel per variable, against the wavenumber.
    """

    _, _, depth = get_coordinates()
    figure, axes = plt.subplots(1, len(variables), figsize=(2.5 * len(variables) + 0.6, 2.9))

    for c, (ax, var) in enumerate(zip(axes, variables, strict=True)):
        for k, (name, spectrum) in enumerate(spectra.items()):
            color = GREY if k == 0 else COLORS[var]
            values = spectrum[:, channel(var, level), 1:]
            q25, q50, q75 = np.quantile(values, [0.25, 0.5, 0.75], axis=0)
            wavenumber = np.arange(1, spectrum.shape[-1])
            ax.fill_between(wavenumber, q25, q75, color=color, alpha=0.2, linewidth=0)
            ax.plot(wavenumber, q50, color=color, linewidth=1.4, label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Wavenumber [$-$]")
        at = "" if var in DATASET_VARIABLES_SURFACE else f" ({depth[level]:.1f} m)"
        ax.set_title(NAMES[var] + at)
        if c == 0:
            ax.set_ylabel(r"Power spectral density [$-$]")

    handles = [Line2D([], [], color=GREY if k == 0 else "black") for k in range(len(spectra))]
    axes[0].legend(handles, list(spectra), loc="lower left", frameon=False)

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
