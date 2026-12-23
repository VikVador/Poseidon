r"""Draw the figures of the paper at their printed size, from the gathered results and the kept members."""

import argparse
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmocean.cm as cmo
import matplotlib.pyplot as plt
import numpy as np

from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from functools import partial
from matplotlib.colors import ListedColormap, LogNorm, Normalize
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Tuple

# isort: split
from poseidon.config import PATH_RESULTS
from poseidon.data.observations import load_profiles
from poseidon.data.states import CHANNELS, load_grid, load_mask, load_states
from poseidon.diagnostics import HYPOXIA_THRESHOLDS
from poseidon.diagnostics.gather import COMPARED, PERIODS, PROFILED, load

# The paper text is 5.5 in wide: every figure is drawn at that width, so that one font size holds everywhere
WIDTH = 5.5
plt.rcParams.update({
    "font.size": 7,
    # Names in bold sans serif, mathematics and units in Computer Modern
    "mathtext.fontset": "custom",
    "mathtext.rm": "cmr10",
    "mathtext.it": "cmmi10",
    "mathtext.bf": "DejaVu Sans:bold",
    "mathtext.cal": "cmsy10",
    "mathtext.fallback": "cm",
    "axes.unicode_minus": False,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 7,
    "axes.titlepad": 7,
    "axes.labelpad": 3,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 4,
    "ytick.major.pad": 4,
    "lines.linewidth": 1.0,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.grid": True,
    "grid.alpha": 0.06,
    "grid.color": "black",
    "grid.linewidth": 0.4,
    "axes.axisbelow": True,
    "legend.frameon": False,
    # The layout is rounded to the pixels of this resolution
    "figure.dpi": 110,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.03,
    "figure.constrained_layout.w_pad": 0.03,
    "figure.constrained_layout.hspace": 0.04,
    "figure.constrained_layout.wspace": 0.02,
})

GRID = load_grid()
LAT, LON, DEPTH = GRID["latitude"], GRID["longitude"], GRID["depth"]

# Sea of the domain: a sea cell without value is a hole, drawn in grey
DOMAIN = load_mask()[0].numpy()

# Always temperature, chlorophyll, salinity, then sea surface height; oxygen, the target, comes first
OCEAN = ["DOX", "CHL", "votemper", "vosaline"]
# Columns of the observed variables, the sea surface height first so that it stands above the oxygen of the members
OBSERVED = ["ssh", "CHL", "votemper", "vosaline"]
SEASONS = ["winter", "spring", "summer", "fall"]
MONTHS = ["june", "july", "august", "september"]

# fmt: off
#
NAMES = {
    "DOX"      : "Oxygen",
    "CHL"      : "Chlorophyll",
    "vosaline" : "Salinity",
    "votemper" : "Temperature",
    "ssh"      : "Sea surface height",
}
UNITS = {
    "DOX"      : r"$\mathrm{mmol\,m^{-3}}$",
    "CHL"      : r"$\mathrm{mg\,m^{-3}}$",
    "vosaline" : r"$\mathrm{PSU}$",
    "votemper" : r"$^\circ\mathrm{C}$",
    "ssh"      : r"$\mathrm{m}$",
}

# Units of the power spectra, the square of the units of the variables
SQUARED = {
    "DOX"      : r"$\mathrm{mmol^2\,m^{-6}}$",
    "CHL"      : r"$\mathrm{mg^2\,m^{-6}}$",
    "vosaline" : r"$\mathrm{PSU}^2$",
    "votemper" : r"$^\circ\mathrm{C}^2$",
    "ssh"      : r"$\mathrm{m}^2$",
}
CMAPS = {
    "DOX"      : cmo.haline,
    "CHL"      : cmo.algae,
    "vosaline" : cmo.amp,
    "votemper" : cmo.thermal,
    "ssh"      : cmo.diff,
}
COLORS = {"DOX": "#0077B6", "CHL": "#40C88C", "vosaline": "#BF3F64", "votemper": "#E67E22", "ssh": "#9C7AFF"}
GREY = "#828181"

# Labels of the rows and of the legends: the subscript conditions the posterior, the superscript is the member
LABELS = {
    "simulation"      : "Simulation $x$",
    "prior"           : r"Prior $\hat{x}$",
    "posterior-y"     : r"Posterior $\hat{x}_y$",
    "posterior-ystar" : r"Posterior $\hat{x}_{y^*}$",
    "posterior-L3"    : r"Posterior $\hat{x}_{\mathrm{L3}}$",
    "posterior-L4"    : r"Posterior $\hat{x}_{\mathrm{L4}}$",
}

# Depths of the mixed layer drawn behind the skill [m]
MIXED_LAYER = {"Winter": (40, 60), "Summer": (10, 25)}
# fmt: on

# Quantiles of the values at the ends of a colour scale
QUANTILES = (0.04, 0.96)

# Mercator keeps the true shape of the domain (about 1.4 wide for 1 high), PlateCarree squeezes it to 2 for 1
MAP = ccrs.Mercator(central_longitude=float(LON.mean()))
_corners = MAP.transform_points(ccrs.PlateCarree(), np.array([LON.min(), LON.max()]), np.array([LAT.min(), LAT.max()]))
ASPECT = float((_corners[1, 1] - _corners[0, 1]) / (_corners[1, 0] - _corners[0, 0]))

# Colorbars of the current figure, stretched to their panels once the layout is fixed (see fit_colorbars)
BARS = []

# Thickness of every colorbar, and distance between the last tick labels and a horizontal colorbar [in]
THICKNESS, GAP = 0.09, 0.1


def bold(text: str) -> str:
    r"""Writes a text in bold through mathtext, so that it can sit next to Computer Modern units."""
    return r"$\mathbf{" + text.replace(" ", r"\ ") + "}$"


def label(var: str) -> str:
    r"""Names a variable in bold, followed by its unit."""
    return f"{bold(NAMES[var])} [{UNITS[var]}]"


def line(style: str = "-", color: str = "black", **options) -> plt.Line2D:
    r"""Creates the handle of a line in a legend."""
    return plt.Line2D([], [], ls=style, color=color, **options)


def color_limits(values: np.ndarray, var: str) -> Normalize:
    r"""Computes the colour scale of a variable from the 4 % and 96 % quantiles of its values, NaN on land."""
    if var == "CHL":
        vmin, vmax = np.nanquantile(np.log10(np.clip(values, 1e-3, None)), QUANTILES)
        return LogNorm(10**vmin, 10**vmax)
    vmin, vmax = np.nanquantile(values, QUANTILES)
    if var == "ssh":
        vmax = max(abs(vmin), abs(vmax))
        return Normalize(-vmax, vmax)
    return Normalize(vmin, vmax)


def nice_step(span: float) -> float:
    r"""Rounds a step up to a readable value."""
    power = 10 ** np.floor(np.log10(span))
    return min(m * power for m in (1, 1.2, 1.5, 1.6, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * power >= span * (1 - 1e-9))


def round_limits(norm: Normalize) -> np.ndarray:
    r"""Widens the limits of a colour scale to readable values, with five ticks evenly spread along the colorbar.

    Arguments:
        norm: Colour scale, changed in place.

    Returns:
        ticks: Five ticks, the first and the last being the limits.
    """
    if isinstance(norm, LogNorm):
        # Window of five values of the 1-3-10 sequence closest to the limits
        values = np.array([m * 10.0**e for e in range(-4, 4) for m in (1, 3)])
        cost = [
            abs(np.log(values[i] / norm.vmin)) + abs(np.log(values[i + 4] / norm.vmax)) for i in range(len(values) - 4)
        ]
        ticks = values[int(np.argmin(cost)) :][:5]
    elif np.isclose(norm.vmin, -norm.vmax):
        ticks = nice_step(norm.vmax / 2) * np.arange(-2, 3)
    else:
        step = nice_step((norm.vmax - norm.vmin) / 4)
        while True:
            # The first tick sits on a multiple of the step, of its half or of its power of ten, in this order
            decimals = next(d for d in range(8) if np.isclose(round(step, d), step))
            grids = [step, step / 2, 10 ** np.floor(np.log10(step))]
            grids = [g for g in grids if np.isclose(round(g, decimals), g)]
            starts = [np.floor(norm.vmin / g + 1e-9) * g for g in grids]
            starts = [s for s in starts if s + 4 * step >= norm.vmax * (1 - 1e-9)]
            if starts:
                start = round(starts[0], decimals)
                break
            step = nice_step(step * 1.001)
        ticks = start + step * np.arange(5)
    norm.vmin, norm.vmax = float(ticks[0]), float(ticks[-1])
    return ticks


def colorbar(fig: plt.Figure, image, axes, name: str = "", horizontal: bool = False, room: float = 1.0):
    r"""Adds a rectangular colorbar with five ticks, whatever the scale.

    Arguments:
        fig: Figure.
        image: Drawn image.
        axes: Axes the colorbar spans.
        name: Label of the colorbar.
        horizontal: Whether the colorbar lies under the axes.
        room: Factor on the space left under a horizontal colorbar.

    Returns:
        bar: Colorbar.
    """
    if horizontal:
        rows = len({ax.get_subplotspec().rowspan.start for ax in np.ravel(axes)})
        bar = fig.colorbar(image, ax=axes, orientation="horizontal", fraction=0.16 / rows, pad=0.12 * room / rows)
        bar.set_label(name, labelpad=2)
    else:
        # This label only reserves the room: it is rewritten once the colorbar has its final place (fit_colorbars)
        bar = fig.colorbar(image, ax=axes, fraction=0.05, pad=0.03)
        bar.set_label(name, labelpad=4)
    bar.ax.tick_params(labelsize=6)
    bar.ax.grid(False)
    bar.outline.set_linewidth(0.6)
    ticks = round_limits(image.norm)
    bar.set_ticks(ticks, labels=[f"{round(t, 6):g}" for t in ticks])
    bar.ax.minorticks_off()
    BARS.append((bar, np.ravel(axes), horizontal, name))
    return bar


def fit_colorbars(fig: plt.Figure) -> None:
    r"""Fixes the layout, then stretches each colorbar to the drawn extent of its panels, at a fixed thickness."""
    # Maps keep their aspect inside a larger slot: the slot is what the layout gives the colorbar
    fig.canvas.draw()
    fig.set_layout_engine("none")
    width, height = fig.get_size_inches()
    renderer = fig.canvas.get_renderer()
    for bar, axes, horizontal, _ in BARS:
        # A colorbar keeps a fixed length-to-thickness ratio by default, which would undo the size given here
        bar.ax.set_box_aspect(None)
        boxes = [ax.get_position() for ax in axes]
        box = bar.ax.get_position()
        if horizontal:
            x0, x1 = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
            bottom = min(ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y0 for ax in axes)
            bar.ax.set_position([x0, bottom - (GAP + THICKNESS) / height, x1 - x0, THICKNESS / height])
        else:
            y0, y1 = min(b.y0 for b in boxes), max(b.y1 for b in boxes)
            bar.ax.set_position([box.x0, y0, THICKNESS / width, y1 - y0])
    # Vertical labels read from top to bottom, just right of the tick labels
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    named = [(bar, name) for bar, _, horizontal, name in BARS if not horizontal and name]
    for bar, _ in named:
        bar.set_label("")
    boxes = [bar.ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()) for bar, _ in named]
    for (bar, name), box in zip(named, boxes):
        right = max(
            b.x1
            for (other, _), b in zip(named, boxes)
            if np.isclose(other.ax.get_position().x0, bar.ax.get_position().x0)
        )
        x, y = right + 0.04 / width, (box.y0 + box.y1) / 2
        fig.text(x, y, name, rotation=270, rotation_mode="anchor", ha="center", va="bottom")
    BARS.clear()


def draw(ax: plt.Axes, values: np.ndarray, norm: Normalize, cmap, lon=LON, lat=LAT, zorder: int = 1):
    r"""Draws a field on a map (Y, X), or the points of a track (N), nothing where it is NaN."""
    style = {"cmap": cmap, "norm": norm, "rasterized": True, "transform": ccrs.PlateCarree()}
    if values.ndim == 1:
        return ax.scatter(lon, lat, c=values, s=2, lw=0, zorder=2, **style)
    return ax.pcolormesh(lon, lat, np.ma.masked_invalid(values), shading="auto", zorder=zorder, **style)


def frame(ax: plt.Axes, left: bool, bottom: bool) -> None:
    r"""Frames a map on the domain: grey where the domain is sea but nothing is drawn, white outside the domain.

    Arguments:
        ax: Map axis (Mercator).
        left: Whether to label the latitudes.
        bottom: Whether to label the longitudes.
    """
    ax.set_extent([LON.min(), LON.max(), LAT.min(), LAT.max()], crs=ccrs.PlateCarree())
    ax.set_facecolor("white")
    draw(ax, np.where(DOMAIN, 1.0, np.nan), None, ListedColormap(["#dcdcdc"]), zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), edgecolor="black", linewidth=0.3, zorder=3)
    ax.spines["geo"].set_linewidth(0.6)
    ax.gridlines(linewidth=0.4, color="black", alpha=0.06, xlocs=[29, 31, 33], ylocs=[44, 45, 46])
    ax.set_xticks([29, 31, 33], crs=ccrs.PlateCarree())
    ax.set_yticks([44, 45, 46], crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(number_format="g"))
    ax.yaxis.set_major_formatter(LatitudeFormatter(number_format="g"))
    ax.tick_params(labelleft=left, labelbottom=bottom, labelsize=6)


def maps(rows: int, columns: int, height: float) -> Tuple[plt.Figure, np.ndarray]:
    r"""Creates a grid of maps (rows, columns) at the width of the paper, of a given height [in]."""
    return plt.subplots(rows, columns, figsize=(WIDTH, height), squeeze=False, subplot_kw={"projection": MAP})


# ----------------------------------------------------------------------------------------------------------------------
# Figures of samples, one per version
# ----------------------------------------------------------------------------------------------------------------------


def extract(x: np.ndarray, variables: List[str], level: int = 0) -> Dict[str, Tuple]:
    r"""Extracts the fields of a state (C, Y, X), as (values, longitudes, latitudes) of each variable."""
    return {var: (x[CHANNELS[var] + (0 if var == "ssh" else level)], LON, LAT) for var in variables}


def regular_axis(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    r"""Finds the regular axis of the pixels of a product from the positions of its observations.

    Arguments:
        points: Latitudes or longitudes of the observations (N).

    Returns:
        axis: Centers of the pixels, those without any observation included (M).
        index: Index of each observation in this axis (N).
    """
    steps = np.diff(np.unique(points))
    step = np.median(steps[steps > 1e-3]) if (steps > 1e-3).any() else 0.025
    index = np.rint((points - points.min()) / step).astype(int)
    return np.linspace(points.min(), points.min() + step * index.max(), index.max() + 1), index


def observed(root: Path, name: str, date: str) -> Dict[str, Tuple]:
    r"""Loads the observations of an ensemble, on the grid of each product or along the tracks of the altimeters.

    Arguments:
        root: Folder of the results.
        name: Name of the experiment.
        date: Day of the ensemble.

    Returns:
        fields: (values, longitudes, latitudes) of each observed variable.
    """
    fields = {}
    with np.load(root / name / date / "observations.npz") as file:
        for var in OBSERVED:
            if f"{var}_values" not in file.files or len(file[f"{var}_values"]) == 0:
                continue
            lat, lon, values = (file[f"{var}_{key}"] for key in ["lat", "lon", "values"])
            if var == "ssh" and name == "posterior-L3":
                fields[var] = (values, lon, lat)
                continue
            (lat, row), (lon, column) = regular_axis(lat), regular_axis(lon)
            grid = np.full((len(lat), len(lon)), np.nan, dtype=np.float32)
            grid[row, column] = values
            fields[var] = (grid, lon, lat)
    return fields


def simulated(date: str, variables: List[str], level: int = 0) -> Dict[str, Tuple]:
    r"""Loads the fields of a day of the simulation, see extract."""
    return extract(load_states([date])[0].numpy(), variables, level)


def generated(root: Path, name: str, date: str, member: int, level: int = 0) -> Dict[str, Tuple]:
    r"""Loads the fields of a saved member, NaN on land, see extract."""
    x = np.load(root / name / date / "members.npy", mmap_mode="r")[member]
    return extract(np.where(load_mask().numpy(), x, np.nan), OCEAN, level)


def kept_dates(root: Path, *names: str) -> List[str]:
    r"""Lists the dates whose members are saved in every experiment."""
    return sorted(set.intersection(*({path.parent.name for path in (root / n).glob("*/members.npy")} for n in names)))


def figure_grid(
    rows: List[Tuple[str, Dict]], columns: List[List[str]], groups: List[List[int]], scale: List[int]
) -> plt.Figure:
    r"""Draws rows of maps, with one colour scale and one colorbar per variable and group of rows.

    Arguments:
        rows: Label and fields of each row, see extract and observed. A missing variable is left in grey.
        columns: Names of the variables of each group, written above it when they change.
        groups: Rows sharing a colour scale, their colorbar under their last row.
        scale: Rows whose values set the colour scales (a group without them uses all of them).
    """
    titled = columns[0] != columns[-1]
    gap = 0.8 if titled else 0.35
    fig, axes = maps(len(rows), 4, 0.7 + 0.875 * len(rows) + gap * (len(groups) - 1))
    for group, names in zip(groups, columns):
        for c, var in enumerate(names):
            own = [r for r in group if r in scale] or scale
            values = [rows[r][1][var][0].ravel() for r in own if var in rows[r][1]]
            image = plt.cm.ScalarMappable(color_limits(np.concatenate(values or [[0.1, 1.0]]), var), CMAPS[var])
            for r in group:
                if var in rows[r][1]:
                    field, lon, lat = rows[r][1][var]
                    # The noise of the observations can make the chlorophyll negative, out of a logarithmic scale
                    field = np.clip(field, 1e-3, None) if var == "CHL" else field
                    draw(axes[r, c], field, image.norm, image.cmap, lon, lat)
                frame(axes[r, c], left=c == 0, bottom=r == len(rows) - 1)
            # Titles under a colorbar need more room
            room = 1.6 if titled and group is not groups[-1] else 1.0
            colorbar(fig, image, axes[group, c], horizontal=True, room=room)
            if group[0] == 0 or titled:
                axes[group[0], c].set_title(label(var))
    for r, (text, _) in enumerate(rows):
        axes[r, 0].set_ylabel(text, labelpad=4)
    return fig


def figure_samples(root: Path, *names: str) -> Iterator[Tuple[str, plt.Figure]]:
    r"""Simulation or observations of a day, then four members, two versions per kept date.

    Arguments:
        root: Folder of the results.
        names: Experiments sharing the members: the prior, the posterior with y, or those with L3 and L4.
    """
    prior, real, count = names[0] == "prior", len(names) == 2, 4 // len(names)
    for date in kept_dates(root, *names):
        if prior:
            rows = [(LABELS["simulation"], simulated(f"{year}-{date}", OCEAN)) for year in PERIODS["test"]]
        elif real:
            rows = [(f"Observations $y_{{\\mathrm{{{name[-2:]}}}}}$", observed(root, name, date)) for name in names]
        else:
            # The simulation keeps every variable, so that it also sets the scales of the posterior rows
            rows = [(LABELS["simulation"], simulated(date, OCEAN + ["ssh"]))]
            rows += [("Observations $y$", observed(root, names[0], date))]
        columns, groups = ([OCEAN], [list(range(6))]) if prior else ([OBSERVED, OCEAN], [[0, 1], [2, 3, 4, 5]])
        scale = [0, 1] if prior else list(range(6)) if real else [0]

        for version in range(2):
            members = []
            for name in names:
                for m in range(count):
                    text = LABELS[name] if prior else f"{LABELS[name][:-1]}^{m + 1}$"
                    members.append((text, generated(root, name, date, version * count + m)))
            yield f"{date}_{version + 1}", figure_grid(rows + members, columns, groups, scale)


def list_cases(root: Path, *names: str) -> Iterator[Tuple[int, List[str]]]:
    r"""Lists the three dates of each of the five versions of a figure of the appendix, spread over the kept dates."""
    dates = kept_dates(root, *names)
    for v in range(min(5, len(dates))):
        yield v + 1, sorted({dates[(v + k * max(len(dates) // 3, 1)) % len(dates)] for k in range(3)})


def figure_cases(root: Path, kind: str, level: int = None) -> Iterator[Tuple[str, plt.Figure]]:
    r"""Appendix: three cases as pairs of rows, their observations or a member of their posterior at a depth.

    Arguments:
        root: Folder of the results.
        kind: Observations, 'y', 'ystar' or 'real' (L3 then L4, without simulation).
        level: Index of the level of the members, the observations if None.
    """
    names = ["posterior-L3", "posterior-L4"] if kind == "real" else [f"posterior-{kind}"]
    variables = OBSERVED if level is None else OCEAN
    for version, dates in list_cases(root, *names):
        rows = []
        for k, date in enumerate(dates):
            if kind != "real":
                rows.append((f"Simulation $x_{k + 1}$", simulated(date, variables, level or 0)))
            for name in names:
                fields = observed(root, name, date) if level is None else generated(root, name, date, 0, level)
                given = f"\\mathrm{{{name[-2:]}}}" if kind == "real" else f"y{'^*' if kind == 'ystar' else ''}_{k + 1}"
                if level is not None:
                    text = f"Posterior $\\hat{{x}}_{{{given}}}$"
                else:
                    text = f"Observations $y_{{{given}}}$" if kind == "real" else f"Observations ${given}$"
                if kind == "real":
                    text = f"{np.datetime64(date, 'D').item():%-d %b %Y}\n{text}"
                rows.append((text, fields))
        groups = [[r, r + 1] for r in range(0, len(rows), 2)]
        scale = list(range(0, len(rows), 1 if kind == "real" else 2))
        yield str(version), figure_grid(rows, [variables] * len(groups), groups, scale)


# ----------------------------------------------------------------------------------------------------------------------
# Figures of the gathered results
# ----------------------------------------------------------------------------------------------------------------------


def figure_seasons(root: Path, period: str = "training") -> plt.Figure:
    r"""Seasonal and vertical means of the simulation and of the prior, one colour scale per variable.

    Arguments:
        root: Folder of the results.
        period: Years of the simulation, see PERIODS.
    """
    seasons = load("seasons", root)
    simulation, prior = seasons["simulation"][list(PERIODS).index(period)], seasons["prior"]
    fig, axes = maps(8, 4, 7.7)
    for v, var in enumerate(OCEAN):
        c = CHANNELS[var] // 32
        norm = color_limits(simulation[:, c], var)
        for s in range(4):
            for k, values in enumerate([simulation[s, c], prior[s, c]]):
                ax = axes[2 * v + k, s]
                image = draw(ax, values, norm, CMAPS[var].resampled(12))
                frame(ax, left=s == 0, bottom=2 * v + k == 7)
                mean, std = np.nanmean(values), np.nanstd(values)
                text = f"{mean:.{0 if abs(mean) >= 100 else 1}f} ± {std:.{0 if std >= 10 else 1}f}"
                ax.text(0.03, 0.95, text, transform=ax.transAxes, ha="left", va="top", fontsize=5, zorder=4)
                if 2 * v + k == 0:
                    ax.set_title(SEASONS[s].capitalize())
        axes[2 * v, 0].set_ylabel(LABELS["simulation"], labelpad=4)
        axes[2 * v + 1, 0].set_ylabel(LABELS["prior"], labelpad=4)
        colorbar(fig, image, axes[2 * v : 2 * v + 2, :], label(var))
    return fig


def side_label(ax: plt.Axes, text: str, x: float) -> None:
    r"""Writes the label of a row of panels on its right, from top to bottom."""
    ax.annotate(text, xy=(x, 0.5), xycoords="axes fraction", rotation=-90, va="center", ha="center")


def depth_axis(ax: plt.Axes, left: bool) -> None:
    r"""Draws a downward logarithmic depth axis, labelled on the left panels only."""
    ax.set_yscale("log")
    ax.set_ylim(DEPTH[-1], DEPTH[0])
    if left:
        ax.set_ylabel(r"Depth [$\mathrm{m}$]")
    else:
        ax.tick_params(labelleft=False)


def draw_wasserstein(fig: plt.Figure, distances: np.ndarray) -> None:
    r"""Draws the Wasserstein distances against depth, in winter then in summer.

    Arguments:
        fig: Figure or subfigure to draw in.
        distances: Quartiles of W1, W2 and W3, per season and channel (3, 3, 2, C).
    """
    # A thin row on top holds the two lines of the legend, the second one centred under the first
    grid = fig.add_gridspec(2, 1, height_ratios=[0.1, 1], hspace=0.021)
    top = fig.add_subplot(grid[0])
    top.axis("off")
    axes = grid[1].subgridspec(2, 4).subplots(sharey=True, sharex=True)
    step = nice_step(np.nanmax(distances[..., : CHANNELS["ssh"]][1]) / 2)
    for r, season in enumerate(["Winter", "Summer"]):
        for c, var in enumerate(OCEAN):
            ax = axes[r, c]
            w1, w2, w3 = distances[:, :, r, CHANNELS[var] : CHANNELS[var] + 32].transpose(1, 0, 2)
            ax.fill_betweenx(DEPTH, w3[0], w3[2], color=COLORS[var], alpha=0.25, lw=0)
            ax.plot(w1[1], DEPTH, "--", color="#4A5863")
            ax.plot(w2[1], DEPTH, ":", color=GREY)
            ax.plot(w3[1], DEPTH, "-", color=COLORS[var])
            depth_axis(ax, c == 0)
            ax.set_xlim(0, 2 * step)
            ax.set_xticks([0, step, 2 * step], [f"{t:.1f}" if step >= 0.1 else f"{t:g}" for t in [0, step, 2 * step]])
            if r == 0:
                ax.set_title(bold(NAMES[var]))
        side_label(axes[r, -1], season, 1.08)
    fig.supxlabel(r"1-Wasserstein ($\downarrow$) [$-$]", fontsize=7)
    style = {"handlelength": 2.0, "borderpad": 0}
    texts = [r"$W_1$: simulation vs simulation (daily)", r"$W_2$: simulation vs simulation (yearly)"]
    options = {"loc": "upper center", "bbox_to_anchor": (0.5, 1.0), "ncol": 2, "columnspacing": 4.5}
    top.add_artist(top.legend([line("--", "#4A5863"), line(":", GREY)], texts, **options, **style))
    top.legend([line()], [r"$W_3$: prior vs simulation (daily)"], loc="lower center", bbox_to_anchor=(0.5, 0), **style)


def draw_spectra(fig: plt.Figure, wavelengths: np.ndarray, spectra: np.ndarray) -> None:
    r"""Draws the power spectra at the surface and at 40 m, in winter then in summer.

    Arguments:
        fig: Figure or subfigure to draw in.
        wavelengths: Wavelengths (K) [km].
        spectra: Spectra of the simulation then of the prior, per season and channel (2, 2, C, K).
    """
    axes = fig.subplots(4, 4, sharex=True, sharey=True)
    for r, (season, level) in enumerate([(0, 0), (0, 23), (1, 0), (1, 23)]):
        for c, var in enumerate(OCEAN):
            ax = axes[r, c]
            simulation, prior = spectra[:, season, CHANNELS[var] + level]
            ax.loglog(wavelengths, simulation, "--", color=GREY)
            ax.loglog(wavelengths, prior, color=COLORS[var])
            text = f"{DEPTH[level]:.1f}" + r" [$\mathrm{m}$]"
            ax.text(0.95, 0.92, text, transform=ax.transAxes, ha="right", va="top", fontsize=6)
            if r == 0:
                ax.set_title(f"{bold(NAMES[var])}\n[{SQUARED[var]}]")
        side_label(axes[r, -1], ["Winter", "Summer"][season], 1.12)
    # The axes share x, so one inversion turns them all
    axes[0, 0].invert_xaxis()
    fig.supxlabel(r"Wavelength $\lambda$ [$\mathrm{km}$]", fontsize=7)
    fig.supylabel("Power spectrum", fontsize=7)
    handles = [line("--", GREY), line()]
    fig.legend(handles, [LABELS["simulation"], LABELS["prior"]], loc="outside upper center", ncol=2)


def figure_distributions(root: Path) -> plt.Figure:
    r"""Wasserstein distances (A) above the power spectra (B), on a whole page."""
    distributions = load("distributions", root)
    fig = plt.figure(figsize=(WIDTH, 9.4))
    top, below = fig.subfigures(2, 1, height_ratios=[4.0, 5.4], hspace=0.04)
    draw_wasserstein(top, distributions["wasserstein"])
    draw_spectra(below, distributions["wavelengths"], distributions["spectra"])
    for sub, letter in [(top, "A"), (below, "B")]:
        sub.text(0.0, 1.0, bold(letter), ha="left", va="top", fontsize=9)
    return fig


def figure_ssh_spectra(root: Path) -> plt.Figure:
    r"""Appendix: power spectra of the sea surface height, in winter and in summer."""
    distributions = load("distributions", root)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), sharex=True, sharey=True)
    for s, season in enumerate(["Winter", "Summer"]):
        simulation, prior = distributions["spectra"][:, s, CHANNELS["ssh"]]
        axes[s].loglog(distributions["wavelengths"], simulation, "--", color=GREY)
        axes[s].loglog(distributions["wavelengths"], prior, color=COLORS["ssh"])
        axes[s].set_title(season)
    axes[0].invert_xaxis()
    axes[0].set_ylabel(f"{bold(NAMES['ssh'])} [{SQUARED['ssh']}]")
    fig.supxlabel(r"Wavelength $\lambda$ [$\mathrm{km}$]", fontsize=7)
    handles = [line("--", GREY), line(color=COLORS["ssh"])]
    fig.legend(handles, [LABELS["simulation"], LABELS["prior"]], loc="outside upper center", ncol=2)
    return fig


def figure_skill(root: Path) -> plt.Figure:
    r"""Skill, spread and spread-skill ratio against depth, with and without observations."""
    values = load("skill", root)["values"]
    fig, axes = plt.subplots(6, 4, figsize=(WIDTH, 8.6), sharey=True)
    for m, (metric, unit) in enumerate([("skill", r"($\downarrow$)"), ("spread", ""), ("ratio", "[$-$]")]):
        for s, season in enumerate(["Winter", "Summer"]):
            r = 2 * m + s
            for c, var in enumerate(OCEAN):
                ax = axes[r, c]
                if metric == "ratio":
                    ax.axvline(1, color="black", lw=0.6)
                ax.axhspan(*MIXED_LAYER[season], color=GREY, alpha=0.12, lw=0, zorder=0)
                for name, style, color in [("prior", "--", GREY), ("posterior-y", "-", COLORS[var])]:
                    channels = slice(CHANNELS[var], CHANNELS[var] + 32)
                    median, low, high = values[:, m, COMPARED.index(name), s, channels]
                    ax.fill_betweenx(DEPTH, low, high, color=color, alpha=0.25, lw=0)
                    ax.plot(median, DEPTH, style, color=color)
                depth_axis(ax, c == 0)
                if r == 0:
                    ax.set_title(label(var))
            side_label(axes[r, -1], f"{season} {metric} {unit}", 1.1)
    handles = [line("--", GREY), line()]
    fig.legend(handles, [LABELS["prior"], LABELS["posterior-y"]], loc="outside upper center", ncol=2)
    return fig


def figure_detection(root: Path) -> plt.Figure:
    r"""Balanced accuracy, precision and recall on the shelf against depth, at 63 and at the best second threshold."""
    detection = load("detection", root)
    rule, second = int(detection["rule"]), int(detection["threshold"])
    height = 2.5
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, height), sharey=True)
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - 0.53 / height))
    # A single colour when no other threshold does better than 63
    thresholds = {0: "#1d3557"} | ({second: "#40C88C"} if second else {})
    styles = {"prior": ":", "posterior-y": "-", "posterior-ystar": "--"}
    for a, metric in enumerate(["balanced_accuracy", "precision", "recall"]):
        for t, color in thresholds.items():
            for name, style in styles.items():
                scores = 100 * detection[metric][COMPARED.index(name), rule, 1, t, :32]
                axes[a].plot(scores, DEPTH, style, color=color)
        depth_axis(axes[a], a == 0)
        axes[a].set_xlabel(metric.replace("_", " ").capitalize() + r" ($\uparrow$) [$\%$]")
    # Two legends stacked above the panels: the line styles first, the two thresholds centred below
    options = {"loc": "lower center", "handlelength": 2.0, "columnspacing": 3.0}
    handles = [line(style) for style in styles.values()]
    fig.legend(handles, [LABELS[n] for n in styles], bbox_to_anchor=(0.5, 1 - 0.31 / height), ncol=3, **options)
    handles = [line(color=color) for color in thresholds.values()]
    texts = [f"Threshold {HYPOXIA_THRESHOLDS[t]:g} [{UNITS['DOX']}]" for t in thresholds]
    fig.legend(handles, texts, bbox_to_anchor=(0.5, 1 - 0.495 / height), ncol=2, **options)
    return fig


def list_thresholds(root: Path) -> Tuple[int, List[int]]:
    r"""Returns the best rule, then 63 and the best second threshold, as indices."""
    detection = load("detection", root)
    return int(detection["rule"]), sorted({0, int(detection["threshold"])})


def figure_hypoxia_maps(root: Path) -> Iterator[Tuple[str, plt.Figure]]:
    r"""Monthly hypoxia density of the simulation and precision of the ensembles, over 0-25 m, per threshold."""
    results, (rule, thresholds) = load("hypoxia_maps", root), list_thresholds(root)
    highest = np.nanquantile(results["density"][results["density"] > 0], QUANTILES[1])
    for t in thresholds:
        fig, axes = maps(4, 4, 3.9)
        fig.get_layout_engine().set(hspace=0.1)
        density = plt.cm.ScalarMappable(Normalize(0, highest), "BuPu")
        precision = plt.cm.ScalarMappable(Normalize(0, 100), "OrRd")
        colorbar(fig, density, axes[0, :], "Hypoxia density [$\\%$]")
        colorbar(fig, precision, axes[1:, :], r"Precision ($\uparrow$) [$\%$]")
        for c, month in enumerate(MONTHS):
            draw(axes[0, c], results["density"][c], density.norm, density.cmap)
            for e in range(len(COMPARED)):
                # White where the simulation exists but nothing is predicted hypoxic: the precision is undefined
                draw(axes[e + 1, c], results["density"][c], None, ListedColormap(["white"]))
                draw(axes[e + 1, c], results["precision"][e, c, rule, t], precision.norm, precision.cmap)
            for r in range(4):
                frame(axes[r, c], left=c == 0, bottom=r == 3)
            axes[0, c].set_title(month.capitalize())
        for r, name in enumerate(["simulation", *COMPARED]):
            axes[r, 0].set_ylabel(LABELS[name], labelpad=4)
        yield f"{HYPOXIA_THRESHOLDS[t]:g}", fig


def figure_bottom(root: Path) -> Iterator[Tuple[str, plt.Figure]]:
    r"""How often the seafloor of the shelf is hypoxic in summer, and how well it is detected, per threshold."""
    results, (rule, thresholds) = load("bottom", root), list_thresholds(root)
    for t in thresholds:
        fig = plt.figure(figsize=(WIDTH, 2.35))
        grid = fig.add_gridspec(1, 3)
        posterior = results["frequency"][COMPARED.index("posterior-y"), rule, t]
        axes = []
        for k, (values, name) in enumerate([(results["simulation"], "simulation"), (posterior, "posterior-y")]):
            ax = fig.add_subplot(grid[k], projection=MAP)
            image = draw(ax, values, Normalize(0, 100), "BuPu")
            frame(ax, left=k == 0, bottom=True)
            ax.set_title(LABELS[name])
            ax.set_anchor("N")
            axes.append(ax)
        bar = colorbar(fig, image, axes, horizontal=True)
        bar.set_label(r"Hypoxic days at the seafloor [$\%$]", labelpad=5)

        ax = fig.add_subplot(grid[2])
        ax.set_box_aspect(ASPECT)
        # An empty title and the same anchor put the bars at the height of the maps
        ax.set_title(" ")
        ax.set_anchor("N")
        ax.yaxis.set_label_position("right")
        for e, (name, color) in enumerate(zip(COMPARED, [GREY, "#1d3557", "#457b9d"])):
            scores = 100 * results["balanced_accuracy"][e, rule, t]
            bars = ax.bar(np.arange(2) + (e - 1) * 0.26, scores, 0.26, color=color, label=LABELS[name])
            ax.bar_label(bars, fmt="%.0f", fontsize=5, padding=1)
        ax.set_xticks([0, 1], ["Seafloor\n" + r"< 50 [$\mathrm{m}$]", "Seafloor\n" + r"50–125 [$\mathrm{m}$]"])
        ax.set_ylabel(r"Balanced accuracy ($\uparrow$) [$\%$]", rotation=270, va="bottom")
        ax.set_ylim(0, 110)
        ax.set_yticks([])
        fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=3)
        yield f"{HYPOXIA_THRESHOLDS[t]:g}", fig


def select_profiles(results: Dict[str, np.ndarray], versions: int = 5) -> List[np.ndarray]:
    r"""Selects eight oxygen profiles per version, spread along the longitudes, on a seafloor of at least 100 m.

    Arguments:
        results: Gathered profiles, see gather_profiles.
        versions: Number of versions.

    Returns:
        selected: Indices of the profiles of each version, from west to east.
    """
    profiles = load_profiles()
    levels = np.isfinite(results["measured"][:, 0, DEPTH <= 100]).sum(axis=-1)
    ensembles = np.isfinite(results["quantiles"][1, :, :, 0, 0]).all(axis=0)
    index = np.flatnonzero((levels >= 8) & ensembles & (profiles["seafloor"] >= 100))
    index = index[np.argsort(profiles["lon"][index], kind="stable")]
    parts = [part for part in np.array_split(index, 8) if len(part)]
    count = min(versions, min((len(part) for part in parts), default=0))
    return [np.array([part[(v * len(part)) // count] for part in parts]) for v in range(count)]


def place_numbers(points: np.ndarray, reach: float = 0.42) -> np.ndarray:
    r"""Places a number beside each point of a map, on its side farthest from the other points and numbers.

    Arguments:
        points: Longitude and latitude of the points (points, 2) [°].
        reach: Distance between a point and its number [° of longitude].

    Returns:
        placed: Longitude and latitude of the centre of the numbers (points, 2) [°].
    """
    squeeze = np.array([1.0, np.cos(np.deg2rad(points[:, 1].mean()))])
    angles = np.arange(8) * np.pi / 4
    sides = reach * np.stack([np.cos(angles), np.sin(angles)], axis=1) * squeeze
    inside = [LON.min() + 0.2, LAT.min() + 0.2], [LON.max() - 0.2, LAT.max() - 0.2]
    placed = np.zeros((0, 2))
    for k, point in enumerate(points):
        taken = np.concatenate([np.delete(points, k, axis=0), placed])
        spots = point + sides
        room = np.linalg.norm((spots[:, None] - taken[None]) / squeeze, axis=-1).min(axis=1)
        room[((spots < inside[0]) | (spots > inside[1])).any(axis=1)] = -1
        placed = np.concatenate([placed, spots[[room.argmax()]]])
    return placed


def figure_profiles(root: Path) -> Iterator[Tuple[str, plt.Figure]]:
    r"""Where eight in situ profiles are, then each of them against the posteriors, the prior and the climatology."""
    results, table = load("profiles", root), load_profiles()
    shown = DEPTH <= 100
    colors = {"prior": GREY, "posterior-L3": COLORS["DOX"], "posterior-L4": "#E69F00"}
    for version, index in enumerate(select_profiles(results)):
        fig = plt.figure(figsize=(WIDTH, 3.3))
        grid = fig.add_gridspec(3, 4)
        where = fig.add_subplot(grid[0, 0], projection=MAP)
        frame(where, left=True, bottom=True)
        first = None
        numbers = place_numbers(np.stack([table["lon"][index], table["lat"][index]], axis=1))
        for k, p in enumerate(index):
            lon, lat = table["lon"][p], table["lat"][p]
            where.plot(lon, lat, "x", color="black", ms=3.5, mew=0.8, transform=ccrs.PlateCarree())
            style = {"ha": "center", "va": "center", "fontsize": 6, "transform": ccrs.PlateCarree()}
            where.text(*numbers[k], str(k + 1), **style)

            ax = fig.add_subplot(grid[1 + k // 4, k % 4], sharex=first, sharey=first)
            ax.set_box_aspect(ASPECT)
            first = first or ax
            for name, color in colors.items():
                low, median, high = results["quantiles"][:, PROFILED.index(name), p, 0][:, shown]
                ax.fill_betweenx(DEPTH[shown], low, high, color=color, alpha=0.3 if name == "prior" else 0.25, lw=0)
                if name != "prior":
                    ax.plot(median, DEPTH[shown], color=color)
            ax.plot(results["single"][0, p, 0, shown], DEPTH[shown], "--", color="black", lw=0.8)
            ax.plot(results["measured"][p, 0, shown], DEPTH[shown], "o", ms=2.0, color="black")
            ax.text(0.06, 0.94, bold(str(k + 1)), transform=ax.transAxes, ha="left", va="top")
            if k % 4 == 0:
                ax.set_ylabel(r"Depth [$\mathrm{m}$]")
            else:
                ax.tick_params(labelleft=False)
            if k < 4:
                ax.tick_params(labelbottom=False)
        fig.supxlabel(label("DOX"), fontsize=7)
        first.set_ylim(100, 0)
        first.set_xlim(0, 400)

        # The legend fills the rest of the first row: the generated states, then the references
        room = fig.add_subplot(grid[0, 1:])
        room.axis("off")
        handles = [plt.Rectangle((0, 0), 1, 1, color=GREY, alpha=0.3)]
        handles += [line(color=colors[name]) for name in PROFILED[1:]]
        texts = [LABELS[name] for name in PROFILED]
        style = {"ncol": 3, "columnspacing": 2.0}
        room.add_artist(room.legend(handles, texts, loc="lower center", bbox_to_anchor=(0.5, 0.52), **style))
        handles = [line("", marker="o", ms=2.5), line("--", lw=0.8)]
        room.legend(handles, ["In situ", "Climatology"], loc="upper center", bbox_to_anchor=(0.5, 0.48), **style)
        yield str(version + 1), fig


# Each figure takes the folder of the results, and returns a figure or the versions (suffix, figure) to choose from
FIGURES: Dict[str, Callable] = {
    "m01_prior_samples": lambda root: figure_samples(root, "prior"),
    "m02_seasons": figure_seasons,
    "m03b_distributions_variant": figure_distributions,
    "m04_posterior_samples": lambda root: figure_samples(root, "posterior-y"),
    "m05_skill": figure_skill,
    "m06_detection": figure_detection,
    "m07_hypoxia_maps": figure_hypoxia_maps,
    "m08_bottom": figure_bottom,
    "m09_real_samples": lambda root: figure_samples(root, "posterior-L3", "posterior-L4"),
    "m10_profiles": figure_profiles,
    "a0_ssh_spectra": figure_ssh_spectra,
    "a0_seasons_validation": lambda root: figure_seasons(root, "validation"),
    "a0_seasons_test": lambda root: figure_seasons(root, "test"),
}

# Appendix, for each kind of observations: the observations, then the members at the surface and at 45.8 m
for prefix, kind in {"a1_satellite": "y", "a2_high_resolution": "ystar", "a3_real": "real"}.items():
    for suffix, level in {"observations": None, "members_surface": 0, "members_deep": 24}.items():
        FIGURES[f"{prefix}_{suffix}"] = partial(figure_cases, kind=kind, level=level)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw the figures of the paper.")
    parser.add_argument("--root", "-r", type=Path, default=PATH_RESULTS, help="Folder of the results.")
    parser.add_argument("--only", nargs="*", default=list(FIGURES), choices=list(FIGURES), help="Figures to draw.")
    args = parser.parse_args()

    folder = args.root / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        result = FIGURES[name](args.root)
        for suffix, fig in [("", result)] if isinstance(result, plt.Figure) else result:
            fit_colorbars(fig)
            path = folder / (f"{name}_{suffix}" if suffix else name)
            fig.savefig(f"{path}.png", dpi=256)
            fig.savefig(f"{path}.pdf", dpi=256)
            plt.close(fig)
            print(path.name, flush=True)
