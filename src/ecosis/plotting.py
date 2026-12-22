"""Plots of spectra and metadata, ready for publication.

Figures are sized and lettered for a two-column journal page (7.2 inches wide,
8-9 pt sans-serif). Every function draws on ``ax`` if given, otherwise on a new
figure, and returns the matplotlib ``Axes`` so the result can be customised.
Titles are left out, as journals put them in the caption; pass ``title=`` to add
one. :func:`save_figure` writes files that journals accept.
"""

from __future__ import annotations

import contextlib
import functools
import json
from collections.abc import Iterable, Mapping
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import get_font_names
from matplotlib.ticker import MaxNLocator

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from .dataset import Dataset
    from .spectra import SpectraData

# Categorical order chosen so neighbours stay distinct with colour-blindness.
COLORS = (
    "#257de0", "#f47230", "#00b894", "#f2a600",
    "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)  # fmt: skip
OTHER = "#9c9c9c"
INK, MUTED, GRID, AXIS = "#191919", "#4d4d4d", "#ececec", "#4d4d4d"
WIDTH = 7.2  # inches; two journal columns


def _trimmed(name: str, low: float, high: float) -> LinearSegmentedColormap:
    colors = mpl.colormaps[name](np.linspace(low, high, 256))
    return LinearSegmentedColormap.from_list(f"ecosis_{name}", colors)


# Perceptually uniform and safe for colour-blind readers and greyscale print.
SEQUENTIAL = mpl.colormaps["viridis"]
# Lines: without the palest yellow, which vanishes on white.
_LINE_CMAP = _trimmed("viridis", 0.0, 0.9)

# Spectral regions named above the plots (nm).
_REGIONS = (("VIS", 400, 700), ("NIR", 700, 1300), ("SWIR", 1300, 2500))
_REGION_COLORS = {"NIR": "#a34a4a", "SWIR": "#8c8c8c"}
# Approximate appearance of light from 400 to 700 nm.
_VISIBLE = LinearSegmentedColormap.from_list(
    "ecosis_visible",
    [
        (0.00, "#5b3fa6"), (0.17, "#3a62d8"), (0.30, "#22a7c9"), (0.43, "#3cb44a"),
        (0.60, "#e8d21d"), (0.70, "#f28c28"), (0.83, "#dc2f2f"), (1.00, "#a01c1c"),
    ],
)  # fmt: skip


# -- Style ------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _fonts() -> list[str]:
    installed = set(get_font_names())
    wanted = ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
    return [f for f in wanted if f in installed] or ["DejaVu Sans"]


def _style() -> dict[str, Any]:
    # Named fonts, not "sans-serif": that would be looked up again when the
    # figure is shown, after this style has ended.
    return {
        "font.family": _fonts(),
        "font.size": 8,
        "figure.dpi": 150,
        "figure.facecolor": "white",
    }


@contextlib.contextmanager
def _settings(changes: dict[str, Any]):
    """Change some matplotlib settings for a while.

    Unlike ``rc_context`` it restores only these. Jupyter turns on interactive
    display while the first figure is made, and undoing that hides later ones.
    """
    before = {key: mpl.rcParams[key] for key in changes}
    mpl.rcParams.update(changes)
    try:
        yield
    finally:
        mpl.rcParams.update(before)


def _styled(function):
    """Apply the publication style while a plot is being drawn."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with _settings(_style()):
            return function(*args, **kwargs)

    return wrapper


def save_figure(ax: Axes, path: str | Path, dpi: int = 600) -> Path:
    """Save the figure that contains ``ax`` for publication.

    The extension sets the format. Prefer ``.pdf`` or ``.svg``, which stay sharp
    at any size and keep text editable; use ``.png`` or ``.tif`` where pixels
    are required.
    """
    path = Path(path)
    options: dict[str, Any] = {}
    if path.suffix.lower() in (".tif", ".tiff"):
        options["pil_kwargs"] = {"compression": "tiff_lzw"}
    # Type 42 embeds real fonts; many journals reject matplotlib's default Type 3.
    fonts = {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}
    with _settings({**_style(), **fonts}):
        ax.figure.savefig(
            path, dpi=dpi, bbox_inches="tight", pad_inches=0.03, **options
        )
    return path


def _axes(ax: Axes | None, figsize: tuple[float, float]) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set(color=AXIS, linewidth=0.8)
    ax.tick_params(
        color=AXIS, labelcolor=INK, labelfontfamily=_fonts(),
        length=3, width=0.8, direction="out", labelsize=8,
    )  # fmt: skip
    ax.xaxis.label.set(color=INK, fontsize=9, fontfamily=_fonts())
    ax.yaxis.label.set(color=INK, fontsize=9, fontfamily=_fonts())
    ax.set_axisbelow(True)
    return ax


def _colorbar(ax: Axes, mappable, label: str, **kwargs) -> None:
    bar = ax.figure.colorbar(mappable, ax=ax, pad=0.015, aspect=28, **kwargs)
    bar.set_label(label, color=INK, fontsize=9)
    bar.outline.set_visible(False)
    bar.ax.tick_params(
        color=AXIS, labelcolor=INK, labelfontfamily=_fonts(),
        length=2.5, width=0.8, labelsize=8,
    )  # fmt: skip


def _title(ax: Axes, title: str | None, pad: float = 6) -> None:
    if title:
        ax.set_title(
            title,
            loc="left",
            color=INK,
            fontsize=9,
            fontweight="bold",
            fontfamily=_fonts(),
            pad=pad,
        )


def _note(ax: Axes, text: str) -> None:
    """Small print inside the plot, for facts the caption must not lose."""
    ax.text(
        0.99, 0.98, text, transform=ax.transAxes, ha="right", va="top",
        fontsize=7, color=MUTED, zorder=10,
    )  # fmt: skip


def _plain(name: Any) -> str:
    """Column name as a label: "leaf_area" -> "leaf area"."""
    return str(name).replace("_", " ")


def _legend(ax: Axes, title: str) -> None:
    legend = ax.legend(
        title=_plain(title), frameon=False, labelcolor=INK, fontsize=8,
        loc="upper left", bbox_to_anchor=(1.01, 1), alignment="left",
        handlelength=1.6, borderaxespad=0,
    )  # fmt: skip
    legend.get_title().set(color=INK, fontsize=8, fontweight="bold")
    for handle in legend.legend_handles:
        handle.set_alpha(1)
        handle.set_linewidth(2.2)


# -- Data helpers -----------------------------------------------------------


def _value_label(data: SpectraData) -> str:
    quantity = (data.dataset.quantity if data.dataset else "") or "value"
    unit = {100.0: " (%)", 10000.0: " (×10,000)"}.get(data.scale, "")
    return quantity.capitalize() + unit


def _with_gaps(wavelengths: np.ndarray, values: np.ndarray):
    """Insert NaN where bands were removed, so lines do not bridge the gap."""
    if len(wavelengths) < 3:
        return wavelengths, values
    steps = np.diff(wavelengths)
    at = np.flatnonzero(steps > max(20.0, 5 * np.median(steps))) + 1
    middle = wavelengths[at] - steps[at - 1] / 2
    return np.insert(wavelengths, at, middle), np.insert(values, at, np.nan, axis=-1)


def _groups(
    column: pd.Series, palette: Mapping[Any, str] | None
) -> list[tuple[str, str, np.ndarray]]:
    """(label, colour, row positions); groups that exceed the palette are pooled."""
    counts = column.value_counts()
    if palette:
        colors = {k: palette[k] for k in counts.index if k in palette}
    else:
        # All eight only when nothing needs pooling into "Other".
        n = len(COLORS) if len(counts) <= len(COLORS) else len(COLORS) - 1
        colors = dict(zip(sorted(counts.index[:n], key=str), COLORS))
    values = column.to_numpy()
    result = []
    for key, color in colors.items():
        rows = np.flatnonzero(column.eq(key).fillna(False).to_numpy(dtype=bool))
        result.append((str(key), color, rows))
    used = column.isin(list(colors)).to_numpy()
    pooled = np.flatnonzero(~used & ~pd.isna(values))
    missing = np.flatnonzero(pd.isna(values))
    if len(pooled):
        result.append((f"Other ({len(counts) - len(colors)} groups)", OTHER, pooled))
    if len(missing):
        result.append(("Missing", "#d5d5d5", missing))
    return result


def _require(data: SpectraData) -> None:
    if not len(data) or not len(data.wavelengths):
        raise ValueError("There are no spectra to plot")


def _spectral_axes(ax: Axes, data: SpectraData, ylabel: str, grid: bool = True) -> None:
    if grid:
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel(ylabel)
    w = data.wavelengths
    if len(w) > 1:
        ax.set_xlim(w[0], w[-1])
        _region_strip(ax, w[0], w[-1])


def _region_strip(ax: Axes, low: float, high: float) -> None:
    """Name the spectral regions in a thin strip above the plot."""
    if low < 200 or high > 3000:  # band numbers, or thermal infrared
        return
    strip = ax.inset_axes([0, 1.015, 1, 0.022])
    strip.axis("off")
    for name, start, stop in _REGIONS:
        a, b = max(start, low), min(stop, high)
        if b <= a:
            continue
        if name == "VIS":
            strip.imshow(
                np.linspace(a, b, 200)[None, :],
                cmap=_VISIBLE, vmin=400, vmax=700, extent=(a, b, 0, 1), aspect="auto",
            )  # fmt: skip
        else:
            strip.axvspan(a, b, color=_REGION_COLORS[name], linewidth=0)
        if (b - a) / (high - low) > 0.06:
            strip.text(
                (a + b) / 2,
                1.6,
                name,
                ha="center",
                va="bottom",
                fontsize=7,
                color=MUTED,
            )
    strip.set(xlim=(low, high), ylim=(0, 1))


# -- Spectra ----------------------------------------------------------------


@_styled
def plot_spectra(
    data: SpectraData,
    color_by: str | None = None,
    *,
    max_spectra: int | None = 200,
    palette: Mapping[Any, str] | None = None,
    title: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Draw individual spectra as lines.

    Parameters
    ----------
    color_by
        Metadata column. Numeric columns with more than eight distinct values
        get a colour scale; others get one colour per group, and groups beyond
        the palette are drawn in grey as "Other".
    max_spectra
        Draw a random subset of this size if there are more (None draws all).
        A note in the plot says when this happens.
    palette
        ``{group: colour}``, to keep colours the same across figures.
    """
    _require(data)
    total = len(data)
    if color_by is not None:
        data._column(color_by)
    if max_spectra is not None and total > max_spectra:
        data = data.sample(max_spectra)
    ax = _axes(ax, (WIDTH, 3.6))
    x, y = _with_gaps(data.wavelengths, data.spectra.to_numpy())
    n = len(data)
    style = {
        "linewidth": 1.2 if n <= 10 else 0.6,
        "alpha": 1.0 if n <= 10 else 0.75 if n <= 60 else 0.55,
        "solid_joinstyle": "round",
    }

    if color_by is None:
        ax.plot(x, y.T, color=COLORS[0], **style)
    else:
        column = data._column(color_by)
        numeric = (
            pd.api.types.is_numeric_dtype(column)
            and not pd.api.types.is_bool_dtype(column)
            and column.nunique() > len(COLORS)
        )
        if numeric and not palette:
            norm = Normalize(column.min(), column.max())
            values = column.to_numpy(dtype=float)
            # Spectra without a value go underneath the coloured ones.
            for i in np.argsort(~np.isnan(values), kind="stable"):
                missing = np.isnan(values[i])
                color = "#c4c4c4" if missing else _LINE_CMAP(norm(values[i]))
                ax.plot(x, y[i], color=color, **style)
            note = " (grey: no value)" if column.isna().any() else ""
            mappable = mpl.cm.ScalarMappable(norm, _LINE_CMAP)
            _colorbar(ax, mappable, _plain(color_by) + note)
        else:
            for label, color, rows in _groups(column, palette):
                lines = ax.plot(x, y[rows].T, color=color, **style)
                lines[0].set_label(label)
            _legend(ax, color_by)

    _spectral_axes(ax, data, _value_label(data))
    if n < total:
        _note(ax, f"Random {n:,} of {total:,} spectra")
    _title(ax, title, pad=22)
    return ax


@_styled
def plot_mean(
    data: SpectraData,
    group_by: str | None = None,
    *,
    band: str | None = "std",
    palette: Mapping[Any, str] | None = None,
    title: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Draw the mean spectrum, overall or per group, with a shaded spread.

    ``band`` is ``"std"`` (one standard deviation), ``"iqr"`` (25th to 75th
    percentile), ``"minmax"`` or ``None``.
    """
    _require(data)
    if band not in ("std", "iqr", "minmax", None):
        raise ValueError("band must be 'std', 'iqr', 'minmax' or None")
    if group_by is None:
        groups = [("All", COLORS[0], np.arange(len(data)))]
    else:
        groups = _groups(data._column(group_by), palette)
    ax = _axes(ax, (WIDTH, 3.6))
    for label, color, rows in groups:
        part = data.spectra.iloc[rows]
        mean = part.mean()
        if band == "std":
            sd = part.std().fillna(0)
            low, high = mean - sd, mean + sd
        elif band == "iqr":
            low, high = part.quantile(0.25), part.quantile(0.75)
        else:
            low, high = part.min(), part.max()
        x, stack = _with_gaps(data.wavelengths, np.vstack([mean, low, high]))
        if band is not None:
            ax.fill_between(x, stack[1], stack[2], color=color, alpha=0.18, linewidth=0)
        ax.plot(
            x, stack[0], color=color, linewidth=1.5, label=f"{label} (n={len(rows):,})"
        )
    if group_by is not None:
        _legend(ax, group_by)
    _spectral_axes(ax, data, _value_label(data))
    spread = {
        "std": "Mean ± 1 SD",
        "iqr": "Mean, 25th–75th percentile",
        "minmax": "Mean, full range",
        None: "Mean",
    }[band]
    _note(ax, spread if group_by else f"{spread} (n={len(data):,})")
    _title(ax, title, pad=22)
    return ax


@_styled
def plot_heatmap(
    data: SpectraData,
    sort_by: str | None = None,
    *,
    title: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Show every spectrum as one row of an image.

    Good for spotting outliers and structure in large datasets. ``sort_by``
    orders the rows by a metadata column. Colours span the 1st to 99th
    percentile of the values.
    """
    _require(data)
    spectra = data.spectra
    if sort_by is not None:
        order = data._column(sort_by).reset_index(drop=True).sort_values(kind="stable")
        spectra = spectra.iloc[order.index]
    x, values = _with_gaps(data.wavelengths, spectra.to_numpy())
    finite = values[np.isfinite(values)]
    if not finite.size:
        raise ValueError("All values are missing")
    ax = _axes(ax, (WIDTH, 3.8))
    low, high = np.percentile(finite, [1, 99])
    image = ax.pcolormesh(
        x, np.arange(1, len(spectra) + 1), np.ma.masked_invalid(values),
        cmap=SEQUENTIAL, vmin=low, vmax=high, shading="nearest", rasterized=True,
    )  # fmt: skip
    ax.invert_yaxis()
    ax.spines[["left", "bottom"]].set_visible(False)
    label = f"Spectrum, sorted by {_plain(sort_by)}" if sort_by else "Spectrum"
    _spectral_axes(ax, data, label, grid=False)
    _colorbar(ax, image, _value_label(data), extend="both")
    _title(ax, title, pad=22)
    return ax


@_styled
def plot_correlation(
    data: SpectraData,
    trait: str,
    *,
    title: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Pearson correlation between a numeric metadata column and each band.

    Marks the strongest band, and shades the range where a single correlation
    is not significant (p > 0.05, not corrected for testing many bands).
    """
    _require(data)
    values = pd.to_numeric(data._column(trait), errors="coerce")
    values = values.where(~values.isin([-9999, -999]))
    n = int(values.notna().sum())
    if n < 4:
        raise ValueError(f"{trait!r} has fewer than 4 numeric values")
    with np.errstate(divide="ignore", invalid="ignore"):
        r = data.spectra.corrwith(values)
    ax = _axes(ax, (WIDTH, 3.2))
    x, y = _with_gaps(data.wavelengths, r.to_numpy())
    limit = np.tanh(1.96 / np.sqrt(n - 3))  # Fisher transformation
    ax.axhspan(-limit, limit, color="#efefef", linewidth=0, zorder=0)
    ax.axhline(0, color=AXIS, linewidth=0.8)
    for part, color in ((y >= 0, COLORS[1]), (y <= 0, COLORS[0])):
        ax.fill_between(
            x, 0, y, where=part, interpolate=True, color=color, alpha=0.3, linewidth=0
        )
    ax.plot(x, y, color=INK, linewidth=1.2)
    if r.notna().any():
        _mark_peak(ax, data.wavelengths, r)
    _spectral_axes(ax, data, f"Pearson r with {_plain(trait)}", grid=False)
    ax.set_ylim(-1, 1)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    _note(ax, f"n = {n:,}; grey: p > 0.05")
    _title(ax, title, pad=22)
    return ax


def _mark_peak(ax: Axes, wavelengths: np.ndarray, r: pd.Series) -> None:
    peak = r.abs().idxmax()
    value = r[peak]
    ax.plot(peak, value, "o", color=INK, markersize=5, markeredgecolor="white")
    late = peak > (wavelengths[0] + wavelengths[-1]) / 2
    ax.annotate(
        f"r = {value:.2f} at {peak:g} nm".replace("-", "−"),
        (peak, value), xytext=(-7 if late else 7, -5 if value < 0 else 5),
        textcoords="offset points", ha="right" if late else "left",
        va="top" if value < 0 else "bottom", fontsize=8, color=INK,
    )  # fmt: skip


# -- Metadata ---------------------------------------------------------------


@_styled
def plot_metadata(
    data: SpectraData | pd.DataFrame,
    column: str,
    *,
    top: int = 15,
    bins: int | str = "auto",
    title: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Histogram of a numeric column, or counts of the most common categories.

    ``data`` may also be a DataFrame, such as the result of ``ecosis.search``;
    list-valued columns like ``theme`` are counted per entry.
    """
    if isinstance(data, pd.DataFrame):
        if column not in data:
            raise KeyError(f"No column {column!r}. Available: {list(data)}")
        values, what = data[column], "datasets" if "n_spectra" in data else "rows"
    else:
        values, what = data._column(column), "spectra"
    values = values.explode().dropna()
    if values.empty:
        raise ValueError(f"{column!r} has no values")

    numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(
        values
    )
    if numeric and values.nunique() > 12:
        values = values.astype(float)
        ax = _axes(ax, (WIDTH / 2, 2.6))
        ax.hist(values, bins=bins, color=COLORS[0], edgecolor="white", linewidth=0.6)
        median = values.median()
        ax.axvline(median, color=INK, linewidth=1, linestyle=(0, (4, 3)))
        ax.margins(y=0.14)  # room for the label above the bars
        ax.annotate(
            f"Median {median:.3g}", (median, 1), xycoords=("data", "axes fraction"),
            xytext=(4, 0), textcoords="offset points", va="top", fontsize=7, color=INK,
        )  # fmt: skip
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_xlabel(_plain(column))
        ax.set_ylabel(f"Number of {what}")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        _title(ax, title)
        return ax

    counts = values.value_counts()
    shown = counts.head(top)
    ax = _axes(ax, (WIDTH * 0.7, 0.7 + 0.21 * len(shown)))
    labels = [str(v) if len(str(v)) <= 45 else str(v)[:42] + "..." for v in shown.index]
    bars = ax.barh(range(len(shown)), shown.to_numpy(), height=0.68, color=COLORS[0])
    ax.bar_label(bars, fmt="{:,.0f}", padding=3, color=INK, fontsize=8)
    ax.set_yticks(range(len(shown)), labels)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    note = f" (top {top} of {len(counts):,})" if len(counts) > top else ""
    ax.set_xlabel(f"Number of {what} by {_plain(column)}{note}")
    _title(ax, title)
    return ax


@_styled
def plot_locations(
    data: SpectraData | Dataset | Iterable[Dataset],
    *,
    title: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Map where data were collected.

    For spectra, uses their ``Longitude`` and ``Latitude`` metadata. For
    datasets, uses the centre of each one's bounding box. The coastline (Natural
    Earth, 1:110 million) is only a guide: it is too coarse for small areas.
    """
    from .dataset import Dataset
    from .spectra import SpectraData

    note = ""
    if isinstance(data, SpectraData):
        names = {str(c).lower(): c for c in data.metadata}
        if "longitude" not in names or "latitude" not in names:
            raise ValueError("The spectra have no Longitude and Latitude metadata")
        points = pd.DataFrame(
            {
                "x": pd.to_numeric(data.metadata[names["longitude"]], errors="coerce"),
                "y": pd.to_numeric(data.metadata[names["latitude"]], errors="coerce"),
            }
        )
    else:
        datasets = [data] if isinstance(data, Dataset) else list(data)
        boxes = [d.bbox for d in datasets if d.bbox]
        points = pd.DataFrame(
            [((w + e) / 2, (s + n) / 2) for w, s, e, n in boxes], columns=["x", "y"]
        )
        if len(boxes) < len(datasets):
            note = f"{len(boxes)} of {len(datasets)} datasets have a location"
    points = points[points["x"].between(-180, 180) & points["y"].between(-90, 90)]
    if points.empty:
        raise ValueError("No usable coordinates")

    ax = _axes(ax, (WIDTH, 3.9))
    x0, x1, y0, y1 = _map_window(points)
    ax.set_facecolor("#e6eff7")
    ax.add_collection(
        PolyCollection(_land(), facecolor="#f6f3ea", edgecolor="#9aa5ad", linewidth=0.4)
    )
    ax.scatter(
        points["x"], points["y"], s=26, color=COLORS[1], alpha=0.85,
        edgecolor="white", linewidth=0.6, zorder=3,
    )  # fmt: skip
    ax.set(xlim=(x0, x1), ylim=(y0, y1))
    # Keeps shapes true at the middle latitude.
    ax.set_aspect(1 / np.cos(np.radians(np.clip((y0 + y1) / 2, -75, 75))))
    ax.spines[:].set(visible=True, color=AXIS, linewidth=0.8)
    ax.locator_params(nbins=6)
    ax.ticklabel_format(useOffset=False)
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    if note:
        _note(ax, note)
    _title(ax, title)
    return ax


@functools.lru_cache(maxsize=1)
def _land() -> list:
    text = resources.files("ecosis").joinpath("data/land.json").read_text("utf-8")
    return json.loads(text)


def _map_window(points: pd.DataFrame) -> tuple[float, float, float, float]:
    """Area around the points: at least a degree across, and wider than tall."""
    x0, x1 = points["x"].min(), points["x"].max()
    y0, y1 = points["y"].min(), points["y"].max()
    if x1 - x0 > 250:
        return -180, 180, -60 if y0 > -58 else -90, 85
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    height = max(1.0, (y1 - y0) * 1.3)
    width = max((x1 - x0) * 1.15, height * 1.8)
    height = max(height, width / 2.4)
    return (
        x - width / 2,
        x + width / 2,
        max(-90, y - height / 2),
        min(90, y + height / 2),
    )
