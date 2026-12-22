"""Container for spectra and their per-spectrum metadata."""

from __future__ import annotations

import csv
import re
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .dataset import Dataset

NODATA = (-9999.0, -999.0)

# "350", "350.5", "1651 nm", "660 (nm) wavelength", "0.45 um", but not "18-1".
_BAND = re.compile(
    r"\s*(\d+(?:\.\d+)?)\s*\(?\s*"
    r"(?:nm|nanomet(?:er|re)s?|[uµμ]m|micromet(?:er|re)s?)?"
    r"\s*\)?\s*(?:wavelength)?\s*",
    re.IGNORECASE,
)


def _parse_bands(columns: Iterable[str]) -> dict[int, float]:
    """Map the position of each spectral column to its wavelength in nm."""
    bands = {}
    for position, column in enumerate(columns):
        match = _BAND.fullmatch(str(column))
        if match:
            bands[position] = float(match.group(1))
    if not bands:
        return bands
    values = np.array(list(bands.values()))
    if values.max() <= 50:  # micrometres
        return {p: round(w * 1000, 6) for p, w in bands.items()}
    if np.median(values) >= 300:
        # Stray numeric metadata headers sit far below any real wavelength.
        return {p: w for p, w in bands.items() if w >= 100}
    warnings.warn(
        "Spectral columns look like band numbers, not wavelengths; "
        "they are kept as they are.",
        stacklevel=4,
    )
    return bands


class SpectraData:
    """Spectra (one per row) with matching metadata.

    Attributes
    ----------
    spectra : DataFrame
        One row per spectrum, one column per wavelength (nm, ascending).
    metadata : DataFrame
        One row per spectrum, same index as ``spectra``.
    dataset : Dataset or None
        The dataset the spectra came from.

    Methods that change the data return a new object.
    """

    def __init__(
        self,
        spectra: pd.DataFrame,
        metadata: pd.DataFrame | None = None,
        dataset: Dataset | None = None,
    ) -> None:
        if metadata is None:
            metadata = pd.DataFrame(index=spectra.index)
        if not spectra.index.equals(metadata.index):
            raise ValueError("spectra and metadata must have the same index")
        spectra = spectra.copy(deep=False)
        spectra.columns = pd.Index(spectra.columns.astype(float), name="wavelength")
        if not spectra.columns.is_unique:
            raise ValueError("wavelengths must be unique")
        self.spectra = spectra.sort_index(axis=1)
        self.metadata = metadata
        self.dataset = dataset

    # -- Construction -------------------------------------------------------

    @classmethod
    def from_table(
        cls,
        table: pd.DataFrame,
        dataset: Dataset | None = None,
        nodata: Sequence[float] = NODATA,
    ) -> SpectraData:
        """Split a table whose wavelength columns are named by wavelength.

        Values that are not numeric or equal ``nodata`` become NaN. If a
        wavelength occurs twice, the first column is used.
        """
        bands = _parse_bands(table.columns)
        if not bands and len(table):
            warnings.warn("No wavelength columns found.", stacklevel=3)
        first: dict[float, int] = {}
        for position, wavelength in bands.items():
            first.setdefault(wavelength, position)

        block = table.iloc[:, list(first.values())]
        text = [
            i
            for i, t in enumerate(block.dtypes)
            if not pd.api.types.is_numeric_dtype(t)
        ]
        if text:
            block = block.apply(pd.to_numeric, errors="coerce")
        values = block.to_numpy(dtype=float, copy=True)
        values[np.isin(values, nodata)] = np.nan
        spectra = pd.DataFrame(values, index=table.index, columns=list(first))

        others = [i for i in range(table.shape[1]) if i not in bands]
        metadata = table.iloc[:, others].copy()
        metadata.columns = [str(c).replace("\ufeff", "").strip() for c in metadata]
        return cls(spectra, metadata, dataset)

    @classmethod
    def from_csv(cls, path: str | Path, dataset: Dataset | None = None) -> SpectraData:
        """Read an EcoSIS CSV export."""
        # Header read separately: pandas would rename a repeated "350" to "350.1".
        with open(path, encoding="utf-8-sig", newline="") as file:
            header = next(csv.reader(file), [])
        if not header:
            return cls(pd.DataFrame(), dataset=dataset)
        table = pd.read_csv(
            path, encoding="utf-8-sig", header=None, skiprows=1, low_memory=False
        ) if _has_rows(path) else pd.DataFrame(columns=range(len(header)))  # fmt: skip
        if table.shape[1] != len(header):
            raise ValueError(
                f"{path}: header has {len(header)} columns, data {table.shape[1]}"
            )
        table.columns = header
        return cls.from_table(table, dataset)

    @classmethod
    def from_records(
        cls, records: Iterable[dict[str, Any]], dataset: Dataset | None = None
    ) -> SpectraData:
        """Build from items of the EcoSIS spectra search API."""
        points, metadata = [], []
        for record in records:
            points.append(record.get("datapoints") or {})
            metadata.append(
                {
                    k: v
                    for k, v in record.items()
                    if k not in ("_id", "ecosis", "datapoints")
                }
            )
        spectra = cls.from_table(pd.DataFrame(points), dataset)
        meta = pd.DataFrame(metadata, index=spectra.spectra.index)
        for column in meta:  # the API sends every value as text
            try:
                meta[column] = pd.to_numeric(meta[column])
            except (ValueError, TypeError):
                pass
        meta.columns = [str(c).replace("\ufeff", "").strip() for c in meta]
        extra = spectra.metadata[[c for c in spectra.metadata if c not in meta]]
        return cls(spectra.spectra, pd.concat([meta, extra], axis=1), dataset)

    # -- Basics -------------------------------------------------------------

    @property
    def wavelengths(self) -> np.ndarray:
        return self.spectra.columns.to_numpy()

    def __len__(self) -> int:
        return len(self.spectra)

    def __repr__(self) -> str:
        title = f" from {self.dataset.title!r}" if self.dataset else ""
        w = self.wavelengths
        span = f", {w[0]:g}-{w[-1]:g} nm" if len(w) else ""
        return (
            f"<SpectraData: {len(self)} spectra x {len(w)} bands{span}, "
            f"{self.metadata.shape[1]} metadata columns{title}>"
        )

    def _new(self, spectra=None, metadata=None) -> SpectraData:
        return SpectraData(
            self.spectra if spectra is None else spectra,
            self.metadata if metadata is None else metadata,
            self.dataset,
        )

    # -- Selection ----------------------------------------------------------

    def select(
        self,
        where: Any = None,
        wavelengths: tuple[float | None, float | None] | None = None,
    ) -> SpectraData:
        """Select spectra and/or a wavelength range (inclusive, nm).

        ``where`` is a ``{column: value or list of values}`` dict, or a boolean
        mask such as ``data.metadata["LMA"] > 50``.
        """
        spectra, metadata = self.spectra, self.metadata
        if where is not None:
            if isinstance(where, dict):
                mask = pd.Series(True, index=metadata.index)
                for column, value in where.items():
                    self._column(column)
                    values = value if isinstance(value, (list, tuple, set)) else [value]
                    mask &= metadata[column].isin(list(values))
            else:
                mask = where
            spectra, metadata = spectra.loc[mask], metadata.loc[mask]
        if wavelengths is not None:
            low, high = wavelengths
            w = self.wavelengths
            keep = np.ones(len(w), dtype=bool)
            if low is not None:
                keep &= w >= low
            if high is not None:
                keep &= w <= high
            spectra = spectra.loc[:, keep]
        return self._new(spectra, metadata)

    def sample(self, n: int, seed: int | None = 0) -> SpectraData:
        """Random subset of at most ``n`` spectra."""
        rows = np.random.default_rng(seed).permutation(len(self))[:n]
        rows.sort()
        return self._new(self.spectra.iloc[rows], self.metadata.iloc[rows])

    def _column(self, name: str) -> pd.Series:
        if name not in self.metadata:
            raise KeyError(
                f"No metadata column {name!r}. Available: {list(self.metadata)}"
            )
        return self.metadata[name]

    # -- Processing ---------------------------------------------------------

    @property
    def scale(self) -> float:
        """Estimated full scale of the values: 1, 100 (percent) or 10000.

        EcoSIS datasets mix these, and their declared units are often wrong,
        so the estimate looks at the values: the median spectrum's peak.
        """
        values = self.spectra.to_numpy()
        if not np.isfinite(values).any():
            return 1.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows
            peak = np.nanmedian(np.nanpercentile(values, 95, axis=1))
        return 1.0 if peak <= 2 else 100.0 if peak <= 150 else 10000.0

    def to_fraction(self, scale: float | None = None) -> SpectraData:
        """Convert reflectance or transmittance to 0-1.

        Divides by ``scale``, or by the estimated :attr:`scale` when omitted.
        """
        return self._new(self.spectra / (scale or self.scale))

    def resample(self, wavelengths: float | Sequence[float]) -> SpectraData:
        """Linearly interpolate to new wavelengths (nm).

        Give either a list of wavelengths or a step, e.g. ``10`` for every
        10 nm. Values outside a spectrum's measured range are NaN; missing
        bands inside it are interpolated.
        """
        old = self.wavelengths
        if np.isscalar(wavelengths):
            if wavelengths <= 0:
                raise ValueError("step must be positive")
            first = np.ceil(old[0] / wavelengths) * wavelengths
            new = np.arange(first, old[-1] + wavelengths * 1e-6, wavelengths)
        else:
            new = np.unique(np.asarray(wavelengths, dtype=float))
        source = self.spectra.to_numpy()
        result = np.full((len(source), len(new)), np.nan)
        for i, row in enumerate(source):
            ok = np.isfinite(row)
            if ok.any():
                result[i] = np.interp(new, old[ok], row[ok], left=np.nan, right=np.nan)
        return self._new(pd.DataFrame(result, index=self.spectra.index, columns=new))

    def normalize(self, method: str = "vector") -> SpectraData:
        """Normalise each spectrum: ``"vector"``, ``"minmax"`` or ``"snv"``."""
        s = self.spectra
        if method == "vector":
            out = s.div(np.sqrt((s**2).sum(axis=1)), axis=0)
        elif method == "minmax":
            low = s.min(axis=1)
            out = s.sub(low, axis=0).div(s.max(axis=1) - low, axis=0)
        elif method == "snv":
            out = s.sub(s.mean(axis=1), axis=0).div(s.std(axis=1), axis=0)
        else:
            raise ValueError("method must be 'vector', 'minmax' or 'snv'")
        return self._new(out)

    def band(self, wavelength: float, tolerance: float = 10) -> pd.Series:
        """Values of the band nearest to ``wavelength``."""
        w = self.wavelengths
        if len(w):
            nearest = int(np.abs(w - wavelength).argmin())
            if abs(w[nearest] - wavelength) <= tolerance:
                return self.spectra.iloc[:, nearest]
        raise ValueError(f"No band within {tolerance} nm of {wavelength} nm")

    def normalized_difference(self, a: float, b: float) -> pd.Series:
        """``(Ra - Rb) / (Ra + Rb)`` for the bands nearest to ``a`` and ``b`` nm."""
        x, y = self.band(a), self.band(b)
        return ((x - y) / (x + y)).rename(f"ND({a:g}, {b:g})")

    def ndvi(self) -> pd.Series:
        """Narrow-band NDVI from 800 and 670 nm."""
        return self.normalized_difference(800, 670).rename("NDVI")

    def group_stats(self, by: str, stat: str = "mean") -> pd.DataFrame:
        """Per-group statistic of the spectra, e.g. the mean per species."""
        return self.spectra.groupby(self._column(by)).agg(stat)

    # -- Export -------------------------------------------------------------

    def to_dataframe(self) -> pd.DataFrame:
        """Metadata and spectra side by side."""
        return pd.concat([self.metadata, self.spectra], axis=1)

    def to_long(self) -> pd.DataFrame:
        """Tidy table with columns ``spectrum``, ``wavelength`` and ``value``."""
        return (
            self.spectra.rename_axis(index="spectrum")
            .reset_index()
            .melt(id_vars="spectrum", var_name="wavelength", value_name="value")
            .astype({"wavelength": float})
        )

    def to_csv(self, path: str | Path) -> None:
        self.to_dataframe().to_csv(path, index=False)

    def to_xarray(self):
        """DataArray with dims (spectrum, wavelength). Needs ``xarray``."""
        import xarray as xr

        coords = {"spectrum": self.spectra.index, "wavelength": self.wavelengths}
        for name, column in self.metadata.items():
            if name not in coords:
                coords[name] = ("spectrum", column.to_numpy())
        return xr.DataArray(
            self.spectra.to_numpy(), dims=("spectrum", "wavelength"), coords=coords
        )

    def list_properties(self) -> pd.DataFrame:
        """Numeric metadata that could be modelled, with basic statistics."""
        from .paracuda import list_properties

        return list_properties(self)

    def to_paracuda(self, path: str | Path | None = None, **kwargs) -> pd.DataFrame:
        """Table for PARACUDA-NG; see :func:`ecosis.paracuda.to_paracuda`.

        >>> data.to_paracuda("leaf.xlsx", properties=["Nmass_percent"], step=10)
        """
        from .paracuda import to_paracuda

        return to_paracuda(self, path, **kwargs)

    # -- Plots (see ecosis.plotting for all options) ------------------------

    def plot(self, **kwargs):
        """Individual spectra; see :func:`ecosis.plotting.plot_spectra`."""
        from .plotting import plot_spectra

        return plot_spectra(self, **kwargs)

    def plot_mean(self, **kwargs):
        """Mean and spread; see :func:`ecosis.plotting.plot_mean`."""
        from .plotting import plot_mean

        return plot_mean(self, **kwargs)

    def plot_heatmap(self, **kwargs):
        """All spectra as an image; see :func:`ecosis.plotting.plot_heatmap`."""
        from .plotting import plot_heatmap

        return plot_heatmap(self, **kwargs)

    def plot_correlation(self, trait: str, **kwargs):
        """Correlation with a trait; see :func:`ecosis.plotting.plot_correlation`."""
        from .plotting import plot_correlation

        return plot_correlation(self, trait, **kwargs)

    def plot_metadata(self, column: str, **kwargs):
        """Distribution of a column; see :func:`ecosis.plotting.plot_metadata`."""
        from .plotting import plot_metadata

        return plot_metadata(self, column, **kwargs)


def _has_rows(path: str | Path) -> bool:
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file)
        next(rows, None)
        return next(rows, None) is not None
