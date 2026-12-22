"""Prepare spectra for modelling in PARACUDA-NG.

PARACUDA-NG loads a table laid out as ``Names | Prop1 ... PropN | WL1 ... WLM``:
one row per sample, properties to predict, then reflectance (0-1) in columns
named by wavelength in nm.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .spectra import NODATA

if TYPE_CHECKING:
    from .spectra import SpectraData

# Spectral range PARACUDA-NG accepts; it ignores columns outside it.
RANGE = (350.0, 14500.0)


def _numbers(column: pd.Series) -> pd.Series:
    """A metadata column as numbers, with text and no-data codes as NaN."""
    values = pd.to_numeric(column, errors="coerce").astype(float)
    return values.where(~values.isin(NODATA) & np.isfinite(values))


def list_properties(data: SpectraData) -> pd.DataFrame:
    """Metadata columns that could be modelled, with basic statistics.

    These are the numeric columns with at least two different values. Not all
    are meaningful targets: plot numbers and coordinates are numeric too.
    """
    rows = {}
    for name in dict.fromkeys(data.metadata.columns):
        column = data.metadata[name]
        if isinstance(column, pd.DataFrame) or pd.api.types.is_bool_dtype(column):
            continue
        values = _numbers(column)
        # A column that is mostly text is a label, whatever its stray numbers.
        if (
            values.nunique() < 2
            or pd.to_numeric(column, errors="coerce").count() < column.count() / 2
        ):
            continue
        rows[name] = {
            "n": int(values.notna().sum()),
            "min": values.min(),
            "mean": values.mean(),
            "max": values.max(),
        }
    table = pd.DataFrame.from_dict(
        rows, orient="index", columns=["n", "min", "mean", "max"]
    )
    table.index.name = "property"
    return table.sort_values("n", ascending=False, kind="stable")


def _sample_names(data: SpectraData, column: str | None, keep: np.ndarray) -> list[str]:
    """A unique name for each kept row. Generated ones count the loaded rows."""
    rows = np.flatnonzero(keep)
    if column is None:
        width = max(3, len(str(len(data))))
        return [f"S{i + 1:0{width}d}" for i in rows]
    names = data._column(column)
    used: set[str] = set()
    result = []
    for i in rows:
        value = names.iloc[i]
        base = "" if pd.isna(value) else str(value).strip()
        base = base or f"S{i + 1}"
        name, copy = base, 2
        while name in used:  # replicates share a name; PARACUDA rows need their own
            name, copy = f"{base}_{copy}", copy + 1
        used.add(name)
        result.append(name)
    return result


def _property_header(name: str) -> str:
    """PARACUDA-NG takes any all-digit header for a wavelength."""
    text = str(name).strip()
    digits = text.replace(".", "").replace("-", "").isdigit()
    return f"P_{text}" if digits or text == "Names" else text


def _wavelength_header(wavelength: float) -> str:
    return f"{wavelength:.4f}".rstrip("0").rstrip(".")


def to_paracuda(
    data: SpectraData,
    path: str | Path | None = None,
    *,
    properties: str | Sequence[str] | None = None,
    names: str | None = None,
    wavelengths: tuple[float | None, float | None] | None = None,
    step: float | None = None,
    scale: float | None = None,
    drop_missing: bool = True,
) -> pd.DataFrame:
    """Arrange the data for PARACUDA-NG, and save it if ``path`` is given.

    Parameters
    ----------
    path
        ``.xlsx`` or ``.csv`` file to write. The Excel file gets a second sheet
        with the dataset's citation. CSV is much faster for large data.
    properties
        Metadata columns to model. By default all from :func:`list_properties`.
    names
        Metadata column with sample names. Repeated names get a number added.
        By default samples are named S001, S002, ...
    wavelengths
        ``(low, high)`` range to keep, in nm.
    step
        Resample to this wavelength step in nm.
    scale
        Full scale of the spectra: 1, 100 for percent, or 10000. Estimated from
        the values if omitted. The output is always 0-1.
    drop_missing
        Leave out samples that have none of the properties.
    """
    if properties is None:
        properties = list(list_properties(data).index)
    elif isinstance(properties, str):
        properties = [properties]
    if not properties:
        raise ValueError("Choose at least one property to model")

    prepared = data.to_fraction(scale)
    if step:
        prepared = prepared.resample(step)
    low, high = wavelengths or (None, None)
    low = RANGE[0] if low is None else max(low, RANGE[0])
    high = RANGE[1] if high is None else min(high, RANGE[1])
    spectra = prepared.select(wavelengths=(low, high)).spectra

    columns = {}
    for name in properties:
        header, values = _property_header(name), _numbers(data._column(name))
        if values.notna().sum() == 0:
            raise ValueError(f"{name!r} has no numeric values")
        columns[header] = values.to_numpy()
    table = pd.DataFrame(columns, index=data.spectra.index)

    keep = spectra.notna().any(axis=1)
    if drop_missing:
        keep &= table.notna().any(axis=1)
    spectra = spectra.loc[keep].dropna(axis=1, how="all")
    if spectra.empty:
        raise ValueError(
            f"No spectra left between {low:g} and {high:g} nm that have a value "
            "for the chosen properties"
        )
    spectra.columns = [_wavelength_header(w) for w in spectra.columns]
    labels = pd.Series(
        _sample_names(data, names, keep.to_numpy()), index=spectra.index, name="Names"
    )
    table = pd.concat([labels, table.loc[keep], spectra], axis=1).reset_index(drop=True)
    if path is not None:
        _write(table, Path(path), data)
    return table


def _write(table: pd.DataFrame, path: Path, data: SpectraData) -> None:
    kind = path.suffix.lower()
    if kind == ".csv":
        table.to_csv(path, index=False)
        return
    if kind != ".xlsx":
        raise ValueError("The file name must end in .xlsx or .csv")
    try:
        import openpyxl  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Writing .xlsx needs openpyxl (pip install openpyxl). "
            "Or save as .csv, which PARACUDA-NG also loads."
        ) from exc
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="Data", index=False)
        if data.dataset is not None:
            info = data.dataset
            source = {
                "Dataset": info.title,
                "Citation": info.citation,
                "DOI": info.doi or "",
                "License": info.license,
                "Link": info.url,
            }
            pd.DataFrame(source.items(), columns=["Source", ""]).to_excel(
                writer, sheet_name="Source", index=False
            )
