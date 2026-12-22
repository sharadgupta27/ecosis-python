"""Dataset-level metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Dataset:
    """Description of one EcoSIS dataset (not its spectra).

    ``raw`` holds the complete API response; index the object to read any
    dataset-level attribute from it, e.g. ``dataset["Instrument Model"]``.
    """

    id: str
    name: str
    title: str
    raw: dict[str, Any] = field(repr=False)

    @classmethod
    def from_api(cls, raw: dict[str, Any]) -> Dataset:
        info = raw["ecosis"]
        return cls(raw["_id"], info["package_name"], info["package_title"], raw)

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def _joined(self, key: str) -> str:
        return "; ".join(str(v) for v in self.raw.get(key) or [])

    @property
    def description(self) -> str:
        return self.raw["ecosis"].get("description") or ""

    @property
    def organization(self) -> str:
        return self.raw["ecosis"].get("organization") or ""

    @property
    def n_spectra(self) -> int:
        return int(self.raw["ecosis"].get("spectra_count") or 0)

    @property
    def doi(self) -> str | None:
        return self.raw["ecosis"].get("doi") or None

    @property
    def license(self) -> str:
        return self.raw["ecosis"].get("license") or ""

    @property
    def modified(self) -> str:
        return self.raw["ecosis"].get("modified") or ""

    @property
    def url(self) -> str:
        return f"https://www.ecosis.org/package/{self.name}"

    @property
    def citation(self) -> str:
        """The authors' citation, or one assembled from the metadata."""
        given = self._joined("Citation")
        if given:
            return given
        year = (self._joined("Year") or self.modified)[:4]
        link = f"https://doi.org/{self.doi}" if self.doi else self.url
        author = self._joined("Author") or self.organization
        return f"{author} ({year}). {self.title}. EcoSIS. {link}"

    @property
    def quantity(self) -> str:
        """What was measured, e.g. ``"reflectance"``."""
        values = list(dict.fromkeys(self.raw.get("Measurement Quantity") or []))
        return "/".join(values)

    @property
    def bbox(self) -> tuple[float, float, float, float] | None:
        """(west, south, east, north) in degrees, or None if not georeferenced."""
        geojson = self.raw["ecosis"].get("geojson") or {}
        points: list[tuple[float, float]] = []

        def collect(coords: Any) -> None:
            if coords and isinstance(coords[0], (int, float)):
                points.append((coords[0], coords[1]))
            else:
                for item in coords or []:
                    collect(item)

        for geometry in geojson.get("geometries", [geojson]):
            collect(geometry.get("coordinates"))
        if not points:
            return None
        lon, lat = zip(*points)
        return min(lon), min(lat), max(lon), max(lat)
