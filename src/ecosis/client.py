"""Client for the public EcoSIS HTTP API."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .dataset import Dataset
from .exceptions import DatasetNotFoundError, EcosisError
from .spectra import SpectraData

# The bare domain redirects to the home page and drops the path, so "www" matters.
BASE_URL = "https://www.ecosis.org"
PAGE_SIZE = 200


def default_cache_dir() -> Path:
    """``$ECOSIS_CACHE_DIR`` if set, otherwise ``~/.cache/ecosis``."""
    configured = os.environ.get("ECOSIS_CACHE_DIR")
    return Path(configured) if configured else Path.home() / ".cache" / "ecosis"


def _dataset_key(dataset: str | Dataset) -> str:
    """Accept a Dataset, an id, a name, or an ecosis.org dataset URL."""
    if isinstance(dataset, Dataset):
        return dataset.id
    key = dataset.strip()
    if key.startswith(("http://", "https://")):
        parts = [p for p in urlparse(key).path.split("/") if p]
        if "package" not in parts[:-1]:
            raise ValueError(f"Not an EcoSIS dataset URL: {dataset!r}")
        key = unquote(parts[parts.index("package") + 1])
    if not key:
        raise ValueError("Dataset id must not be empty")
    return key


def _filter_list(filters: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """{"Theme": ["a", "b"]} -> [{"Theme": "a"}, {"Theme": "b"}] (all must match)."""
    result = []
    for key, value in (filters or {}).items():
        values = value if isinstance(value, (list, tuple, set)) else [value]
        result.extend({key: v} for v in values)
    return result


def _spectra_filters(filters: Mapping[str, Any] | None) -> list[dict[str, str]]:
    """Per-spectrum metadata is stored as text, so ``1`` has to be sent as "1"."""
    return [{k: str(v) for k, v in f.items()} for f in _filter_list(filters)]


class EcosisClient:
    """Access to EcoSIS. The module-level functions use a shared default client.

    Parameters
    ----------
    cache_dir
        Where downloaded datasets are kept. Defaults to ``$ECOSIS_CACHE_DIR``
        or ``~/.cache/ecosis``. Pass ``False`` to disable caching.
    timeout
        Seconds to wait for the server to connect or send more data.
    """

    def __init__(
        self,
        cache_dir: str | Path | bool | None = None,
        timeout: float = 120,
        base_url: str = BASE_URL,
    ) -> None:
        if cache_dir is False:
            self.cache_dir = None
        elif cache_dir is None or cache_dir is True:
            self.cache_dir = default_cache_dir()
        else:
            self.cache_dir = Path(cache_dir).expanduser()
        self.timeout = timeout
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        # 500 is deliberately absent: EcoSIS uses it for "unknown dataset".
        retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 502, 503, 504))
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    # -- HTTP ---------------------------------------------------------------

    def _get(self, path: str, params: dict | None = None, stream: bool = False):
        url = f"{self.base_url}/api/{path}"
        try:
            response = self.session.get(
                url, params=params, timeout=self.timeout, stream=stream
            )
        except requests.RequestException as exc:
            raise EcosisError(f"Could not reach EcoSIS: {exc}") from exc
        if not response.ok:
            try:
                message = response.json().get("message", "")
            except (ValueError, AttributeError):
                message = ""
            response.close()
            if "unknown package" in message.lower():
                raise DatasetNotFoundError(message)
            raise EcosisError(f"HTTP {response.status_code} from {url}: {message}")
        return response

    def _json(self, path: str, params: dict | None = None) -> Any:
        try:
            return self._get(path, params).json()
        except ValueError as exc:
            raise EcosisError(f"EcoSIS returned invalid JSON for {path}") from exc

    def _pages(self, path: str, text: str, filters: list, limit: int | None):
        """Yield items across pages, stopping at ``limit`` or the end."""
        start = 0
        while limit is None or start < limit:
            stop = start + PAGE_SIZE if limit is None else min(start + PAGE_SIZE, limit)
            page = self._json(
                path,
                {
                    "text": text,
                    "filters": json.dumps(filters),
                    "start": start,
                    "stop": stop,
                },
            )
            yield from page["items"]
            start = stop
            if not page["items"] or start >= page["total"]:
                return

    # -- Discovery ----------------------------------------------------------

    def search(
        self,
        text: str = "",
        *,
        theme: str | list[str] | None = None,
        organization: str | None = None,
        genus: str | list[str] | None = None,
        species: str | list[str] | None = None,
        common_name: str | list[str] | None = None,
        filters: Mapping[str, Any] | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Find datasets. With no arguments, lists the whole catalogue.

        All conditions must hold, including every value of a list. See
        :meth:`facets` for the values each filter accepts. ``filters`` takes
        any other dataset attribute, e.g. ``{"Target Type": "leaf"}``.

        Returns a DataFrame indexed by dataset id.
        """
        combined = dict(filters or {})
        named = {
            "Theme": theme,
            "ecosis.organization": organization,
            "Latin Genus": genus,
            "Latin Species": species,
            "Common Name": common_name,
        }
        for key, value in named.items():
            if value is not None:
                # Taxon and theme values are stored in lower case.
                if key != "ecosis.organization":
                    value = (
                        value.lower()
                        if isinstance(value, str)
                        else [v.lower() for v in value]
                    )
                combined[key] = value

        rows = [
            {
                "id": item["_id"],
                "title": item["ecosis"].get("package_title"),
                "n_spectra": item["ecosis"].get("spectra_count"),
                "organization": item["ecosis"].get("organization"),
                "theme": item.get("Theme") or [],
                "keywords": item.get("Keywords") or [],
                "name": item["ecosis"].get("package_name"),
                "description": item["ecosis"].get("description"),
            }
            for item in self._pages(
                "package/search", text, _filter_list(combined), limit
            )
        ]
        columns = [
            "id", "title", "n_spectra", "organization",
            "theme", "keywords", "name", "description",
        ]  # fmt: skip
        return pd.DataFrame(rows, columns=columns).set_index("id")

    def facets(
        self, text: str = "", *, filters: Mapping[str, Any] | None = None
    ) -> dict[str, pd.Series]:
        """Available filter values and how many matching datasets have each.

        ``filters`` narrows the datasets first, using the names of the returned
        dict: ``facets(filters={"Theme": "forest"})["Latin Genus"]``.
        """
        page = self._json(
            "package/search",
            {
                "text": text,
                "filters": json.dumps(_filter_list(filters)),
                "start": 0,
                "stop": 1,
            },
        )
        return {
            name: pd.Series(
                {v["filter"]: v["count"] for v in values}, name="count", dtype="int64"
            )
            for name, values in page["filters"].items()
        }

    def suggest(self, text: str) -> pd.DataFrame:
        """Autocomplete: filter names and values that start with ``text``."""
        found = self._json(f"suggest/{quote(text, safe='')}")
        return pd.DataFrame(found, columns=["key", "value", "count"])

    # -- Data ---------------------------------------------------------------

    def get_dataset(self, dataset: str | Dataset) -> Dataset:
        """Fetch a dataset's metadata by id, name or ecosis.org URL."""
        key = _dataset_key(dataset)
        return Dataset.from_api(self._json(f"package/{quote(key, safe='')}"))

    def get_spectra(
        self,
        dataset: str | Dataset,
        *,
        limit: int | None = None,
        filters: Mapping[str, Any] | None = None,
        refresh: bool = False,
    ) -> SpectraData:
        """Fetch a dataset's spectra and per-spectrum metadata.

        By default the whole dataset is downloaded and cached; the cache is
        renewed when the dataset changes on EcoSIS. With ``limit`` or
        ``filters`` only the matching spectra are requested (and not cached),
        which is the quick way to look into very large datasets.

        Parameters
        ----------
        dataset
            Id, name, ecosis.org URL, or :class:`Dataset`.
        limit
            Return at most this many spectra.
        filters
            Exact, case-sensitive matches on per-spectrum metadata, e.g.
            ``{"Latin Genus": "Populus"}``.
        refresh
            Download again even if a cached copy exists.
        """
        if limit is not None and limit < 1:
            raise ValueError("limit must be at least 1")
        info = dataset if isinstance(dataset, Dataset) else self.get_dataset(dataset)

        if limit is not None or filters:
            items = self._pages(
                f"spectra/search/{info.id}", "", _spectra_filters(filters), limit
            )
            return SpectraData.from_records(items, dataset=info)

        if self.cache_dir is None:
            with tempfile.TemporaryDirectory() as folder:
                path = self.download(info, Path(folder) / "export.csv")
                return SpectraData.from_csv(path, dataset=info)

        path = self._cache_path(info)
        if refresh or not path.exists():
            self.download(info, path)
            for old in path.parent.glob(f"{info.id}_*.csv"):
                if old != path:
                    old.unlink(missing_ok=True)
        return SpectraData.from_csv(path, dataset=info)

    def _spectra_page(self, info: Dataset, filters: Mapping, size: int) -> dict:
        """First ``size`` matching spectra as raw records, and the total count."""
        return self._json(
            f"spectra/search/{info.id}",
            {
                "text": "",
                "filters": json.dumps(_spectra_filters(filters)),
                "start": 0,
                "stop": size,
            },
        )

    def download(self, dataset: str | Dataset, path: str | Path) -> Path:
        """Save a dataset's original CSV export (metadata and spectra)."""
        info = dataset if isinstance(dataset, Dataset) else self.get_dataset(dataset)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write beside the target, so an interrupted download never looks complete.
        handle, partial = tempfile.mkstemp(dir=path.parent, suffix=".part")
        try:
            with (
                os.fdopen(handle, "wb") as file,
                self._get(
                    f"package/{info.id}/export", {"metadata": "true"}, stream=True
                ) as response,
            ):
                for chunk in response.iter_content(1 << 20):
                    file.write(chunk)
            os.replace(partial, path)
        except requests.RequestException as exc:
            raise EcosisError(f"Download interrupted: {exc}") from exc
        finally:
            Path(partial).unlink(missing_ok=True)
        return path

    def _cache_path(self, info: Dataset) -> Path:
        version = re.sub(r"\D", "", info.modified) or "0"
        return self.cache_dir / f"{info.id}_{version}.csv"


@lru_cache(maxsize=1)
def _default_client() -> EcosisClient:
    return EcosisClient()


def search(text: str = "", **kwargs) -> pd.DataFrame:
    """Find datasets; see :meth:`EcosisClient.search`."""
    return _default_client().search(text, **kwargs)


def facets(text: str = "", **kwargs) -> dict[str, pd.Series]:
    """List filter values; see :meth:`EcosisClient.facets`."""
    return _default_client().facets(text, **kwargs)


def suggest(text: str) -> pd.DataFrame:
    """Autocomplete; see :meth:`EcosisClient.suggest`."""
    return _default_client().suggest(text)


def get_dataset(dataset: str | Dataset) -> Dataset:
    """Fetch dataset metadata; see :meth:`EcosisClient.get_dataset`."""
    return _default_client().get_dataset(dataset)


def get_spectra(dataset: str | Dataset, **kwargs) -> SpectraData:
    """Fetch spectra; see :meth:`EcosisClient.get_spectra`."""
    return _default_client().get_spectra(dataset, **kwargs)
