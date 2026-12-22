"""Fetch, analyse and visualise spectra from the EcoSIS spectral library.

>>> import ecosis
>>> hits = ecosis.search("leaf nitrogen", theme="forest")
>>> spectra = ecosis.get_spectra(hits.index[0])
>>> spectra.plot()
"""

from . import paracuda, plotting
from .client import (
    EcosisClient,
    facets,
    get_dataset,
    get_spectra,
    search,
    suggest,
)
from .dataset import Dataset
from .exceptions import DatasetNotFoundError, EcosisError
from .gui import ecosis_data_search
from .spectra import SpectraData

__version__ = "0.1.0"

__all__ = [
    "Dataset",
    "DatasetNotFoundError",
    "EcosisClient",
    "EcosisError",
    "SpectraData",
    "ecosis_data_search",
    "facets",
    "get_dataset",
    "get_spectra",
    "paracuda",
    "plotting",
    "search",
    "suggest",
]
