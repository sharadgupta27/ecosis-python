"""Exceptions raised by the package."""


class EcosisError(Exception):
    """EcoSIS could not be reached or returned something unexpected."""


class DatasetNotFoundError(EcosisError):
    """The requested dataset does not exist."""
