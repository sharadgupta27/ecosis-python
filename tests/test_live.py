"""Checks against the live EcoSIS API: ``pytest -m network``."""

import numpy as np
import pytest

import ecosis

pytestmark = pytest.mark.network
BIOTRON = "2008-university-of-wisconsin-biotron-fresh-leaf-spectra-and-gas-exchange-leaf-traits"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    return ecosis.EcosisClient(cache_dir=tmp_path_factory.mktemp("cache"))


def test_discovery(client):
    everything = client.search()
    forest = client.search(theme="forest")
    assert 0 < len(forest) < len(everything)
    assert everything.index.is_unique
    assert client.facets()["Theme"]["forest"] == len(forest)
    assert "quercus" in set(client.suggest("quer")["value"])


def test_export_matches_api(client):
    full = client.get_spectra(BIOTRON)
    assert len(full) == full.dataset.n_spectra
    some = client.get_spectra(BIOTRON, limit=5)
    assert len(some) == 5
    np.testing.assert_array_equal(some.wavelengths, full.wavelengths)
    key = "Spectra"
    expected = full.spectra.set_index(full.metadata[key]).loc[some.metadata[key]]
    np.testing.assert_allclose(some.spectra, expected)


def test_filter_spectra(client):
    found = client.get_spectra(BIOTRON, filters={"Common Name": "quaking aspen"})
    assert 0 < len(found) < 87
    assert set(found.metadata["Common Name"]) == {"quaking aspen"}


def test_numeric_filter_and_narrowed_facets(client):
    assert len(client.get_spectra(BIOTRON, filters={"Rep": 1})) == 48
    themes = client.facets(filters={"Theme": "forest"})
    assert len(themes["Latin Genus"]) < len(client.facets()["Latin Genus"])


def test_unknown(client):
    with pytest.raises(ecosis.DatasetNotFoundError):
        client.get_dataset("no-such-dataset")
