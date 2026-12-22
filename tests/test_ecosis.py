"""Offline tests: no network access."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import ecosis
from ecosis import plotting
from ecosis.client import _dataset_key

RAW = {
    "_id": "abc",
    "Measurement Quantity": ["reflectance", "reflectance"],
    "Author": ["A. Person"],
    "Year": ["2020"],
    "ecosis": {
        "package_name": "my-data",
        "package_title": "My data",
        "spectra_count": 3,
        "modified": "2020-01-02T03:04:05.000Z",
        "doi": "10.1/x",
        "geojson": {
            "type": "GeometryCollection",
            "geometries": [
                {
                    "type": "Polygon",
                    "coordinates": [[[-10, 5], [-10, 7], [-8, 7], [-10, 5]]],
                }
            ],
        },
    },
}


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code, self.ok = payload, status, status < 400

    def json(self):
        if isinstance(self.payload, bytes):
            raise ValueError("not json")
        return self.payload

    def iter_content(self, size):
        yield self.payload

    def close(self): ...
    def __enter__(self):
        return self

    def __exit__(self, *args): ...


class FakeSession:
    """Serves canned replies and records requests."""

    def __init__(self, handler):
        self.handler, self.calls = handler, []

    def get(self, url, params=None, **kwargs):
        path = url.split("/api/")[1]
        self.calls.append((path, params))
        return self.handler(path, params or {})


def make_client(handler, tmp_path):
    client = ecosis.EcosisClient(cache_dir=tmp_path)
    client.session = FakeSession(handler)
    return client


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    w = np.arange(400, 1001, 10.0)
    n = 30
    level = np.linspace(0.1, 0.5, n)
    values = (
        np.where(w > 700, 0.5, 0.05)
        + level[:, None] * 0.1
        + rng.normal(0, 1e-3, (n, len(w)))
    )
    meta = pd.DataFrame(
        {
            "species": np.resize(["a", "b", "c"], n),
            "many": [f"g{i % 12}" for i in range(n)],
            "trait": level,
            "Longitude": np.linspace(-100, -90, n),
            "Latitude": 40.0,
        }
    )
    return ecosis.SpectraData(
        pd.DataFrame(values, columns=w), meta, ecosis.Dataset.from_api(RAW)
    )


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


# -- Parsing ----------------------------------------------------------------


@pytest.mark.parametrize(
    "headers, expected",
    [
        (["983.3", "350", "id"], [350, 983.3]),
        (["1651 nm", "492 nm"], [492, 1651]),
        (["660 (nm) wavelength", "560 (nm) wavelength"], [560, 660]),
        (["0.4", "2.5"], [400, 2500]),  # micrometres
        (["2.50019", "15.3869"], [2500.19, 15386.9]),
        (["1", "18-1", "36_shrub", "350", "351"], [350, 351]),
        (["25 dark measurements taken Mon", "350", "351"], [350, 351]),
    ],
)
def test_wavelength_headers(headers, expected):
    table = pd.DataFrame([[0.5] * len(headers)], columns=headers)
    result = ecosis.SpectraData.from_table(table)
    np.testing.assert_allclose(result.wavelengths, expected)
    assert result.metadata.shape[1] == len(headers) - len(expected)


def test_band_numbers_warn():
    table = pd.DataFrame([[0.5] * 134], columns=[str(i) for i in range(1, 135)])
    with pytest.warns(UserWarning, match="band numbers"):
        assert len(ecosis.SpectraData.from_table(table).wavelengths) == 134


def test_csv(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text(
        "\ufeffSite,351,350,350\nA,0.2,0.1,9\nB,-9999,bad,9\n", encoding="utf-8"
    )
    result = ecosis.SpectraData.from_csv(path)
    assert list(result.metadata) == ["Site"]
    assert list(result.wavelengths) == [350, 351]
    assert result.spectra.iloc[0].tolist() == [0.1, 0.2]  # order kept with values
    assert result.spectra.iloc[1].isna().all()


def test_csv_header_only(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("Site,350,351\n")
    assert len(ecosis.SpectraData.from_csv(path)) == 0


# -- Client -----------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "my-data",
        "https://ecosis.org/package/my-data",
        "https://www.ecosis.org/package/my-data/",
        "https://ecosis.org/api/package/my-data?x=1",
    ],
)
def test_dataset_key(value):
    assert _dataset_key(value) == "my-data"


def test_dataset_key_rejects_other_urls():
    with pytest.raises(ValueError):
        _dataset_key("https://ecosis.org/search/leaf")


def test_search_pages_and_filters(tmp_path):
    def handler(path, params):
        items = [{"_id": str(i), "ecosis": {}} for i in range(450)]
        return FakeResponse(
            {"total": 450, "items": items[params["start"] : params["stop"]]}
        )

    client = make_client(handler, tmp_path)
    found = client.search("leaf", theme="Forest", genus=["Acer", "Quercus"])
    assert len(found) == 450 and found.index.is_unique
    assert len(client.session.calls) == 3
    assert json.loads(client.session.calls[0][1]["filters"]) == [
        {"Theme": "forest"}, {"Latin Genus": "acer"}, {"Latin Genus": "quercus"},
    ]  # fmt: skip
    assert len(client.search(limit=250)) == 250


def test_search_empty(tmp_path):
    client = make_client(lambda p, q: FakeResponse({"total": 0, "items": []}), tmp_path)
    assert client.search("nothing").empty


def test_errors(tmp_path):
    missing = FakeResponse({"error": True, "message": "Unknown package: x"}, 500)
    with pytest.raises(ecosis.DatasetNotFoundError):
        make_client(lambda p, q: missing, tmp_path).get_dataset("x")
    with pytest.raises(ecosis.EcosisError, match="HTTP 500"):
        make_client(
            lambda p, q: FakeResponse({"error": True}, 500), tmp_path
        ).get_dataset("x")
    with pytest.raises(ecosis.EcosisError, match="invalid JSON"):
        make_client(lambda p, q: FakeResponse(b"<html>"), tmp_path).get_dataset("x")


def test_cache_is_used_and_renewed(tmp_path):
    raw = json.loads(json.dumps(RAW))
    downloads = []

    def handler(path, params):
        if path.endswith("/export"):
            downloads.append(path)
            return FakeResponse(b"Site,350,351\nA,0.1,0.2\n")
        return FakeResponse(raw)

    client = make_client(handler, tmp_path)
    assert len(client.get_spectra("my-data")) == 1
    client.get_spectra("my-data")
    assert len(downloads) == 1
    client.get_spectra("my-data", refresh=True)
    assert len(downloads) == 2
    raw["ecosis"]["modified"] = "2021-01-01T00:00:00.000Z"
    client.get_spectra("my-data")
    assert len(downloads) == 3
    assert len(list(tmp_path.iterdir())) == 1  # stale and partial files removed


def test_failed_download_leaves_nothing(tmp_path):
    def handler(path, params):
        return FakeResponse({}, 503) if path.endswith("/export") else FakeResponse(RAW)

    with pytest.raises(ecosis.EcosisError):
        make_client(handler, tmp_path).get_spectra("my-data")
    assert not list(tmp_path.iterdir())


def test_get_spectra_with_limit_uses_api(tmp_path):
    item = {
        "_id": "1",
        "Site": "A",
        "N": "2.5",
        "ecosis": {},
        "datapoints": {"351": "0.2", "350": "0.1"},
    }

    def handler(path, params):
        return FakeResponse({"total": 9, "items": [item]} if "spectra" in path else RAW)

    result = make_client(handler, tmp_path).get_spectra("my-data", limit=1)
    assert result.spectra.iloc[0].tolist() == [0.1, 0.2]
    assert result.metadata.iloc[0].to_dict() == {"Site": "A", "N": 2.5}


def test_dataset_properties():
    d = ecosis.Dataset.from_api(RAW)
    assert d.quantity == "reflectance"
    assert d.bbox == (-10, 5, -8, 7)
    assert d.citation == "A. Person (2020). My data. EcoSIS. https://doi.org/10.1/x"


# -- SpectraData ------------------------------------------------------------


def test_select(data):
    assert len(data.select({"species": "a"})) == 10
    assert len(data.select({"species": ["a", "b"]})) == 20
    part = data.select(data.metadata["trait"] > 0.3, wavelengths=(500, 600))
    assert part.wavelengths[[0, -1]].tolist() == [500, 600]
    assert part.metadata["trait"].min() > 0.3
    with pytest.raises(KeyError, match="Available"):
        data.select({"nope": 1})


@pytest.mark.parametrize("scale", [1, 100, 10000])
def test_scale(data, scale):
    scaled = ecosis.SpectraData(data.spectra * scale, data.metadata)
    assert scaled.scale == scale
    pd.testing.assert_frame_equal(scaled.to_fraction().spectra, data.spectra)


def test_resample():
    w = np.array([400.0, 410, 420])
    d = ecosis.SpectraData(
        pd.DataFrame([[0.0, np.nan, 2.0], [np.nan, 1, 2]], columns=w)
    )
    out = d.resample(5)
    assert out.wavelengths.tolist() == [400, 405, 410, 415, 420]
    np.testing.assert_allclose(out.spectra.iloc[0], [0, 0.5, 1, 1.5, 2])
    np.testing.assert_allclose(out.spectra.iloc[1], [np.nan, np.nan, 1, 1.5, 2])


def test_normalize(data):
    np.testing.assert_allclose((data.normalize("vector").spectra ** 2).sum(axis=1), 1)
    assert data.normalize("minmax").spectra.max(axis=1).eq(1).all()
    np.testing.assert_allclose(data.normalize("snv").spectra.std(axis=1), 1)


def test_indices(data):
    expected = (data.spectra[800.0] - data.spectra[670.0]) / (
        data.spectra[800.0] + data.spectra[670.0]
    )
    np.testing.assert_allclose(data.ndvi(), expected)
    with pytest.raises(ValueError, match="No band"):
        data.band(2200)


def test_exports(data, tmp_path):
    assert data.to_long().shape == (30 * 61, 3)
    assert data.group_stats("species").shape == (3, 61)
    data.to_csv(tmp_path / "out.csv")
    again = ecosis.SpectraData.from_csv(tmp_path / "out.csv")
    np.testing.assert_allclose(again.spectra, data.spectra)
    pytest.importorskip("xarray")
    assert data.to_xarray().sel(wavelength=500).shape == (30,)


# -- Plots ------------------------------------------------------------------


def test_plot_spectra(data):
    assert len(data.plot().lines) == 30
    ax = data.plot(max_spectra=5)
    assert len(ax.lines) == 5 and "Random 5 of 30" in ax.texts[0].get_text()
    labels = [t.get_text() for t in data.plot(color_by="species").get_legend().texts]
    assert labels == ["a", "b", "c"]
    assert data.plot(color_by="trait").get_legend() is None  # colour bar instead


def test_many_groups_are_pooled(data):
    labels = [t.get_text() for t in data.plot(color_by="many").get_legend().texts]
    assert len(labels) == 8 and labels[-1] == "Other (5 groups)"


def test_missing_group_and_palette(data):
    data.metadata.loc[0, "species"] = None
    ax = data.plot_mean(group_by="species", palette={"a": "red"})
    labels = [t.get_text() for t in ax.get_legend().texts]
    assert labels == ["a (n=9)", "Other (2 groups) (n=20)", "Missing (n=1)"]


@pytest.mark.parametrize("band", ["std", "iqr", "minmax", None])
def test_plot_mean(data, band):
    line = data.plot_mean(band=band).lines[0]
    np.testing.assert_allclose(line.get_ydata(), data.spectra.mean())


def test_line_breaks_at_removed_bands(data):
    keep = (data.wavelengths < 600) | (data.wavelengths > 800)
    gap = ecosis.SpectraData(data.spectra.loc[:, keep], data.metadata)
    assert np.isnan(gap.plot_mean().lines[0].get_ydata()).sum() == 1


def test_other_plots(data):
    data.plot_heatmap(sort_by="trait")
    r = data.plot_correlation("trait").lines[1].get_ydata()
    assert r.min() > 0.9
    data.plot_metadata("trait")
    data.plot_metadata("species")
    plotting.plot_locations(data)
    plotting.plot_locations(data.dataset)
    table = pd.DataFrame({"n_spectra": [1, 2], "theme": [["x", "y"], ["x"]]})
    ax = plotting.plot_metadata(table, "theme")
    assert [p.get_width() for p in ax.patches] == [2, 1]


def test_plots_draw_on_given_axes(data):
    _, ax = plt.subplots()
    assert data.plot(ax=ax) is ax


def test_empty_plot(data):
    with pytest.raises(ValueError, match="no spectra"):
        data.select({"species": "zzz"}).plot()


def test_style_leaves_other_settings_alone():
    before = dict(matplotlib.rcParams)

    @plotting._styled
    def draw():  # what Jupyter does while the first figure is made
        matplotlib.interactive(True)

    try:
        draw()
        assert matplotlib.is_interactive()
        assert matplotlib.rcParams["font.size"] == before["font.size"]
    finally:
        matplotlib.interactive(before["interactive"])


def test_save_figure(data, tmp_path):
    ax = data.plot_mean(group_by="species")
    pdf = plotting.save_figure(ax, tmp_path / "a.pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and b"/Type3" not in pdf
    for name in ("a.png", "a.tif", "a.svg"):
        assert plotting.save_figure(ax, tmp_path / name, dpi=100).stat().st_size > 0


# -- PARACUDA-NG ------------------------------------------------------------


def test_list_properties(data):
    data.metadata["constant"] = 1.0
    data.metadata["code"] = [f"x{i}" for i in range(29)] + ["7"]
    data.metadata["gaps"] = [-9999.0] * 20 + list(range(10))
    table = data.list_properties()
    assert list(table.index) == ["trait", "Longitude", "gaps"]
    assert table.loc["gaps", ["n", "min", "max"]].tolist() == [10, 0, 9]


def test_to_paracuda(data):
    data.metadata.loc[0, "trait"] = -9999
    percent = ecosis.SpectraData(data.spectra * 100, data.metadata, data.dataset)
    out = percent.to_paracuda(properties="trait", names="species", step=50)
    assert list(out)[:4] == ["Names", "trait", "400", "450"]
    assert len(out) == 29 and out["Names"].is_unique
    assert out["Names"].tolist()[:4] == ["b", "c", "a", "b_2"]
    assert out["400"].max() < 1
    assert len(percent.to_paracuda(properties="trait", drop_missing=False)) == 30
    cut = data.to_paracuda(properties=["trait"], wavelengths=(500, 520))
    assert list(cut) == ["Names", "trait", "500", "510", "520"]
    with pytest.raises(ValueError, match="No spectra left"):
        data.to_paracuda(properties=["trait"], wavelengths=(5000, 6000))
    with pytest.raises(ValueError, match="no numeric values"):
        data.to_paracuda(properties=["species"])


def test_to_paracuda_renames_numeric_headers(data):
    data.metadata["2016"] = data.metadata["trait"]
    assert list(data.to_paracuda(properties=["2016"]))[1] == "P_2016"


def test_to_paracuda_files(data, tmp_path):
    out = data.to_paracuda(tmp_path / "a.csv", properties="trait")
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "a.csv"), out)
    with pytest.raises(ValueError, match="must end in"):
        data.to_paracuda(tmp_path / "a.txt", properties="trait")
    pytest.importorskip("openpyxl")
    data.to_paracuda(tmp_path / "a.xlsx", properties="trait")
    sheets = pd.read_excel(tmp_path / "a.xlsx", sheet_name=None)
    assert list(sheets) == ["Data", "Source"] and len(sheets["Data"]) == 30
