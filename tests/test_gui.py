"""The guided search window, driven without a user or a network."""

import time

import numpy as np
import pandas as pd
import pytest

import ecosis
from ecosis import gui, theme

tk = pytest.importorskip("tkinter")


class FakeClient:
    def __init__(self):
        self.loaded = None
        self.fail = False

    def search(self, text="", **filters):
        if self.fail:
            raise ecosis.EcosisError("offline")
        rows = pd.DataFrame(
            {
                "title": ["Oak leaves", "Big set"],
                "n_spectra": [3, 9000],
                "organization": ["Lab", None],
                "theme": [["forest"], []],
                "keywords": [["leaf"], []],
                "name": ["oak", "big"],
                "description": ["About oaks", None],
            },
            index=["1", "2"],
        )
        return rows.iloc[:1] if filters or text == "oak" else rows

    def facets(self, text="", filters=None):
        genus = {"quercus": 1} if filters else {"quercus": 1, "acer": 2}
        return {"Latin Genus": pd.Series(genus), "Theme": pd.Series({"forest": 1})}

    def get_dataset(self, key):
        n = {"1": 3, "2": 9000}[key]
        name = {"1": "oak", "2": "big"}[key]
        info = {"package_name": name, "package_title": name, "spectra_count": n}
        return ecosis.Dataset.from_api({"_id": key, "ecosis": info})

    def _spectra_page(self, info, filters, size):
        points = {str(w): "0.5" for w in range(400, 500, 10)}
        items = [
            {"_id": str(i), "Rep": str(i), "datapoints": points} for i in (10, 9, 2)
        ]
        items = [r for r in items if all(r[k] == v for k, v in filters.items())]
        return {"total": len(items) if filters else info.n_spectra, "items": items}

    def get_spectra(self, info, **arguments):
        self.loaded = (info.name, arguments)
        meta = pd.DataFrame({"N": [1.0, 2.0, None], "site": ["a", "b", "b"]})
        spectra = pd.DataFrame(np.full((3, 11), 40.0), columns=np.arange(400, 501, 10))
        return ecosis.SpectraData(spectra, meta, info)


def settle(window):
    """Process events until no background job is left."""
    end = time.monotonic() + 10
    while window._waiting or window._search_timer:
        assert time.monotonic() < end, "window did not settle"
        window.root.update()
        time.sleep(0.01)


def open_root():
    try:
        return gui._open_root()
    except ecosis.EcosisError as exc:
        pytest.skip(str(exc))


@pytest.fixture
def window():
    root = open_root()
    root.withdraw()
    window = gui._Window(root, FakeClient())
    settle(window)
    yield window
    window.close()


def open_dataset(window, key):
    window.next()
    window.table.selection_set(key)
    window.root.update()
    window.next()
    settle(window)
    assert window.step == 2


def test_whole_path(window):
    assert window.next_button["text"] == "Show 2 datasets  →"
    window.choices["genus"].set("Quercus (1)")
    window.search()
    settle(window)
    assert window.next_button["text"] == "Show 1 dataset  →"
    open_dataset(window, "1")

    window.column.set("Rep")
    window._column_selected()
    assert window.value_box["values"] == ("2", "9", "10")  # numeric order
    window.value.set("9")
    window.preview()
    settle(window)
    assert window.matching == 1
    window.load()
    settle(window)
    assert window.client.loaded == ("oak", {"filters": {"Rep": "9"}})
    assert window.code == "ecosis.get_spectra('oak', filters={'Rep': '9'})"
    assert len(window.result) == 3 and window.step == 3
    window.back()
    assert window.result is None and window.step == 2


def test_export_for_paracuda(window, tmp_path):
    open_dataset(window, "1")
    window.load()
    settle(window)
    assert "percent" in window.scale_note["text"]
    assert window.save_button.instate(["disabled"])
    assert list(window.candidates.index) == ["N"]
    window._toggle("0")
    window.names.set("site")
    window.every.set("20")
    window.low.set("x")
    window.export(str(tmp_path / "out.csv"))
    assert "two numbers" in window.status.get()
    window.low.set("420")
    window.export(str(tmp_path / "out.csv"))
    settle(window)
    assert "2 samples, 1 property, 5 bands" in window.status.get()
    table = pd.read_csv(tmp_path / "out.csv")
    assert list(table) == ["Names", "N", "420", "440", "460", "480", "500"]
    assert table["Names"].tolist() == ["a", "b"] and table["420"].tolist() == [0.4, 0.4]
    # The printed code must do the same thing.
    again = eval(window.export_code, {"data": window.result})
    pd.testing.assert_frame_equal(again, table, check_dtype=False)


@pytest.mark.parametrize("name", list(theme.PALETTES))
def test_every_theme_opens(name):
    root = open_root()
    root.withdraw()
    window = gui._Window(root, FakeClient(), "", theme.get_palette(name))
    settle(window)
    root.update()
    window.close()


def test_theme_follows_paracuda(tmp_path, monkeypatch):
    monkeypatch.setattr(theme, "SETTINGS", tmp_path / "settings.json")
    assert theme.get_palette()["PRI"] == theme.PALETTES["Ocean"]["PRI"]
    theme.SETTINGS.write_text('{"theme": "Forest"}')
    assert theme.get_palette()["PRI"] == theme.PALETTES["Forest"]["PRI"]
    with pytest.raises(ValueError, match="Unknown theme"):
        theme.get_palette("Pink")


def test_large_dataset_defaults_to_part(window):
    open_dataset(window, "2")
    window.load()
    settle(window)
    assert window.client.loaded == ("big", {"limit": 1000})


def test_invalid_input_is_explained(window):
    window.choices["genus"].set("quer")
    window._narrow("genus")
    assert window.boxes["genus"]["values"] == ("quercus (1)",)
    window.next()
    assert window.step == 0 and "no match" in window.status.get()
    window.clear()
    settle(window)
    open_dataset(window, "1")
    window.amount.set("first")
    window.limit.set("many")
    window.load()
    assert "whole number" in window.status.get() and window.client.loaded is None


def test_typing_searches_and_next_waits_for_it(window):
    window.text.set("oak")
    window.next()  # before the typed text has been searched
    assert window.step == 0
    settle(window)
    assert len(window.found) == 1


def test_choice_narrows_other_lists(window):
    assert window.available["genus"]["text"] == "2 available"
    window.choices["theme"].set("forest (1)")
    window.boxes["theme"].event_generate("<<ComboboxSelected>>")
    assert window.available["genus"]["text"] == "updating..."
    settle(window)
    assert window.available["genus"]["text"] == "1 available"
    window._narrow("genus")
    assert window.boxes["genus"]["values"] == ("quercus (1)",)


def test_open_list_is_refreshed():
    root = open_root()
    window = gui._Window(root, FakeClient())
    try:
        settle(window)
        box = window.boxes["genus"]
        root.tk.call("ttk::combobox::Post", str(box))
        root.update()
        assert len(box["values"]) == 2
        window.choices["theme"].set("forest (1)")
        window.search()
        settle(window)
        assert box["values"] == ("quercus (1)",)
        shown = root.tk.call(f"{box}.popdown.f.l", "get", 0, "end")
        assert root.tk.splitlist(shown) == ("quercus (1)",)
    finally:
        window.close()


def test_recovers_from_errors(window):
    window.client.fail = True
    window.text.set("x")
    settle(window)
    assert "offline" in window.status.get()
    assert window.next_button.instate(["disabled"])
    window.client.fail = False
    window.search()
    settle(window)
    assert len(window.found) == 2


def test_function_returns_none_when_closed(monkeypatch):
    open_root().destroy()
    monkeypatch.setattr(tk.Tk, "mainloop", lambda self, n=0: self.update())
    assert ecosis.ecosis_data_search(client=FakeClient()) is None


def test_no_display(monkeypatch):
    def fail():
        raise tk.TclError("no display")

    monkeypatch.setattr(tk, "Tk", fail)
    with pytest.raises(ecosis.EcosisError, match="display"):
        ecosis.ecosis_data_search()


def test_opening_is_retried(monkeypatch):
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise tk.TclError("Can't find a usable tk.tcl")
        return "root"

    monkeypatch.setattr(tk, "Tk", flaky)
    assert gui._open_root() == "root"
