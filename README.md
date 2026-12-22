# ecosis

[![PyPI version](https://img.shields.io/pypi/v/ecosis)](https://pypi.org/project/ecosis/)
[![Downloads](https://img.shields.io/pypi/dm/ecosis)](https://pypistats.org/packages/ecosis)

Fetch, analyse and plot spectra from [EcoSIS](https://www.ecosis.org), the
Ecological Spectral Information System. This is an unofficial client.

```python
import ecosis

hits = ecosis.search("gas exchange", theme="forest")   # DataFrame of datasets
data = ecosis.get_spectra(hits.index[0])               # spectra + metadata
data.plot_mean(group_by="Common Name")
```

![Mean spectra of two species](https://raw.githubusercontent.com/sharadgupta27/ecosis-python/main/docs/mean.png)

## Install

```
pip install ecosis
```

Needs Python 3.10+, numpy, pandas, matplotlib, pillow and requests. Saving `.xlsx`
files also needs openpyxl: `pip install ecosis[excel]`.

To work on the code itself, clone the
[repository](https://github.com/sharadgupta27/ecosis-python) and run
`pip install -e .[dev]` in it.

## Guided search

Not sure what you need? Open a window and go step by step:

```
data = ecosis.ecosis_data_search()
```

1. **Describe** it with words, theme, genus, species or organization. The lists
   only offer values that still match something.
2. **Choose a dataset** from the matches and read its description.
3. **Choose spectra**: preview them, filter them, and load all or some.
4. **Prepare for PARACUDA-NG** (optional): choose the properties to model and save
   a file it can load.

![Choosing spectra in the search window](https://raw.githubusercontent.com/sharadgupta27/ecosis-python/main/docs/search_window.png)

**Finish** closes the window, returns the data, and prints the code that does the
same directly. You get `None` if you close the window without loading anything.

The window uses the theme you chose in PARACUDA-NG, or Ocean. To pick another:
`ecosis_data_search(theme="Dark")` (also `"Slate"`, `"Forest"`, `"Light-Contrast"`).
It needs a display, so on a remote server or Colab use the functions below.

## If Python or the notebook kernel crashes (Windows, conda)

This happens when an editor starts a conda environment without activating it:
NumPy then cannot find its maths library. Start the editor from an activated
prompt (`conda activate <env>`, then `code .`), or run the first cell of
[examples/try_ecosis.ipynb](https://github.com/sharadgupta27/ecosis-python/blob/main/examples/try_ecosis.ipynb) before anything else.

## Find datasets

```python
ecosis.search()                                  # the whole catalogue
ecosis.search("nitrogen", genus="quercus")       # text plus filters
ecosis.search(filters={"Target Type": "leaf"})   # any dataset attribute
ecosis.facets()["Theme"]                         # valid filter values, with counts
ecosis.suggest("quer")                           # autocomplete

info = ecosis.get_dataset(hits.index[0])         # id, name or ecosis.org URL
info.title, info.doi, info.license, info.citation
```

Please cite the datasets you use and check their licences.

## Get spectra

```python
data = ecosis.get_spectra(info)
data.spectra       # DataFrame: one row per spectrum, one column per wavelength (nm)
data.metadata      # DataFrame: species, traits, coordinates, ...

# Some datasets are very large. Request only part of one:
ecosis.get_spectra(info, limit=20)
ecosis.get_spectra(info, filters={"Common Name": "quaking aspen"})
```

Full datasets are cached in `~/.cache/ecosis` (set `ECOSIS_CACHE_DIR` to change
this) and downloaded again when they change on EcoSIS.

## Work with them

```python
data.select({"Common Name": "quaking aspen"}, wavelengths=(400, 1000))
data.select(data.metadata["LMA_gDW_m2"] > 50)
data.to_fraction()              # percent or 0-10000 values to 0-1
data.resample(10)               # every 10 nm
data.normalize("snv")           # or "vector", "minmax"
data.ndvi()                     # or normalized_difference(a, b), band(w)
data.group_stats("Common Name") # mean spectrum per group
data.to_dataframe()             # also to_long(), to_csv(path), to_xarray()
```

## Model with PARACUDA-NG

```python
data.list_properties()          # numeric columns that could be modelled
data.to_paracuda(
    "leaf_traits.xlsx",         # or .csv, much faster for large data
    properties=["LMA_gDW_m2", "Nmass_percent"],
    names="Spectra",            # column with sample names; optional
    wavelengths=(400, 2400),    # optional
    step=10,                    # one band every 10 nm; optional
)
```

Open the file in PARACUDA-NG with **Load Excel**. It is laid out as
`Names | properties | wavelengths`, with reflectance as 0-1, wavelengths in nm,
no-data codes emptied, and samples without any of the properties left out.
The Excel file has a second sheet with the dataset's citation and licence.

## Plot

| Call                                             | Shows                                                  |
| ------------------------------------------------ | ------------------------------------------------------ |
| `data.plot(color_by=...)`                      | Individual spectra, coloured by group or numeric trait |
| `data.plot_mean(group_by=..., band="std")`     | Mean and spread per group                              |
| `data.plot_heatmap(sort_by=...)`               | Every spectrum as an image row                         |
| `data.plot_correlation("trait")`               | Correlation of a trait with each band                  |
| `data.plot_metadata("column")`                 | Histogram or category counts                           |
| `ecosis.plotting.plot_metadata(hits, "theme")` | The same, for search results                           |
| `ecosis.plotting.plot_locations(data)`         | Where spectra or datasets were collected               |

Each returns a matplotlib `Axes` and accepts `ax=` and `title=`. Figures are sized
and lettered for a two-column journal page. Save them with:

```python
ax = data.plot_mean(group_by="Common Name")
ecosis.plotting.save_figure(ax, "figure1.pdf")   # or .svg, .png, .tif (600 dpi)
```

[examples/try_ecosis.ipynb](https://github.com/sharadgupta27/ecosis-python/blob/main/examples/try_ecosis.ipynb) is a notebook to try everything in, and
[examples/quickstart.py](https://github.com/sharadgupta27/ecosis-python/blob/main/examples/quickstart.py) draws the figures in `docs/`.

![Spectra coloured by leaf nitrogen](https://raw.githubusercontent.com/sharadgupta27/ecosis-python/main/docs/spectra.png)

## What is cleaned up, and what is not

- Wavelengths are converted to nm and sorted; headers such as `1651 nm` are understood.
- `-9999`, `-999` and non-numeric spectral values become NaN.
- Reflectance scale is left alone: datasets mix 0-1, percent and 0-10000, and
  their declared units are often wrong. `to_fraction()` estimates the scale from
  the values; pass `scale=` if you know it.
- A few datasets number their bands instead of giving wavelengths. You get a
  warning, and those numbers are kept.
- Metadata column names and values are the contributors' own and differ between datasets.

## Tests

```
pip install -e .[dev]
pytest              # offline
pytest -m network   # against the live EcoSIS service
```

## Citation

If this package helps your work, please cite it:

> Gupta, S. K. (2026). *ecosis: a Python client for the Ecological Spectral
> Information System* (Version 0.1.0) [Computer software].
> https://github.com/sharadgupta27/ecosis-python

```bibtex
@software{gupta2026,
  author  = {Gupta, Sharad Kumar},
  title   = {ecosis: a Python client for the Ecological Spectral Information System},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/sharadgupta27/ecosis-python},
}
```

Please also cite every EcoSIS dataset you use: `info.citation` and `info.doi` give
the reference its contributors asked for. This package is not affiliated with
EcoSIS.

## Contact

Sharad Kumar Gupta - questions, bug reports and suggestions are welcome:
skg.tau@gmail.com
