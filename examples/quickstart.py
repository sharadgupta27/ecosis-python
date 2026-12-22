"""Find a dataset, fetch it, and draw each kind of plot into docs/."""

from pathlib import Path

import matplotlib.pyplot as plt

import ecosis

OUT = Path(__file__).parent.parent / "docs"
OUT.mkdir(exist_ok=True)


def save(ax, name):
    ecosis.plotting.save_figure(ax, OUT / f"{name}.png", dpi=200)
    plt.close(ax.figure)


hits = ecosis.search("gas exchange", theme="forest")
print(hits[["title", "n_spectra"]].to_string(max_colwidth=70))

data = ecosis.get_spectra(
    "2008-university-of-wisconsin-biotron-fresh-leaf-spectra-and-gas-exchange-leaf-traits"
)
print(data)
print(data.dataset.citation)
print(data.ndvi().describe())

save(data.plot(color_by="Nmass_percent"), "spectra")
save(data.plot_mean(group_by="Common Name"), "mean")
save(data.plot_heatmap(sort_by="LMA_gDW_m2"), "heatmap")
save(data.plot_correlation("Nmass_percent"), "correlation")
catalogue = ecosis.search()
save(ecosis.plotting.plot_metadata(catalogue, "theme"), "themes")
save(
    ecosis.plotting.plot_locations(
        ecosis.get_dataset(key) for key in catalogue.index[:40]
    ),
    "locations",
)
