"""Plot measured Khandelwal concentrations. Requires matplotlib and openpyxl."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from openpyxl import load_workbook

WORKBOOK = Path(__file__).resolve().parents[1] / "data" / "Khandelwal Fuel List.xlsx"
OUTPUT = Path(__file__).with_name("Khandelwal_concentrations.png")
HYDROGEN = "H Content (mass %)"
NUMBER = "PM Number Concentration (×10⁶ #/scm³)"
MASS = "PM Mass Concentration (mg/sm³)"
X_RANGE = (13.4, 15.4)


def read_measurements():
    book = load_workbook(WORKBOOK, read_only=True, data_only=True)
    try:
        rows = book["Sheet1"].values
        headers = next(rows)
        columns = [headers.index(name) for name in (HYDROGEN, NUMBER, MASS)]
        return [tuple(row[i] for i in columns) for row in rows if row[0]]
    finally:
        book.close()


def plot_concentration(ax, hydrogen, values, label=None):
    """Draw workbook values on a linear axis, including the SAK inset."""
    ax.set(xlim=X_RANGE, ylim=(0, max(values) * 1.08))
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    # Keep the entire marker visible for ATJ at the upper limit.
    inside = [(x, y) for x, y in zip(hydrogen, values) if X_RANGE[0] <= x <= X_RANGE[1]]
    points = ax.scatter(*zip(*inside), color="black", marker="o", s=70,
                        zorder=3, clip_on=False, label=label)

    # Show SAK at its measured 10.2% hydrogen with the same vertical scale.
    outside = [(x, y) for x, y in zip(hydrogen, values) if not X_RANGE[0] <= x <= X_RANGE[1]]
    if outside:
        inset = ax.inset_axes([0.745, 0.665, 0.22, 0.295])
        inset.scatter(*zip(*outside), color="black", s=70, zorder=3)
        inset.set(ylim=ax.get_ylim(), xticks=sorted({x for x, _ in outside}))
        inset.tick_params(labelsize=8)
        inset.grid(True, alpha=0.3)
    return points


def set_panel_layout(fig):
    # Match the panel bounds measured after tight_layout in EI_France.py.
    fig.subplots_adjust(left=0.06212, right=0.93684, bottom=0.08358,
                        top=0.90238, wspace=0.22173)


def plot_results():
    measurements = read_measurements()
    hydrogen, number, mass = zip(*measurements)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Khandelwal Particle Concentrations by Fuel Hydrogen Content")
    set_panel_layout(fig)

    for ax, values, label, title in (
        (axes[0], number, NUMBER, "Particle number concentration"),
        (axes[1], mass, MASS, "Particle mass concentration"),
    ):
        ax.set(title=title, xlabel="Fuel hydrogen content (% by mass)", ylabel=label)
        ax.grid(True, alpha=0.3)
        plot_concentration(ax, hydrogen, values)

    fig.savefig(OUTPUT, dpi=200, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    plot_results()
    plt.show()
