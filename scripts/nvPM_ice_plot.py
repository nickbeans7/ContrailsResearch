"""Plot nvPM number EI and initial ice number per kg fuel from the France racetrack batch."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from EI_France import fuels


NVPM_COLUMN = "Mean nvPM EI (particles/kg fuel)"
N_ICE_COLUMN = "Mean N_ice (particles/kg fuel burned)"
RESULTS_PATH = Path(__file__).with_name("EI_France_results.csv")
OUTPUT_PATH = Path(__file__).with_name("Emissions_results_France.png")
REFERENCE_NVPM_POINTS = np.array(
    [
        (13.73, 4.9e15),
        (14.36, 2.5e15),
        (14.40, 2.7e15),
        (14.51, 2.3e15),
        (14.08, 1.03e15),
        (15.18, 5.5e14),
        (14.10, 8.52e14),
        (14.30, 8.0e14),
        (14.80, 5.0e14),
    ]
)
REFERENCE_ICE_POINTS = np.array(
    [
        (13.73, 4.2e15),
        (14.36, 2.0e15),
        (14.40, 2.3e15),
        (14.51, 1.1e15),
        (14.08, 8.7e14),
        (15.18, 5.5e14),
        (15.18, 5.7e14),
        (14.10, 1.36e15),
        (14.30, 4.0e14),
        (14.30, 1.7e15),
        (14.80, 5.0e13),
        (14.80, 2.0e14),
    ]
)

label_offsets = {
    "Ref1": (-22, -13),
    "Ref2": (-4, 8),
    "Ref3": (4, -14),
    "Ref4": (5, 6),
    "SAF1": (5, -13),
}


def plot_results(results_df: pd.DataFrame, output_path: Path = OUTPUT_PATH) -> Path:
    """Plot both calculated metrics against each fuel's hydrogen content."""
    required_columns = {"Fuel", NVPM_COLUMN, N_ICE_COLUMN}
    missing_columns = required_columns.difference(results_df.columns)
    if missing_columns:
        raise ValueError(f"Results are missing columns: {sorted(missing_columns)}")

    hydrogen_by_fuel = {fuel[0]: fuel[2] for fuel in fuels}
    unknown_fuels = set(results_df["Fuel"]).difference(hydrogen_by_fuel)
    if unknown_fuels:
        raise ValueError(f"No hydrogen-content input found for fuels: {sorted(unknown_fuels)}")

    plot_df = results_df.copy()
    plot_df["Hydrogen content (% by mass)"] = plot_df["Fuel"].map(hydrogen_by_fuel)
    if plot_df[[NVPM_COLUMN, N_ICE_COLUMN]].isna().any().any():
        raise ValueError("Results contain missing nvPM EI or N_ice values.")
    if (plot_df[NVPM_COLUMN] <= 0.0).any() or (plot_df[N_ICE_COLUMN] < 0.0).any():
        raise ValueError("nvPM EI must be positive and N_ice must be non-negative.")

    fig, (ax_nvpm, ax_n_ice) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Emissions and Initial Ice Number by Fuel Hydrogen Content")

    colors = plt.get_cmap("tab10")(np.linspace(0.0, 0.9, len(plot_df)))
    for (_, row), color in zip(plot_df.iterrows(), colors):
        x_value = row["Hydrogen content (% by mass)"]
        for ax, y_value in (
            (ax_nvpm, row[NVPM_COLUMN]),
            (ax_n_ice, row[N_ICE_COLUMN]),
        ):
            ax.scatter(x_value, y_value, color=color, s=70, zorder=3)
            ax.annotate(
                row["Fuel"],
                (x_value, y_value),
                xytext=label_offsets.get(row["Fuel"], (5, 4)),
                textcoords="offset points",
                fontsize=8,
            )

    ax_nvpm.set(
        xlabel="Fuel hydrogen content (% by mass)",
        ylabel=NVPM_COLUMN,
        title="Mean nvPM number emission index",
        yscale="log",
    )
    ax_nvpm.scatter(
        REFERENCE_NVPM_POINTS[:, 0],
        REFERENCE_NVPM_POINTS[:, 1],
        color="gray",
        marker="o",
        s=70,
        label="ECLIF/NEOFUELS Data",
        zorder=4,
    )
    ax_nvpm.legend()
    ax_nvpm.grid(True, alpha=0.3, which="both")

    ax_n_ice.set(
        xlabel="Fuel hydrogen content (% by mass)",
        ylabel=N_ICE_COLUMN,
        title="Mean initial ice crystal number per kg fuel burned",
    )
    ax_n_ice.scatter(
        REFERENCE_ICE_POINTS[:, 0],
        REFERENCE_ICE_POINTS[:, 1],
        color="gray",
        marker="o",
        s=70,
        label="ECLIF/NEOFUELS Data",
        zorder=4,
    )
    ax_n_ice.legend()
    ax_n_ice.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    return output_path


if __name__ == "__main__":
    if not RESULTS_PATH.is_file():
        raise FileNotFoundError(
            f"Fuel results not found at {RESULTS_PATH}. "
            "Run EI_France.py first to generate the CSV."
        )
    plot_results(pd.read_csv(RESULTS_PATH))
    plt.show()
