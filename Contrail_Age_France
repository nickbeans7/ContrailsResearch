"""Calculate and plot mean CoCiP contrail age for the France racetrack fuel batch."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pycontrails import Flight, JetA
from pycontrails.datalib.ecmwf import ERA5
from pycontrails.models.cocip import Cocip
from pycontrails.models.emissions import Emissions
from pycontrails.models.humidity_scaling import HistogramMatching
from pycontrails.models.ps_model import PSFlight

from EI_France import fuels, racetrack_coordinates


aircraft_type = "A339"
engine_uid = None
results_path = Path(__file__).with_name("Contrail_Age_France_results.csv")
plot_path = Path(__file__).with_name("Contrail_Age_France.png")


def run_fuel_batch() -> pd.DataFrame:
    """Simulate each fuel and return its mean positive CoCiP contrail age."""
    df = pd.DataFrame()
    df["longitude"], df["latitude"] = racetrack_coordinates()
    df["altitude"] = 11000
    df["time"] = pd.date_range(
        "2022-12-02 02:00:00", "2022-12-02 02:46:00", periods=len(df)
    )

    time_bounds = ("2022-12-02 02:00:00", "2022-12-02 20:00:00")
    pressure_levels = (300, 250, 225, 200)
    print("Loading ERA5 meteorology...", flush=True)
    met = ERA5(
        time_bounds,
        pressure_levels=pressure_levels,
        variables=Cocip.met_variables,
    ).open_metdataset()
    print("ERA5 meteorology loaded. Loading radiation data...", flush=True)
    rad = ERA5(time_bounds, variables=Cocip.rad_variables).open_metdataset()
    print("ERA5 radiation data loaded.", flush=True)

    params = {
        "dt_integration": np.timedelta64(5, "m"),
        "max_age": np.timedelta64(10, "h"),
        "humidity_scaling": HistogramMatching(),
        "process_emissions": False,
        "nvpm_ei_n_enhancement_factor": 1.0,
    }

    results = []
    for fuel_index, (name, q_fuel_mj_kg, hydrogen_content, ei_h2o) in enumerate(
        fuels, start=1
    ):
        print(f"[{fuel_index}/{len(fuels)}] Starting {name}.", flush=True)
        fuel = JetA(
            fuel_name=name,
            q_fuel=q_fuel_mj_kg * 1e6,
            ei_h2o=ei_h2o,
            hydrogen_content=hydrogen_content,
        )
        fl = Flight(
            data=df.copy(),
            aircraft_type=aircraft_type,
            flight_id=name,
            fuel=fuel,
        )
        fl = fl.resample_and_fill("1min", fill_method="linear")
        print(
            f"[{fuel_index}/{len(fuels)}] Running PSFlight for {name}...",
            flush=True,
        )
        fl = PSFlight(met=met).eval(fl)
        print(
            f"[{fuel_index}/{len(fuels)}] Running emissions for {name}...",
            flush=True,
        )
        if engine_uid is not None:
            fl.attrs["engine_uid"] = engine_uid
        fl = Emissions(met=met).eval(fl)

        if fl.attrs.get("nvpm_data_source") == "Constant":
            raise ValueError(
                f"{name}: no engine-based nvPM estimate; supply a supported engine_uid."
            )
        nvpm_ei_n = np.asarray(fl["nvpm_ei_n"][:-1], dtype=float)
        if not np.isfinite(nvpm_ei_n).all():
            raise ValueError(f"{name}: missing nvPM number emission indices.")

        print(
            f"[{fuel_index}/{len(fuels)}] Running CoCiP for {name}...",
            flush=True,
        )
        cocip = Cocip(met=met, rad=rad, params=params)
        del fl["specific_humidity"]
        result = cocip.eval(source=fl)
        output = result.dataframe
        if not output.empty and output[["ef", "contrail_age"]].isna().any().any():
            raise ValueError(f"{name}: missing CoCiP results; check meteorology coverage.")

        age_hours = output["contrail_age"].dt.total_seconds() / 3600.0
        positive_ages = age_hours[age_hours > 0.0]
        mean_age_hours = float(positive_ages.mean()) if not positive_ages.empty else 0.0
        print(
            f"[{fuel_index}/{len(fuels)}] Finished {name}; "
            f"mean contrail age: {mean_age_hours:.4g} h.",
            flush=True,
        )
        results.append(
            {
                "Fuel": name,
                "Hydrogen content (% by mass)": hydrogen_content,
                "Mean contrail age (h)": mean_age_hours,
            }
        )

    return pd.DataFrame(
        results,
        columns=[
            "Fuel",
            "Hydrogen content (% by mass)",
            "Mean contrail age (h)",
        ],
    )


def plot_results(results_df: pd.DataFrame) -> None:
    """Plot each fuel's mean contrail age against its hydrogen content."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.get_cmap("tab10")(np.linspace(0.0, 0.9, len(results_df)))

    for (_, row), color in zip(results_df.iterrows(), colors):
        ax.scatter(
            row["Hydrogen content (% by mass)"],
            row["Mean contrail age (h)"],
            color=color,
            s=70,
            zorder=3,
        )
        ax.annotate(
            row["Fuel"],
            (row["Hydrogen content (% by mass)"], row["Mean contrail age (h)"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )

    wang_hydrogen_content = np.array([13.8, 14.0, 14.2, 14.4, 14.6, 14.8, 15.0, 15.2, 15.4])
    wang_contrail_age = np.array([2.37, 2.31, 2.22, 2.13, 2.05, 1.99, 1.94, 1.90, 1.87])
    ax.plot(
        wang_hydrogen_content,
        wang_contrail_age,
        color="blue",
        linewidth=1.5,
        label="Wang (2026) Model",
    )
    ax.set(
        xlabel="Fuel hydrogen content (% by mass)",
        ylabel="Mean contrail age (hours)",
        title="Mean CoCiP Contrail Age by Fuel Hydrogen Content",
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    print("Starting France contrail-age batch.", flush=True)
    results_df = run_fuel_batch()
    print(f"Saving results CSV to {results_path}...", flush=True)
    results_df.to_csv(results_path, index=False)
    print("Results CSV saved.", flush=True)
    print(results_df.to_string(index=False, float_format=lambda value: f"{value:.12g}"))
    print(f"\nCSV results: {results_path}")
    print(f"Generating plot at {plot_path}...", flush=True)
    plot_results(results_df)
    print(f"Plot saved: {plot_path}", flush=True)
    print("Showing plot window; close it to let the script exit.", flush=True)
    plt.show()
