"""Calculate and plot mean CoCiP contrail age for the France racetrack fuel batch."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pycontrails import DiskCacheStore, Flight, JetA
from pycontrails.datalib.ecmwf import ERA5
from pycontrails.models.cocip import Cocip
from pycontrails.models.emissions import Emissions
from pycontrails.models.humidity_scaling import HistogramMatching
from pycontrails.models.ps_model import PSFlight

from EI_France import fuels, racetrack_coordinates


allow_downloads = False  # Set True only to request missing ERA5 hours from CDS.
flight_date = "2022-10-02"  # Match EI_France.py (UTC).
aircraft_type = "A339"
engine_uid = None
cache_dir = Path(__file__).resolve().parent / "metdata"
results_path = Path(__file__).with_name("Contrail_Age_France_results.csv")
plot_path = Path(__file__).with_name("Contrail_Age_France.png")


def summarize_age(output: pd.DataFrame, sac: pd.DataFrame) -> dict:
    """Average positive waypoint maxima. Wake diagnostics use SAC waypoints only."""
    if output.empty:
        return {"Mean contrail age (h)": np.nan, "Status": "Empty CoCiP flight output"}

    # CoCiP can propagate missing segment inputs to SAC at the route endpoint.
    # Record every missing value, but distinguish the point with no outgoing leg.
    missing = output[["ef", "contrail_age", "sac", "rhi"]].isna()
    waypoints = output.get("waypoint", output.index)
    details = "; ".join(
        f"{field} at waypoints {', '.join(map(str, waypoints[mask]))}"
        for field, mask in missing.items() if mask.any()
    )
    segments = missing.iloc[:-1]
    incomplete = segments["contrail_age"].any() or segments["sac"].any()

    ages = output["contrail_age"].dt.total_seconds() / 3600.0
    positive = ages[ages > 0]
    if len(sac) != int(output["sac"].eq(1).sum()):
        raise ValueError("SAC waypoint count disagrees with CoCiP formation results.")
    persistent = int(sac["persistent_1"].eq(1).sum()) if len(sac) else 0
    if incomplete:
        status = "Incomplete CoCiP segment results"
    elif len(positive):
        status = "Positive lifetime recorded"
    elif sac.empty:
        status = "No waypoints met SAC"
    elif sac[["rhi_1", "iwc_1", "persistent_1"]].isna().any().any():
        status = "Incomplete wake diagnostics"
    elif not persistent:
        status = "No initial persistence after wake descent"
    else:
        status = "Initially persistent but no positive age recorded"

    # PyContrails reports RHi as a ratio. Average only available measurements.
    summary = {
        "Mean contrail age (h)": np.nan if incomplete else positive.mean(),
        "Missing values": details or "None",
        "Status": status,
        "Flight date (UTC)": flight_date,
        "Total waypoints": len(output),
        "SAC-positive waypoints": len(sac),
        "Initially persistent waypoints": persistent,
        "Positive-age waypoints": len(positive),
        "Maximum contrail age (h)": np.nan if incomplete else ages.max(),
        "Mean flight RHi (%)": 100 * output["rhi"].mean(),
        "Flight waypoints above 100% RHi": int(output["rhi"].gt(1).sum()),
    }
    for key, label, scale in (
        ("rhi_1", "Mean post-wake RHi (%)", 100),
        ("n_ice_per_m_0", "Mean initial ice (particles/m)", 1),
        ("n_ice_per_m_1", "Mean post-wake ice (particles/m)", 1),
        ("f_surv", "Mean ice survival fraction", 1),
        ("iwc_1", "Mean post-wake IWC (kg/kg)", 1),
    ):
        summary[label] = scale * sac[key].mean() if len(sac) else np.nan
    return summary


class LocalERA5(ERA5):
    """Retain PyContrails cache validation but block the CDS fallback."""

    def download_dataset(self, times):
        files = "\n".join(self.create_cachepath(t) for t in times)
        raise FileNotFoundError(f"CDS downloads disabled. Missing or incomplete files:\n{files}")


def load_weather(flight_date: str):
    """Open each ERA5 product once for all fuels, using only local files by default."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = DiskCacheStore(cache_dir=str(cache_dir))
    time_bounds = (f"{flight_date} 02:00:00", f"{flight_date} 14:00:00")
    source = ERA5 if allow_downloads else LocalERA5
    print(f"ERA5 cache: {cache_dir} | CDS downloads allowed: {allow_downloads}", flush=True)
    met = source(
        time_bounds,
        pressure_levels=(300, 250, 225, 200),
        variables=Cocip.met_variables,
        cachestore=cache,
    )
    rad = source(time_bounds, variables=Cocip.rad_variables, cachestore=cache)
    if not allow_downloads:
        issues = []
        for label, product in (("Meteorology", met), ("Radiation", rad)):
            for timestamp in product.timesteps:
                path = Path(product.create_cachepath(timestamp))
                try:
                    if not product.is_datafile_cached(timestamp):
                        reason = "incomplete" if path.exists() else "missing"
                        issues.append(f"{label}: {path.name} ({reason})")
                except (OSError, ValueError, KeyError) as exc:
                    issues.append(f"{label}: {path.name} (unreadable: {exc})")
        if issues:
            raise FileNotFoundError(
                f"Local ERA5 data unavailable in {cache_dir}. No CDS requests sent.\n"
                + "\n".join(issues)
            )

    print("Opening ERA5 meteorology...", flush=True)
    weather = met.open_metdataset()
    print("Opening ERA5 radiation...", flush=True)
    radiation = rad.open_metdataset()
    print("ERA5 data loaded.", flush=True)
    return weather, radiation


def save_results(results: pd.DataFrame, date: str) -> None:
    """Commit the dated checkpoint before updating the latest CSV or plotting."""
    dated = results_path.with_name(f"{results_path.stem}_{date}.csv")
    for target in (dated, results_path):
        with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            results.to_csv(pending, index=False, na_rep="NaN")
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
        print(f"Saved {target}", flush=True)


def run_fuel_batch() -> pd.DataFrame:
    """Simulate each fuel and return its mean positive CoCiP contrail age."""
    df = pd.DataFrame()
    df["longitude"], df["latitude"] = racetrack_coordinates()
    df["altitude"] = 11000
    df["time"] = pd.date_range(
        f"{flight_date} 02:00:00", f"{flight_date} 02:46:00", periods=len(df)
    )

    met, rad = load_weather(flight_date)

    params = {
        "dt_integration": np.timedelta64(5, "m"),
        "max_age": np.timedelta64(10, "h"),
        "humidity_scaling": HistogramMatching(),
        "process_emissions": False,
        "verbose_outputs": True,  # Request ice diagnostics at all SAC waypoints.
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
        # CoCiP can zero persistent_1 on the final flight when evolution is empty.
        # Read the pre-filter wake values instead (PyContrails 0.66.1).
        summary = summarize_age(result.dataframe, cocip._sac_flight.dataframe)
        print(f"[{fuel_index}/{len(fuels)}] {name}: {summary['Status']}", flush=True)
        if summary.get("Missing values", "None") != "None":
            print(f"{name} missing values: {summary['Missing values']}", flush=True)
        results.append({
            "Fuel": name,
            "Hydrogen content (% by mass)": hydrogen_content,
            **summary,
        })

    batch = pd.DataFrame(results)
    save_results(batch, flight_date)
    return batch


def plot_results(results_df: pd.DataFrame) -> None:
    """Plot each fuel's mean contrail age against its hydrogen content."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.get_cmap("tab10")(np.linspace(0.0, 0.9, len(results_df)))

    for (_, row), color in zip(results_df.iterrows(), colors):
        if pd.isna(row["Mean contrail age (h)"]):
            continue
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

    missing = results_df["Mean contrail age (h)"].isna().sum()
    if missing:
        ax.text(0.02, 0.03, f"{missing} of {len(results_df)} fuels have no reportable mean age. "
                "See CSV for details.", transform=ax.transAxes,
                bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"})

    wang_hydrogen_content = np.array([13.8, 14.0, 14.2, 14.4, 14.6, 14.8, 15.0, 15.2, 15.4])
    wang_contrail_age = np.array([2.37, 2.31, 2.22, 2.13, 2.05, 1.99, 1.94, 1.90, 1.87])
    ax.plot(
        wang_hydrogen_content,
        wang_contrail_age,
        color="blue",
        linewidth=1.5,
        label="Wang (2026) reference curve",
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
    print(results_df.to_string(index=False, float_format=lambda value: f"{value:.12g}"))
    print(f"\nCSV results: {results_path}")
    print(f"Generating plot at {plot_path}...", flush=True)
    plot_results(results_df)
    print(f"Plot saved: {plot_path}", flush=True)
    print("Showing plot window; close it to let the script exit.", flush=True)
    plt.show()
