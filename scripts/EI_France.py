"""Calculate and plot France racetrack nvPM EI and initial ice number per kg fuel burned."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from pycontrails import DiskCacheStore, Flight, JetA
from pycontrails.datalib.ecmwf import ERA5
from pycontrails.models.cocip import Cocip
from pycontrails.models.emissions import Emissions
from pycontrails.models.humidity_scaling import HistogramMatching
from pycontrails.models.ps_model import PSFlight


# Fuel entries: name, net heat of combustion (MJ/kg), hydrogen content (mass %),
# and water emission index (kg/kg fuel).
fuels = [
    ("ECLIF 1-2 Ref2", 43.2, 13.73, 1.227),
    ("ECLIF 1-2 SSF1", 43.5, 14.36, 1.28),
    ("ECLIF 1-2 SAF1", 43.629, 14.40, 1.2869),
    ("ECLIF 1-2 SAF2", 43.632, 14.51, 1.2967),
    ("ECLIF3-1 Jet A-1", 43.34, 14.08, 1.2583),
    ("ECLIF3-2 HEFA-SPK", 44.1, 15.18, 1.3566),
    (
        "NEOFUELS/VOLCAN Jet A-1",
        43.36, 14.10,
        1.2601,
    ),
    (
        "NEOFUELS/VOLCAN SPK + HA",
        43.5, 14.30,
        1.2779,
    ),
    (
        
        "NEOFUELS/VOLCAN SPK + LA",
        43.83,14.80,
        1.3226,
    ),

]

aircraft_type = "A339"
engine_uid = None
cache_dir = Path(__file__).resolve().parent / "metdata"
output_path = Path(__file__).with_name("EI_France_results.csv")


def racetrack_coordinates(num_points: int = 101) -> tuple[np.ndarray, np.ndarray]:
    """Return a closed racetrack route with La Rochelle and Bayonne at its peaks."""
    la_rochelle_latitude, la_rochelle_longitude = 46.1591, -1.152
    bayonne_latitude, bayonne_longitude = 43.4929, -1.4748
    radius_miles = 20.0
    earth_radius_miles = 3958.8

    mean_latitude = (la_rochelle_latitude + bayonne_latitude) / 2.0
    miles_per_degree_latitude = earth_radius_miles * np.pi / 180.0
    miles_per_degree_longitude = (
        miles_per_degree_latitude * np.cos(np.deg2rad(mean_latitude))
    )
    centerline_x = (bayonne_longitude - la_rochelle_longitude) * miles_per_degree_longitude
    centerline_y = (bayonne_latitude - la_rochelle_latitude) * miles_per_degree_latitude
    centerline_length = np.hypot(centerline_x, centerline_y)
    if centerline_length <= 2.0 * radius_miles:
        raise ValueError("The city centerline must be longer than the racetrack width.")

    axis_x = centerline_x / centerline_length
    axis_y = centerline_y / centerline_length
    normal_x, normal_y = -axis_y, axis_x

    quarter_arc_length = np.pi * radius_miles / 2.0
    straight_length = centerline_length - 2.0 * radius_miles
    half_arc_length = np.pi * radius_miles
    total_length = 2.0 * quarter_arc_length + 2.0 * straight_length + half_arc_length
    distance = np.linspace(0.0, total_length, num_points)
    local_x = np.empty_like(distance)
    local_y = np.empty_like(distance)

    la_rochelle_arc = distance <= quarter_arc_length
    angle = np.pi - distance[la_rochelle_arc] / radius_miles
    local_x[la_rochelle_arc] = radius_miles + radius_miles * np.cos(angle)
    local_y[la_rochelle_arc] = radius_miles * np.sin(angle)

    first_straight = (distance > quarter_arc_length) & (
        distance <= quarter_arc_length + straight_length
    )
    along = distance[first_straight] - quarter_arc_length
    local_x[first_straight] = radius_miles + along
    local_y[first_straight] = radius_miles

    bayonne_arc_end = quarter_arc_length + straight_length + half_arc_length
    bayonne_arc = (distance > quarter_arc_length + straight_length) & (
        distance <= bayonne_arc_end
    )
    along = distance[bayonne_arc] - quarter_arc_length - straight_length
    angle = np.pi / 2.0 - along / radius_miles
    local_x[bayonne_arc] = (
        centerline_length - radius_miles + radius_miles * np.cos(angle)
    )
    local_y[bayonne_arc] = radius_miles * np.sin(angle)

    second_straight = (distance > bayonne_arc_end) & (
        distance <= bayonne_arc_end + straight_length
    )
    along = distance[second_straight] - bayonne_arc_end
    local_x[second_straight] = centerline_length - radius_miles - along
    local_y[second_straight] = -radius_miles

    final_arc = distance > bayonne_arc_end + straight_length
    along = distance[final_arc] - bayonne_arc_end - straight_length
    angle = -np.pi / 2.0 - along / radius_miles
    local_x[final_arc] = radius_miles + radius_miles * np.cos(angle)
    local_y[final_arc] = radius_miles * np.sin(angle)

    east_miles = local_x * axis_x + local_y * normal_x
    north_miles = local_x * axis_y + local_y * normal_y
    longitude = la_rochelle_longitude + east_miles / miles_per_degree_longitude
    latitude = la_rochelle_latitude + north_miles / miles_per_degree_latitude
    return longitude, latitude


class LocalERA5(ERA5):
    """Retain PyContrails cache validation but block the CDS fallback."""

    def download_dataset(self, times):
        files = "\n".join(self.create_cachepath(t) for t in times)
        raise FileNotFoundError(f"CDS downloads disabled. Missing or incomplete files:\n{files}")


def load_local_weather(time_bounds: tuple[str, str]):
    """Open each ERA5 product once for all fuels, using only local files."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = DiskCacheStore(cache_dir=str(cache_dir))
    print(f"Weather window: {time_bounds[0]} to {time_bounds[1]} UTC", flush=True)
    print(f"Local ERA5 cache: {cache_dir}", flush=True)
    met = LocalERA5(
        time_bounds,
        pressure_levels=(300, 250, 225, 200),
        variables=Cocip.met_variables,
        cachestore=cache,
    )
    rad = LocalERA5(time_bounds, variables=Cocip.rad_variables, cachestore=cache)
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
            + f'\nRun python MetDataRetrieval.py --start "{time_bounds[0]}" --end "{time_bounds[1]}"'
        )

    print("Opening ERA5 meteorology...", flush=True)
    weather = met.open_metdataset()
    print("Opening ERA5 radiation...", flush=True)
    radiation = rad.open_metdataset()
    print("ERA5 data loaded.", flush=True)
    return weather, radiation


def run_fuel_batch() -> pd.DataFrame:
    """Run the flight calculation and return one row of metrics per fuel."""
    df = pd.DataFrame()
    df["longitude"], df["latitude"] = racetrack_coordinates()
    df["altitude"] = 11000
    df["time"] = pd.date_range(
        "2022-01-02 02:00:00", "2022-01-02 02:46:00", periods=len(df)
    )

    time_bounds = ("2022-01-02 02:00:00", "2022-01-02 14:00:00")
    met, rad = load_local_weather(time_bounds)

    params = {
        "dt_integration": np.timedelta64(5, "m"),
        "max_age": np.timedelta64(10, "h"),
        "humidity_scaling": HistogramMatching(),
        "process_emissions": False,
        "nvpm_ei_n_enhancement_factor": 1.0,
    }

    results = []
    for name, q_fuel_mj_kg, hydrogen_content, ei_h2o in fuels:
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
        fl = PSFlight(met=met).eval(fl)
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
        mean_nvpm_ei_n = float(nvpm_ei_n.mean())

        segment_lengths = fl.segment_length()[:-1]
        cocip = Cocip(met=met, rad=rad, params=params)
        del fl["specific_humidity"]
        cocip.eval(source=fl)

        sac_flight = cocip._sac_flight
        if len(sac_flight):
            waypoints = np.asarray(sac_flight["waypoint"], dtype=int)
            has_outgoing_segment = waypoints < len(segment_lengths)
            waypoints = waypoints[has_outgoing_segment]
            ice_number_per_m = np.asarray(
                sac_flight["n_ice_per_m_0"], dtype=float
            )[has_outgoing_segment]
            included_segment_lengths = segment_lengths[waypoints]
            fuel_flow = np.asarray(
                sac_flight["fuel_flow"], dtype=float
            )[has_outgoing_segment]
            true_airspeed = np.asarray(
                sac_flight["true_airspeed"], dtype=float
            )[has_outgoing_segment]
            if not all(
                np.isfinite(values).all()
                for values in (
                    ice_number_per_m,
                    included_segment_lengths,
                    fuel_flow,
                    true_airspeed,
                )
            ):
                raise ValueError(f"{name}: missing initial ice particle estimates.")
            if np.any(included_segment_lengths <= 0.0):
                raise ValueError(f"{name}: invalid route segment lengths.")
            if np.any(fuel_flow < 0.0) or np.any(true_airspeed <= 0.0):
                raise ValueError(f"{name}: invalid fuel burn inputs.")
            if len(included_segment_lengths):
                segment_fuel_burn = (
                    fuel_flow * included_segment_lengths / true_airspeed
                )
                total_fuel_burn = float(np.sum(segment_fuel_burn))
                if total_fuel_burn <= 0.0:
                    raise ValueError(f"{name}: zero fuel burned on contrail segments.")
                mean_n_ice_per_kg = float(
                    np.sum(ice_number_per_m * included_segment_lengths)
                    / total_fuel_burn
                )
            else:
                mean_n_ice_per_kg = 0.0
        else:
            mean_n_ice_per_kg = 0.0

        results.append(
            {
                "Fuel": name,
                "Mean nvPM EI (particles/kg fuel)": mean_nvpm_ei_n,
                "Mean N_ice (particles/kg fuel burned)": mean_n_ice_per_kg,
            }
        )

    return pd.DataFrame(
        results,
        columns=[
            "Fuel",
            "Mean nvPM EI (particles/kg fuel)",
            "Mean N_ice (particles/kg fuel burned)",
        ],
    )


NVPM_COLUMN = "Mean nvPM EI (particles/kg fuel)"
N_ICE_COLUMN = "Mean N_ice (particles/kg fuel burned)"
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


# Khandelwal et al. (2026), data/Khandelwal Fuel List.xlsx, Sheet1.
# Hydrogen (mass %) and PM mass concentration (mg/sm³).
KHANDELWAL_MASS = [
    (14.01, 44),  # Jet A
    (13.54, 17),  # JP 8
    (14.33, 98),  # JP 5
    (15.4, 12),  # ATJ
    (14.705, 30),  # J50A50
    (14.555, 31),  # J50H50
    (14.267, 41),  # HSAK17
    (13.875, 49),  # HSAK25
    (15.192, 18),  # ASAK4
    (14.984, 24),  # ASAK8
    (14.516, 42),  # ASAK17
    (14.1, 56),  # ASAK25
]
X_RANGE = (13.4, 15.4)


def plot_concentration(ax, hydrogen, values, label=None):
    """Preserve the standalone mass plot scale after excluding SAK."""
    ax.set(xlim=X_RANGE, ylim=(0, 167.4))
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    # Keep the ATJ marker visible at the upper hydrogen limit.
    return ax.scatter(hydrogen, values, color="black", marker="o", s=70,
                      zorder=3, clip_on=False, label=label)


def set_panel_layout(fig):
    # Match the panel bounds measured after tight_layout in EI_France.py.
    fig.subplots_adjust(left=0.06212, right=0.93684, bottom=0.08358,
                        top=0.90238, wspace=0.22173)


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
            align_left_of_point = ax is ax_nvpm and x_value > 15
            ax.annotate(
                row["Fuel"],
                (x_value, y_value),
                xytext=(-5, 6) if align_left_of_point else label_offsets.get(row["Fuel"], (5, 4)),
                ha="right" if align_left_of_point else "left",
                textcoords="offset points",
                fontsize=8,
            )

    ax_nvpm.set(
        xlabel="Fuel hydrogen content (% by mass)",
        ylabel=NVPM_COLUMN,
        title="Mean nvPM number emission index and PM mass concentration",
        yscale="log",
    )
    reference = ax_nvpm.scatter(
        REFERENCE_NVPM_POINTS[:, 0],
        REFERENCE_NVPM_POINTS[:, 1],
        color="gray",
        marker="o",
        s=70,
        label="ECLIF Data",
        zorder=4,
    )
    hydrogen, mass = zip(*KHANDELWAL_MASS)
    ax_mass = ax_nvpm.twinx()
    ax_mass.set_ylabel("PM Mass Concentration (mg/sm³)")
    measured = plot_concentration(
        ax_mass, hydrogen, mass, label="Khandelwal et al. (2026)"
    )
    ax_mass.legend(handles=[reference, measured], loc="upper right")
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

    set_panel_layout(fig)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    return output_path


if __name__ == "__main__":
    print(f"Running {Path(__file__).resolve()}", flush=True)
    results_df = run_fuel_batch()
    results_df.to_csv(output_path, index=False)
    print(results_df.to_string(index=False, float_format=lambda value: f"{value:.12g}"))
    print(f"\nCSV results: {output_path}")
    plot_path = plot_results(pd.read_csv(output_path))
    print(f"Plot: {plot_path}")
    plt.show()
