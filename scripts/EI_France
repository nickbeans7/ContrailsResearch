"""Calculate France racetrack nvPM EI and initial ice number per kg fuel burned."""

from pathlib import Path

import numpy as np
import pandas as pd

from pycontrails import Flight, JetA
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


def run_fuel_batch() -> pd.DataFrame:
    """Run the flight calculation and return one row of metrics per fuel."""
    df = pd.DataFrame()
    df["longitude"], df["latitude"] = racetrack_coordinates()
    df["altitude"] = 11000
    df["time"] = pd.date_range(
        "2022-10-02 02:00:00", "2022-10-02 02:46:00", periods=len(df)
    )

    time_bounds = ("2022-10-02 02:00:00", "2022-10-02 20:00:00")
    pressure_levels = (300, 250, 225, 200)
    met = ERA5(
        time_bounds,
        pressure_levels=pressure_levels,
        variables=Cocip.met_variables,
    ).open_metdataset()
    rad = ERA5(time_bounds, variables=Cocip.rad_variables).open_metdataset()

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


if __name__ == "__main__":
    results_df = run_fuel_batch()
    results_df.to_csv(output_path, index=False)
    print(results_df.to_string(index=False, float_format=lambda value: f"{value:.12g}"))
    print(f"\nCSV results: {output_path}")
