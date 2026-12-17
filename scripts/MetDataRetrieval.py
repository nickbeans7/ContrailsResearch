"""Preload hourly ERA5 weather and radiation for the France flight scripts.

Edit START and END or pass --start and --end as quoted UTC timestamps.
Use --check-only to inspect the cache without submitting CDS requests.
"""

import argparse
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr

from pycontrails import DiskCacheStore
from pycontrails.datalib.ecmwf import ERA5
from pycontrails.models.cocip import Cocip

# Inclusive weather bounds from EI_France.py, including post-flight evolution.
START = "2022-01-02 02:00"
END = "2022-01-02 14:00"
CACHE_DIR = Path(__file__).resolve().parent / "metdata"


def utc_hour(value: str) -> datetime:
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is not None or timestamp.minute or timestamp.second or timestamp.microsecond:
        raise argparse.ArgumentTypeError("Use a whole UTC hour, e.g. '2022-01-02 02:00'")
    return timestamp


def import_file(path: Path, products: dict) -> None:
    """Split manual CDS downloads into hourly cache files without accessing CDS."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive, TemporaryDirectory() as folder:
            for i, member in enumerate(archive.infolist()):
                if member.is_dir() or not member.filename.lower().endswith(
                    (".nc", ".nc4", ".netcdf", ".grib", ".grb", ".grib2", ".grb2")
                ):
                    continue
                local = Path(folder) / f"member-{i}"
                with archive.open(member) as src, local.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                import_dataset(local, products)
    else:
        import_dataset(path, products)


def import_dataset(path: Path, products: dict) -> None:
    with path.open("rb") as stream:
        grib = stream.read(4) == b"GRIB"
    options = dict(engine="cfgrib", backend_kwargs={"indexpath": ""}) if grib else {}
    with xr.open_dataset(path, **options) as raw:
        ds = raw.rename({key: "level" for key in ("pressure_level", "isobaricInhPa")
                         if key in raw.dims})
        if "valid_time" in ds.dims:
            ds = ds.rename(valid_time="time")
        elif "valid_time" in ds.coords:
            # GRIB forecast reference times can differ from the actual valid hours.
            valid = ds.valid_time
            ds = ds.drop_vars("valid_time")
            if valid.dims == ("time",):
                ds = ds.assign_coords(time=valid.values)
            elif valid.dims == ("time", "step"):
                ds = ds.stack(hour=("time", "step")).reset_index("hour", drop=True)
                ds = ds.rename(hour="time").assign_coords(time=valid.values.ravel())
            else:
                raise ValueError("Unsupported GRIB time layout. Export hourly CDS NetCDF.")
        if "time" not in ds.dims or not ds.indexes["time"].is_unique:
            raise ValueError("Expected unique hourly ERA5 timestamps.")
        print(f"{path.name}: {ds.time.values.min()} to {ds.time.values.max()} UTC, "
              f"variables {list(ds.data_vars)}")
        for coord in ("latitude", "longitude"):
            if not np.allclose(np.abs(np.diff(ds[coord].values)), 0.25):
                raise ValueError("Expected regular 0.25 degree ERA5 reanalysis data.")
        for label, product in products.items():
            names = product.variable_shortnames
            missing = set(names).difference(ds.data_vars)
            if missing:
                print(f"{label} missing variables: {sorted(missing)}")
                continue
            subset = ds[names]
            if product.is_single_level and "level" not in subset.dims:
                subset = subset.expand_dims(level=[-1])
            if "level" not in subset.dims or not set(product.pressure_levels).issubset(
                subset.level.values
            ):
                print(f"{label} requires levels {product.pressure_levels}")
                continue
            subset = subset.sel(level=product.pressure_levels)
            for name in names:
                if set(subset[name].dims) != {"time", "level", "latitude", "longitude"}:
                    raise ValueError(f"Unexpected dimensions for {name}: {subset[name].dims}")
            count = 0
            with TemporaryDirectory(dir=CACHE_DIR) as tmp:
                for timestamp in product.timesteps:
                    target = Path(product.create_cachepath(timestamp))
                    if target.exists() or timestamp not in subset.indexes["time"]:
                        continue
                    pending = Path(tmp) / target.name
                    subset.sel(time=[timestamp]).drop_encoding().to_netcdf(pending)
                    pending.replace(target)
                    count += 1
            print(f"{label}: added {count} hourly files")


def retrieve(start: datetime, end: datetime, check_only: bool = False, files=()) -> bool:
    """Return whether both products are complete for the requested interval."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = DiskCacheStore(cache_dir=str(CACHE_DIR))
    print(f"ERA5 {start} to {end} UTC | {CACHE_DIR}", flush=True)
    products = {
        "Meteorology": ERA5(
            (start, end), variables=Cocip.met_variables,
            pressure_levels=(300, 250, 225, 200), cachestore=cache,
        ),
        "Radiation": ERA5((start, end), variables=Cocip.rad_variables, cachestore=cache),
    }
    for path in files:
        import_file(path, products)
    complete = True
    for label, product in products.items():
        missing = product.list_timesteps_not_cached()
        total = len(product.timesteps)
        print(f"{label}: {total - len(missing)}/{total} hours cached", flush=True)
        if missing and not check_only and not files:
            print(f"Requesting {len(missing)} missing hours for {label}...", flush=True)
            product.download()
            missing = product.list_timesteps_not_cached()
        if missing:
            complete = False
            for hour in missing:
                print(f"Missing or incomplete: {product.create_cachepath(hour)}")
    return complete


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=utc_hour, default=START, help="First UTC hour (inclusive)")
    parser.add_argument("--end", type=utc_hour, default=END, help="Last UTC hour (inclusive)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Never contact CDS")
    mode.add_argument("--import-files", nargs="+", type=Path, default=[],
                      help="Import manual CDS NetCDF, GRIB or ZIP files offline")
    args = parser.parse_args()
    if args.end < args.start:
        parser.error("--end must be on or after --start")
    if retrieve(args.start, args.end, args.check_only, args.import_files):
        print("Both ERA5 products are ready.")
        return 0
    print("Cache incomplete.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
