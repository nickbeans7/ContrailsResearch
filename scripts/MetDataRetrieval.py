"""Preload hourly ERA5 weather and radiation for the France flight scripts.

Edit START and END or pass --start and --end as quoted UTC timestamps.
Use --check-only to inspect the cache without submitting CDS requests.
"""

import argparse
from datetime import datetime
from pathlib import Path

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


def retrieve(start: datetime, end: datetime, check_only: bool = False) -> bool:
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
    complete = True
    for label, product in products.items():
        missing = product.list_timesteps_not_cached()
        total = len(product.timesteps)
        print(f"{label}: {total - len(missing)}/{total} hours cached", flush=True)
        if missing and not check_only:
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
    parser.add_argument("--check-only", action="store_true", help="Never contact CDS")
    args = parser.parse_args()
    if args.end < args.start:
        parser.error("--end must be on or after --start")
    if retrieve(args.start, args.end, args.check_only):
        print("Both ERA5 products are ready.")
        return 0
    print("Cache incomplete.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
