# ContrailsResearch
## Prepare ERA5 data for a France contrail-age run

Use the simulation's Python environment (tested with PyContrails 0.66.1).
For downloads, configure the [CDS API](https://cds.climate.copernicus.eu/how-to-api)
and accept the ERA5 pressure-level and single-level dataset licences.
From the repository root, run the following commands in order.

```sh
python scripts/MetDataRetrieval.py
python scripts/Contrail_Age_France.py
```

The downloader defaults to the EI_France.py weather window on October 2, 2022,
02:00–20:00 UTC inclusive. It checks both products and requests only missing
or incomplete hours. The age script uses 02:00–14:00 UTC by default.
To check just that subset without contacting CDS, run

```sh
python scripts/MetDataRetrieval.py --start "2022-10-02 02:00" --end "2022-10-02 14:00" --check-only
```

Exit code 0 means complete and 1 means missing or incomplete hours.
Remove `--check-only` to fill gaps. For a different date, change both timestamps
and the age script's `flight_date`. For other departure times, also align the
age script's flight and weather bounds and allow time for contrail evolution.
Retrieval alone does not change the simulated flight.

Hourly NetCDF files live in `scripts/metdata/`, excluded from Git. On another
device, copy that folder or run retrieval once. Keep `allow_downloads = False`
in the age script. The separate EI simulation still uses its own default cache.
