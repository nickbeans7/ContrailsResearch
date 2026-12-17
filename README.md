# ContrailsResearch
## Prepare ERA5 data for both France simulations

Use the simulation's Python environment (tested with PyContrails 0.66.1).
For downloads, configure the [CDS API](https://cds.climate.copernicus.eu/how-to-api)
and accept the ERA5 pressure-level and single-level dataset licences.
From the repository root, run the following commands in order.

```sh
python scripts/MetDataRetrieval.py
python scripts/EI_France.py
python scripts/Contrail_Age_France.py
```

The downloader defaults to the shared weather window on January 2, 2022,
02:00–14:00 UTC inclusive. It checks both products and requests only missing
or incomplete hours. Both flights run from 02:00 to 02:46 UTC.
To check the full window without contacting CDS, run

```sh
python scripts/MetDataRetrieval.py --start "2022-01-02 02:00" --end "2022-01-02 14:00" --check-only
```

Exit code 0 means complete and 1 means missing or incomplete hours.
Remove `--check-only` to fill gaps. For a different date, change both timestamps
along with the dates in EI_France.py and the age script's `flight_date`. For other departure times, also align the
age script's flight and weather bounds and allow time for contrail evolution.
Retrieval alone does not change the simulated flight.

Hourly NetCDF files live in `scripts/metdata/`, excluded from Git. On another
device, copy that folder or run retrieval once.
Only MetDataRetrieval.py requests data from CDS. Both simulations read the
same local files and stop with a list of gaps if the required hours are
unavailable. After retrieval, run either simulation independently. Keep
EI_France.py beside Contrail_Age_France.py for the shared loader and fuel inputs.

### Import a manual CDS download offline

From the repository root, supply the actual paths to one or more local downloads.

```sh
python scripts/MetDataRetrieval.py --import-files "pressure.nc" "radiation.nc"
python scripts/MetDataRetrieval.py --check-only
```

Import mode never requests data. It writes only absent hourly files for the
selected interval and preserves originals. Use ERA5 reanalysis on the same
0.25° grid covering the flight and contrail evolution for both products.
Pressure levels 200, 225, 250 and 300 hPa require t, q, u, v, w and ciwc.
Single levels require tsr and ttr. Use hourly CDS NetCDF or ZIP containing
NetCDF. Regular GRIB files with compatible valid times require cfgrib and
ecCodes. If the check shows gaps, import the remaining product or hours.
