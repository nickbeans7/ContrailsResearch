"""Exercise retrieval and offline reuse with small local NetCDF files."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import Contrail_Age_France as age
import EI_France as ei
import MetDataRetrieval as retrieval


def write_hours(product, times):
    for hour in times:
        coords = dict(time=[hour], level=product.pressure_levels,
                      latitude=[44., 45.], longitude=[-2., -1.])
        shape = tuple(map(len, coords.values()))
        data = {name: (list(coords), np.ones(shape)) for name in product.variable_shortnames}
        xr.Dataset(data, coords=coords).to_netcdf(product.create_cachepath(hour))


class TestRetrieval(unittest.TestCase):
    def test_reuse_and_fill_one_gap(self):
        start, end = map(retrieval.utc_hour, (retrieval.START, retrieval.END))
        with (
            TemporaryDirectory() as root,
            patch.object(retrieval, "CACHE_DIR", Path(root)),
            patch.object(ei, "cache_dir", Path(root)),
            patch.object(
                retrieval.ERA5, "download_dataset", autospec=True, side_effect=write_hours
            ) as download,
        ):
            self.assertTrue(retrieval.retrieve(start, end))
            self.assertEqual(download.call_count, 2)
            self.assertEqual(len(list(Path(root).glob("*.nc"))), 26)
            download.reset_mock()
            self.assertTrue(retrieval.retrieve(start, end))
            met, rad = ei.load_local_weather((retrieval.START, retrieval.END))
            for product in (met, rad):
                self.assertEqual(product.data.sizes["time"], 13)
                product.data.close()
            met, rad = age.load_weather(age.flight_date)
            for product in (met, rad):
                self.assertEqual(product.data.sizes["time"], 13)
                product.data.close()
            next(Path(root).glob("*-05-era5sl*.nc")).unlink()
            self.assertFalse(retrieval.retrieve(start, end, check_only=True))
            for run in (ei.run_fuel_batch, age.run_fuel_batch):
                with self.assertRaisesRegex(FileNotFoundError, "MetDataRetrieval.py"):
                    run()
            download.assert_not_called()
            self.assertTrue(retrieval.retrieve(start, end))
            download.assert_called_once()
            self.assertEqual(len(download.call_args.args[1]), 1)
