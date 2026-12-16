"""Offline checks for France lifetime reporting without ERA5 or CoCiP runs."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import Contrail_Age_France as age
import EI_France as ei
from Contrail_Age_France import summarize_age


class TestContrailAge(unittest.TestCase):
    def setUp(self):
        self.output = pd.DataFrame({
            "contrail_age": pd.to_timedelta([0, 0, 0], unit="m"),
            "ef": [0, 0, 0],
            "rhi": [0.8, 1.0, 1.2],
            "sac": [0, 1, 1],
            "persistent_1": [0, 0, 0],
        })
        self.sac = pd.DataFrame({
            "persistent_1": [1, 1],
            "rhi_1": [1.0, 1.2],
            "iwc_1": [1e-5, 2e-5],
            "n_ice_per_m_0": [100, 200],
            "n_ice_per_m_1": [50, 100],
            "f_surv": [0.5, 0.5],
        })

    def test_no_formation(self):
        self.output["sac"] = 0
        row = summarize_age(self.output, pd.DataFrame())
        self.assertEqual(row["Status"], "No waypoints met SAC")
        self.assertTrue(pd.isna(row["Mean contrail age (h)"]))
        self.assertTrue(pd.isna(row["Mean ice survival fraction"]))

    def test_wake_loss(self):
        self.sac["persistent_1"] = 0
        row = summarize_age(self.output, self.sac)
        self.assertIn("No initial persistence", row["Status"])
        self.assertTrue(pd.isna(row["Mean contrail age (h)"]))

    def test_empty_evolution_preserves_wake_results(self):
        row = summarize_age(self.output, self.sac)
        self.assertEqual(row["Initially persistent waypoints"], 2)
        self.assertEqual(row["Positive-age waypoints"], 0)
        self.assertTrue(pd.isna(row["Mean contrail age (h)"]))
        self.assertAlmostEqual(row["Mean post-wake RHi (%)"], 110)
        self.assertEqual(row["Mean post-wake ice (particles/m)"], 75)

    def test_positive_ages_only(self):
        self.output["contrail_age"] = pd.to_timedelta([0, 30, 90], unit="m")
        row = summarize_age(self.output, self.sac)
        self.assertEqual(row["Mean contrail age (h)"], 1)
        self.assertEqual(row["Maximum contrail age (h)"], 1.5)
        self.assertEqual(row["Positive-age waypoints"], 2)

    def test_missing_age_is_invalid(self):
        self.output.loc[0, "contrail_age"] = pd.NaT
        row = summarize_age(self.output, self.sac)
        self.assertTrue(pd.isna(row["Mean contrail age (h)"]))
        self.assertIn("contrail_age at waypoints 0", row["Missing values"])
        self.assertIn("Incomplete", row["Status"])

    def test_missing_endpoint_sac_and_age(self):
        self.output["waypoint"] = [5, 6, 7]
        self.output.loc[2, "sac"] = float("nan")
        self.output["contrail_age"] = pd.to_timedelta([0, 30, None], unit="m")
        row = summarize_age(self.output, self.sac.iloc[:1])
        self.assertEqual(row["Mean contrail age (h)"], 0.5)
        self.assertIn("sac at waypoints 7", row["Missing values"])

    def test_missing_ef_does_not_discard_age(self):
        self.output.loc[1, "ef"] = float("nan")
        self.output.loc[1, "contrail_age"] = pd.Timedelta(hours=1)
        row = summarize_age(self.output, self.sac)
        self.assertEqual(row["Mean contrail age (h)"], 1)
        self.assertIn("ef at waypoints", row["Missing values"])

    def test_missing_interior_sac(self):
        self.output.loc[1, "sac"] = float("nan")
        self.output.loc[2, "contrail_age"] = pd.Timedelta(hours=1)
        row = summarize_age(self.output, self.sac.iloc[:1])
        self.assertTrue(pd.isna(row["Mean contrail age (h)"]))
        self.assertIn("Incomplete", row["Status"])


class TestDailyBatch(unittest.TestCase):
    @patch.object(ei.ERA5, "download_dataset", side_effect=AssertionError("CDS attempted"))
    def test_missing_cache_reports_both_products(self, download):
        with TemporaryDirectory() as root, patch.object(ei, "cache_dir", Path(root)):
            with self.assertRaises(FileNotFoundError) as caught:
                age.load_weather("2022-10-02")
            message = str(caught.exception)
            self.assertEqual(message.count("Meteorology:"), 13)
            self.assertEqual(message.count("Radiation:"), 13)
            download.assert_not_called()

    @patch.object(ei.ERA5, "is_datafile_cached", return_value=True)
    def test_weather_window_and_cache(self, cached):
        with TemporaryDirectory() as root, patch.object(ei, "cache_dir", Path(root) / "metdata"):
            with patch.object(ei.ERA5, "open_metdataset", autospec=True) as opened:
                age.load_weather("2022-10-02")
                self.assertEqual(opened.call_count, 2)
                met, rad = [call.args[0] for call in opened.call_args_list]
                self.assertIs(met.cachestore, rad.cachestore)
                paths = set()
                for product in (met, rad):
                    self.assertEqual(len(product.timesteps), 13)
                    self.assertEqual(product.timesteps[0], pd.Timestamp("2022-10-02 02:00"))
                    self.assertEqual(product.timesteps[-1], pd.Timestamp("2022-10-02 14:00"))
                    path = Path(product.create_cachepath(product.timesteps[0]))
                    self.assertEqual(path.parent, ei.cache_dir)
                    paths.add(path)
                self.assertEqual(len(paths), 2)

    def test_checkpoint_keeps_previous_dates(self):
        with TemporaryDirectory() as root, patch.object(age, "results_path", Path(root) / "ages.csv"):
            for day in ("02", "08", "08"):
                date = f"2022-10-{day}"
                age.save_results(pd.DataFrame({"date": [date]}), date)
            self.assertEqual(len(list(Path(root).glob("*.csv"))), 3)
            first = Path(root) / "ages_2022-10-02.csv"
            self.assertEqual(pd.read_csv(first).date.tolist(), ["2022-10-02"])
            self.assertEqual(pd.read_csv(age.results_path).date.tolist(), ["2022-10-08"])
