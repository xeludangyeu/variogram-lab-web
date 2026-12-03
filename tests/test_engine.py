# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from variogram_core import (
    read_data, prepare_xyz, default_lags, variogram, model_gamma, fit_all,
    variogram_surface, fit_manual, create_map, leave_one_out, transform_data
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "SYNTHETIC_GEOEAS_XY.DAT"


def load_xy():
    ds = read_data(str(SAMPLE))
    cols = list(ds.frame.columns)
    coords, z, stats = prepare_xyz(ds, cols[0], cols[1], cols[3])
    return ds, coords, z, stats


class DataTests(unittest.TestCase):
    def test_read_synthetic_geoeas_file(self):
        ds = read_data(str(SAMPLE))
        self.assertEqual(ds.frame.shape, (48, 4))
        self.assertEqual(ds.format, "GeoEAS/GSLIB")
        self.assertEqual(list(ds.frame.columns)[0], "Easting_m")

    def test_original_data_and_coordinates(self):
        ds, coords, z, stats = load_xy()
        self.assertEqual(len(z), 48)
        self.assertAlmostEqual(coords[0, 0], 1000.0)
        self.assertAlmostEqual(coords[0, 1], 1000.0)
        self.assertTrue(0.1 < z[0] < 0.25)
        lag, interval = default_lags(coords)
        self.assertGreater(lag, 0)
        self.assertGreater(interval, 0)
        self.assertEqual(stats["records"], 48)

    def test_transforms(self):
        a = np.array([1., 4., 9., 16.])
        np.testing.assert_allclose(transform_data(a, "sqrt"), np.sqrt(a))
        np.testing.assert_allclose(transform_data(a, "log10"), np.log10(a))
        np.testing.assert_allclose(transform_data(a, "Rank / (N+1)"), np.array([.2, .4, .6, .8]))
        self.assertTrue(np.isfinite(transform_data(a, "Normal score (rankit)")).all())
        with self.assertRaises(ValueError):
            transform_data(np.array([-1., 2.]), "log10")

    def test_csv_and_excel_inputs(self):
        with TemporaryDirectory() as folder:
            table = pd.DataFrame({"X": [1, 2, 3], "Y": [4, 5, 6], "Porosity": [9.1, 9.2, 9.5]})
            csv_path = Path(folder) / "demo.csv"
            xlsx_path = Path(folder) / "demo.xlsx"
            table.to_csv(csv_path, index=False)
            table.to_excel(xlsx_path, index=False)
            for path in (csv_path, xlsx_path):
                ds = read_data(str(path))
                self.assertEqual(ds.frame.shape, (3, 3))
                self.assertAlmostEqual(float(ds.frame.iloc[0, 2]), 9.1)

    def test_duplicates_are_averaged(self):
        ds, coords, z, stats = load_xy()
        ds.frame = pd.concat([ds.frame, ds.frame.iloc[[0]]], ignore_index=True)
        cols = list(ds.frame.columns)
        coords2, z2, stats2 = prepare_xyz(ds, cols[0], cols[1], cols[3])
        self.assertEqual(len(coords2), 48)
        self.assertEqual(stats2["duplicates_averaged"], 1)


class MathematicalTests(unittest.TestCase):
    def test_gs_effective_range(self):
        for model in ("Spherical", "Exponential", "Gaussian"):
            gamma = model_gamma(np.array([0., 1., 300.]), model, 2., 10., 300.)
            self.assertAlmostEqual(gamma[0], 0.)
            self.assertAlmostEqual(gamma[-1], 10. if model == "Spherical" else 10-8*np.exp(-3), places=4)
        lin = model_gamma(np.array([0., 1., 10.]), "Linear", 2., slope=.5)
        np.testing.assert_allclose(lin, [0, 2.5, 7.])

    def test_lag_pairs(self):
        coords = np.array([[0, 0], [1, 0], [3, 0], [5, 0], [5, 5]], dtype=float)
        z = np.array([0., 1., 2., 4., 8.])
        d = variogram(coords, z, active_lag=6, interval=2)
        self.assertEqual(len(d), 3)
        self.assertEqual(int(d.iloc[0]["pairs"]), 1)
        self.assertAlmostEqual(float(d.iloc[0]["semivariance"]), 0.5)
        self.assertEqual(int(d["pairs"].sum()), 8)

    def test_azimuth_north_from_y(self):
        coords = np.array([[0, 0], [0, 1], [0, 2], [0, 3]], dtype=float)
        z = np.array([1., 3., 2., 4.])
        ns = variogram(coords, z, active_lag=3.5, interval=1.0, azimuth=0., angle_tolerance=10.)
        ew = variogram(coords, z, active_lag=3.5, interval=1.0, azimuth=90., angle_tolerance=10.)
        self.assertEqual(int(ns["pairs"].sum()), 5)
        self.assertEqual(int(ew["pairs"].sum()), 0)

    def test_classical_and_robust(self):
        _, coords, z, _ = load_xy()
        a = variogram(coords, z, 8000, 500, estimator="Classical")
        b = variogram(coords, z, 8000, 500, estimator="Cressie-Hawkins (robust)")
        c = variogram(coords, z, 8000, 500, estimator="Dowd (robust median)")
        self.assertEqual(int(a["pairs"].sum()), int(b["pairs"].sum()))
        self.assertEqual(int(a["pairs"].sum()), int(c["pairs"].sum()))
        self.assertTrue(np.all(np.isfinite(b.loc[b.pairs > 0, "semivariance"])))
        self.assertTrue(np.all(np.isfinite(c.loc[c.pairs > 0, "semivariance"])))

    def test_anisotropy_map_symmetry(self):
        _, coords, z, _ = load_xy()
        arr, pairs, edges = variogram_surface(coords, z, 8000, 21)
        self.assertTrue(np.allclose(np.nan_to_num(arr), np.nan_to_num(np.flip(arr))))
        self.assertTrue(np.array_equal(pairs, np.flip(pairs)))

    def test_matern_effective_range_is_95_percent_sill(self):
        for model in ("Matern 3/2", "Matern 5/2"):
            gamma = model_gamma(np.array([0.0, 100.0]), model, 1.0, 11.0, 100.0)
            self.assertAlmostEqual(gamma[0], 0.0)
            self.assertAlmostEqual(gamma[1], 10.5, places=5)


class PracticalFitTests(unittest.TestCase):
    def setUp(self):
        _, self.coords, self.z, _ = load_xy()
        active, interval = default_lags(self.coords)
        self.iso = variogram(self.coords, self.z, active, interval, min_pairs=3)

    def test_autofit_returns_seven_candidate_models(self):
        fits = fit_all(self.iso)
        expected = {"Linear", "Spherical", "Exponential", "Gaussian", "Matern 3/2", "Matern 5/2", "Pure Nugget"}
        self.assertEqual(len(fits), 7)
        self.assertEqual({f.model for f in fits}, expected)
        self.assertTrue(all(np.isfinite(f.rss) for f in fits))

    def test_fit_objectives_are_sorted_and_finite(self):
        fits = fit_all(self.iso, "Theo số cặp N(h)")
        objectives = [f.objective for f in fits]
        self.assertTrue(np.isfinite(objectives).all())
        self.assertEqual(objectives, sorted(objectives))

    def test_fit_handles_truncated_lags(self):
        short = variogram(self.coords, self.z, active_lag=4000., interval=500., min_pairs=2)
        fits = fit_all(short)
        self.assertGreaterEqual(len(short), 3)
        self.assertTrue(all(np.isfinite(f.rss) for f in fits))

    def test_manual_fit(self):
        result = fit_manual(self.iso, "Spherical", 0.001, 0.02, 5000., None)
        self.assertGreater(result.rss, 0)
        with self.assertRaises(ValueError):
            fit_manual(self.iso, "Spherical", 0.2, 0.1, 5000., None)

    def test_kriging_and_cross_validation(self):
        best = fit_all(self.iso)[0]
        xx, yy, pred, sd = create_map(self.coords, self.z, best, nx=10, ny=10, neighbors=8)
        self.assertEqual(pred.shape, (10, 10))
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue(np.isfinite(sd).all())
        self.assertTrue((sd >= 0).all())
        _, _, idw, idsd = create_map(self.coords, self.z, best, nx=10, ny=10, neighbors=8, method="IDW")
        self.assertTrue(np.isfinite(idw).all())
        self.assertTrue(np.isnan(idsd).all())
        cv, metrics = leave_one_out(self.coords, self.z, best, neighbors=8)
        self.assertEqual(len(cv), 48)
        self.assertTrue(np.isfinite(metrics["RMSE"]))
        self.assertIn("Correlation", metrics)
        self.assertIn("RMS_standardized_error", metrics)

    def test_simple_kriging_and_geometric_anisotropy(self):
        bounded = next(f for f in fit_all(self.iso) if f.range_ is not None)
        xx, yy, estimate, sd = create_map(
            self.coords, self.z, bounded, nx=10, ny=10, neighbors=8,
            method="Simple Kriging", anisotropy_azimuth=35.0, anisotropy_ratio=0.6
        )
        self.assertEqual(estimate.shape, (10, 10))
        self.assertTrue(np.isfinite(estimate).all())
        self.assertTrue(np.isfinite(sd).all())
        cv, metrics = leave_one_out(
            self.coords, self.z, bounded, neighbors=8, method="Simple Kriging",
            anisotropy_azimuth=35.0, anisotropy_ratio=0.6
        )
        self.assertEqual(len(cv), 48)
        self.assertGreater(metrics["Standardized_n"], 0)


if __name__ == "__main__":
    unittest.main()
