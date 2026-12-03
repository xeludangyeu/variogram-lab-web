# -*- coding: utf-8 -*-
import io
import unittest
import zipfile
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advanced_v5 import balanced_neighbor_search, data_quality_summary, directional_range_summary
from reporting_v5 import build_excel_workbook, build_html_report, figure_bytes


class V5DiagnosticsTests(unittest.TestCase):
    def test_balanced_xy_search_covers_sectors(self):
        coords = np.array([
            [0, 2], [np.sqrt(2), np.sqrt(2)], [2, 0], [np.sqrt(2), -np.sqrt(2)],
            [0, -2], [-np.sqrt(2), -np.sqrt(2)], [-2, 0], [-np.sqrt(2), np.sqrt(2)]
        ], dtype=float)
        ids, distances, sectors = balanced_neighbor_search(coords, np.zeros(2), k=8, radius=3.0)
        self.assertEqual(len(ids), 8)
        self.assertEqual(len(set(sectors.tolist())), 8)
        self.assertTrue(np.all(np.diff(distances) >= 0))

    def test_balanced_xyz_search_uses_octants(self):
        coords = np.array([
            [-1,-1,-1], [1,-1,-1], [-1,1,-1], [1,1,-1],
            [-1,-1,1], [1,-1,1], [-1,1,1], [1,1,1]
        ], dtype=float)
        ids, distances, sectors = balanced_neighbor_search(coords, np.zeros(3), k=8, radius=3.0)
        self.assertEqual(len(ids), 8)
        self.assertEqual(len(set(sectors.tolist())), 8)

    def test_qc_flags_outliers_without_removing_samples(self):
        coords = np.column_stack((np.arange(8.0), np.zeros(8)))
        values = np.array([1, 1.1, 0.9, 1.05, 1.0, 1.02, 0.98, 12.0])
        qc = data_quality_summary(coords, values)
        self.assertEqual(qc["samples"], 8)
        self.assertGreaterEqual(qc["iqr_outlier_count"], 1)
        self.assertEqual(qc["unique_locations"], 8)

    def test_empty_directional_summary_is_explicit(self):
        result = directional_range_summary({})
        self.assertIsNone(result["major_azimuth"])
        self.assertIsNone(result["minor_major_ratio"])
        self.assertTrue(result["table"].empty)

    def test_excel_and_html_report_export(self):
        table = pd.DataFrame({"Model": ["Spherical"], "Range": [120.0]})
        workbook = build_excel_workbook({"Model comparison": table})
        self.assertTrue(workbook.startswith(b"PK"))
        with zipfile.ZipFile(io.BytesIO(workbook)) as archive:
            self.assertIn("xl/worksheets/sheet1.xml", archive.namelist())
        fig = Figure(figsize=(3, 2))
        ax = fig.subplots()
        ax.plot([0, 1, 2], [0, 1, 0])
        png = figure_bytes(fig, "png", 120)
        self.assertTrue(png.startswith(b"\x89PNG"))
        report = build_html_report(
            {"Dataset": "Synthetic", "Samples": 8},
            {"trend.png": png},
            {"Model comparison": table}
        )
        self.assertIn(b"VARIOGRAM LAB", report)
        self.assertIn(b"data:image/png;base64", report)
        self.assertIn(b"Spherical", report)


if __name__ == "__main__":
    unittest.main()
