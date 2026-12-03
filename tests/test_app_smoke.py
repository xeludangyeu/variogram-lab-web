# -*- coding: utf-8 -*-
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class StreamlitAppSmokeTests(unittest.TestCase):
    def test_empty_workspace_renders_without_script_exceptions(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=45).run()
        self.assertEqual(len(app.exception), 0, str(app.exception))

    def test_qc_reads_values_as_a_session_state_key_not_mapping_method(self):
        source = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
        self.assertNotRegex(source, r"st\\.session_state\\.values\\b")

    def test_data_quality_summary_validates_numeric_arrays(self):
        import numpy as np
        from advanced_v5 import data_quality_summary

        coords = np.column_stack((np.arange(6, dtype=float), np.zeros(6)))
        values = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 10.0])
        summary = data_quality_summary(coords, values)
        self.assertEqual(summary["samples"], 6)
        self.assertEqual(summary["unique_locations"], 6)
        self.assertGreaterEqual(summary["iqr_outlier_count"], 1)

        with self.assertRaisesRegex(ValueError, "mảng tọa độ"):
            data_quality_summary(coords, "not numeric")


if __name__ == "__main__":
    unittest.main()
