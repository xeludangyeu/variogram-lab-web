# -*- coding: utf-8 -*-
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class StreamlitAppSmokeTests(unittest.TestCase):
    def test_empty_workspace_renders_without_script_exceptions(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=45).run()
        self.assertEqual(len(app.exception), 0, str(app.exception))


    def test_xyz_neighborhood_ellipsoid_showlegend_uses_native_bool(self):
        import numpy as np
        import plotly.graph_objects as go

        source = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
        self.assertIn(
            "show_ellipsoid_legend = bool(np.isclose(latitude, -np.pi / 2))",
            source,
        )
        self.assertIn("showlegend=show_ellipsoid_legend", source)

        for latitude in np.linspace(-np.pi / 2, np.pi / 2, 7):
            show_legend = bool(np.isclose(latitude, -np.pi / 2))
            trace = go.Scatter3d(
                x=[0.0, 1.0], y=[0.0, 1.0], z=[0.0, 1.0],
                mode="lines",
                name="Search ellipsoid" if show_legend else None,
                showlegend=show_legend,
                line=dict(color="rgba(210,139,50,.75)", width=2, dash="dash"),
                hoverinfo="skip",
            )
            self.assertIs(type(trace.showlegend), bool)

    def test_qc_reads_values_as_a_session_state_key_not_mapping_method(self):
        source = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
        self.assertNotIn("st.session_state.values", source)

    def test_qc_histogram_uses_plotly_automatic_binning(self):
        import plotly.graph_objects as go

        source = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
        self.assertNotIn("nbinsx='auto'", source)
        self.assertNotIn('nbinsx="auto"', source)
        # Omitting nbinsx lets Plotly choose a valid automatic bin size.
        figure = go.Figure(go.Histogram(x=[1.0, 2.0, 2.0, 3.0]))
        self.assertEqual(len(figure.data), 1)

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
