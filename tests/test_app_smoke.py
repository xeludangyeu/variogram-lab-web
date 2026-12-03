# -*- coding: utf-8 -*-
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class StreamlitAppSmokeTests(unittest.TestCase):
    def test_empty_workspace_renders_without_script_exceptions(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=45).run()
        self.assertEqual(len(app.exception), 0, str(app.exception))


if __name__ == "__main__":
    unittest.main()
