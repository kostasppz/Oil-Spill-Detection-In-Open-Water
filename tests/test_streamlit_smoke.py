"""Minimal application smoke test using Streamlit's testing API."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


PAGES = (
    "Detect Oil Spill",
    "Scan History",
    "Project Overview",
    "Model Architectures",
    "Training Results",
    "Model Comparison",
    "About & Limitations",
)


@pytest.mark.parametrize("page", PAGES)
def test_page_starts_without_exception(page):
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=60).run()
    app.radio[0].set_value(page).run()
    assert not app.exception
