from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_opens():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src" / "app.py"), default_timeout=60).run()
    assert not app.exception
