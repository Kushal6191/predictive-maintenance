from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


def test_app_runs_headless_with_the_recall_target_policy():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    df = at.dataframe[0].value
    assert len(df) == 8 and "Test recall" in df.columns
    assert at.slider[0].value == 0.9


def test_app_switches_to_the_cost_policy_and_responds_to_the_slider():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio[0].set_value("Minimum cost").run()
    assert not at.exception
    low = at.dataframe[0].value["Test recall"].mean()
    at.slider[0].set_value(1.0).run()
    cheap_miss = at.dataframe[0].value["Test recall"].mean()
    at.slider[0].set_value(200.0).run()
    dear_miss = at.dataframe[0].value["Test recall"].mean()
    assert not at.exception
    assert dear_miss >= cheap_miss
    assert low > 0
