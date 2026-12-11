"""Smoke tests for app/streamlit_app.py, run headless with Streamlit's AppTest."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def app():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def test_tabs_render(app):
    assert app.title[0].value == "battbench"
    assert [t.label for t in app.tabs] == ["Explore", "Try it", "About"]
    about = " ".join(m.value for m in app.tabs[2].markdown)
    assert "https://github.com/Hasara-V/battbench" in about and "P. V. H. Wilfred" in about


@pytest.mark.parametrize("dataset,cell", [("NASA", "B0006"), ("Oxford", "Cell7")])
def test_explore_every_dataset(app, dataset, cell):
    app.tabs[0].radio[0].set_value(dataset).run()
    app.tabs[0].selectbox[0].set_value(cell).run()
    assert not app.exception, app.exception
    table = app.tabs[0].dataframe[0].value
    assert list(table["model"]) == ["Fixed RF", "v2 +L_mono"]


@pytest.mark.parametrize("sample,n_warn_min", [
    ("B0018 full history (132 charges, with rest time)", 1),
    ("B0005 single charge (cycle 80, no rest time)", 1),
])
def test_try_samples(app, sample, n_warn_min):
    app.tabs[1].radio[0].set_value(sample).run()
    assert not app.exception, app.exception
    tab = app.tabs[1]
    assert "training" in tab.info[0].value
    assert len(tab.warning) >= n_warn_min
    assert len(tab.dataframe) == 1


def _spec(tab):
    import json
    return json.dumps([c.proto.spec for c in tab.get("arrow_vega_lite_chart")] or
                      [str(c.proto) for c in tab.get("vega_lite_chart")])


def test_try_single_charge_details(app):
    app.tabs[1].radio[0].set_value("B0005 single charge (cycle 80, no rest time)").run()
    tab = app.tabs[1]
    assert tab.metric[2].value == "Quick estimate"
    assert "less accurate" in tab.metric[2].proto.help
    spec = _spec(tab)
    assert "errorbar" in spec and "Measured (sample cell, in training data)" in spec


def test_try_full_history_details(app):
    app.tabs[1].radio[0].set_value("B0018 full history (132 charges, with rest time)").run()
    tab = app.tabs[1]
    assert tab.metric[2].value == "30-cycle RF"
    table = tab.dataframe[0].value
    table = getattr(table, "data", table)
    first = table[table["cycle"] == 1].iloc[0]
    assert (first.drop(["cycle", "predicts_cycle"]) == "—").all()
    assert (table[table["cycle"] > 1]["model used"] != "—").all()
    assert any("no prediction for that cycle" in c.value for c in tab.caption)
    spec = _spec(tab)
    assert "Measured (sample cell, in training data)" in spec and "errorbar" not in spec
