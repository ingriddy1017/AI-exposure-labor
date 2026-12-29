"""Smoke test: the Streamlit app renders and survives every major toggle without an exception."""
import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = "../app/streamlit_app.py"


@pytest.fixture(scope="module")
def at():
    app = st_testing.AppTest.from_file(APP, default_timeout=300).run()
    assert not app.exception, app.exception
    return app


def headline(app):
    return {m.label: m.value for m in app.metric}


def test_default_is_preferred_spec(at):
    h = headline(at)
    assert h["Effect on employment"] == "+1.9%"
    assert next(v for k, v in h.items() if k.startswith("Pre-trend")) == "Pass"


@pytest.mark.parametrize("key,value", [("estimator", "twfe"), ("estimator", "family"), ("estimator", "trend"),
                                       ("treatment", "continuous"), ("measure", "aioe_gen"),
                                       ("estimator", "ipw"), ("treatment", "quartile")])
def test_selectbox_toggles(at, key, value):
    at.selectbox(key).set_value(value).run()
    assert not at.exception, at.exception


def test_outcome_placebo_and_exclusions(at):
    at.radio("outcome").set_value("log_wage").run()
    at.toggle("placebo").set_value(True).run()
    at.multiselect("exclude").set_value(["15", "43"]).run()
    assert not at.exception, at.exception


def test_reset_restores_default(at):
    reset = next(b for b in at.button if b.label.startswith("Reset"))
    reset.click().run()
    assert not at.exception
    assert headline(at)["Effect on employment"] == "+1.9%"


def test_settings_are_written_to_the_url(at):
    assert dict(at.query_params) == {}                       # default spec -> clean URL
    at.radio("outcome").set_value("log_wage").run()
    at.selectbox("estimator").set_value("twfe").run()
    q = {k: v[0] if isinstance(v, list) else v for k, v in at.query_params.items()}   # list in older Streamlit
    assert q["y"] == "wage" and q["est"] == "twfe"


def test_url_opens_the_same_view():
    app = st_testing.AppTest.from_file(APP, default_timeout=120)
    app.query_params.update({"y": "wage", "est": "twfe", "drop": "15,99", "trim": "7"})
    app.run()
    assert not app.exception, app.exception
    assert app.radio("outcome").value == "log_wage"
    assert app.selectbox("estimator").value == "twfe"
    assert app.multiselect("exclude").value == ["15"]        # unknown codes are ignored


def test_preset_buttons(at):
    next(b for b in at.button if b.label == "Placebo test").click().run()
    assert at.toggle("placebo").value is True and not at.exception
    next(b for b in at.button if b.label == "Wage effect").click().run()
    assert at.toggle("placebo").value is False
    assert at.radio("outcome").value == "log_wage"


def test_weighting_and_clustering_controls(at):
    at.toggle("emp_weighted").set_value(True).run()
    at.selectbox("cluster").set_value("minor").run()
    at.toggle("mb3_wages").set_value(True).run()
    assert not at.exception, at.exception
    q = {k: v[0] if isinstance(v, list) else v for k, v in at.query_params.items()}
    assert q["ew"] == "1" and q["cl"] == "minor" and q["mb3"] == "1"
    next(b for b in at.button if b.label.startswith("Reset")).click().run()
    assert at.toggle("emp_weighted").value is False and at.selectbox("cluster").value == "unit"
    assert at.toggle("mb3_wages").value is False


def test_trend_placebo_says_not_testable():
    app = st_testing.AppTest.from_file(APP, default_timeout=300)
    app.query_params.update({"est": "trend", "placebo": "1"})
    app.run()
    assert not app.exception, app.exception
    assert next(v for k, v in headline(app).items() if k.startswith("Pre-trend")) == "Not testable"


def test_app_recovers_from_a_stale_package_import():
    """Streamlit Cloud re-runs the script in a process that may hold an older ``aiexposure``; simulate one that
    predates ``CLUSTERS`` and check the app reloads the package instead of failing to import."""
    import sys
    import aiexposure
    saved = aiexposure.CLUSTERS
    del aiexposure.CLUSTERS
    for n in ["aiexposure.data", "aiexposure.estimators", "aiexposure"]:
        sys.modules[n]._loaded_at = 0.0
    try:
        app = st_testing.AppTest.from_file(APP, default_timeout=300).run()
        assert not app.exception, app.exception
    finally:
        aiexposure.CLUSTERS = getattr(aiexposure, "CLUSTERS", saved)
