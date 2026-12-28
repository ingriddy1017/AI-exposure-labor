import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from aiexposure import Spec, balance_table, did, dose_response, load_panel
from aiexposure.estimators import build_sample, fe_regression, year_effects


@pytest.fixture(scope="module")
def panel():
    return load_panel()


def statsmodels_did(d, y, weights=None):
    """Reference implementation: dummy-variable regression with occupation-clustered SEs."""
    f = f"{y} ~ treat_post + C(unit) + C(year)"
    m = smf.wls(f, data=d, weights=d[weights]) if weights else smf.ols(f, data=d)
    return m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["unit"])[0]})


@pytest.mark.parametrize("estimator,outcome", [("twfe", "log_emp"), ("twfe", "log_wage"),
                                               ("ipw", "log_emp"), ("ipw", "log_wage")])
def test_fe_regression_matches_statsmodels(panel, estimator, outcome):
    spec = Spec(estimator=estimator, outcome=outcome)
    _, d = build_sample(panel, spec)
    d["treat_post"] = d["treat"] * (d["year"] >= 2023)
    ref = statsmodels_did(d, outcome, "weight" if estimator == "ipw" else None)
    R = pd.concat([d[["treat_post"]], year_effects(d)], axis=1)
    ours = fe_regression(d, outcome, R, d["weight"] if estimator == "ipw" else None)
    assert ours.params["treat_post"] == pytest.approx(ref.params["treat_post"], rel=1e-8)
    assert ours.se["treat_post"] == pytest.approx(ref.bse["treat_post"], rel=1e-6)
    assert ours.pvalue("treat_post") == pytest.approx(ref.pvalues["treat_post"], rel=1e-5, abs=1e-12)


def test_did_by_hand_equals_regression(panel):
    """With a balanced panel and no weights, TWFE DiD equals the 2x2 difference in mean changes."""
    spec = Spec(estimator="twfe")
    _, d = build_sample(panel, spec)
    m = d.assign(post=d.year >= 2023).groupby(["treat", "post"])["log_emp"].mean()
    by_hand = (m[1, True] - m[1, False]) - (m[0, True] - m[0, False])
    assert did(panel, spec).coef == pytest.approx(by_hand, abs=1e-10)


def test_headline_results(panel):
    """The published numbers (README / report) are what the code produces."""
    simple = did(panel, Spec(estimator="twfe"))
    assert simple.pct == pytest.approx(6.64, abs=0.01) and simple.pretrend_p < 0.001
    emp = did(panel, Spec())
    assert emp.pct == pytest.approx(1.59, abs=0.01) and emp.p > 0.05
    assert emp.pretrend_p == pytest.approx(0.184, abs=0.001)
    wage = did(panel, Spec(outcome="log_wage"))
    assert wage.pct == pytest.approx(-1.92, abs=0.01) and wage.hi < 0
    assert wage.pretrend_p == pytest.approx(0.854, abs=0.001)
    placebo = did(panel, Spec(estimator="twfe", placebo=True))
    assert placebo.pct == pytest.approx(6.13, abs=0.01)


def test_event_study_base_year_is_zero(panel):
    ev = did(panel, Spec()).event
    assert ev.loc[ev.year == 2022, ["beta", "lo", "hi"]].abs().sum().sum() == 0
    assert list(ev.year) == list(range(2019, 2026))


def test_ipw_sample_and_honesty_check(panel):
    u, _ = build_sample(panel, Spec())
    assert len(u) == 697 and int(u.treat.sum()) == 336
    assert (u.loc[u.treat == 1, "weight"] == 1).all()
    bal = balance_table(u)
    # 2021->22 pay growth was not used to build the weights, yet it balances
    assert abs(bal.loc["Pay growth 2021→22 (held out)", "Std. diff (weighted)"]) < 0.05


def test_treatment_definitions(panel):
    for t, share in [("tercile", 2 / 3), ("quartile", 1 / 2)]:
        u, _ = build_sample(panel, Spec(estimator="twfe", treatment=t))
        assert len(u) == pytest.approx(736 * share, abs=3)
    with pytest.raises(ValueError):
        build_sample(panel, Spec(estimator="ipw", treatment="continuous"))


def test_dose_response_shape(panel):
    dr = dose_response(panel, Spec(estimator="twfe"))
    assert list(dr["bin"]) == [1, 2, 3, 4, 5] and dr.loc[0, "beta"] == 0
    assert dr["n_units"].sum() == 736
