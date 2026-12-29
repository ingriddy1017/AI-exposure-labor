import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from aiexposure import Spec, balance_table, bootstrap, did, dose_response, load_panel, permutation_test
from aiexposure.estimators import build_sample, fe_regression, year_effects


@pytest.fixture(scope="module")
def panel():
    return load_panel()


def statsmodels_did(d, y, weights=None, cluster="unit"):
    """Reference implementation: dummy-variable regression with cluster-robust SEs."""
    f = f"{y} ~ treat_post + C(unit) + C(year)"
    m = smf.wls(f, data=d, weights=d[weights]) if weights else smf.ols(f, data=d)
    return m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[cluster])[0]})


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
    assert simple.pct == pytest.approx(6.86, abs=0.01) and simple.pretrend_p < 0.001
    emp = did(panel, Spec())
    assert emp.pct == pytest.approx(1.94, abs=0.01) and emp.p > 0.05
    assert emp.pretrend_p == pytest.approx(0.153, abs=0.001)
    wage = did(panel, Spec(outcome="log_wage"))
    assert wage.pct == pytest.approx(-1.93, abs=0.01) and wage.hi < 0
    assert wage.pretrend_p == pytest.approx(0.847, abs=0.001)
    placebo = did(panel, Spec(estimator="twfe", placebo=True))
    assert placebo.pct == pytest.approx(6.14, abs=0.01)


def test_event_study_base_year_is_zero(panel):
    ev = did(panel, Spec()).event
    assert ev.loc[ev.year == 2022, ["beta", "lo", "hi"]].abs().sum().sum() == 0
    assert list(ev.year) == list(range(2019, 2026))


def test_ipw_sample_and_honesty_check(panel):
    u, _ = build_sample(panel, Spec())
    assert len(u) == 709 and int(u.treat.sum()) == 342
    assert (u.loc[u.treat == 1, "weight"] == 1).all()
    bal = balance_table(u)
    # 2021->22 pay growth was not used to build the weights, yet it balances
    assert abs(bal.loc["Pay growth 2021→22 (held out)", "Std. diff (weighted)"]) < 0.05


def test_treatment_definitions(panel):
    for t, share in [("tercile", 2 / 3), ("quartile", 1 / 2)]:
        u, _ = build_sample(panel, Spec(estimator="twfe", treatment=t))
        assert len(u) == pytest.approx(748 * share, abs=3)
    with pytest.raises(ValueError):
        build_sample(panel, Spec(estimator="ipw", treatment="continuous"))


def test_dose_response_shape(panel):
    dr = dose_response(panel, Spec(estimator="twfe"))
    assert list(dr["bin"]) == [1, 2, 3, 4, 5] and dr.loc[0, "beta"] == 0
    assert dr["n_units"].sum() == 748


def test_coarser_clusters_and_employment_weights_match_statsmodels(panel):
    """SOC-minor-group clustering and employment weighting reproduce the dummy-variable regression."""
    spec = Spec(cluster="minor", emp_weighted=True)
    _, d = build_sample(panel, spec)
    d["treat_post"] = d["treat"] * (d["year"] >= 2023)
    ref = statsmodels_did(d, "log_emp", "weight", cluster="minor")
    R = pd.concat([d[["treat_post"]], year_effects(d)], axis=1)
    ours = fe_regression(d, "log_emp", R, d["weight"], cluster="minor")
    assert ours.params["treat_post"] == pytest.approx(ref.params["treat_post"], rel=1e-8)
    assert ours.se["treat_post"] == pytest.approx(ref.bse["treat_post"], rel=1e-6)
    assert did(panel, spec, event_study=False).coef == pytest.approx(ref.params["treat_post"], rel=1e-8)


def test_placebo_weights_use_only_pre_2021_data(panel):
    """The placebo propensity model must not see 2021, the fake 'after' year: changing 2021 leaves it alone."""
    base = did(panel, Spec(placebo=True), event_study=False).sample["pscore"]
    shocked = panel.copy()
    shocked.loc[shocked.year == 2021, "log_emp"] += np.random.default_rng(0).normal(0, 0.3, (shocked.year == 2021).sum())
    again = did(shocked, Spec(placebo=True), event_study=False).sample["pscore"]
    assert np.allclose(base.sort_index(), again.sort_index())


def test_trend_estimator_uses_pre_period_trend_only(panel):
    """With no weights, the trend estimate equals: fit a line through the pre-2023 yearly gaps, extend it,
    and average how far each post year's gap sits from the line."""
    spec = Spec(estimator="trend")
    _, d = build_sample(panel, spec)
    gap = d.groupby(["year", "treat"])["log_emp"].mean().unstack()
    gap = gap[1.0] - gap[0.0]
    pre = gap[gap.index < 2023]
    slope, icpt = np.polyfit(pre.index, pre.values, 1)
    post = gap[gap.index >= 2023]
    by_hand = (post - (icpt + slope * post.index)).mean()
    assert did(panel, spec).coef == pytest.approx(by_hand, abs=1e-10)


def test_trend_pretest_is_about_linearity(panel):
    """The trend model's pre-test asks whether pre-period gaps depart from a straight line. Adding an exactly
    linear trend to the exposed group must leave that test (and the estimate) unchanged, while the plain
    parallel-trends test collapses."""
    spec = Spec(estimator="trend")
    before, plain_before = did(panel, spec), did(panel, Spec(estimator="twfe"))
    u, _ = build_sample(panel, spec)
    tilted = panel.copy()
    tilted["log_emp"] += np.where(tilted.unit.map(u["treat"]) == 1, 0.05 * (tilted.year - 2019), 0.0)
    after, plain_after = did(tilted, spec), did(tilted, Spec(estimator="twfe"))
    assert after.pretrend_p == pytest.approx(before.pretrend_p, rel=1e-6)
    assert after.coef == pytest.approx(before.coef, abs=1e-10)
    assert plain_after.pretrend_p < plain_before.pretrend_p or plain_before.pretrend_p < 1e-6


def test_permutation_p_is_never_zero(panel):
    p, draws = permutation_test(panel, Spec(outcome="log_wage"), n_perm=20, seed=0)
    assert p >= 1 / (len(draws) + 1)


def test_bootstrap_runs_and_is_finite(panel):
    se, draws = bootstrap(panel, Spec(), n_boot=8, seed=0)
    assert len(draws) >= 6 and np.isfinite(se) and se > 0


def test_mb3_wages_only_touch_2019_20_wages_on_the_mb3_sample(panel):
    """The MB3 option shifts 2019-20 mean wages and limits the sample to well-measured occupations; designs
    that don't use wages give the same employment answer as the official data on those occupations."""
    a = did(panel, Spec(outcome="log_emp", estimator="twfe", mb3_sample=True))
    b = did(panel, Spec(outcome="log_emp", estimator="twfe", mb3_wages=True))
    assert a.coef == pytest.approx(b.coef, abs=1e-12) and a.n_units == b.n_units == 547
    off = did(panel, Spec(outcome="log_wage", mb3_sample=True))
    mb3 = did(panel, Spec(outcome="log_wage", mb3_wages=True))
    assert off.pct == pytest.approx(-2.15, abs=0.01) and mb3.pct == pytest.approx(-2.36, abs=0.01)
    assert mb3.hi < 0 and mb3.pretrend_p > 0.10 and mb3.heldout_p > 0.10
