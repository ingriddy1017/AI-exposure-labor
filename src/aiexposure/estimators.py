"""Difference-in-differences estimators for the occupation panel.

Everything runs through :func:`fe_regression`, a weighted two-way fixed-effects regression that
absorbs occupation effects by within-occupation demeaning and clusters standard errors by occupation.
Its point estimates and CR1 cluster-robust standard errors match a dummy-variable regression in
``statsmodels`` exactly (see ``tests/test_estimators.py``), but it is fast enough to re-run
interactively and inside permutation tests.

Weights must be constant within occupation (IPW weights are occupation-level), which is what makes
simple unweighted demeaning valid under Frisch-Waugh-Lovell.

Analytic standard errors treat the IPW weights as known. :func:`bootstrap` resamples occupations and
re-estimates the whole design, propensity model included, for intervals that carry that uncertainty too.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

YEARS = list(range(2019, 2026))
BASE_YEAR = 2022            # last May survey before ChatGPT (released Nov 30, 2022)


# ── core regression ─────────────────────────────────────────────────────────────────────────────
@dataclass
class FEResult:
    params: pd.Series
    vcov: pd.DataFrame
    n_obs: int
    n_clusters: int

    @property
    def se(self) -> pd.Series:
        # clip rounding-level negatives on nuisance columns (e.g. -1e-20) before the square root
        return pd.Series(np.sqrt(np.clip(np.diag(self.vcov), 0, None)), index=self.params.index)

    def ci(self, name: str, level: float = 0.95) -> tuple[float, float]:
        z = stats.norm.ppf(0.5 + level / 2)
        return self.params[name] - z * self.se[name], self.params[name] + z * self.se[name]

    def pvalue(self, name: str) -> float:
        return float(2 * stats.norm.sf(abs(self.params[name] / self.se[name])))

    def wald_pvalue(self, names: list[str]) -> float:
        """Joint test that all ``names`` are zero (chi-squared, cluster-robust)."""
        b = self.params[names].values
        V = self.vcov.loc[names, names].values
        return float(stats.chi2.sf(b @ np.linalg.solve(V, b), len(names)))


def fe_regression(d: pd.DataFrame, y: str, regressors: pd.DataFrame, weights: pd.Series | None = None,
                  unit: str = "unit", cluster: str | None = None) -> FEResult:
    """WLS of ``y`` on ``regressors`` with occupation fixed effects absorbed; cluster-robust SEs.

    ``regressors`` must share ``d``'s index and should already contain any time effects. Standard errors are
    clustered by ``cluster`` (a column of ``d``), by default the occupation itself; clusters must nest
    occupations, as SOC minor groups do."""
    w = np.ones(len(d)) if weights is None else np.asarray(weights, dtype=float)
    groups = d[unit].values
    R = regressors.astype(float)
    Y = d[y].astype(float)
    # within-occupation demeaning (valid for occupation-constant weights)
    R_dm = R - R.groupby(groups).transform("mean")
    Y_dm = Y - Y.groupby(groups).transform("mean")
    sw = np.sqrt(w)
    # drop columns that are absorbed by the fixed effects or collinear with earlier columns
    # (in-order QR: regressors of interest come first, so only nuisance columns are ever dropped)
    Xw_all = R_dm.values * sw[:, None]
    diag = np.abs(np.diag(np.linalg.qr(Xw_all, mode="r"))) if Xw_all.shape[1] else np.array([])
    keep = diag > 1e-8 * max(diag.max(), 1e-300) * np.sqrt(len(d))
    R_dm = R_dm.loc[:, keep]
    X, yv = R_dm.values, Y_dm.values
    Xw, yw = X * sw[:, None], yv * sw
    bread = np.linalg.inv(Xw.T @ Xw)
    beta = bread @ Xw.T @ yw
    u = yw - Xw @ beta
    n_units = len(np.unique(groups))
    codes = pd.factorize(d[cluster].values if cluster else groups)[0]
    G = codes.max() + 1
    scores = np.zeros((G, X.shape[1]))
    np.add.at(scores, codes, Xw * u[:, None])
    N, K = len(d), X.shape[1] + n_units                  # K counts the absorbed occupation effects
    V = bread @ (scores.T @ scores) @ bread * (G / (G - 1)) * ((N - 1) / (N - K))
    cols = R_dm.columns
    return FEResult(pd.Series(beta, index=cols), pd.DataFrame(V, index=cols, columns=cols), N, G)


def year_effects(d: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Year dummies (base 2022), or group-by-year dummies if ``by`` names a column."""
    if by is None:
        return pd.DataFrame({f"yr{k}": (d["year"] == k).astype(float) for k in YEARS if k != BASE_YEAR},
                            index=d.index)
    cols = {}
    for g in sorted(d[by].unique()):
        in_g = d[by] == g
        for k in YEARS:
            if k != BASE_YEAR:
                cols[f"yr{k}_{g}"] = (in_g & (d["year"] == k)).astype(float)
    return pd.DataFrame(cols, index=d.index)


# ── specification ───────────────────────────────────────────────────────────────────────────────
OUTCOMES = {"log_emp": "Employment", "log_wage": "Mean annual wage", "log_wage_median": "Median annual wage"}
MEASURES = {"aioe_lm": "Language-model AIOE (2023)", "aioe_gen": "General AIOE (2021)"}
TREATMENTS = {"median": "Above vs. below median", "tercile": "Top vs. bottom third",
              "quartile": "Top vs. bottom quarter", "continuous": "Continuous score (per 1 SD)"}
ESTIMATORS = {"ipw": "IPW-reweighted DiD", "twfe": "Two-way fixed effects DiD",
              "family": "DiD with job-family × year effects", "trend": "DiD with exposure-group linear trend"}
CLUSTERS = {"unit": "Occupation", "minor": "SOC minor group (about 100 groups)"}
PS_COVARIATES = {"pay_level": "2019 pay level (and its square)", "size": "2019 employment",
                 "emp_growth": "Employment growth 2019→21", "pay_growth": "Pay growth 2019→21"}


@dataclass(frozen=True)
class Spec:
    outcome: str = "log_emp"
    measure: str = "aioe_lm"
    treatment: str = "median"
    estimator: str = "ipw"
    post_start: int = 2023                         # first post-treatment May survey
    exclude_majors: tuple[str, ...] = ()           # SOC major groups to drop, e.g. ("15",)
    trim: float = 0.05                             # drop units with propensity outside [trim, 1 - trim]
    cap: float | None = None                       # cap control weights at this quantile, e.g. 0.99
    ps_covariates: tuple[str, ...] = ("pay_level", "size", "emp_growth", "pay_growth")
    placebo: bool = False                          # pretend treatment began in 2021, use 2019-2022 only
    balanced_outcome: bool = True                  # keep only units with the outcome in all 7 years
    emp_weighted: bool = False                     # weight occupations by 2019 employment (workers, not jobs titles)
    cluster: str = "unit"                          # "unit" (occupation) or "minor" (SOC minor group)
    mb3_wages: bool = False                        # 2019-20 mean wages on BLS's post-2021 (MB3) method
    mb3_sample: bool = False                       # official data, but only occupations the MB3 check covers

    def label(self) -> str:
        return f"{ESTIMATORS[self.estimator]} · {OUTCOMES[self.outcome]} · {TREATMENTS[self.treatment]}"


@dataclass
class DiDResult:
    spec: Spec
    coef: float
    se: float
    lo: float
    hi: float
    p: float
    n_obs: int
    n_units: int
    n_treated: int
    n_control: int
    event: pd.DataFrame = field(repr=False)     # year, beta, lo, hi (base year = 0)
    pretrend_p: float = np.nan
    pretrend_slope: float = np.nan
    sample: pd.DataFrame = field(default=None, repr=False)   # unit-level: treat, score, pscore, weight
    heldout_p: float = np.nan        # IPW: test of the 2021 gap alone, the one pre-period change not matched on
    trend_line: pd.DataFrame = field(default=None, repr=False)   # trend estimator: pre-period line, extended

    @property
    def pct(self) -> float:
        """Effect in percent (exp(b) - 1) for binary treatments; per-SD percent for continuous."""
        return 100 * (np.exp(self.coef) - 1)

    @property
    def pct_ci(self) -> tuple[float, float]:
        return 100 * (np.exp(self.lo) - 1), 100 * (np.exp(self.hi) - 1)


# ── sample construction ─────────────────────────────────────────────────────────────────────────
def unit_frame(panel: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """One row per occupation with treatment status and pre-period covariates for the given spec."""
    p = panel[panel[spec.measure].notna() & ~panel["major"].isin(spec.exclude_majors)]
    u = p.groupby("unit").agg(title=("title", "first"), major=("major", "first"),
                              major_name=("major_name", "first"), score=(spec.measure, "first"))
    # treatment groups are defined on the full scored sample so excluding families doesn't move the cutoffs
    full = panel[panel[spec.measure].notna()].groupby("unit")[spec.measure].first()
    if spec.treatment == "continuous":
        u["treat"] = (u["score"] - full.mean()) / full.std()
    else:
        lo_q, hi_q = {"median": (0.5, 0.5), "tercile": (1 / 3, 2 / 3), "quartile": (0.25, 0.75)}[spec.treatment]
        lo_cut, hi_cut = full.quantile(lo_q), full.quantile(hi_q)
        u["treat"] = np.where(u["score"] > hi_cut, 1.0, np.where(u["score"] <= lo_cut, 0.0, np.nan))
        u = u.dropna(subset=["treat"])
    w = p.pivot(index="unit", columns="year", values="log_wage")
    e = p.pivot(index="unit", columns="year", values="log_emp")
    u["lw19"], u["le19"] = w[2019], e[2019]
    u["g1921"], u["wg1921"] = e[2021] - e[2019], w[2021] - w[2019]
    u["g2122"], u["wg2122"] = e[2022] - e[2021], w[2022] - w[2021]   # held out: honesty check
    u["g1920"], u["wg1920"] = e[2020] - e[2019], w[2020] - w[2019]   # placebo design: growth before the fake date
    u["emp19"] = np.exp(u["le19"])
    return u


def propensity_weights(u: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """Logit propensity of treatment on pre-period covariates; ATT weights p/(1-p) for controls.

    Units outside [trim, 1 - trim] are dropped; control weights are optionally capped at a quantile.

    The covariates must predate the treatment date being tested. For the real release that means growth
    over 2019-21 (2021-22 is held out as a check). For the 2021 placebo, growth over 2019-21 would reach
    into the fake "after" period and force the placebo toward zero by construction, so the placebo
    matches on 2019-20 growth instead."""
    growth = ["g1920", "wg1920"] if spec.placebo else ["g1921", "wg1921", "g2122", "wg2122"]
    u = u.dropna(subset=["lw19", "le19", *growth]).copy()
    u["lw19_sq"] = u["lw19"] ** 2
    cols = {"pay_level": ["lw19", "lw19_sq"], "size": ["le19"],
            "emp_growth": ["g1920" if spec.placebo else "g1921"],
            "pay_growth": ["wg1920" if spec.placebo else "wg1921"]}
    X = sm.add_constant(u[[c for k in spec.ps_covariates for c in cols[k]]])
    u["pscore"] = sm.Logit(u["treat"], X).fit(disp=0).predict(X)
    u = u[(u["pscore"] > spec.trim) & (u["pscore"] < 1 - spec.trim)].copy()
    u["weight"] = np.where(u["treat"] == 1, 1.0, u["pscore"] / (1 - u["pscore"]))
    if spec.cap is not None:
        ctrl = u["treat"] == 0
        u.loc[ctrl, "weight"] = u.loc[ctrl, "weight"].clip(upper=u.loc[ctrl, "weight"].quantile(spec.cap))
    return u


def build_sample(panel: pd.DataFrame, spec: Spec, assignment: pd.Series | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (unit frame, panel rows) for a spec. ``assignment`` overrides treatment (permutation tests)."""
    if spec.estimator == "ipw" and spec.treatment == "continuous":
        raise ValueError("IPW needs a binary treatment; choose a median, tercile or quartile split.")
    if spec.mb3_sample and not spec.mb3_wages:
        panel = panel[panel["mb3_sample"]]
    if spec.mb3_wages:
        if "mb3_adj" not in panel:
            raise ValueError("The MB3 wage adjustment is missing; run scripts/build_panel.py.")
        # mean wages (outcome and propensity covariates) move to the MB3 basis, and the sample is limited to
        # occupations where that is measured reliably, so no occupation mixes methods
        panel = panel[panel["mb3_sample"]].assign(log_wage=lambda p: p["log_wage"] + p["mb3_adj"])
    u = unit_frame(panel, spec)
    if assignment is not None:
        u["treat"] = assignment.reindex(u.index)
    if spec.estimator == "ipw":
        u = propensity_weights(u, spec)
    else:
        u["weight"] = 1.0
    if spec.emp_weighted:
        u = u.dropna(subset=["emp19"])
        u["weight"] = u["weight"] * u["emp19"]
    d = panel[panel["unit"].isin(u.index)].copy()
    d = d.dropna(subset=[spec.outcome])
    if spec.balanced_outcome:
        d = d[d.groupby("unit")[spec.outcome].transform("count") == len(YEARS)]
    if spec.placebo:
        d = d[d["year"] <= BASE_YEAR]
    d["treat"] = d["unit"].map(u["treat"])
    d["weight"] = d["unit"].map(u["weight"])
    d["major"] = d["unit"].map(u["major"])
    d["minor"] = d["unit"].str[:5]                    # SOC minor group, e.g. "15-12"
    return u[u.index.isin(d["unit"])], d


def _controls(d: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    if spec.estimator == "family":
        return year_effects(d, by="major")
    return year_effects(d)


# ── estimators ──────────────────────────────────────────────────────────────────────────────────
def did(panel: pd.DataFrame, spec: Spec = Spec(), assignment: pd.Series | None = None,
        event_study: bool = True) -> DiDResult:
    """Pooled DiD (treat × post) plus, optionally, the event study for one specification."""
    u, d = build_sample(panel, spec, assignment)
    post_start = _post_start(spec)
    weights = _weights(d, spec)
    cl = _cluster(spec)
    if spec.estimator == "trend":
        coef, se, n_obs, n_cl = _trend_effect(d, spec, weights, post_start)
    else:
        R = pd.concat([pd.DataFrame({"treat_post": d["treat"] * (d["year"] >= post_start)}, index=d.index),
                       _controls(d, spec)], axis=1)
        res = fe_regression(d, spec.outcome, R, weights, cluster=cl)
        coef, se, n_obs, n_cl = res.params["treat_post"], res.se["treat_post"], res.n_obs, res.n_clusters
    z = stats.norm.ppf(0.975)
    binary = spec.treatment != "continuous"
    out = DiDResult(spec, coef, se, coef - z * se, coef + z * se, float(2 * stats.norm.sf(abs(coef / se))),
                    n_obs, d["unit"].nunique(),
                    int((u["treat"] > 0).sum()) if binary else len(u),
                    int((u["treat"] == 0).sum()) if binary else 0,
                    event=pd.DataFrame(), sample=u)
    if event_study:
        out.event, out.pretrend_p, out.pretrend_slope, out.heldout_p = _event_study(d, spec, weights)
        if spec.estimator == "trend":
            pre = out.event[out.event["year"] < post_start]
            slope, icpt = np.polyfit(pre["year"], pre["beta"], 1)
            out.trend_line = pd.DataFrame({"year": out.event["year"], "fitted": icpt + slope * out.event["year"]})
    return out


def _post_start(spec: Spec) -> int:
    return 2021 if spec.placebo else spec.post_start


def _weights(d: pd.DataFrame, spec: Spec) -> pd.Series | None:
    return d["weight"] if (spec.estimator == "ipw" or spec.emp_weighted) else None


def _cluster(spec: Spec) -> str | None:
    return "minor" if spec.cluster == "minor" else None


def _trend_effect(d: pd.DataFrame, spec: Spec, weights, post_start: int):
    """Linear-trend DiD with the trend fitted on the pre-period only.

    Each post year gets its own treat x year dummy, so the exposure-group trend is identified only from
    years before ``post_start``; the effect is the average post-year gap from that extended line.
    (Fitting one trend over all years, alongside a single post dummy, would let post-period effects bend
    the trend.)"""
    post = {f"tp{k}": d["treat"] * (d["year"] == k) for k in sorted(d["year"].unique()) if k >= post_start}
    R = pd.concat([pd.DataFrame(post, index=d.index),
                   pd.DataFrame({"treat_trend": d["treat"] * (d["year"] - 2019)}, index=d.index),
                   year_effects(d)], axis=1)
    res = fe_regression(d, spec.outcome, R, weights, cluster=_cluster(spec))
    names = list(post)
    a = np.full(len(names), 1 / len(names))
    coef = float(a @ res.params[names].values)
    se = float(np.sqrt(a @ res.vcov.loc[names, names].values @ a))
    return coef, se, res.n_obs, res.n_clusters


def _event_study(d: pd.DataFrame, spec: Spec, weights) -> tuple[pd.DataFrame, float, float, float]:
    """Event study (gap in each year relative to the last pre-release year: 2022, or 2020 for the placebo)
    and the matching pre-trend test.

    * Simple, IPW and job-family designs: joint test that every pre-2022 gap is zero. For IPW this is
      partly satisfied by construction, because the weights match 2019->21 growth; the 2021 gap on its
      own (2021->22 change, never matched on) is returned separately as ``heldout_p``.
    * Linear-trend design: a straight line is allowed before treatment, so the test asks whether the
      pre-period gaps depart from a straight line (two years pinned to identify the line)."""
    years = sorted(d["year"].unique())
    base = _post_start(spec) - 1 if spec.placebo else BASE_YEAR   # last year before the (real or fake) release
    cl = _cluster(spec)
    terms = {f"ev{k}": d["treat"] * (d["year"] == k) for k in years if k != base}
    ctl = _controls(d, replace(spec, estimator="twfe" if spec.estimator == "trend" else spec.estimator))
    R = pd.concat([pd.DataFrame(terms, index=d.index), ctl], axis=1)
    res = fe_regression(d, spec.outcome, R, weights, cluster=cl)
    rows = [{"year": base, "beta": 0.0, "lo": 0.0, "hi": 0.0}]
    for name in terms:
        lo, hi = res.ci(name)
        rows.append({"year": int(name[2:]), "beta": res.params[name], "lo": lo, "hi": hi})
    ev = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
    pre_ev = ev[ev["year"] <= base]
    slope = np.polyfit(pre_ev["year"], pre_ev["beta"], 1)[0] if len(pre_ev) > 1 else np.nan
    heldout_p = np.nan
    if spec.estimator == "trend":
        pre_p = _linearity_pvalue(d, spec, weights)
    else:
        pre = [f"ev{k}" for k in years if k < base]
        pre_p = res.wald_pvalue(pre) if pre else np.nan
        if spec.estimator == "ipw" and not spec.placebo and "ev2021" in res.params:
            heldout_p = res.pvalue("ev2021")
    return ev, pre_p, slope, heldout_p


def _linearity_pvalue(d: pd.DataFrame, spec: Spec, weights) -> float:
    """Pre-trend test for the linear-trend design: do pre-period gaps depart from a straight line?"""
    post_start = _post_start(spec)
    pre = [k for k in sorted(d["year"].unique()) if k < post_start]
    pinned = {pre[0], BASE_YEAR if BASE_YEAR in pre else pre[-1]}
    tested = [k for k in pre if k not in pinned]
    if not tested:
        return np.nan                                   # two pre years fit any line exactly: nothing to test
    terms = {f"dev{k}": d["treat"] * (d["year"] == k) for k in tested}
    terms |= {f"tp{k}": d["treat"] * (d["year"] == k) for k in sorted(d["year"].unique()) if k >= post_start}
    R = pd.concat([pd.DataFrame(terms, index=d.index),
                   pd.DataFrame({"treat_trend": d["treat"] * (d["year"] - 2019)}, index=d.index),
                   year_effects(d)], axis=1)
    res = fe_regression(d, spec.outcome, R, weights, cluster=_cluster(spec))
    return res.wald_pvalue([f"dev{k}" for k in tested])


def dose_response(panel: pd.DataFrame, spec: Spec = Spec(), n_bins: int = 5) -> pd.DataFrame:
    """DiD coefficient for each exposure quantile bin relative to the least-exposed bin."""
    s = replace(spec, treatment="continuous", estimator="twfe" if spec.estimator == "ipw" else spec.estimator)
    u, d = build_sample(panel, s)
    bins = pd.qcut(u["score"], n_bins, labels=False) + 1
    d["bin"] = d["unit"].map(bins)
    post_start = _post_start(s)
    post_years = [k for k in sorted(d["year"].unique()) if k >= post_start]
    ctl = _controls(d, s)
    z = stats.norm.ppf(0.975)
    rows = [{"bin": 1, "beta": 0.0, "lo": 0.0, "hi": 0.0}]
    if s.estimator == "trend":
        # bin-specific trends fitted on the pre-period only (one dummy per bin x post year)
        terms = {f"q{q}_{k}": (d["bin"] == q) * (d["year"] == k) for q in range(2, n_bins + 1) for k in post_years}
        trends = {f"trend_q{q}": (d["bin"] == q) * (d["year"] - 2019) for q in range(2, n_bins + 1)}
        R = pd.concat([pd.DataFrame(terms, index=d.index), pd.DataFrame(trends, index=d.index), ctl], axis=1)
        res = fe_regression(d, s.outcome, R, _weights(d, s), cluster=_cluster(s))
        for q in range(2, n_bins + 1):
            names = [f"q{q}_{k}" for k in post_years]
            a = np.full(len(names), 1 / len(names))
            b, se = a @ res.params[names].values, np.sqrt(a @ res.vcov.loc[names, names].values @ a)
            rows.append({"bin": q, "beta": b, "lo": b - z * se, "hi": b + z * se})
    else:
        post = (d["year"] >= post_start).astype(float)
        terms = {f"q{q}": (d["bin"] == q) * post for q in range(2, n_bins + 1)}
        res = fe_regression(d, s.outcome, pd.concat([pd.DataFrame(terms, index=d.index), ctl], axis=1),
                            _weights(d, s), cluster=_cluster(s))
        for q in range(2, n_bins + 1):
            lo, hi = res.ci(f"q{q}")
            rows.append({"bin": q, "beta": res.params[f"q{q}"], "lo": lo, "hi": hi})
    out = pd.DataFrame(rows)
    rng = u.groupby(bins)["score"].agg(["min", "max", "size"])
    out["score_min"], out["score_max"], out["n_units"] = rng["min"].values, rng["max"].values, rng["size"].values
    return out


def by_family(panel: pd.DataFrame, spec: Spec = Spec(), min_units: int = 8) -> pd.DataFrame:
    """The pooled DiD estimated separately within each SOC major group with enough units on both sides."""
    if spec.treatment == "continuous":
        raise ValueError("Family breakdown needs a binary treatment.")
    u, _ = build_sample(panel, spec)
    rows = []
    for major, g in u.groupby("major"):
        n1, n0 = int((g["treat"] == 1).sum()), int((g["treat"] == 0).sum())
        if n1 < min_units or n0 < min_units:
            continue
        others = tuple(sorted(set(u["major"]) - {major}))
        s = replace(spec, exclude_majors=tuple(set(spec.exclude_majors) | set(others)),
                    estimator="twfe" if spec.estimator == "family" else spec.estimator)
        try:
            r = did(panel, s, event_study=False)
        except Exception:                            # e.g. logit separation in a small group
            continue
        rows.append({"major": major, "major_name": g["major_name"].iloc[0], "n_treated": n1, "n_control": n0,
                     "beta": r.coef, "lo": r.lo, "hi": r.hi, "p": r.p})
    cols = ["major", "major_name", "n_treated", "n_control", "beta", "lo", "hi", "p"]
    return pd.DataFrame(rows, columns=cols).sort_values("beta").reset_index(drop=True)


def permutation_test(panel: pd.DataFrame, spec: Spec = Spec(), n_perm: int = 200, seed: int = 0
                     ) -> tuple[float, np.ndarray]:
    """Randomization-inference p-value: reshuffle treatment across occupations and re-estimate."""
    base = did(panel, spec, event_study=False)
    u = unit_frame(panel, spec)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_perm):
        perm = pd.Series(rng.permutation(u["treat"].values), index=u.index)
        try:
            draws.append(did(panel, spec, assignment=perm, event_study=False).coef)
        except Exception:
            continue
    draws = np.array(draws)
    # count the actual assignment as one of the draws, so the p-value is never exactly zero
    return float((1 + (np.abs(draws) >= abs(base.coef)).sum()) / (1 + len(draws))), draws


def bootstrap(panel: pd.DataFrame, spec: Spec = Spec(), n_boot: int = 400, seed: int = 0
              ) -> tuple[float, np.ndarray]:
    """Cluster bootstrap: resample occupations with replacement and re-run the whole design.

    Unlike the analytic standard error, this re-estimates the propensity model in every draw, so the
    interval also reflects uncertainty in the IPW weights. Returns (bootstrap SE, draws of the coefficient)."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in panel.groupby("unit")}
    keys = np.array(list(groups))
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(keys, len(keys), replace=True)
        # each draw gets a fresh id so repeated occupations stay separate units (and keep their SOC prefix)
        pb = pd.concat([groups[k].assign(unit=f"{k}#{i}") for i, k in enumerate(pick)], ignore_index=True)
        try:
            draws.append(did(pb, spec, event_study=False).coef)
        except Exception:                                  # e.g. logit separation in an unlucky draw
            continue
    draws = np.array(draws)
    return float(draws.std(ddof=1)), draws


def balance_table(u: pd.DataFrame, placebo: bool = False) -> pd.DataFrame:
    """Treated vs. control means of pre-period covariates, unweighted and weighted."""
    if placebo:
        rows = {"lw19": "2019 pay level (log)", "le19": "2019 employment (log)",
                "g1920": "Employment growth 2019→20", "wg1920": "Pay growth 2019→20"}
    else:
        rows = {"lw19": "2019 pay level (log)", "le19": "2019 employment (log)",
                "g1921": "Employment growth 2019→21", "wg1921": "Pay growth 2019→21",
                "g2122": "Employment growth 2021→22 (held out)", "wg2122": "Pay growth 2021→22 (held out)"}
    t, c = u[u["treat"] == 1], u[u["treat"] == 0]
    w = c["weight"] if "weight" in c else pd.Series(1.0, index=c.index)
    wt = t["weight"] if "weight" in t else pd.Series(1.0, index=t.index)   # 1 unless employment-weighted
    out = pd.DataFrame({
        "Exposed": [np.average(t[k], weights=wt) for k in rows],
        "Comparison (raw)": [c[k].mean() for k in rows],
        "Comparison (weighted)": [np.average(c[k], weights=w) for k in rows],
    }, index=list(rows.values()))
    sd = np.sqrt((t[list(rows)].var().values + c[list(rows)].var().values) / 2)
    out["Std. diff (raw)"] = (out["Exposed"] - out["Comparison (raw)"]) / sd
    out["Std. diff (weighted)"] = (out["Exposed"] - out["Comparison (weighted)"]) / sd
    return out
