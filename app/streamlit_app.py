"""Interactive explorer: did ChatGPT change employment or wages in AI-exposed occupations?

Run locally:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import html
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _reload_if_updated(stamp_only: bool = False) -> None:
    """Streamlit Cloud applies a new commit by re-running this script in the same Python process, which still
    holds the previously imported ``aiexposure``. Reload it (and drop cached results) when its files are newer,
    so the app never runs new app code against an old package."""
    import importlib
    import time
    names = ["aiexposure.data", "aiexposure.estimators", "aiexposure"]       # dependencies first
    loaded = [sys.modules[n] for n in names if n in sys.modules]
    if not stamp_only and loaded and any(Path(m.__file__).stat().st_mtime > getattr(m, "_loaded_at", 0) for m in loaded):
        for m in loaded:
            importlib.reload(m)
        st.cache_data.clear()
    for n in names:
        if n in sys.modules:
            sys.modules[n]._loaded_at = time.time()


_reload_if_updated()
from aiexposure import (CLUSTERS, ESTIMATORS, MAJOR_GROUPS, MEASURES, OUTCOMES, PS_COVARIATES,  # noqa: E402
                        TREATMENTS, Spec, balance_table, bootstrap, by_family, did, dose_response, load_panel,
                        permutation_test)
from aiexposure.estimators import build_sample  # noqa: E402
_reload_if_updated(stamp_only=True)              # record when this copy was loaded

# ── palette (xkcd hues; checked for colour-vision-deficiency separation on white) ────────────────
PINK, BLUE, PURPLE, GREEN = "#da467d", "#0485d1", "#a00498", "#048243"
INK, MUTED, GRID = "#1f1f2e", "#5c6070", "#e6e3ef"
FONT = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color=INK)

st.set_page_config(page_title="AI exposure & the labor market", page_icon=str(Path(__file__).with_name("blank_icon.png")),
                   layout="wide")


# ── cached computation ──────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_panel() -> pd.DataFrame:
    return load_panel()


def spec_key(spec: Spec) -> tuple:
    return tuple(asdict(spec).items())


@st.cache_data(show_spinner=False)
def run(key: tuple):
    return did(get_panel(), Spec(**dict(key)))


@st.cache_data(show_spinner=False)
def run_dose(key: tuple):
    return dose_response(get_panel(), Spec(**dict(key)))


@st.cache_data(show_spinner=False)
def run_family(key: tuple):
    return by_family(get_panel(), Spec(**dict(key)))


@st.cache_data(show_spinner=False)
def run_perm(key: tuple, n: int):
    return permutation_test(get_panel(), Spec(**dict(key)), n_perm=n)


@st.cache_data(show_spinner=False)
def run_boot(key: tuple, n: int):
    return bootstrap(get_panel(), Spec(**dict(key)), n_boot=n)


@st.cache_data(show_spinner=False)
def run_curve(outcome: str, placebo: bool, emp_weighted: bool = False, cluster: str = "unit",
              mb3_wages: bool = False):
    rows = []
    for m in MEASURES:
        for t in ["median", "tercile", "quartile"]:
            for e in ESTIMATORS:
                for ps in [2023, 2024]:
                    s = Spec(outcome=outcome, measure=m, treatment=t, estimator=e, post_start=ps, placebo=placebo,
                             emp_weighted=emp_weighted, cluster=cluster, mb3_wages=mb3_wages)
                    if placebo and ps == 2024:
                        continue
                    r = did(get_panel(), s)
                    rows.append({"measure": MEASURES[m], "treatment": TREATMENTS[t], "estimator": ESTIMATORS[e],
                                 "est_key": e, "post_start": ps, "pct": r.pct, "lo": r.pct_ci[0],
                                 "hi": r.pct_ci[1], "p": r.p, "pretrend_p": r.pretrend_p, "n": r.n_units})
    return pd.DataFrame(rows).sort_values("pct").reset_index(drop=True)


def base_layout(fig: go.Figure, title: str, ytitle: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=16, color=INK)), height=height,
        font=FONT, plot_bgcolor="white", paper_bgcolor="white", hovermode="x unified",
        margin=dict(l=10, r=10, t=60, b=10), legend=dict(orientation="h", y=-0.18, x=0, font=dict(color=INK), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="white", font=dict(color=INK)))
    fig.update_xaxes(showgrid=False, linecolor=MUTED, tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    fig.update_yaxes(title=ytitle, gridcolor=GRID, zeroline=True, zerolinecolor=MUTED, zerolinewidth=1,
                     linecolor=MUTED, tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    return fig


def show(fig: go.Figure, data: pd.DataFrame | None = None) -> None:
    """Draw a chart accessibly.

    The title becomes a real <h2> (wraps on phones, announced by screen readers), the toolbar of
    24px icon buttons is dropped (eight extra tab stops per chart, mouse-only tools), and `data`
    is offered as a table so the numbers are reachable without a mouse or without sight.
    """
    title = fig.layout.title.text
    if title:
        st.markdown(f'<h2 class="chart-title">{html.escape(title)}</h2>', unsafe_allow_html=True)
        fig.update_layout(title=None, margin_t=30)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    if data is not None:
        with st.expander("Show the numbers behind this chart"):
            st.dataframe(data, hide_index=True)


def chatgpt_line(fig: go.Figure, placebo: bool = False) -> None:
    """Dashed line at the release: the real one (between May 2022 and May 2023) or the placebo's fake 2021 one."""
    x, text = (2020.5, "Fake release (placebo)") if placebo else (2022.5, "ChatGPT (Nov 2022)")
    fig.add_vline(x=x, line=dict(color=MUTED, dash="dash", width=1))
    fig.add_annotation(x=x, y=1, yref="paper", text=text, showarrow=False,
                       xanchor="left", yanchor="top", font=dict(size=11, color=MUTED))


def to_pct(x):
    return 100 * (np.exp(x) - 1)


# ── settings <-> URL (shareable links) ──────────────────────────────────────────────────────────
DEFAULT = Spec()
OUT_CODE = {"log_emp": "emp", "log_wage": "wage", "log_wage_median": "median"}
MEAS_CODE = {"aioe_lm": "lm", "aioe_gen": "gen"}
CAP_LABEL = {None: "No cap", 0.99: "99th percentile", 0.95: "95th percentile"}
CAP_CODE = {0.99: "99", 0.95: "95"}
DEFAULT_STATE = {"outcome": DEFAULT.outcome, "estimator": DEFAULT.estimator, "treatment": DEFAULT.treatment,
                 "measure": DEFAULT.measure, "post_start": DEFAULT.post_start, "placebo": DEFAULT.placebo,
                 "exclude": [], "trim": DEFAULT.trim, "cap": CAP_LABEL[DEFAULT.cap],
                 "covs": list(DEFAULT.ps_covariates), "emp_weighted": DEFAULT.emp_weighted,
                 "cluster": DEFAULT.cluster, "mb3_wages": DEFAULT.mb3_wages}
PRESETS = {
    "Preferred design": {},
    "Naive comparison": {"estimator": "twfe"},
    "Placebo test": {"placebo": True},
    "Wage effect": {"outcome": "log_wage"},
}


def _lookup(codes: dict, value):
    return next((k for k, c in codes.items() if c == value), None)


def state_from_url() -> dict:
    """Translate ?y=wage&est=twfe&... into widget values, ignoring anything malformed."""
    q, out = st.query_params, {}
    if (v := _lookup(OUT_CODE, q.get("y"))):
        out["outcome"] = v
    if q.get("est") in ESTIMATORS:
        out["estimator"] = q["est"]
    if q.get("t") in TREATMENTS:
        out["treatment"] = q["t"]
    if (v := _lookup(MEAS_CODE, q.get("m"))):
        out["measure"] = v
    if q.get("post") in ("2023", "2024"):
        out["post_start"] = int(q["post"])
    if q.get("placebo") == "1":
        out["placebo"] = True
    if q.get("drop"):
        out["exclude"] = [g for g in q["drop"].split(",") if g in MAJOR_GROUPS]
    try:
        out["trim"] = min(max(round(float(q["trim"]), 2), 0.01), 0.20)
    except (KeyError, ValueError):
        pass
    if (v := _lookup(CAP_CODE, q.get("cap"))):
        out["cap"] = CAP_LABEL[v]
    if q.get("ew") == "1":
        out["emp_weighted"] = True
    if q.get("mb3") == "1":
        out["mb3_wages"] = True
    if q.get("cl") in CLUSTERS:
        out["cluster"] = q["cl"]
    if q.get("ps"):
        covs = [c for c in q["ps"].split(",") if c in PS_COVARIATES]
        if covs:
            out["covs"] = covs
    if out.get("estimator", DEFAULT.estimator) == "ipw" and out.get("treatment") == "continuous":
        out.pop("treatment")                               # IPW needs a binary treatment
    return out


def url_from_spec(spec: Spec) -> dict:
    """Only non-default settings go in the URL, so links stay short."""
    q = {}
    if spec.outcome != DEFAULT.outcome: q["y"] = OUT_CODE[spec.outcome]
    if spec.estimator != DEFAULT.estimator: q["est"] = spec.estimator
    if spec.treatment != DEFAULT.treatment: q["t"] = spec.treatment
    if spec.measure != DEFAULT.measure: q["m"] = MEAS_CODE[spec.measure]
    if spec.post_start != DEFAULT.post_start: q["post"] = str(spec.post_start)
    if spec.placebo: q["placebo"] = "1"
    if spec.exclude_majors: q["drop"] = ",".join(spec.exclude_majors)
    if spec.emp_weighted: q["ew"] = "1"
    if spec.mb3_wages: q["mb3"] = "1"
    if spec.cluster != DEFAULT.cluster: q["cl"] = spec.cluster
    if spec.estimator == "ipw":
        if spec.trim != DEFAULT.trim: q["trim"] = f"{spec.trim:.2f}"
        if spec.cap is not None: q["cap"] = CAP_CODE[spec.cap]
        if set(spec.ps_covariates) != set(DEFAULT.ps_covariates): q["ps"] = ",".join(spec.ps_covariates)
    return q


def apply_preset(name: str) -> None:
    """Button callback: reset every control, then apply the preset (runs before widgets are drawn)."""
    for k, v in DEFAULT_STATE.items():
        st.session_state[k] = v
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


def reset_all() -> None:
    st.query_params.clear()
    apply_preset("Preferred design")


ss = st.session_state
if "initialised" not in ss:                      # first run of this browser session: read the link
    from_url = state_from_url()
    ss["first_visit"] = not from_url
    for k, v in {**DEFAULT_STATE, **from_url}.items():
        ss[k] = v
    ss["initialised"] = True
for k, v in DEFAULT_STATE.items():               # controls hidden on the last run lose their state
    ss.setdefault(k, v)

# ── sidebar: the specification ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Specification")
    st.caption("Defaults are the preferred design. Change anything and every result re-estimates.")
    outcome = st.radio("Outcome", list(OUTCOMES), format_func=OUTCOMES.get, key="outcome")
    estimator = st.selectbox("Estimator", list(ESTIMATORS), format_func=ESTIMATORS.get, key="estimator",
                             help="IPW reweights comparison occupations to match exposed ones on 2019 pay and "
                                  "size and 2019-21 growth. Job-family effects compare only within SOC major "
                                  "groups. The linear-trend model fits a straight line to the pre-release gap "
                                  "and measures how far the later years depart from it.")
    treat_opts = [t for t in TREATMENTS if not (estimator == "ipw" and t == "continuous")]
    if ss["treatment"] not in treat_opts:
        ss["treatment"] = DEFAULT.treatment
    treatment = st.selectbox("Who counts as exposed?", treat_opts, format_func=TREATMENTS.get, key="treatment",
                             help="Tercile and quarter splits drop the middle of the distribution.")
    measure = st.selectbox("Exposure index", list(MEASURES), format_func=MEASURES.get, key="measure")
    post_start = st.select_slider("First 'after' survey", options=[2023, 2024], key="post_start",
                                  help="Each May estimate pools three years of surveys, so May 2023 is mostly "
                                       "pre-ChatGPT. Starting in 2024 asks about the clearly-post period.")
    placebo = st.toggle("Placebo: pretend ChatGPT arrived in 2021", key="placebo",
                        help="Uses only 2019-2022 data, with 2021-22 as the fake 'after' period. IPW then "
                             "matches on 2019-20 growth only. A credible design should find about 0 here.")

    st.subheader("Sample")
    exclude = st.multiselect("Drop job families", list(MAJOR_GROUPS), format_func=MAJOR_GROUPS.get,
                             key="exclude", placeholder="None dropped")
    emp_weighted = st.toggle("Weight occupations by 2019 employment", key="emp_weighted",
                             help="Off: every occupation counts equally, so the answer is about the typical "
                                  "occupation. On: big occupations count more, so the answer is about the "
                                  "typical worker. A few very large occupations then dominate.")
    mb3_wages = st.toggle("Put 2019-20 wages on BLS's new method (MB3)", key="mb3_wages",
                          help="BLS changed how it estimates OEWS in May 2021, so the official 2019-20 figures "
                               "use the old method. This swaps in BLS's research estimates on the new method for "
                               "2019-20 mean wages. They exist only by state and industry, so the national figure "
                               "is reliable only for the 547 occupations where the published cells cover at "
                               "least 70% of employment; the sample is limited to those.")
    cluster = st.selectbox("Cluster standard errors by", list(CLUSTERS), format_func=CLUSTERS.get, key="cluster",
                           help="Occupation clusters allow each occupation's errors to be correlated over time. "
                                "Minor-group clusters also allow related occupations (e.g. all software jobs) "
                                "to share shocks, which gives wider, more cautious intervals.")

    trim, cap, covs = DEFAULT.trim, DEFAULT.cap, DEFAULT.ps_covariates
    if estimator == "ipw":
        st.subheader("Reweighting")
        trim = st.slider("Trim propensity scores outside [t, 1−t]", 0.01, 0.20, step=0.01, key="trim",
                         help="Drops occupations whose predicted chance of being exposed is below t or above "
                              "1 − t, where no good comparison exists. Larger t = stricter overlap.")
        cap_choice = st.selectbox("Cap comparison weights", list(CAP_LABEL.values()), key="cap",
                                  help="Limits how much any single comparison occupation can count.")
        cap = _lookup(CAP_LABEL, cap_choice)
        covs = tuple(st.multiselect("Match on (pre-2022 only)", list(PS_COVARIATES), format_func=PS_COVARIATES.get,
                                    key="covs", help="Pre-ChatGPT characteristics the reweighting balances."))
        if not covs:
            st.warning("Pick at least one characteristic to match on. Until you do, all four are used.")
            covs = DEFAULT.ps_covariates

    st.button("Reset to preferred specification", width="stretch", on_click=reset_all)

spec = Spec(outcome=outcome, measure=measure, treatment=treatment, estimator=estimator, post_start=post_start,
            exclude_majors=tuple(sorted(exclude)), trim=trim, cap=cap, ps_covariates=covs, placebo=placebo,
            emp_weighted=emp_weighted, cluster=cluster, mb3_wages=mb3_wages)
binary = treatment != "continuous"
if dict(st.query_params) != url_from_spec(spec):
    st.query_params.from_dict(url_from_spec(spec))

# ── header & headline numbers ───────────────────────────────────────────────────────────────────
st.markdown(f"<style>{Path(__file__).with_name('style.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)
st.markdown(
    """<header class="hero">
    <div class="kicker">Causal inference · U.S. labor market · 2019–2025</div>
    <h1>Did ChatGPT change jobs or pay in AI-exposed occupations?</h1>
    <p>Difference-in-differences on <strong>748 U.S. occupations</strong>, BLS Occupational Employment and Wage
    Statistics, May 2019–2025. Exposed occupations are compared with less-exposed ones before and after ChatGPT's
    release on Nov 30, 2022. Change the design in the sidebar (tap <strong>»</strong> at the top left on a
    phone) and watch the answer move.</p>
    </header>""", unsafe_allow_html=True)

try:
    with st.spinner("Estimating…"):
        r = run(spec_key(spec))
except Exception as exc:                                   # e.g. a sample too small to estimate
    st.error(f"This combination can't be estimated ({exc}). The sample is probably too small: drop fewer job "
             "families, use the median split, or press **Reset to preferred specification** in the sidebar.")
    st.stop()

unit_word = "per 1 SD of exposure" if not binary else "exposed vs. comparison"
testable = not np.isnan(r.pretrend_p)
pre_ok = testable and r.pretrend_p > 0.10
pre_years = "2019" if spec.placebo else "2019, 2020 and 2021"
if estimator == "trend":
    pre_help = ("The linear-trend model allows the gap to drift in a straight line before the release, so this "
                "tests whether the pre-release gaps depart from a straight line." +
                (" The placebo has only two pre-release years, and two points always fit a line, so there is "
                 "nothing to test." if not testable else ""))
elif estimator == "ipw":
    pre_help = (f"Joint test that the exposed–comparison gap was flat in {pre_years}. The weights already match "
                + ("2019→20 growth" if spec.placebo else "2019→21 growth") + ", so part of this passes by "
                "construction." + ("" if spec.placebo else
                f" The independent check is 2021→22, which the weights never saw: p = {r.heldout_p:.2f}."))
else:
    pre_help = (f"Joint test that the exposed–comparison gap was flat in {pre_years}. A failure means the "
                "comparison group was already on a different path, so the estimate is not a credible causal effect.")
c1, c2, c3, c4 = st.columns([1, 1.35, 0.8, 1.05])   # the interval is the longest number
c1.metric(f"Effect on {OUTCOMES[outcome].lower()}", f"{r.pct:+.1f}%", help=f"Relative change, {unit_word}.")
c2.metric("95% confidence interval", f"{r.pct_ci[0]:+.1f}% to {r.pct_ci[1]:+.1f}%",
          help=f"Standard errors clustered by {CLUSTERS[spec.cluster].lower()}. They treat the IPW weights as "
               "known; the bootstrap in the Permutation & bootstrap tab also re-estimates the weights.")
c3.metric("p-value", f"{r.p:.3f}")
c4.metric(f"Pre-trend test (p = {r.pretrend_p:.2f})" if testable else "Pre-trend test",
          ("Pass" if pre_ok else "Fail") if testable else "Not testable", help=pre_help)

sig = r.hi < 0 or r.lo > 0
pre_phrase = ("the pre-2022 gaps stayed close to a straight line" if estimator == "trend"
              else "pre-2022 trends were parallel")
direction = "higher" if r.coef > 0 else "lower"
if spec.placebo:
    verdict = ("A credible design should find nothing here, and it doesn't." if not sig else
               "The design finds an 'effect' of a fake 2021 release, so it is picking up pre-existing trends.")
elif not testable:
    verdict = "This design has no pre-release years to spare for a pre-trend test, so read it with care."
elif not pre_ok:
    verdict = ("The comparison group was already moving differently before ChatGPT, so treat this estimate "
               "as descriptive, not causal.")
elif sig:
    verdict = (f"{OUTCOMES[outcome]} in exposed occupations ended up {abs(r.pct):.1f}% {direction} than in "
               f"comparable occupations, and {pre_phrase}. That supports, but does not prove, a "
               "causal effect: shocks that hit the same white-collar jobs in 2023 cannot be ruled out.")
else:
    verdict = (f"No detectable effect: the data rule out changes outside {r.pct_ci[0]:+.1f}% to "
               f"{r.pct_ci[1]:+.1f}%, and {pre_phrase}.")
st.info(f"**{spec.label()}.** {verdict}  \n"
        f"Sample: {r.n_units} occupations" + (f" ({r.n_treated} exposed, {r.n_control} comparison)" if binary else "")
        + f", {r.n_obs:,} occupation-years.")

with st.expander("New here? A one-minute guide", expanded=ss.get("first_visit", False)):
    st.markdown(
        "**The question.** When ChatGPT launched, did jobs whose tasks overlap most with AI lose employment or "
        "pay compared with similar jobs that overlap less?\n\n"
        "**How to read the four numbers above.** *Effect* is how much more (or less) the exposed occupations "
        "changed after ChatGPT than the comparison group. The *confidence interval* is the range of effects the "
        "data can't rule out; if it includes 0, there's no clear effect. The *pre-trend test* checks the key "
        "assumption: before ChatGPT, were both groups moving in step? If it fails, don't read the estimate as "
        "an effect of ChatGPT.\n\n"
        "**Try these:** each button sets up a view, and you can change anything from there.")
    cols = st.columns(len(PRESETS))
    blurbs = {"Preferred design": "Reweighted comparison: no employment effect.",
              "Naive comparison": "A simple comparison 'finds' +6.9%, but fails the pre-trend test.",
              "Placebo test": "Pretend ChatGPT came out in 2021. A good design finds nothing.",
              "Wage effect": "Pay in exposed jobs grew about 2% less."}
    for col, name in zip(cols, PRESETS):
        col.button(name, on_click=apply_preset, args=(name,), width="stretch", key=f"preset_{name}")
        col.caption(blurbs[name])


def results_csv(spec: Spec, r) -> str:
    """Settings, headline numbers and the event study for the current view, as one CSV."""
    settings = {"outcome": OUTCOMES[spec.outcome], "estimator": ESTIMATORS[spec.estimator],
                "treatment": TREATMENTS[spec.treatment], "exposure_index": MEASURES[spec.measure],
                "first_post_year": spec.post_start, "placebo_2021": spec.placebo,
                "dropped_job_families": "; ".join(MAJOR_GROUPS[g] for g in spec.exclude_majors) or "none",
                "weighted_by_2019_employment": spec.emp_weighted, "clusters": CLUSTERS[spec.cluster],
                "wages_2019_20_on_mb3_basis": spec.mb3_wages}
    if spec.estimator == "ipw":
        settings |= {"trim": spec.trim, "weight_cap_quantile": spec.cap or "none",
                     "propensity_covariates": "; ".join(spec.ps_covariates)}
    headline = {"effect_pct": round(r.pct, 4), "ci_low_pct": round(r.pct_ci[0], 4),
                "ci_high_pct": round(r.pct_ci[1], 4), "coef_log_points": round(r.coef, 6),
                "se_clustered": round(r.se, 6), "p_value": round(r.p, 6), "pretrend_p": round(r.pretrend_p, 6),
                "heldout_2021_p": round(r.heldout_p, 6),
                "occupations": r.n_units, "exposed": r.n_treated, "comparison": r.n_control,
                "occupation_years": r.n_obs}
    top = pd.DataFrame({"field": list(settings) + list(headline),
                        "value": list(settings.values()) + list(headline.values())})
    ev = r.event.assign(gap_pct=to_pct(r.event.beta), ci_low_pct=to_pct(r.event.lo),
                        ci_high_pct=to_pct(r.event.hi)).round(4)
    base = 2020 if spec.placebo else 2022
    return (top.to_csv(index=False) + f"\nevent study (gap vs. {base})\n" +
            ev[["year", "gap_pct", "ci_low_pct", "ci_high_pct"]].to_csv(index=False))


share, dl = st.columns([3, 1], vertical_alignment="bottom")
with share:
    query = "&".join(f"{k}={v}" for k, v in url_from_spec(spec).items())
    base_url = (getattr(st.context, "url", "") or "").split("?")[0]
    if base_url:
        st.caption("Link to this exact view (select it, or use the copy button at its right edge):")
        st.code(base_url + ("?" + query if query else ""), language=None)
    else:
        st.caption("The address bar now encodes these settings; copy it to share this exact view.")
with dl:
    st.download_button("Download results (CSV)", results_csv(spec, r), width="stretch",
                       file_name=f"ai_exposure_{OUT_CODE[spec.outcome]}_{spec.estimator}.csv", mime="text/csv")

tabs = st.tabs(["Event study", "Raw trends", "Dose-response", "Balance & overlap", "By job family",
                "Specification curve", "Permutation & bootstrap", "Occupation explorer", "Method & caveats"])

# ── 1. event study ──────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    ev = r.event.copy()
    show_simple = st.checkbox("Overlay the simple two-way fixed effects DiD", value=(estimator != "twfe"))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(ev.year) + list(ev.year[::-1]), y=list(to_pct(ev.hi)) + list(to_pct(ev.lo[::-1])),
                             fill="toself", fillcolor="rgba(160,4,152,0.12)", mode="lines",
                             line=dict(width=1, color="rgba(160,4,152,0.75)", dash="dot"),
                             hoverinfo="skip", name="95% CI"))
    if show_simple and estimator != "twfe":
        ev0 = run(spec_key(replace(spec, estimator="twfe"))).event
        fig.add_trace(go.Scatter(x=ev0.year, y=to_pct(ev0.beta), mode="lines+markers", name="Simple TWFE DiD",
                                 line=dict(color=BLUE, width=2, dash="dash"), marker=dict(size=8, symbol="square"),
                                 hovertemplate="%{y:+.2f}%"))
    if estimator == "trend" and r.trend_line is not None:
        tl = r.trend_line
        fig.add_trace(go.Scatter(x=tl.year, y=to_pct(tl.fitted), mode="lines",
                                 name="Pre-release trend, extended", line=dict(color=GREEN, width=2, dash="dot"),
                                 hovertemplate="%{y:+.2f}%"))
    fig.add_trace(go.Scatter(x=ev.year, y=to_pct(ev.beta), mode="lines+markers", name=ESTIMATORS[estimator],
                             line=dict(color=PURPLE, width=2), marker=dict(size=9, line=dict(color="white", width=2)),
                             customdata=np.c_[to_pct(ev.lo), to_pct(ev.hi)],
                             hovertemplate="%{y:+.2f}% (95% CI %{customdata[0]:+.2f} to %{customdata[1]:+.2f})"))
    chatgpt_line(fig, placebo)
    # every line and the CI meet here by construction: each year is measured against this one
    fig.add_annotation(x=2020 if placebo else 2022, y=0, text="Reference year<br>(set to 0)", showarrow=True,
                       arrowhead=0, arrowwidth=1, arrowcolor=MUTED, ax=0, ay=48, font=dict(size=11, color=MUTED),
                       bgcolor="rgba(255,255,255,0.85)", borderpad=2)
    base_layout(fig, f"Exposed − comparison gap in {OUTCOMES[outcome].lower()}, relative to May "
                     f"{2020 if placebo else 2022}",
                f"Gap vs. {2020 if placebo else 2022} (%)")
    show(fig, ev.assign(**{c: to_pct(ev[c]) for c in ["beta", "lo", "hi"]})
         .rename(columns={"year": "Year", "beta": "Gap (%)", "lo": "95% CI low (%)", "hi": "95% CI high (%)"})
         .round(2))
    st.caption(f"Every line, and the confidence band, meets at 0 in May {2020 if placebo else 2022} because each "
               "year is measured against that year. That is a choice of reference point, not a sign the groups were "
               "equal then. "
               "Points left of the dashed line test the design: they should sit near zero. "
               "Points to the right trace the effect over time. Because each May estimate pools three years "
               "of surveys, a real effect should build gradually through 2024–25."
               + (" With the linear-trend estimator, the green line is fitted to the pre-release points only, and "
                  "the effect is the average distance between the purple points and that line after the "
                  "release." if estimator == "trend" else "")
            + (" Placebo: the dashed line marks the fake 2021 release, so the gap is measured against May 2020."
               if placebo else ""))

# ── 2. raw trends ───────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    if not binary:
        st.write("Raw group trends need a binary treatment; pick a median, tercile or quarter split.")
    else:
        _, d = build_sample(get_panel(), spec)
        w = d["weight"] if (estimator == "ipw" or spec.emp_weighted) else pd.Series(1.0, index=d.index)
        g = (d.assign(wy=d[outcome] * w, w=w).groupby(["year", "treat"])[["wy", "w"]].sum())
        m = (g["wy"] / g["w"]).unstack()
        base_yr = 2020 if placebo else 2022
        idx = 100 * np.exp(m - m.loc[base_yr])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=idx.index, y=idx[1.0], name="Exposed", mode="lines+markers",
                                 line=dict(color=PINK, width=2), marker=dict(size=8), hovertemplate="%{y:.1f}"))
        lab = "Comparison (reweighted)" if estimator == "ipw" else "Comparison"
        fig.add_trace(go.Scatter(x=idx.index, y=idx[0.0], name=lab, mode="lines+markers",
                                 line=dict(color=BLUE, width=2), marker=dict(size=8, symbol="square"),
                                 hovertemplate="%{y:.1f}"))
        chatgpt_line(fig, placebo)
        base_layout(fig, f"Average {OUTCOMES[outcome].lower()} per occupation (geometric mean), "
                         f"May {base_yr} = 100", f"Index ({base_yr} = 100)")
        show(fig, pd.DataFrame({"Year": idx.index, "Exposed": idx[1.0].values, lab: idx[0.0].values}).round(1))
        st.caption("Nominal values. The comparison line is weighted when the IPW estimator is selected, so you "
                   "can see the reweighting line the two groups up before 2022."
                   + (" Both lines are weighted by 2019 employment." if spec.emp_weighted else ""))

# ── 3. dose-response ────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.write("Instead of a single exposed/unexposed split, compare each **fifth of the exposure "
             "distribution** with the least-exposed fifth. A real effect of AI should grow with exposure.")
    dspec = replace(spec, estimator=estimator if estimator != "ipw" else "family")
    if estimator == "ipw":
        st.caption("IPW needs two groups, so this tab uses job-family × year effects (the most credible "
                   "multi-group alternative).")
    dr = run_dose(spec_key(dspec))
    fig = go.Figure(go.Scatter(
        x=[f"Q{b}" for b in dr.bin], y=to_pct(dr.beta), mode="markers",
        error_y=dict(type="data", symmetric=False, array=to_pct(dr.hi) - to_pct(dr.beta),
                     arrayminus=to_pct(dr.beta) - to_pct(dr.lo), color=PURPLE, thickness=2, width=0),
        marker=dict(size=11, color=PURPLE, line=dict(color="white", width=2)),
        customdata=np.c_[dr.score_min, dr.score_max, dr.n_units],
        hovertemplate="%{y:+.2f}%<br>scores %{customdata[0]:.2f} to %{customdata[1]:.2f}"
                      "<br>%{customdata[2]} occupations<extra></extra>"))
    base_layout(fig, f"Post-ChatGPT change in {OUTCOMES[outcome].lower()} by exposure quintile, vs. least exposed",
                "Effect vs. Q1 (%)", height=380)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="Exposure quintile (Q1 = least exposed)")
    show(fig, pd.DataFrame({"Quintile": [f"Q{b}" for b in dr.bin], "Effect vs. Q1 (%)": to_pct(dr.beta),
                            "95% CI low (%)": to_pct(dr.lo), "95% CI high (%)": to_pct(dr.hi),
                            "Lowest score": dr.score_min, "Highest score": dr.score_max,
                            "Occupations": dr.n_units}).round(2))

# ── 4. balance & overlap ────────────────────────────────────────────────────────────────────────
with tabs[3]:
    if estimator != "ipw":
        st.write("Switch the estimator to **IPW-reweighted DiD** to see how reweighting balances the groups.")
    else:
        u = r.sample
        bal = balance_table(u, placebo=spec.placebo).rename_axis("Covariate").reset_index()
        st.write("How similar are the groups **before** ChatGPT? Standardized differences below 0.1 are "
                 "conventionally treated as balanced. The matched rows are balanced largely by construction, "
                 "since the weights are built from them."
                 + ("" if spec.placebo else " The two held-out 2021→22 rows were *not* used to build the "
                    "weights, so balance there is genuine evidence, not a mechanical result."))
        bal["Balanced after weighting?"] = np.where(bal["Std. diff (weighted)"].abs() < 0.1, "Yes", "No")
        st.dataframe(bal.round(3), width="stretch", hide_index=True)
        fig = go.Figure()
        bins = dict(start=0, end=1, size=0.04)
        # hatching on the exposed bars, so the groups differ by more than colour
        fig.add_trace(go.Histogram(x=u.loc[u.treat == 0, "pscore"], xbins=bins, name="Comparison",
                                   marker=dict(color=BLUE)))
        fig.add_trace(go.Histogram(x=u.loc[u.treat == 1, "pscore"], xbins=bins, name="Exposed (hatched)",
                                   marker=dict(color=PINK, pattern=dict(shape="/", fgcolor="white", size=6))))
        fig.update_layout(barmode="group", bargap=0.15)
        base_layout(fig, "Propensity-score overlap (after trimming)", "Occupations", height=340)
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title="Predicted probability of being exposed")
        edges = np.arange(0, 1.0001, 0.04)
        show(fig, pd.DataFrame({
            "Propensity score": [f"{a:.2f}–{b:.2f}" for a, b in zip(edges[:-1], edges[1:])],
            "Comparison": np.histogram(u.loc[u.treat == 0, "pscore"], edges)[0],
            "Exposed": np.histogram(u.loc[u.treat == 1, "pscore"], edges)[0]}).query("Comparison + Exposed > 0"))

# ── 5. by job family ────────────────────────────────────────────────────────────────────────────
with tabs[4]:
    if not binary:
        st.write("Pick a binary treatment to break the estimate down by job family.")
    else:
        fam = run_family(spec_key(spec))
        if fam.empty:
            st.write("No job family has at least 8 exposed and 8 comparison occupations under this split. "
                     "Try the median split.")
        else:
            fig = go.Figure(go.Scatter(
                x=to_pct(fam.beta), y=fam.major_name, mode="markers",
                error_x=dict(type="data", symmetric=False, array=to_pct(fam.hi) - to_pct(fam.beta),
                             arrayminus=to_pct(fam.beta) - to_pct(fam.lo), color=PURPLE, thickness=2, width=0),
                marker=dict(size=11, color=PURPLE, line=dict(color="white", width=2)),
                customdata=np.c_[fam.n_treated, fam.n_control, fam.p],
                hovertemplate="%{x:+.2f}%<br>%{customdata[0]} exposed vs %{customdata[1]} comparison"
                              "<br>p = %{customdata[2]:.3f}<extra></extra>"))
            fig.add_vline(x=to_pct(r.coef), line=dict(color=MUTED, dash="dot"))
            base_layout(fig, "Estimate within each job family (dotted line = pooled estimate)", "",
                        height=120 + 60 * len(fam))
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(title=f"Effect on {OUTCOMES[outcome].lower()} (%)", showgrid=True, gridcolor=GRID)
            show(fig, pd.DataFrame({"Job family": fam.major_name, "Effect (%)": to_pct(fam.beta),
                                    "95% CI low (%)": to_pct(fam.lo), "95% CI high (%)": to_pct(fam.hi),
                                    "p-value": fam.p, "Exposed": fam.n_treated,
                                    "Comparison": fam.n_control}).round(3))
            st.caption("Only families with ≥ 8 occupations on each side are shown. Small groups: read as "
                       "exploratory.")

# ── 6. specification curve ──────────────────────────────────────────────────────────────────────
with tabs[5]:
    st.write("Every combination of exposure index × treatment split × estimator × start year, sorted from "
             "smallest to largest estimate. Each estimator has its own marker shape (circle, square, diamond, "
             "triangle). Filled markers pass their pre-trend test (p > 0.10); hollow markers fail it, or have "
             "no test, and should not be read causally. Linear-trend specs are judged by whether the pre-release "
             "gap is a straight line, not whether it is flat.")
    with st.spinner("Estimating all specifications…"):
        cv = run_curve(outcome, placebo, spec.emp_weighted, spec.cluster, spec.mb3_wages)
    colors = {"ipw": PURPLE, "twfe": BLUE, "family": GREEN, "trend": PINK}
    shapes = {"ipw": "circle", "twfe": "square", "family": "diamond", "trend": "triangle-up"}   # not colour alone
    fig = go.Figure()
    for e, lab in ESTIMATORS.items():
        for passed in [True, False]:
            sub = cv[(cv.est_key == e) & ((cv.pretrend_p > 0.10) == passed)]
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub.index, y=sub.pct, mode="markers", name=f"{lab} ({'passes' if passed else 'fails'} pre-trend)",
                marker=dict(size=10, color=colors[e] if passed else "white", line=dict(color=colors[e], width=2),
                            symbol=shapes[e]),
                error_y=dict(type="data", symmetric=False, array=sub.hi - sub.pct, arrayminus=sub.pct - sub.lo,
                             color=colors[e], thickness=1, width=0),
                customdata=sub[["measure", "treatment", "post_start", "pretrend_p", "n"]].values,
                hovertemplate="%{y:+.2f}%<br>%{customdata[0]}<br>%{customdata[1]}, from %{customdata[2]}"
                              "<br>pre-trend p = %{customdata[3]:.2f}, %{customdata[4]} occupations<extra></extra>"))
    base_layout(fig, f"Specification curve: {OUTCOMES[outcome].lower()}" + (" (placebo)" if placebo else ""),
                "Effect (%)", height=460)
    fig.update_layout(hovermode="closest", legend=dict(orientation="h", yanchor="top", y=-0.06, x=0, bgcolor="rgba(0,0,0,0)"),
                      margin=dict(b=120))
    fig.update_xaxes(title=None, showticklabels=False)
    show(fig, cv.drop(columns="est_key").rename(columns={
        "measure": "Exposure index", "treatment": "Who counts as exposed", "estimator": "Estimator",
        "post_start": "First post year", "pct": "Effect (%)", "lo": "95% CI low (%)", "hi": "95% CI high (%)",
        "p": "p-value", "pretrend_p": "Pre-trend p", "n": "Occupations"}).round(3))
    ok = cv[cv.pretrend_p > 0.10]
    if len(ok):
        st.write(f"**{len(ok)} of {len(cv)}** specifications pass the pre-trend test. Among them the estimate "
                 f"ranges from **{ok.pct.min():+.1f}% to {ok.pct.max():+.1f}%**. Significantly negative (95% level): "
                 f"**{(ok.hi < 0).sum()}**; significantly positive: **{(ok.lo > 0).sum()}**.")

# ── 7. permutation test ─────────────────────────────────────────────────────────────────────────
with tabs[6]:
    st.subheader("Permutation test")
    st.write("A check that doesn't lean on standard-error formulas: randomly reshuffle which occupations "
             "count as exposed, re-run the whole design (including the reweighting), and see how often a "
             "fake assignment produces an estimate as large as the real one.")
    n_perm = st.select_slider("Reshuffles", [100, 200, 500], value=200)
    if st.button("Run permutation test"):
        with st.spinner(f"Re-estimating {n_perm} times…"):
            pval, draws = run_perm(spec_key(spec), n_perm)
        fig = go.Figure(go.Histogram(x=to_pct(draws), nbinsx=40, name="Reshuffled",
                                     marker=dict(color=BLUE, line=dict(color="white", width=1))))
        fig.add_vline(x=r.pct, line=dict(color=PINK, width=3))
        fig.add_annotation(x=r.pct, y=1, yref="paper", text=f"Actual: {r.pct:+.2f}%", showarrow=False,
                           xanchor="left", yanchor="top", font=dict(color=INK))
        base_layout(fig, "Estimates under random assignment", "Count", height=340)
        fig.update_layout(hovermode="closest", showlegend=False)
        fig.update_xaxes(title="Effect (%)")
        q = np.percentile(to_pct(draws), [2.5, 25, 50, 75, 97.5])
        show(fig, pd.DataFrame({"Statistic": ["Actual estimate", "Reshuffled: 2.5th percentile", "25th percentile",
                                              "Median", "75th percentile", "97.5th percentile", "Permutation p-value"],
                                "Value": [round(r.pct, 2), *np.round(q, 2), round(pval, 3)]}))
        st.write(f"Permutation p-value: **{pval:.3f}**. {int(round(pval * (len(draws) + 1))) - 1} of "
                 f"{len(draws)} reshuffles were at least as extreme as the actual estimate; the actual assignment "
                 "is counted as one more draw, so the p-value is never exactly zero.")

    st.subheader("Bootstrap interval")
    st.write("The headline interval treats the IPW weights as fixed. The bootstrap resamples occupations with "
             "replacement and re-runs everything, including the propensity model, so its interval also "
             "reflects uncertainty in the weights. It takes a minute or two.")
    n_boot = st.select_slider("Bootstrap draws", [100, 200, 400], value=200)
    if st.button("Run bootstrap"):
        with st.spinner(f"Re-estimating {n_boot} times…"):
            bse, bdraws = run_boot(spec_key(spec), n_boot)
        blo, bhi = to_pct(np.percentile(bdraws, [2.5, 97.5]))
        fig = go.Figure(go.Histogram(x=to_pct(bdraws), nbinsx=40, name="Bootstrap draws",
                                     marker=dict(color=PURPLE, line=dict(color="white", width=1))))
        fig.add_vline(x=r.pct, line=dict(color=PINK, width=3))
        fig.add_annotation(x=r.pct, y=1, yref="paper", text=f"Estimate: {r.pct:+.2f}%", showarrow=False,
                           xanchor="left", yanchor="top", font=dict(color=INK))
        base_layout(fig, "Estimates across bootstrap resamples", "Count", height=340)
        fig.update_layout(hovermode="closest", showlegend=False)
        fig.update_xaxes(title="Effect (%)")
        show(fig, pd.DataFrame({"Statistic": ["Estimate", "Analytic SE (log points)", "Bootstrap SE (log points)",
                                              "Analytic 95% CI low (%)", "Analytic 95% CI high (%)",
                                              "Bootstrap 95% CI low (%)", "Bootstrap 95% CI high (%)", "Draws used"],
                                "Value": [round(r.pct, 2), round(r.se, 4), round(bse, 4), round(r.pct_ci[0], 2),
                                          round(r.pct_ci[1], 2), round(blo, 2), round(bhi, 2), len(bdraws)]}))
        st.write(f"Bootstrap 95% interval: **{blo:+.1f}% to {bhi:+.1f}%** (analytic: {r.pct_ci[0]:+.1f}% to "
                 f"{r.pct_ci[1]:+.1f}%). Bootstrap SE {bse:.4f} vs. analytic {r.se:.4f}.")

# ── 8. occupation explorer ──────────────────────────────────────────────────────────────────────
with tabs[7]:
    panel = get_panel()
    occ = panel.dropna(subset=[measure]).drop_duplicates("unit").set_index("unit")
    occ["pctile"] = occ[measure].rank(pct=True) * 100
    names = occ["title"].sort_values()
    pick = st.selectbox("Occupation", names.index, format_func=lambda k: names[k],
                        index=int(np.where(names.index == "15-1256")[0][0]))
    o = occ.loc[pick]
    a, b, c = st.columns(3)
    a.metric("Exposure percentile", f"{o.pctile:.0f}")
    b.metric("Job family", o.major_name)
    rows = panel[panel.unit == pick].set_index("year")
    b22 = rows.loc[2022]
    c.metric("Employment change, 2022→25", f"{100 * (rows.loc[2025, 'emp'] / b22.emp - 1):+.1f}%")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rows.index, y=100 * rows.emp / b22.emp, name="Employment", mode="lines+markers",
                             line=dict(color=PINK, width=2), marker=dict(size=8), hovertemplate="%{y:.1f}"))
    fig.add_trace(go.Scatter(x=rows.index, y=100 * rows.a_mean / b22.a_mean, name="Mean wage",
                             mode="lines+markers", line=dict(color=BLUE, width=2),
                             marker=dict(size=8, symbol="square"), hovertemplate="%{y:.1f}"))
    chatgpt_line(fig)
    base_layout(fig, f"{o.title}", "Index (2022 = 100)", height=360)
    show(fig, pd.DataFrame({"Year": rows.index, "Employment": rows.emp.values,
                            "Mean annual wage ($)": rows.a_mean.values,
                            "Employment index": (100 * rows.emp / b22.emp).values,
                            "Wage index": (100 * rows.a_mean / b22.a_mean).values}).round(1))
    st.caption("One occupation's path is descriptive only: it can't say what would have happened without ChatGPT.")
    with st.expander("Most and least exposed occupations"):
        cols = ["title", "major_name", measure]
        l, rgt = st.columns(2)
        l.dataframe(occ.nlargest(15, measure)[cols].round(2), hide_index=True)
        rgt.dataframe(occ.nsmallest(15, measure)[cols].round(2), hide_index=True)

# ── 9. method ───────────────────────────────────────────────────────────────────────────────────
with tabs[8]:
    st.markdown(Path(__file__).with_name("method.md").read_text(encoding="utf-8"))

# ── footer ──────────────────────────────────────────────────────────────────────────────────────
st.markdown(
    """<footer class="footer">Data: U.S. Bureau of Labor Statistics, Occupational Employment and Wage Statistics
    (May 2019–2025); AI Occupational Exposure index (Felten, Raj &amp; Seamans). Every estimate is recomputed live
    from the committed panel.
    <a href="https://github.com/ingriddy1017/AI-exposure-labor" target="_blank" rel="noopener">View the code,
    report and notebook on GitHub<span class="sr-only"> (opens in a new tab)</span></a>.
    </footer>""", unsafe_allow_html=True)

# Streamlit doesn't expose ARIA hooks, so a zero-height helper adds them to the page: the sidebar becomes a
# named landmark, icon-font ligatures ("keyboard_arrow_down") stop being read aloud, and each chart is announced
# as an image named after its heading. It re-applies whenever Streamlit redraws, and does nothing if the
# page structure changes.
components.html("""<script>
(() => {
  const frame = window.frameElement;
  if (frame) { frame.title = "accessibility helper"; frame.setAttribute("aria-hidden", "true");
               frame.setAttribute("tabindex", "-1"); }
  const doc = window.parent.document;
  if (doc.getElementById("a11y-helper")) return;
  const s = doc.createElement("script");
  s.id = "a11y-helper";
  s.textContent = `(() => {
    const patch = () => {
      const sb = document.querySelector('[data-testid="stSidebar"]');
      if (sb && sb.getAttribute("role") !== "complementary") {
        sb.setAttribute("role", "complementary"); sb.setAttribute("aria-label", "Analysis settings"); }
      document.querySelectorAll('[data-testid="stIconMaterial"]:not([aria-hidden])')
        .forEach(e => e.setAttribute("aria-hidden", "true"));
      document.querySelectorAll('[data-testid="stPlotlyChart"]').forEach(c => {
        const box = c.closest('[data-testid="stElementContainer"]');
        const h = box && box.previousElementSibling && box.previousElementSibling.querySelector("h2.chart-title");
        if (!h) return;
        const label = "Chart: " + h.textContent.trim() + ". The numbers are in the table below it.";
        if (c.getAttribute("aria-label") !== label) { c.setAttribute("role", "img"); c.setAttribute("aria-label", label); }
      });
    };
    patch();
    let queued = false;
    new MutationObserver(() => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; patch(); }); } })
      .observe(document.body, { childList: true, subtree: true });
  })();`;
  doc.head.appendChild(s);
})();
</script>""", height=0)
