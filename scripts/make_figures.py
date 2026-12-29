"""Regenerate every static figure and results table used in README.md and REPORT.md.

Usage:  python scripts/make_figures.py
Writes: reports/figures/*.png, reports/tables/*.csv and reports/tables/robustness.md
(The bootstrap at the end re-runs the preferred design 800 times and takes a few minutes.)
"""
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aiexposure import (ESTIMATORS, MEASURES, OUTCOMES, TREATMENTS, Spec, balance_table, bootstrap,  # noqa: E402
                        did, dose_response, load_panel, permutation_test)

FIG, TAB = ROOT / "reports" / "figures", ROOT / "reports" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

PINK, BLUE, PURPLE, GREEN = "#da467d", "#0485d1", "#a00498", "#048243"
INK, MUTED, GRID = "#1f1f2e", "#5c6070", "#e6e3ef"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.labelcolor": MUTED, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "legend.frameon": False,
    "legend.labelcolor": INK, "lines.linewidth": 2, "lines.markersize": 6,
})
pct = lambda x: 100 * (np.exp(x) - 1)  # noqa: E731
panel = load_panel()


def chatgpt(ax):
    ax.axvline(2022.5, color=MUTED, ls="--", lw=1)
    ax.text(2022.55, 1, " ChatGPT", transform=ax.get_xaxis_transform(), va="top", fontsize=8, color=MUTED)
    ax.axhline(0, color=INK, lw=0.8)


# ── Figure 1: event studies, simple vs. reweighted ──────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, y in zip(axes, ["log_emp", "log_wage"]):
    simple, ipw = did(panel, Spec(outcome=y, estimator="twfe")), did(panel, Spec(outcome=y))
    e0, e1 = simple.event, ipw.event
    ax.fill_between(e1.year, pct(e1.lo), pct(e1.hi), color=PURPLE, alpha=0.13, lw=0)
    ax.plot(e0.year, pct(e0.beta), "s--", color=BLUE, label=f"Simple DiD (pre-trend p = {simple.pretrend_p:.3f})")
    ax.plot(e1.year, pct(e1.beta), "o-", color=PURPLE, mec="white", mew=1.5,
            label=f"IPW-reweighted DiD (pre-trend p = {ipw.pretrend_p:.2f}; held-out 2021 p = {ipw.heldout_p:.2f})")
    chatgpt(ax)
    ax.set(title=f"{OUTCOMES[y]}: exposed − comparison gap vs. 2022", ylabel="Gap (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), fontsize=8)   # below the plot, clear of the data
fig.tight_layout()
fig.savefig(FIG / "event_study.png", bbox_inches="tight")

# ── Figure 2: raw trends (reweighted) ───────────────────────────────────────────────────────────
from aiexposure.estimators import build_sample  # noqa: E402

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, y in zip(axes, ["log_emp", "log_wage"]):
    for est, ls in [("twfe", ":"), ("ipw", "-")]:
        _, d = build_sample(panel, Spec(outcome=y, estimator=est))
        g = d.assign(wy=d[y] * d.weight).groupby(["year", "treat"])[["wy", "weight"]].sum()
        m = (g.wy / g.weight).unstack()
        idx = 100 * np.exp(m - m.loc[2022])
        if est == "twfe":
            ax.plot(idx.index, idx[0.0], ls, color=BLUE, lw=1.5, label="Comparison (unweighted)")
        else:
            ax.plot(idx.index, idx[1.0], "o-", color=PINK, label="Exposed")
            ax.plot(idx.index, idx[0.0], "s-", color=BLUE, label="Comparison (reweighted)")
    ax.axvline(2022.5, color=MUTED, ls="--", lw=1)
    ax.set(title=f"{OUTCOMES[y]} (geometric mean), May 2022 = 100", ylabel="Index")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "raw_trends.png", bbox_inches="tight")

# ── Figure 3: dose-response by exposure quintile (job-family x year effects) ───────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
for ax, y in zip(axes, ["log_emp", "log_wage"]):
    dr = dose_response(panel, Spec(outcome=y, estimator="family"))
    ax.errorbar(dr.bin, pct(dr.beta), yerr=[pct(dr.beta) - pct(dr.lo), pct(dr.hi) - pct(dr.beta)], fmt="o",
                color=PURPLE, ecolor=PURPLE, elinewidth=2, capsize=0, mec="white", mew=1.5, ms=8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(dr.bin, [f"Q{b}" for b in dr.bin])
    ax.set(title=f"{OUTCOMES[y]}: effect by exposure quintile vs. Q1",
           xlabel="Exposure quintile (within job family)", ylabel="Effect (%)")
fig.tight_layout()
fig.savefig(FIG / "dose_response.png", bbox_inches="tight")

# ── Robustness table + specification curve ─────────────────────────────────────────────────────
base = Spec()
rows = [
    ("Simple TWFE DiD", replace(base, estimator="twfe")),
    ("**IPW-reweighted DiD (preferred)**", base),
    ("Placebo: fake 2021 release, simple DiD", replace(base, estimator="twfe", placebo=True)),
    ("Placebo: fake 2021 release, IPW DiD", replace(base, placebo=True)),
    ("IPW, post period starts 2024", replace(base, post_start=2024)),
    ("IPW, general AIOE (2021)", replace(base, measure="aioe_gen")),
    ("IPW, drop computer & math", replace(base, exclude_majors=("15",))),
    ("IPW, weights capped at 99th pct", replace(base, cap=0.99)),
    ("IPW, trim [0.10, 0.90]", replace(base, trim=0.10)),
    ("IPW, match on pay level only", replace(base, ps_covariates=("pay_level",))),
    ("Job-family × year effects", replace(base, estimator="family")),
    ("Job-family × year effects, continuous score (per SD)", replace(base, estimator="family",
                                                                    treatment="continuous")),
    ("IPW, SEs clustered by SOC minor group", replace(base, cluster="minor")),
    ("IPW, occupations weighted by 2019 employment", replace(base, emp_weighted=True)),
    ("Simple TWFE DiD, weighted by 2019 employment", replace(base, estimator="twfe", emp_weighted=True)),
    ("IPW, 547 occupations with reliable MB3 wages, official data", replace(base, mb3_sample=True)),
    ("IPW, same occupations, 2019-20 wages on the MB3 method", replace(base, mb3_wages=True)),
    ("Job-family × year, MB3 occupations, official data", replace(base, estimator="family", mb3_sample=True)),
    ("Job-family × year, same occupations, MB3 wages", replace(base, estimator="family", mb3_wages=True)),
    ("Exposure-group linear trend (fitted on 2019-22)", replace(base, estimator="trend")),
    ("Exposure-group linear trend, post period starts 2024", replace(base, estimator="trend", post_start=2024)),
]
out = []
for label, s in rows:
    rec = {"Specification": label}
    for y in ["log_emp", "log_wage", "log_wage_median"]:
        r = did(panel, replace(s, outcome=y))
        lo, hi = r.pct_ci
        star = "" if (lo < 0 < hi) else "*"
        rec[OUTCOMES[y]] = f"{r.pct:+.1f}{star} [{lo:+.1f}, {hi:+.1f}]"
        rec[f"{OUTCOMES[y]} pre-trend p"] = ("n/a" if np.isnan(r.pretrend_p) else
                                             f"{r.pretrend_p:.2f}" if r.pretrend_p >= 0.01 else "<0.01")
    out.append(rec)
rob = pd.DataFrame(out)
rob.to_csv(TAB / "robustness.csv", index=False)
cols = ["Specification", "Employment", "Employment pre-trend p", "Mean annual wage", "Mean annual wage pre-trend p",
        "Median annual wage"]
md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in rob.iterrows()]
md += ["", "Pre-trend p: for the simple, IPW and job-family designs, a joint test that the 2019-21 gaps are zero "
           "(for IPW partly true by construction, since the weights match 2019-21 growth). For the linear-trend "
           "design, a test that the pre-release gaps lie on a straight line. * = 95% interval excludes zero. MB3 rows put 2019-20 mean wages (outcome and matching covariates) on BLS's post-2021 method, for occupations where that can be measured reliably; median wages stay official."]
(TAB / "robustness.md").write_text("\n".join(md) + "\n", encoding="utf-8")

curve = []
for y in ["log_emp", "log_wage"]:
    for m in MEASURES:
        for t in ["median", "tercile", "quartile"]:
            for e in ESTIMATORS:
                for ps in [2023, 2024]:
                    r = did(panel, Spec(outcome=y, measure=m, treatment=t, estimator=e, post_start=ps))
                    curve.append({"outcome": y, "measure": m, "treatment": t, "estimator": e, "post_start": ps,
                                  "pct": r.pct, "lo": r.pct_ci[0], "hi": r.pct_ci[1], "p": r.p,
                                  "pretrend_p": r.pretrend_p, "n_units": r.n_units})
curve = pd.DataFrame(curve)
curve.to_csv(TAB / "specification_curve.csv", index=False)

colors = {"ipw": PURPLE, "twfe": BLUE, "family": GREEN, "trend": PINK}
shapes = {"ipw": "o", "twfe": "s", "family": "D", "trend": "^"}   # shape as well as colour per estimator
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, y in zip(axes, ["log_emp", "log_wage"]):
    c = curve[curve.outcome == y].sort_values("pct").reset_index(drop=True)
    for e in ESTIMATORS:
        for ok in [True, False]:
            sub = c[(c.estimator == e) & ((c.pretrend_p > 0.10) == ok)]
            ax.errorbar(sub.index, sub.pct, yerr=[sub.pct - sub.lo, sub.hi - sub.pct], fmt=shapes[e], ms=6,
                        color=colors[e], mfc=colors[e] if ok else "white", mew=1.5, elinewidth=1, capsize=0)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks([])
    ax.set(title=f"{OUTCOMES[y]}: {len(c)} specifications, sorted", ylabel="Effect (%)")
handles = [plt.Line2D([], [], marker=shapes[e], ls="", color=colors[e], label=ESTIMATORS[e]) for e in ESTIMATORS]
handles.append(plt.Line2D([], [], marker="o", ls="", color=MUTED, mfc="white",
                          label="hollow = fails (or has no) pre-trend test"))
fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(FIG / "specification_curve.png", bbox_inches="tight")

# ── balance table & permutation tests ───────────────────────────────────────────────────────────
balance_table(did(panel, base).sample).round(3).to_csv(TAB / "balance.csv")
perm = {}
for y in ["log_emp", "log_wage"]:
    pval, draws = permutation_test(panel, replace(base, outcome=y), n_perm=500, seed=1)
    perm[OUTCOMES[y]] = {"permutation_p": pval, "n_draws": len(draws)}
pd.DataFrame(perm).T.to_csv(TAB / "permutation.csv")

# ── bootstrap: re-estimates the propensity model in every draw ─────────────────────────────────
boot = []
for y in ["log_emp", "log_wage"]:
    r = did(panel, replace(base, outcome=y), event_study=False)
    se, draws = bootstrap(panel, replace(base, outcome=y), n_boot=400, seed=1)
    lo, hi = pct(np.percentile(draws, [2.5, 97.5]))
    boot.append({"outcome": OUTCOMES[y], "estimate_pct": r.pct, "analytic_se": r.se, "bootstrap_se": se,
                 "analytic_ci_low_pct": r.pct_ci[0], "analytic_ci_high_pct": r.pct_ci[1],
                 "bootstrap_ci_low_pct": lo, "bootstrap_ci_high_pct": hi, "n_draws": len(draws)})
boot = pd.DataFrame(boot)
boot.round(4).to_csv(TAB / "bootstrap.csv", index=False)

passing = curve[curve.pretrend_p > 0.10]
print(rob[["Specification", "Employment", "Mean annual wage"]].to_string(index=False))
print(pd.DataFrame(perm).T)
print(boot.round(4).to_string(index=False))
for y in ["log_emp", "log_wage"]:
    s = passing[passing.outcome == y]
    print(f"{y}: {len(s)}/{(curve.outcome == y).sum()} specs pass pre-trends; range {s.pct.min():+.1f} to "
          f"{s.pct.max():+.1f}; sig neg {(s.hi < 0).sum()}, sig pos {(s.lo > 0).sum()}")
