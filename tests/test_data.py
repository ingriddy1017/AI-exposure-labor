import pandas as pd
import pytest

from aiexposure import load_panel
from aiexposure.data import HYBRID, OEWS_COMPONENTS, YEARS


@pytest.fixture(scope="module")
def panel():
    return load_panel()


def test_balanced_panel(panel):
    assert panel.groupby("unit")["year"].nunique().eq(len(YEARS)).all()
    assert panel["emp"].notna().all()
    assert panel["unit"].nunique() == 786
    assert panel.dropna(subset=["aioe_lm"])["unit"].nunique() == 748


def test_hybrid_codes_are_continuous(panel):
    """Software developers (a 2019-20 hybrid code) must appear in every year, not vanish in 2021."""
    sw = panel[panel.unit == "15-1256"].set_index("year")["emp"]
    assert len(sw) == 7 and sw.pct_change().abs().max() < 0.15
    assert not panel["unit"].isin([c for kids in HYBRID.values() for c in kids]).any()


def test_exposure_constant_within_unit(panel):
    assert panel.groupby("unit")[["aioe_lm", "aioe_gen"]].nunique().max().max() <= 1


def test_known_exposure_examples(panel):
    s = panel.drop_duplicates("unit").set_index("unit")["aioe_lm"]
    assert s["43-4051"] > s.median()          # customer service representatives: high exposure
    assert s["47-2181"] < s.median()          # roofers: low exposure


def test_combined_oews_codes_get_exposure_scores(panel):
    """Occupations OEWS publishes as combined codes (e.g. home health and personal care aides, 3.5M workers)
    must not lose their exposure score; only residual codes with no scored component stay missing."""
    s = panel.drop_duplicates("unit").set_index("unit")
    assert s.loc[list(OEWS_COMPONENTS), "aioe_lm"].notna().all()
    assert s.loc[list(OEWS_COMPONENTS), "aioe_gen"].notna().all()
    missing = s[s.aioe_lm.isna()]
    assert len(missing) == 38
    assert missing.title.str.contains("All Other|Miscellaneous").all()


def test_mb3_wage_adjustment_is_small_and_rebuildable():
    """The MB3 file rebuilds from the committed extracts, and on well-measured occupations the method change
    moves 2019-20 mean wages by well under 1% at the median."""
    from aiexposure.data import MB3_ADJ, MB3_MIN_COVERAGE, PROCESSED, mb3_wage_adjustment
    committed = pd.read_csv(MB3_ADJ, dtype={"unit": str})
    rebuilt = mb3_wage_adjustment(pd.read_csv(PROCESSED, dtype={"unit": str, "major": str}))
    pd.testing.assert_frame_equal(committed, rebuilt, check_exact=False, atol=1e-5)
    p = load_panel()
    good = p[p.mb3_sample & (p.year <= 2020)]
    assert good.unit.nunique() == 560 and good.mb3_adj.notna().all()
    assert good.dropna(subset=["aioe_lm"]).unit.nunique() == 547          # 547 of them have an exposure score
    assert abs(good.mb3_adj.median()) < 0.01
    assert (p.loc[p.year >= 2021, "mb3_adj"] == 0).all()
    cov = committed.groupby("unit").mb3_coverage.min()
    assert set(good.unit) == set(cov[cov >= MB3_MIN_COVERAGE].index) & set(p.unit)
