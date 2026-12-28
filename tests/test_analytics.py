import numpy as np
import pandas as pd
import pytest
from make_sample_data import TRUE_ELASTICITY, make_sales

from marginmind import analytics as an
from marginmind.data import DataError, prepare


@pytest.mark.parametrize("product", ["Millet Cookies", "Trail Mix", "Herbal Tea", "Protein Bar"])
def test_recovers_true_elasticity(df, product):
    assert an.fit_demand(df, product).elasticity == pytest.approx(TRUE_ELASTICITY[product], abs=0.25)


def test_confidence_ranges_are_honest():
    """Across fresh datasets, the 95% range should usually contain the true value."""
    hits = []
    for seed in range(100, 115):
        d, _ = prepare(make_sales(seed=seed))
        for p in ["Millet Cookies", "Trail Mix", "Herbal Tea", "Protein Bar"]:
            low, high = an.fit_demand(d, p).ci
            hits.append(low <= TRUE_ELASTICITY[p] <= high)
    assert np.mean(hits) >= 0.85


def test_refuses_when_regular_price_never_moved(df):
    fit = an.fit_demand(df, "Cold-Pressed Juice")
    assert not fit.ok
    assert an.advise_price(df, fit, an.Guardrails()).action == "TEST"


def test_advice_respects_guardrails(df):
    rails = an.Guardrails(max_change=0.05, min_margin=0.4, max_volume_loss=0.04)
    for p in TRUE_ELASTICITY:
        a = an.advise_price(df, an.fit_demand(df, p), rails)
        assert abs(a.change) <= 0.05 + 1e-9
        assert a.volume_change >= -0.04 - 1e-9
        if a.change < 0:
            assert a.margin_new >= 0.4


def test_optimum_matches_textbook_formula():
    """With constant elasticity e, the best price is cost * e / (1 + e)."""
    base = an.Baseline(price=100, cost=55, units=1000, low=0.5, high=1.5)
    grid = np.arange(-400, 401) / 1000
    best = max(grid, key=lambda c: an.simulate(base, -2.5, c)["profit"])
    assert 100 * (1 + best) == pytest.approx(55 * -2.5 / (1 - 2.5), abs=0.1)


def test_growth_bridge_adds_up(df):
    g = an.growth_review(df)
    assert g["profit_then"] + sum(g["bridge"].values()) == pytest.approx(g["profit_now"])


def test_growth_bridge_adds_up_with_new_and_dropped_products(df):
    weeks = sorted(df["week"].unique())
    d = df[~((df["product"] == "Trail Mix") & (df["week"] < weeks[60]))]
    d = d[~((d["product"] == "Herbal Tea") & (d["week"] > weeks[60]))]
    g = an.growth_review(d)
    assert g["profit_then"] + sum(g["bridge"].values()) == pytest.approx(g["profit_now"])


def test_promo_break_even_agrees_with_profit(df):
    r = an.promo_review(df, an.fit_demand(df, "Herbal Tea"))
    assert r["verdict"] == "KEEP" and r["volume_lift"] > r["breakeven_lift"]
    r = an.promo_review(df, an.fit_demand(df, "Millet Cookies"))
    assert r["verdict"] == "STOP" and r["volume_lift"] < r["breakeven_lift"]


def _raw(weeks=20, **extra):
    d = pd.DataFrame({"Date": pd.date_range("2026-01-05", periods=weeks, freq="7D"), "SKU": "A",
                      "Selling Price": 10.0, "Qty": 5, "COGS": 4.0})
    return d.assign(**extra)


def test_accepts_common_column_names():
    d, report = prepare(_raw())
    assert {"week", "product", "price", "units", "unit_cost", "channel"} <= set(d.columns)
    assert report.weeks == 20 and report.notes


def test_daily_rows_become_weekly():
    raw = _raw(weeks=100)
    raw["Date"] = pd.date_range("2026-01-05", periods=100)
    d, _ = prepare(raw)
    assert d["units"].sum() == 500 and len(d) == 15


@pytest.mark.parametrize("raw", [pd.DataFrame({"a": [1]}), _raw(weeks=5), _raw(Qty=0),
                                 _raw(Date="not a date")])
def test_bad_files_give_a_clear_error(raw):
    with pytest.raises(DataError):
        prepare(raw)


@pytest.mark.parametrize("style", ["%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y", "%Y-%m-%d"])
def test_date_styles_all_give_the_same_weeks(style):
    raw = _raw(weeks=30)
    want = prepare(raw)[0]["week"]
    got = prepare(raw.assign(Date=raw["Date"].dt.strftime(style)))[0]["week"]
    assert list(got) == list(want)
