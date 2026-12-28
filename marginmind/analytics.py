"""All the maths. No language model is involved in this file.

Demand model, fitted separately for each product:
    log(units) = a + e*log(price) + b*promo + channel effects + trend + seasonality
where e is the own-price elasticity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

BASELINE_WEEKS = 8
MIN_ROWS = 30
MIN_PRICE_VARIATION = 0.02  # standard deviation of log(price) in non-promo weeks
DRAWS = 4000


@dataclass
class Guardrails:
    max_change: float = 0.10  # largest price move, up or down
    min_margin: float = 0.25  # gross margin floor
    max_volume_loss: float = 0.20
    min_confidence: float = 0.80  # needed to recommend a move without a test


@dataclass
class DemandFit:
    product: str
    ok: bool
    reason: str
    rows: int
    elasticity: float = float("nan")
    std_error: float = float("nan")
    promo_lift: float = 0.0  # log points, on top of the price effect
    promo_se: float = 0.0
    cov: float = 0.0
    r2: float = float("nan")

    @property
    def ci(self) -> tuple[float, float]:
        return self.elasticity - 1.96 * self.std_error, self.elasticity + 1.96 * self.std_error


def fit_demand(df: pd.DataFrame, product: str) -> DemandFit:
    d = df[df["product"] == product].copy()
    n = len(d)
    if n < MIN_ROWS:
        return DemandFit(product, False, f"only {n} rows of history", n)
    d["lp"] = np.log(d["price"])
    # Promo weeks don't count here: discounts mix the price effect with extra visibility.
    regular = d[d["promo"] == 0]
    within = regular["lp"] - regular.groupby("channel")["lp"].transform("mean")
    if len(regular) < MIN_ROWS or not within.std() >= MIN_PRICE_VARIATION:
        return DemandFit(product, False, "the regular price has barely changed", n)

    t = (d["week"] - df["week"].min()).dt.days / 7
    x = pd.DataFrame({"lp": d["lp"], "promo": d["promo"].astype(float)}, index=d.index)
    if x["promo"].nunique() < 2:
        x = x.drop(columns="promo")
    for i, channel in enumerate(sorted(d["channel"].unique())):
        is_channel = (d["channel"] == channel).astype(float)
        if i:
            x[f"ch_{i}"] = is_channel
        x[f"trend_{i}"] = is_channel * t / 52
    if t.max() >= 52:
        x["sin"], x["cos"] = np.sin(2 * np.pi * t / 52), np.cos(2 * np.pi * t / 52)
    x = sm.add_constant(x)
    if np.linalg.matrix_rank(x.to_numpy()) < x.shape[1]:
        return DemandFit(product, False, "price moves can't be separated from other effects", n)

    # Channels share weekly shocks, so standard errors are clustered by week.
    res = sm.OLS(np.log(d["units"]), x).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["week"])[0]}
    )
    e, se = float(res.params["lp"]), float(res.bse["lp"])
    has_promo = "promo" in x
    fit = DemandFit(
        product, True, "", n, e, se,
        float(res.params["promo"]) if has_promo else 0.0,
        float(res.bse["promo"]) if has_promo else 0.0,
        float(res.cov_params().loc["lp", "promo"]) if has_promo else 0.0,
        float(res.rsquared),
    )
    if not np.isfinite(se) or e >= 0:
        fit.ok, fit.reason = False, "the data shows no believable price response"
    elif se > 0.75:
        fit.ok, fit.reason = False, "the price response is too uncertain to use"
    return fit


@dataclass
class Baseline:
    price: float
    cost: float
    units: float  # per week
    low: float  # lowest and highest price seen, relative to today
    high: float

    @property
    def margin(self) -> float:
        return 1 - self.cost / self.price

    @property
    def profit(self) -> float:
        return self.units * (self.price - self.cost)


def baseline(df: pd.DataFrame, product: str) -> Baseline:
    """Recent weekly run rate, from non-promo weeks when there are any."""
    d = df[df["product"] == product]
    regular = d[d["promo"] == 0]
    regular = regular if len(regular) else d
    recent = regular[regular["week"].isin(sorted(regular["week"].unique())[-BASELINE_WEEKS:])]
    # Average each channel over the weeks it has, then add the channels up.
    ch = recent.groupby("channel").apply(
        lambda g: pd.Series({
            "units": g["units"].sum() / g["week"].nunique(),
            "price": np.average(g["price"], weights=g["units"]),
            "cost": np.average(g["unit_cost"], weights=g["units"]),
        }),
        include_groups=False,
    )
    now = d["channel"].map(ch["price"])
    relative = (d["price"] / now).dropna()
    return Baseline(
        float(np.average(ch["price"], weights=ch["units"])),
        float(np.average(ch["cost"], weights=ch["units"])),
        float(ch["units"].sum()),
        float(relative.quantile(0.01)), float(relative.quantile(0.99)),
    )


def simulate(base: Baseline, elasticity, change: float) -> dict:
    """Weekly effect of a price change. `elasticity` may be a number or an array."""
    units = base.units * (1 + change) ** elasticity
    price = base.price * (1 + change)
    return {
        "price": price,
        "units": units,
        "revenue": units * price,
        "profit": units * (price - base.cost),
        "margin": 1 - base.cost / price,
        "volume_change": units / base.units - 1,
    }


@dataclass
class PriceAdvice:
    product: str
    action: str  # RAISE, CUT, HOLD or TEST
    reason: str
    price_now: float
    price_new: float
    change: float
    elasticity: float | None
    elasticity_low: float | None
    elasticity_high: float | None
    margin_now: float
    margin_new: float
    units_now: float
    volume_change: float
    profit_now: float
    profit_gain: float  # per week
    gain_low: float
    gain_high: float
    confidence: float
    limited_by: str

    def as_dict(self) -> dict:
        return asdict(self)


def advise_price(df: pd.DataFrame, fit: DemandFit, rails: Guardrails) -> PriceAdvice:
    base = baseline(df, fit.product)

    def build(action, reason, change=0.0, e=None, low=0.0, high=0.0, conf=0.0, limited=""):
        s = simulate(base, e if e is not None else 0.0, change)
        ci = fit.ci if fit.ok else (None, None)
        return PriceAdvice(
            fit.product, action, reason, base.price, s["price"], change,
            fit.elasticity if fit.ok else None, ci[0], ci[1], base.margin, s["margin"],
            base.units, float(s["volume_change"]), base.profit,
            float(s["profit"] - base.profit), low, high, conf, limited,
        )

    if not fit.ok:
        return build("TEST", f"No reliable estimate: {fit.reason}. Run a price test first.")

    e = fit.elasticity
    steps = int(round(rails.max_change * 200))  # half-point grid
    grid = np.arange(-steps, steps + 1) / 200
    allowed = []
    for c in grid:
        s = simulate(base, e, c)
        # A product already below the floor may still move up towards it.
        margin_ok = s["margin"] >= rails.min_margin or (base.margin < rails.min_margin and c >= 0)
        if margin_ok and s["volume_change"] >= -rails.max_volume_loss - 1e-9:
            allowed.append((s["profit"], c))
    if not allowed:
        return build("HOLD", "No price move fits inside the guardrails.", e=e)
    _, best = max(allowed)
    best = float(best)

    draws = np.random.default_rng(0).normal(e, fit.std_error, DRAWS)
    gains = simulate(base, draws, best)["profit"] - base.profit
    low, high = (float(v) for v in np.quantile(gains, [0.05, 0.95]))
    conf = float((gains > 0).mean())
    gain = float(simulate(base, e, best)["profit"] - base.profit)

    if abs(best) < 0.01 or gain < 0.01 * base.profit:
        return build("HOLD", "Today's price is already close to the best one.", e=e)

    limited = ""
    if abs(abs(best) - steps / 200) < 1e-9:
        limited = "price change limit"
    elif best != max((simulate(base, e, c)["profit"], c) for c in grid)[1]:
        limited = "margin or volume guardrail"
    direction = "RAISE" if best > 0 else "CUT"
    args = dict(change=best, e=e, low=low, high=high, conf=conf, limited=limited)
    if not base.low - 0.005 <= 1 + best <= base.high + 0.005:
        return build("TEST", f"{direction.title()} looks profitable, but this price is outside "
                     "the range seen in the data.", **args)
    if conf < rails.min_confidence:
        return build("TEST", f"{direction.title()} looks profitable, but the evidence is weak.",
                     **args)
    why = ("Demand is not very price sensitive." if e > -1 else
           "Margin gained outweighs volume lost." if best > 0 else
           "Demand is price sensitive, so extra volume outweighs the lower margin.")
    return build(direction, why, **args)


def promo_review(df: pd.DataFrame, fit: DemandFit) -> dict | None:
    """Compare promo weeks with what the model expects at list price, without a promo."""
    d = df[(df["product"] == fit.product) & (df["promo"] == 1)]
    if d.empty:
        return None
    out = {"product": fit.product, "promo_weeks": int(len(d)),
           "avg_discount": float(1 - (d["price"] * d["units"]).sum()
                                 / (d["list_price"] * d["units"]).sum()),
           "verdict": "TEST", "incremental_profit": None, "confidence": None,
           "volume_lift": None, "breakeven_lift": None, "discount_cost": None}
    if not fit.ok or len(d) < 4:
        return out
    rng = np.random.default_rng(1)
    cov = [[fit.std_error**2, fit.cov], [fit.cov, fit.promo_se**2]]
    draws = rng.multivariate_normal([fit.elasticity, fit.promo_lift], cov, 1000)
    ratio = np.log(d["price"] / d["list_price"]).to_numpy()
    units = d["units"].to_numpy(float)
    price, listp, cost = (d[c].to_numpy() for c in ["price", "list_price", "unit_cost"])

    def gain(e, b):
        without = units / np.exp(e * ratio + b)
        return (units * (price - cost) - without * (listp - cost)).sum(), without.sum()

    point, without = gain(fit.elasticity, fit.promo_lift)
    conf = float(np.mean([gain(e, b)[0] > 0 for e, b in draws]))
    promo_profit = (units * (price - cost)).sum() / units.sum()
    list_profit = (units * (listp - cost)).sum() / units.sum()
    out.update(
        incremental_profit=float(point), confidence=conf,
        volume_lift=float(units.sum() / without - 1),
        breakeven_lift=float(list_profit / promo_profit - 1) if promo_profit > 0 else None,
        discount_cost=float((units * (listp - price)).sum()),
        verdict="KEEP" if conf >= 0.8 else "STOP" if conf <= 0.2 else "TEST",
    )
    return out


def growth_review(df: pd.DataFrame) -> dict:
    """Split the change in gross profit into price, cost, volume and mix effects."""
    weeks = sorted(df["week"].unique())
    span = min(13, len(weeks) // 2)
    now_weeks = weeks[-span:]
    if len(weeks) >= 52 + span:
        then_weeks = weeks[-52 - span : -52]
        label = f"last {span} weeks vs the same weeks a year ago"
    else:
        then_weeks = weeks[-2 * span : -span]
        label = f"last {span} weeks vs the {span} weeks before (not adjusted for season)"

    def total(which):
        d = df[df["week"].isin(which)].assign(
            rev=lambda x: x["price"] * x["units"], cst=lambda x: x["unit_cost"] * x["units"])
        return d.groupby(["product", "channel"])[["units", "rev", "cst"]].sum()

    j = total(then_weeks).add_suffix("0").join(total(now_weeks).add_suffix("1"), how="outer").fillna(0)
    for k in "01":
        j[f"p{k}"] = j[f"rev{k}"] / j[f"units{k}"].replace(0, np.nan)
        j[f"c{k}"] = j[f"cst{k}"] / j[f"units{k}"].replace(0, np.nan)
    j["p0"], j["c0"] = j["p0"].fillna(j["p1"]), j["c0"].fillna(j["c1"])
    j["p1"], j["c1"] = j["p1"].fillna(j["p0"]), j["c1"].fillna(j["c0"])

    gp0, gp1 = (j["rev0"] - j["cst0"]).sum(), (j["rev1"] - j["cst1"]).sum()
    q0, q1 = j["units0"].sum(), j["units1"].sum()
    price = (j["units1"] * (j["p1"] - j["p0"])).sum()
    cost = -(j["units1"] * (j["c1"] - j["c0"])).sum()
    volume = (q1 - q0) * gp0 / q0
    mix = (j["units1"] * (j["p0"] - j["c0"])).sum() - q1 * gp0 / q0

    ch = j.groupby("channel")[["rev0", "rev1", "cst1"]].sum()
    channels = []
    margin_all = 1 - ch["cst1"].sum() / ch["rev1"].sum()
    growth_all = ch["rev1"].sum() / ch["rev0"].sum() - 1
    for name, r in ch.iterrows():
        growth = r["rev1"] / r["rev0"] - 1 if r["rev0"] else None
        margin = 1 - r["cst1"] / r["rev1"] if r["rev1"] else None
        fast = growth is None or growth >= growth_all
        rich = margin is not None and margin >= margin_all
        role = ("Invest" if fast and rich else "Fix margin" if fast else
                "Protect" if rich else "Review")
        channels.append({"channel": name, "revenue_share": r["rev1"] / ch["rev1"].sum(),
                         "growth": growth, "margin": margin, "role": role})
    return {
        "period": label, "profit_then": float(gp0), "profit_now": float(gp1),
        "bridge": {"Volume": float(volume), "Mix": float(mix), "Price": float(price),
                   "Unit cost": float(cost)},
        "channels": sorted(channels, key=lambda c: -c["revenue_share"]),
    }
