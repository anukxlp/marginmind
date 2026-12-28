"""Load, clean and check sales data."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

REQUIRED = ["week", "product", "price", "units", "unit_cost"]
ALIASES = {
    "week": ["week", "date", "week_start", "order_date", "period"],
    "product": ["product", "sku", "item", "product_name"],
    "channel": ["channel", "segment", "region", "customer_segment"],
    "list_price": ["list_price", "mrp", "regular_price", "base_price"],
    "price": ["price", "net_price", "selling_price", "unit_price"],
    "units": ["units", "quantity", "qty", "units_sold", "volume"],
    "unit_cost": ["unit_cost", "cost", "cogs", "cogs_per_unit"],
    "promo": ["promo", "promotion", "on_promo", "is_promo"],
}


class DataError(ValueError):
    """The uploaded file can't be analysed. The message is safe to show users."""


@dataclass
class DataReport:
    rows_in: int
    rows_used: int
    weeks: int
    products: list[str]
    channels: list[str]
    notes: list[str] = field(default_factory=list)


def _rename(df: pd.DataFrame) -> pd.DataFrame:
    clean = {c: str(c).strip().lower().replace(" ", "_") for c in df.columns}
    df = df.rename(columns=clean)
    mapping = {}
    for target, options in ALIASES.items():
        found = next((o for o in options if o in df.columns), None)
        if found:
            mapping[found] = target
    return df[list(mapping)].rename(columns=mapping)


def _to_flag(s: pd.Series) -> pd.Series:
    text = s.astype(str).str.strip().str.lower()
    return text.isin(["1", "1.0", "true", "yes", "y"]).astype(int)


def _to_dates(s: pd.Series) -> tuple[pd.Series, str | None]:
    """Parse dates. For styles like 05/01/2026, work out if the day or month comes first."""
    text = s.astype(str).str.strip()
    parts = text.str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}\b")
    if parts[0].notna().mean() < 0.5:
        return pd.to_datetime(s, errors="coerce", format="mixed"), None
    month_first = parts[1].astype(float).max() > 12
    note = None
    if not month_first and parts[0].astype(float).max() <= 12:
        note = "Dates could be day-first or month-first. They were read as day-first (DD/MM/YYYY)."
    dates = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=not month_first)
    return dates, note


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, DataReport]:
    """Return weekly data (one row per week, product, channel, promo state)."""
    df = _rename(raw)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise DataError(
            f"Missing column(s): {', '.join(missing)}. The file needs: {', '.join(REQUIRED)}."
        )
    notes: list[str] = []
    rows_in = len(df)

    df["week"], date_note = _to_dates(df["week"])
    if date_note:
        notes.append(date_note)
    for col in ["price", "units", "unit_cost", "list_price"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "channel" not in df:
        df["channel"] = "All"
        notes.append("No channel column, so everything is analysed as one channel.")
    if "list_price" not in df:
        # The highest price in a rolling window stands in for the list price.
        df = df.sort_values("week")
        df["list_price"] = df.groupby(["product", "channel"])["price"].transform(
            lambda s: s.rolling(8, min_periods=1).max()
        )
        notes.append(
            "No list price column. It was estimated from recent peak prices, so read promo "
            "results with care."
        )
    df["list_price"] = df["list_price"].fillna(df["price"])
    if "promo" in df:
        df["promo"] = _to_flag(df["promo"])
    else:
        df["promo"] = (df["price"] < 0.97 * df["list_price"]).astype(int)
        notes.append("No promo column. Weeks priced over 3% below list were treated as promos.")

    ok = df[["week", "product", "channel", "price", "units", "unit_cost"]].notna().all(axis=1)
    ok &= (df["price"] > 0) & (df["units"] > 0) & (df["unit_cost"] >= 0)
    if (dropped := int((~ok).sum())) > 0:
        notes.append(f"Removed {dropped} row(s) with missing, zero or negative values.")
    df = df[ok].copy()
    before = len(df)
    df = df.drop_duplicates()
    if before != len(df):
        notes.append(f"Removed {before - len(df)} exact duplicate row(s).")
    if df.empty:
        raise DataError("No usable rows are left after cleaning.")

    df["product"] = df["product"].astype(str).str.strip()
    df["channel"] = df["channel"].astype(str).str.strip()
    df["week"] = df["week"].dt.to_period("W-SUN").dt.start_time
    for col in ["price", "list_price", "unit_cost"]:
        df[col] = df[col] * df["units"]
    df = df.groupby(["week", "product", "channel", "promo"], as_index=False)[
        ["price", "list_price", "unit_cost", "units"]
    ].sum()
    for col in ["price", "list_price", "unit_cost"]:
        df[col] = df[col] / df["units"]

    weeks = df["week"].nunique()
    if weeks < 12:
        raise DataError(f"Only {weeks} week(s) of data. At least 12 are needed.")
    if (df["unit_cost"] > df["price"]).mean() > 0.5:
        notes.append(
            "Unit cost is above price in most rows. Check that cost is per unit, not a total."
        )
    df = df.sort_values(["product", "channel", "week"]).reset_index(drop=True)
    return df, DataReport(
        rows_in, len(df), weeks, sorted(df["product"].unique()),
        sorted(df["channel"].unique()), notes,
    )
