"""Create the synthetic sample dataset and policy PDF.

The company ("Pahadi Pantry") is fictional. Because we set the true price
elasticities here, the test suite can check that the model recovers them.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "sample_data"

# price, unit cost, true elasticity, noise, does the list price ever move?
PRODUCTS = {
    "Millet Cookies": (120, 62, -0.7, 0.07, True),
    "Trail Mix": (260, 150, -2.0, 0.07, True),
    "Herbal Tea": (180, 70, -2.6, 0.07, True),
    "Protein Bar": (90, 55, -2.5, 0.07, True),
    "Cold-Pressed Juice": (150, 105, -1.8, 0.22, False),
}
TRUE_ELASTICITY = {k: v[2] for k, v in PRODUCTS.items()}
TRUE_PROMO_LIFT = 0.15

# base weekly units, weekly growth, price index, cost index
CHANNELS = {
    "Modern Trade": (900, -0.0010, 1.00, 1.00),
    "Quick Commerce": (420, 0.0060, 1.03, 1.05),
    "D2C Website": (240, 0.0015, 0.98, 1.08),
}


def make_sales(weeks: int = 104, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end="2026-11-30", periods=weeks, freq="W-MON")
    rows = []
    for product, (price, cost, elasticity, noise, moves) in PRODUCTS.items():
        # List price steps around its base level and ends on the base price.
        index = np.ones(weeks)
        if moves:
            week = 0
            while week < weeks - 10:
                length = int(rng.integers(5, 10))
                index[week : week + length] = 1 + rng.uniform(-0.12, 0.12)
                week += length
            index[weeks - 10 :] = 1.0
        shock = rng.normal(0, 0.04, weeks)
        for channel, (base, growth, price_ix, cost_ix) in CHANNELS.items():
            on_promo = rng.random(weeks) < (0.14 if moves else 0.02)
            depth = rng.choice([0.10, 0.15, 0.20, 0.25], weeks) * on_promo
            for w in range(weeks):
                list_price = round(price * index[w] * price_ix, 2)
                paid = round(list_price * (1 - depth[w]), 2)
                unit_cost = round(cost * cost_ix * (0.94 + 0.06 * w / (weeks - 1)), 2)
                log_units = (
                    np.log(base)
                    + elasticity * np.log(paid / (price * price_ix))
                    + TRUE_PROMO_LIFT * on_promo[w]
                    + growth * w
                    + 0.08 * np.sin(2 * np.pi * w / 52)
                    + shock[w]
                    + rng.normal(0, noise)
                )
                rows.append(
                    {
                        "week": dates[w].date().isoformat(),
                        "product": product,
                        "channel": channel,
                        "list_price": list_price,
                        "price": paid,
                        "units": int(round(np.exp(log_units))),
                        "unit_cost": unit_cost,
                        "promo": int(on_promo[w]),
                    }
                )
    return pd.DataFrame(rows)


POLICY = [
    (
        "Pahadi Pantry: Pricing Policy FY27 (fictional sample document)",
        [
            "1. Purpose. This policy governs list price changes and trade promotions in all channels.",
            "2. Price moves. A list price change must not exceed 6% in any single quarter. "
            "Larger moves need written approval from the Commercial Director.",
            "3. Margin. Gross margin must stay at least 30% on every product after any price change.",
            "4. Notice. Modern Trade partners must receive 45 days of written notice before a new "
            "list price takes effect. Quick Commerce platforms need 14 days.",
        ],
    ),
    (
        "Promotion rules and customer insight",
        [
            "5. Promotions. Every promotion needs a control store group or a control period, and a "
            "review of incremental profit within three weeks of closing.",
            "6. Insight. In the 2026 shopper survey, buyers of Millet Cookies named taste and "
            "ingredients as their main reasons to buy. Herbal Tea buyers often compared prices "
            "with other brands before choosing.",
            "7. Competition. Two regional tea brands launched smaller entry packs this year. "
            "The sales team expects more price competition in Quick Commerce.",
        ],
    ),
]


def make_policy_pdf(path: Path) -> None:
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    story = []
    for i, (title, paragraphs) in enumerate(POLICY):
        if i:
            story.append(PageBreak())
        story += [Paragraph(title, styles["Heading1"]), Spacer(1, 12)]
        for text in paragraphs:
            story += [Paragraph(text, styles["BodyText"]), Spacer(1, 8)]
    SimpleDocTemplate(str(path), title="Pricing Policy FY27 (fictional)").build(story)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    make_sales().to_csv(OUT / "sales.csv", index=False)
    make_policy_pdf(OUT / "pricing_policy.pdf")
    print("Sample files written to", OUT)
