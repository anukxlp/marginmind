"""MarginMind: Streamlit app. Run with `streamlit run app.py`."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from marginmind import analytics as an
from marginmind import charts
from marginmind.agents import Context, chance, delta, money, pct, run
from marginmind.ask import answer
from marginmind.data import DataError, prepare
from marginmind.llm import LLM, PROVIDERS
from marginmind.rag import DocumentIndex

SAMPLE = Path(__file__).parent / "sample_data"
QUESTIONS = [
    "How should we change prices and promotions to grow profit next quarter?",
    "Which products can take a price increase?",
    "Did our discounts pay back?",
    "What is driving our profit, and which channels should we invest in?",
]
ICONS = {"RAISE": "▲ Raise", "CUT": "▼ Cut", "HOLD": "● Hold", "TEST": "◆ Test first",
         "KEEP": "✓ Keep", "STOP": "✕ Stop"}

st.set_page_config(page_title="MarginMind", page_icon="📈", layout="wide")


def md(text: str) -> None:
    # A dollar sign starts a formula in Streamlit, and [P1] can look like a link.
    st.markdown(re.sub(r"(?<!\\)\$", r"\\$", text))


def show(fig, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


@st.cache_data
def sample_bytes(name: str) -> bytes:
    return (SAMPLE / name).read_bytes()


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Setup")
    source = st.radio("Sales data", ["Sample company", "Upload my own"], horizontal=True)
    upload, docs = None, []
    if source == "Upload my own":
        upload = st.file_uploader("Sales file", type=["csv", "xlsx"])
        docs = st.file_uploader("Policy or market documents (optional)",
                                type=["pdf", "txt", "md"], accept_multiple_files=True)
        st.download_button("Download the CSV format", sample_bytes("sales.csv"),
                           "sales_format.csv", "text/csv")
    else:
        st.caption("Pahadi Pantry is a made-up snacks and drinks brand: 5 products, 3 channels, "
                   "2 years of weekly sales, plus a 2-page pricing policy.")

    provider = st.selectbox("AI model", ["Demo mode (no key)", *PROVIDERS])
    llm = None
    if provider in PROVIDERS:
        info = PROVIDERS[provider]
        model = st.text_input("Model name", info["model"], key=f"model_{provider}")
        key = ""
        if info["env"]:
            key = st.text_input("API key", type="password", key=f"key_{provider}",
                                help="Kept only for this browser session.")
            key = key.strip() or os.getenv(info["env"], "")
            st.caption(f"[Get a key]({info['key_page']}). The question, results and matching "
                       f"document extracts are sent to {provider}. Raw sales rows are not.")
        else:
            st.caption("Works only when you run the app on the same computer as Ollama.")
        if key or not info["env"]:
            llm = LLM(provider, model.strip(), key)
        else:
            st.info("Add a key to use this model. Until then, demo mode is used.")
    else:
        st.caption("The maths is the same. Written rules replace the AI model.")

    st.subheader("Guardrails")
    rails = an.Guardrails(
        max_change=st.slider("Largest price move", 2, 25, 10, format="%d%%") / 100,
        min_margin=st.slider("Lowest gross margin", 0, 70, 25, format="%d%%") / 100,
        max_volume_loss=st.slider("Largest volume loss", 5, 50, 20, format="%d%%") / 100,
    )
    currency = st.selectbox("Currency", ["₹", "$", "€", "£"])

# -------------------------------------------------------------------- top
st.title("MarginMind")
st.write("A team of AI agents that reads your sales data, tests prices and promotions, and argues "
         "with its own advice before giving it to you.")

pick = st.selectbox("Question", QUESTIONS, accept_new_options=True,
                    help="Pick one, or type your own and press Enter.")
clicked = st.button("Run analysis", type="primary")

# These boxes always exist, so the tabs below keep their place when the page reruns.
status_box, notice_box = st.container(), st.container()

files = [(f.name, f.file_id) for f in docs or []]
settings = (source, upload.file_id if upload else None, str(files), provider, llm is not None,
            llm.model if llm else "", str(rails), currency, pick)
first_visit = "result" not in st.session_state and source == "Sample company" and llm is None


def load() -> Context:
    if source == "Sample company":
        raw = pd.read_csv(SAMPLE / "sales.csv")
    elif upload is None:
        raise DataError("Upload a sales file first, or switch to the sample company.")
    else:
        try:
            raw = (pd.read_excel(upload) if upload.name.lower().endswith("xlsx")
                   else pd.read_csv(upload))
        except Exception:
            raise DataError("That file could not be read. Save it as a CSV and retry.") from None
    df, report = prepare(raw)
    if len(report.products) > 60:
        raise DataError("Please limit the file to 60 products.")
    index = DocumentIndex()
    if source == "Sample company":
        index.add("pricing_policy.pdf", sample_bytes("pricing_policy.pdf"))
    for f in docs or []:
        index.add(f.name, f.getvalue())
    report.notes += index.warnings
    st.session_state.report = report
    return Context(df, rails, index, llm, currency)


if clicked or first_visit:
    try:
        with status_box, st.status("Agents at work", expanded=True) as status:
            context = load()
            result = run(context, pick or QUESTIONS[0],
                         lambda e: md(f"**{e['agent']}:** {e['did']}"))
            status.update(label="Analysis finished", state="complete", expanded=False)
        st.session_state.update(result=result, context=context, settings=settings, chat=[])
    except DataError as err:
        status.update(label="Stopped", state="error")
        notice_box.error(str(err))

if "result" not in st.session_state:
    st.stop()

result, ctx = st.session_state.result, st.session_state.context
results, facts, cur = result["results"], result["facts"], ctx.currency
if st.session_state.settings != settings:
    notice_box.warning("You changed the setup. Run the analysis again to update the results below.")
for note in st.session_state.report.notes:
    notice_box.info(note)

# --------------------------------------------------------------- headline
if "pricing" in results:
    advice = results["pricing"]
    moves = [a for a in advice if a["action"] in ("RAISE", "CUT")]
    now, gain = sum(a["profit_now"] for a in advice), sum(a["profit_gain"] for a in moves)
    # A horizontal container wraps on narrow screens, so the figures are never cut off.
    with st.container(horizontal=True, gap="large"):
        st.metric("Gross profit per week", money(now, cur), width="content")
        st.metric("Modelled gain per week", money(gain, cur), pct(gain / now, True) if gain else None,
                  width="content")
        st.metric("Prices to change", f"{len(moves)} of {len(advice)}", width="content")
        st.metric("Need a test first", sum(a["action"] == "TEST" for a in advice), width="content")

tabs = st.tabs(["Decision", "Pricing", "Promotions", "Growth", "Ask", "How it worked"])

with tabs[0]:
    left, right = st.columns([3, 2], gap="large")
    with left:
        md(result["memo"].replace("### ", "#### "))
        st.download_button("Download memo", result["memo"], "marginmind_memo.md", "text/markdown")
    with right:
        st.markdown("#### The critic's challenges")
        for c in result["challenges"] or ["No challenges were raised."]:
            md(f"- {c}")
        with st.expander("Evidence behind each reference"):
            for k, v in facts.items():
                md(f"**{k}.** {v}")

with tabs[1]:
    if "pricing" not in results:
        st.write("The planner didn't need pricing for this question.")
    else:
        st.dataframe(pd.DataFrame([{
            "Product": a["product"], "Decision": ICONS[a["action"]],
            "Price now": f"{cur}{a['price_now']:,.0f}",
            "Modelled price": f"{cur}{a['price_new']:,.0f}" if a["change"] else "",
            "Change": pct(a["change"], True) if a["change"] else "",
            "Volume": pct(a["volume_change"], True) if a["change"] else "",
            "Profit change per week": delta(a["profit_gain"], cur) if a["change"] else "",
            "Chance of a gain": chance(a["confidence"]) if a["change"] else "",
        } for a in advice]), hide_index=True, width="stretch")
        st.subheader("How sensitive are customers to price?")
        if any(a["elasticity"] is not None for a in advice):
            show(charts.elasticity(advice), "elasticity")
            st.caption("At -2, a 1% price rise loses about 2% of volume. Lines show the 95% range.")
        usable = [p for p, f in ctx.fits.items() if f.ok]
        if usable:
            st.subheader("Where is profit highest?")
            product = st.selectbox("Product", usable)
            best = next(a["change"] for a in advice if a["product"] == product)
            limit = result["rails"].max_change
            show(charts.profit_curve(an.baseline(ctx.df, product), ctx.fits[product], best, limit,
                                     cur), "curve")
            st.caption(f"Shading is the 90% range. Dashed lines are the {pct(limit)} price limit.")

with tabs[2]:
    rows = results.get("promo")
    if not rows:
        st.write("No promotions were analysed for this question.")
    else:
        judged = sorted((r for r in rows if r["incremental_profit"] is not None),
                        key=lambda r: -r["incremental_profit"])
        st.subheader("Did discounts add profit?")
        if judged:
            show(charts.signed_bars([r["product"] for r in judged],
                                    [r["incremental_profit"] for r in judged], cur,
                                    "Extra gross profit from promos, whole period"), "promo")
        st.dataframe(pd.DataFrame([{
            "Product": r["product"], "Decision": ICONS[r["verdict"]],
            "Channel-weeks on promo": r["promo_weeks"], "Average discount": pct(r["avg_discount"]),
            "Volume lift": "" if r["volume_lift"] is None else pct(r["volume_lift"]),
            "Lift to break even": "" if r["breakeven_lift"] is None else pct(r["breakeven_lift"]),
            "Chance it paid back": "" if r["confidence"] is None else chance(r["confidence"]),
        } for r in rows]), hide_index=True, width="stretch")
        st.caption("Shoppers who stock up during a promo and buy less later are not modelled, so "
                   "real results may be lower.")

with tabs[3]:
    g = results.get("growth")
    if not g:
        st.write("The planner didn't need growth analysis for this question.")
    else:
        st.subheader("What changed gross profit?")
        a, b = st.columns(2)
        a.metric("Before", money(g["profit_then"], cur))
        b.metric("Now", money(g["profit_now"], cur),
                 pct(g["profit_now"] / g["profit_then"] - 1, True) if g["profit_then"] > 0 else None)
        st.caption(g["period"].capitalize())
        show(charts.signed_bars(list(g["bridge"]), list(g["bridge"].values()), cur,
                                "Effect on gross profit"), "bridge")
        st.subheader("Channel roles")
        st.dataframe(pd.DataFrame([{
            "Channel": c["channel"], "Role": c["role"],
            "Share of revenue": pct(c["revenue_share"]),
            "Revenue growth": "New" if c["growth"] is None else pct(c["growth"], True),
            "Gross margin": "" if c["margin"] is None else pct(c["margin"]),
        } for c in g["channels"]]), hide_index=True, width="stretch")

with tabs[4]:
    st.write("Ask a follow-up. The agent picks a tool, runs it, and answers from the result.")
    name = next((p for p, f in ctx.fits.items() if f.ok), next(iter(ctx.fits)))
    st.caption(f"Try: What if we raise {name} by 5%? · Did {name} promos pay back?")
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            md(m["text"])
            if m.get("steps"):
                with st.expander("Tools used"):
                    for s in m["steps"]:
                        st.code(f"{s['tool']} {s['args']}\n{s['result']}", language=None, wrap_lines=True)
    if q := st.chat_input("Ask about a price, a promo or a document"):
        with st.spinner("Working"):
            text, steps = answer(ctx, result["rails"], q[:1000])
        st.session_state.chat += [{"role": "user", "text": q[:1000]},
                                  {"role": "assistant", "text": text, "steps": steps}]
        st.rerun()

with tabs[5]:
    st.write("Every step the agents took, in order.")
    for i, t in enumerate(result["trace"], 1):
        md(f"{i}. **{t['agent']}** ({t['mode']}): {t['did']}")
    r = st.session_state.report
    st.caption(f"Data used: {r.rows_used:,} weekly rows, {r.weeks} weeks, {len(r.products)} "
               f"products, {len(r.channels)} channel(s). Final guardrails: price move up to "
               f"{pct(result['rails'].max_change)}, margin at least "
               f"{pct(result['rails'].min_margin)}.")
