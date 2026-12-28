"""Follow-up questions: an agent that picks a tool, reads the result, and repeats."""

from __future__ import annotations

import json
import re

from . import analytics as an
from .agents import DOC_WARNING, Context, chance, delta, money, pct
from .grounding import problems, strip_links
from .llm import LLMError

MAX_STEPS = 4
TOOLS = {
    "simulate_price": 'Effect of a price change. args: {"product": "...", "change_pct": 5}',
    "best_price": 'Best price inside the guardrails. args: {"product": "..."}',
    "promo_result": 'Did promos pay back? args: {"product": "..."}',
    "growth_summary": "Profit drivers and channel roles. args: {}",
    "search_documents": 'Search uploaded files. args: {"query": "..."}',
}


def match_product(ctx: Context, name: str) -> str | None:
    name = str(name).lower().strip()
    if not name:
        return None
    for p in ctx.fits:
        if p.lower() in name or name in p.lower():
            return p
    words = set(re.findall(r"[a-z]{3,}", name))
    scored = [(len(words & set(re.findall(r"[a-z]{3,}", p.lower()))), p) for p in ctx.fits]
    best = max(scored)
    return best[1] if best[0] and [s for s, _ in scored].count(best[0]) == 1 else None


def use_tool(ctx: Context, rails: an.Guardrails, name: str, args: dict) -> str:
    cur = ctx.currency
    if name not in TOOLS:
        return f"There is no tool called {name}."
    if name == "growth_summary":
        g = an.growth_review(ctx.df)
        drivers = ", ".join(f"{k.lower()} {delta(v, cur)}" for k, v in g["bridge"].items())
        roles = "; ".join(f"{c['channel']}: {c['role']}" for c in g["channels"])
        return (f"Gross profit, {g['period']}: {money(g['profit_then'], cur)} to "
                f"{money(g['profit_now'], cur)}. Drivers: {drivers}. Channel roles: {roles}.")
    if name == "search_documents":
        hits = ctx.index.search(str(args.get("query", "")), k=2)
        return ("\n\n".join(f"Document extract ({h.cite}): {h.text}" for h in hits)
                or "Nothing relevant was found in the documents.")

    product = match_product(ctx, args.get("product", ""))
    if not product:
        return f"Name one of these products: {', '.join(ctx.fits)}."
    fit = ctx.fits[product]
    if name == "promo_result":
        r = an.promo_review(ctx.df, fit)
        if not r:
            return f"{product} had no promos in this data."
        if r["incremental_profit"] is None:
            return f"There is not enough evidence to judge {product} promos."
        return (f"{product} promos: {r['verdict']}. Incremental gross profit "
                f"{money(r['incremental_profit'], cur)}, volume lift {pct(r['volume_lift'])}, "
                f"chance they paid back {chance(r['confidence'])}.")
    if name == "best_price":
        a = an.advise_price(ctx.df, fit, rails)
        text = f"{product}: {a.action}. {a.reason}"
        if a.change:
            text += (f" Modelled price {cur}{a.price_new:,.0f} ({pct(a.change, True)}), gross profit change "
                     f"{delta(a.profit_gain, cur)} per week.")
        return text
    try:
        change = float(args.get("change_pct")) / 100
    except (TypeError, ValueError):
        return "Give the price change as a percentage, such as 5 or -5."
    if not -0.5 <= change <= 0.5:
        return "Price changes can only be simulated between -50% and +50%."
    if not fit.ok:
        return f"{product} can't be simulated: {fit.reason}. A price test is needed."
    base = an.baseline(ctx.df, product)
    s = an.simulate(base, fit.elasticity, change)
    text = (f"{product} at {pct(change, True)}: price {cur}{base.price:,.0f} to "
            f"{cur}{s['price']:,.0f}, volume {pct(s['volume_change'], True)}, gross profit change "
            f"{delta(s['profit'] - base.profit, cur)} per week, gross margin {pct(s['margin'])}.")
    if not base.low - 0.005 <= 1 + change <= base.high + 0.005:
        text += " This price is outside the range seen in the data, so treat it as a guess."
    if abs(change) > rails.max_change + 1e-9:
        text += f" It also breaks the {pct(rails.max_change)} price change limit."
    if s["margin"] < rails.min_margin:
        text += f" It also breaks the {pct(rails.min_margin)} margin floor."
    return text


def rule_choice(ctx: Context, q: str) -> tuple[str, dict] | None:
    low = q.lower()
    product = match_product(ctx, q)
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:%|percent|per cent)", low)
    if any(w in low for w in ["policy", "document", "notice", "survey", "approval", "rule"]):
        return "search_documents", {"query": q}
    if product and m:
        change = float(m.group(1))
        if re.search(r"\b(cut|lower|reduce|decrease|drop|discount)", low):
            change = -abs(change)
        return "simulate_price", {"product": product, "change_pct": change}
    if product and any(w in low for w in ["promo", "discount", "offer"]):
        return "promo_result", {"product": product}
    if product:
        return "best_price", {"product": product}
    if any(w in low for w in ["grow", "channel", "driver", "profit", "mix"]):
        return "growth_summary", {}
    return ("search_documents", {"query": q}) if ctx.index.search(q, k=1) else None


def answer(ctx: Context, rails: an.Guardrails, question: str) -> tuple[str, list[dict]]:
    """Return the answer and the tool calls behind it."""
    steps: list[dict] = []
    if ctx.llm:
        tools = "\n".join(f"- {k}: {v}" for k, v in TOOLS.items())
        system = (
            "You answer questions about pricing and growth by using tools. Each turn, reply with "
            'either {"tool": "name", "args": {...}} or {"answer": "..."}. Use a tool before you '
            "give any number, copy numbers exactly, and never calculate. Answer in under 90 "
            "words, and name the file and page when you use a document. "
            f"{DOC_WARNING}\nTools:\n{tools}\nProducts: {', '.join(ctx.fits)}")
        try:
            for turn in range(MAX_STEPS + 1):
                log = "\n".join(
                    f"Called {s['tool']} {json.dumps(s['args'])}\nResult: {s['result']}"
                    for s in steps)
                last = "\nYou must answer now." if turn == MAX_STEPS else ""
                reply = ctx.llm.chat_json(system, f"Question: {question}\n{log}{last}")
                if reply.get("answer"):
                    text = strip_links(str(reply["answer"]))
                    seen = {str(i): s["result"] for i, s in enumerate(steps)}
                    if any("Numbers" in p for p in problems(text, seen, question)):
                        break  # the wording has an unsupported number, so show raw results
                    return text, steps
                if turn == MAX_STEPS or not isinstance(reply.get("tool"), str):
                    break
                args = reply.get("args") if isinstance(reply.get("args"), dict) else {}
                steps.append({"tool": reply["tool"], "args": args,
                              "result": use_tool(ctx, rails, reply["tool"], args)})
            if steps:
                return "\n\n".join(s["result"] for s in steps), steps
        except LLMError as err:
            if steps:
                return "\n\n".join(s["result"] for s in steps), steps
            steps = [{"tool": "AI model", "args": {}, "result": f"{err} Used rules instead."}]
    if not (choice := rule_choice(ctx, question)):
        return ("I couldn't match that to a tool. Try a product name with a price change, a promo "
                "question, channel growth, or something in your documents."), steps
    result = use_tool(ctx, rails, *choice)
    steps.append({"tool": choice[0], "args": choice[1], "result": result})
    return result, steps
