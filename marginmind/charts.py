"""Plotly charts. Colours come from a palette checked for colour-blind readers."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from . import analytics as an

BLUE, RED, GRAY = "#257de0", "#dc3c3d", "#8a8a8a"
GRID = "rgba(128,128,128,0.2)"


def _style(fig: go.Figure, height: int = 340, x: str = "", y: str = "") -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=30, t=20, b=10), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", bargap=0.5)
    fig.update_xaxes(title=x, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title=y, gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def elasticity(advice: list[dict]) -> go.Figure:
    rows = sorted((a for a in advice if a["elasticity"] is not None),
                  key=lambda a: a["elasticity"], reverse=True)
    fig = go.Figure(go.Scatter(
        x=[a["elasticity"] for a in rows], y=[a["product"] for a in rows], mode="markers",
        marker=dict(size=11, color=BLUE),
        error_x=dict(type="data", symmetric=False, color=BLUE, thickness=2, width=0,
                     array=[a["elasticity_high"] - a["elasticity"] for a in rows],
                     arrayminus=[a["elasticity"] - a["elasticity_low"] for a in rows]),
        hovertemplate="%{y}<br>Elasticity %{x:.2f}<extra></extra>"))
    fig.add_vline(x=-1, line=dict(color=GRAY, width=1.5, dash="6px,4px"),
                  annotation_text="-1: revenue stays flat", annotation_position="top")
    fig = _style(fig, 90 + 48 * max(len(rows), 2), "Price elasticity (further left is more sensitive)")
    return fig.update_layout(margin_t=35)


def profit_curve(base: an.Baseline, fit: an.DemandFit, best: float, limit: float,
                 cur: str) -> go.Figure:
    span = max(0.15, limit + 0.03)
    x = np.linspace(-span, span, 121)
    line = [an.simulate(base, fit.elasticity, c)["profit"] for c in x]
    draws = np.random.default_rng(0).normal(fit.elasticity, fit.std_error, 1000)
    sims = np.array([an.simulate(base, draws, c)["profit"] for c in x])
    low, high = np.quantile(sims, [0.05, 0.95], axis=1)
    fig = go.Figure()
    fig.add_scatter(x=np.r_[x, x[::-1]] * 100, y=np.r_[high, low[::-1]], fill="toself",
                    fillcolor="rgba(37,125,224,0.12)", line_width=0, hoverinfo="skip")
    fig.add_scatter(x=x * 100, y=line, mode="lines", line=dict(color=BLUE, width=2),
                    hovertemplate="Price %{x:+.1f}%<br>Profit " + cur + "%{y:,.0f} a week"
                                  "<extra></extra>")
    points = [(0.0, "Today", GRAY)] + ([(best, "Modelled", BLUE)] if best else [])
    for c, label, color in points:
        fig.add_scatter(x=[c * 100], y=[an.simulate(base, fit.elasticity, c)["profit"]],
                        mode="markers+text", text=[label], textposition="top right",
                        marker=dict(size=11, color=color, line=dict(color="white", width=2)),
                        hoverinfo="skip")
    for edge in (-limit, limit):
        fig.add_vline(x=edge * 100, line=dict(color=GRAY, width=1.5, dash="6px,4px"))
    fig.update_xaxes(ticksuffix="%")
    fig.update_yaxes(tickprefix=cur, tickformat="~s")
    return _style(fig, 360, "Price change", "Gross profit per week")


def signed_bars(names: list[str], values: list[float], cur: str, axis: str) -> go.Figure:
    names, values = names[::-1], values[::-1]
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", marker_color=[BLUE if v >= 0 else RED for v in values],
        marker_cornerradius=4, cliponaxis=False,
        text=[f"{'-' if v < 0 else '+'}{cur}{abs(v):,.0f}" for v in values],
        textposition="outside", hovertemplate="%{y}<br>%{text}<extra></extra>"))
    top, bottom = max([*values, 0]), min([*values, 0])
    room = (top - bottom or 1) * 0.22
    fig.add_vline(x=0, line=dict(color=GRAY, width=1))
    fig.update_xaxes(range=[bottom - (room if bottom < 0 else 0), top + room],
                     tickformat="~s")
    fig = _style(fig, 90 + 44 * max(len(names), 2), f"{axis} ({cur})")
    return fig.update_yaxes(showgrid=False)
