"""Plotly figures. Colour stands for one thing everywhere: blue = in possession or the selected player, orange = out of possession or the comparison."""
from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go

PALETTE = {"light": {"series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"], "ink": "#191919", "muted": "#666666", "grid": "#e6e6e6", "surface": "#ffffff", "band": "#c9c9c9"},
           "dark": {"series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"], "ink": "#efefef", "muted": "#9c9c9c", "grid": "#333333", "surface": "#191919", "band": "#5a5a5a"}}


def _figure(c: dict, height: int, x_title: str = "", legend: bool = False, **x) -> go.Figure:
    f = go.Figure()
    f.update_layout(height=height, margin=dict(l=8, r=24, t=34 if legend else 10, b=44 if x_title else 28), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Source Sans, Source Sans Pro, Segoe UI, sans-serif", color=c["ink"], size=14),
                    showlegend=legend, legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, traceorder="normal", font=dict(color=c["ink"])), hoverlabel=dict(font_size=13), bargap=0.35, bargroupgap=0.08)
    f.update_xaxes(title=dict(text=x_title, font=dict(color=c["muted"], size=12)), gridcolor=c["grid"], zeroline=False, tickfont=dict(color=c["muted"]), **x)
    f.update_yaxes(showgrid=False, zeroline=False, automargin=True, ticksuffix="  ", tickfont=dict(color=c["ink"]))
    return f


def role_bars(ip: dict[str, float], oop: dict[str, float], c: dict) -> go.Figure:
    """Both axes of one player: fit 0-100 inside the position group."""
    f = _figure(c, 90 + 34 * (len(ip) + len(oop)), "Fit, 0-100 (50 = middle of the position group)", True, range=[0, 108], tickvals=[0, 25, 50, 75, 100])
    for name, x, colour in (("In possession", ip, c["series"][0]), ("Out of possession", oop, c["series"][1])):
        f.add_bar(name=name, y=list(x), x=list(x.values()), orientation="h", marker=dict(color=colour, cornerradius=4), text=[f"{v:.0f}" for v in x.values()], textposition="outside",
                  textfont=dict(color=c["ink"]), cliponaxis=False, hovertemplate="%{y}: %{x:.1f}<extra>" + name + "</extra>")
    f.update_layout(barmode="overlay")
    f.add_vline(x=50, line=dict(color=c["muted"], width=1, dash="dot"))
    f.update_yaxes(autorange="reversed")
    return f


def comparison_bars(labels: list[str], a: list[float], b: list[float], names: tuple[str, str], c: dict) -> go.Figure:
    f = _figure(c, 90 + 48 * len(labels), "Role fit, 0-100", True, range=[0, 108], tickvals=[0, 25, 50, 75, 100])
    for name, v, colour in ((names[0], a, c["series"][0]), (names[1], b, c["series"][1])):
        f.add_bar(name=name, y=labels, x=v, orientation="h", marker=dict(color=colour, cornerradius=4), text=[f"{x:.0f}" for x in v], textposition="outside", textfont=dict(color=c["ink"]), cliponaxis=False,
                  hovertemplate="%{y}: %{x:.1f}<extra>" + name + "</extra>")
    f.update_yaxes(autorange="reversed")
    return f


def value_bands(t: pd.DataFrame, c: dict) -> go.Figure:
    """Fair value P20-P80 (bar), median (dot) and listed price (diamond) in EUR m, log scale. First row = the player."""
    m = t[["fair_value_low_eur", "fair_value_mid_eur", "fair_value_high_eur", "mv_entry_eur"]] / 1e6
    lo, hi = m.min().min() / 1.15, m.max().max() * 1.15
    steps = (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200) if hi / lo > 8 else (0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300)
    ticks = [v for v in steps if lo <= v <= hi]
    f = _figure(c, 90 + 38 * len(t), "EUR m, log scale", True, type="log", range=[math.log10(lo), math.log10(hi)], tickvals=ticks, ticktext=[f"{v:g}" for v in ticks])
    y = t["label"].tolist()
    band_x, band_y = [], []
    for name, lo, hi in zip(y, m["fair_value_low_eur"], m["fair_value_high_eur"]):
        band_x += [lo, hi, None]
        band_y += [name, name, None]
    f.add_scatter(name="Fair value P20-P80", x=band_x, y=band_y, mode="lines", line=dict(color=c["band"], width=8), hoverinfo="skip")
    f.add_scatter(name="Fair value, median", x=m["fair_value_mid_eur"], y=y, mode="markers", marker=dict(color=c["series"][0], size=11, line=dict(color=c["surface"], width=2)),
                  customdata=m[["fair_value_low_eur", "fair_value_high_eur"]], hovertemplate="%{y}<br>fair value €%{x:.1f}m (€%{customdata[0]:.1f}m to €%{customdata[1]:.1f}m)<extra></extra>")
    f.add_scatter(name="Listed price", x=m["mv_entry_eur"], y=y, mode="markers", marker=dict(color=c["series"][1], size=12, symbol="diamond", line=dict(color=c["surface"], width=2)),
                  hovertemplate="%{y}<br>listed €%{x:.1f}m<extra></extra>")
    f.update_yaxes(autorange="reversed", categoryorder="array", categoryarray=y)
    return f


def shot_origin(parts: dict[str, float], c: dict) -> go.Figure:
    """Season xG by origin as one stacked bar."""
    f = _figure(c, 130, "Expected goals (Understat)", True)
    for (name, v), colour in zip(parts.items(), c["series"]):
        f.add_bar(name=name, y=["xG"], x=[v], orientation="h", marker=dict(color=colour, line=dict(color=c["surface"], width=2)), hovertemplate=f"{name}: %{{x:.2f}} xG<extra></extra>")
    f.update_layout(barmode="stack")
    f.update_yaxes(visible=False)
    return f


def intervals(series: dict[str, pd.DataFrame], c: dict, x_title: str, zero: float | None = 0.0, log: bool = False, suffix: str = "", nd: int = 2) -> go.Figure:
    """Estimates with 95% intervals. Each frame has label, value, lo, hi and, if known, n. Several series share the rows."""
    rows = list(dict.fromkeys(x for t in series.values() for x in t["label"]))
    f = _figure(c, 80 + (36 if len(series) == 1 else 72) * len(rows), x_title, len(series) > 1, **(dict(type="log", tickvals=[0.5, 0.75, 1, 1.5, 2, 3], ticktext=["0.5", "0.75", "1", "1.5", "2", "3"]) if log else {}))
    step = 0.0 if len(series) == 1 else 0.13
    for k, (name, t) in enumerate(series.items()):
        off = (k - (len(series) - 1) / 2) * 2 * step
        t = t.assign(y=[rows.index(x) + off for x in t["label"]], n=t["n"] if "n" in t else None)
        note = [f"{v:+.{nd}f}{suffix}" if not log and zero == 0 else f"{v:.{nd}f}{suffix}" for v in t["value"]]
        f.add_scatter(name=name, x=t["value"], y=t["y"], mode="markers+text", text=note, textposition="bottom center" if k else "top center", textfont=dict(color=c["ink"], size=13), marker=dict(color=c["series"][k], size=10),
                      error_x=dict(type="data", symmetric=False, array=t["hi"] - t["value"], arrayminus=t["value"] - t["lo"], color=c["series"][k], thickness=2, width=0),
                      customdata=t[["label", "lo", "hi", "n"]], hovertemplate=f"%{{customdata[0]}}<br>%{{x:.{nd}f}}{suffix}, 95% CI %{{customdata[1]:.{nd}f}} to %{{customdata[2]:.{nd}f}}{suffix}<br>n = %{{customdata[3]}}<extra>{name}</extra>")
    if zero is not None:
        f.add_vline(x=zero, line=dict(color=c["muted"], width=1))
    f.update_yaxes(tickvals=list(range(len(rows))), ticktext=rows, range=[len(rows) - 0.45, -0.65])
    return f


def ladder(t: pd.DataFrame, c: dict) -> go.Figure:
    """Next-season rank correlation per signal, outfield and goalkeepers."""
    f = _figure(c, 90 + 30 * len(t), "Next-season rank correlation (1 = repeats exactly, 0 = no memory)", True, range=[0, 1])
    for kind, colour in (("Outfield", c["series"][0]), ("Goalkeepers", c["series"][1])):
        q = t[t["kind"].eq(kind)]
        f.add_bar(name=kind, y=q["label"], x=q["value"], orientation="h", marker=dict(color=colour, cornerradius=4), text=[f"{v:.2f}" for v in q["value"]], textposition="outside", cliponaxis=False,
                  textfont=dict(color=c["ink"]), customdata=q[["lo", "hi", "n"]], hovertemplate="%{y}: %{x:.2f}<br>95% CI %{customdata[0]:.2f} to %{customdata[1]:.2f}, n = %{customdata[2]}<extra></extra>")
    f.update_layout(barmode="overlay")
    f.update_yaxes(autorange="reversed", categoryorder="array", categoryarray=t["label"].tolist())
    return f


def injury_days(t: pd.DataFrame, c: dict) -> go.Figure:
    f = _figure(c, 210, "")
    f.add_bar(x=t["season"], y=t["days"], marker=dict(color=c["series"][0], cornerradius=4), text=t["days"], textposition="outside", textfont=dict(color=c["ink"]), cliponaxis=False, hovertemplate="%{x}: %{y} days<extra></extra>")
    f.update_xaxes(showgrid=False, type="category")
    f.update_yaxes(showgrid=True, gridcolor=c["grid"], title=dict(text="Days out", font=dict(color=c["muted"], size=12)), rangemode="tozero")
    return f
