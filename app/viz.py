"""Altair charts for the GNN Lab, in the brand's validated dark palette (same as the park app).

Entities keep their colour on every chart: your model is amber, the lab default teal, Optuna violet,
references grey. The grid map is diverging: teal where loading falls, amber where it rises, grey at zero
(validated pair; the brand's red stays reserved for status messages).
"""
from __future__ import annotations

import altair as alt
import pandas as pd

SURFACE = "#0e1a2b"
TEXT = "#f2f5f9"
SUBTEXT = "#9fb1c7"
CONTEXT = "#6f86a3"
GRID = "#1f3550"
NEUTRAL = "#5d6066"   # chroma-free grey: a bluish midpoint pulls the blend toward amber through mauve
TEAL, AMBER, VIOLET = "#26a59f", "#c8820f", "#7c80ea"
YOURS, DEFAULT = "Your model", "Lab default"


def style(chart, height=260):
    return (chart.properties(height=height, background=SURFACE)
            .configure_view(stroke=None)
            .configure_axis(labelColor=SUBTEXT, titleColor=SUBTEXT, gridColor=GRID, domainColor=GRID,
                            tickColor=GRID, labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
            .configure_legend(labelColor=SUBTEXT, titleColor=SUBTEXT, orient="top", labelFontSize=12)
            .configure_header(labelColor=SUBTEXT, titleColor=SUBTEXT, labelFontSize=12)
            .configure_text(color=SUBTEXT))


def curves(df: pd.DataFrame, ref: float | None = None, ref_label: str = ""):
    """Validation error per epoch, one thin line per fold and their mean (your model's colour)."""
    if df.empty:
        return None
    mean = df.groupby("epoch", as_index=False)["val_mae"].mean().assign(fold="Mean of folds")
    x = alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1))
    y = alt.Y("val_mae:Q", title="Unseen-outage MAE (points)", scale=alt.Scale(zero=False))
    tip = [alt.Tooltip("fold:N", title="Line"), alt.Tooltip("epoch:Q", title="Epoch"),
           alt.Tooltip("val_mae:Q", title="MAE", format=".3f")]
    folds = alt.Chart(df).mark_line(strokeWidth=1.5, opacity=0.45, color=AMBER).encode(
        x=x, y=y, detail="fold:N", tooltip=tip)
    avg = alt.Chart(mean).mark_line(strokeWidth=2.5, color=AMBER,
                                    point=alt.OverlayMarkDef(size=40, filled=True, color=AMBER)).encode(
        x=x, y=y, tooltip=tip)
    layers = [folds, avg]
    if ref is not None:
        r = pd.DataFrame({"val_mae": [ref], "label": [ref_label]})
        layers.append(alt.Chart(r).mark_rule(strokeDash=[4, 4], color=CONTEXT, strokeWidth=1.5).encode(y="val_mae:Q"))
        layers.append(alt.Chart(r).mark_text(align="left", dx=4, dy=-7, color=SUBTEXT, fontSize=12).encode(
            y="val_mae:Q", x=alt.value(0), text="label:N"))
    return style(alt.layer(*layers))


def compare(rows: pd.DataFrame):
    """Unseen-outage MAE per model; your model amber, lab default teal, references grey."""
    order = rows["name"].tolist()
    colors = [AMBER if r == YOURS else TEAL if r == DEFAULT else CONTEXT for r in rows["role"]]
    y = alt.Y("name:N", sort=order, title=None,
              axis=alt.Axis(labelLimit=260, ticks=False, domain=False, labelOverlap=False))
    x = alt.X("mae:Q", title="Unseen-outage MAE (points of loading), lower is better")
    tip = [alt.Tooltip("name:N", title="Model"), alt.Tooltip("mae:Q", title="MAE", format=".3f"),
           alt.Tooltip("f2:Q", title="F2", format=".3f")]
    base = alt.Chart(rows).encode(y=y, x=x, tooltip=tip)
    bars = base.mark_bar(height=16, cornerRadiusEnd=4).encode(
        color=alt.Color("name:N", scale=alt.Scale(domain=order, range=colors), legend=None))
    text = base.mark_text(align="left", dx=6, fontSize=12, color=SUBTEXT).encode(text=alt.Text("mae:Q", format=".3f"))
    return style(alt.layer(bars, text), height=36 * len(rows))


def gap(rows: pd.DataFrame):
    """Seen outages (new loads) vs unseen outages: the generalisation gap, per model."""
    order = rows["name"].unique().tolist()
    long = rows[["name", "seen", "unseen"]].melt(id_vars=["name"], var_name="split", value_name="mae")
    long["split"] = long["split"].map({"seen": "Seen outages, new loads", "unseen": "Unseen outages"})
    y = alt.Y("name:N", sort=order, title=None,
              axis=alt.Axis(labelLimit=260, ticks=False, domain=False, labelOverlap=False))
    x = alt.X("mae:Q", title="MAE (points of loading)")
    line = alt.Chart(rows).mark_rule(color=CONTEXT, strokeWidth=2).encode(y=y, x="seen:Q", x2="unseen:Q")
    pts = alt.Chart(long).mark_point(size=90, filled=True, strokeWidth=2).encode(
        y=y, x=x,
        shape=alt.Shape("split:N", title=None, scale=alt.Scale(range=["circle", "diamond"])),
        color=alt.Color("split:N", title=None, scale=alt.Scale(range=[TEAL, AMBER])),
        tooltip=[alt.Tooltip("name:N", title="Model"), alt.Tooltip("split:N", title="Scored on"),
                 alt.Tooltip("mae:Q", title="MAE", format=".3f")])
    return style(alt.layer(line, pts), height=alt.Step(44))


def effects(df: pd.DataFrame):
    """Main effects: mean unseen MAE at each level of a factor (averaged over the other factors), 95% interval."""
    base = alt.Chart(df).encode(
        x=alt.X("level:N", title=None, sort=None, axis=alt.Axis(labelAngle=-30, labelAlign="right", labelLimit=130, labelOverlap=False)),
        tooltip=[alt.Tooltip("factor:N", title="Factor"), alt.Tooltip("level:N", title="Level"),
                 alt.Tooltip("mae:Q", title="Mean MAE", format=".3f"),
                 alt.Tooltip("lo:Q", title="95% low", format=".3f"), alt.Tooltip("hi:Q", title="95% high", format=".3f")])
    bars = base.mark_rule(color=TEAL, strokeWidth=2).encode(y=alt.Y("lo:Q", title="Mean unseen MAE (points)",
                                                                    scale=alt.Scale(zero=False)), y2="hi:Q")
    pts = base.mark_point(filled=True, size=80, color=TEAL).encode(y="mae:Q")
    return (alt.layer(bars, pts).properties(width=alt.Step(80), height=240)
            .facet(column=alt.Column("factor:N", title=None, sort=["Graph approach", "DC input", "Layer type"]))
            .resolve_scale(x="independent")
            .configure_view(stroke=None)
            .configure_axis(labelColor=SUBTEXT, titleColor=SUBTEXT, gridColor=GRID, domainColor=GRID, tickColor=GRID,
                            labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
            .configure_header(labelColor=TEXT, labelFontSize=13)
            .properties(background=SURFACE))


def interaction(df: pd.DataFrame, x_field: str, x_title: str, series: str, series_title: str, order: list[str]):
    """Mean unseen MAE by one factor, one line per level of another: parallel lines = no interaction."""
    levels = df[series].unique().tolist()
    palette = [TEAL, AMBER, VIOLET][: len(levels)]
    base = alt.Chart(df).encode(
        x=alt.X(f"{x_field}:N", title=x_title, sort=order, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("mae:Q", title="Unseen MAE (points)", scale=alt.Scale(zero=False)),
        color=alt.Color(f"{series}:N", title=series_title, scale=alt.Scale(domain=levels, range=palette)),
        tooltip=[alt.Tooltip(f"{x_field}:N", title=x_title), alt.Tooltip(f"{series}:N", title=series_title),
                 alt.Tooltip("mae:Q", title="MAE", format=".3f")])
    return style(alt.layer(base.mark_line(strokeWidth=2), base.mark_point(filled=True, size=70)))


def optuna_scatter(df: pd.DataFrame, x: str, x_title: str, y: str, y_title: str, chosen: int | None):
    """Trials as dots: the Pareto front violet, the rest grey, the chosen trial ringed."""
    df = df.assign(group=df["pareto"].map({True: "Pareto front", False: "Other trials"}))
    tip = [alt.Tooltip("number:Q", title="Trial"), alt.Tooltip("desc:N", title="Configuration"),
           alt.Tooltip("mae:Q", title="Unseen MAE", format=".3f"), alt.Tooltip("f2:Q", title="F2", format=".3f"),
           alt.Tooltip("seconds:Q", title="Seconds (3 folds)", format=".0f")]
    base = alt.Chart(df).encode(x=alt.X(f"{x}:Q", title=x_title, scale=alt.Scale(zero=False)),
                                y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(zero=False)), tooltip=tip)
    dots = base.mark_circle(size=90, opacity=0.9, stroke=SURFACE, strokeWidth=2).encode(
        color=alt.Color("group:N", title=None, scale=alt.Scale(domain=["Pareto front", "Other trials"],
                                                              range=[VIOLET, CONTEXT])))
    layers = [dots]
    if chosen is not None:
        layers.append(alt.Chart(df[df["number"] == chosen]).mark_point(size=320, color=TEXT, strokeWidth=2).encode(
            x=f"{x}:Q", y=f"{y}:Q", tooltip=tip))
    return style(alt.layer(*layers), height=300)


SETTING_LABELS = {"dropout": "Dropout", "conv": "Layer type", "hidden": "Width", "layers": "Depth",
                  "hot_weight": "Near-limit weight", "lr": "Learning rate", "graph": "Graph approach",
                  "huber_delta": "Huber delta", "virtual_node": "Virtual node", "heads": "Attention heads",
                  "aggr": "Aggregation"}


def importance(imp: dict):
    df = pd.DataFrame({"setting": [SETTING_LABELS.get(k, k) for k in imp], "importance": list(imp.values())})
    base = alt.Chart(df).encode(
        y=alt.Y("setting:N", sort="-x", title=None, axis=alt.Axis(ticks=False, domain=False, labelOverlap=False)),
        x=alt.X("importance:Q", title="Share of the error variation explained (fANOVA)", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("setting:N", title="Setting"), alt.Tooltip("importance:Q", title="Importance", format=".0%")])
    bars = base.mark_bar(height=14, cornerRadiusEnd=4, color=VIOLET)
    text = base.mark_text(align="left", dx=6, fontSize=12, color=SUBTEXT).encode(text=alt.Text("importance:Q", format=".0%"))
    return style(alt.layer(bars, text), height=alt.Step(28))


def fold_map(df: pd.DataFrame):
    """Outage groups x scenario groups for each fold, coloured by what the cell is used for."""
    roles = ["Train", "Scored: unseen outages", "Scored: seen outages, new loads", "Not used in this fold"]
    color = alt.Color("role:N", title=None, scale=alt.Scale(domain=roles, range=[CONTEXT, AMBER, TEAL, "#16283f"]))
    base = alt.Chart(df).encode(
        x=alt.X("scen:O", title="Load-scenario group", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("out:O", title="Outage group"),
        tooltip=[alt.Tooltip("role:N", title="Role"), alt.Tooltip("cases:Q", title="Cases")])
    cells = base.mark_rect(cornerRadius=4, stroke=SURFACE, strokeWidth=3).encode(color=color)
    text = base.mark_text(fontSize=12, color=TEXT).encode(text="cases:Q")
    return (alt.layer(cells, text).properties(width=180, height=180)
            .facet(column=alt.Column("fold:N", title=None))
            .configure_view(stroke=None)
            .configure_axis(labelColor=SUBTEXT, titleColor=SUBTEXT, domain=False, ticks=False, labelFontSize=12,
                            titleFontSize=12, titleFontWeight="normal")
            .configure_header(labelColor=TEXT, labelFontSize=13)
            .configure_legend(labelColor=SUBTEXT, orient="top", labelFontSize=12, labelLimit=320)
            .properties(background=SURFACE))


def grid_map(edges: pd.DataFrame, nodes: pd.DataFrame, limit: float, title: str):
    """The 118-bus grid: branches coloured by loading change (diverging), outaged branches dashed white,
    overloaded branches marked with a ring at their midpoint."""
    # interpolate in Lab: Vega's default blend detours through pink/purple between teal and amber
    scale = alt.Scale(domain=[-limit, 0, limit], range=[TEAL, NEUTRAL, AMBER], clamp=True, interpolate="lab")
    tip = [alt.Tooltip("branch:Q", title="Branch"), alt.Tooltip("kind:N", title="Kind"),
           alt.Tooltip("pre:Q", title="Before (%)", format=".1f"), alt.Tooltip("post:Q", title="After (%)", format=".1f"),
           alt.Tooltip("delta:Q", title="Change (points)", format="+.1f")]
    live = edges[~edges["out"]]
    lines = alt.Chart(live).mark_rule(strokeCap="round").encode(
        x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None), x2="x2:Q", y2="y2:Q",
        color=alt.Color("delta:Q", title="Loading change (points)", scale=scale,
                        legend=alt.Legend(orient="top", gradientLength=220)),
        strokeWidth=alt.StrokeWidth("absdelta:Q", scale=alt.Scale(domain=[0, limit], range=[1.2, 5], clamp=True),
                                    legend=None),
        tooltip=tip)
    outs = alt.Chart(edges[edges["out"]]).mark_rule(strokeDash=[5, 4], color=TEXT, strokeWidth=2.5).encode(
        x="x:Q", y="y:Q", x2="x2:Q", y2="y2:Q", tooltip=[alt.Tooltip("branch:Q", title="Outaged branch")])
    buses = alt.Chart(nodes).mark_circle(size=22, color="#9fb1c7", opacity=0.8).encode(
        x="x:Q", y="y:Q", tooltip=[alt.Tooltip("bus:Q", title="Bus")])
    over = edges[edges["overload"] & ~edges["out"]]
    rings = alt.Chart(over).mark_point(size=260, color=TEXT, strokeWidth=2).encode(
        x="mx:Q", y="my:Q", tooltip=tip)
    return style(alt.layer(lines, outs, buses, rings).properties(title=alt.Title(title, color=TEXT, fontSize=14,
                                                                                  anchor="start")),
                 height=460)


# ---------------------------------------------------------------- Optuna guides on the sliders (park lab pattern)

BAND_FILL = "rgba(124, 128, 234, 0.38)"   # VIOLET, faint enough that the track still reads on top of it
MIN_BAND = 4.0                             # percent of the track, so a one-option band stays visible


def slider_guides(positions: dict, best: dict, bands: dict) -> str:
    """CSS for Optuna's best (a violet tick) and the suggested band (a faint violet bar) on each slider.

    `positions`: widget key -> function mapping a value to its share of the track (0-1). For a select
    slider that is the option's index over (options - 1). No native widget draws this, so the CSS targets
    the sliders' `st-key-<key>` classes.
    """
    rules = []
    for key, pos in positions.items():
        box = f'.st-key-{key} [data-testid="stSlider"] [role="group"] > div'
        if key in bands:
            left, right = 100 * pos(bands[key][0]), 100 * pos(bands[key][1])
            if right - left < MIN_BAND:
                mid = (left + right) / 2
                left, right = max(mid - MIN_BAND / 2, 0), min(mid + MIN_BAND / 2, 100)
            rules.append(f'{box}::before {{content: ""; position: absolute; top: 50%; height: 12px; '
                         f"transform: translateY(-50%); left: {left:.2f}%; width: {right - left:.2f}%; "
                         f"background: {BAND_FILL}; border-radius: 6px; pointer-events: none;}}")
        if key in best:
            rules.append(f'{box}::after {{content: ""; position: absolute; top: 50%; height: 18px; width: 3px; '
                         f"transform: translate(-50%, -50%); left: {100 * pos(best[key]):.2f}%; background: {VIOLET}; "
                         f"border-radius: 2px; box-shadow: 0 0 0 1.5px {SURFACE}; z-index: 1; pointer-events: none;}}")
            rules.append(f"{box} > div:has(input) {{z-index: 2;}}")
    return "<style>\n" + "\n".join(rules) + "\n</style>"


def slider_legend(band_trials: int, total_trials: int) -> str:
    tick = (f'<span style="display:inline-block;width:3px;height:16px;background:{VIOLET};border-radius:2px;'
            'vertical-align:middle;margin-right:8px"></span>')
    band = (f'<span style="display:inline-block;width:26px;height:12px;background:{BAND_FILL};border-radius:6px;'
            'vertical-align:middle;margin-right:8px"></span>')
    return (f'<div style="display:flex;flex-wrap:wrap;gap:0.4rem 1.5rem;font-size:0.875rem;color:{SUBTEXT}">'
            f"<span>{tick}Optuna's best, what <b>Load Optuna's best</b> loads</span>"
            f"<span>{band}Suggested: where the {band_trials} best of {total_trials} trials landed</span></div>")