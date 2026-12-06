from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from schema import BARRIER_LABELS_FR
from theme import BLUE, BLUE_LIGHT, DEEP, GRID, NAVY, SLATE, VIOLET

FONT = dict(family="Inter, system-ui, sans-serif", size=12, color=NAVY)


def _base_layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=20, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=FONT,
        showlegend=False,
        hoverlabel=dict(bgcolor="white", font_size=12),
        **kw,
    )
    return fig


def _pct(x: float, nd: int = 1) -> str:
    return "N/A" if pd.isna(x) else f"{x * 100:.{nd}f} %".replace(".", ",")


# --------------------------------------------------------------------------- #
# Carte de propagation
# --------------------------------------------------------------------------- #
def propagation_map(flows: pd.DataFrame, height: int = 330) -> go.Figure:
    """Chaîne P1 -> P2 -> P3 -> Test ; arc pointillé au-dessus de P2 = saut P1 -> P3
    (faisceaux automatiques passés directement en P3)."""
    fig = go.Figure()
    if flows.empty:
        return _base_layout(fig, height)

    pos = {"P1": (1.2, 2.3), "P2": (4.4, 2.3), "P3": (7.6, 2.3), "TEST_NOK": (9.3, 0.6)}
    names = {"P1": "P1", "P2": "P2", "P3": "P3", "TEST_NOK": "Test"}
    half_w, half_h = 0.7, 0.5

    def edge_color(amp: float) -> str:
        if pd.isna(amp):
            return SLATE
        return DEEP if amp > 1.05 else (BLUE_LIGHT if amp < 0.95 else SLATE)

    def label(x: float, y: float, amp: float, prob: float) -> None:
        txt = "×N/A" if pd.isna(amp) else f"×{amp:.2f}".replace(".", ",")
        fig.add_annotation(
            x=x, y=y, text=f"<b>{txt}</b><br><span style='font-size:10px;color:{SLATE}'>p = {_pct(prob)}</span>",
            showarrow=False, bgcolor="white", bordercolor=GRID, borderwidth=1, borderpad=3,
            font=dict(size=12, color=NAVY),
        )

    for _, r in flows.iterrows():
        src, dst = str(r["source"]), str(r["target"])
        if src not in pos or dst not in pos:
            continue
        prob = float(r.get("propagation_prob", np.nan))
        amp = float(r.get("amplification_ratio", np.nan))
        width = 2.5 + (0 if np.isnan(prob) else prob * 45)
        color = edge_color(amp)
        (x0, y0), (x1, y1) = pos[src], pos[dst]

        if r.get("kind") == "skip":
            # arc de Bézier au-dessus de P2 : haut de P1 -> haut de P3
            p0 = np.array([x0 + 0.2, y0 + half_h])
            p2 = np.array([x1 - 0.2, y1 + half_h + 0.22])
            c = np.array([(x0 + x1) / 2, y0 + half_h + 2.2])
            t = np.linspace(0, 1, 80)[:, None]
            pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t**2 * p2
            fig.add_trace(go.Scatter(
                x=pts[:, 0], y=pts[:, 1], mode="lines", line=dict(width=width, color=color, dash="dot"),
                hoverinfo="skip"))
            fig.add_trace(go.Scatter(
                x=[pts[-1, 0]], y=[pts[-1, 1]], mode="markers", hoverinfo="skip",
                marker=dict(symbol="arrow", size=13, color=color, angleref="previous")))
            mid = pts[40]
            label(mid[0], mid[1], amp, prob)
            fig.add_annotation(x=mid[0], y=mid[1] + 0.5, text="sans P2 (machine automatique)",
                               showarrow=False, font=dict(size=11, color=SLATE))
        else:
            if dst == "TEST_NOK":
                a, b = (x0 + 0.25, y0 - half_h), (x1 - half_w * 0.9, y1 + half_h * 0.9)
            else:
                a, b = (x0 + half_w, y0), (x1 - half_w, y1)
            fig.add_annotation(
                x=b[0], y=b[1], ax=a[0], ay=a[1], xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowsize=1.0, arrowwidth=width, arrowcolor=color,
                standoff=2,
            )
            label((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + (0.55 if dst != "TEST_NOK" else 0.05), amp, prob)

    for k, (x, y) in pos.items():
        is_test = k == "TEST_NOK"
        fig.add_shape(
            type="rect", x0=x - half_w, x1=x + half_w, y0=y - half_h, y1=y + half_h,
            fillcolor=VIOLET if is_test else DEEP, line=dict(width=0), layer="above",
        )
        fig.add_annotation(x=x, y=y, text=f"<b>{names[k]}</b>", showarrow=False,
                           font=dict(color="white", size=15))

    fig.update_xaxes(visible=False, range=[0, 10.2], fixedrange=True)
    fig.update_yaxes(visible=False, range=[-0.1, 4.9], fixedrange=True)
    return _base_layout(fig, height)


# --------------------------------------------------------------------------- #
# Fuite par barrière
# --------------------------------------------------------------------------- #
def barrier_label(row: pd.Series) -> str:
    return f"{BARRIER_LABELS_FR.get(row['barrier'], row['barrier'])} {row['phase']}"


BARRIER_GROUPS = {
    "Visual_Operator": "Contrôle visuel (humain)",
    "Visual_Board": "Contrôle visuel (humain)",
    "Micrometer_Sample": "Mesure (micromètre, traction)",
    "Pull_Tester": "Mesure (micromètre, traction)",
}
GROUP_COLORS = {
    "Contrôle visuel (humain)": "#F58220",              # orange
    "Mesure (micromètre, traction)": "#7C5CE0",          # violet
    "Contrôle instrumenté / automatique": "#2FAE7B",     # vert
}


def leakage_bars(barriers: pd.DataFrame, height: int = 330, top: int | None = None,
                 ref: float | None = None) -> go.Figure:
    """Fuite par barrière, colorée par type de contrôle. `ref` = taux d'échec moyen (ligne pointillée)."""
    fig = go.Figure()
    if barriers.empty:
        return _base_layout(fig, height)
    d = barriers.copy()
    d["label"] = d.apply(barrier_label, axis=1)
    d["group"] = d["barrier"].map(BARRIER_GROUPS).fillna("Contrôle instrumenté / automatique")
    d = d.sort_values("apparent_leak_rate", ascending=False)
    if top:
        d = d.head(top)
    d = d.sort_values("apparent_leak_rate", ascending=True)

    for group, color in GROUP_COLORS.items():
        g = d[d["group"] == group]
        if g.empty:
            continue
        fig.add_trace(go.Bar(
            x=g["apparent_leak_rate"], y=g["label"], orientation="h", name=group, marker_color=color,
            error_x=dict(type="data", symmetric=False,
                         array=g["ci95_high"] - g["apparent_leak_rate"],
                         arrayminus=g["apparent_leak_rate"] - g["ci95_low"],
                         color="#334155", thickness=1.2, width=3),
            customdata=np.stack([g["n_ok_tested"], g["n_final_fail"]], axis=-1),
            hovertemplate="<b>%{y}</b><br>Fuite : %{x:.1%}<br>%{customdata[1]} défauts sur %{customdata[0]} pièces OK<extra></extra>",
        ))
    if ref is not None:
        fig.add_vline(x=ref, line_dash="dash", line_color=SLATE,
                      annotation_text=f"Moyenne {_pct(ref)}", annotation_position="top",
                      annotation_font_color=SLATE)
    fig.update_xaxes(tickformat=".0%", gridcolor=GRID, zeroline=False, rangemode="tozero")
    fig.update_yaxes(automargin=True, categoryorder="array", categoryarray=list(d["label"]))
    _base_layout(fig, height, bargap=0.35)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=11)),
                      margin=dict(l=10, r=20, t=25, b=10))
    return fig


# --------------------------------------------------------------------------- #
# Facteurs
# --------------------------------------------------------------------------- #
FAMILY_COLORS = {
    "Équipe": BLUE_LIGHT, "Machine & usure": BLUE, "Attentes": VIOLET, "Contrôles": DEEP,
}


def importance_bars(factors: pd.DataFrame, height: int = 260, top: int | None = None) -> go.Figure:
    fig = go.Figure()
    if factors.empty:
        return _base_layout(fig, height)
    d = factors.sort_values("importance_share", ascending=False)
    if top:
        d = d.head(top)
    d = d.sort_values("importance_share", ascending=True)
    fig.add_trace(go.Bar(
        x=d["importance_share"], y=d["label"], orientation="h",
        marker_color=[FAMILY_COLORS.get(f, SLATE) for f in d["family"]],
        customdata=d["family"],
        hovertemplate="<b>%{y}</b> (%{customdata})<br>Part d'importance : %{x:.1%}<extra></extra>",
    ))
    fig.update_xaxes(tickformat=".0%", gridcolor=GRID, zeroline=False)
    fig.update_yaxes(automargin=True)
    return _base_layout(fig, height, bargap=0.35)


def rate_by_bin(df: pd.DataFrame, col: str, label: str, target: str, height: int = 300) -> go.Figure:
    fig = go.Figure()
    d = df[[col, target]].copy()
    if col == "Control_Type_P2":
        d[col] = d[col].fillna("Sans P2")      # faisceaux passés directement de P1 à P3
    d = d.dropna()
    base = d[target].mean()
    if pd.api.types.is_numeric_dtype(d[col]) and d[col].nunique() > 6:
        d["bin"] = pd.qcut(d[col], 5, duplicates="drop")
        g = d.groupby("bin", observed=True)[target].agg(["mean", "size"]).reset_index()
        g["x"] = g["bin"].apply(lambda i: f"{i.left:.0f}–{i.right:.0f}")
    else:
        g = d.groupby(col)[target].agg(["mean", "size"]).reset_index().rename(columns={col: "x"})
        g["x"] = g["x"].astype(str)
    fig.add_trace(go.Bar(
        x=g["x"], y=g["mean"], marker_color=BLUE, customdata=g["size"],
        hovertemplate=f"<b>{label}</b> %{{x}}<br>Rebut : %{{y:.1%}}<br>n = %{{customdata}}<extra></extra>",
    ))
    fig.add_hline(y=base, line_dash="dash", line_color=DEEP,
                  annotation_text=f"Moyenne {_pct(base)}", annotation_font_color=DEEP)
    fig.update_yaxes(tickformat=".0%", gridcolor=GRID, zeroline=False, rangemode="tozero")
    fig.update_xaxes(title=label)
    return _base_layout(fig, height, bargap=0.3)


# --------------------------------------------------------------------------- #
# What-if
# --------------------------------------------------------------------------- #
def scenario_bars(base: float, scen: float, height: int = 260) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=["Situation actuelle", "Scénario"], y=[base, scen], marker_color=[BLUE_LIGHT, DEEP],
        text=[_pct(base, 2), _pct(scen, 2)], textposition="outside", cliponaxis=False,
    ))
    fig.update_yaxes(tickformat=".0%", gridcolor=GRID, rangemode="tozero", range=[0, max(base, scen) * 1.25])
    return _base_layout(fig, height, bargap=0.5)