from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import charts  # noqa: E402
import theme  # noqa: E402
from modeling import load_model, poka_yoke_share, simulate_scenario  # noqa: E402
from schema import FINAL_TEST_COL, LABELS_FR  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
st.set_page_config(page_title="Pilotage Qualité — Ligne d'assemblage", page_icon="🔧", layout="wide")
theme.inject_css()

PAGES = [
    "Vue d'ensemble",
    "Propagation",
    "Facteurs",
    "Barrières",
    "What-if",
    "Évaluation qualité",
    "Diagnostic lot",
]
PLOT_CFG = {"displayModeBar": False}


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
@st.cache_data
def load_tables() -> dict[str, object]:
    d = ROOT / "artifacts" / "tables"

    def rd(name: str) -> pd.DataFrame:
        p = d / name
        return pd.read_csv(p) if p.exists() else pd.DataFrame()

    def rj(path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    return {
        "kpis": rj(d / "kpis.json"),
        "factors": rd("factors_importance.csv"),
        "barriers": rd("barrier_leakage.csv"),
        "transitions": rd("markov_transitions.csv"),
        "flows": rd("propagation_flows.csv"),
    }


@st.cache_data
def load_tested() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "harness_observed.csv")
    return df[df[FINAL_TEST_COL].notna()].reset_index(drop=True)


@st.cache_resource
def get_model():
    return load_model(ROOT / "models")


def pct(x: float, nd: int = 1) -> str:
    return "N/A" if x is None or pd.isna(x) else f"{x * 100:.{nd}f} %".replace(".", ",")


def plot(fig) -> None:
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)


# --------------------------------------------------------------------------- #
# Blocs
# --------------------------------------------------------------------------- #
def render_kpis(k: dict) -> None:
    c = st.columns(4)
    with c[0]:
        theme.kpi_card("Rebut final", pct(k.get("final_reject_rate_tested")),
                       f"{k.get('n_failed_final', 0):,} rebuts sur {k.get('n_tested', 0):,} testées".replace(",", " "), theme.DEEP)
    with c[1]:
        theme.kpi_card("Défauts P1", pct(k.get("p1_observed_nok_rate")), "NOK observés à la phase 1", theme.BLUE)
    with c[2]:
        theme.kpi_card("Fuite estimée", pct(k.get("escape_share_of_failures")),
                       "des rebuts finaux n'avaient déclenché aucune alerte en ligne", theme.VIOLET)
    with c[3]:
        theme.kpi_card("Défauts échappés", f"{k.get('n_escaped', 0):,}".replace(",", " "),
                       "rebuts finaux avec P1, P2 et P3 tous OK", theme.BLUE_LIGHT)


def render_whatif(df: pd.DataFrame, model, compact: bool, key: str) -> None:
    s0 = poka_yoke_share(df)
    poka = st.slider("Poka-yoke actif (% des pièces)", int(round(s0 * 100)), 100, int(round(s0 * 100)),
                     key=f"{key}_poka", help="Part cible de pièces produites avec le poka-yoke activé.")
    vis = st.slider("Contrôles visuels remplacés par un contrôle instrumenté (%)", 0, 100, 0,
                    key=f"{key}_vis", help="P2 : visuel opérateur → contrôle dimensionnel · P3 : visuel panneau → capteurs de présence.")
    base, scen = simulate_scenario(model, df, poka / 100, vis / 100)
    avoided = (base - scen) * len(df)
    delta = f"{(scen - base) * 100:+.2f} pt".replace(".", ",")
    if compact:
        c = st.columns(2)
        c[0].metric("Rebut prédit", pct(scen, 2), delta, delta_color="off")
        c[1].metric("Défauts évités", f"{avoided:,.0f}".replace(",", " "))
    else:
        r = st.columns(3)
        r[0].metric("Rebut prédit — actuel", pct(base, 2))
        r[1].metric("Rebut prédit — scénario", pct(scen, 2), delta, delta_color="off")
        r[2].metric("Défauts évités", f"{avoided:,.0f}".replace(",", " "), help=f"Sur {len(df):,} pièces testées.".replace(",", " "))
        plot(charts.scenario_bars(base, scen))


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_overview(T: dict, df: pd.DataFrame, model) -> None:
    theme.page_header("Tableau de bord qualité · ligne d'assemblage",
                      "Où naissent les défauts, où ils fuient, et quels leviers actionner.")
    render_kpis(T["kpis"])
    st.write("")

    l, r = st.columns([1.15, 1])
    with l, st.container(border=True):
        theme.card_header("Carte de propagation", "Flèche = amplification du risque (×) · épaisseur = intensité · pointillé = saut P1 → P3 (sans P2)")
        plot(charts.propagation_map(T["flows"], 300))
    with r, st.container(border=True):
        theme.card_header("Fuite par barrière", "Taux de défauts finaux sur pièces jugées OK (IC 95 %)")
        plot(charts.leakage_bars(T["barriers"], 300, top=6))

    l, r = st.columns([1.15, 1])
    with l, st.container(border=True):
        theme.card_header("Facteurs importants", "Importance par permutation — modèle Random Forest")
        plot(charts.importance_bars(T["factors"], 230, top=5))
    with r, st.container(border=True):
        theme.card_header("Simulateur what-if", "Effet d'un scénario sur le rebut final prédit")
        if model is None:
            st.info("Modèle introuvable : lancez `python src/run_pipeline.py`.")
        else:
            render_whatif(df, model, compact=True, key="ov")


def page_propagation(T: dict) -> None:
    theme.page_header("Propagation des défauts", "Un défaut en amont augmente-t-il le risque en aval ?")
    with st.container(border=True):
        theme.card_header("Carte de propagation",
                          "×A = risque de défaut en aval si NOK en amont ÷ risque si OK en amont · pointillé = saut P1 → P3 (machine automatique, sans P2)")
        plot(charts.propagation_map(T["flows"], 400))
    theme.note("<b>Lecture :</b> un facteur ×1 signifie aucune propagation ; au-dessus de ×1 (bleu foncé), un défaut amont "
               "rend le défaut aval plus probable ; sous ×1 (bleu clair), aucun effet de propagation visible.<br>"
               f"<b>Routage :</b> {pct(T['kpis'].get('skip_p2_share_of_reach_p3'))} des faisceaux arrivés en P3 "
               "n'ont pas traversé P2 (sertissage automatique uniquement) ; l'arc pointillé mesure leur propagation P1 → P3.")
    with st.expander("Voir les transitions détaillées"):
        t = T["transitions"].copy()
        t["prob"] = (t["prob"] * 100).round(1)
        t = t.rename(columns={"step": "Étape", "from_state": "De", "to_state": "Vers", "count": "Effectif",
                              "n_from": "Total départ", "prob": "Probabilité (%)"})
        st.dataframe(t, width="stretch", hide_index=True)


def page_factors(T: dict, df: pd.DataFrame) -> None:
    theme.page_header("Facteurs de risque", "Quelles variables expliquent le mieux les rebuts finaux ?")
    l, r = st.columns([1, 1])
    with l, st.container(border=True):
        theme.card_header("Importance des variables", "Baisse d'AUC quand la variable est mélangée (jeu de test)")
        plot(charts.importance_bars(T["factors"], 440))
        legend = " · ".join(f'<span style="color:{c}">●</span> {f}' for f, c in charts.FAMILY_COLORS.items())
        st.markdown(f'<div class="card-sub">{legend}</div>', unsafe_allow_html=True)
    with r, st.container(border=True):
        theme.card_header("Taux de rebut selon une variable", "Choisissez un facteur pour voir son effet brut")
        options = [c for c in ["Hours_Since_Maintenance", "Crimp_Machine_Lifetime_Hours", "Operator_Experience_Months",
                               "Hours_Into_Shift", "Wait_P1_P2_min", "Wait_P2_P3_min", "Wait_P1_P3_min", "Shift", "Crimping_Mode",
                               "Poka_Yoke_Active", "Control_Type_P1", "Control_Type_P2", "Control_Type_P3"] if c in df.columns]
        col = st.selectbox("Variable", options, format_func=lambda c: LABELS_FR.get(c, c), label_visibility="collapsed")
        plot(charts.rate_by_bin(df, col, LABELS_FR.get(col, col), FINAL_TEST_COL, 380))


def page_barriers(T: dict) -> None:
    theme.page_header("Barrières de contrôle", "Quelles barrières laissent passer le plus de défauts ?")
    with st.container(border=True):
        theme.card_header("Fuite apparente par barrière",
                          "Part des pièces jugées OK par la barrière qui échouent pourtant au test final (barre d'erreur = IC 95 %)")
        plot(charts.leakage_bars(T["barriers"], 420))
    b = T["barriers"].copy()
    if not b.empty:
        b["Barrière"] = b.apply(charts.barrier_label, axis=1)
        out = pd.DataFrame({
            "Barrière": b["Barrière"], "Pièces OK testées": b["n_ok_tested"], "Défauts finaux": b["n_final_fail"],
            "Fuite (%)": (b["apparent_leak_rate"] * 100).round(2),
            "IC 95 % bas": (b["ci95_low"] * 100).round(2), "IC 95 % haut": (b["ci95_high"] * 100).round(2),
        }).sort_values("Fuite (%)", ascending=False)
        with st.expander("Voir le tableau"):
            st.dataframe(out, width="stretch", hide_index=True)


def page_whatif(df: pd.DataFrame, model) -> None:
    theme.page_header("Simulateur what-if", "Testez un scénario et mesurez l'effet attendu sur le rebut final.")
    if model is None:
        st.warning("Modèle introuvable : lancez `python src/run_pipeline.py`.")
        return
    l, r = st.columns([1, 1.4])
    with l, st.container(border=True):
        theme.card_header("Leviers", "Faites varier les curseurs")
        s0 = poka_yoke_share(df)
        poka = st.slider("Poka-yoke actif (% des pièces)", int(round(s0 * 100)), 100, int(round(s0 * 100)), key="wi_poka")
        vis = st.slider("Contrôles visuels remplacés par un contrôle instrumenté (%)", 0, 100, 0, key="wi_vis",
                        help="P2 : visuel opérateur → contrôle dimensionnel · P3 : visuel panneau → capteurs de présence.")
    with r, st.container(border=True):
        theme.card_header("Résultat", "Prédiction du Random Forest appliquée à toute la production testée")
        base, scen = simulate_scenario(model, df, poka / 100, vis / 100)
        avoided = (base - scen) * len(df)
        c = st.columns(3)
        c[0].metric("Rebut prédit — actuel", pct(base, 2))
        c[1].metric("Rebut prédit — scénario", pct(scen, 2), f"{(scen - base) * 100:+.2f} pt".replace(".", ","), delta_color="off")
        c[2].metric("Défauts évités", f"{avoided:,.0f}".replace(",", " "), help=f"Sur {len(df):,} pièces testées.".replace(",", " "))
        plot(charts.scenario_bars(base, scen))
    theme.note("Le scénario est une <b>estimation du modèle</b>, pas une garantie : il suppose que la relation observée "
               "dans les données reste vraie quand on modifie le process. À valider par un essai terrain.", warn=True)


# --------------------------------------------------------------------------- #
def main() -> None:
    with st.sidebar:
        st.markdown('<div class="sb-brand">🔧 Pilotage Qualité</div>', unsafe_allow_html=True)
        st.markdown('<div class="sb-title">Navigation</div>', unsafe_allow_html=True)
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()
        if page == "Évaluation qualité":
            st.caption("Modèles : Régression Logistique , Random Forest , YOLOv8")
        elif page == "Diagnostic lot":
            st.caption("Modèle : Deep Sets ")
        else:
            st.caption("Modèle : Random Forest")

    if page == "Évaluation qualité":
        import prediction_total

        prediction_total.main()
        return

    if page == "Diagnostic lot":
        import diagnostic_lot

        diagnostic_lot.main()
        return

    T = load_tables()
    if not T["kpis"]:
        st.error("Aucune table trouvée. Lancez d'abord `python src/run_pipeline.py` puis relancez l'application.")
        st.stop()
    df = load_tested()
    model = get_model()

    if page == "Vue d'ensemble":
        page_overview(T, df, model)
    elif page == "Propagation":
        page_propagation(T)
    elif page == "Facteurs":
        page_factors(T, df)
    elif page == "Barrières":
        page_barriers(T)
    else:
        page_whatif(df, model)


main()
