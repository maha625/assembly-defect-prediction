from __future__ import annotations

import streamlit as st

NAVY = "#1e293b"        # texte
DEEP = "#2f5bea"        # bleu vif (mise en avant)
BLUE = "#4f9cf9"        # bleu ciel
BLUE_LIGHT = "#bcd7fb"  # bleu clair
VIOLET = "#7c6cf0"      # second accent (bleu-violet)
SLATE = "#7a8aa5"       # gris bleuté
GRID = "#e3eaf7"
BG = "#f5f8ff"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {{ font-family: 'Inter', system-ui, sans-serif; }}
.stApp {{ background: {BG}; }}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1280px; }}

/* Sidebar */
[data-testid="stSidebar"] {{ background: #ffffff; border-right: 1px solid {GRID}; }}
[data-testid="stSidebar"] .sb-brand {{
    font-size: 1.4rem; font-weight: 700; line-height: 1.15;
    color: {NAVY}; margin: 0 0 1rem;
}}
[data-testid="stSidebar"] .sb-title {{
    font-size: 0.72rem; font-weight: 600; letter-spacing: .08em;
    text-transform: uppercase; color: {SLATE}; margin: .2rem 0 .4rem;
}}
[data-testid="stSidebar"] [role="radiogroup"] label {{
    padding: .45rem .7rem; border-radius: 8px; width: 100%;
}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: {BG}; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
    background: #e8eff8; color: {DEEP}; font-weight: 600;
}}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display: none; }}

/* Titres */
.page-title {{ font-size: 2.6rem !important; font-weight: 700; color: {NAVY}; margin: 0; }}
section.main [data-testid="stHeading"] h1 {{
    font-size: 3rem; line-height: 1.15;
}}
.page-sub {{ color: {SLATE}; font-size: .92rem; margin: .15rem 0 1.2rem; }}
.card-title {{ font-size: .98rem; font-weight: 600; color: {NAVY}; margin-bottom: .1rem; }}
.card-sub {{ font-size: .78rem; color: {SLATE}; margin-bottom: .4rem; }}

/* Cartes (conteneurs avec bordure) */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .card-title),
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: #fff; border: 1px solid {GRID}; border-radius: 14px;
    box-shadow: 0 1px 2px rgba(20,48,79,.04);
}}

/* KPI */
.kpi {{
    background: #fff; border: 1px solid {GRID}; border-radius: 14px;
    padding: 1rem 1.2rem; border-top: 4px solid var(--accent, {BLUE});
    box-shadow: 0 1px 2px rgba(20,48,79,.04);
}}
.kpi .lbl {{ font-size: .78rem; font-weight: 500; color: {SLATE}; }}
.kpi .val {{ font-size: 1.85rem; font-weight: 700; color: {NAVY}; line-height: 1.25; }}
.kpi .sub {{ font-size: .74rem; color: {SLATE}; }}

.note {{
    background: #eef3f9; border-left: 4px solid {BLUE}; border-radius: 8px;
    padding: .7rem 1rem; font-size: .88rem; color: {NAVY};
}}
.note.warn {{ background: #f1f4f8; border-left-color: {SLATE}; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f'<p class="page-title">{title}</p><p class="page-sub">{subtitle}</p>', unsafe_allow_html=True)


def card_header(title: str, subtitle: str = "") -> None:
    sub = f'<div class="card-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="card-title">{title}</div>{sub}', unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "", accent: str = BLUE) -> None:
    st.markdown(
        f'<div class="kpi" style="--accent:{accent}"><div class="lbl">{label}</div>'
        f'<div class="val">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def note(text: str, warn: bool = False) -> None:
    cls = "note warn" if warn else "note"
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)
