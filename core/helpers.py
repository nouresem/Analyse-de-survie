import re

import streamlit as st

from core.navigation import STRAT_PRIORITY


def interp_card(text: str):
    # Convertit un sous-ensemble Markdown en HTML pour un rendu correct dans la carte stylisée.
    html_text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    html_text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<em>\1</em>", html_text)
    st.markdown(f'<div class="interp-card">{html_text}</div>', unsafe_allow_html=True)


def section_block(title: str):
    st.markdown(f'<div class="module-block-title">{title}</div>', unsafe_allow_html=True)


def get_strat_vars(df, get_cat_cols_fn):
    priority = [c for c in STRAT_PRIORITY if c in df.columns]
    others = [c for c in get_cat_cols_fn(df) if c not in priority]
    return priority + others
