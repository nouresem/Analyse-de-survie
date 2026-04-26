"""
app.py
------
Application Streamlit d'Analyse de Survie Luceris
Auteurs : Bouguessa & Sbartai & Zougui - 2025/2026
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from io import BytesIO

# ─── Modules locaux ────────────────────────────────────────────────────────────
from modules.data_loader import (
    load_csv, validate_columns, add_derived_columns,
    detect_and_remove_duplicates, get_variable_types, ENCODINGS, SEPARATORS,
)
from modules.preprocessing import missing_summary, apply_imputation, missing_heatmap_data, MISSING_NOTE
from modules.descriptive import (
    get_numeric_cols, get_cat_cols, categorical_summary,
    plot_stacked_bar, pairplot_fig, bivariate_boxplot, event_rate_by_group,
)
from modules.kaplan_meier import (
    fit_kaplan_meier, get_km_table, get_median_survival,
    stratified_km, risk_table_df,
)
from modules.nelson_aalen import (
    fit_nelson_aalen, stratified_na, compare_km_na, NELSON_AALEN_EXPLANATION,
)
from modules.cox_model import (
    fit_cox, cox_results_table, test_proportional_hazards,
    get_martingale_residuals, get_deviance_residuals, waterfall_contributions,
    predict_individual_survival, predict_risk_score, encode_dataframe,
)
from modules.prediction import (
    predict_km_group, survival_table_from_km, survival_table_full,
    style_survival_table, compute_risk_percentiles, PRED_TIMEPOINTS,
)
from modules.log_rank_tests import run_all_weighted_tests, multivariate_test
from utils.plots import (
    plot_km_curve, plot_forest, plot_histogram_kde, plot_boxplot,
    plot_correlation_heatmap, plot_bar, plot_nelson_aalen,
    PALETTE, GROUP_COLORS,
)
from utils.stats_helpers import (
    descriptive_stats_numeric, cramers_v_matrix, chi2_test,
    run_logrank_test, bonferroni_pairwise_logrank, conditional_survival, get_risk_level,
)
from core.navigation import (
    NAV_APERCO, NAV_MANQUANT, NAV_STAT, NAV_GRAPH, NAV_SURVIE, NAV_PRED, NAV_COX, NAV_TEST, TABS_LIST
)
from core.helpers import interp_card, section_block, get_strat_vars
from core.session import init_session, persist_auto_session, process_search
from ui.layout import render_landing_page, render_header, render_sidebar
from views.visualisation import render_visualisation
from views.missing_data import render_missing_data
from views.descriptive import render_descriptive
from views.graphs import render_graphs
from views.survival import render_survival
from views.cox import render_cox
from views.tests import render_tests
from views.prediction import render_prediction

# ─── Imports optionnels (modules v2 uniquement) ───────────────────────────────
try:
    from modules.descriptive import get_contingency_interpretation
    HAS_CONTINGENCY_INTERP = True
except ImportError:
    HAS_CONTINGENCY_INTERP = False

try:
    from modules.cox_model import get_cox_interpretation
    HAS_COX_INTERP = True
except ImportError:
    HAS_COX_INTERP = False

try:
    from modules.kaplan_meier import get_km_interpretation
    HAS_KM_INTERP = True
except ImportError:
    HAS_KM_INTERP = False

try:
    from modules.log_rank_tests import get_logrank_interpretation
    HAS_LOGRANK_INTERP = True
except ImportError:
    HAS_LOGRANK_INTERP = False

try:
    from modules.nelson_aalen import get_na_interpretation
    HAS_NA_INTERP = True
except ImportError:
    HAS_NA_INTERP = False

# ─── Dossier de sauvegarde ────────────────────────────────────────────────────
SAVE_DIR = "saved_cases"
os.makedirs(SAVE_DIR, exist_ok=True)
AUTO_SESSION_FILE = os.path.join(SAVE_DIR, "__autosession__.pkl")
LOGO_PATH = os.path.join("assets", "Luceris logo.jpg")
LOGO_PATH_MODULES = os.path.join("assets", "logo modules.jpg")

# ─── Configuration page ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Luceris",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# STYLES GLOBAUX 
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
#MainMenu, footer { visibility: hidden; }

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;1,400&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', 'Helvetica Neue', sans-serif; }

:root {
    --luceris-deep: #1F4D5A;
    --luceris-ocean: #346C76;
    --luceris-sea: #4A889F;
    --luceris-mint: #6ABFAE;
    --luceris-ice: #CFE7EE;
    --luceris-cloud: #F3FAFC;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(1100px 420px at 8% -6%, rgba(106, 191, 174, 0.26), transparent 58%),
        radial-gradient(900px 360px at 92% -8%, rgba(74, 136, 159, 0.24), transparent 52%),
        linear-gradient(160deg, #F7FCFD 0%, #EEF7FA 42%, #F6FBFF 100%);
    color: #1E293B;
}

.main .block-container {
    padding-top: 1.45rem;
}

section[data-testid="stSidebar"] {
    background:
        radial-gradient(500px 280px at 15% -8%, rgba(106, 191, 174, 0.24), transparent 56%),
        linear-gradient(175deg, #FAFEFF 0%, #EEF7FA 60%, #E9F3F8 100%);
    border-right: 1px solid #CFE2EA;
    box-shadow: 8px 0 26px rgba(31, 77, 90, 0.08);
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] label { color: #33545E !important; font-size: 0.82rem; }
section[data-testid="stSidebar"] h3 {
    color: var(--luceris-ocean) !important; font-size: 0.78rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.12em; margin-top: 1.2rem;
}

div[role="radiogroup"] {
    flex-direction: row; gap: 0;
    border-bottom: 1px solid #CAE2EA;
    margin-bottom: 28px;
    padding: 6px 8px;
    border-radius: 14px;
    background: rgba(255, 255, 255, 0.55);
    backdrop-filter: blur(10px);
}
div[role="radiogroup"] > label {
    padding: 10px 18px; background-color: transparent; color: #5E7386;
    border-radius: 10px 10px 0 0; border: 1px solid transparent; cursor: pointer; font-size: 0.86rem;
    font-weight: 500; transition: all 0.22s ease; white-space: nowrap;
}
div[role="radiogroup"] > label > div:first-child { display: none; }
div[role="radiogroup"] > label:hover { color: var(--luceris-ocean) !important; }
div[role="radiogroup"] > label[data-checked="true"],
div[role="radiogroup"] > label[aria-checked="true"] {
    color: var(--luceris-deep) !important; font-weight: 700;
    border: 1px solid rgba(74, 136, 159, 0.55) !important;
    border-bottom: 2px solid var(--luceris-sea) !important;
    background: linear-gradient(135deg, #EFF9FB 0%, #DFF2F7 100%) !important;
    text-shadow: none;
}
div[role="radiogroup"] label:has(input:checked) {
    color: var(--luceris-deep) !important;
    font-weight: 700 !important;
    border: 1px solid rgba(106, 191, 174, 0.78) !important;
    border-bottom: 2px solid var(--luceris-sea) !important;
    background: linear-gradient(135deg, #E9F8FB 0%, #D6F3EA 100%) !important;
    box-shadow: 0 8px 16px rgba(52, 108, 118, 0.16);
}
div[role="radiogroup"] label:has(input:checked) span {
    color: var(--luceris-deep) !important;
}

div[data-testid="metric-container"] {
    background: linear-gradient(150deg, rgba(255,255,255,0.96), rgba(245,252,255,0.94));
    border: 1px solid #D5E8EF;
    border-top: 3px solid var(--luceris-mint);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 10px 26px rgba(45, 95, 110, 0.08);
    transition: all 0.24s ease;
}
div[data-testid="metric-container"]:hover {
    transform: translateY(-2px);
    border-top-color: var(--luceris-sea);
    box-shadow: 0 14px 30px rgba(45, 95, 110, 0.15);
}
div[data-testid="metric-container"] label { color: #5D7684 !important; font-size: 0.78rem !important; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600; }
div[data-testid="metric-container"] [data-testid="metric-value"] { color: #0F172A !important; font-size: 1.6rem !important; font-weight: 600; }
div[data-testid="metric-container"] [data-testid="metric-delta"] { color: #3F6170 !important; font-size: 0.8rem !important; }

.stTextInput>div>div>input, .stSelectbox>div>div>div, .stMultiSelect>div>div {
    background-color: rgba(255,255,255,0.96) !important; color: #0F172A !important;
    border: 1px solid #C7DBE4 !important; border-radius: 10px; font-size: 0.88rem;
}
.stTextInput>div>div>input:focus { border-color: var(--luceris-sea) !important; box-shadow: 0 0 0 2px rgba(74,136,159,0.2) !important; }
.stSlider>div>div>div { color: var(--luceris-ocean) !important; }

.stButton>button {
    border-radius: 10px; border: 1px solid #C8DEE7;
    background: linear-gradient(145deg, #FFFFFF 0%, #F3FBFF 100%); color: #294A59;
    font-size: 0.86rem; font-weight: 600; padding: 8px 18px; transition: all 0.2s ease;
}
.stButton>button:hover { border-color: var(--luceris-sea); color: var(--luceris-deep); box-shadow: 0 6px 14px rgba(52,108,118,0.14); background: #F2FBFD; }
.stButton>button[kind="primary"] {
    background: linear-gradient(125deg, #6ABFAE 0%, #4A889F 55%, #346C76 100%);
    border-color: #346C76;
    color: #FFFFFF;
}
.stButton>button[kind="primary"]:hover {
    background: linear-gradient(125deg, #75C9B8 0%, #5A95A9 55%, #2D5D6E 100%);
    box-shadow: 0 10px 18px rgba(52,108,118,0.28);
    transform: translateY(-1px);
}

.streamlit-expanderHeader {
    background: linear-gradient(140deg, #F8FCFF 0%, #ECF6FA 100%) !important;
    color: #2E4D5D !important;
    border: 1px solid #CFE2EA !important;
    border-radius: 10px !important;
    font-size: 0.87rem;
}
.streamlit-expanderContent { background: rgba(255,255,255,0.96) !important; border: 1px solid #D3E5ED !important; border-top: none !important; }

[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }
[data-testid="stDataFrame"] thead tr th { background: #EAF4F8 !important; color: #406172 !important; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; }
[data-testid="stDataFrame"] tbody tr:hover td { background: #EAF8FC !important; }

.stTabs [data-baseweb="tab-list"] { background: linear-gradient(150deg, #F6FCFE 0%, #ECF6FA 100%) !important; border-radius: 12px 12px 0 0 !important; gap: 0 !important; border-bottom: 1px solid #CEE2EA !important; }
.stTabs [data-baseweb="tab"] { color: #5A7282 !important; font-size: 0.85rem; padding: 10px 22px !important; }
.stTabs [aria-selected="true"] { color: #275063 !important; border-bottom: 3px solid #4A889F !important; background: #FFFFFF !important; }
.stTabs [data-baseweb="tab-panel"] { background: rgba(255,255,255,0.98) !important; border: 1px solid #D4E7EE !important; border-top: none !important; border-radius: 0 0 12px 12px !important; padding: 24px !important; box-shadow: 0 8px 18px rgba(52,108,118,0.08); }

hr { border-color: #D4E6ED !important; margin: 2rem 0 !important; }
h1, h2, h3 { color: #0F172A !important; font-weight: 600 !important; }
h2 { font-size: 1.15rem !important; }
h3 { font-size: 0.95rem !important; color: #2F5060 !important; font-weight: 600 !important; }
.stAlert { border-radius: 10px !important; border-left-width: 4px !important; font-size: 0.87rem; box-shadow: 0 5px 16px rgba(52,108,118,0.1); }

.luceris-logo { display: flex; align-items: center; gap: 10px; padding: 4px 0 12px 0; }
.luceris-logo .mark { width: 26px; height: 26px; border: 2px solid #4A889F; border-right: none; border-top: none; border-radius: 0 0 0 6px; box-shadow: -1px 1px 6px rgba(74,136,159,0.25); }
.luceris-logo .wordmark { font-size: 1.4rem; font-weight: 600; color: #0F172A; letter-spacing: 0.01em; line-height: 1; }
.luceris-logo .wordmark span { color: #346C76; text-shadow: none; }
.luceris-logo .tag { font-size: 0.7rem; color: #64748B; text-transform: uppercase; letter-spacing: 0.12em; margin-top: 2px; }

.landing-card { background: #FFFFFF; border: 1px solid #D9E2EC; border-radius: 14px; padding: 44px 48px; backdrop-filter: none; }
.landing-title { font-size: 4rem; font-weight: 700; background: linear-gradient(135deg, #0F766E 0%, #0EA5E9 55%, #2563EB 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; line-height: 1.05; letter-spacing: -0.02em; }
.landing-subtitle { color: #475569; font-size: 1rem; font-weight: 400; margin-top: 8px; letter-spacing: 0.04em; }
.landing-divider { width: 48px; height: 2px; background: linear-gradient(90deg,#4A889F,transparent); margin: 28px 0; border-radius: 2px; }

.interp-card { background: linear-gradient(145deg, #F0FBFD 0%, #E7F5F8 100%); border: 1px solid #BFDDE8; border-left: 4px solid #4A889F; border-radius: 11px; padding: 14px 18px; margin: 10px 0; font-size: 0.88rem; color: #2C4D5A; line-height: 1.6; box-shadow: 0 5px 14px rgba(52,108,118,0.08); }
.interp-card strong { color: #0F172A; }
.interp-card em { color: #346C76; font-style: normal; }

.module-block-title {
    margin: 12px 0 8px 0;
    padding: 10px 12px;
    border-left: 5px solid #4A889F;
    background: linear-gradient(135deg, #EAF8FC 0%, #EAF7F2 100%);
    border-radius: 10px;
    color: #173644;
    font-weight: 700;
    font-size: 1rem;
    box-shadow: 0 8px 16px rgba(52,108,118,0.08);
}

[data-testid="stForm"] {
    background: rgba(255,255,255,0.97);
    border: 1px solid #D3E6EE;
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 10px 24px rgba(52,108,118,0.09);
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# DIALOGS
# ══════════════════════════════════════════════════════════════════════════════
@st.dialog("Effectif total (N)")
def explain_n():
    st.markdown("### Taille de l'échantillon")
    st.write("Nombre total d'unités d'observation incluses au début de l'analyse.")
    st.info("Un effectif élevé réduit l'erreur type et augmente la fiabilité des courbes de survie.")

@st.dialog("Événements observés")
def explain_events():
    st.markdown("### Sujets avec événement")
    st.write("Nombre d'unités ayant atteint l'état final étudié durant la période d'observation.")
    st.write("Ce sont les points qui provoquent les 'marches' descendantes sur la courbe de Kaplan-Meier.")

@st.dialog("Observations censurées")
def explain_censored():
    st.markdown("### Données censurées")
    st.write("Sujets n'ayant pas connu l'événement à la fin du suivi.")
    st.warning("La censure indique que l'événement n'a pas eu lieu *avant* le temps T, mais sa survenue future est inconnue.")

@st.dialog("Suivi médian")
def explain_median():
    st.markdown("### Médiane d'observation")
    st.write("Temps pour lequel 50 % de l'échantillon a été observé.")
    st.write("⚠️ Ce n'est **pas** la survie médiane, mais la tendance centrale des durées disponibles.")

@st.dialog("Limites temporelles")
def explain_bounds():
    st.markdown("### Fenêtre temporelle")
    st.write("- **Durée minimale** : Temps le plus court avant un événement ou une censure.")
    st.write("- **Durée maximale** : Point le plus éloigné dans le temps de l'observation la plus longue.")


init_session(AUTO_SESSION_FILE)

if st.session_state["df"] is None:
    render_landing_page(
        logo_path=LOGO_PATH,
        save_dir=SAVE_DIR,
        encodings=ENCODINGS,
        separators=SEPARATORS,
        load_csv_fn=load_csv,
        add_derived_columns_fn=add_derived_columns,
    )

current_view = render_header(logo_path=LOGO_PATH_MODULES, tabs_list=TABS_LIST, process_search_fn=process_search)
render_sidebar(
    save_dir=SAVE_DIR,
    auto_session_file=AUTO_SESSION_FILE,
    encodings=ENCODINGS,
    separators=SEPARATORS,
    load_csv_fn=load_csv,
    add_derived_columns_fn=add_derived_columns,
)


# ══════════════════════════════════════════════════════════════════════════════
# VARIABLES GLOBALES
# ══════════════════════════════════════════════════════════════════════════════
df        = st.session_state.get("df_filtered", st.session_state["df"])
df_full   = st.session_state["df"]
time_col  = st.session_state["time_col"]
event_col = st.session_state["event_col"]
strat_vars = get_strat_vars(df, get_cat_cols)

# Persistance auto de la session active (navigation incluse).
persist_auto_session(AUTO_SESSION_FILE)


ROUTES = {
    NAV_APERCO: lambda: render_visualisation(df, time_col, event_col, interp_card),
    NAV_MANQUANT: lambda: render_missing_data(df, time_col, event_col, MISSING_NOTE, PALETTE, interp_card),
    NAV_STAT: lambda: render_descriptive(
        df,
        time_col,
        event_col,
        plot_correlation_heatmap,
        PALETTE,
        interp_card,
        HAS_CONTINGENCY_INTERP,
        get_contingency_interpretation if HAS_CONTINGENCY_INTERP else None,
    ),
    NAV_GRAPH: lambda: render_graphs(df, time_col, event_col, interp_card),
    NAV_SURVIE: lambda: render_survival(
        df,
        time_col,
        event_col,
        strat_vars,
        interp_card,
        section_block,
        HAS_KM_INTERP,
        HAS_NA_INTERP,
        HAS_LOGRANK_INTERP,
        get_km_interpretation if HAS_KM_INTERP else None,
        get_na_interpretation if HAS_NA_INTERP else None,
        get_logrank_interpretation if HAS_LOGRANK_INTERP else None,
    ),
    NAV_COX: lambda: render_cox(
        df,
        time_col,
        event_col,
        interp_card,
        section_block,
        HAS_COX_INTERP,
        get_cox_interpretation if HAS_COX_INTERP else None,
    ),
    NAV_TEST: lambda: render_tests(
        df,
        time_col,
        event_col,
        strat_vars,
        interp_card,
        section_block,
        HAS_LOGRANK_INTERP,
        get_logrank_interpretation if HAS_LOGRANK_INTERP else None,
    ),
    NAV_PRED: lambda: render_prediction(df, time_col, event_col, strat_vars, interp_card, section_block),
}

view_renderer = ROUTES.get(current_view)
if view_renderer is not None:
    view_renderer()