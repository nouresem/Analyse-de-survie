import os
import pickle

import streamlit as st

from core.navigation import (
    NAV_APERCO,
    NAV_COX,
    NAV_GRAPH,
    NAV_MANQUANT,
    NAV_PRED,
    NAV_STAT,
    NAV_SURVIE,
    NAV_TEST,
)


def init_session(auto_session_file: str):
    defaults = {
        "df_raw": None,
        "df": None,
        "df_clean": None,
        "df_filtered": None,
        "dataset_name": "dataset.csv",
        "time_col": "Time_to_Event",
        "event_col": "Event_Observed",
        "cox_model": None,
        "cox_covariates": [],
        "cox_enc_cols": [],
        "df_cox_encoded": None,
        "cox_context": {},
        "survival_report_pdf": None,
        "active_case": "Nouvelle étude",
        "nav_radio": NAV_APERCO,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if st.session_state.get("df") is None and os.path.exists(auto_session_file):
        try:
            with open(auto_session_file, "rb") as f:
                auto_data = pickle.load(f)
            for k, v in auto_data.items():
                st.session_state[k] = v
        except Exception:
            pass


def persist_auto_session(auto_session_file: str):
    if st.session_state.get("df") is None:
        return
    auto_data = {
        "df_raw": st.session_state.get("df_raw"),
        "df": st.session_state.get("df"),
        "df_filtered": st.session_state.get("df_filtered"),
        "dataset_name": st.session_state.get("dataset_name"),
        "df_clean": st.session_state.get("df_clean"),
        "time_col": st.session_state.get("time_col"),
        "event_col": st.session_state.get("event_col"),
        "cox_model": st.session_state.get("cox_model"),
        "cox_covariates": st.session_state.get("cox_covariates"),
        "cox_enc_cols": st.session_state.get("cox_enc_cols"),
        "df_cox_encoded": st.session_state.get("df_cox_encoded"),
        "cox_context": st.session_state.get("cox_context"),
        "survival_report_pdf": st.session_state.get("survival_report_pdf"),
        "active_case": st.session_state.get("active_case"),
        "nav_radio": st.session_state.get("nav_radio", NAV_APERCO),
    }
    try:
        with open(auto_session_file, "wb") as f:
            pickle.dump(auto_data, f)
    except Exception:
        pass


def process_search():
    q = st.session_state.get("search_bar", "").lower()
    if not q:
        return
    routing = {
        ("cox", "regression", "modele", "hasard", "hazard"): NAV_COX,
        ("km", "kaplan", "survie", "nelson", "aalen"): NAV_SURVIE,
        ("pred", "simul", "individu", "profil"): NAV_PRED,
        ("manquant", "imput", "nan", "vide", "missing"): NAV_MANQUANT,
        ("stat", "desc", "frequence", "kurtosis", "skew"): NAV_STAT,
        ("graph", "visu", "plot", "densite", "scatter"): NAV_GRAPH,
        ("test", "log", "rank", "breslow", "comparer", "paire"): NAV_TEST,
    }
    for keywords, view in routing.items():
        if any(w in q for w in keywords):
            st.session_state["nav_radio"] = view
            return
    st.session_state["nav_radio"] = NAV_APERCO
