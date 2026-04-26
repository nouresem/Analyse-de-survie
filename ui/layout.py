import glob
import os
import pickle
from datetime import datetime

import pandas as pd
import streamlit as st
from modules.reporting import build_survival_report_html


def render_saved_cases(save_dir: str, section_key: str, show_active: bool = False):
    st.markdown("### Historique des sauvegardes")
    saved_files = glob.glob(f"{save_dir}/*.pkl")
    saved_files.sort(key=os.path.getmtime, reverse=True)
    st.caption(f"{len(saved_files)} sauvegarde(s) disponible(s)")

    if not saved_files:
        st.caption("Aucune session sauvegardée.")
        return

    for f_path in saved_files:
        c_name = os.path.basename(f_path).replace(".pkl", "")
        m_time = datetime.fromtimestamp(os.path.getmtime(f_path)).strftime("%d/%m/%Y %H:%M")
        is_active = c_name == st.session_state.get("active_case")
        exp_title = f"{c_name} {'(active)' if (show_active and is_active) else ''}".strip()

        with st.expander(exp_title):
            st.caption(f"Modifié le {m_time}")
            cr, cd = st.columns(2)
            if cr.button("Restaurer", key=f"{section_key}_res_{c_name}", use_container_width=True):
                try:
                    with open(f_path, "rb") as f:
                        for k, v in pickle.load(f).items():
                            st.session_state[k] = v
                    st.session_state["active_case"] = c_name
                    st.rerun()
                except Exception as e:
                    st.error(f"Erreur : {e}")

            if cd.button("Supprimer", key=f"{section_key}_del_{c_name}", use_container_width=True):
                try:
                    os.remove(f_path)
                    if is_active:
                        st.session_state["active_case"] = "Nouvelle étude"
                    st.rerun()
                except Exception as e:
                    st.error(f"Erreur : {e}")


def render_landing_page(logo_path: str, save_dir: str, encodings, separators, load_csv_fn, add_derived_columns_fn):
    st.markdown("""
    <style>
        .landing-shell {
            position: relative;
            padding: 8px;
            border-radius: 20px;
            background: linear-gradient(130deg, rgba(106,191,174,0.2), rgba(74,136,159,0.2));
        }
        .landing-card {
            background:
                radial-gradient(600px 200px at 10% -10%, rgba(106,191,174,0.22), transparent 60%),
                linear-gradient(145deg, #ffffff, #f3fbff);
            padding: 2.2rem;
            border-radius: 16px;
            box-shadow: 0 18px 38px rgba(52, 108, 118, 0.14);
            border: 1px solid #cde4ec;
            border-top: 5px solid #4A889F;
            text-align: center;
        }
        .landing-subtitle {
            color: #346C76;
            font-weight: 700;
            font-size: 1.2rem;
            text-transform: uppercase;
            letter-spacing: 1.6px;
            margin-bottom: 8px;
        }
        .landing-divider {
            height: 3px;
            background: linear-gradient(90deg, transparent, #6ABFAE, #4A889F, transparent);
            margin: 18px auto;
            width: 46%;
            border-radius: 999px;
        }
        .landing-text {
            color: #355462;
            font-size: 0.98rem;
            line-height: 1.85;
            max-width: 780px;
            margin: 0 auto;
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(125deg, #6ABFAE 0%, #4A889F 58%, #346C76 100%) !important;
            color: white !important;
            border: 1px solid #346C76 !important;
            border-radius: 10px !important;
            transition: all 0.3s ease !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background: linear-gradient(125deg, #79CCBC 0%, #5A95A9 58%, #2D5D6E 100%) !important;
            box-shadow: 0 10px 18px rgba(52, 108, 118, 0.33) !important;
            transform: translateY(-1px) !important;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    _, col_center, _ = st.columns([1, 3.6, 1])
    with col_center:
        _, logo_mid, _ = st.columns([1, 2.2, 1])
        with logo_mid:
            st.image(logo_path, use_container_width=True)

        st.markdown("""
        <div class="landing-shell">
        <div class="landing-card">
            <div class="landing-subtitle">Transformez vos données brutes en insights décisionnels</div>
            <div class="landing-divider"></div>
            <p class="landing-text">
                Importez votre fichier CSV pour explorer, modéliser et interpréter vos analyses de survie avec précision.<br>
            </p>
        </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        tab_new, tab_load = st.tabs(["Nouvelle analyse", "  Études sauvegardées"])
        with tab_new:
            uploaded_file = st.file_uploader("Fichier CSV", type=["csv"], label_visibility="collapsed")
            c1, c2 = st.columns(2)
            with c1:
                encoding = st.selectbox("Encodage", encodings, index=0)
            with c2:
                sep_label = st.selectbox("Séparateur", list(separators.keys()), index=0)
            if st.button("Initialiser l'analyse", use_container_width=True, type="primary") and uploaded_file:
                with st.spinner("Chargement et validation des données…"):
                    df, msg = load_csv_fn(uploaded_file.read(), encoding=encoding, separator=separators[sep_label])
                    if df is not None:
                        df = add_derived_columns_fn(df)
                        st.session_state.update(
                            {
                                "df_raw": df.copy(),
                                "df": df.copy(),
                                "df_filtered": df.copy(),
                                "dataset_name": os.path.splitext(uploaded_file.name)[0],
                                "df_clean": None,
                                "cox_model": None,
                                "active_case": "Nouvelle importation",
                            }
                        )
                        st.rerun()
                    else:
                        st.error(msg)

        with tab_load:
            saved_files = glob.glob(f"{save_dir}/*.pkl")
            case_names = [os.path.basename(f).replace(".pkl", "") for f in saved_files]
            if not case_names:
                st.caption("Aucune session sauvegardée pour le moment.")
            else:
                selected_case = st.selectbox("Espace de travail à restaurer", ["--Sélectionner--"] + case_names)
                if st.button("Restaurer", use_container_width=True) and selected_case != "--Sélectionner--":
                    with st.spinner("Restauration de l'environnement…"):
                        with open(f"{save_dir}/{selected_case}.pkl", "rb") as f:
                            for k, v in pickle.load(f).items():
                                st.session_state[k] = v
                        st.session_state["active_case"] = selected_case
                        st.rerun()
    st.stop()


def render_header(logo_path: str, tabs_list, process_search_fn):
    st.markdown("""
<style>
    .logo-container {
        display: flex;
        align-items: center;
        justify-content: flex-start; /* Aligné à gauche pour mieux le voir */
        padding: 5px;
    }
    
    /* Barre de recherche légèrement plus haute */
    div[data-testid="stTextInput"] input {
        font-size: 0.95rem !important;
        padding: 10px 15px !important; 
        border-radius: 8px !important;
    }
</style>
""", unsafe_allow_html=True)

    # Colonnes : 0.8 pour le logo (plus large), 1.2 pour la recherche
    col_logo, col_search = st.columns([0.7, 1.2])
    
    with col_logo:
        st.markdown('<div class="logo-container">', unsafe_allow_html=True)
        # On augmente la largeur à 180px pour une visibilité professionnelle
        st.image(logo_path, width=180)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_search:
        st.text_input(
            label="", # Label vide pour gagner de la place
            key="search_bar",
            on_change=process_search_fn,
            placeholder="Rechercher une fonctionnalité...",
            label_visibility="collapsed",
        )

    st.markdown("<div style='margin: 15px 0;'></div>", unsafe_allow_html=True)
    
    return st.radio(
        "Navigation", 
        tabs_list, 
        horizontal=True, 
        label_visibility="collapsed", 
        key="nav_radio"
    )



def render_sidebar(
    save_dir: str,
    auto_session_file: str,
    encodings,
    separators,
    load_csv_fn,
    add_derived_columns_fn,
):
    with st.sidebar:
        st.markdown(
            "<p style='color:#14B8A6;font-size:0.72rem;margin-bottom:2px;"
            "text-transform:uppercase;letter-spacing:0.12em;'>Espace actif</p>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**{st.session_state['active_case']}**")
        st.markdown("### Navigation")
        if st.button("Retour à la page d'accueil", use_container_width=True):
            st.session_state.clear()
            if os.path.exists(auto_session_file):
                try:
                    os.remove(auto_session_file)
                except Exception:
                    pass
            st.rerun()

        st.markdown("---")
        render_saved_cases(save_dir=save_dir, section_key="main", show_active=True)
        st.markdown("---")

        st.markdown("### Charger de nouvelles données")
        new_file = st.file_uploader("Fichier CSV", type=["csv"], label_visibility="collapsed", key="sidebar_upload")
        c_enc, c_sep = st.columns(2)
        with c_enc:
            enc2 = st.selectbox("Encodage", encodings, index=0, key="enc2")
        with c_sep:
            sep2 = st.selectbox("Séparateur", list(separators.keys()), index=0, key="sep2")
        if st.button("Charger les données", use_container_width=True) and new_file:
            with st.spinner("Chargement…"):
                df_new, msg = load_csv_fn(new_file.read(), encoding=enc2, separator=separators[sep2])
                if df_new is not None:
                    df_new = add_derived_columns_fn(df_new)
                    st.session_state.update(
                        {
                            "df_raw": df_new.copy(),
                            "df": df_new.copy(),
                            "df_filtered": df_new.copy(),
                            "dataset_name": os.path.splitext(new_file.name)[0],
                            "df_clean": None,
                            "cox_model": None,
                            "active_case": "Nouvelle importation",
                        }
                    )
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
        st.markdown("---")

        df_sidebar = st.session_state["df"]
        all_cols = list(df_sidebar.columns)
        st.markdown("### Variables de survie")
        t_idx = all_cols.index(st.session_state["time_col"]) if st.session_state["time_col"] in all_cols else 0
        e_idx = all_cols.index(st.session_state["event_col"]) if st.session_state["event_col"] in all_cols else 1
        st.session_state["time_col"] = st.selectbox("Variable de temps", all_cols, index=t_idx)
        st.session_state["event_col"] = st.selectbox("Variable d'événement", all_cols, index=e_idx)

        st.markdown("---")
        st.markdown("### Filtres interactifs")
        df_f = df_sidebar.copy()
        excl = [st.session_state["time_col"], st.session_state["event_col"], "PatientID", "ID"]

        if "Age" in df_f.columns:
            amin, amax = int(df_f["Age"].min()), int(df_f["Age"].max())
            ar = st.slider("Âge", amin, amax, (amin, amax), key="filter_Age")
            df_f = df_f[(df_f["Age"] >= ar[0]) & (df_f["Age"] <= ar[1])]

        for var, label in [
            ("Sex", "Sexe"),
            ("Smoker", "Fumeur"),
            ("Treatment", "Traitement"),
            ("Physical_Activity", "Activité physique"),
            ("Tranche_BMI", "Tranche BMI"),
        ]:
            if var in df_f.columns:
                opts = sorted(df_f[var].dropna().astype(str).unique().tolist())
                sel = st.multiselect(label, opts, default=opts, key=f"filter_{var}")
                if sel:
                    df_f = df_f[df_f[var].astype(str).isin(sel)]

        for col in [
            c
            for c in df_sidebar.columns
            if c not in excl
            and c not in ["Age", "Sex", "Smoker", "Treatment", "Physical_Activity", "Tranche_BMI"]
            and 0 < df_sidebar[c].nunique() <= 20
        ]:
            if pd.api.types.is_numeric_dtype(df_f[col]) and df_f[col].nunique() > 10:
                mn, mx = float(df_f[col].min()), float(df_f[col].max())
                if mn != mx:
                    val = st.slider(col, min_value=mn, max_value=mx, value=(mn, mx), key=f"filter_{col}")
                    df_f = df_f[(df_f[col] >= val[0]) & (df_f[col] <= val[1])]
            else:
                opts = sorted(df_f[col].dropna().astype(str).unique().tolist())
                sel = st.multiselect(col, opts, default=opts, key=f"filter_{col}")
                if sel:
                    df_f = df_f[df_f[col].astype(str).isin(sel)]

        if st.button("Réinitialiser les filtres", use_container_width=True):
            keys_to_delete = [k for k in st.session_state if k.startswith("filter_")]
            for k in keys_to_delete:
                del st.session_state[k]
            st.session_state["df_filtered"] = st.session_state["df"].copy()
            st.rerun()

        st.markdown(
            f"<p style='color:#475569;font-size:0.8rem;'>Échantillon : "
            f"<b style='color:#1E293B;'>{len(df_f)} / {len(df_sidebar)}</b> patients</p>",
            unsafe_allow_html=True,
        )
        st.session_state["df_filtered"] = df_f
        st.markdown("---")

        st.markdown("### Sauvegarder l'étude")
        ts_name = datetime.now().strftime("Etude_%d%m_%H%M%S")
        case_name_input = st.text_input("Nom de l'enregistrement", value=ts_name)
        if st.button("Enregistrer la session", use_container_width=True, type="primary"):
            save_data = {
                k: st.session_state.get(k)
                for k in [
                    "df_raw",
                    "df",
                    "df_filtered",
                    "dataset_name",
                    "df_clean",
                    "time_col",
                    "event_col",
                    "cox_model",
                    "cox_covariates",
                    "cox_enc_cols",
                    "df_cox_encoded",
                    "cox_context",
                ]
            }
            save_data["active_case"] = case_name_input
            try:
                with open(f"{save_dir}/{case_name_input}.pkl", "wb") as f:
                    pickle.dump(save_data, f)
                st.success(f"Sauvegardé : {case_name_input}")
                st.session_state["active_case"] = case_name_input
                st.rerun()
            except Exception as e:
                st.error(f"Erreur : {e}")

        st.markdown("---")
        st.markdown("### Rapport HTML")
        try:
            df_report = st.session_state.get("df_filtered", st.session_state.get("df"))
            html_report = build_survival_report_html(
                df=df_report,
                time_col=st.session_state["time_col"],
                event_col=st.session_state["event_col"],
                session_state=st.session_state,
                logo_path=os.path.join("assets", "Luceris logo.jpg"),
            )
            file_name = f"rapport_survie_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
            st.download_button(
                "Télécharger le rapport",
                data=html_report.encode("utf-8"),
                file_name=file_name,
                mime="text/html",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Génération du rapport impossible : {e}")

        st.markdown("---")
        st.markdown(
            """<p style='color:#334155;font-size:0.75rem;line-height:1.6;'>
    <b style='color:#475569;'>Version</b> 2.0.0<br>
    <b style='color:#475569;'>Auteurs</b> Bouguessa & Sbartai & Zougui<br>
    <b style='color:#475569;'>Année</b> 2025–2026<br>
    <b style='color:#475569;'>Env.</b> Python · Streamlit · Lifelines
    </p>""",
            unsafe_allow_html=True,
        )
