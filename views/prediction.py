import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.cox_model import predict_individual_survival, predict_risk_score, waterfall_contributions
from modules.prediction import (
    build_profile,
    compute_risk_percentiles,
    predict_km_group,
    style_survival_table,
    survival_table_from_km,
    survival_table_full,
)
from utils.plots import PALETTE
from utils.stats_helpers import get_risk_level


def render_prediction(df, time_col, event_col, strat_vars, interp_card, section_block):
    st.header("Inférence individuelle des risques")
    section_block("Paramètres physiologiques (Covariables)")
    c1, c2, c3 = st.columns(3)
    with c1:
        age_pred = st.number_input("Âge au temps T0", 18, 100, 55, key="pred_age")
        sex_pred = st.radio("Sexe biologique", ["Male", "Female"], key="pred_sex")
        smoker_pred = st.radio("Statut tabagique", ["Yes", "No"], key="pred_smoker")
    with c2:
        bmi_pred = st.number_input("Indice de Masse Corporelle", 10.0, 60.0, 25.0, key="pred_bmi")
        treat_pred = st.selectbox("Bras thérapeutique", ["Standard", "Experimental"], key="pred_treat")
        pa_pred = st.selectbox("Indice d'activité motrice", ["Low", "Moderate", "High"], key="pred_pa")
    with c3:
        comor_pred = st.number_input("Score de comorbidités", 0, 10, 2, key="pred_comor")

    tr_age = "<50" if age_pred < 50 else ("50-60" if age_pred <= 60 else ">60")
    tr_bmi = "<18" if bmi_pred < 18 else ("18-26" if bmi_pred <= 26 else ">26")
    st.info(f"Classification dérivée : Tranche_Age = **{tr_age}** | Tranche_BMI = **{tr_bmi}**")
    group_val_map = {
        "Sex": sex_pred,
        "Smoker": smoker_pred,
        "Treatment": treat_pred,
        "Tranche_Age": tr_age,
        "Tranche_BMI": tr_bmi,
        "Physical_Activity": pa_pred,
    }

    st.markdown("---")
    section_block("Estimation localisée (Modèle discret KM)")
    strat_pred = st.selectbox("Critère de localisation", strat_vars[:3] if strat_vars else [], key="km_pred_strat")
    if strat_pred in group_val_map:
        grp_val = group_val_map[strat_pred]
        try:
            kmf_pg = predict_km_group(df, time_col, event_col, strat_pred, grp_val)
            if kmf_pg:
                tbl_km = survival_table_from_km(kmf_pg, [12, 24, 36, 60])

                def color_s(val):
                    try:
                        v = float(val)
                        if v > 0.75:
                            return "background-color:#DCFCE7; color:#166534"
                        if v > 0.5:
                            return "background-color:#FEF9C3; color:#854D0E"
                        return "background-color:#FEE2E2; color:#991B1B"
                    except Exception:
                        return ""

                st.markdown(f"Sous-groupe : **{strat_pred} = {grp_val}** (N = {len(df[df[strat_pred].astype(str)==str(grp_val)])})")
                st.dataframe(tbl_km.style.applymap(color_s, subset=["S(t)"]), use_container_width=True, hide_index=True)
        except Exception as e:
            st.warning(f"Erreur sous-modèle : {e}")

    st.markdown("---")
    section_block("Projection stochastique (Régression à risques proportionnels)")
    if st.session_state.get("cox_model") is None:
        st.info("Le modèle de Cox doit être ajusté dans l'onglet **Modèle de Cox** pour activer le moteur prédictif complet.")
        interp_card(
            "La prédiction individuelle projette S(t|x) pour un profil de covariables donné, ainsi qu'un score HR global relatif à la cohorte de référence."
        )
        return

    cph_pred = st.session_state["cox_model"]
    cox_context = st.session_state.get("cox_context", getattr(cph_pred, "_cox_context", {}))
    cov_pred = st.session_state["cox_covariates"]
    profile_dict = {
        "Age": age_pred,
        "Sex": sex_pred,
        "Smoker": smoker_pred,
        "BMI": bmi_pred,
        "Treatment": treat_pred,
        "Physical_Activity": pa_pred,
        "Comorbidities": comor_pred,
    }
    try:
        profile_enc = build_profile(df, profile_dict, cox_context)

        med_profile = {}
        for c in cov_pred:
            med_profile[c] = df[c].median() if df[c].dtype in [np.float64, np.int64] else df[c].mode()[0]
        med_enc = build_profile(df, med_profile, cox_context)
        surv_base = predict_individual_survival(cph_pred, med_enc)
        surv_pred = predict_individual_survival(cph_pred, profile_enc)
        risk_score = predict_risk_score(cph_pred, profile_enc)
        p25, p75 = compute_risk_percentiles(cph_pred, st.session_state["df_cox_encoded"])
        risk_level = get_risk_level(risk_score, p25, p75)

        fig_pred = go.Figure()
        fig_pred.add_trace(
            go.Scatter(
                x=surv_pred["time"],
                y=surv_pred["S(t)"],
                mode="lines",
                name="Sujet d'étude",
                line=dict(color=PALETTE["primary"], width=3),
                fill="toself",
                fillcolor="rgba(20,184,166,0.12)",
            )
        )
        fig_pred.add_trace(
            go.Scatter(
                x=surv_base["time"],
                y=surv_base["S(t)"],
                mode="lines",
                name="Sujet de référence basale",
                line=dict(color=PALETTE["muted"], width=2, dash="dash"),
            )
        )
        fig_pred.add_hline(
            y=0.5,
            line_dash="dot",
            line_color=PALETTE["accent"],
            annotation_text="S(t)=0,5",
            annotation_font=dict(color=PALETTE["accent"], size=11),
        )
        fig_pred.update_layout(
            title="Probabilités de survie S(t) : Sujet courant vs Baseline",
            xaxis_title="Temps (mois)",
            yaxis_title="S(t)",
            template="plotly_white",
            plot_bgcolor=PALETTE["surface"],
            paper_bgcolor=PALETTE["background"],
            yaxis=dict(range=[0, 1.05], tickformat=".0%"),
            font=dict(family="'DM Sans',sans-serif", color=PALETTE["text"]),
            hoverlabel=dict(bgcolor=PALETTE["surface2"], bordercolor=PALETTE["primary"]),
        )
        st.plotly_chart(fig_pred, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Score de risque (HR global)", f"{risk_score:.4f}")
        c2.metric("Classification du risque relatif", risk_level)
        c3.metric("Seuil P75 de la cohorte", f"{p75:.4f}")
        if risk_score > p75:
            interp_card(
                f"HR = <strong>{risk_score:.4f}</strong> : profil dans le <strong>quartile supérieur</strong>. Risque instantané élevé, vigilance recommandée."
            )
        elif risk_score < p25:
            interp_card(f"HR = <strong>{risk_score:.4f}</strong> : profil dans le <strong>quartile inférieur</strong>. Pronostic favorable.")
        else:
            interp_card(f"HR = <strong>{risk_score:.4f}</strong> proche de la médiane (Q1={p25:.3f}, Q3={p75:.3f}). Risque intermédiaire.")

        st.markdown("**Projection matricielle de S(t) (pas = 6 mois)**")
        full_tbl = survival_table_full(cph_pred, profile_enc)
        display_tbl = style_survival_table(full_tbl)
        colors_tbl = full_tbl["_color"].tolist()

        def color_row(row):
            c = colors_tbl[row.name] if row.name < len(colors_tbl) else "white"
            bg = {"green": "#DCFCE7", "orange": "#FEF3C7", "red": "#FEE2E2"}.get(c, "#F8FAFC")
            return [f"background-color:{bg}"] * len(row)

        st.dataframe(display_tbl.style.apply(color_row, axis=1), use_container_width=True, hide_index=True)
        st.download_button("⬇  Exporter le vecteur prédictif (CSV)", display_tbl.to_csv(index=False).encode(), "vecteur_pred.csv", "text/csv")
        st.markdown("**Décomposition linéaire du score de risque (β × x)**")
        try:
            contrib_df = waterfall_contributions(cph_pred, profile_enc)
            cc = [PALETTE["danger"] if v > 0 else PALETTE["success"] for v in contrib_df["Contribution (beta*x)"]]
            fig_wf = go.Figure(
                go.Bar(
                    x=contrib_df["Variable"],
                    y=contrib_df["Contribution (beta*x)"],
                    marker_color=cc,
                    marker_line=dict(width=0.5, color="rgba(100,116,139,0.25)"),
                    text=contrib_df["Direction"],
                    textposition="outside",
                    textfont=dict(size=10, color=PALETTE["text"]),
                    hovertemplate="%{x}<br>β×x = %{y:.4f}<extra></extra>",
                )
            )
            fig_wf.update_layout(
                title="Poids relatifs des paramètres physiologiques étudiés",
                xaxis_title="Vecteur de covariables",
                yaxis_title="Amplitude d'effet (Log-HR)",
                template="plotly_white",
                plot_bgcolor=PALETTE["surface"],
                paper_bgcolor=PALETTE["background"],
                showlegend=False,
                font=dict(family="'DM Sans',sans-serif", color=PALETTE["text"]),
            )
            st.plotly_chart(fig_wf, use_container_width=True)
            interp_card(
                "<span style='color:#F87171'>Rouge</span> : contribution positive au risque. <span style='color:#34D399'>Vert</span> : effet protecteur. Hauteur = poids absolu dans le score final."
            )
        except Exception as e:
            st.warning(f"Matrice de pondération non synthétisable : {e}")
    except Exception as e:
        st.error(f"Inférence rejetée : {e}")
