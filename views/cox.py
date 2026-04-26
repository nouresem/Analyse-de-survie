import matplotlib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from modules.cox_model import (
    cox_results_table,
    fit_cox,
    get_deviance_residuals,
    get_martingale_residuals,
    get_nonlinearity_table,
    test_proportional_hazards,
    get_error_analysis_interpretation,
)
from modules.descriptive import get_numeric_cols
from utils.plots import GROUP_COLORS, PALETTE, plot_forest


def render_cox(df, time_col, event_col, interp_card, section_block, has_cox_interp, get_cox_interpretation_fn=None):
    st.header("Modèle semi-paramétrique à risques proportionnels (Cox)")
    auto_covariates = [c for c in df.columns if c not in (time_col, event_col, "PatientID", "ID") and df[c].nunique(dropna=False) > 1]
    if not auto_covariates:
        st.error("Aucune covariable valide n'est disponible pour ajuster le modèle de Cox.")
        return

    with st.spinner("Ajustement automatique du modele de Cox..."):
        try:
            cph = None
            used_method = None
            last_error = None
            for ties_method in ["efron", "breslow", "exact"]:
                try:
                    cph = fit_cox(df, time_col, event_col, auto_covariates, ties=ties_method)
                    used_method = ties_method
                    break
                except Exception as fit_error:
                    last_error = fit_error

            if cph is None:
                raise RuntimeError(str(last_error) if last_error is not None else "Echec convergence")

            cox_context = getattr(cph, "_cox_context", {})
            st.session_state.update(
                {
                    "cox_model": cph,
                    "cox_covariates": auto_covariates,
                    "cox_enc_cols": list(cph.params_.index),
                    "df_cox_encoded": cph._training_data.copy(),
                    "cox_ties_method_used": used_method,
                    "cox_context": cox_context,
                }
            )
        except Exception:
            st.session_state["cox_model"] = None
            st.error(
                "Le modèle n'a pas pu converger avec vos données actuelles. Veuillez nettoyer vos variables dans l'onglet approprié."
            )
            if st.button("🔧 Accéder à l'outil de nettoyage", key="go_cleaning_tool_auto"):
                st.session_state["active_section"] = "Données manquantes"
                st.session_state["nav_radio"] = "Données manquantes"
                st.rerun()
            return

    if st.session_state.get("cox_model") is None:
        return

    cph = st.session_state["cox_model"]
    df_cox = st.session_state["df_cox_encoded"]
    used_method = st.session_state.get("cox_ties_method_used")
    if used_method:
        st.caption(f"Methode retenue automatiquement : {used_method}")
    st.markdown("---")
    section_block("Synthèse des coefficients estimés")
    results_df = cox_results_table(cph)

    def highlight_cox(val):
        try:
            if isinstance(val, float) and val < 0.05:
                return "background-color:#DCFCE7; color:#166534; font-weight:600"
        except Exception:
            pass
        return ""

    st.dataframe(results_df.style.applymap(highlight_cox, subset=["p-value"]), use_container_width=True, hide_index=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("C-index de Harrell", f"{cph.concordance_index_:.4f}")
    try:
        c2.metric("Log-Vraisemblance", f"{cph.log_likelihood_:.2f}")
        c3.metric("AIC", f"{cph.AIC_:.2f}")
    except Exception:
        pass
    if has_cox_interp and get_cox_interpretation_fn is not None:
        st.markdown("---")
        section_block("Interprétation détaillée par covariable")
        try:
            for note in get_cox_interpretation_fn(results_df):
                interp_card(note)
        except Exception:
            pass

    st.markdown("---")
    section_block("Diagramme des Rapports de Hasard (Forest Plot)")
    try:
        fp = cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].copy().reset_index()
        if "covariate" not in fp.columns:
            fp.rename(columns={fp.columns[0]: "covariate"}, inplace=True)
        st.plotly_chart(plot_forest(fp), use_container_width=True)
        interp_card(
            "<span style='color:#F87171'>Rouge</span> : HR &gt; 1 (facteur de risque). <span style='color:#34D399'>Vert</span> : HR ≤ 1 (effet protecteur). Semi-transparent = non significatif."
        )
    except Exception as e:
        st.warning(f"Rendu bloqué : {e}")

    st.markdown("---")
    section_block("Test de l'hypothèse de proportionnalité (Résidus de Schoenfeld)")
    with st.spinner("Évaluation des résidus partiels…"):
        try:
            ph_tbl = test_proportional_hazards(cph, df_cox, time_col, event_col)
            st.dataframe(ph_tbl, use_container_width=True, hide_index=True)
            violated = ph_tbl[ph_tbl["p-value"] < 0.05] if "p-value" in ph_tbl.columns else pd.DataFrame()
            if len(violated) > 0:
                interp_card(
                    f"⚠ PH <strong>violée</strong> pour : <em>{', '.join(violated.iloc[:,0].astype(str).tolist())}</em>. Effet variant dans le temps → envisagez stratification ou interaction temporelle."
                )
            else:
                interp_card("Hypothèse de <strong>proportionnalité satisfaite</strong> pour toutes les covariables. Modèle de Cox valide.")
        except Exception as e:
            st.warning(f"Évaluation rejetée : {e}")

    st.markdown("---")
    section_block("Évaluation des effets marginaux purs")
    context = st.session_state.get("cox_context", {})
    selected_features = context.get("selected_features", list(cph.params_.index))
    adj_var = st.selectbox("Axe d'intérêt (ceteris paribus)", selected_features, key="cox_adj_var")
    if adj_var:
        try:
            with st.spinner("Extraction de la surface de réponse…"):
                fig_adj = go.Figure()
                fig_mpl, ax_mpl = plt.subplots()
                if adj_var not in cph.params_.index:
                    raise ValueError(f"Variable {adj_var} absente des colonnes encodées du modèle.")
                vals = sorted(df_cox[adj_var].dropna().unique().tolist()) if adj_var in df_cox.columns else []
                vals = vals[:5] if vals else [-1.0, 0.0, 1.0]
                cph.plot_partial_effects_on_outcome(adj_var, vals, ax=ax_mpl)
                for i, line in enumerate(ax_mpl.get_lines()):
                    xd, yd = line.get_xdata(), line.get_ydata()
                    if len(xd) > 0:
                        fig_adj.add_trace(
                            go.Scatter(
                                x=xd,
                                y=yd,
                                mode="lines",
                                name=str(line.get_label()),
                                line=dict(color=GROUP_COLORS[i % len(GROUP_COLORS)], width=2.5),
                            )
                        )
                plt.close(fig_mpl)
                fig_adj.update_layout(
                    title=f"Effets marginaux : {adj_var}",
                    xaxis_title="Temps",
                    yaxis_title="S(t) estimé",
                    template="plotly_white",
                    plot_bgcolor=PALETTE["surface"],
                    paper_bgcolor=PALETTE["background"],
                    yaxis_range=[0, 1.05],
                    font=dict(family="'DM Sans',sans-serif", color=PALETTE["text"]),
                )
                st.plotly_chart(fig_adj, use_container_width=True)
        except Exception as e:
            st.warning(f"Extraction indisponible : {e}")

    st.markdown("---")
    section_block("Détection automatique de non-linéarité (Martingale)")
    try:
        nl_tbl = get_nonlinearity_table(cph)
        if nl_tbl is not None and not nl_tbl.empty:
            st.dataframe(nl_tbl, use_container_width=True, hide_index=True)
            flagged = nl_tbl[nl_tbl["Signal non-lineaire"] == True]
            if len(flagged) > 0:
                interp_card(
                    f"Variables avec signal de non-linéarité: <strong>{', '.join(flagged['Variable'].astype(str).tolist())}</strong>. "
                    "Appliquer log/spline/discrétisation recommandé."
                )
        else:
            st.info("Aucun signal marqué de non-linéarité détecté avec l'heuristique Martingale.")
    except Exception as e:
        st.warning(f"Non-linéarité: {e}")

    st.markdown("---")
    section_block("Analyse des erreurs d'estimation")
    tab_mart, tab_dev = st.tabs(["Résidus de Martingale", "Résidus de Déviance"])
    with tab_mart:
        try:
            mart_res = get_martingale_residuals(cph)
            if mart_res is not None:
                for nc in get_numeric_cols(df_cox, exclude=[time_col, event_col]):
                    if nc in df_cox.columns:
                        fig_mart = px.scatter(
                            x=df_cox[nc].values[: len(mart_res)],
                            y=mart_res.values,
                            labels={"x": nc, "y": "Résidu"},
                            title=f"Log-linéarité vis-à-vis de {nc}",
                            template="plotly_white",
                            opacity=0.5,
                        )
                        fig_mart.update_layout(plot_bgcolor=PALETTE["surface"], paper_bgcolor=PALETTE["background"])
                        fig_mart.add_hline(y=0, line_dash="dash", line_color=PALETTE["danger"])
                        st.plotly_chart(fig_mart, use_container_width=True)
                        break
        except Exception as e:
            st.warning(f"Martingales : {e}")
    with tab_dev:
        try:
            dev_res = get_deviance_residuals(cph)
            if dev_res is not None:
                fig_dev = px.scatter(
                    x=list(range(len(dev_res))),
                    y=dev_res.values,
                    labels={"x": "Index séquentiel", "y": "Résidu de déviance"},
                    title="Détection des valeurs aberrantes",
                    template="plotly_white",
                    opacity=0.5,
                )
                fig_dev.update_layout(plot_bgcolor=PALETTE["surface"], paper_bgcolor=PALETTE["background"])
                fig_dev.add_hline(y=0, line_dash="dash", line_color=PALETTE["neutral"])
                for y_val in [2, -2]:
                    fig_dev.add_hline(
                        y=y_val,
                        line_dash="dot",
                        line_color=PALETTE["accent"],
                        annotation_text="Seuil ±2" if y_val == 2 else "",
                        annotation_font=dict(color=PALETTE["accent"]),
                    )
                st.plotly_chart(fig_dev, use_container_width=True)
                outliers = dev_res.abs().nlargest(10)
                st.markdown("**Observations à déviance maximale :**")
                st.dataframe(
                    pd.DataFrame({"Index": outliers.index, "Déviance absolue": outliers.values.round(4)}),
                    use_container_width=True,
                    hide_index=True,
                )
        except Exception as e:
            st.warning(f"Déviances : {e}")



    st.markdown("---")
    st.subheader("Interprétation du diagnostic d'erreurs")
    error_interps = get_error_analysis_interpretation(mart_res, dev_res)
    for note in error_interps:
        st.warning(note) if "Détection d'anomalies" in note else st.success(note)