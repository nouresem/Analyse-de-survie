import numpy as np
import pandas as pd
import streamlit as st

from modules.data_loader import validate_columns
from modules.kaplan_meier import (
    fit_kaplan_meier,
    get_km_table,
    get_median_survival,
    risk_table_df,
    stratified_km,
)
from modules.log_rank_tests import multivariate_test
from modules.nelson_aalen import compare_km_na, stratified_na
from utils.plots import PALETTE, plot_km_curve, plot_nelson_aalen
from utils.stats_helpers import bonferroni_pairwise_logrank, conditional_survival


def render_survival(
    df,
    time_col,
    event_col,
    strat_vars,
    interp_card,
    section_block,
    has_km_interp,
    has_na_interp,
    has_logrank_interp,
    get_km_interpretation_fn=None,
    get_na_interpretation_fn=None,
    get_logrank_interpretation_fn=None,
):
    st.header("Estimateurs non-paramétriques (Kaplan-Meier & Nelson-Aalen)")
    valid, val_msg = validate_columns(df, time_col, event_col)
    if not valid:
        st.error(val_msg)
        st.stop()

    section_block("Fonction de survie globale (Estimateur de Kaplan-Meier)")
    with st.spinner("Calcul de l'estimateur produit-limite…"):
        try:
            kmf_global = fit_kaplan_meier(df[time_col], df[event_col], label="Cohorte entière")
            fig_km_glob = plot_km_curve([kmf_global], ["Cohorte entière"], title="Estimation de S(t) : Non stratifiée")
            med_info = get_median_survival(kmf_global)
            med = med_info["median"]
            if not np.isinf(med):
                fig_km_glob.add_hline(
                    y=0.5,
                    line_dash="dot",
                    line_color=PALETTE["accent"],
                    annotation_text=f"Temps médian = {med:.1f}",
                    annotation_position="bottom right",
                    annotation_font=dict(color=PALETTE["accent"], size=11),
                )
            st.plotly_chart(fig_km_glob, use_container_width=True)
            c1, c2, c3 = st.columns(3)
            c1.metric("Survie médiane", f"{med:.1f}" if not np.isinf(med) else "Non atteinte")
            c2.metric("IC 95% Inférieur", f"{med_info['lower_95']:.1f}" if not np.isnan(med_info["lower_95"]) else "—")
            c3.metric("IC 95% Supérieur", f"{med_info['upper_95']:.1f}" if not np.isnan(med_info["upper_95"]) else "—")
            s_end = kmf_global.survival_function_.values.flatten()[-1]
            if np.isinf(med):
                interp_card(
                    f"<strong>Survie médiane non atteinte</strong> : &gt;50 % de la cohorte n'a pas connu l'événement. Probabilité de survie en fin de période : <strong>{s_end:.1%}</strong>."
                )
            else:
                interp_card(
                    f"<strong>Survie médiane : {med:.1f} mois</strong>. Probabilité de survie en fin de suivi : <strong>{s_end:.1%}</strong>."
                )
            with st.expander("Table d'espérance de vie (Life Table)"):
                km_tbl = get_km_table(kmf_global)
                st.dataframe(km_tbl, use_container_width=True)
                st.download_button("⬇  Exporter S(t) complet", km_tbl.to_csv().encode(), "table_survie.csv", "text/csv")
        except Exception as e:
            st.error(f"Échec KM : {e}")

    st.markdown("---")
    section_block("Comparaison inter-groupes")
    strat_col = st.selectbox("Critère de stratification", strat_vars, key="km_strat")
    if strat_col:
        with st.spinner(f"Stratification sur {strat_col}…"):
            try:
                kmf_list, labels = stratified_km(df, time_col, event_col, strat_col)
                st.plotly_chart(plot_km_curve(kmf_list, labels, title=f"Probabilités de survie selon {strat_col}"), use_container_width=True)
                med_rows = []
                for kmf, lbl in zip(kmf_list, labels):
                    mi = get_median_survival(kmf)
                    med_rows.append(
                        {
                            "Strate": lbl,
                            "Survie Médiane": f"{mi['median']:.1f}" if not np.isinf(mi["median"]) else "Non atteinte",
                            "IC 95% Inf.": f"{mi['lower_95']:.1f}" if not np.isnan(mi["lower_95"]) else "—",
                            "IC 95% Sup.": f"{mi['upper_95']:.1f}" if not np.isnan(mi["upper_95"]) else "—",
                        }
                    )
                st.dataframe(pd.DataFrame(med_rows), use_container_width=True, hide_index=True)
                with st.expander("Sujets exposés au risque (Risk Table)"):
                    try:
                        st.dataframe(risk_table_df(kmf_list, labels), use_container_width=True)
                    except Exception as e:
                        st.warning(str(e))

                st.markdown("**Test du Log-Rank (Mantel-Haenszel)**")
                test_res = multivariate_test(df, time_col, event_col, strat_col)
                ca, cb = st.columns(2)
                ca.metric("Statistique χ²", f"{test_res['test_statistic']}")
                cb.metric("p-value", f"{test_res['p_value']}")
                if test_res["significance"]:
                    st.success(f"Conclusion : {test_res['interpretation']}")
                else:
                    interp_card(test_res["interpretation"])
                if has_logrank_interp and get_logrank_interpretation_fn is not None:
                    try:
                        interp_card(get_logrank_interpretation_fn(test_res))
                    except Exception:
                        pass
                if len(labels) >= 3:
                    with st.expander("Tests de contrastes multiples (correction de Bonferroni)"):
                        try:
                            st.dataframe(
                                bonferroni_pairwise_logrank(df, time_col, event_col, strat_col),
                                use_container_width=True,
                                hide_index=True,
                            )
                        except Exception as e:
                            st.warning(f"Impossibilité : {e}")
                if has_km_interp and get_km_interpretation_fn is not None:
                    st.markdown("---")
                    section_block("Interprétation détaillée")
                    try:
                        for note in get_km_interpretation_fn(kmf_list, labels):
                            interp_card(note)
                    except Exception:
                        pass
            except Exception as e:
                st.error(f"Échec stratifié : {e}")

    st.markdown("---")
    section_block("Probabilité de survie conditionnelle")
    c1, c2 = st.columns(2)
    with c1:
        t0 = st.number_input("Borne initiale (t₀)", 0.0, float(df[time_col].max()), 12.0, 1.0)
    with c2:
        tc = st.number_input("Horizon (t)", 0.0, float(df[time_col].max()), 36.0, 1.0)
    if st.button("Estimer P(T > t | T > t₀)"):
        try:
            cond_p = conditional_survival(fit_kaplan_meier(df[time_col], df[event_col]), t0, tc)
            if cond_p is not None:
                st.metric(f"P(T > {tc:.0f} | T > {t0:.0f})", f"{cond_p:.4f}")
                interp_card(
                    f"Parmi les sujets ayant survécu au-delà de <strong>{t0:.0f}</strong>, la probabilité d'atteindre <strong>{tc:.0f}</strong> est de <strong>{cond_p:.4f}</strong> ({cond_p*100:.1f}%)."
                )
            else:
                st.warning("Évaluation non définie (S(t₀) = 0).")
        except Exception as e:
            st.error(str(e))
    with st.expander("Formalisme mathématique"):
        st.latex(r"P(T > t \mid T > t_0) = \frac{S(t)}{S(t_0)}, \quad \forall\, t > t_0")

    st.markdown("---")
    section_block("Fonction de Risque Cumulé (Nelson-Aalen)")
    strat_na = st.selectbox("Axe de projection", ["Global"] + strat_vars, key="na_strat")
    with st.spinner("Évaluation des risques cumulés H(t)…"):
        try:
            naf_list, na_labels = stratified_na(df, time_col, event_col, strat_col=None if strat_na == "Global" else strat_na)
            st.plotly_chart(plot_nelson_aalen(naf_list, na_labels), use_container_width=True)
            if has_na_interp and get_na_interpretation_fn is not None:
                try:
                    for note in get_na_interpretation_fn(naf_list, na_labels):
                        interp_card(note)
                except Exception:
                    pass
            if strat_na == "Global":
                with st.expander("Déviation relative KM / Nelson-Aalen"):
                    try:
                        comp_df = compare_km_na(fit_kaplan_meier(df[time_col], df[event_col]), naf_list[0])
                        st.dataframe(comp_df.head(20), use_container_width=True, hide_index=True)
                    except Exception as e:
                        st.warning(str(e))
        except Exception as e:
            st.error(f"Inférence interrompue : {e}")
