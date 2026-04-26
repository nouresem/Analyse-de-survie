import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from modules.kaplan_meier import stratified_km
from modules.log_rank_tests import multivariate_test, run_all_weighted_tests
from utils.plots import GROUP_COLORS, PALETTE
from utils.stats_helpers import bonferroni_pairwise_logrank


def render_tests(
    df,
    time_col,
    event_col,
    strat_vars,
    interp_card,
    section_block,
    has_logrank_interp,
    get_logrank_interpretation_fn=None,
):
    st.header("Statistique inférentielle d'équivalence des survies")
    test_group_var = st.selectbox("Axe comparatif", strat_vars, key="test_group")
    if not test_group_var:
        return

    n_groups = df[test_group_var].nunique()
    try:
        test_res = multivariate_test(df, time_col, event_col, test_group_var)
        c1, c2 = st.columns(2)
        c1.metric("Statistique χ²", f"{test_res['test_statistic']}")
        c2.metric("Probabilité critique (p-value)", f"{test_res['p_value']}")
        if test_res["significance"]:
            st.success(test_res["interpretation"])
        else:
            interp_card(test_res["interpretation"])
        if has_logrank_interp and get_logrank_interpretation_fn is not None:
            try:
                interp_card(get_logrank_interpretation_fn(test_res))
            except Exception:
                pass
    except Exception as e:
        st.error(f"Défaut de calcul : {e}")

    if n_groups >= 3:
        st.markdown("**Comparaisons paires à paires (correction de Bonferroni)**")
        try:
            st.dataframe(bonferroni_pairwise_logrank(df, time_col, event_col, test_group_var), use_container_width=True, hide_index=True)
        except Exception as e:
            st.warning(f"Défaut des contrastes : {e}")

    st.markdown("---")
    section_block("Sensibilité par schémas de pondération")
    if n_groups == 2:
        try:
            with st.spinner("Exécution des tests pondérés…"):
                weighted_df = run_all_weighted_tests(df, time_col, event_col, test_group_var)

            def hl_pval(val):
                try:
                    if isinstance(val, float) and val < 0.05:
                        return "background-color:#DCFCE7; color:#166534; font-weight:600"
                    if isinstance(val, float) and val < 0.1:
                        return "background-color:#FEF9C3; color:#854D0E"
                except Exception:
                    pass
                return ""

            st.dataframe(weighted_df.style.applymap(hl_pval, subset=["p-value"]), use_container_width=True, hide_index=True)
            interp_card(
                "Résultats divergents entre tests → l'effet des groupes varie dans le temps (violation PH potentielle). <strong>Breslow</strong> : événements précoces. <strong>Fleming-Harrington (0,1)</strong> : événements tardifs."
            )
        except Exception as e:
            st.warning(f"Échec des tests pondérés : {e}")
    else:
        st.info("Tests pondérés (Fleming-Harrington/Breslow) : exactement 2 bras requis.")

    st.markdown("---")
    section_block("Superposition multi-axiale (Comparaison visuelle)")
    multi_strat = st.multiselect("Stratifications croisées", strat_vars, default=strat_vars[:2], key="multi_strat")
    if len(multi_strat) >= 2:
        try:
            fig_multi = make_subplots(rows=1, cols=len(multi_strat), subplot_titles=multi_strat, shared_yaxes=True)
            for i, sv in enumerate(multi_strat):
                kmf_list_m, labels_m = stratified_km(df, time_col, event_col, sv)
                for j, (kmf_m, lbl_m) in enumerate(zip(kmf_list_m, labels_m)):
                    fig_multi.add_trace(
                        go.Scatter(
                            x=kmf_m.timeline,
                            y=kmf_m.survival_function_.values.flatten(),
                            mode="lines",
                            name=f"{sv}={lbl_m}",
                            line=dict(color=GROUP_COLORS[j % len(GROUP_COLORS)]),
                            showlegend=(i == 0),
                        ),
                        row=1,
                        col=i + 1,
                    )
            fig_multi.update_layout(
                title="Planche comparative : Survie de l'Échantillon",
                template="plotly_white",
                plot_bgcolor=PALETTE["surface"],
                paper_bgcolor=PALETTE["background"],
                height=450,
                font=dict(family="'DM Sans',sans-serif", color=PALETTE["text"]),
            )
            fig_multi.update_yaxes(range=[0, 1.05])
            st.plotly_chart(fig_multi, use_container_width=True)
        except Exception as e:
            st.error(f"Échec rendu multi-axial : {e}")
