import pandas as pd
import streamlit as st

from modules.descriptive import categorical_summary, get_cat_cols, get_numeric_cols
from modules.kaplan_meier import fit_kaplan_meier
from utils.plots import plot_km_curve
from utils.stats_helpers import chi2_test, cramers_v_matrix, descriptive_stats_numeric


def render_descriptive(df, time_col, event_col, plot_correlation_heatmap, palette, interp_card, has_contingency_interp, get_contingency_interpretation_fn):
    st.header("Statistiques descriptives univariées et bivariées")
    num_cols = get_numeric_cols(df, exclude=["PatientID"] if "PatientID" in df.columns else [])
    cat_cols_all = get_cat_cols(df)

    st.subheader("Distribution des variables continues")
    with st.spinner("Calcul des moments et tests de distribution…"):
        desc_num = descriptive_stats_numeric(df, num_cols)

    def highlight_pval(val):
        try:
            if isinstance(val, float) and val < 0.05:
                return "background-color:#DCFCE7; color:#166534; font-weight:600"
        except Exception:
            pass
        return ""

    if not desc_num.empty:
        st.dataframe(desc_num.style.applymap(highlight_pval, subset=["p-value"]), use_container_width=True, hide_index=True)
        interp_card(
            "Variables <strong>surlignées en vert</strong> (p &lt; 0,05) : distribution non-normale. Une asymétrie ou kurtosis élevée peut nécessiter une transformation logarithmique avant inclusion dans Cox."
        )
    else:
        st.info("Aucune variable continue présente.")

    with st.expander("Interprétation des critères de normalité"):
        st.markdown(
            """
- **Shapiro-Wilk** (N ≤ 5000) / **Kolmogorov-Smirnov** (N > 5000) : Rejet de H₀ si p < 0,05.
- **Asymétrie (Skewness)** : Valeur nulle = symétrie parfaite. |Skew| > 1 = forte asymétrie.
- **Aplatissement (Kurtosis)** : Kurtosis > 3 = queue lourde.
        """
        )

    st.markdown("---")
    st.subheader("Fréquences des variables catégorielles")
    if cat_cols_all:
        selected_cat = st.selectbox("Variable d'intérêt", cat_cols_all)
        st.dataframe(categorical_summary(df, selected_cat), use_container_width=True, hide_index=True)
        if len(cat_cols_all) >= 2:
            st.markdown("**Matrice des associations (V de Cramér)**")
            with st.spinner("Estimation de la matrice des liaisons…"):
                try:
                    cramer_mat = cramers_v_matrix(df, cat_cols_all)
                    fig_cramer = plot_correlation_heatmap(cramer_mat, "Associations inter-catégorielles (V de Cramér)")
                    fig_cramer.update_traces(colorscale=[[0, "#E0F2FE"], [0.5, "#F8FAFC"], [1, palette["primary"]]], zmid=None)
                    fig_cramer.update_coloraxes(cmin=0, cmax=1)
                    st.plotly_chart(fig_cramer, use_container_width=True)
                    interp_card(
                        "V de Cramér &gt; 0,3 → association modérée à forte. Risque de multicolinéarité si les deux variables sont incluses simultanément dans Cox."
                    )
                except Exception as e:
                    st.warning(f"Calcul interrompu : {e}")

    st.markdown("---")
    st.subheader("Profil de censure")
    n_cens_s = int((df[event_col] == 0).sum())
    r_cens_s = 100 * n_cens_s / len(df)
    st.metric("Proportion de censure administrative / perdue de vue", f"{r_cens_s:.1f}%", f"N = {n_cens_s}")
    with st.spinner("Modélisation inverse de Kaplan-Meier…"):
        try:
            kmf_inv = fit_kaplan_meier(df[time_col], 1 - df[event_col], label="Survie de la censure")
            fig_inv = plot_km_curve([kmf_inv], ["Distribution de la censure"], title="Fonction de répartition des temps de censure")
            fig_inv.update_layout(yaxis_title="Probabilité d'être encore en suivi (non censuré)")
            st.plotly_chart(fig_inv, use_container_width=True)
            interp_card(
                "Cette courbe modélise la <strong>distribution des temps de censure</strong> (KM inversé). Une chute rapide indique un suivi court pour beaucoup de sujets. Si corrélée à S(t), la censure pourrait être <em>informative</em>."
            )
        except Exception as e:
            st.warning(f"Échec : {e}")

    st.markdown("---")
    st.subheader("Analyse de contingence bivariée")
    if len(cat_cols_all) >= 2:
        c1, c2 = st.columns(2)
        with c1:
            var_row = st.selectbox("Variable en ligne", cat_cols_all, key="cross_row")
        with c2:
            var_col_sel = st.selectbox("Variable en colonne", [c for c in cat_cols_all if c != var_row], key="cross_col")
        if var_row and var_col_sel:
            st.dataframe(pd.crosstab(df[var_row], df[var_col_sel], margins=True), use_container_width=True)
            try:
                chi2_v, pval, dof = chi2_test(df, var_row, var_col_sel)
                sig = "Rejet de H₀ (liaison significative)" if pval < 0.05 else "Maintien de H₀ (indépendance)"
                st.info(f"**Khi-deux de Pearson** : χ² = {chi2_v:.3f}, ddl = {dof}, p = {pval:.4f} - {sig}")
                if has_contingency_interp:
                    interp_card(get_contingency_interpretation_fn(df, var_row, var_col_sel))
            except Exception as e:
                st.warning(f"Test inopérant : {e}")
    else:
        st.info("Nombre de variables catégorielles insuffisant pour un tableau de contingence.")
