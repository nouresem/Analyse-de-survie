import streamlit as st

from modules.descriptive import bivariate_boxplot, event_rate_by_group, get_cat_cols, get_numeric_cols, pairplot_fig, plot_stacked_bar
from utils.plots import plot_bar, plot_boxplot, plot_correlation_heatmap, plot_histogram_kde


def render_graphs(df, time_col, event_col, interp_card):
    st.header("Analyses exploratoires graphiques")
    num_cols = get_numeric_cols(df, exclude=["PatientID"] if "PatientID" in df.columns else [])
    cat_cols_all = get_cat_cols(df)

    st.subheader("Analyses densitométriques")
    c1, c2 = st.columns(2)
    with c1:
        var_hist = st.selectbox("Variable continue", num_cols, key="hist_var")
    with c2:
        group_hist = st.selectbox("Facteur de stratification", ["Aucun"] + cat_cols_all, key="hist_group")
    if var_hist:
        gs = df[group_hist] if group_hist != "Aucun" and group_hist in df.columns else None
        try:
            st.plotly_chart(plot_histogram_kde(df[var_hist], title=f"Densité : {var_hist}", group_col=gs), use_container_width=True)
        except Exception as e:
            st.warning(f"Génération interrompue : {e}")
        if group_hist != "Aucun" and group_hist in df.columns:
            fig_box = plot_boxplot(df, group_hist, var_hist, title=f"Dispersion de {var_hist} selon {group_hist}")
            st.plotly_chart(fig_box, use_container_width=True)
            interp_card(
                f"Distribution de <strong>{var_hist}</strong> selon <strong>{group_hist}</strong>. Chevauchement important des boîtes → faible discrimination entre groupes."
            )

    st.markdown("---")
    st.subheader("Répartitions factorielles")
    if cat_cols_all:
        var_bar = st.selectbox("Variable ordinale ou nominale", cat_cols_all, key="bar_var")
        st.plotly_chart(plot_bar(df[var_bar].value_counts(), title=f"Effectifs : {var_bar}"), use_container_width=True)
        if len(cat_cols_all) >= 2:
            group_bar = st.selectbox("Axe de regroupement (barres empilées)", [c for c in cat_cols_all if c != var_bar], key="bar_group")
            if group_bar:
                try:
                    st.plotly_chart(plot_stacked_bar(df, var_bar, group_bar), use_container_width=True)
                except Exception as e:
                    st.warning(f"Rendu impossible : {e}")

    st.markdown("---")
    st.subheader("Matrice des coefficients de Pearson")
    if len(num_cols) >= 2:
        try:
            corr = df[num_cols].corr()
            st.plotly_chart(plot_correlation_heatmap(corr), use_container_width=True)
            hc = [(r, c, corr.loc[r, c]) for r in corr.index for c in corr.columns if r < c and abs(corr.loc[r, c]) > 0.7]
            if hc:
                pairs = ", ".join([f"<em>{r} × {c}</em> (r={v:.2f})" for r, c, v in hc[:3]])
                interp_card(f"Corrélations fortes (|r| &gt; 0,7) : {pairs}. Risque de multicolinéarité, incluez une seule variable de chaque paire dans Cox.")
            else:
                interp_card("Aucune corrélation forte (|r| &gt; 0,7). Risque de multicolinéarité faible.")
        except Exception as e:
            st.warning(f"Erreur : {e}")

    st.markdown("---")
    st.subheader("Nuages de points croisés (Scatter Matrix)")
    if len(num_cols) >= 2:
        color_pair = st.selectbox("Dimension couleur", ["Aucune"] + cat_cols_all, key="pair_color")
        pair_vars = st.multiselect("Sous-ensemble de variables", num_cols, default=num_cols[:4], key="pair_vars")
        if len(pair_vars) >= 2:
            try:
                with st.spinner("Rendu matriciel…"):
                    fig_pair = pairplot_fig(df, pair_vars, color_col=color_pair if color_pair != "Aucune" else None)
                    st.plotly_chart(fig_pair, use_container_width=True)
            except Exception as e:
                st.warning(f"Rendu bloqué : {e}")

    st.markdown("---")
    st.subheader("Liaison bivariée : Censure/Événement par covariable")
    if cat_cols_all:
        bivar_col = st.selectbox("Variable explicative candidate", cat_cols_all, key="bivar_col")
        c1, c2 = st.columns(2)
        with c1:
            try:
                st.plotly_chart(bivariate_boxplot(df, time_col, bivar_col), use_container_width=True)
            except Exception as e:
                st.warning(f"Rendu bloqué : {e}")
        with c2:
            try:
                st.plotly_chart(event_rate_by_group(df, event_col, bivar_col), use_container_width=True)
            except Exception as e:
                st.warning(f"Rendu bloqué : {e}")
