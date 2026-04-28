import plotly.graph_objects as go
import streamlit as st

from modules.descriptive import get_numeric_cols
from modules.preprocessing import apply_imputation, missing_heatmap_data, missing_summary


def render_missing_data(df, time_col, event_col, missing_note, palette, interp_card):
    st.header("Traitement des valeurs manquantes")
    miss_df = missing_summary(df)
    miss_present = miss_df[miss_df["Nb manquants"] > 0]
    if len(miss_present) == 0:
        st.success("Jeu de données complet : aucune valeur manquante détectée.")
    else:
        st.warning(
            f"Présence de données manquantes : {miss_present['Nb manquants'].sum()} occurrence(s) sur {len(miss_present)} variable(s)."
        )
        interp_card(
            "La présence de données manquantes peut biaiser les estimateurs si la censure est <strong>informative (MNAR)</strong>. Privilégiez une imputation multiple pour les variables avec &gt;5 % d'absences."
        )

    st.subheader("Bilan des absences")

    def style_miss(v):
        if isinstance(v, (int, float)) and v > 10:
            return "background-color:#FEE2E2; color:#991B1B; font-weight:600"
        return ""

    styler = miss_df.style
    if hasattr(styler, "map"):
        styler = styler.map(style_miss, subset=["% Manquants"])
    else:
        styler = styler.applymap(style_miss, subset=["% Manquants"])
    st.dataframe(styler, use_container_width=True, hide_index=True)

    st.subheader("Matrice d'absence (Missing Pattern)")
    miss_matrix = missing_heatmap_data(df)
    if miss_matrix.values.sum() > 0:
        fig_miss = go.Figure(
            data=go.Heatmap(
                z=miss_matrix.T.values,
                x=list(range(len(miss_matrix))),
                y=miss_matrix.columns.tolist(),
                colorscale=[[0, "#F8FAFC"], [1, palette["primary"]]],
                showscale=False,
                hovertemplate="Index : %{x}<br>Variable : %{y}<br>Absent : %{z}<extra></extra>",
            )
        )
        fig_miss.update_layout(
            template="plotly_white",
            plot_bgcolor=palette["surface"],
            paper_bgcolor=palette["background"],
            height=max(300, 38 * len(df.columns)),
            xaxis_title="Observations",
            margin=dict(l=140, r=20, t=30, b=40),
        )
        st.plotly_chart(fig_miss, use_container_width=True)
    else:
        st.info("Structure complète : aucune matrice à afficher.")

    st.markdown("---")
    st.subheader("Paramétrage de l'imputation")
    strategies = {}
    num_cols_imp = get_numeric_cols(df)
    with st.form("imputation_form"):
        for col in df.columns:
            if col in (time_col, event_col):
                st.markdown(f"**{col}** : Traitement appliqué selon la regle de la variable d'issue")
                strategies[col] = "Supprimer les lignes"
                continue
            n_miss = df[col].isna().sum()
            if n_miss == 0:
                strategies[col] = "Conserver tel quel"
                continue
            label = f"**{col}** ({n_miss} absentes, {100*n_miss/len(df):.1f}%)"
            opts = (
                [
                    "Conserver tel quel",
                    "Supprimer les lignes",
                    "Remplacer par la moyenne",
                    "Remplacer par la médiane",
                    "KNN",
                    "Imputation par interpolation linéaire",
                ]
                if col in num_cols_imp
                else [
                    "Conserver tel quel",
                    "Supprimer les lignes",
                    "Remplacer par le mode",
                    "Créer une catégorie 'Inconnu'",
                ]
            )
            strategies[col] = st.selectbox(label, opts, key=f"strat_{col}")
        submitted = st.form_submit_button("Exécuter l'imputation", use_container_width=True)

    if submitted:
        with st.spinner("Application des règles d'imputation…"):
            df_imputed, actions = apply_imputation(df, strategies, time_col, event_col)
        st.session_state.update({"df_clean": df_imputed, "df": df_imputed.copy(), "df_filtered": df_imputed.copy()})
        st.success("Modifications appliquées.")
        for a in actions:
            st.write(a)
        cb, ca = st.columns(2)
        cb.metric("Effectif initial", len(df))
        ca.metric("Effectif post-traitement", len(df_imputed))
        st.download_button(
            "⬇  Télécharger le jeu traité", df_imputed.to_csv(index=False).encode(), "donnees_imputees.csv", "text/csv"
        )

    with st.expander("Cadre théorique : Mécanismes MCAR, MAR, MNAR"):
        st.markdown(missing_note)
