import streamlit as st

from modules.data_loader import add_derived_columns, detect_and_remove_duplicates, get_variable_types


def render_visualisation(df, time_col, event_col, interp_card):
    st.header("Visualisation des données")
    st.subheader("Aperçu du jeu de données")
    n_rows = st.slider("Lignes affichées", 5, min(100, len(df)), 10)
    st.dataframe(df.head(n_rows).style.highlight_null(color="#3B0F0F"), use_container_width=True)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇  Télécharger les données filtrées (CSV)", csv_bytes, "donnees_filtrees.csv", "text/csv")

    st.markdown("---")
    st.subheader("Structure globale")
    n_total = len(df)
    n_events = int(df[event_col].sum())
    n_cens = n_total - n_events
    t_med = df[time_col].median()
    t_min, t_max = df[time_col].min(), df[time_col].max()
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Effectif total (N)", n_total)
    c2.metric("Événements observés", f"{n_events}", f"{100 * n_events / n_total:.1f}%")
    c3.metric("Observations censurées", f"{n_cens}", f"{100 * n_cens / n_total:.1f}%")
    c4.metric("Suivi médian", f"{t_med:.1f}")
    c5.metric("Durée minimale", f"{t_min:.1f}")
    c6.metric("Durée maximale", f"{t_max:.1f}")
    cr = 100 * n_cens / n_total
    if cr > 50:
        interp_card(
            f"<strong>Taux de censure élevé ({cr:.1f}%)</strong> : plus de la moitié des sujets n'ont pas atteint l'événement. KM et Nelson-Aalen restent valides mais perdent en précision en queue de distribution."
        )
    elif cr > 20:
        interp_card(
            f"Taux de censure modéré ({cr:.1f}%) : IC 95% croissants en fin de suivi. Vérifiez l'hypothèse de censure non-informative."
        )
    else:
        interp_card(
            f"Faible taux de censure ({cr:.1f}%) : bonne complétude du suivi. Estimateurs fiables sur l'ensemble de la fenêtre temporelle."
        )

    st.markdown("---")
    st.subheader("Contrôle de l'unicité")
    df_check, n_dup = detect_and_remove_duplicates(df, event_col)
    if n_dup > 0:
        st.warning(
            f"{n_dup} observation(s) dupliquée(s) parmi les patients censurés (Event=0). La validité exige des observations indépendantes."
        )
        if st.button("Supprimer les doublons (Event=0)"):
            st.session_state["df"] = add_derived_columns(df_check)
            st.session_state["df_filtered"] = add_derived_columns(df_check)
            st.rerun()
    else:
        st.success("Aucun doublon détecté parmi les patients censurés.")

    st.markdown("---")
    st.subheader("Nomenclature des variables")
    with st.spinner("Analyse des types en cours…"):
        types_df = get_variable_types(df)
    st.dataframe(types_df, use_container_width=True, hide_index=True)
    with st.expander("Typologie"):
        st.markdown(
            """
- **Numérique continue** : Analyse paramétrique ou non-paramétrique classique.
- **Binaire / Ordinale** : Modélisation logistique ou stratification de survie.
- **Catégorielle nominale** : Encodage dummy requis avant intégration dans Cox.
        """
        )
