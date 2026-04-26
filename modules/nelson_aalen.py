"""
modules/nelson_aalen.py
-----------------------
Estimation du risque cumulé par la méthode de Nelson-Aalen.
"""

import pandas as pd
import numpy as np
import streamlit as st
from lifelines import NelsonAalenFitter
from typing import List, Tuple, Optional


NELSON_AALEN_EXPLANATION = """
### Estimation de Nelson-Aalen vs Kaplan-Meier

**Fonction de risque cumulé H(t)** (Nelson-Aalen) :

$$H(t) = \\sum_{t_i \\leq t} \\frac{d_i}{n_i}$$

où $d_i$ = nombre d'événements au temps $t_i$ et $n_i$ = nombre à risque.

**Relation avec S(t) :** $S(t) \\approx e^{-H(t)}$ (approximation de Breslow).

**Quand préférer Nelson-Aalen ?**
- Quand on s'intéresse directement au *taux de risque instantané* plutôt qu'à la probabilité de survie.
- En présence de peu d'événements (l'estimateur de Nelson-Aalen a une moindre variance).
- Pour comparer visuellement la forme du risque cumulé entre groupes.
- Pour vérifier graphiquement l'hypothèse des risques proportionnels du modèle de Cox 
  (les courbes $\\log(H(t))$ doivent être parallèles).

**Interprétation :** Une pente croissante indique un risque qui augmente avec le temps.
Une pente constante indique un risque constant (loi exponentielle).
"""


@st.cache_data(show_spinner=False)
def fit_nelson_aalen(
    durations: pd.Series,
    events: pd.Series,
    label: str = "Global",
) -> NelsonAalenFitter:
    """
    Ajuste un estimateur de Nelson-Aalen.

    Args:
        durations: Temps jusqu'à l'événement ou censure.
        events: Indicateur d'événement (1=événement, 0=censure).
        label: Étiquette pour l'affichage.

    Returns:
        NelsonAalenFitter: Objet lifelines ajusté.
    """
    naf = NelsonAalenFitter(label=label)
    naf.fit(durations, event_observed=events)
    return naf


def stratified_na(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    strat_col: Optional[str] = None,
) -> Tuple[List[NelsonAalenFitter], List[str]]:
    """
    Ajuste les estimateurs Nelson-Aalen pour chaque groupe.

    Args:
        df: DataFrame source.
        time_col: Colonne de temps.
        event_col: Colonne d'événement.
        strat_col: Variable de stratification (None = global).

    Returns:
        Tuple: (liste de NelsonAalenFitter, liste de labels).
    """
    if strat_col is None or strat_col == "Global":
        naf = fit_nelson_aalen(df[time_col], df[event_col], label="Global")
        return [naf], ["Global"]
    strat_values = df[strat_col].astype(str)
    groups = sorted(df[strat_col].dropna().unique().astype(str))
    naf_list, labels = [], []
    for g in groups:
        mask = strat_values == g
        sub = df[mask]
        if len(sub) < 5:
            continue
        naf = fit_nelson_aalen(sub[time_col], sub[event_col], label=str(g))
        naf_list.append(naf)
        labels.append(str(g))
    return naf_list, labels


def compare_km_na(kmf, naf) -> pd.DataFrame:
    """
    Compare S(t) KM avec S(t) approximé depuis Nelson-Aalen.

    Args:
        kmf: KaplanMeierFitter ajusté.
        naf: NelsonAalenFitter ajusté.

    Returns:
        pd.DataFrame: Tableau comparatif.
    """
    t_km = kmf.timeline
    s_km = kmf.survival_function_.values.flatten()
    h_na = naf.predict(t_km)
    s_na = np.exp(-h_na)
    return pd.DataFrame({
        "Temps": t_km,
        "S(t) Kaplan-Meier": s_km.round(4),
        "S(t) Nelson-Aalen [exp(-H)]": s_na.round(4),
        "H(t) Nelson-Aalen": h_na.round(4),
    })


def get_na_interpretation(naf_list: List[NelsonAalenFitter], labels: List[str]) -> List[str]:

    interpretations = []

    # On compare les groupes entre eux pour identifier le plus à risque
    risks = []
    for naf, label in zip(naf_list, labels):
        final_h = naf.cumulative_hazard_.iloc[-1, 0]
        risks.append((label, final_h, naf))

    # Tri par risque décroissant
    risks.sort(key=lambda x: x[1], reverse=True)

    for label, val, naf in risks:
        # Analyse de la pente (vitesse du risque)
        # On regarde la différence entre la fin et le milieu du suivi
        h_series = naf.cumulative_hazard_.iloc[:, 0]
        mid_idx = len(h_series) // 2
        t_mid = float(h_series.index[mid_idx])
        t_end = float(h_series.index[-1])
        dt_end = t_end - t_mid

        # Sécurisation numérique pour les suivis très courts (division par zéro).
        slope_start = float(h_series.iloc[mid_idx] / t_mid) if t_mid > 0 else 0.0
        slope_end = float((val - h_series.iloc[mid_idx]) / dt_end) if dt_end > 0 else slope_start

        acceleration = ""
        if slope_end > slope_start * 1.2:
            acceleration = "On observe une **accélération tardive** du risque, suggérant une dégradation de l'état du système ou de la cohorte en fin de suivi."
        elif slope_end < slope_start * 0.8:
            acceleration = "Le risque tend à **se stabiliser** avec le temps (pente faiblissante), ce qui peut indiquer une phase critique initiale suivie d'une période de rémission ou de stabilité."
        else:
            acceleration = "Le risque est **linéaire et constant**, ce qui suggère un processus de défaillance stable (taux de hasard constant)."

        interpretations.append(
            f"**Groupe {label}** : Risque cumulé total de **{val:.4f}**. {acceleration}"
        )

    return interpretations