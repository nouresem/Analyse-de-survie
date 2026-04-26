"""
modules/kaplan_meier.py
-----------------------
Estimation de Kaplan-Meier, survie conditionnelle, et analyses associées.
"""

import pandas as pd
import numpy as np
import streamlit as st
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from typing import Optional, List, Tuple


@st.cache_data(show_spinner=False)
def fit_kaplan_meier(
    durations: pd.Series,
    events: pd.Series,
    label: str = "Global",
    alpha: float = 0.05,
) -> KaplanMeierFitter:
    """
    Ajuste un modèle de Kaplan-Meier sur les données de survie.

    Args:
        durations: Temps jusqu'à l'événement ou censure.
        events: Indicateur d'événement (1=événement, 0=censure).
        label: Étiquette pour l'affichage.
        alpha: Niveau de significativité pour l'IC (par défaut 0.05 → IC 95%).

    Returns:
        KaplanMeierFitter: Objet lifelines ajusté.

    Raises:
        ValueError: Si durations contient des valeurs négatives.
    """
    if (durations < 0).any():
        raise ValueError("La variable de temps contient des valeurs négatives.")
    kmf = KaplanMeierFitter(alpha=alpha, label=label)
    kmf.fit(durations, event_observed=events)
    return kmf


def get_km_table(kmf: KaplanMeierFitter) -> pd.DataFrame:
    """
    Retourne le tableau de survie complet (S(t), IC, n à risque, événements, censures).

    Args:
        kmf: Objet KaplanMeierFitter ajusté.

    Returns:
        pd.DataFrame: Tableau de survie exportable.
    """
    st_df = kmf.survival_function_.copy()
    st_df.columns = ["S(t)"]
    ci = kmf.confidence_interval_.copy()
    ci.columns = ["IC inf 95%", "IC sup 95%"]
    et = kmf.event_table.copy()
    table = st_df.join(ci).join(et[["at_risk", "observed", "censored"]])
    table.columns = ["S(t)", "IC inf 95%", "IC sup 95%", "N à risque", "Événements", "Censures"]
    return table.round(4)


def get_median_survival(kmf: KaplanMeierFitter) -> dict:
    """
    Retourne la médiane de survie et son IC 95%.

    Args:
        kmf: Objet KaplanMeierFitter ajusté.

    Returns:
        dict: {median, lower_95, upper_95}.
    """
    median = kmf.median_survival_time_
    try:
        ci = kmf.confidence_interval_cumulative_density_
        # Utiliser la méthode lifelines standard
        ci_median = kmf.confidence_interval_median_survival_time_
        lower = float(ci_median.iloc[0, 0])
        upper = float(ci_median.iloc[0, 1])
    except Exception:
        lower, upper = np.nan, np.nan
    return {"median": float(median), "lower_95": lower, "upper_95": upper}


def stratified_km(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    strat_col: str,
) -> Tuple[List[KaplanMeierFitter], List[str]]:
    """
    Ajuste les courbes KM pour chaque groupe d'une variable de stratification.

    Args:
        df: DataFrame source.
        time_col: Colonne de temps.
        event_col: Colonne d'événement.
        strat_col: Variable de stratification.

    Returns:
        Tuple: (liste de KaplanMeierFitter, liste de labels).

    Raises:
        ValueError: Si un groupe a moins de 5 observations.
    """
    strat_values = df[strat_col].astype(str)
    groups = sorted(df[strat_col].dropna().unique().astype(str))
    kmf_list = []
    labels = []
    for g in groups:
        mask = strat_values == g
        sub = df[mask]
        if len(sub) < 5:
            raise ValueError(f"Le groupe '{g}' a moins de 5 observations ({len(sub)}).")
        kmf = fit_kaplan_meier(sub[time_col], sub[event_col], label=str(g))
        kmf_list.append(kmf)
        labels.append(str(g))
    return kmf_list, labels


def risk_table_df(kmf_list: List[KaplanMeierFitter], labels: List[str], timepoints: Optional[List[float]] = None) -> pd.DataFrame:
    """
    Génère le tableau du nombre à risque à chaque time-point.

    Args:
        kmf_list: Liste de KaplanMeierFitter ajustés.
        labels: Labels des groupes.
        timepoints: Liste des temps (si None, utilise les quartiles).

    Returns:
        pd.DataFrame: Tableau nombre à risque × groupes.
    """
    if timepoints is None:
        all_times = np.concatenate([kmf.timeline for kmf in kmf_list])
        timepoints = np.quantile(all_times, np.linspace(0, 1, 10)).tolist()
    rows = {}
    for kmf, label in zip(kmf_list, labels):
        at_risk = []
        event_times = kmf.event_table.index.to_numpy()
        for t in timepoints:
            n = int((event_times <= t).sum())
            at_risk.append(n)
        rows[label] = at_risk
    df_risk = pd.DataFrame(rows, index=[round(t, 1) for t in timepoints])
    df_risk.index.name = "Temps"
    return df_risk


def get_km_interpretation(kmf_list: List[KaplanMeierFitter], labels: List[str]) -> List[str]:

    interpretations = []

    for kmf, label in zip(kmf_list, labels):
        m_data = get_median_survival(kmf)
        m = m_data["median"]
        final_surv = kmf.survival_function_.iloc[-1, 0]

        timeline = kmf.timeline
        mid_time = timeline[-1] / 2
        surv_at_mid = kmf.predict(mid_time)
        drop_early = 1 - surv_at_mid
        drop_late = surv_at_mid - final_surv

        if np.isinf(m) or np.isnan(m):
            median_txt = "La médiane de survie n'est pas atteinte sur la période d'observation."
        else:
            median_txt = f"La survie médiane est atteinte au temps t = **{m:.2f}**."

        if drop_early > drop_late * 1.5:
            kinetics_txt = "La décroissance est principalement **précoce**, avec une concentration des événements en début de suivi."
        elif drop_late > drop_early * 1.5:
            kinetics_txt = "La décroissance est principalement **tardive**, le taux d'événements augmentant significativement après la moitié du suivi."
        else:
            kinetics_txt = "La distribution des événements est **homogène** sur l'ensemble de la période observée."

        interpretations.append(
            f"**Groupe {label}** : {median_txt} "
            f"La probabilité de survie finale estimée est de **{final_surv * 100:.1f}%**. "
            f"{kinetics_txt}"
        )

    return interpretations