"""
modules/log_rank_tests.py
-------------------------
Tests de comparaison des fonctions de survie.
"""

import pandas as pd
import numpy as np
from lifelines.statistics import (
    logrank_test,
    multivariate_logrank_test,
)
from lifelines import KaplanMeierFitter
from typing import Optional


WEIGHT_DESCRIPTIONS = {
    "Log-rank (Mantel-Haenszel)": "Poids uniformes : sensible aux différences globales.",
    "Wilcoxon-Breslow":           "Poids par taille du groupe : favorise les différences en début de suivi.",
    "Tarone-Ware":                "Poids √n : compromis entre log-rank et Wilcoxon.",
    "Fleming-Harrington (ρ=1,γ=0)": "Favorise les différences en début de suivi (poids S(t)).",
    "Fleming-Harrington (ρ=0,γ=1)": "Favorise les différences en fin de suivi (poids 1-S(t)).",
}


def _append_weighted_result(rows: list, test_name: str, runner, fallback_desc: str) -> None:
    """Exécute un test pondéré et ajoute une ligne de résultat standardisée."""
    try:
        res = runner()
        rows.append(
            {
                "Test": test_name,
                "χ²": round(res.test_statistic, 4),
                "p-value": round(res.p_value, 4),
                "Description": fallback_desc,
            }
        )
    except Exception:
        rows.append({"Test": test_name, "χ²": "—", "p-value": "—", "Description": fallback_desc})


def run_all_weighted_tests(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    group_col: str,
) -> pd.DataFrame:
    """
    Effectue plusieurs tests log-rank pondérés pour deux groupes.

    Args:
        df: DataFrame source.
        time_col: Colonne de temps.
        event_col: Colonne d'événement.
        group_col: Variable de groupement (2 groupes).

    Returns:
        pd.DataFrame: Tableau comparatif des p-values.
    """
    groups = sorted(df[group_col].dropna().unique())
    if len(groups) != 2:
        raise ValueError("Cette fonction requiert exactement 2 groupes.")
    g1, g2 = groups
    t1 = df[df[group_col] == g1][time_col]
    t2 = df[df[group_col] == g2][time_col]
    e1 = df[df[group_col] == g1][event_col]
    e2 = df[df[group_col] == g2][event_col]

    rows = []

    # Log-rank standard
    try:
        res = logrank_test(t1, t2, e1, e2, weightings=None)
        rows.append({"Test": "Log-rank (Mantel-Haenszel)", "χ²": round(res.test_statistic, 4),
                     "p-value": round(res.p_value, 4), "Description": WEIGHT_DESCRIPTIONS["Log-rank (Mantel-Haenszel)"]})
    except Exception as e:
        rows.append({"Test": "Log-rank", "χ²": "—", "p-value": "Erreur", "Description": str(e)})

    _append_weighted_result(
        rows,
        "Wilcoxon-Breslow",
        lambda: logrank_test(t1, t2, e1, e2, weightings="wilcoxon"),
        WEIGHT_DESCRIPTIONS["Wilcoxon-Breslow"],
    )
    _append_weighted_result(
        rows,
        "Tarone-Ware",
        lambda: logrank_test(t1, t2, e1, e2, weightings="tarone-ware"),
        WEIGHT_DESCRIPTIONS["Tarone-Ware"],
    )
    _append_weighted_result(
        rows,
        "Fleming-Harrington (ρ=1,γ=0)",
        lambda: logrank_test(t1, t2, e1, e2, weightings="fleming-harrington", p=1, q=0),
        WEIGHT_DESCRIPTIONS["Fleming-Harrington (ρ=1,γ=0)"],
    )
    _append_weighted_result(
        rows,
        "Fleming-Harrington (ρ=0,γ=1)",
        lambda: logrank_test(t1, t2, e1, e2, weightings="fleming-harrington", p=0, q=1),
        WEIGHT_DESCRIPTIONS["Fleming-Harrington (ρ=0,γ=1)"],
    )

    return pd.DataFrame(rows)


def multivariate_test(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    group_col: str,
) -> dict:
    """
    Test log-rank multivarié pour ≥ 2 groupes.

    Args:
        df: DataFrame source.
        time_col: Colonne de temps.
        event_col: Colonne d'événement.
        group_col: Variable de groupement.

    Returns:
        dict: Résultats du test (statistique, ddl, p-value).
    """
    results = multivariate_logrank_test(df[time_col], df[group_col], df[event_col])
    return {
        "test_statistic": round(float(results.test_statistic), 4),
        "p_value": round(float(results.p_value), 4),
        "significance": results.p_value < 0.05,
        "interpretation": (
            f"H0 rejetée (p = {results.p_value:.4f} < 0.05) : "
            "il existe une différence significative de survie entre les groupes."
            if results.p_value < 0.05
            else f"H0 non rejetée (p = {results.p_value:.4f} ≥ 0.05) : "
            "aucune différence significative de survie entre les groupes."
        ),
    }


def get_logrank_interpretation(test_results: dict) -> str:

    p = test_results.get("p_value")
    stat = test_results.get("test_statistic")

    if p is None:
        return "Données insuffisantes pour conclure sur l'équivalence des distributions."

    if p < 0.05:
        return (f"Le test rejette l'hypothèse nulle (p = {p:.4f}, chi2 = {stat:.2f}). "
                "Il existe une **différence statistiquement significative** entre les fonctions "
                "de survie des groupes comparés. Les trajectoires d'occurrence des événements "
                "ne sont pas équivalentes.")
    else:
        return (f"L'hypothèse nulle ne peut être rejetée (p = {p:.4f}, chi2 = {stat:.2f}). "
                "Il n'existe pas de preuve statistique d'une différence entre les groupes. "
                "Les fonctions de survie sont considérées comme statistiquement équivalentes.")