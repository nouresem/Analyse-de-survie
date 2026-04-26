"""
utils/stats_helpers.py
----------------------
Fonctions statistiques utilitaires pour l'analyse de survie.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2_contingency, shapiro, kstest
from lifelines.statistics import logrank_test, multivariate_logrank_test
from typing import Tuple, Optional


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """
    Calcule le V de Cramér pour mesurer l'association entre deux variables catégorielles.

    Args:
        x: Première variable catégorielle.
        y: Deuxième variable catégorielle.

    Returns:
        float: V de Cramér (0 = aucune association, 1 = association parfaite).
    """
    try:
        ct = pd.crosstab(x, y)
        chi2, _, _, _ = chi2_contingency(ct)
        n = len(x.dropna())
        min_dim = min(ct.shape) - 1
        if min_dim == 0 or n == 0:
            return 0.0
        return float(np.sqrt(chi2 / (n * min_dim)))
    except Exception:
        return np.nan


def cramers_v_matrix(df: pd.DataFrame, cat_cols: list) -> pd.DataFrame:
    """
    Calcule la matrice du V de Cramér pour toutes les paires de variables catégorielles.

    Args:
        df: DataFrame source.
        cat_cols: Liste des colonnes catégorielles.

    Returns:
        pd.DataFrame: Matrice symétrique des V de Cramér.
    """
    n = len(cat_cols)
    mat = np.zeros((n, n))
    for i, c1 in enumerate(cat_cols):
        for j, c2 in enumerate(cat_cols):
            if i == j:
                mat[i, j] = 1.0
            elif i < j:
                v = cramers_v(df[c1].dropna(), df[c2].dropna())
                mat[i, j] = v
                mat[j, i] = v
    return pd.DataFrame(mat, index=cat_cols, columns=cat_cols)


def normality_test(series: pd.Series) -> Tuple[str, float, float]:
    """
    Effectue un test de normalité (Shapiro-Wilk si N ≤ 5000, sinon KS).

    Args:
        series: Série numérique à tester.

    Returns:
        Tuple[str, float, float]: (nom du test, statistique, p-value).
    """
    s = series.dropna()
    n = len(s)
    if n < 3:
        return ("N/A", np.nan, np.nan)
    if n <= 5000:
        stat, pval = shapiro(s)
        return ("Shapiro-Wilk", float(stat), float(pval))
    else:
        stat, pval = kstest(s, "norm", args=(s.mean(), s.std()))
        return ("Kolmogorov-Smirnov", float(stat), float(pval))


def descriptive_stats_numeric(df: pd.DataFrame, num_cols: list) -> pd.DataFrame:
    """
    Calcule les statistiques descriptives complètes pour les variables numériques.

    Args:
        df: DataFrame source.
        num_cols: Liste des colonnes numériques.

    Returns:
        pd.DataFrame: Tableau de statistiques descriptives.
    """
    rows = []
    for col in num_cols:
        s = df[col].dropna()
        n = len(s)
        if n == 0:
            continue
        test_name, test_stat, pval = normality_test(s)
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        rows.append({
            "Variable": col,
            "N": n,
            "Manquants": df[col].isna().sum(),
            "Moyenne": round(s.mean(), 3),
            "Écart-type": round(s.std(), 3),
            "Médiane": round(s.median(), 3),
            "Q1": round(q1, 3),
            "Q3": round(q3, 3),
            "Min": round(s.min(), 3),
            "Max": round(s.max(), 3),
            "Asymétrie": round(s.skew(), 3),
            "Aplatissement": round(s.kurtosis(), 3),
            "Test normalité": test_name,
            "Stat.": round(test_stat, 4) if not np.isnan(test_stat) else "-",
            "p-value": round(pval, 4) if not np.isnan(pval) else "-",
        })
    return pd.DataFrame(rows)


def chi2_test(df: pd.DataFrame, col1: str, col2: str) -> Tuple[float, float, int]:
    """
    Effectue un test du Chi² entre deux variables catégorielles.

    Args:
        df: DataFrame source.
        col1: Première variable catégorielle.
        col2: Deuxième variable catégorielle.

    Returns:
        Tuple[float, float, int]: (statistique chi², p-value, degrés de liberté).
    """
    ct = pd.crosstab(df[col1], df[col2])
    chi2, pval, dof, _ = chi2_contingency(ct)
    return float(chi2), float(pval), int(dof)


def run_logrank_test(df: pd.DataFrame, time_col: str, event_col: str, group_col: str):
    """
    Effectue un test log-rank (Mantel-Haenszel) entre les groupes d'une variable.

    Args:
        df: DataFrame source.
        time_col: Colonne de temps.
        event_col: Colonne d'événement (0/1).
        group_col: Colonne de groupement.

    Returns:
        object: Résultat du test lifelines (avec .p_value, .test_statistic, etc.).
    """
    groups = df[group_col].dropna().unique()
    if len(groups) < 2:
        raise ValueError("Au moins deux groupes sont nécessaires pour le test log-rank.")
    results = multivariate_logrank_test(
        df[time_col], df[group_col], df[event_col]
    )
    return results


def bonferroni_pairwise_logrank(df: pd.DataFrame, time_col: str, event_col: str, group_col: str) -> pd.DataFrame:
    """
    Effectue des comparaisons deux à deux avec correction de Bonferroni.

    Args:
        df: DataFrame source.
        time_col: Colonne de temps.
        event_col: Colonne d'événement.
        group_col: Colonne de groupement.

    Returns:
        pd.DataFrame: Tableau des comparaisons avec p-values corrigées.
    """
    groups = sorted(df[group_col].dropna().unique())
    rows = []
    pairs = [(g1, g2) for i, g1 in enumerate(groups) for g2 in groups[i+1:]]
    n_pairs = len(pairs)
    for g1, g2 in pairs:
        mask = df[group_col].isin([g1, g2])
        sub = df[mask]
        try:
            res = logrank_test(
                sub[sub[group_col] == g1][time_col],
                sub[sub[group_col] == g2][time_col],
                sub[sub[group_col] == g1][event_col],
                sub[sub[group_col] == g2][event_col],
            )
            pval_raw = res.p_value
            pval_corrected = min(pval_raw * n_pairs, 1.0)
            rows.append({
                "Groupe 1": str(g1),
                "Groupe 2": str(g2),
                "χ²": round(res.test_statistic, 4),
                "p-value brute": round(pval_raw, 4),
                "p-value Bonferroni": round(pval_corrected, 4),
                "Significatif": "Ok!" if pval_corrected < 0.05 else "Pas Ok!!",
            })
        except Exception as e:
            rows.append({
                "Groupe 1": str(g1), "Groupe 2": str(g2),
                "χ²": "—", "p-value brute": "—",
                "p-value Bonferroni": "—", "Significatif": f"Erreur: {e}",
            })
    return pd.DataFrame(rows)


def conditional_survival(kmf, t0: float, t: float) -> Optional[float]:
    """
    Calcule la survie conditionnelle P(T > t | T > t0).

    Args:
        kmf: Objet KaplanMeierFitter ajusté.
        t0: Temps de conditionnement (t0 > 0).
        t: Temps cible (t > t0).

    Returns:
        float: Probabilité de survie conditionnelle, ou None si impossible.
    """
    if t <= t0:
        return None
    try:
        s_t = kmf.survival_function_at_times([t]).values[0]
        s_t0 = kmf.survival_function_at_times([t0]).values[0]
        if s_t0 == 0:
            return None
        return float(s_t / s_t0)
    except Exception:
        return None


def get_risk_level(risk_score: float, p25: float, p75: float) -> str:
    """
    Classe le score de risque Cox en niveau (Faible / Modéré / Élevé).

    Args:
        risk_score: Score de risque (exp du prédicteur linéaire).
        p25: 25e percentile de référence.
        p75: 75e percentile de référence.

    Returns:
        str: Niveau de risque.
    """
    if risk_score <= p25:
        return "🟢 Faible"
    elif risk_score <= p75:
        return "🟡 Modéré"
    else:
        return "🔴 Élevé"
