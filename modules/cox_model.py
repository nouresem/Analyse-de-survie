"""
modules/cox_model.py
--------------------
Façade compatibilité pour le pipeline Cox robuste.
"""

from __future__ import annotations

from typing import Optional, List, Tuple, Dict, Any

import numpy as np
import pandas as pd
import streamlit as st
from lifelines import CoxPHFitter

from modules.diagnostics import (
    detect_martingale_nonlinearity,
    proportional_hazards_table,
    summarize_deviance,
)
from modules.modeling import fit_prepared_cox, prepare_cox_data

_TIES_PRIORITY = ("efron", "breslow", "exact")
_DEFAULT_CORR_THRESHOLD = 0.7


def suggest_ties_method(df: pd.DataFrame, time_col: str) -> str:
    """Suggère la méthode de gestion des ex-aequo selon la granularité temporelle."""
    if time_col not in df.columns:
        return "efron"

    t = pd.to_numeric(df[time_col], errors="coerce").dropna()
    if len(t) == 0:
        return "efron"

    tie_ratio = 1.0 - (t.nunique() / len(t))
    if tie_ratio > 0.50:
        return "breslow"
    if tie_ratio >= 0.10:
        return "efron"
    return "exact"


def clean_data_for_cox(df: pd.DataFrame, covariates: List[str]) -> List[str]:
    """
    Élimine les covariables constantes et réduit la colinéarité forte.
    Retourne la liste des covariables retenues.
    """
    if not covariates:
        return []
    block = df[[c for c in covariates if c in df.columns]].copy()
    if block.empty:
        return []
    keep = [c for c in block.columns if block[c].nunique(dropna=False) > 1]
    if len(keep) <= 1:
        return keep
    num = block[keep].apply(pd.to_numeric, errors="coerce")
    corr = num.corr().abs()
    # On ne parcourt que le triangle supérieur pour éviter les doublons.
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = {
        col
        for col in upper.columns
        if (upper[col] > _DEFAULT_CORR_THRESHOLD).any(skipna=True)
    }
    return [c for c in keep if c not in to_drop]


@st.cache_resource(show_spinner=False)
def fit_cox(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    covariates: List[str],
    ties: str = "breslow",
) -> CoxPHFitter:
    """Prépare les données puis ajuste un CoxPH robuste avec fallback sur les ties."""
    prep = prepare_cox_data(
        df=df,
        duration_col=duration_col,
        event_col=event_col,
        covariates=covariates,
        corr_threshold=_DEFAULT_CORR_THRESHOLD,
        apply_univariate_filter=True,
        univariate_p_threshold=0.20,
        vif_threshold=8.0,
        apply_standardization=True,
    )
    candidates = [ties] + [m for m in _TIES_PRIORITY if m != ties]
    cph, used_ties, notes = fit_prepared_cox(prep, ties_candidates=candidates, penalizer=0.05)
    context = getattr(cph, "_cox_context", {})
    context["ties_method_used"] = used_ties
    context["fit_notes"] = notes
    cph._cox_context = context
    return cph


def cox_results_table(cph: CoxPHFitter) -> pd.DataFrame:
    """
    Extrait le tableau de résultats formaté du modèle de Cox.
    """
    summary = cph.summary.copy()
    summary = summary.reset_index()
    summary.rename(columns={
        "covariate": "Covariable",
        "coef": "beta",
        "se(coef)": "SE",
        "z": "Wald",
        "exp(coef)": "HR",
        "exp(coef) lower 95%": "HR IC inf 95%",
        "exp(coef) upper 95%": "HR IC sup 95%",
        "p": "p-value",
    }, inplace=True)
    keep_cols = ["Covariable", "beta", "SE", "Wald", "HR", "HR IC inf 95%", "HR IC sup 95%", "p-value"]
    return summary[[c for c in keep_cols if c in summary.columns]].round(4)


def test_proportional_hazards(cph: CoxPHFitter, df: pd.DataFrame, duration_col: str, event_col: str) -> pd.DataFrame:
    try:
        train_df = getattr(cph, "_training_data", df)
        return proportional_hazards_table(cph, train_df)
    except Exception as e:
        return pd.DataFrame({"Erreur": [str(e)]})


def get_martingale_residuals(cph: CoxPHFitter) -> Optional[pd.Series]:
    """Retourne les residus de Martingale."""
    return _get_residuals(cph, kind="martingale")


def _get_residuals(cph: CoxPHFitter, kind: str) -> Optional[pd.Series]:
    """Point unique de calcul des résidus pour éviter la duplication."""
    try:
        res = cph.compute_residuals(cph._training_data, kind=kind)
        return res.iloc[:, 0]
    except Exception:
        return None


def get_deviance_residuals(cph: CoxPHFitter) -> Optional[pd.Series]:
    """Retourne les residus de Deviance."""
    return _get_residuals(cph, kind="deviance")


def predict_individual_survival(cph: CoxPHFitter, profile: pd.DataFrame) -> pd.DataFrame:
    pred = cph.predict_survival_function(profile)
    result = pred.reset_index()
    result.columns = ["time", "S(t)"]
    return result


def predict_risk_score(cph: CoxPHFitter, profile: pd.DataFrame) -> float:
    """Calcule le score de risque relatif."""
    try:
        score = cph.predict_partial_hazard(profile).values[0]
        return float(score)
    except Exception:
        return np.nan


def waterfall_contributions(cph: CoxPHFitter, profile: pd.DataFrame) -> pd.DataFrame:
    """Calcule la contribution de chaque covariable au score de risque."""
    coefs = cph.params_
    rows = []
    for var in coefs.index:
        if var in profile.columns:
            val = float(profile[var].values[0])
            contribution = float(coefs[var] * val)
            rows.append({
                "Variable": var,
                "Valeur": round(val, 3),
                "Coefficient beta": round(float(coefs[var]), 4),
                "Contribution (beta*x)": round(contribution, 4),
                "Direction": "Risque augmente" if contribution > 0 else "Risque diminue",
            })
    df_contrib = pd.DataFrame(rows).sort_values("Contribution (beta*x)", key=abs, ascending=False)
    return df_contrib


def encode_dataframe(df: pd.DataFrame, covariates: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """Encode les covariables catégorielles et conserve les numériques en float."""
    kept = [c for c in covariates if c in df.columns]
    if not kept:
        return pd.DataFrame(index=df.index), []
    cat_cols = [c for c in kept if not pd.api.types.is_numeric_dtype(df[c])]
    if cat_cols:
        df_enc = pd.get_dummies(df[kept], columns=cat_cols, drop_first=True, dtype=float)
    else:
        df_enc = df[kept].astype(float).copy()
    return df_enc.astype(float), list(df_enc.columns)


def get_cox_interpretation(results_df: pd.DataFrame) -> List[str]:
    """
    Analyse statistique universelle des coefficients du modèle de Cox.
    Interprète l'impact des covariables sur le taux de hasard.
    """
    interpretations: List[str] = []

    for _, row in results_df.iterrows():
        var = row["Covariable"]
        p = row["p-value"]
        hr = row["HR"]

        # On ne commente que ce qui est statistiquement significatif
        if p < 0.05:
            if hr > 1:
                impact = (hr - 1) * 100
                txt = (f"La covariable **{var}** est associée à une **augmentation significative** du risque "
                       f"(HR = {hr:.3f}). Une unité supplémentaire de cette variable multiplie "
                       f"le taux de hasard par {hr:.2f} (soit une hausse de {impact:.1f}%).")
            else:
                impact = (1 - hr) * 100
                txt = (f"La covariable **{var}** est associée à une **diminution significative** du risque "
                       f"(HR = {hr:.3f}). Une unité supplémentaire de cette variable réduit "
                       f"le taux de hasard de {impact:.1f}%.")
            interpretations.append(txt)

    if not interpretations:
        interpretations.append(
            "Aucune covariable n'exerce d'influence statistiquement significative sur le taux de hasard au seuil de 5%.")

    return interpretations



def get_error_analysis_interpretation(mart_res, dev_res) -> List[str]:
    interpretations = []

    if dev_res is not None:
        summary = summarize_deviance(dev_res)
        n = int(summary["n"]) if not pd.isna(summary["n"]) else 0
        pct_abs2 = summary["pct_abs2"]
        pct_abs3 = summary["pct_abs3"]
        if n == 0:
            interpretations.append("Impossible d'interpréter les résidus de déviance (aucune valeur valide).")
        else:
            if pct_abs3 > 5:
                interpretations.append(
                    f"**Attention** : {pct_abs3:.1f}% des observations ont des résidus de déviance |r| > 3. "
                    "Présence probable de points influents ou de mauvaise spécification du modèle."
                )
            elif pct_abs2 > 20:
                interpretations.append(
                    f"ℹ**Alerte modérée** : {pct_abs2:.1f}% des observations ont |r| > 2, "
                    f"mais seulement {pct_abs3:.1f}% dépassent |r| > 3."
                )
            else:
                interpretations.append(
                    f"**Qualité acceptable** : {pct_abs2:.1f}% des observations ont |r| > 2 et {pct_abs3:.1f}% ont |r| > 3."
                )
            
    if mart_res is not None:
        interpretations.append(
            "**Hypothèse de log-linéarité** : inspectez les courbes Martingale et appliquez log/spline/discrétisation si courbure."
        )
    return interpretations


def get_nonlinearity_table(cph: CoxPHFitter) -> pd.DataFrame:
    try:
        train_df = getattr(cph, "_training_data", None)
        if train_df is None:
            return pd.DataFrame()
        mart = get_martingale_residuals(cph)
        if mart is None:
            return pd.DataFrame()
        context: Dict[str, Any] = getattr(cph, "_cox_context", {})
        numeric = list(context.get("numeric_covariates", []))
        scaling = context.get("scaling", {})
        encoded_numeric = [c for c in train_df.columns if c in numeric or c in scaling]
        encoded_numeric = [c for c in encoded_numeric if c not in (context.get("duration_col"), context.get("event_col"))]
        return detect_martingale_nonlinearity(train_df, mart, encoded_numeric)
    except Exception:
        return pd.DataFrame()