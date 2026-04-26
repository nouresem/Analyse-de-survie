"""
modules/prediction.py
---------------------
Prédiction individuelle de survie (KM et Cox).
"""

import pandas as pd
import numpy as np
from lifelines import KaplanMeierFitter, CoxPHFitter
from typing import Optional, Dict, List, Tuple


PRED_TIMEPOINTS = list(range(0, 121, 6))  # 0 à 120 mois, pas 6


def _apply_rare_categories(df: pd.DataFrame, rare_map: Dict[str, List[str]]) -> pd.DataFrame:
    out = df.copy()
    for col, rare_values in rare_map.items():
        if col not in out.columns:
            continue
        s = out[col].astype("string").fillna("Inconnu")
        if rare_values:
            s = s.replace({str(v): "Autres" for v in rare_values})
        out[col] = s
    return out


def build_profile(df_original: pd.DataFrame, user_input: Dict[str, object], mapping_encodage: Dict[str, object]) -> pd.DataFrame:
    """
    Construit un profil de prédiction aligné exactement sur les colonnes d'entraînement.
    """
    original_covariates = list(mapping_encodage.get("original_covariates", []))
    selected_features = list(mapping_encodage.get("selected_features", []))
    scaling = mapping_encodage.get("scaling", {})
    rare_map = mapping_encodage.get("rare_categories", {})
    cat_cov = set(mapping_encodage.get("categorical_covariates", []))

    if not original_covariates or not selected_features:
        raise ValueError("Mapping d'encodage incomplet: impossible de construire le profil.")

    profile = {c: user_input.get(c, np.nan) for c in original_covariates}
    profile_df = pd.DataFrame([profile])

    base_df = (
        df_original.reindex(columns=original_covariates).copy()
        if len(df_original) > 0
        else pd.DataFrame(columns=original_covariates)
    )
    for c in original_covariates:
        if c not in profile_df.columns:
            profile_df[c] = np.nan
        if c in cat_cov:
            base_df[c] = base_df.get(c, pd.Series(dtype="string")).astype("string")
            profile_df[c] = profile_df[c].astype("string")
        else:
            base_df[c] = pd.to_numeric(base_df.get(c), errors="coerce")
            profile_df[c] = pd.to_numeric(profile_df[c], errors="coerce")

    merged = pd.concat([base_df, profile_df], ignore_index=True)
    merged = _apply_rare_categories(merged, rare_map)
    enc = pd.get_dummies(merged, columns=list(cat_cov), drop_first=True, dtype=float)
    row = enc.tail(1).copy()

    for col in selected_features:
        if col not in row.columns:
            row[col] = 0.0
    row = row[selected_features].astype(float)

    for col, stats in scaling.items():
        if col in row.columns:
            std = float(stats.get("std", 0.0))
            mean = float(stats.get("mean", 0.0))
            if std > 0:
                row[col] = (row[col] - mean) / std

    return row


def predict_km_group(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    strat_col: str,
    group_value: str,
) -> Optional[KaplanMeierFitter]:
    """
    Ajuste un KM sur le groupe le plus proche du profil patient.

    Args:
        df: DataFrame source.
        time_col: Colonne de temps.
        event_col: Colonne d'événement.
        strat_col: Variable de stratification.
        group_value: Valeur du groupe ciblé.

    Returns:
        KaplanMeierFitter ajusté ou None.
    """
    mask = df[strat_col].astype(str) == str(group_value)
    sub = df[mask]
    if len(sub) < 5:
        return None
    kmf = KaplanMeierFitter()
    kmf.fit(sub[time_col], sub[event_col])
    return kmf


def survival_table_from_km(kmf: KaplanMeierFitter, timepoints: List[float] = None) -> pd.DataFrame:
    """
    Génère un tableau S(t) à des instants spécifiques.

    Args:
        kmf: KaplanMeierFitter ajusté.
        timepoints: Liste des instants (défaut : 12, 24, 36, 60).

    Returns:
        pd.DataFrame: Tableau S(t) colorable.
    """
    if timepoints is None:
        timepoints = [12, 24, 36, 60]
    rows = []
    for t in timepoints:
        s = float(kmf.survival_function_at_times([t]).values[0])
        rows.append({"Temps (mois)": t, "S(t)": round(s, 4)})
    return pd.DataFrame(rows)


def survival_table_full(cph: CoxPHFitter, profile: pd.DataFrame) -> pd.DataFrame:
    """
    Génère un tableau S(t) de 0 à 120 mois (pas 6 mois) pour un profil individuel.

    Args:
        cph: CoxPHFitter ajusté.
        profile: DataFrame avec une ligne de covariables.

    Returns:
        pd.DataFrame: Tableau S(t) avec colonne de couleur.
    """
    pred = cph.predict_survival_function(profile)
    rows = []
    for t in PRED_TIMEPOINTS:
        try:
            s = float(pred.loc[pred.index <= t].iloc[-1])
        except Exception:
            s = np.nan
        color = "green" if s > 0.75 else ("orange" if s > 0.5 else "red")
        rows.append({"Temps (mois)": t, "S(t)": round(s, 4), "_color": color})
    return pd.DataFrame(rows)


def style_survival_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Retourne le DataFrame S(t) sans la colonne _color (pour affichage propre).

    Args:
        df: Tableau issu de survival_table_full.

    Returns:
        pd.DataFrame: Tableau propre sans _color.
    """
    return df.drop(columns=["_color"], errors="ignore")


def compute_risk_percentiles(cph: CoxPHFitter, df: pd.DataFrame) -> Tuple[float, float]:
    """
    Calcule les percentiles P25 et P75 du score de risque sur l'ensemble des données.

    Args:
        cph: CoxPHFitter ajusté.
        df: DataFrame d'entraînement.

    Returns:
        Tuple[float, float]: (P25, P75) des scores de risque.
    """
    try:
        scores = cph.predict_partial_hazard(df).values
        return float(np.percentile(scores, 25)), float(np.percentile(scores, 75))
    except Exception:
        return 0.5, 2.0
