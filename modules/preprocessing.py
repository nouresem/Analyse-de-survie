"""
modules/preprocessing.py
------------------------
Gestion des valeurs manquantes et nettoyage des données.
Optimisé pour l'analyse de survie universelle.
"""

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.impute import KNNImputer
from typing import Dict, Tuple


MISSING_NOTE = """
### Classification des données manquantes

- **MCAR (Missing Completely At Random)** : L'absence est indépendante des données observées 
  et non observées. La suppression des lignes est statistiquement non biaisée.
- **MAR (Missing At Random)** : L'absence est corrélée aux variables observées. 
  Les méthodes d'imputation (moyenne, médiane, KNN) sont recommandées.
- **MNAR (Missing Not At Random)** : L'absence dépend de la valeur non observée elle-même. 
  Ce cas nécessite une attention particulière car il peut introduire un biais systématique.

**Impact sur l'analyse de survie :** La présence de données manquantes sur les variables d'issue 
(temps ou événement) impose une exclusion des lignes concernées. Pour les covariables, 
l'imputation permet de maintenir la puissance statistique de l'étude.
"""

MISSING_MARKERS = {"", "na", "n/a", "none", "null", "nan", "missing", "?"}


def standardize_missing_markers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Uniformise les marqueurs textuels de manquance en NaN.
    Exemples traités: "", espaces, NA, N/A, None, Null, nan, ?.
    """
    clean = df.copy()
    obj_cols = clean.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        s = clean[col].astype("string").str.strip()
        marker_mask = s.str.lower().isin(MISSING_MARKERS)
        s = s.mask(marker_mask, pd.NA)
        s = s.mask(s.str.fullmatch(r"\s*"), pd.NA)
        clean[col] = s
    return clean


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Génère un bilan analytique des valeurs manquantes.
    """
    df = standardize_missing_markers(df)
    n_rows = len(df)
    rows = []
    for col in df.columns:
        n_miss = df[col].isna().sum()
        pct = 100 * n_miss / n_rows
        dtype = str(df[col].dtype)
        rows.append({
            "Variable": col,
            "Nb manquants": n_miss,
            "% Manquants": round(pct, 2),
            "Type": dtype,
            "Observations complètes": n_rows - n_miss,
        })
    return pd.DataFrame(rows).sort_values("Nb manquants", ascending=False)


def apply_imputation(
    df: pd.DataFrame,
    strategies: Dict[str, str],
    time_col: str = "Time_to_Event",
    event_col: str = "Event_Observed",
) -> Tuple[pd.DataFrame, list]:
    """
    Applique les protocoles de traitement des données manquantes.
    """
    df = standardize_missing_markers(df)
    actions = []
    n_initial = len(df)

    # Exclusion des données incomplètes sur les variables d'issue
    mask_critical = df[time_col].isna() | df[event_col].isna()
    if mask_critical.any():
        n_removed = mask_critical.sum()
        df = df[~mask_critical].reset_index(drop=True)
        actions.append(f"Exclusion : {n_removed} ligne(s) supprimée(s) pour absence de données sur les colonnes critiques '{time_col}' ou '{event_col}'.")

    # Algorithme des K-plus proches voisins (KNN)
    knn_cols = [c for c, s in strategies.items() if s == "KNN" and c in df.columns
                and c not in (time_col, event_col)]
    if knn_cols:
        try:
            num_knn = [c for c in knn_cols if pd.api.types.is_numeric_dtype(df[c])]
            if num_knn:
                imputer = KNNImputer(n_neighbors=5)
                df[num_knn] = imputer.fit_transform(df[num_knn])
                actions.append(f"Imputation : Algorithme KNN (k=5) appliqué aux variables {num_knn}.")
        except Exception as e:
            actions.append(f"Erreur technique (KNN) : {str(e)}")

    # Protocoles standard
    for col, strategy in strategies.items():
        if col not in df.columns or col in (time_col, event_col) or strategy == "KNN":
            continue
        n_miss = df[col].isna().sum()
        if n_miss == 0:
            continue

        if strategy == "Supprimer les lignes":
            before = len(df)
            df = df.dropna(subset=[col]).reset_index(drop=True)
            actions.append(f"Nettoyage : {before - len(df)} ligne(s) exclue(s) suite aux manquants dans '{col}'.")

        elif strategy == "Remplacer par la moyenne":
            val = df[col].mean()
            df[col] = df[col].fillna(val)
            actions.append(f"Imputation : Valeurs de '{col}' remplacées par la moyenne arithmétique ({val:.3f}).")

        elif strategy == "Remplacer par la médiane":
            val = df[col].median()
            df[col] = df[col].fillna(val)
            actions.append(f"Imputation : Valeurs de '{col}' remplacées par la médiane ({val:.3f}).")

        elif strategy == "Remplacer par le mode":
            val = df[col].mode()
            if len(val) > 0:
                df[col] = df[col].fillna(val[0])
                actions.append(f"Imputation : Valeurs de '{col}' remplacées par le mode ('{val[0]}').")

        elif strategy == "Créer une catégorie 'Inconnu'":
            # On conserve la logique existante tout en évitant les écritures "inplace".
            df[col] = df[col].astype(str).replace(["nan", "None", "NaN"], "Inconnu")
            df[col] = df[col].fillna("Inconnu")
            actions.append(f"Codage : Valeurs manquantes de '{col}' transformées en catégorie explicite 'Inconnu'.")

        elif strategy == "Imputation par interpolation linéaire":
            df[col] = df[col].interpolate(method="linear")
            actions.append(f"Imputation : Interpolation linéaire appliquée sur '{col}'.")

    n_final = len(df)
    if n_final < n_initial:
        actions.append(f"Synthèse : {n_initial - n_final} unité(s) exclue(s). Taille finale de l'échantillon : {n_final}.")

    return df, actions


def missing_heatmap_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prépare la matrice binaire de présence des données pour l'analyse visuelle.
    """
    return standardize_missing_markers(df).isna().astype(int)