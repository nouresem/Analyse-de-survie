"""
modules/data_loader.py
----------------------
Chargement, validation et préparation initiale des données de survie.
"""

import pandas as pd
import numpy as np
import streamlit as st
import io
from typing import Optional, Tuple
from modules.preprocessing import standardize_missing_markers


EXPECTED_COLUMNS = [
    "PatientID", "Age", "Sex", "BMI", "Smoker",
    "Comorbidities", "Treatment", "Physical_Activity",
    "Time_to_Event", "Event_Observed",
]

ENCODINGS = ["utf-8", "latin-1", "iso-8859-1", "cp1252"]
SEPARATORS = {"Virgule (,)": ",", "Point-virgule (;)": ";", "Tabulation (\\t)": "\t"}


@st.cache_data(show_spinner=False)
def load_csv(file_bytes: bytes, encoding: str = "utf-8", separator: str = ",") -> Tuple[Optional[pd.DataFrame], str]:
    """
    Charge un fichier CSV depuis des bytes et effectue une validation de base.

    Args:
        file_bytes: Contenu brut du fichier uploadé.
        encoding: Encodage du fichier (utf-8, latin-1, …).
        separator: Séparateur de colonnes.

    Returns:
        Tuple[Optional[pd.DataFrame], str]: (DataFrame ou None, message d'erreur ou succès).

    Raises:
        None: Les erreurs sont retournées dans le message.
    """
    try:
        df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding, sep=separator)
        df.columns = df.columns.str.strip()
        df = standardize_missing_markers(df)
        msg = f"Données chargées : {len(df)} lignes × {len(df.columns)} colonnes."
        return df, msg
    except UnicodeDecodeError:
        return None, f"Erreur d'encodage avec '{encoding}'. Essayez un autre encodage."
    except Exception as e:
        return None, f"Erreur lors du chargement : {e}"


def validate_columns(df: pd.DataFrame, time_col: str, event_col: str) -> Tuple[bool, str]:
    """
    Vérifie que les colonnes minimales requises sont présentes.

    Args:
        df: DataFrame à valider.
        time_col: Nom de la colonne de temps.
        event_col: Nom de la colonne d'événement.

    Returns:
        Tuple[bool, str]: (valide, message).
    """
    missing = [c for c in [time_col, event_col] if c not in df.columns]
    if missing:
        return False, f"Colonnes introuvables : {missing}"
    if df[time_col].lt(0).any():
        return False, f"La colonne '{time_col}' contient des valeurs négatives."
    if not df[event_col].isin([0, 1, 0.0, 1.0]).all():
        return False, f"La colonne '{event_col}' doit contenir uniquement 0 et 1."
    return True, "Données valides."


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ajoute les colonnes dérivées Tranche_Age et Tranche_BMI.

    Args:
        df: DataFrame source (doit contenir 'Age' et 'BMI').

    Returns:
        pd.DataFrame: DataFrame enrichi.
    """
    df = df.copy()
    if "Age" in df.columns:
        df["Tranche_Age"] = pd.cut(
            df["Age"],
            bins=[-np.inf, 50, 60, np.inf],
            labels=["<50", "50-60", ">60"],
            right=True,
        )
    if "BMI" in df.columns:
        df["Tranche_BMI"] = pd.cut(
            df["BMI"],
            bins=[-np.inf, 18, 26, np.inf],
            labels=["<18", "18-26", ">26"],
            right=True,
        )
    return df


def detect_and_remove_duplicates(df: pd.DataFrame, event_col: str = "Event_Observed") -> Tuple[pd.DataFrame, int]:
    """
    Détecte et supprime les lignes en doublon pour les patients censurés (Event=0).

    Args:
        df: DataFrame source.
        event_col: Nom de la colonne d'événement.

    Returns:
        Tuple[pd.DataFrame, int]: (DataFrame nettoyé, nombre de doublons supprimés).
    """
    id_col = "PatientID" if "PatientID" in df.columns else None
    mask_censored = df[event_col] == 0
    n_before = int(mask_censored.sum())

    # La clé de déduplication dépend de la présence d'un identifiant patient.
    subset = [id_col] if id_col else None
    df_censored = df[mask_censored].drop_duplicates(subset=subset, keep="first")
    n_removed = n_before - len(df_censored)

    df_events = df[df[event_col] == 1]
    df_clean = pd.concat([df_events, df_censored], ignore_index=True)
    return df_clean.reset_index(drop=True), n_removed


def get_variable_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Retourne un tableau décrivant le type statistique de chaque variable.

    Args:
        df: DataFrame source.

    Returns:
        pd.DataFrame: Tableau avec colonnes Nom, Type Python, Type Statistique, Manquants, Cardinalité.
    """
    rows = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        card = df[col].nunique()
        missing = df[col].isna().sum()
        if col in ("Time_to_Event",):
            stat_type = "Numérique continue (temps)"
        elif col in ("Event_Observed",):
            stat_type = "Binaire (0/1)"
        elif col in ("PatientID",):
            stat_type = "Identifiant"
        elif dtype in ("float64", "float32"):
            stat_type = "Numérique continue"
        elif dtype in ("int64", "int32"):
            stat_type = "Numérique entière" if card > 10 else "Ordinale / Binaire"
        elif "category" in dtype or card <= 10:
            stat_type = "Catégorielle nominale" if card > 2 else "Binaire"
        else:
            stat_type = "Texte / Autre"
        rows.append({
            "Variable": col,
            "Type Python": dtype,
            "Type Statistique": stat_type,
            "Valeurs manquantes": missing,
            "% Manquants": f"{100*missing/len(df):.1f}%",
            "Cardinalité": card,
        })
    return pd.DataFrame(rows)
