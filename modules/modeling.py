"""
modules/modeling.py
-------------------
Pipeline robuste de préparation et d'ajustement du modèle de Cox.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter


@dataclass
class CoxPreparationResult:
    training_df: pd.DataFrame
    selected_features: List[str]
    context: Dict[str, Any]
    notes: List[str]


def _coerce_event_binary(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if s.dropna().empty:
        raise ValueError("La colonne événement ne contient aucune valeur numérique exploitable.")
    s = (s > 0).astype(float)
    return s


def _group_rare_categories(s: pd.Series, min_count: int = 10) -> Tuple[pd.Series, List[str]]:
    x = s.astype("string").fillna("Inconnu")
    vc = x.value_counts(dropna=False)
    rares = vc[vc < min_count].index.tolist()
    if rares:
        x = x.replace({r: "Autres" for r in rares})
    return x, [str(v) for v in rares]


def _compute_vif_matrix(df: pd.DataFrame) -> pd.Series:
    if df.shape[1] <= 1:
        return pd.Series(dtype=float)
    X = df.astype(float).copy()
    vifs = {}
    for col in X.columns:
        y = X[col].values
        X_other = X.drop(columns=[col]).values
        if X_other.shape[1] == 0:
            vifs[col] = 1.0
            continue
        X_other = np.column_stack([np.ones(len(X_other)), X_other])
        try:
            beta, *_ = np.linalg.lstsq(X_other, y, rcond=None)
            y_hat = X_other @ beta
            ss_res = float(np.sum((y - y_hat) ** 2))
            ss_tot = float(np.sum((y - y.mean()) ** 2))
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
            r2 = min(max(r2, 0.0), 0.999999)
            vifs[col] = 1.0 / (1.0 - r2)
        except Exception:
            vifs[col] = np.inf
    return pd.Series(vifs).sort_values(ascending=False)


def _iterative_vif_filter(df: pd.DataFrame, threshold: float = 8.0) -> Tuple[List[str], List[str]]:
    """Retire itérativement les variables au VIF le plus élevé."""
    cols = list(df.columns)
    dropped: List[str] = []
    while len(cols) > 1:
        current = df[cols].copy()
        vifs = _compute_vif_matrix(current)
        if vifs.empty or float(vifs.iloc[0]) <= threshold:
            break
        victim = str(vifs.index[0])
        cols.remove(victim)
        dropped.append(victim)
    return cols, dropped


def _univariate_filter(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    features: List[str],
    p_threshold: float = 0.20,
) -> List[str]:
    kept: List[str] = []
    ranked: List[Tuple[str, float]] = []
    for f in features:
        try:
            sub = df[[duration_col, event_col, f]].dropna()
            if sub[f].nunique(dropna=True) <= 1 or len(sub) < 30:
                continue
            cph = CoxPHFitter()
            cph.fit(sub, duration_col=duration_col, event_col=event_col, show_progress=False)
            p = float(cph.summary.loc[f, "p"])
            ranked.append((f, p))
            if p < p_threshold:
                kept.append(f)
        except Exception:
            continue
    if kept:
        return kept
    ranked = sorted(ranked, key=lambda x: x[1])
    return [f for f, _ in ranked[: min(10, len(ranked))]]


def _select_by_epv(features: List[str], n_events: int) -> List[str]:
    """Applique une borne simple basée sur la règle EPV (~10 événements/variable)."""
    if n_events <= 0:
        return features[:1]
    max_vars = max(1, n_events // 10)
    return features[:max_vars]


def prepare_cox_data(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    covariates: List[str],
    corr_threshold: float = 0.7,
    min_variance: float = 1e-5,
    rare_min_count: int = 10,
    apply_univariate_filter: bool = True,
    univariate_p_threshold: float = 0.20,
    apply_standardization: bool = True,
    vif_threshold: float = 8.0,
) -> CoxPreparationResult:
    if duration_col not in df.columns or event_col not in df.columns:
        raise ValueError("Colonnes durée/événement absentes du dataset.")

    notes: List[str] = []
    data = df.copy()
    data[duration_col] = pd.to_numeric(data[duration_col], errors="coerce")
    data[event_col] = _coerce_event_binary(data[event_col])
    data = data.dropna(subset=[duration_col, event_col]).reset_index(drop=True)
    if len(data) < 30:
        raise ValueError(f"Taille insuffisante après nettoyage : {len(data)} lignes.")

    covariates = [c for c in covariates if c in data.columns and c not in (duration_col, event_col)]
    if not covariates:
        raise ValueError("Aucune covariable valide pour le modèle de Cox.")

    numeric_cov = [c for c in covariates if pd.api.types.is_numeric_dtype(data[c])]
    cat_cov = [c for c in covariates if c not in numeric_cov]

    rare_map: Dict[str, List[str]] = {}
    transformed = pd.DataFrame(index=data.index)
    transformed[numeric_cov] = data[numeric_cov].apply(pd.to_numeric, errors="coerce")
    for col in cat_cov:
        grouped, rares = _group_rare_categories(data[col], min_count=rare_min_count)
        transformed[col] = grouped
        rare_map[col] = rares
        if rares:
            notes.append(f"Regroupement catégories rares pour {col}: {len(rares)} niveau(x).")

    encoded = pd.get_dummies(transformed, columns=cat_cov, drop_first=True, dtype=float)
    encoded_cols = list(encoded.columns)

    var_keep = [c for c in encoded_cols if encoded[c].var(skipna=True) > min_variance]
    dropped_low_var = [c for c in encoded_cols if c not in var_keep]
    if dropped_low_var:
        notes.append(f"Colonnes supprimées (faible variance): {len(dropped_low_var)}.")
    encoded = encoded[var_keep]

    corr_drop: List[str] = []
    if encoded.shape[1] > 1:
        corr = encoded.corr().abs()
        # Filtrage sur triangle supérieur: même logique, plus lisible.
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        corr_drop = [
            col for col in upper.columns
            if (upper[col] > corr_threshold).any(skipna=True)
        ]
        if corr_drop:
            encoded = encoded.drop(columns=corr_drop, errors="ignore")
            notes.append(f"Colonnes supprimées (corrélation > {corr_threshold}): {len(corr_drop)}.")

    vif_drop: List[str] = []
    if encoded.shape[1] > 1:
        vif_kept, vif_drop = _iterative_vif_filter(encoded, threshold=vif_threshold)
        encoded = encoded[vif_kept]
        if vif_drop:
            notes.append(f"Colonnes supprimées (VIF > {vif_threshold}): {len(vif_drop)}.")

    candidate_features = list(encoded.columns)
    model_df = pd.concat([data[[duration_col, event_col]], encoded], axis=1).dropna()
    n_events = int(model_df[event_col].sum())

    if apply_univariate_filter and len(candidate_features) > 1:
        uni_kept = _univariate_filter(
            model_df,
            duration_col=duration_col,
            event_col=event_col,
            features=candidate_features,
            p_threshold=univariate_p_threshold,
        )
        if uni_kept:
            candidate_features = [c for c in candidate_features if c in uni_kept]
            notes.append(f"Filtrage univarié appliqué (p < {univariate_p_threshold}).")

    candidate_features = _select_by_epv(candidate_features, n_events=n_events)
    if not candidate_features:
        raise ValueError("Aucune variable retenue après filtrage (EPV/univarié).")
    notes.append(f"Variables retenues: {len(candidate_features)} pour {n_events} événements.")

    selected_df = model_df[[duration_col, event_col] + candidate_features].copy()

    scaling_stats: Dict[str, Dict[str, float]] = {}
    if apply_standardization:
        for col in candidate_features:
            if col in numeric_cov:
                mean = float(selected_df[col].mean())
                std = float(selected_df[col].std(ddof=0))
                if std > 0:
                    selected_df[col] = (selected_df[col] - mean) / std
                    scaling_stats[col] = {"mean": mean, "std": std}
        if scaling_stats:
            notes.append(f"Standardisation appliquée sur {len(scaling_stats)} variable(s) numériques.")

    context: Dict[str, Any] = {
        "duration_col": duration_col,
        "event_col": event_col,
        "original_covariates": covariates,
        "numeric_covariates": numeric_cov,
        "categorical_covariates": cat_cov,
        "rare_categories": rare_map,
        "encoded_columns_before_selection": encoded_cols,
        "selected_features": candidate_features,
        "dropped_low_variance": dropped_low_var,
        "dropped_high_corr": corr_drop,
        "dropped_high_vif": vif_drop,
        "scaling": scaling_stats,
    }

    return CoxPreparationResult(
        training_df=selected_df,
        selected_features=candidate_features,
        context=context,
        notes=notes,
    )


def fit_prepared_cox(
    prep: CoxPreparationResult,
    ties_candidates: List[str] | None = None,
    penalizer: float = 0.05,
) -> Tuple[CoxPHFitter, str, List[str]]:
    if ties_candidates is None:
        ties_candidates = ["efron", "breslow", "exact"]

    duration_col = prep.context["duration_col"]
    event_col = prep.context["event_col"]
    fit_notes: List[str] = []
    last_error: Exception | None = None
    fitted: CoxPHFitter | None = None
    used_ties = "efron"

    for ties in ties_candidates:
        try:
            cph = CoxPHFitter(baseline_estimation_method=ties, penalizer=penalizer)
            cph.fit(prep.training_df, duration_col=duration_col, event_col=event_col, show_progress=False)
            fitted = cph
            used_ties = ties
            break
        except Exception as exc:
            last_error = exc

    if fitted is None:
        raise RuntimeError(f"Echec convergence Cox: {last_error}")

    summary = fitted.summary.copy()
    if not summary.empty:
        large_coef = summary[summary["coef"].abs() > 8]
        if len(large_coef) > 0:
            fit_notes.append(
                "Risque de séparation quasi-parfaite détecté (coefficients extrêmes). "
                "Envisager regroupement de modalités ou pénalisation plus forte."
            )

    fitted._training_data = prep.training_df.copy()
    fitted._cox_context = prep.context
    fitted._cox_notes = prep.notes + fit_notes
    return fitted, used_ties, prep.notes + fit_notes
