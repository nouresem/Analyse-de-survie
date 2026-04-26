"""
modules/diagnostics.py
----------------------
Diagnostics de validité du modèle de Cox.
"""

from __future__ import annotations

from typing import Dict, List, Any

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test


def proportional_hazards_table(cph: CoxPHFitter, df_train: pd.DataFrame) -> pd.DataFrame:
    results = proportional_hazard_test(cph, df_train, time_transform="rank")
    tbl = results.summary.copy().reset_index()
    tbl.rename(columns={"index": "Covariable", "p": "p-value", "test_statistic": "Statistique"}, inplace=True)
    tbl["PH violee"] = tbl["p-value"] < 0.05
    tbl["Recommandation"] = tbl.apply(
        lambda r: (
            "Utiliser strata pour cette variable (si catégorielle) ou interaction avec log(temps)."
            if bool(r["PH violee"])
            else "Hypothèse PH acceptable."
        ),
        axis=1,
    )
    return tbl.round(4)


def detect_martingale_nonlinearity(
    train_df: pd.DataFrame,
    martingale_res: pd.Series,
    numeric_features: List[str],
    threshold: float = 0.12,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    y = pd.to_numeric(pd.Series(martingale_res), errors="coerce")
    for col in numeric_features:
        if col not in train_df.columns:
            continue
        x = pd.to_numeric(train_df[col], errors="coerce")
        mask = x.notna() & y.notna()
        if mask.sum() < 25:
            continue
        xs = x[mask]
        ys = y[mask]
        corr_lin = float(np.corrcoef(xs, ys)[0, 1]) if xs.std(ddof=0) > 0 else 0.0
        x2 = xs**2
        corr_quad = float(np.corrcoef(x2, ys)[0, 1]) if x2.std(ddof=0) > 0 else 0.0
        score = abs(corr_quad) - abs(corr_lin)
        rows.append(
            {
                "Variable": col,
                "Corr(lineaire)": round(corr_lin, 4),
                "Corr(quadratique)": round(corr_quad, 4),
                "Signal non-lineaire": bool(score > threshold and abs(corr_quad) > threshold),
                "Suggestion": "Essayer log, spline ou discrétisation." if score > threshold else "Rien de notable.",
            }
        )
    return pd.DataFrame(rows).sort_values("Signal non-lineaire", ascending=False) if rows else pd.DataFrame()


def summarize_deviance(dev_res: pd.Series) -> Dict[str, float]:
    s = pd.to_numeric(pd.Series(dev_res), errors="coerce")
    s = s[np.isfinite(s)]
    if len(s) == 0:
        return {"n": 0, "pct_abs2": np.nan, "pct_abs3": np.nan}
    return {
        "n": float(len(s)),
        "pct_abs2": float((s.abs() > 2).mean() * 100),
        "pct_abs3": float((s.abs() > 3).mean() * 100),
    }
