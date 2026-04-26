"""
modules/descriptive.py
----------------------
Statistiques descriptives et analyses exploratoires avec interprétation automatique.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import chi2_contingency
from utils.plots import GROUP_COLORS, default_layout, PALETTE
from utils.stats_helpers import cramers_v_matrix, descriptive_stats_numeric
from typing import List, Optional


def get_numeric_cols(df: pd.DataFrame, exclude: Optional[List[str]] = None) -> List[str]:
    """Retourne les colonnes numériques (hors exclusions)."""
    excl = set(exclude or [])
    return [c for c in df.select_dtypes(include=np.number).columns if c not in excl]


def get_cat_cols(df: pd.DataFrame, exclude: Optional[List[str]] = None) -> List[str]:
    """Retourne les colonnes catégorielles (hors exclusions)."""
    excl = set(exclude or [])
    return [
        c for c in df.columns
        if (df[c].dtype == "object" or str(df[c].dtype) == "category") and c not in excl
    ]


def categorical_summary(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """
    Génère un tableau effectif / proportion / proportion cumulée pour une variable catégorielle.
    """
    vc = df[col].value_counts(dropna=False)
    total = len(df)
    tbl = pd.DataFrame({
        "Modalité": vc.index.astype(str),
        "Effectif": vc.values,
        "Proportion (%)": (100 * vc.values / total).round(2),
    })
    tbl["Proportion cumulée (%)"] = tbl["Proportion (%)"].cumsum().round(2)
    return tbl


def get_contingency_interpretation(df: pd.DataFrame, var1: str, var2: str) -> str:
    """
    Réalise un test de Khi-deux et retourne une interprétation textuelle.
    """
    try:
        contingency = pd.crosstab(df[var1], df[var2])
        chi2, p, dof, expected = chi2_contingency(contingency)

        if p < 0.05:
            return f"Le test du Khi-deux montre une dépendance statistiquement significative entre {var1} et {var2} (p = {p:.4f}). La répartition de l'un dépend de l'autre."
        else:
            return f"Le test du Khi-deux ne montre pas de lien significatif entre {var1} et {var2} (p = {p:.4f}). Les deux variables semblent indépendantes."
    except Exception as e:
        return f"Impossible de calculer l'interprétation : {str(e)}"


def plot_stacked_bar(df: pd.DataFrame, x_col: str, group_col: str) -> go.Figure:
    """
    Trace un diagramme en barres empilées normalisées.
    """
    ct = pd.crosstab(df[x_col], df[group_col], normalize="index") * 100
    fig = go.Figure()
    for i, col in enumerate(ct.columns):
        fig.add_trace(go.Bar(
            x=ct.index.astype(str),
            y=ct[col],
            name=str(col),
            marker_color=GROUP_COLORS[i % len(GROUP_COLORS)],
        ))
    fig.update_layout(
        barmode="stack",
        **default_layout(
            title=f"{x_col} × {group_col} (proportions)",
            xaxis_title=x_col,
            yaxis_title="%",
        )
    )
    return fig


def pairplot_fig(df: pd.DataFrame, num_cols: List[str], color_col: Optional[str] = None) -> go.Figure:
    """
    Trace une scatter matrix (pairplot) pour les variables numériques.
    """
    kwargs = dict(dimensions=num_cols, opacity=0.5)
    if color_col and color_col in df.columns:
        kwargs["color"] = df[color_col].astype(str)
        kwargs["color_discrete_sequence"] = GROUP_COLORS
    fig = px.scatter_matrix(df, **kwargs)
    fig.update_traces(diagonal_visible=False)
    fig.update_layout(title="Pairplot interactif", template="plotly_white",
                      font=dict(size=11), height=600)
    return fig


def bivariate_boxplot(df: pd.DataFrame, time_col: str, group_col: str) -> go.Figure:
    """
    Trace un boxplot de Time_to_Event selon les groupes d'une variable.
    """
    fig = px.box(
        df, x=group_col, y=time_col,
        color=group_col, color_discrete_sequence=GROUP_COLORS,
        template="plotly_white",
        labels={time_col: "Temps", group_col: group_col},
    )
    fig.update_layout(**default_layout(
        title=f"Distribution de {time_col} par {group_col}",
        xaxis_title=group_col, yaxis_title=time_col,
    ))
    return fig


def event_rate_by_group(df: pd.DataFrame, event_col: str, group_col: str) -> go.Figure:
    """
    Proportion d'événements observés par groupe (barres groupées).
    """
    grp = df.groupby(group_col)[event_col].agg(["mean", "count"]).reset_index()
    grp["mean"] = (grp["mean"] * 100).round(2)
    fig = go.Figure(go.Bar(
        x=grp[group_col].astype(str),
        y=grp["mean"],
        marker_color=PALETTE["primary"],
        text=grp["mean"].apply(lambda x: f"{x:.1f}%"),
        textposition="outside",
        hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(**default_layout(
        title=f"Taux d'evenements observes par {group_col}",
        xaxis_title=group_col, yaxis_title="% evenements",
    ))
    return fig