"""
utils/plots.py
--------------
Fonctions graphiques réutilisables basées sur Plotly.
Thème "Biopunk Luxe" — Slate profond, accents bio-luminescents, verre et ambre.
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# PALETTE "BIOPUNK LUXE"
# Slate nocturne (≠ noir pur), cyan bio-luminescent, ambre chaud, violet doux
# ──────────────────────────────────────────────────────────────────────────────
PALETTE = {
    "primary":    "#14B8A6",   # Teal principal
    "secondary":  "#0EA5E9",   # Bleu secondaire
    "accent":     "#F59E0B",   # Accent ambre
    "success":    "#16A34A",   # Vert succès
    "danger":     "#DC2626",   # Rouge alerte
    "info":       "#0284C7",   # Bleu info
    "neutral":    "#CBD5E1",   # Bordures claires
    "muted":      "#64748B",   # Texte secondaire
    "background": "#F7FAFC",   # Fond global clair
    "surface":    "#FFFFFF",   # Cartes
    "surface2":   "#EEF2F7",   # Surfaces secondaires
    "text":       "#1E293B",   # Texte principal
    "text_bright": "#0F172A",  # Titres
}

# Séquence de couleurs harmonieuse pour les groupes multiples
GROUP_COLORS = [
    "#22D3EE",  # Cyan
    "#A78BFA",  # Lavande
    "#F59E0B",  # Ambre
    "#34D399",  # Émeraude
    "#F87171",  # Rosé
    "#7DD3FC",  # Bleu ciel
    "#C084FC",  # Violet moyen
    "#FB923C",  # Orange
]

PLOTLY_TEMPLATE = "plotly_white"


def hex_to_rgba(hex_code: str, alpha: float = 0.2) -> str:
    """Convertit un code hex en format RGBA compatible avec Plotly."""
    if not hex_code.startswith('#'):
        return hex_code
    h = hex_code.lstrip('#')
    r, g, b = tuple(int(h[i:i+2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def default_layout(title: str = "", xaxis_title: str = "", yaxis_title: str = "") -> dict:
    """
    Layout Plotly Biopunk Luxe — fond transparent, grille discrète slate,
    typo légère, bordures verre.
    """
    return dict(
        title=dict(
            text=title,
            font=dict(size=15, color=PALETTE["text_bright"], family="'DM Sans', 'Helvetica Neue', sans-serif"),
            x=0.02,
        ),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        template=PLOTLY_TEMPLATE,
        font=dict(family="'DM Sans', 'Helvetica Neue', sans-serif", size=12, color=PALETTE["text"]),
        legend=dict(
            bgcolor="rgba(255, 255, 255, 0.92)",
            bordercolor=PALETTE["neutral"],
            borderwidth=1,
            font=dict(size=11),
        ),
        plot_bgcolor=PALETTE["surface"],
        paper_bgcolor=PALETTE["background"],
        margin=dict(l=60, r=30, t=55, b=55),
        hovermode="x unified",
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.35)",
            zerolinecolor="rgba(148, 163, 184, 0.55)",
            linecolor="rgba(148, 163, 184, 0.45)",
        ),
        yaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.35)",
            zerolinecolor="rgba(148, 163, 184, 0.55)",
            linecolor="rgba(148, 163, 184, 0.45)",
        ),
        hoverlabel=dict(
            bgcolor=PALETTE["surface2"],
            bordercolor=PALETTE["primary"],
            font=dict(color=PALETTE["text"], size=12),
        ),
    )


def plot_km_curve(
    kmf_list: list,
    labels: list,
    title: str = "Courbe de Kaplan-Meier",
    show_ci: bool = True,
    show_censors: bool = True,
) -> go.Figure:
    """
    Trace les courbes de Kaplan-Meier pour un ou plusieurs groupes.
    Style Biopunk Luxe : lignes lumineuses, CI en voile translucide, censures en croix fines.
    """
    fig = go.Figure()

    for i, (kmf, label) in enumerate(zip(kmf_list, labels)):
        color = GROUP_COLORS[i % len(GROUP_COLORS)]
        t = kmf.timeline
        s = kmf.survival_function_.values.flatten()

        # Courbe principale — trait légèrement plus fin, mais net
        fig.add_trace(go.Scatter(
            x=t, y=s,
            mode="lines",
            name=label,
            line=dict(color=color, width=2.2, shape='hv'),
            hovertemplate=f"<b>{label}</b><br>Temps : %{{x:.1f}}<br>S(t) = %{{y:.3f}}<extra></extra>",
        ))

        # Intervalle de confiance — voile translucide
        if show_ci and hasattr(kmf, "confidence_interval_"):
            ci = kmf.confidence_interval_
            ci_lower = ci.iloc[:, 0].values
            ci_upper = ci.iloc[:, 1].values
            fig.add_trace(go.Scatter(
                x=np.concatenate([t, t[::-1]]),
                y=np.concatenate([ci_upper, ci_lower[::-1]]),
                fill="toself",
                fillcolor=hex_to_rgba(color, 0.12),
                line=dict(color="rgba(0,0,0,0)", shape='hv'),
                showlegend=False,
                hoverinfo="skip",
                name=f"IC 95% {label}",
            ))

        # Marqueurs de censure — petites barres verticales fines
        if show_censors:
            event_table = kmf.event_table
            censor_times = event_table[event_table["censored"] > 0].index
            censor_surv = kmf.survival_function_at_times(censor_times).values
            if len(censor_times) > 0:
                fig.add_trace(go.Scatter(
                    x=censor_times,
                    y=censor_surv,
                    mode="markers",
                    marker=dict(
                        symbol="line-ns-open",
                        size=7,
                        color=color,
                        line=dict(width=1.5, color=color),
                        opacity=0.75,
                    ),
                    name=f"Censures ({label})",
                    showlegend=False,
                    hovertemplate="Censure<br>t=%{x:.1f}<extra></extra>",
                ))

    layout = default_layout(title=title, xaxis_title="Temps (mois)", yaxis_title="Probabilité de survie S(t)")
    layout["yaxis"]["range"] = [0, 1.05]
    layout["yaxis"]["tickformat"] = ".0%"
    fig.update_layout(**layout)
    return fig


def plot_forest(df_results: pd.DataFrame) -> go.Figure:
    """
    Forest Plot des Hazard Ratios (Cox).
    Code couleur : lavande si HR > 1 (risque augmenté), cyan si HR ≤ 1 (protection).
    """
    df = df_results.copy().reset_index(drop=True)

    # Couleur selon direction de l'effet
    colors = [
        PALETTE["danger"] if hr > 1 else PALETTE["success"]
        for hr in df["exp(coef)"]
    ]

    # Significativité : p < 0.05 → opacité pleine, sinon atténuée
    p_col = "p" if "p" in df.columns else None
    opacities = [1.0 if (p_col and row[p_col] < 0.05) else 0.5 for _, row in df.iterrows()]

    fig = go.Figure()

    # Ligne de référence HR = 1
    fig.add_vline(
        x=1,
        line_dash="dot",
        line_color=PALETTE["muted"],
        line_width=1.5,
        annotation_text="HR=1",
        annotation_font=dict(color=PALETTE["muted"], size=10),
        annotation_position="top right",
    )

    fig.add_trace(go.Scatter(
        x=df["exp(coef)"],
        y=df["covariate"],
        mode="markers",
        marker=dict(
            color=colors,
            size=11,
            symbol="diamond",
            opacity=opacities,
            line=dict(width=1, color="rgba(71,85,105,0.25)"),
        ),
        error_x=dict(
            type="data",
            symmetric=False,
            array=df["exp(coef) upper 95%"] - df["exp(coef)"],
            arrayminus=df["exp(coef)"] - df["exp(coef) lower 95%"],
            color=PALETTE["muted"],
            thickness=1.5,
            width=5,
        ),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "HR = %{x:.3f}<br>"
            "IC 95% : [%{customdata[0]:.3f} – %{customdata[1]:.3f}]<br>"
            "p = %{customdata[2]:.4f}<extra></extra>"
        ),
        customdata=df[["exp(coef) lower 95%", "exp(coef) upper 95%", p_col or "exp(coef)"]].values,
        showlegend=False,
    ))

    # Légende manuelle couleurs
    for color, label in [(PALETTE["danger"], "HR > 1 (risque augmenté)"), (PALETTE["success"], "HR ≤ 1 (effet protecteur)")]:
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode="markers",
            marker=dict(color=color, size=10, symbol="diamond"),
            name=label,
            showlegend=True,
        ))

    layout = default_layout(title="Forest Plot — Hazard Ratios (Modèle de Cox)", xaxis_title="Hazard Ratio (échelle logarithmique)", yaxis_title="")
    layout["xaxis"]["type"] = "log"
    layout["height"] = max(320, 55 * len(df))
    fig.update_layout(**layout)
    return fig


def plot_histogram_kde(
    series: pd.Series,
    title: str = "",
    color: str = None,
    group_col: pd.Series = None,
) -> go.Figure:
    """
    Histogramme avec densité, stratifiable par groupe.
    """
    fig = go.Figure()
    c = color or PALETTE["primary"]

    if group_col is not None:
        groups = sorted(group_col.unique())
        for i, g in enumerate(groups):
            mask = group_col == g
            vals = series[mask].dropna()
            fig.add_trace(go.Histogram(
                x=vals,
                name=str(g),
                opacity=0.72,
                marker_color=GROUP_COLORS[i % len(GROUP_COLORS)],
                histnorm="probability density",
                nbinsx=30,
            ))
    else:
        vals = series.dropna()
        fig.add_trace(go.Histogram(
            x=vals,
            name=series.name or "Distribution",
            marker_color=c,
            marker_line=dict(width=0.5, color="rgba(100,116,139,0.25)"),
            opacity=0.82,
            histnorm="probability density",
            nbinsx=30,
        ))

    layout = default_layout(
        title=title or f"Distribution — {series.name or ''}",
        xaxis_title=series.name or "",
        yaxis_title="Densité de probabilité",
    )
    layout["barmode"] = "overlay"
    fig.update_layout(**layout)
    return fig


def plot_boxplot(df: pd.DataFrame, x_col: str, y_col: str, title: str = "") -> go.Figure:
    """
    Boxplot par groupe avec points individuels en surimpression (jitter).
    """
    fig = px.box(
        df, x=x_col, y=y_col, color=x_col,
        color_discrete_sequence=GROUP_COLORS,
        template=PLOTLY_TEMPLATE,
        points="outliers",
        notched=False,
    )
    fig.update_traces(
        marker=dict(size=4, opacity=0.6),
        line_width=1.5,
    )
    fig.update_layout(**default_layout(
        title=title or f"{y_col} selon {x_col}",
        xaxis_title=x_col,
        yaxis_title=y_col,
    ))
    return fig


def plot_correlation_heatmap(corr_matrix: pd.DataFrame, title: str = "Matrice de corrélation") -> go.Figure:
    """
    Heatmap de corrélation avec colorscale divergente cyan ↔ lavande.
    """
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns.tolist(),
        y=corr_matrix.index.tolist(),
        colorscale=[
            [0.0,  PALETTE["secondary"]],
            [0.5,  PALETTE["surface2"]],
            [1.0,  PALETTE["primary"]],
        ],
        zmid=0,
        text=corr_matrix.round(2).values,
        texttemplate="%{text}",
        textfont=dict(size=11),
        hovertemplate="<b>%{y} × %{x}</b><br>r = %{z:.3f}<extra></extra>",
        colorbar=dict(
            title="r",
            tickfont=dict(size=10, color=PALETTE["text"]),
            thickness=14,
        ),
    ))
    fig.update_layout(**default_layout(title=title))
    return fig


def plot_bar(series: pd.Series, title: str = "", color: str = None) -> go.Figure:
    """
    Diagramme en barres — dégradé de l'accent principal vers le secondaire.
    """
    n = len(series)
    bar_colors = [
        GROUP_COLORS[i % len(GROUP_COLORS)] for i in range(n)
    ] if n > 1 else [color or PALETTE["primary"]]

    fig = go.Figure(go.Bar(
        x=series.index.astype(str),
        y=series.values,
        marker_color=bar_colors,
        marker_line=dict(width=0.5, color="rgba(100,116,139,0.25)"),
        text=series.values,
        textposition="outside",
        textfont=dict(size=11, color=PALETTE["text"]),
        hovertemplate="%{x} : <b>%{y}</b><extra></extra>",
    ))
    layout = default_layout(title=title, xaxis_title="", yaxis_title="Effectif")
    layout["showlegend"] = False
    fig.update_layout(**layout)
    return fig


def plot_nelson_aalen(
    naf_list: list,
    labels: list,
    title: str = "Risque cumulé — Estimateur de Nelson-Aalen",
) -> go.Figure:
    """
    Courbes de risque cumulé H(t) avec IC en voile.
    """
    fig = go.Figure()

    for i, (naf, label) in enumerate(zip(naf_list, labels)):
        color = GROUP_COLORS[i % len(GROUP_COLORS)]
        t = naf.timeline
        h = naf.cumulative_hazard_.values.flatten()

        fig.add_trace(go.Scatter(
            x=t, y=h,
            mode="lines",
            name=label,
            line=dict(color=color, width=2.2, shape='hv'),
            hovertemplate=f"<b>{label}</b><br>Temps : %{{x:.1f}}<br>H(t) = %{{y:.4f}}<extra></extra>",
        ))

        if hasattr(naf, "confidence_interval_cumulative_hazard_"):
            ci = naf.confidence_interval_cumulative_hazard_
            ci_lower = ci.iloc[:, 0].values
            ci_upper = ci.iloc[:, 1].values
            fig.add_trace(go.Scatter(
                x=np.concatenate([t, t[::-1]]),
                y=np.concatenate([ci_upper, ci_lower[::-1]]),
                fill="toself",
                fillcolor=hex_to_rgba(color, 0.10),
                line=dict(color="rgba(0,0,0,0)", shape='hv'),
                showlegend=False,
                hoverinfo="skip",
            ))

    fig.update_layout(**default_layout(
        title=title,
        xaxis_title="Temps",
        yaxis_title="Risque cumulé H(t)",
    ))
    return fig


def plot_stacked_bar(df: pd.DataFrame, title: str = "") -> go.Figure:
    """
    Diagramme en barres empilées pour les analyses catégorielles.
    """
    fig = px.bar(
        df,
        barmode="stack",
        color_discrete_sequence=GROUP_COLORS,
        template=PLOTLY_TEMPLATE,
    )
    fig.update_layout(**default_layout(title=title, xaxis_title="", yaxis_title="Effectif"))
    return fig


def plot_bivariate_boxplot(
    df: pd.DataFrame,
    group_col: str,
    val_col: str,
    title: str = "",
) -> go.Figure:
    """
    Boxplot bivarié avec jitter pour les variables continues selon un groupe.
    """
    fig = px.box(
        df, x=group_col, y=val_col, color=group_col,
        color_discrete_sequence=GROUP_COLORS,
        template=PLOTLY_TEMPLATE,
        points="all",
    )
    fig.update_traces(marker=dict(size=3.5, opacity=0.45), line_width=1.5)
    fig.update_layout(**default_layout(
        title=title or f"{val_col} selon {group_col}",
        xaxis_title=group_col,
        yaxis_title=val_col,
    ))
    return fig


def get_diverging_colorscale() -> list:
    """
    Retourne la colorscale divergente Biopunk Luxe (lavande → slate → cyan).
    """
    return [
        [0.0, PALETTE["secondary"]],
        [0.5, PALETTE["surface2"]],
        [1.0, PALETTE["primary"]],
    ]