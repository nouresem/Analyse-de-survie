"""
modules/reporting.py
--------------------
Génération de rapport PDF pour l'analyse de survie.
"""

from __future__ import annotations

import base64
import html
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from fpdf import FPDF

from modules.cox_model import (
    cox_results_table,
    get_deviance_residuals,
    get_error_analysis_interpretation,
    get_martingale_residuals,
    get_nonlinearity_table,
    test_proportional_hazards,
)
from modules.kaplan_meier import fit_kaplan_meier, get_km_interpretation, get_km_table, get_median_survival, stratified_km
from utils.plots import PALETTE, plot_forest, plot_km_curve


class PdfReport(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 12)
        self.cell(0, 8, "Rapport d'analyse de survie", ln=True, align="C")
        self.ln(2)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def section_title(self, text: str):
        self.set_font("Helvetica", "B", 11)
        self.cell(0, 8, text, ln=True)
        self.set_font("Helvetica", "", 10)

    def line_kv(self, key: str, value: str):
        self.set_font("Helvetica", "B", 10)
        self.cell(55, 6, f"{key}:", border=0)
        self.set_font("Helvetica", "", 10)
        _safe_multicell(self, 6, value)


def _safe_float(x: Any, ndigits: int = 4) -> str:
    try:
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return "NA"
        return str(round(v, ndigits))
    except Exception:
        return "NA"


def _pdf_text(text: Any, max_len: int = 240) -> str:
    s = str(text) if text is not None else ""
    s = s.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    s = " ".join(s.split())
    # Coupe les tokens trop longs pour éviter les erreurs de rendu FPDF.
    chunks = []
    for token in s.split(" "):
        if len(token) > 40:
            token = token[:37] + "..."
        chunks.append(token)
    out = " ".join(chunks)
    if len(out) > max_len:
        out = out[: max_len - 3] + "..."
    return out.encode("latin-1", errors="replace").decode("latin-1")


def _safe_multicell(pdf: FPDF, h: float, text: Any):
    line = _pdf_text(text, max_len=300)
    try:
        pdf.multi_cell(0, h, line)
    except Exception:
        # Fallback ultra robuste si une séquence reste problématique.
        pdf.cell(0, h, _pdf_text(line, max_len=120), ln=True)


def _table_lines(df: pd.DataFrame, max_rows: int = 12) -> list[str]:
    if df is None or df.empty:
        return ["Aucune donnée disponible."]
    lines = []
    sub = df.head(max_rows).copy()
    cols = list(sub.columns)
    for _, row in sub.iterrows():
        parts = [f"{_pdf_text(c, 24)}={_pdf_text(row[c], 42)}" for c in cols]
        lines.append(" | ".join(parts))
    if len(df) > max_rows:
        lines.append(f"... ({len(df) - max_rows} lignes supplémentaires non affichées)")
    return lines


def build_survival_report_pdf(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    session_state: Dict[str, Any],
) -> bytes:
    if df is None or len(df) == 0:
        raise ValueError("Aucune donnée disponible pour générer le rapport PDF.")
    if time_col not in df.columns or event_col not in df.columns:
        raise ValueError("Colonnes de survie invalides pour le rapport PDF.")

    work_df = df.copy()
    work_df[time_col] = pd.to_numeric(work_df[time_col], errors="coerce")
    work_df[event_col] = pd.to_numeric(work_df[event_col], errors="coerce")
    work_df = work_df.dropna(subset=[time_col, event_col])
    if work_df.empty:
        raise ValueError("Aucune ligne exploitable après nettoyage des colonnes temps/événement.")

    pdf = PdfReport()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, _pdf_text(f"Date de génération : {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}"), ln=True)
    pdf.cell(0, 6, _pdf_text(f"Etude active : {session_state.get('active_case', 'Non définie')}"), ln=True)
    pdf.ln(2)

    pdf.section_title("1) Informations générales")
    n = len(work_df)
    events = int((work_df[event_col] > 0).sum())
    censored = n - events
    event_rate = (events / n) * 100 if n > 0 else 0.0
    pdf.line_kv("Effectif (N)", str(n))
    pdf.line_kv("Evénements", f"{events} ({event_rate:.2f}%)")
    pdf.line_kv("Censures", str(censored))
    pdf.line_kv("Temps median observe", _safe_float(work_df[time_col].median(), ndigits=2))

    pdf.section_title("2) Kaplan-Meier global")
    try:
        kmf = fit_kaplan_meier(work_df[time_col], work_df[event_col], label="Cohorte")
        med = get_median_survival(kmf)
        s_end = float(kmf.survival_function_.values.flatten()[-1])
        pdf.line_kv("Survie mediane", "Non atteinte" if np.isinf(med["median"]) else f"{med['median']:.2f}")
        pdf.line_kv("IC95% inferieur", _safe_float(med["lower_95"], ndigits=2))
        pdf.line_kv("IC95% superieur", _safe_float(med["upper_95"], ndigits=2))
        pdf.line_kv("Survie fin de suivi", f"{s_end:.3f}")
    except Exception as e:
        _safe_multicell(pdf, 6, f"Kaplan-Meier non disponible : {e}")

    pdf.section_title("3) Descriptif rapide des covariables")
    num_cols = [c for c in work_df.columns if c not in (time_col, event_col) and pd.api.types.is_numeric_dtype(work_df[c])]
    if num_cols:
        desc = work_df[num_cols].describe().T.reset_index().rename(columns={"index": "Variable"})
        keep = [c for c in ["Variable", "mean", "std", "min", "50%", "max"] if c in desc.columns]
        for line in _table_lines(desc[keep], max_rows=14):
            _safe_multicell(pdf, 5, line)
    else:
        _safe_multicell(pdf, 6, "Aucune covariable numerique disponible.")

    cph = session_state.get("cox_model")
    if cph is not None:
        pdf.add_page()
        pdf.section_title("4) Modele de Cox")
        try:
            pdf.line_kv("C-index", _safe_float(getattr(cph, "concordance_index_", np.nan), 4))
            pdf.line_kv("Log-vraisemblance", _safe_float(getattr(cph, "log_likelihood_", np.nan), 3))
            tbl = cox_results_table(cph)
            _safe_multicell(pdf, 6, "Coefficients principaux :")
            for line in _table_lines(tbl, max_rows=18):
                _safe_multicell(pdf, 5, line)
        except Exception as e:
            _safe_multicell(pdf, 6, f"Resume Cox indisponible : {e}")

        pdf.section_title("5) Diagnostics Cox")
        try:
            train_df = getattr(cph, "_training_data", None)
            if train_df is not None:
                ph_tbl = test_proportional_hazards(
                    cph,
                    train_df,
                    duration_col=session_state.get("time_col", time_col),
                    event_col=session_state.get("event_col", event_col),
                )
                vio = ph_tbl[ph_tbl["p-value"] < 0.05] if "p-value" in ph_tbl.columns else pd.DataFrame()
                if len(vio) > 0:
                    _safe_multicell(pdf, 6, "Variables avec violation PH (p<0.05) :")
                    for v in vio.iloc[:, 0].astype(str).tolist():
                        _safe_multicell(pdf, 5, f"- {v}")
                else:
                    _safe_multicell(pdf, 6, "Hypothese PH globalement respectee.")
            dev = get_deviance_residuals(cph)
            if dev is not None:
                s = pd.to_numeric(pd.Series(dev), errors="coerce").dropna()
                if len(s) > 0:
                    pct2 = (s.abs() > 2).mean() * 100
                    pct3 = (s.abs() > 3).mean() * 100
                    pdf.line_kv("% |residu de deviance| > 2", f"{pct2:.2f}%")
                    pdf.line_kv("% |residu de deviance| > 3", f"{pct3:.2f}%")
        except Exception as e:
            _safe_multicell(pdf, 6, f"Diagnostics indisponibles : {e}")
    else:
        pdf.section_title("4) Modele de Cox")
        _safe_multicell(pdf, 6, "Aucun modele de Cox ajuste dans la session courante.")

    out = pdf.output(dest="S")
    if isinstance(out, bytearray):
        return bytes(out)
    if isinstance(out, str):
        return out.encode("latin-1", errors="replace")
    return bytes(out)


def _html_fmt(v: Any, ndigits: int = 4) -> str:
    try:
        x = float(v)
        if np.isnan(x) or np.isinf(x):
            return "NA"
        return f"{x:.{ndigits}f}"
    except Exception:
        return html.escape(str(v))


def _to_html_table(df: pd.DataFrame, max_rows: int = 25) -> str:
    if df is None or df.empty:
        return "<p class='muted'>Aucune donnée disponible.</p>"
    sub = df.head(max_rows).copy()
    cols = list(sub.columns)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
    rows = []
    for _, row in sub.iterrows():
        tds = "".join(f"<td>{html.escape(str(row[c]))}</td>" for c in cols)
        rows.append(f"<tr>{tds}</tr>")
    extra = ""
    if len(df) > max_rows:
        extra = f"<p class='muted'>+ {len(df) - max_rows} ligne(s) non affichée(s)</p>"
    return (
        "<div class='table-wrap'>"
        "<table class='report-table'>"
        f"<thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
        "</div>"
        f"{extra}"
    )


def _logo_data_uri(logo_path: str) -> str:
    p = Path(logo_path)
    if not p.exists():
        return ""
    ext = p.suffix.lower()
    mime = "image/jpeg" if ext in [".jpg", ".jpeg"] else "image/png"
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _fig_to_html(fig: go.Figure, include_js: bool = False) -> str:
    return pio.to_html(
        fig,
        include_plotlyjs="inline" if include_js else False,
        full_html=False,
        config={"displaylogo": False, "responsive": True},
    )


def build_survival_report_html(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    session_state: Dict[str, Any],
    logo_path: str = "assets/Luceris logo.jpg",
) -> str:
    if df is None or len(df) == 0:
        raise ValueError("Aucune donnée disponible pour générer le rapport HTML.")
    if time_col not in df.columns or event_col not in df.columns:
        raise ValueError("Colonnes de survie invalides pour le rapport HTML.")

    work_df = df.copy()
    work_df[time_col] = pd.to_numeric(work_df[time_col], errors="coerce")
    work_df[event_col] = pd.to_numeric(work_df[event_col], errors="coerce")
    work_df = work_df.dropna(subset=[time_col, event_col])
    if work_df.empty:
        raise ValueError("Aucune ligne exploitable après nettoyage des colonnes temps/événement.")

    generated_at = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    dataset_name = str(session_state.get("dataset_name") or session_state.get("active_case", "Non défini"))
    if dataset_name.lower().endswith(".csv"):
        dataset_name = dataset_name[:-4]
    dataset_name = html.escape(dataset_name)
    n = len(work_df)
    events = int((work_df[event_col] > 0).sum())
    censored = n - events
    event_rate = (events / n) * 100 if n else 0.0
    median_followup = _html_fmt(work_df[time_col].median(), 2)

    logo_uri = _logo_data_uri(logo_path)
    logo_html = f"<img src='{logo_uri}' alt='Luceris logo' class='logo'/>" if logo_uri else ""

    js_included = False
    km_html = "<p class='muted'>Kaplan-Meier indisponible.</p>"
    km_interp_html = "<li>Interprétation indisponible.</li>"
    km_table_html = "<p class='muted'>Table KM indisponible.</p>"
    strat_km_html = ""
    try:
        kmf = fit_kaplan_meier(work_df[time_col], work_df[event_col], label="Cohorte")
        med = get_median_survival(kmf)
        s_end = float(kmf.survival_function_.values.flatten()[-1])
        fig_km = plot_km_curve([kmf], ["Cohorte"], title="Courbe de survie globale (Kaplan-Meier)")
        km_plot_html = _fig_to_html(fig_km, include_js=not js_included)
        js_included = True
        km_table_html = _to_html_table(get_km_table(kmf).reset_index(), max_rows=30)
        km_notes = get_km_interpretation([kmf], ["Cohorte"])
        km_interp_html = "".join(f"<li>{html.escape(str(x))}</li>" for x in km_notes)
        km_html = f"""
        <div class="grid-2">
          <div class="kv"><span>Survie médiane</span><strong>{"Non atteinte" if np.isinf(med["median"]) else _html_fmt(med["median"], 2)}</strong></div>
          <div class="kv"><span>Survie fin de suivi</span><strong>{_html_fmt(s_end, 4)}</strong></div>
          <div class="kv"><span>IC95% inférieur</span><strong>{_html_fmt(med.get("lower_95"), 2)}</strong></div>
          <div class="kv"><span>IC95% supérieur</span><strong>{_html_fmt(med.get("upper_95"), 2)}</strong></div>
        </div>
        <div class="plot-card">{km_plot_html}</div>
        """
        cat_candidates = [c for c in work_df.columns if c not in (time_col, event_col) and 2 <= work_df[c].nunique(dropna=True) <= 6]
        if cat_candidates:
            strat_col = sorted(cat_candidates, key=lambda c: work_df[c].nunique(dropna=True))[0]
            kmf_list, labels = stratified_km(work_df, time_col, event_col, strat_col)
            fig_strat = plot_km_curve(kmf_list, labels, title=f"Courbes KM stratifiées par {strat_col}")
            strat_km_html = f"""
            <h4>Stratification automatique : {html.escape(strat_col)}</h4>
            <div class="plot-card">{_fig_to_html(fig_strat, include_js=not js_included)}</div>
            """
            if not js_included:
                js_included = True
    except Exception as e:
        km_html = f"<p class='muted'>Kaplan-Meier indisponible : {html.escape(str(e))}</p>"

    num_cols = [c for c in work_df.columns if c not in (time_col, event_col) and pd.api.types.is_numeric_dtype(work_df[c])]
    desc_html = "<p class='muted'>Aucune covariable numérique.</p>"
    if num_cols:
        desc = work_df[num_cols].describe().T.reset_index().rename(columns={"index": "Variable"})
        keep = [c for c in ["Variable", "mean", "std", "min", "50%", "max"] if c in desc.columns]
        desc_html = _to_html_table(desc[keep], max_rows=20)

    cox_section = "<p class='muted'>Aucun modèle de Cox ajusté dans la session courante.</p>"
    cph = session_state.get("cox_model")
    if cph is not None:
        try:
            cindex = _html_fmt(getattr(cph, "concordance_index_", np.nan), 4)
            loglik = _html_fmt(getattr(cph, "log_likelihood_", np.nan), 3)
            coef_tbl = cox_results_table(cph)
            coef_html = _to_html_table(coef_tbl, max_rows=30)
            cox_interp = []
            if not coef_tbl.empty and "p-value" in coef_tbl.columns:
                sig = coef_tbl[pd.to_numeric(coef_tbl["p-value"], errors="coerce") < 0.05]
                if len(sig) > 0:
                    for _, r in sig.head(8).iterrows():
                        hr = float(r["HR"])
                        var = str(r["Covariable"])
                        direction = "augmente" if hr > 1 else "réduit"
                        cox_interp.append(f"{var}: HR={hr:.3f}, effet {direction} le risque (p<0.05).")
                else:
                    cox_interp.append("Aucune covariable statistiquement significative au seuil de 5%.")
            forest_html = "<p class='muted'>Forest plot indisponible.</p>"
            try:
                fp = cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].copy().reset_index()
                if "covariate" not in fp.columns:
                    fp.rename(columns={fp.columns[0]: "covariate"}, inplace=True)
                forest_html = f"<div class='plot-card'>{_fig_to_html(plot_forest(fp), include_js=not js_included)}</div>"
                if not js_included:
                    js_included = True
            except Exception:
                pass

            diag_bits = []
            try:
                dev = None
                mart = None
                train_df = getattr(cph, "_training_data", None)
                if train_df is not None:
                    ph_tbl = test_proportional_hazards(
                        cph,
                        train_df,
                        duration_col=session_state.get("time_col", time_col),
                        event_col=session_state.get("event_col", event_col),
                    )
                    diag_bits.append("<h4>Test de proportionnalité (PH)</h4>")
                    diag_bits.append(_to_html_table(ph_tbl, max_rows=25))
                dev = get_deviance_residuals(cph)
                mart = get_martingale_residuals(cph)
                if dev is not None:
                    s = pd.to_numeric(pd.Series(dev), errors="coerce").dropna()
                    if len(s) > 0:
                        pct2 = (s.abs() > 2).mean() * 100
                        pct3 = (s.abs() > 3).mean() * 100
                        diag_bits.append(
                            f"<div class='grid-2'>"
                            f"<div class='kv'><span>% |résidu de déviance| > 2</span><strong>{pct2:.2f}%</strong></div>"
                            f"<div class='kv'><span>% |résidu de déviance| > 3</span><strong>{pct3:.2f}%</strong></div>"
                            f"</div>"
                        )
                        fig_dev = go.Figure()
                        fig_dev.add_trace(go.Scatter(x=list(range(len(s))), y=s.values, mode="markers", marker=dict(color=PALETTE["secondary"], size=6, opacity=0.6), name="Résidu"))
                        fig_dev.add_hline(y=0, line_dash="dash", line_color=PALETTE["muted"])
                        fig_dev.add_hline(y=2, line_dash="dot", line_color=PALETTE["accent"])
                        fig_dev.add_hline(y=-2, line_dash="dot", line_color=PALETTE["accent"])
                        fig_dev.update_layout(title="Résidus de déviance", xaxis_title="Index", yaxis_title="Résidu")
                        diag_bits.append(f"<div class='plot-card'>{_fig_to_html(fig_dev, include_js=not js_included)}</div>")
                        if not js_included:
                            js_included = True
                nl_tbl = get_nonlinearity_table(cph)
                if nl_tbl is not None and not nl_tbl.empty:
                    diag_bits.append("<h4>Détection de non-linéarité (Martingale)</h4>")
                    diag_bits.append(_to_html_table(nl_tbl, max_rows=20))
                diag_texts = get_error_analysis_interpretation(mart, dev)
                if diag_texts:
                    diag_bits.append("<h4>Interprétations diagnostics</h4>")
                    diag_bits.append("<ul>" + "".join(f"<li>{html.escape(str(t))}</li>" for t in diag_texts) + "</ul>")
            except Exception as e:
                diag_bits.append(f"<p class='muted'>Diagnostics indisponibles : {html.escape(str(e))}</p>")

            cox_section = f"""
            <div class="grid-2">
              <div class="kv"><span>C-index</span><strong>{cindex}</strong></div>
              <div class="kv"><span>Log-vraisemblance</span><strong>{loglik}</strong></div>
            </div>
            <h4>Coefficients principaux</h4>
            {coef_html}
            <h4>Interprétations Cox</h4>
            <ul>{''.join(f"<li>{html.escape(x)}</li>" for x in cox_interp)}</ul>
            <h4>Forest Plot des hazard ratios</h4>
            {forest_html}
            <h4>Diagnostics</h4>
            {''.join(diag_bits)}
            """
        except Exception as e:
            cox_section = f"<p class='muted'>Résumé Cox indisponible : {html.escape(str(e))}</p>"

    html_doc = f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Rapport d'analyse de survie</title>
  <style>
    :root {{
      --deep: #1F4D5A;
      --ocean: #346C76;
      --sea: #4A889F;
      --mint: #6ABFAE;
      --bg: #F4FAFC;
      --card: #FFFFFF;
      --line: #D3E6EE;
      --text: #1E293B;
      --muted: #5B7282;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px;
      font-family: "Segoe UI", "DM Sans", Arial, sans-serif;
      color: var(--text);
      background:
        radial-gradient(1100px 420px at 8% -6%, rgba(106,191,174,0.18), transparent 58%),
        linear-gradient(160deg, #F7FCFD 0%, #EEF7FA 42%, #F6FBFF 100%);
    }}
    .container {{ max-width: 1200px; margin: 0 auto; }}
    .hero {{
      background: linear-gradient(140deg, #FFFFFF 0%, #F3FBFF 100%);
      border: 1px solid var(--line);
      border-top: 6px solid var(--sea);
      border-radius: 16px;
      padding: 22px 24px;
      box-shadow: 0 10px 24px rgba(52,108,118,0.10);
      display: flex;
      gap: 18px;
      align-items: center;
      margin-bottom: 18px;
    }}
    .logo {{ width: 110px; height: auto; object-fit: contain; border-radius: 8px; }}
    h1 {{ margin: 0 0 8px 0; color: var(--deep); font-size: 1.7rem; }}
    .meta {{ color: var(--muted); font-size: 0.92rem; }}
    .section {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 18px;
      margin: 14px 0;
      box-shadow: 0 8px 16px rgba(52,108,118,0.06);
    }}
    h2 {{
      margin: 0 0 12px 0;
      color: var(--ocean);
      font-size: 1.08rem;
      border-left: 4px solid var(--mint);
      padding-left: 10px;
    }}
    h4 {{ margin: 10px 0 8px; color: var(--deep); }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(2, minmax(220px, 1fr));
      gap: 10px;
      margin: 8px 0;
    }}
    .kv {{
      background: #F8FCFE;
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 10px 12px;
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
    }}
    .kv span {{ color: var(--muted); font-size: 0.9rem; }}
    .kv strong {{ color: var(--deep); }}
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
      border: 1px solid var(--line);
      border-radius: 10px;
      background: white;
    }}
    .report-table {{
      width: 100%;
      border-collapse: collapse;
      min-width: 760px;
    }}
    .report-table th, .report-table td {{
      border: 1px solid #E2EEF3;
      padding: 8px 10px;
      font-size: 0.86rem;
      text-align: left;
      white-space: nowrap;
    }}
    .report-table th {{
      background: #EAF4F8;
      color: #345C6B;
      position: sticky;
      top: 0;
    }}
    .report-table tr:nth-child(even) td {{ background: #FAFDFE; }}
    .muted {{ color: var(--muted); font-size: 0.9rem; }}
    .plot-card {{
      border: 1px solid var(--line);
      border-radius: 10px;
      background: #fff;
      padding: 8px;
      margin-top: 10px;
      overflow: hidden;
    }}
    @media (max-width: 900px) {{
      body {{ padding: 16px; }}
      .grid-2 {{ grid-template-columns: 1fr; }}
      .hero {{ flex-direction: column; align-items: flex-start; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <section class="hero">
      {logo_html}
      <div>
        <h1>Rapport complet d'analyse de survie</h1>
        <div class="meta">Date de génération : {html.escape(generated_at)}</div>
        <div class="meta">Étude active : {dataset_name}</div>
      </div>
    </section>

    <section class="section">
      <h2>1) Informations générales</h2>
      <div class="grid-2">
        <div class="kv"><span>Effectif (N)</span><strong>{n}</strong></div>
        <div class="kv"><span>Événements</span><strong>{events} ({event_rate:.2f}%)</strong></div>
        <div class="kv"><span>Censures</span><strong>{censored}</strong></div>
        <div class="kv"><span>Temps médian observé</span><strong>{median_followup}</strong></div>
      </div>
    </section>

    <section class="section">
      <h2>2) Kaplan-Meier global</h2>
      {km_html}
      <h4>Interprétations Kaplan-Meier</h4>
      <ul>{km_interp_html}</ul>
      <h4>Table de survie</h4>
      {km_table_html}
      {strat_km_html}
    </section>

    <section class="section">
      <h2>3) Descriptif rapide des covariables</h2>
      {desc_html}
    </section>

    <section class="section">
      <h2>4) Modèle de Cox et diagnostics</h2>
      {cox_section}
    </section>
  </div>
</body>
</html>
"""
    return html_doc
