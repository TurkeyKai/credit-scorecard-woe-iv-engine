"""Warm editorial HTML + SVG report for WoE/IV Credit Scorecard."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from .engine import ApplicantScore, ScorecardModel


def _iv_svg(model: ScorecardModel) -> str:
    items = sorted(model.iv_by_feature.items(), key=lambda kv: kv[1], reverse=True)
    w, h = 720, 48 + len(items) * 44
    max_iv = max((v for _, v in items), default=0.5)
    max_iv = max(max_iv, 0.5)
    bars = []
    for idx, (feat, iv) in enumerate(items):
        y = 24 + idx * 44
        bw = (iv / max_iv) * 440
        color = "#c2410c" if iv >= 0.30 else ("#ea580c" if iv >= 0.10 else "#a8a29e")
        bars.append(
            f'<text x="16" y="{y + 18}" font-size="13" fill="#3d2b1f" font-weight="600">{feat}</text>'
            f'<rect x="190" y="{y + 4}" width="{bw:.1f}" height="22" rx="6" fill="{color}"/>'
            f'<text x="{198 + bw:.1f}" y="{y + 19}" font-size="12" fill="#7c2d12" font-weight="700">IV = {iv:.3f}</text>'
        )
    return f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg"><rect width="{w}" height="{h}" rx="12" fill="#fffcf8" stroke="#efd8c2"/>{"".join(bars)}</svg>'


def generate_html_report(
    model: ScorecardModel,
    applicants: Sequence[ApplicantScore],
    narrative: str,
    narrative_mode: str,
    output_path: Optional[Path] = None,
) -> str:
    app_rows = "".join(
        f"<tr><td><strong>{a.applicant_id}</strong></td><td>{a.credit_score}</td><td>{a.prob_default * 100:.2f}%</td>"
        f"<td>{a.tier}</td><td><strong>{a.decision}</strong></td></tr>"
        for a in applicants
    )
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>WoE/IV Credit Scorecard Report</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:linear-gradient(135deg,#fdfaf5,#fff4e6,#fae8d0);color:#3d2b1f;margin:0;padding:32px;}}
.wrap{{max-width:960px;margin:0 auto;background:#fffcf8;border:1px solid #efd8c2;border-radius:18px;padding:32px;}}
h1{{color:#7c2d12;margin-top:0;}} h2{{color:#9a3412;border-bottom:1px solid #efd8c2;padding-bottom:6px;}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0;}}
.kpi{{background:#fff7ed;border:1px solid #fed7aa;border-radius:12px;padding:14px;}}
.kpi .lbl{{font-size:12px;color:#7c2d12;text-transform:uppercase;}} .kpi .val{{font-size:22px;font-weight:700;color:#c2410c;margin-top:4px;}}
.memo{{background:#fef3c7;border-left:4px solid #c2410c;padding:14px 18px;border-radius:8px;margin:16px 0;}}
table{{width:100%;border-collapse:collapse;margin-top:12px;}} th,td{{padding:10px 12px;border-bottom:1px solid #f3e2cf;text-align:left;}} th{{background:#fff4e6;color:#7c2d12;}}
</style></head><body><div class="wrap">
<h1>WoE / IV Credit Scorecard &amp; PDO Risk Report</h1>
<div class="kpis">
  <div class="kpi"><div class="lbl">ROC AUC</div><div class="val">{model.auc:.3f}</div></div>
  <div class="kpi"><div class="lbl">Gini Coeff</div><div class="val">{model.gini:.3f}</div></div>
  <div class="kpi"><div class="lbl">KS Statistic</div><div class="val">{model.ks_stat * 100:.1f}%</div></div>
  <div class="kpi"><div class="lbl">PDO Scale</div><div class="val">300–850</div></div>
</div>
<div class="memo"><strong>Credit Committee Brief ({narrative_mode}):</strong><br>{narrative}</div>
<h2>Information Value (IV) Feature Screening</h2>
{_iv_svg(model)}
<h2>Sample Applicant Adjudication</h2>
<table><thead><tr><th>Applicant</th><th>Score</th><th>1Y PD</th><th>Tier</th><th>Decision</th></tr></thead>
<tbody>{app_rows}</tbody></table>
</div></body></html>"""
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html, encoding="utf-8")
    return html
