"""CLI for WoE/IV Credit Scorecard + LM Studio Credit Committee Brief."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .engine import demo_credit_portfolio, fit_credit_scorecard, query_lm_studio_credit_brief, score_applicant
from .report import generate_html_report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-dependency WoE/IV Credit Scorecard + Local LM Studio Brief")
    parser.add_argument("--loans", type=int, default=500, help="Synthetic training loans")
    parser.add_argument("--lm-studio", action="store_true", help="Query local LM Studio server for credit committee brief")
    parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1", help="LM Studio OpenAI-compatible base URL")
    parser.add_argument("--model", default="local-model", help="LM Studio model name")
    parser.add_argument("--report", type=Path, default=None, help="Output HTML report path")
    args = parser.parse_args(argv)

    rows, labels, features = demo_credit_portfolio(n_loans=args.loans)
    model = fit_credit_scorecard(rows, labels, features)
    samples = [
        score_applicant(model, "APP-001", {"dti_band": "low_<25%", "utilization_band": "low_<30%", "delinq_history": "none", "employment_tenure": "5y+"}),
        score_applicant(model, "APP-002", {"dti_band": "mid_25_40%", "utilization_band": "mid_30_70%", "delinq_history": "none", "employment_tenure": "2_5y"}),
        score_applicant(model, "APP-003", {"dti_band": "high_>40%", "utilization_band": "high_>70%", "delinq_history": "2+_late", "employment_tenure": "<2y"}),
    ]
    if args.lm_studio:
        narrative, mode = query_lm_studio_credit_brief(model, samples, base_url=args.lm_studio_url, llm_model=args.model)
    else:
        narrative, mode = query_lm_studio_credit_brief(model, samples, base_url="http://127.0.0.1:1/offline", timeout=0.05)

    print(f"=== WoE/IV Credit Scorecard | AUC={model.auc:.3f} | Gini={model.gini:.3f} | KS={model.ks_stat * 100:.1f}% ===")
    for a in samples:
        print(f"  {a.applicant_id} | Score={a.credit_score} | PD={a.prob_default * 100:5.2f}% | {a.tier:10s} | {a.decision}")
    print(f"  Brief [{mode}]: {narrative}")
    if args.report is not None:
        generate_html_report(model, samples, narrative, mode, output_path=args.report)
        print(f"Saved HTML report to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
