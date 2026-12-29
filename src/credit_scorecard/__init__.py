"""WoE/IV Credit Scorecard, IRLS Logistic Regression, PDO Scaling & LM Studio Brief."""

from .engine import (
    ApplicantScore,
    BinStats,
    ScorecardModel,
    compute_woe_iv,
    demo_credit_portfolio,
    fit_credit_scorecard,
    query_lm_studio_credit_brief,
    score_applicant,
)
from .report import generate_html_report

__all__ = [
    "BinStats",
    "ScorecardModel",
    "ApplicantScore",
    "compute_woe_iv",
    "fit_credit_scorecard",
    "score_applicant",
    "query_lm_studio_credit_brief",
    "demo_credit_portfolio",
    "generate_html_report",
]
