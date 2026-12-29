"""Unit tests for credit_scorecard."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from credit_scorecard import (
    compute_woe_iv,
    demo_credit_portfolio,
    fit_credit_scorecard,
    generate_html_report,
    query_lm_studio_credit_brief,
    score_applicant,
)


class _MockHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_MockHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class TestCreditScorecard(unittest.TestCase):
    def test_woe_iv_positive_and_monotonic(self) -> None:
        rows, labels, _ = demo_credit_portfolio(seed=42, n_loans=400)
        stats, woe_map, iv = compute_woe_iv(rows, labels, "dti_band")
        self.assertEqual(len(stats), 3)
        self.assertGreater(iv, 0.10)
        # Low DTI should have higher WoE (more good odds) than High DTI
        self.assertGreater(woe_map["low_<25%"], woe_map["high_>40%"])

    def test_scorecard_discrimination_auc_gini_ks(self) -> None:
        rows, labels, features = demo_credit_portfolio(seed=42, n_loans=600)
        model = fit_credit_scorecard(rows, labels, features)
        self.assertGreater(model.auc, 0.72)
        self.assertAlmostEqual(model.gini, 2.0 * model.auc - 1.0, places=6)
        self.assertGreater(model.ks_stat, 0.30)

    def test_pdo_score_ranking_prime_beats_subprime(self) -> None:
        rows, labels, features = demo_credit_portfolio(seed=7, n_loans=500)
        model = fit_credit_scorecard(rows, labels, features)
        prime = score_applicant(model, "P1", {"dti_band": "low_<25%", "utilization_band": "low_<30%", "delinq_history": "none", "employment_tenure": "5y+"})
        sub = score_applicant(model, "S1", {"dti_band": "high_>40%", "utilization_band": "high_>70%", "delinq_history": "2+_late", "employment_tenure": "<2y"})
        self.assertGreater(prime.credit_score, sub.credit_score + 100)
        self.assertLess(prime.prob_default, sub.prob_default)
        self.assertTrue(300 <= sub.credit_score <= 850)

    def test_lm_studio_live_mock_and_offline_fallback(self) -> None:
        rows, labels, features = demo_credit_portfolio(seed=5, n_loans=300)
        model = fit_credit_scorecard(rows, labels, features)
        app = score_applicant(model, "A1", {"dti_band": "low_<25%", "utilization_band": "low_<30%", "delinq_history": "none", "employment_tenure": "5y+"})

        mock_resp = _MockHTTPResponse({"choices": [{"message": {"content": "Local LM Studio approved the prime scorecard."}}]})
        with patch("urllib.request.urlopen", return_value=mock_resp):
            text, mode = query_lm_studio_credit_brief(model, [app])
        self.assertEqual(mode, "lm_studio_live")
        self.assertIn("LM Studio approved", text)

        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            text_fb, mode_fb = query_lm_studio_credit_brief(model, [app])
        self.assertEqual(mode_fb, "offline_fallback")
        self.assertIn("Offline Deterministic", text_fb)

    def test_empty_dataset_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compute_woe_iv([], [], "dti_band")

    def test_warm_svg_html_report_generation(self) -> None:
        rows, labels, features = demo_credit_portfolio(seed=9, n_loans=300)
        model = fit_credit_scorecard(rows, labels, features)
        app = score_applicant(model, "A1", {"dti_band": "mid_25_40%", "utilization_band": "mid_30_70%", "delinq_history": "none", "employment_tenure": "2_5y"})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "scorecard.html"
            doc = generate_html_report(model, [app], "Test memo", "offline_fallback", output_path=out)
            self.assertTrue(out.exists())
            self.assertIn("<svg", doc)
            self.assertIn("WoE / IV Credit Scorecard", doc)


if __name__ == "__main__":
    unittest.main()
