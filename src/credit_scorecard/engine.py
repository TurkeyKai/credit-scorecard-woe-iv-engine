"""Zero-dependency WoE/IV Credit Scorecard (IRLS Logistic, PDO 300-850, KS, Gini) + LM Studio."""

from __future__ import annotations

import json
import math
import random
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class BinStats:
    feature: str
    bin_label: str
    good_count: int
    bad_count: int
    woe: float
    iv_component: float


@dataclass(frozen=True)
class ScorecardModel:
    features: List[str]
    intercept: float
    betas: List[float]
    iv_by_feature: Dict[str, float]
    woe_maps: Dict[str, Dict[str, float]]
    bin_stats: List[BinStats]
    auc: float
    gini: float
    ks_stat: float
    pdo: float = 20.0
    base_score: float = 600.0
    base_odds: float = 50.0


@dataclass(frozen=True)
class ApplicantScore:
    applicant_id: str
    prob_default: float
    credit_score: int
    tier: str
    decision: str
    feature_bins: Dict[str, str]


def compute_woe_iv(
    rows: Sequence[Dict[str, str]],
    labels: Sequence[int],
    feature: str,
) -> Tuple[List[BinStats], Dict[str, float], float]:
    """Compute Weight of Evidence (WoE) and Information Value (IV) for a binned feature."""
    if len(rows) != len(labels) or not rows:
        raise ValueError("rows and labels must be non-empty and same length")
    total_bad = sum(1 for y in labels if y == 1)
    total_good = len(labels) - total_bad
    if total_bad == 0 or total_good == 0:
        raise ValueError("Dataset must contain both good (0) and bad (1) outcomes")

    counts: Dict[str, List[int]] = {}
    for r, y in zip(rows, labels):
        b = str(r[feature])
        if b not in counts:
            counts[b] = [0, 0]
        if y == 1:
            counts[b][1] += 1
        else:
            counts[b][0] += 1

    stats: List[BinStats] = []
    woe_map: Dict[str, float] = {}
    iv_total = 0.0
    for bin_label in sorted(counts):
        g, b = counts[bin_label]
        # Laplace smoothing avoids log(0) on sparse bins
        dist_g = (g + 0.5) / (total_good + 0.5 * len(counts))
        dist_b = (b + 0.5) / (total_bad + 0.5 * len(counts))
        woe = math.log(dist_g / dist_b)
        iv_comp = (dist_g - dist_b) * woe
        iv_total += iv_comp
        woe_map[bin_label] = woe
        stats.append(BinStats(feature=feature, bin_label=bin_label, good_count=g, bad_count=b, woe=woe, iv_component=iv_comp))
    return stats, woe_map, iv_total


def _solve_linear(a: List[List[float]], b: List[float]) -> List[float]:
    p = len(b)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            aug[piv][col] = 1e-9
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        aug[col] = [v / div for v in aug[col]]
        for r in range(p):
            if r != col:
                f = aug[r][col]
                aug[r] = [aug[r][c] - f * aug[col][c] for c in range(p + 1)]
    return [aug[i][p] for i in range(p)]


def _auc_and_ks(probs: Sequence[float], labels: Sequence[int]) -> Tuple[float, float]:
    pairs = sorted(zip(probs, labels), key=lambda t: t[0], reverse=True)
    n_bad = sum(labels)
    n_good = len(labels) - n_bad
    cum_bad = 0
    cum_good = 0
    auc = 0.0
    prev_fpr = 0.0
    prev_tpr = 0.0
    ks = 0.0
    for _, y in pairs:
        if y == 1:
            cum_bad += 1
        else:
            cum_good += 1
        tpr = cum_bad / n_bad
        fpr = cum_good / n_good
        ks = max(ks, abs(tpr - fpr))
        auc += (fpr - prev_fpr) * (tpr + prev_tpr) * 0.5
        prev_fpr, prev_tpr = fpr, tpr
    return auc, ks


def fit_credit_scorecard(
    rows: Sequence[Dict[str, str]],
    labels: Sequence[int],
    features: Sequence[str],
    pdo: float = 20.0,
    base_score: float = 600.0,
    base_odds: float = 50.0,
) -> ScorecardModel:
    """Fit WoE-transformed Logistic Regression via IRLS and compute AUC, Gini, KS."""
    all_stats: List[BinStats] = []
    woe_maps: Dict[str, Dict[str, float]] = {}
    iv_map: Dict[str, float] = {}
    for feat in features:
        st, wm, iv = compute_woe_iv(rows, labels, feat)
        all_stats.extend(st)
        woe_maps[feat] = wm
        iv_map[feat] = iv

    x_mat = [[1.0] + [woe_maps[f][str(r[f])] for f in features] for r in rows]
    p = len(features) + 1
    theta = [0.0] * p
    l2 = 1e-4

    for _ in range(25):
        grad = [-l2 * t for t in theta]
        grad[0] = 0.0
        hess = [[l2 if (i == j and i > 0) else 0.0 for j in range(p)] for i in range(p)]
        for x, y in zip(x_mat, labels):
            z = max(-25.0, min(25.0, sum(t * v for t, v in zip(theta, x))))
            prob = 1.0 / (1.0 + math.exp(-z))
            w = max(prob * (1.0 - prob), 1e-6)
            diff = y - prob
            for i in range(p):
                grad[i] += diff * x[i]
                for j in range(p):
                    hess[i][j] += w * x[i] * x[j]
        step = _solve_linear(hess, grad)
        theta = [t + s for t, s in zip(theta, step)]
        if max(abs(s) for s in step) < 1e-7:
            break

    probs = [1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, sum(t * v for t, v in zip(theta, x)))))) for x in x_mat]
    auc, ks = _auc_and_ks(probs, labels)
    return ScorecardModel(
        features=list(features),
        intercept=theta[0],
        betas=theta[1:],
        iv_by_feature=iv_map,
        woe_maps=woe_maps,
        bin_stats=all_stats,
        auc=auc,
        gini=2.0 * auc - 1.0,
        ks_stat=ks,
        pdo=pdo,
        base_score=base_score,
        base_odds=base_odds,
    )


def score_applicant(model: ScorecardModel, applicant_id: str, feature_bins: Dict[str, str]) -> ApplicantScore:
    """Convert WoE log-odds to a standard 300-850 PDO credit score and adjudication decision."""
    logit_bad = model.intercept + sum(
        b * model.woe_maps[f][str(feature_bins[f])] for f, b in zip(model.features, model.betas)
    )
    pd = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, logit_bad))))
    factor = model.pdo / math.log(2.0)
    offset = model.base_score - factor * math.log(model.base_odds)
    # Good-to-Bad log-odds = -logit_bad
    raw_score = offset + factor * (-logit_bad)
    score = max(300, min(850, int(round(raw_score))))
    if score >= 700:
        tier, decision = "PRIME", "AUTO_APPROVE"
    elif score >= 620:
        tier, decision = "NEAR_PRIME", "MANUAL_REVIEW"
    else:
        tier, decision = "SUBPRIME", "DECLINE_OR_SECURED"
    return ApplicantScore(applicant_id=applicant_id, prob_default=pd, credit_score=score, tier=tier, decision=decision, feature_bins=dict(feature_bins))


def query_lm_studio_credit_brief(
    model: ScorecardModel,
    sample_scores: Sequence[ApplicantScore],
    base_url: str = "http://localhost:1234/v1",
    llm_model: str = "local-model",
    timeout: float = 8.0,
) -> Tuple[str, str]:
    """Request a local LM Studio credit-committee brief; falls back cleanly offline."""
    top_iv = sorted(model.iv_by_feature.items(), key=lambda kv: kv[1], reverse=True)
    fallback = (
        f"Offline Deterministic Credit Committee Summary: Scorecard achieves AUC={model.auc:.3f}, "
        f"Gini={model.gini:.3f}, and KS={model.ks_stat * 100:.1f}%. Strongest predictive driver is "
        f"'{top_iv[0][0]}' (IV={top_iv[0][1]:.3f}). Scored {len(sample_scores)} benchmark applicants "
        f"with {sum(1 for s in sample_scores if s.decision == 'AUTO_APPROVE')} auto-approvals."
    )
    prompt = (
        f"You are a Chief Credit Risk Officer. Summarize this WoE/IV retail credit scorecard in 3 crisp sentences: "
        f"AUC={model.auc:.3f}, Gini={model.gini:.3f}, KS={model.ks_stat:.3f}, IV={model.iv_by_feature}."
    )
    payload = json.dumps(
        {
            "model": llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 180,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            if text:
                return text, "lm_studio_live"
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError):
        pass
    return fallback, "offline_fallback"


def demo_credit_portfolio(seed: int = 42, n_loans: int = 500) -> Tuple[List[Dict[str, str]], List[int], List[str]]:
    """Generate a realistic synthetic consumer loan portfolio with 4 binned risk drivers."""
    rng = random.Random(seed)
    features = ["dti_band", "utilization_band", "delinq_history", "employment_tenure"]
    rows: List[Dict[str, str]] = []
    labels: List[int] = []

    dti_opts = [("low_<25%", -0.9), ("mid_25_40%", 0.0), ("high_>40%", 1.1)]
    util_opts = [("low_<30%", -0.8), ("mid_30_70%", 0.1), ("high_>70%", 1.2)]
    delinq_opts = [("none", -0.6), ("1_late", 0.9), ("2+_late", 1.9)]
    emp_opts = [("5y+", -0.5), ("2_5y", 0.0), ("<2y", 0.7)]

    for _ in range(n_loans):
        dti, w1 = rng.choice(dti_opts)
        util, w2 = rng.choice(util_opts)
        delinq, w3 = rng.choices(delinq_opts, weights=[0.72, 0.20, 0.08])[0]
        emp, w4 = rng.choice(emp_opts)
        logit = -2.2 + w1 + w2 + w3 + w4
        pd = 1.0 / (1.0 + math.exp(-logit))
        y = 1 if rng.random() < pd else 0
        rows.append({"dti_band": dti, "utilization_band": util, "delinq_history": delinq, "employment_tenure": emp})
        labels.append(y)
    return rows, labels, features
