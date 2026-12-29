"""Core mathematical metrics, cost-based decisions, NPV valuation, and stats."""

from __future__ import annotations

import numpy as np
from src.config import (
    COST_FN,
    COST_FP,
    N_STAT_SPLITS,
    NPV_ANNUAL_OP_COST,
    NPV_DISCOUNT_RATE,
    NPV_HORIZON_YEARS,
    NPV_TRUCKS_PER_YEAR,
    T_CRIT_95_DF9,
)


def cost_threshold(c1: float = COST_FP, c2: float = COST_FN) -> float:
    """Compute theoretical optimal cost-based threshold C1 / (C1 + C2)."""
    if c1 < 0 or c2 < 0 or (c1 + c2) == 0:
        raise ValueError("Costs must be non-negative with positive sum.")
    return float(c1) / float(c1 + c2)


def predict_with_threshold(y_prob: np.ndarray, threshold: float) -> np.ndarray:
    """Predict inspection (1) strictly when predicted failure probability > threshold."""
    probs = np.asarray(y_prob, dtype=np.float64)
    return (probs > float(threshold)).astype(np.int64)


def compute_confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Return TP, FP, TN, FN counts for binary ground truth and predictions."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: {yt.shape} vs {yp.shape}")
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def compute_total_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    c1: float = COST_FP,
    c2: float = COST_FN,
) -> float:
    """Compute total misclassification cost TC = C1 * FP + C2 * FN."""
    counts = compute_confusion_counts(y_true, y_pred)
    return float(c1) * counts["fp"] + float(c2) * counts["fn"]


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    c1: float = COST_FP,
    c2: float = COST_FN,
) -> dict[str, float]:
    """Compute full evaluation metrics reported in Section 4.1.2 and Table 4."""
    counts = compute_confusion_counts(y_true, y_pred)
    n = int(len(y_true))
    if n == 0:
        raise ValueError("Cannot compute metrics on empty array.")
    total_cost = float(c1) * counts["fp"] + float(c2) * counts["fn"]
    inspected = counts["tp"] + counts["fp"]
    positives = counts["tp"] + counts["fn"]
    return {
        "n_samples": n,
        "tp": counts["tp"],
        "fp": counts["fp"],
        "tn": counts["tn"],
        "fn": counts["fn"],
        "total_cost": total_cost,
        "cost_per_1000": total_cost / n * 1000.0,
        "inspections_per_1000": inspected / n * 1000.0,
        "accuracy": (counts["tp"] + counts["tn"]) / n,
        "precision": counts["tp"] / inspected if inspected > 0 else 0.0,
        "recall": counts["tp"] / positives if positives > 0 else 0.0,
    }


def gini_impurity(y: np.ndarray) -> float:
    """Compute Gini impurity G = 1 - sum(p_k^2) for binary or multiclass labels."""
    arr = np.asarray(y, dtype=np.int64)
    n = len(arr)
    if n == 0:
        return 0.0
    _, counts = np.unique(arr, return_counts=True)
    probs = counts / float(n)
    return float(1.0 - np.sum(probs * probs))


def gini_reduction(y_parent: np.ndarray, left_mask: np.ndarray) -> float:
    """Compute weighted Gini impurity reduction for a binary split."""
    n = len(y_parent)
    if n == 0:
        return 0.0
    mask = np.asarray(left_mask, dtype=bool)
    n_left = int(np.sum(mask))
    n_right = n - n_left
    if n_left == 0 or n_right == 0:
        return 0.0
    g_parent = gini_impurity(y_parent)
    g_left = gini_impurity(y_parent[mask])
    g_right = gini_impurity(y_parent[~mask])
    return float(g_parent - (n_left / n) * g_left - (n_right / n) * g_right)


def normalized_mean_differences(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute |mean(X|y=1) - mean(X|y=0)| / std_sample(X) per feature column.

    Columns with zero sample standard deviation (e.g. constant imputed ``cd_000``)
    safely receive score ``0.0`` so feature selection avoids division by zero.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    pos_mask = y_arr == 1
    neg_mask = y_arr == 0
    if not np.any(pos_mask) or not np.any(neg_mask):
        raise ValueError("Both classes must be present to compute mean differences.")

    mean_pos = np.mean(X_arr[pos_mask], axis=0)
    mean_neg = np.mean(X_arr[neg_mask], axis=0)
    std_all = np.std(X_arr, axis=0, ddof=1)

    scores = np.zeros(X_arr.shape[1], dtype=np.float64)
    valid = std_all > 0.0
    scores[valid] = np.abs(mean_pos[valid] - mean_neg[valid]) / std_all[valid]
    return scores


def logistic_probabilities(
    X: np.ndarray,
    weights: np.ndarray,
    intercept: float,
) -> np.ndarray:
    """Compute logistic sigmoid probabilities 1 / (1 + exp(-(intercept + X @ w)))."""
    z = float(intercept) + np.asarray(X, dtype=np.float64) @ np.asarray(weights, dtype=np.float64)
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


def logistic_nll_sum(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-15) -> float:
    """Compute total negative log-likelihood J(beta) = -sum(y*ln(p) + (1-y)*ln(1-p))."""
    yt = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.sum(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))


def discount_factor_sum(
    discount_rate: float = NPV_DISCOUNT_RATE,
    years: int = NPV_HORIZON_YEARS,
) -> float:
    """Compute sum_{t=1..years} (1 + r)^(-t)."""
    return float(sum((1.0 + discount_rate) ** (-t) for t in range(1, years + 1)))


def annual_net_savings(
    tc_x: float,
    tc_0: float,
    n_trucks: int = NPV_TRUCKS_PER_YEAR,
    annual_op_cost: float = NPV_ANNUAL_OP_COST,
) -> float:
    """Compute annual net savings n * (TC_x - TC_0) / 1000 - O."""
    return float(n_trucks) * (float(tc_x) - float(tc_0)) / 1000.0 - float(annual_op_cost)


def compute_npv(
    initial_investment: float,
    tc_x: float,
    tc_0: float,
    n_trucks: int = NPV_TRUCKS_PER_YEAR,
    annual_op_cost: float = NPV_ANNUAL_OP_COST,
    discount_rate: float = NPV_DISCOUNT_RATE,
    years: int = NPV_HORIZON_YEARS,
) -> float:
    """Compute 5-year NPV of avoiding extra missingness rate x (Equation 3)."""
    cf = annual_net_savings(tc_x, tc_0, n_trucks=n_trucks, annual_op_cost=annual_op_cost)
    pv = cf * discount_factor_sum(discount_rate=discount_rate, years=years)
    return float(-initial_investment + pv)


def compute_breakeven_i0(
    tc_x: float,
    tc_0: float,
    n_trucks: int = NPV_TRUCKS_PER_YEAR,
    annual_op_cost: float = NPV_ANNUAL_OP_COST,
    discount_rate: float = NPV_DISCOUNT_RATE,
    years: int = NPV_HORIZON_YEARS,
) -> float:
    """Compute break-even initial investment I_0 setting NPV = 0 (Proposition 2)."""
    cf = annual_net_savings(tc_x, tc_0, n_trucks=n_trucks, annual_op_cost=annual_op_cost)
    return float(cf * discount_factor_sum(discount_rate=discount_rate, years=years))


def paired_split_stats(
    baseline_costs_per_1k: np.ndarray,
    candidate_costs_per_1k: np.ndarray,
    t_crit: float = T_CRIT_95_DF9,
) -> dict[str, float | int | bool]:
    """Compute 10-split paired CI and effect size d (Section 4.1.4 & Table 11).

    Delta_k = baseline_k - candidate_k, so positive values mean the candidate
    reduces cost compared with the baseline.
    """
    base = np.asarray(baseline_costs_per_1k, dtype=np.float64)
    cand = np.asarray(candidate_costs_per_1k, dtype=np.float64)
    if base.shape != cand.shape or len(base) != N_STAT_SPLITS:
        raise ValueError(f"Expected {N_STAT_SPLITS} paired splits, got {base.shape} and {cand.shape}")

    deltas = base - cand
    mean_d = float(np.mean(deltas))
    sd_d = float(np.std(deltas, ddof=1))
    margin = float(t_crit) * sd_d / float(np.sqrt(len(deltas)))
    ci_low = mean_d - margin
    ci_high = mean_d + margin
    effect_d = mean_d / sd_d if sd_d > 0.0 else 0.0
    n_better = int(np.sum(deltas > 0.0))

    return {
        "mean_delta": mean_d,
        "std_delta": sd_d,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "effect_size_d": effect_d,
        "n_better": n_better,
        "significant": bool(ci_low > 0.0 or ci_high < 0.0),
    }

