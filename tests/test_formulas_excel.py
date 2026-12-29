"""Verification tests cross-checking src/metrics.py against formula_check.xlsx.

Implements independent hand-calculation checks from the raw toy data stored in
``verification/formula_check.xlsx`` (per Section 4.1.3: match to 4 decimal
places, i.e., abs diff < 1e-4).
"""

from __future__ import annotations

import math
import statistics
import numpy as np
from openpyxl import load_workbook
from sklearn.tree import DecisionTreeClassifier

from src.config import VERIFICATION_DIR
import src.metrics as m
from verification.build_formula_check import (
    TOY_SPLIT_THETA,
    build_formula_workbook,
)


TOL_4DP = 1e-4


def _read_workbook():
    wb_path = VERIFICATION_DIR / "formula_check.xlsx"
    if not wb_path.exists():
        wb_path = build_formula_workbook(wb_path)
    return load_workbook(wb_path, data_only=False)


def test_workbook_contains_live_excel_formulas():
    """Ensure every calculation sheet embeds native Excel formulas, not constants."""
    wb = _read_workbook()
    assert wb.sheetnames == [
        "1_Toy_Data_Imputation",
        "2_Gini_And_Logistic",
        "3_Cost_And_Threshold",
        "4_NPV_And_Stats",
    ]
    ws1 = wb["1_Toy_Data_Imputation"]
    ws2 = wb["2_Gini_And_Logistic"]
    ws3 = wb["3_Cost_And_Threshold"]
    ws4 = wb["4_NPV_And_Stats"]

    assert str(ws1["B16"].value) == "=MEDIAN(C2:C13)"
    assert str(ws1["B20"].value) == "=ABS(B17-B18)/B19"
    assert str(ws2["B23"].value).startswith("=B18-")
    assert str(ws2["F2"].value) == "=1/(1+EXP(-E2))"
    assert str(ws2["B31"].value) == "=SUM(G2:G13)"
    assert str(ws3["B4"].value) == "=B2/(B2+B3)"
    assert str(ws3["B25"].value) == "=$B$2*B22+$B$3*B24"
    assert str(ws4["B17"].value) == "=NPV($B$4,D8:D12)"
    assert str(ws4["B36"].value) == "=B34-2.262*B35/SQRT(10)"


def test_sheet1_median_and_normalized_mean_diff_match_4dp():
    """Cross-check Excel MEDIAN, AVERAGEIF, STDEV and normalized mean diff."""
    wb = _read_workbook()
    ws1 = wb["1_Toy_Data_Imputation"]

    y_raw = [int(ws1.cell(row=r, column=2).value) for r in range(2, 14)]
    x1_raw = [ws1.cell(row=r, column=3).value for r in range(2, 14)]
    x2_raw = [ws1.cell(row=r, column=4).value for r in range(2, 14)]

    # Independent hand-calculation mirroring Excel formulas
    med1 = statistics.median([float(v) for v in x1_raw if v is not None])
    med2 = statistics.median([float(v) for v in x2_raw if v is not None])
    x1_imp = [med1 if v is None else float(v) for v in x1_raw]
    x2_imp = [med2 if v is None else float(v) for v in x2_raw]

    assert abs(med1 - float(ws1["F16"].value)) < TOL_4DP
    assert abs(med2 - float(ws1["G16"].value)) < TOL_4DP

    for col_vals, py_col_idx in [(x1_imp, 6), (x2_imp, 7)]:
        mean_pos = statistics.mean([v for v, y in zip(col_vals, y_raw) if y == 1])
        mean_neg = statistics.mean([v for v, y in zip(col_vals, y_raw) if y == 0])
        stdev_s = statistics.stdev(col_vals)
        nmd_hand = abs(mean_pos - mean_neg) / stdev_s

        assert abs(mean_pos - float(ws1.cell(row=17, column=py_col_idx).value)) < TOL_4DP
        assert abs(mean_neg - float(ws1.cell(row=18, column=py_col_idx).value)) < TOL_4DP
        assert abs(stdev_s - float(ws1.cell(row=19, column=py_col_idx).value)) < TOL_4DP
        assert abs(nmd_hand - float(ws1.cell(row=20, column=py_col_idx).value)) < TOL_4DP

    # Also test zero-variance column safety (e.g., cd_000)
    X_with_const = np.column_stack([x1_imp, x2_imp, np.full(len(y_raw), 1209600.0)])
    scores = m.normalized_mean_differences(X_with_const, np.array(y_raw))
    assert scores[2] == 0.0
    assert np.all(np.isfinite(scores))


def test_sheet2_gini_and_logistic_match_4dp():
    """Cross-check Excel Gini impurity reduction, sigmoid probabilities, and NLL."""
    wb = _read_workbook()
    ws1 = wb["1_Toy_Data_Imputation"]
    ws2 = wb["2_Gini_And_Logistic"]

    y_raw = [int(ws1.cell(row=r, column=2).value) for r in range(2, 14)]
    x1_raw = [ws1.cell(row=r, column=3).value for r in range(2, 14)]
    x2_raw = [ws1.cell(row=r, column=4).value for r in range(2, 14)]
    med1 = statistics.median([float(v) for v in x1_raw if v is not None])
    med2 = statistics.median([float(v) for v in x2_raw if v is not None])
    x1_imp = [med1 if v is None else float(v) for v in x1_raw]
    x2_imp = [med2 if v is None else float(v) for v in x2_raw]

    # Hand Gini calculation matching Excel COUNTIFS formulas
    n = len(y_raw)
    p1 = sum(y_raw) / n
    p0 = 1.0 - p1
    g_parent = 1.0 - p1**2 - p0**2

    left_y = [y for x, y in zip(x1_imp, y_raw) if x <= TOY_SPLIT_THETA]
    right_y = [y for x, y in zip(x1_imp, y_raw) if x > TOY_SPLIT_THETA]
    g_left = 1.0 - (sum(left_y) / len(left_y)) ** 2 - ((len(left_y) - sum(left_y)) / len(left_y)) ** 2
    g_right = 1.0 - (sum(right_y) / len(right_y)) ** 2 - ((len(right_y) - sum(right_y)) / len(right_y)) ** 2
    g_gain = g_parent - (len(left_y) / n) * g_left - (len(right_y) / n) * g_right

    assert abs(g_parent - float(ws2["C18"].value)) < TOL_4DP
    assert abs(g_left - float(ws2["C21"].value)) < TOL_4DP
    assert abs(g_right - float(ws2["C22"].value)) < TOL_4DP
    assert abs(g_gain - float(ws2["C23"].value)) < TOL_4DP

    # Cross-check against scikit-learn DecisionTreeClassifier(max_depth=1)
    tree = DecisionTreeClassifier(criterion="gini", max_depth=1, random_state=42)
    tree.fit(np.array(x1_imp).reshape(-1, 1), np.array(y_raw))
    sk_imp = tree.tree_.impurity
    sk_n = tree.tree_.n_node_samples
    sk_gain = sk_imp[0] - (sk_n[1] / sk_n[0]) * sk_imp[1] - (sk_n[2] / sk_n[0]) * sk_imp[2]
    assert abs(sk_gain - g_gain) < TOL_4DP

    # Hand Logistic probabilities & log-loss matching Excel EXP & LN formulas
    b0 = float(ws2["B28"].value)
    b1 = float(ws2["B29"].value)
    b2 = float(ws2["B30"].value)
    nll_hand = 0.0
    for idx in range(n):
        z = b0 + b1 * x1_imp[idx] + b2 * x2_imp[idx]
        p_hand = 1.0 / (1.0 + math.exp(-z))
        p_sheet = float(ws2.cell(row=idx + 2, column=8).value)
        assert abs(p_hand - p_sheet) < TOL_4DP
        nll_hand -= y_raw[idx] * math.log(p_hand) + (1 - y_raw[idx]) * math.log(1.0 - p_hand)

    assert abs(nll_hand - float(ws2["C31"].value)) < TOL_4DP


def test_sheet3_cost_and_threshold_match_4dp():
    """Cross-check cost threshold tau* = 10/510, confusion counts, and total costs."""
    wb = _read_workbook()
    ws2 = wb["2_Gini_And_Logistic"]
    ws3 = wb["3_Cost_And_Threshold"]

    c1 = float(ws3["B2"].value)
    c2 = float(ws3["B3"].value)
    tau_hand = c1 / (c1 + c2)
    assert abs(tau_hand - float(ws3["C4"].value)) < TOL_4DP
    assert abs(tau_hand - 0.01960784) < TOL_4DP

    y_true = [int(wb["1_Toy_Data_Imputation"].cell(row=r, column=2).value) for r in range(2, 14)]
    p_hat = [float(ws2.cell(row=r, column=8).value) for r in range(2, 14)]

    for tau, py_col in [(0.5, 3), (tau_hand, 5)]:
        preds = [1 if p > tau else 0 for p in p_hat]
        tp = sum(1 for yt, yp in zip(y_true, preds) if yt == 1 and yp == 1)
        fp = sum(1 for yt, yp in zip(y_true, preds) if yt == 0 and yp == 1)
        tn = sum(1 for yt, yp in zip(y_true, preds) if yt == 0 and yp == 0)
        fn = sum(1 for yt, yp in zip(y_true, preds) if yt == 1 and yp == 0)
        tc = c1 * fp + c2 * fn
        cost_1k = tc / len(y_true) * 1000.0
        insp_1k = (tp + fp) / len(y_true) * 1000.0
        acc = (tp + tn) / len(y_true)
        rec = tp / (tp + fn)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        expected = [tp, fp, tn, fn, tc, cost_1k, insp_1k, acc, rec, prec]
        for offset, val in enumerate(expected):
            sheet_val = float(ws3.cell(row=21 + offset, column=py_col).value)
            assert abs(val - sheet_val) < TOL_4DP


def test_sheet4_npv_proposition2_and_paired_stats_match_4dp():
    """Cross-check Excel NPV, Proposition 2 200-unit cutoff, and 10-split paired CI."""
    wb = _read_workbook()
    ws4 = wb["4_NPV_And_Stats"]

    n_trucks = float(ws4["B2"].value)
    op_cost = float(ws4["B3"].value)
    r = float(ws4["B4"].value)
    years = int(ws4["B5"].value)

    df_sum = sum((1.0 + r) ** (-t) for t in range(1, years + 1))
    assert abs(df_sum - 3.79078677) < TOL_4DP
    assert abs(df_sum - m.discount_factor_sum(r, years)) < 1e-12

    # Proposition 2 checks (rows 16..18: delta_TC = 150, 200, 350)
    for row_idx in (16, 17, 18):
        delta_tc = float(ws4.cell(row=row_idx, column=1).value)
        annual_cf = n_trucks * delta_tc / 1000.0 - op_cost
        excel_npv_hand = sum(annual_cf / ((1.0 + r) ** t) for t in range(1, years + 1))
        sheet_py_i0 = float(ws4.cell(row=row_idx, column=3).value)
        assert abs(excel_npv_hand - sheet_py_i0) < TOL_4DP

    # Cutoff at 200 units/1,000 trucks must yield exact I0 = 0
    assert abs(float(ws4["C17"].value)) < TOL_4DP
    assert float(ws4["C16"].value) < 0.0
    assert float(ws4["C18"].value) > 0.0

    # Paired 10-split statistics
    deltas = [
        float(ws4.cell(row=r_idx, column=2).value) - float(ws4.cell(row=r_idx, column=3).value)
        for r_idx in range(22, 32)
    ]
    mean_hand = statistics.mean(deltas)
    sd_hand = statistics.stdev(deltas)
    margin = 2.262 * sd_hand / math.sqrt(10)
    ci_low_hand = mean_hand - margin
    ci_high_hand = mean_hand + margin
    d_hand = mean_hand / sd_hand
    n_better_hand = sum(1 for d in deltas if d > 0)

    assert abs(mean_hand - float(ws4["C34"].value)) < TOL_4DP
    assert abs(sd_hand - float(ws4["C35"].value)) < TOL_4DP
    assert abs(ci_low_hand - float(ws4["C36"].value)) < TOL_4DP
    assert abs(ci_high_hand - float(ws4["C37"].value)) < TOL_4DP
    assert abs(d_hand - float(ws4["C38"].value)) < TOL_4DP
    assert n_better_hand == int(ws4["C39"].value)


def test_proposition1_optimal_threshold_minimizes_expected_cost():
    """Verify Proposition 1: calibrated probabilities achieve lowest cost at tau* = C1/(C1+C2)."""
    rng = np.random.default_rng(12345)
    probs = rng.uniform(0.0, 0.25, size=50_000)
    y_true = (rng.uniform(0.0, 1.0, size=50_000) < probs).astype(np.int64)

    tau_star = m.cost_threshold(10.0, 500.0)
    cost_opt = m.compute_total_cost(y_true, m.predict_with_threshold(probs, tau_star), 10.0, 500.0)
    for alt_tau in (0.005, 0.01, 0.05, 0.1, 0.5):
        cost_alt = m.compute_total_cost(y_true, m.predict_with_threshold(probs, alt_tau), 10.0, 500.0)
        assert cost_opt <= cost_alt
