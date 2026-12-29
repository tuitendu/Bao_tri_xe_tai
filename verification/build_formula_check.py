"""Generate verification/formula_check.xlsx with toy examples and live Excel formulas.

Every mathematical formula used in the paper (Section 4.1.3) is implemented with
native Excel formulas alongside Python outputs from ``src/metrics.py`` so both
can be cross-checked to at least 4 decimal places.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
import src.metrics as m
from src.config import (
    COST_FN,
    COST_FP,
    NPV_ANNUAL_OP_COST,
    NPV_DISCOUNT_RATE,
    NPV_HORIZON_YEARS,
    NPV_TRUCKS_PER_YEAR,
    T_CRIT_95_DF9,
    VERIFICATION_DIR,
)

# Fixed 12-truck toy dataset with missing values (None -> blank cell in Excel)
TOY_Y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
TOY_X1: list[float | None] = [10.0, 20.0, None, 30.0, 25.0, 40.0, 15.0, None, 60.0, 80.0, 75.0, None]
TOY_X2: list[float | None] = [1.0, 2.0, 1.5, None, 3.0, 2.5, 1.0, 2.0, 5.0, None, 6.0, 5.5]
TOY_SPLIT_THETA = 45.0
TOY_LOGISTIC_B0 = -2.8
TOY_LOGISTIC_B1 = 0.05
TOY_LOGISTIC_B2 = 0.30

TOY_SPLIT_BASELINE = np.array([1200.0, 1150.0, 1300.0, 1250.0, 1100.0, 1280.0, 1220.0, 1190.0, 1350.0, 1260.0])
TOY_SPLIT_CANDIDATE = np.array([820.0, 790.0, 910.0, 860.0, 750.0, 880.0, 810.0, 830.0, 920.0, 850.0])

HEADER_FONT = Font(bold=True, color="FFFFFF")
HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
SECTION_FONT = Font(bold=True, color="1F4E78")
BOLD_FONT = Font(bold=True)


def _style_header(ws, row_idx: int, max_col: int) -> None:
    for col in range(1, max_col + 1):
        cell = ws.cell(row=row_idx, column=col)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center")


def _auto_width(ws) -> None:
    for col in ws.columns:
        max_len = max((len(str(c.value or "")) for c in col), default=8)
        ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 42)


def _build_sheet1_imputation(wb: Workbook) -> dict[str, float]:
    """Create Sheet 1: Toy dataset, median imputation, missing indicator, normalized mean diff."""
    ws = wb.active
    ws.title = "1_Toy_Data_Imputation"

    headers = [
        "truck_id",
        "y_true",
        "x1_raw",
        "x2_raw",
        "x1_imp",
        "x2_imp",
        "x1_missing",
        "x2_missing",
    ]
    ws.append(headers)
    _style_header(ws, 1, len(headers))

    for i in range(len(TOY_Y)):
        r = i + 2
        ws.append(
            [
                i + 1,
                int(TOY_Y[i]),
                TOY_X1[i],
                TOY_X2[i],
                f'=IF(C{r}="",$B$16,C{r})',
                f'=IF(D{r}="",$C$16,D{r})',
                f'=IF(C{r}="",1,0)',
                f'=IF(D{r}="",1,0)',
            ]
        )

    # Python reference computations
    x1_arr = np.array([np.nan if v is None else v for v in TOY_X1], dtype=np.float64)
    x2_arr = np.array([np.nan if v is None else v for v in TOY_X2], dtype=np.float64)
    med_x1 = float(np.nanmedian(x1_arr))
    med_x2 = float(np.nanmedian(x2_arr))
    x1_imp = np.where(np.isnan(x1_arr), med_x1, x1_arr)
    x2_imp = np.where(np.isnan(x2_arr), med_x2, x2_arr)
    x1_miss = np.isnan(x1_arr).astype(np.float64)
    x2_miss = np.isnan(x2_arr).astype(np.float64)

    X_imp = np.column_stack([x1_imp, x2_imp, x1_miss, x2_miss])
    nmd_py = m.normalized_mean_differences(X_imp, TOY_Y)

    # Summary table starting row 15
    ws["A15"] = "Metric"
    ws["B15"] = "x1_imp"
    ws["C15"] = "x2_imp"
    ws["D15"] = "x1_missing"
    ws["E15"] = "x2_missing"
    ws["F15"] = "Py_x1_imp"
    ws["G15"] = "Py_x2_imp"
    ws["H15"] = "Max_Abs_Diff"
    _style_header(ws, 15, 8)

    ws["A16"] = "Train Median (raw)"
    ws["B16"] = "=MEDIAN(C2:C13)"
    ws["C16"] = "=MEDIAN(D2:D13)"
    ws["D16"] = 0
    ws["E16"] = 0
    ws["F16"] = med_x1
    ws["G16"] = med_x2
    ws["H16"] = "=MAX(ABS(B16-F16),ABS(C16-G16))"

    ws["A17"] = "Mean (y=1)"
    ws["B17"] = "=AVERAGEIF($B$2:$B$13,1,E2:E13)"
    ws["C17"] = "=AVERAGEIF($B$2:$B$13,1,F2:F13)"
    ws["D17"] = "=AVERAGEIF($B$2:$B$13,1,G2:G13)"
    ws["E17"] = "=AVERAGEIF($B$2:$B$13,1,H2:H13)"
    ws["F17"] = float(np.mean(x1_imp[TOY_Y == 1]))
    ws["G17"] = float(np.mean(x2_imp[TOY_Y == 1]))
    ws["H17"] = "=MAX(ABS(B17-F17),ABS(C17-G17))"

    ws["A18"] = "Mean (y=0)"
    ws["B18"] = "=AVERAGEIF($B$2:$B$13,0,E2:E13)"
    ws["C18"] = "=AVERAGEIF($B$2:$B$13,0,F2:F13)"
    ws["D18"] = "=AVERAGEIF($B$2:$B$13,0,G2:G13)"
    ws["E18"] = "=AVERAGEIF($B$2:$B$13,0,H2:H13)"
    ws["F18"] = float(np.mean(x1_imp[TOY_Y == 0]))
    ws["G18"] = float(np.mean(x2_imp[TOY_Y == 0]))
    ws["H18"] = "=MAX(ABS(B18-F18),ABS(C18-G18))"

    ws["A19"] = "Sample Std (STDEV)"
    ws["B19"] = "=STDEV(E2:E13)"
    ws["C19"] = "=STDEV(F2:F13)"
    ws["D19"] = "=STDEV(G2:G13)"
    ws["E19"] = "=STDEV(H2:H13)"
    ws["F19"] = float(np.std(x1_imp, ddof=1))
    ws["G19"] = float(np.std(x2_imp, ddof=1))
    ws["H19"] = "=MAX(ABS(B19-F19),ABS(C19-G19))"

    ws["A20"] = "Normalized Mean Diff"
    ws["B20"] = "=ABS(B17-B18)/B19"
    ws["C20"] = "=ABS(C17-C18)/C19"
    ws["D20"] = "=ABS(D17-D18)/D19"
    ws["E20"] = "=ABS(E17-E18)/E19"
    ws["F20"] = float(nmd_py[0])
    ws["G20"] = float(nmd_py[1])
    ws["H20"] = "=MAX(ABS(B20-F20),ABS(C20-G20))"

    _auto_width(ws)
    return {
        "med_x1": med_x1,
        "med_x2": med_x2,
        "x1_imp": x1_imp,
        "x2_imp": x2_imp,
        "nmd": nmd_py,
    }


def _build_sheet2_gini_logistic(wb: Workbook, sheet1_data: dict) -> dict[str, float | np.ndarray]:
    """Create Sheet 2: Gini impurity reduction and Logistic regression probabilities/loss."""
    ws = wb.create_sheet("2_Gini_And_Logistic")

    headers = [
        "truck_id",
        "y_true",
        "x1_imp",
        "x2_imp",
        "z_logit",
        "p_hat_excel",
        "nll_term_excel",
        "p_hat_python",
    ]
    ws.append(headers)
    _style_header(ws, 1, len(headers))

    x1_imp = sheet1_data["x1_imp"]
    x2_imp = sheet1_data["x2_imp"]
    X_num = np.column_stack([x1_imp, x2_imp])
    weights = np.array([TOY_LOGISTIC_B1, TOY_LOGISTIC_B2], dtype=np.float64)
    p_hat_py = m.logistic_probabilities(X_num, weights, TOY_LOGISTIC_B0)
    nll_py = m.logistic_nll_sum(TOY_Y, p_hat_py)

    for i in range(len(TOY_Y)):
        r = i + 2
        ws.append(
            [
                i + 1,
                f"='1_Toy_Data_Imputation'!B{r}",
                f"='1_Toy_Data_Imputation'!E{r}",
                f"='1_Toy_Data_Imputation'!F{r}",
                f"=$B$28 + $B$29*C{r} + $B$30*D{r}",
                f"=1/(1+EXP(-E{r}))",
                f"=-(B{r}*LN(F{r})+(1-B{r})*LN(1-F{r}))",
                float(p_hat_py[i]),
            ]
        )

    # Gini section (rows 15..25)
    g_parent_py = m.gini_impurity(TOY_Y)
    left_mask = x1_imp <= TOY_SPLIT_THETA
    g_left_py = m.gini_impurity(TOY_Y[left_mask])
    g_right_py = m.gini_impurity(TOY_Y[~left_mask])
    g_gain_py = m.gini_reduction(TOY_Y, left_mask)

    ws["A15"] = "Gini Split Check"
    ws["B15"] = "Excel Formula"
    ws["C15"] = "Python Reference"
    ws["D15"] = "Abs Diff"
    _style_header(ws, 15, 4)

    ws["A16"] = "Split threshold theta (x1 <= theta)"
    ws["B16"] = TOY_SPLIT_THETA
    ws["C16"] = TOY_SPLIT_THETA
    ws["D16"] = "=ABS(B16-C16)"

    ws["A17"] = "N total"
    ws["B17"] = "=COUNT(B2:B13)"
    ws["C17"] = int(len(TOY_Y))
    ws["D17"] = "=ABS(B17-C17)"

    ws["A18"] = "Gini parent"
    ws["B18"] = "=1-(COUNTIF(B2:B13,1)/B17)^2-(COUNTIF(B2:B13,0)/B17)^2"
    ws["C18"] = g_parent_py
    ws["D18"] = "=ABS(B18-C18)"

    ws["A19"] = "n_left (x1 <= theta)"
    ws["B19"] = '=COUNTIF(C2:C13,"<="&B16)'
    ws["C19"] = int(np.sum(left_mask))
    ws["D19"] = "=ABS(B19-C19)"

    ws["A20"] = "n_right (x1 > theta)"
    ws["B20"] = '=COUNTIF(C2:C13,">"&B16)'
    ws["C20"] = int(np.sum(~left_mask))
    ws["D20"] = "=ABS(B20-C20)"

    ws["A21"] = "Gini left"
    ws["B21"] = '=1-(COUNTIFS(C2:C13,"<="&B16,B2:B13,1)/B19)^2-(COUNTIFS(C2:C13,"<="&B16,B2:B13,0)/B19)^2'
    ws["C21"] = g_left_py
    ws["D21"] = "=ABS(B21-C21)"

    ws["A22"] = "Gini right"
    ws["B22"] = '=1-(COUNTIFS(C2:C13,">"&B16,B2:B13,1)/B20)^2-(COUNTIFS(C2:C13,">"&B16,B2:B13,0)/B20)^2'
    ws["C22"] = g_right_py
    ws["D22"] = "=ABS(B22-C22)"

    ws["A23"] = "Gini reduction (Delta G)"
    ws["B23"] = "=B18-(B19/B17)*B21-(B20/B17)*B22"
    ws["C23"] = g_gain_py
    ws["D23"] = "=ABS(B23-C23)"

    # Logistic parameters & NLL summary (rows 27..32)
    ws["A27"] = "Logistic Parameters & Loss"
    ws["B27"] = "Excel Formula / Value"
    ws["C27"] = "Python Reference"
    ws["D27"] = "Abs Diff"
    _style_header(ws, 27, 4)

    ws["A28"] = "b0 (intercept)"
    ws["B28"] = TOY_LOGISTIC_B0
    ws["C28"] = TOY_LOGISTIC_B0
    ws["D28"] = "=ABS(B28-C28)"

    ws["A29"] = "b1 (x1)"
    ws["B29"] = TOY_LOGISTIC_B1
    ws["C29"] = TOY_LOGISTIC_B1
    ws["D29"] = "=ABS(B29-C29)"

    ws["A30"] = "b2 (x2)"
    ws["B30"] = TOY_LOGISTIC_B2
    ws["C30"] = TOY_LOGISTIC_B2
    ws["D30"] = "=ABS(B30-C30)"

    ws["A31"] = "Total Log-Loss J(beta)"
    ws["B31"] = "=SUM(G2:G13)"
    ws["C31"] = nll_py
    ws["D31"] = "=ABS(B31-C31)"

    ws["A32"] = "Max |p_hat_excel - p_hat_python|"
    ws["B32"] = "=MAX(ABS(F2-H2),ABS(F3-H3),ABS(F4-H4),ABS(F5-H5),ABS(F6-H6),ABS(F7-H7),ABS(F8-H8),ABS(F9-H9),ABS(F10-H10),ABS(F11-H11),ABS(F12-H12),ABS(F13-H13))"
    ws["C32"] = 0.0
    ws["D32"] = "=ABS(B32-C32)"

    _auto_width(ws)
    return {
        "g_parent": g_parent_py,
        "g_left": g_left_py,
        "g_right": g_right_py,
        "g_gain": g_gain_py,
        "p_hat": p_hat_py,
        "nll_sum": nll_py,
    }


def _build_sheet3_cost_threshold(wb: Workbook, sheet2_data: dict) -> None:
    """Create Sheet 3: Cost-based threshold tau*, confusion matrix, and evaluation metrics."""
    ws = wb.create_sheet("3_Cost_And_Threshold")

    ws["A1"] = "Cost Parameter"
    ws["B1"] = "Excel Formula / Value"
    ws["C1"] = "Python Reference"
    ws["D1"] = "Abs Diff"
    _style_header(ws, 1, 4)

    tau_py = m.cost_threshold(COST_FP, COST_FN)
    ws.append(["C1 (False Positive Cost)", COST_FP, COST_FP, "=ABS(B2-C2)"])
    ws.append(["C2 (False Negative Cost)", COST_FN, COST_FN, "=ABS(B3-C3)"])
    ws.append(["Cost-based threshold tau*", "=B2/(B2+B3)", tau_py, "=ABS(B4-C4)"])

    # Decisions table (rows 6..18)
    ws["A6"] = "truck_id"
    ws["B6"] = "y_true"
    ws["C6"] = "p_hat"
    ws["D6"] = "pred_tau_0.5"
    ws["E6"] = "pred_tau_cost"
    _style_header(ws, 6, 5)

    p_hat = sheet2_data["p_hat"]
    for i in range(len(TOY_Y)):
        r_data = i + 2
        r_cur = i + 7
        ws.append(
            [
                i + 1,
                f"='2_Gini_And_Logistic'!B{r_data}",
                f"='2_Gini_And_Logistic'!F{r_data}",
                f"=IF(C{r_cur}>0.5,1,0)",
                f"=IF(C{r_cur}>$B$4,1,0)",
            ]
        )

    # Evaluation metrics comparison (rows 20..30)
    pred_05 = m.predict_with_threshold(p_hat, 0.5)
    pred_cost = m.predict_with_threshold(p_hat, tau_py)
    m_05 = m.compute_classification_metrics(TOY_Y, pred_05, COST_FP, COST_FN)
    m_cost = m.compute_classification_metrics(TOY_Y, pred_cost, COST_FP, COST_FN)

    ws["A20"] = "Metric"
    ws["B20"] = "Excel (tau=0.5)"
    ws["C20"] = "Python (tau=0.5)"
    ws["D20"] = "Excel (tau*)"
    ws["E20"] = "Python (tau*)"
    ws["F20"] = "Max Abs Diff"
    _style_header(ws, 20, 6)

    rows_def = [
        ("TP", '=COUNTIFS($B$7:$B$18,1,D$7:D$18,1)', m_05["tp"], '=COUNTIFS($B$7:$B$18,1,E$7:E$18,1)', m_cost["tp"]),
        ("FP", '=COUNTIFS($B$7:$B$18,0,D$7:D$18,1)', m_05["fp"], '=COUNTIFS($B$7:$B$18,0,E$7:E$18,1)', m_cost["fp"]),
        ("TN", '=COUNTIFS($B$7:$B$18,0,D$7:D$18,0)', m_05["tn"], '=COUNTIFS($B$7:$B$18,0,E$7:E$18,0)', m_cost["tn"]),
        ("FN", '=COUNTIFS($B$7:$B$18,1,D$7:D$18,0)', m_05["fn"], '=COUNTIFS($B$7:$B$18,1,E$7:E$18,0)', m_cost["fn"]),
        ("Total Cost (TC)", "=$B$2*B22+$B$3*B24", m_05["total_cost"], "=$B$2*D22+$B$3*D24", m_cost["total_cost"]),
        ("Cost per 1,000 trucks", "=B25/COUNT($B$7:$B$18)*1000", m_05["cost_per_1000"], "=D25/COUNT($B$7:$B$18)*1000", m_cost["cost_per_1000"]),
        ("Inspections per 1,000", "=(B21+B22)/COUNT($B$7:$B$18)*1000", m_05["inspections_per_1000"], "=(D21+D22)/COUNT($B$7:$B$18)*1000", m_cost["inspections_per_1000"]),
        ("Accuracy", "=(B21+B23)/COUNT($B$7:$B$18)", m_05["accuracy"], "=(D21+D23)/COUNT($B$7:$B$18)", m_cost["accuracy"]),
        ("Recall", "=B21/(B21+B24)", m_05["recall"], "=D21/(D21+D24)", m_cost["recall"]),
        ("Precision", "=IF(B21+B22>0,B21/(B21+B22),0)", m_05["precision"], "=IF(D21+D22>0,D21/(D21+D22),0)", m_cost["precision"]),
    ]

    for idx, (label, f05, p05, fcost, pcost) in enumerate(rows_def, start=21):
        ws.append([label, f05, p05, fcost, pcost, f"=MAX(ABS(B{idx}-C{idx}),ABS(D{idx}-E{idx}))"])

    _auto_width(ws)


def _build_sheet4_npv_stats(wb: Workbook) -> None:
    """Create Sheet 4: 5-year NPV / break-even I0 (Prop. 2) and 10-split paired CI (Sec. 4.1.4)."""
    ws = wb.create_sheet("4_NPV_And_Stats")

    ws["A1"] = "Financial Parameter"
    ws["B1"] = "Value"
    _style_header(ws, 1, 2)
    ws.append(["n (trucks per year)", NPV_TRUCKS_PER_YEAR])
    ws.append(["O (annual op cost)", NPV_ANNUAL_OP_COST])
    ws.append(["r (discount rate)", NPV_DISCOUNT_RATE])
    ws.append(["T (horizon years)", NPV_HORIZON_YEARS])
    ws.append(["Discount factor sum", "=SUM(B8:B12)"])

    # Discount factors by year (rows 7..13)
    ws["A7"] = "Year t"
    ws["B7"] = "Discount Factor (1+r)^-t"
    ws["C7"] = "CF (delta=150)"
    ws["D7"] = "CF (delta=200)"
    ws["E7"] = "CF (delta=350)"
    _style_header(ws, 7, 5)

    for t in range(1, NPV_HORIZON_YEARS + 1):
        r = 7 + t
        ws.append(
            [
                t,
                f"=1/(1+$B$4)^A{r}",
                "=$B$2*150/1000-$B$3",
                "=$B$2*200/1000-$B$3",
                "=$B$2*350/1000-$B$3",
            ]
        )

    # Break-even I0 verification (rows 15..19)
    ws["A15"] = "Scenario (TC_x - TC_0)"
    ws["B15"] = "Excel =NPV(r, CF1:CF5)"
    ws["C15"] = "Python I0"
    ws["D15"] = "Prop.2 Approx 3.791*[5*dTC-1000]"
    ws["E15"] = "Abs Diff (Excel vs Python)"
    _style_header(ws, 15, 5)

    for idx, (delta_tc, col_cf) in enumerate([(150.0, "C"), (200.0, "D"), (350.0, "E")], start=16):
        i0_py = m.compute_breakeven_i0(tc_x=1000.0 + delta_tc, tc_0=1000.0)
        ws.append(
            [
                delta_tc,
                f"=NPV($B$4,{col_cf}8:{col_cf}12)",
                i0_py,
                f"=3.791*(5*A{idx}-1000)",
                f"=ABS(B{idx}-C{idx})",
            ]
        )
        ws.cell(row=idx, column=2).number_format = "0.0000"
        ws.cell(row=idx, column=3).number_format = "0.0000"
        ws.cell(row=idx, column=4).number_format = "0.0000"
        ws.cell(row=idx, column=5).number_format = "0.000000"

    # 10-split statistical significance verification (rows 21..39)
    ws["A21"] = "Split k"
    ws["B21"] = "Baseline Cost/1k"
    ws["C21"] = "Candidate Cost/1k"
    ws["D21"] = "Delta_k (Base - Cand)"
    _style_header(ws, 21, 4)

    for k in range(len(TOY_SPLIT_BASELINE)):
        r = 22 + k
        ws.append(
            [
                k + 1,
                float(TOY_SPLIT_BASELINE[k]),
                float(TOY_SPLIT_CANDIDATE[k]),
                f"=B{r}-C{r}",
            ]
        )

    stats_py = m.paired_split_stats(TOY_SPLIT_BASELINE, TOY_SPLIT_CANDIDATE, t_crit=T_CRIT_95_DF9)

    ws["A33"] = "Paired Stats Metric"
    ws["B33"] = "Excel Formula"
    ws["C33"] = "Python Reference"
    ws["D33"] = "Abs Diff"
    _style_header(ws, 33, 4)

    stat_rows = [
        ("Mean Delta", "=AVERAGE(D22:D31)", stats_py["mean_delta"]),
        ("SD Delta (STDEV)", "=STDEV(D22:D31)", stats_py["std_delta"]),
        ("CI 95% Low", "=B34-2.262*B35/SQRT(10)", stats_py["ci_low"]),
        ("CI 95% High", "=B34+2.262*B35/SQRT(10)", stats_py["ci_high"]),
        ("Effect Size d", "=B34/B35", stats_py["effect_size_d"]),
        ("Splits Better (Delta>0)", '=COUNTIF(D22:D31,">0")', stats_py["n_better"]),
    ]
    for idx, (label, formula, py_val) in enumerate(stat_rows, start=34):
        ws.append([label, formula, float(py_val), f"=ABS(B{idx}-C{idx})"])

    _auto_width(ws)


def build_formula_workbook(output_path: Path | None = None) -> Path:
    """Create verification/formula_check.xlsx and return its path."""
    target = output_path or (VERIFICATION_DIR / "formula_check.xlsx")
    target.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    s1 = _build_sheet1_imputation(wb)
    s2 = _build_sheet2_gini_logistic(wb, s1)
    _build_sheet3_cost_threshold(wb, s2)
    _build_sheet4_npv_stats(wb)
    wb.save(target)
    return target


if __name__ == "__main__":
    path = build_formula_workbook()
    print(f"Created {path}")
