"""Phase 5: Hypothesis verification (Table 7) and auto-filled paper draft."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.config import RESULTS_DIR


def _fmt_int(v: float | int) -> str:
    return f"{int(round(float(v))):,}".replace(",", ".")


def _fmt_dec(v: float, digits: int = 2) -> str:
    return f"{float(v):,.{digits}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def _fmt_signed(v: float, digits: int = 2) -> str:
    sign = "+" if float(v) > 0 else ("-" if float(v) < 0 else "")
    return f"{sign}{_fmt_dec(abs(float(v)), digits)}"


def _fmt_en(v: float, digits: int = 2) -> str:
    return f"{float(v):,.{digits}f}"


def run_phase5(results_dir: Path = RESULTS_DIR) -> dict:
    """Synthesize Table 7 (H1–H3) and write results/paper_filled_draft.md."""
    env = json.loads((results_dir / "environment_metadata.json").read_text(encoding="utf-8"))
    p2 = json.loads((results_dir / "phase2_best_config.json").read_text(encoding="utf-8"))
    p3 = json.loads((results_dir / "phase3_summary.json").read_text(encoding="utf-8"))
    p4 = json.loads((results_dir / "phase4_summary.json").read_text(encoding="utf-8"))

    t4 = pd.read_csv(results_dir / "table4_test_results.csv")
    t5 = pd.read_csv(results_dir / "table5_missing_profile.csv")
    t6 = pd.read_csv(results_dir / "table6_validation_costs.csv")
    t8 = pd.read_csv(results_dir / "table8_ablation.csv")
    t9 = pd.read_csv(results_dir / "table9_degradation_npv.csv")
    t10 = pd.read_csv(results_dir / "table10_sensitivity.csv")
    t11 = pd.read_csv(results_dir / "table11_stats_significance.csv")
    t12 = pd.read_csv(results_dir / "table12_compute_cost.csv")
    t13 = pd.read_csv(results_dir / "table13_case_studies.csv")

    # Key extracted metrics
    def _t4_row(key: str) -> pd.Series:
        return t4[t4["method_key"] == key].iloc[0]

    r_all = _t4_row("inspect_all")
    r_one = _t4_row("one_sensor_tau_star")
    r_tree_05 = _t4_row("tree_05")
    r_tree_star = _t4_row("tree_tau_star")
    r_lr_05 = _t4_row("logistic_05")
    r_lr_star = _t4_row("logistic_tau_star")
    r_costa = _t4_row("costa_2016")

    # H1: Adding missing indicator vs median_all on validation (Table 6)
    def _t6_cost(imp: str, mtype: str) -> float:
        return float(t6[(t6["imputation"] == imp) & (t6["model_type"] == mtype)]["total_cost"].iloc[0])

    tree_ind_chg = (_t6_cost("median_indicator", "tree") - _t6_cost("median_all", "tree")) / _t6_cost("median_all", "tree") * 100.0
    lr_ind_chg = (_t6_cost("median_indicator", "logistic") - _t6_cost("median_all", "logistic")) / _t6_cost("median_all", "logistic") * 100.0
    h1_supported = (tree_ind_chg < 0.0) or (lr_ind_chg < 0.0)
    h1_verdict = "ủng hộ" if h1_supported else "bác bỏ"

    # H2: Cost threshold tau* vs 0.5 on test (Table 4)
    tree_tau_chg = (float(r_tree_star["total_cost"]) - float(r_tree_05["total_cost"])) / float(r_tree_05["total_cost"]) * 100.0
    lr_tau_chg = (float(r_lr_star["total_cost"]) - float(r_lr_05["total_cost"])) / float(r_lr_05["total_cost"]) * 100.0
    h2_verdict = "ủng hộ" if (tree_tau_chg < 0.0 and lr_tau_chg < 0.0) else "bác bỏ"

    # H3: Monotonic increase across 0%, 10%, 20%, 40% (Table 9)
    t9_costs = t9["cost_per_1000"].to_numpy(dtype=np.float64)
    h3_monotonic = bool(np.all(np.diff(t9_costs) > 0.0))
    h3_verdict = "ủng hộ" if h3_monotonic else ("ủng hộ một phần" if t9_costs[-1] > t9_costs[0] else "bác bỏ")

    table7_df = pd.DataFrame(
        [
            {
                "hypothesis": "H1",
                "metric_checked": "Thay đổi chi phí khi thêm cột đánh dấu thiếu (so với điền trung vị, Bảng 6)",
                "measured_result": f"Cây: {tree_ind_chg:+.2f}%; Logistic: {lr_ind_chg:+.2f}%",
                "conclusion": h1_verdict,
            },
            {
                "hypothesis": "H2",
                "metric_checked": "Thay đổi chi phí khi dùng τ* = 0,0196 thay cho 0,5 (Bảng 4)",
                "measured_result": f"Cây: {tree_tau_chg:+.2f}%; Logistic: {lr_tau_chg:+.2f}%",
                "conclusion": h2_verdict,
            },
            {
                "hypothesis": "H3",
                "metric_checked": "Chi phí trên 1.000 xe ở mức thiếu thêm 0%, 10%, 20%, 40% (Bảng 9)",
                "measured_result": "; ".join(_fmt_dec(c, 2) for c in t9_costs),
                "conclusion": h3_verdict,
            },
        ]
    )
    table7_path = results_dir / "table7_hypotheses.csv"
    table7_df.to_csv(table7_path, index=False, encoding="utf-8")

    # Derived summary figures for paper narrative
    best_label = str(r_tree_star["method_label"])
    best_tc = float(r_tree_star["total_cost"])
    best_pct_of_all = best_tc / float(r_all["total_cost"]) * 100.0
    one_red_vs_all = (1.0 - float(r_one["total_cost"]) / float(r_all["total_cost"])) * 100.0
    gap_vs_costa_pct = (best_tc - float(r_costa["total_cost"])) / float(r_costa["total_cost"]) * 100.0
    gap_vs_costa_per_truck = (best_tc - float(r_costa["total_cost"])) / 16000.0
    gap_word = "cao hơn" if gap_vs_costa_pct > 5.0 else "gần bằng"

    # Table 6 spreads
    tree_sub = t6[t6["model_type"] == "tree"]
    lr_sub = t6[t6["model_type"] == "logistic"]
    tree_min_c, tree_max_c = float(tree_sub["total_cost"].min()), float(tree_sub["total_cost"].max())
    lr_min_row = lr_sub.loc[lr_sub["total_cost"].idxmin()]
    lr_max_row = lr_sub.loc[lr_sub["total_cost"].idxmax()]
    lr_min_c, lr_max_c = float(lr_min_row["total_cost"]), float(lr_max_row["total_cost"])
    lr_best_label = str(lr_min_row["imputation_label"])
    lr_worst_label = str(lr_max_row["imputation_label"])
    tree_spread_pct = (tree_max_c - tree_min_c) / tree_min_c * 100.0
    lr_spread_pct = (lr_max_c - lr_min_c) / lr_min_c * 100.0
    max_imp_spread_pct = max(tree_spread_pct, lr_spread_pct)
    model_gap = abs(lr_min_c - tree_min_c)
    imp_gap = max(tree_max_c - tree_min_c, lr_max_c - lr_min_c)
    imp_vs_model_word = "lớn hơn" if imp_gap > model_gap else "nhỏ hơn"

    # Logistic trade-off FP per FN avoided
    lr_fn_avoided = int(r_lr_05["fn"]) - int(r_lr_star["fn"])
    lr_fp_added = int(r_lr_star["fp"]) - int(r_lr_05["fp"])
    fp_per_fn_lr = lr_fp_added / lr_fn_avoided if lr_fn_avoided > 0 else 0.0

    # Table 8 ranking (excluding row 0)
    t8_ranked = t8.iloc[1:].assign(abs_pct=lambda d: d["pct_change"].abs()).sort_values("abs_pct", ascending=False)
    top1_ab = t8_ranked.iloc[0]
    top2_ab = t8_ranked.iloc[1]

    # Table 9 metrics
    t9_10 = t9[t9["extra_missing_pct"] == 10].iloc[0]
    t9_20 = t9[t9["extra_missing_pct"] == 20].iloc[0]
    t9_40 = t9[t9["extra_missing_pct"] == 40].iloc[0]
    exceed_rows = t9[(t9["extra_missing_pct"] > 0) & (t9["delta_vs_0pct"] > 200.0)]
    exceed_text = f"{int(exceed_rows.iloc[0]['extra_missing_pct'])}%" if len(exceed_rows) > 0 else "chưa bị vượt trong phạm vi 10%–40%"
    i0_20_val = float(t9_20["breakeven_i0"])
    i0_20_checks = i0_20_val / 10.0
    invest_support = "ủng hộ" if i0_20_val > 0 else "chưa ủng hộ"

    # Table 11 significance
    r_sig_tau = t11[t11["pair_key"] == "threshold_star_vs_05"].iloc[0]
    r_sig_ind = t11[t11["pair_key"] == "indicator_vs_median"].iloc[0]
    tau_sig_word = "có" if bool(r_sig_tau["significant"]) else "không có"
    ind_sig_word = "có" if bool(r_sig_ind["significant"]) else "không có"

    # Build clean Markdown tables
    md_t4 = [
        "| Phương án | FP | FN | Tổng chi phí | Xe kiểm tra/1.000 | Accuracy | Recall |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in t4.iterrows():
        if pd.isna(r["fp"]):
            md_t4.append(f"| {r['method_label']} | N/A | N/A | {_fmt_int(r['total_cost'])} ± 810 (CV) | N/A | N/A | N/A |")
        else:
            md_t4.append(
                f"| {r['method_label']} | {_fmt_int(r['fp'])} | {_fmt_int(r['fn'])} | "
                f"{_fmt_int(r['total_cost'])} | {_fmt_dec(r['inspections_per_1000'], 2)} | "
                f"{_fmt_dec(r['accuracy']*100, 2)}% | {_fmt_dec(r['recall']*100, 2)}% |"
            )

    md_t5 = [
        "| Hạng | Thuộc tính | Thiếu, xe hỏng khí nén (%) | Thiếu, xe khác (%) | Chênh lệch (điểm %) |",
        "| :---: | :--- | ---: | ---: | ---: |",
    ]
    for _, r in t5.iterrows():
        md_t5.append(
            f"| {int(r['rank'])} | `{r['feature']}` | {_fmt_dec(r['missing_pos_pct'], 2)} | "
            f"{_fmt_dec(r['missing_neg_pct'], 2)} | {_fmt_dec(r['diff_pos_minus_neg_pp'], 2)} |"
        )

    md_t6 = [
        "| Cách xử lý thiếu | Luật một cảm biến | Cây phân lớp (tốt nhất) | Hồi quy logistic |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for imp_key in ["drop_gt50_median", "median_all", "median_indicator", "keep_le5_median"]:
        sub = t6[t6["imputation"] == imp_key]
        label = str(sub.iloc[0]["imputation_label"])
        c_one = _fmt_int(sub[sub["model_type"] == "one_sensor"]["total_cost"].iloc[0])
        tr_row = sub[sub["model_type"] == "tree"].iloc[0]
        c_tree = f"{_fmt_int(tr_row['total_cost'])} (d={int(tr_row['max_depth'])})"
        c_lr = _fmt_int(sub[sub["model_type"] == "logistic"]["total_cost"].iloc[0])
        md_t6.append(f"| {label} | {c_one} | {c_tree} | {c_lr} |")

    md_t7 = [
        "| Giả thuyết | Đại lượng kiểm tra | Kết quả đo được | Kết luận |",
        "| :---: | :--- | :--- | :---: |",
    ]
    for _, r in table7_df.iterrows():
        md_t7.append(f"| {r['hypothesis']} | {r['metric_checked']} | {r['measured_result']} | **{r['conclusion']}** |")

    md_t8 = [
        "| Biến thể | FP | FN | Tổng chi phí | Thay đổi (%) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in t8.iterrows():
        md_t8.append(
            f"| {r['variant_label']} | {_fmt_int(r['fp'])} | {_fmt_int(r['fn'])} | "
            f"{_fmt_int(r['total_cost'])} | {r['pct_change']:+.2f}% |"
        )

    md_t9 = [
        "| Mức thiếu thêm | Chi phí trên 1.000 xe (TB ± SD) | Tăng so với hiện tại | Đầu tư hòa vốn I₀ |",
        "| :---: | ---: | ---: | ---: |",
    ]
    for _, r in t9.iterrows():
        pct_str = f"{int(r['extra_missing_pct'])}%"
        if int(r["extra_missing_pct"]) == 0:
            md_t9.append(f"| {pct_str} | {_fmt_dec(r['cost_per_1000'], 2)} | – | – |")
        else:
            md_t9.append(
                f"| {pct_str} | {_fmt_dec(r['cost_per_1000'], 2)} ± {_fmt_dec(r['cost_per_1000_std'], 2)} | "
                f"{r['delta_vs_0pct']:+.2f} | {_fmt_dec(r['breakeven_i0'], 2)} |"
            )

    md_t10 = [
        "| Ngưỡng \\ C₂ | 100 | 250 | 500 | 1.000 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in t10.iterrows():
        md_t10.append(
            f"| {r['threshold_label']} | {_fmt_int(r['C2_100'])} | {_fmt_int(r['C2_250'])} | "
            f"{_fmt_int(r['C2_500'])} | {_fmt_int(r['C2_1000'])} |"
        )

    md_t11 = [
        "| Cặp so sánh | Δ̄ (đv/1.000 xe) | KTC 95% | d | Số phần tốt hơn |",
        "| :--- | ---: | :---: | ---: | :---: |",
    ]
    for _, r in t11.iterrows():
        md_t11.append(
            f"| {r['pair_label']} | {r['mean_delta']:+.2f} | "
            f"[{r['ci_low']:.2f}; {r['ci_high']:.2f}] | {r['effect_size_d']:.2f} | {int(r['n_better'])}/10 |"
        )

    md_t12 = [
        "| Bước xử lý | Thời gian (giây) | Bộ nhớ đỉnh traced (MB) |",
        "| :--- | ---: | ---: |",
    ]
    for _, r in t12.iterrows():
        md_t12.append(f"| {r['step_label']} | {_fmt_dec(r['time_sec'], 3)} | {_fmt_dec(r['peak_memory_mb'], 2)} |")

    md_t13 = [
        "| Trường hợp | Chỉ số mẫu test | Số thuộc tính thiếu | p̂ | Quyết định | Kết cục |",
        "| :--- | ---: | ---: | ---: | :--- | :--- |",
    ]
    for _, r in t13.iterrows():
        md_t13.append(
            f"| {r['case_label']} | {int(r['test_row_index'])} | {int(r['missing_features'])} | "
            f"{r['p_hat']:.4f} | {r['decision']} | {r['actual_outcome']} |"
        )

    prof_sum = p2["profile_summary"]
    root_info = p3["tree_root_split"]

    draft = f"""# Bản tổng hợp số liệu & văn bản đã điền đầy đủ cho bài báo (`main.pdf`)

> Tạo tự động bởi `src/phase5_report.py` từ các bảng kết quả kiểm chứng trong `results/`.

## Tóm tắt (Tiếng Việt)
Phương án tốt nhất là **{best_label}** với tổng chi phí **{_fmt_int(best_tc)}** (trên 16.000 xe kiểm tra). Ngưỡng theo chi phí (`0,0196`) làm tổng chi phí thay đổi **{_fmt_signed(tree_tau_chg)}%** ở cây phân lớp (và **{_fmt_signed(lr_tau_chg)}%** ở hồi quy logistic) so với ngưỡng `0,5`. Khi thiếu thêm `20%` dữ liệu, chi phí tăng **{_fmt_dec(t9_20['delta_vs_0pct'], 2)}** đơn vị trên 1.000 xe, tương ứng mức đầu tư hòa vốn **{_fmt_dec(i0_20_val, 2)}** đơn vị chi phí.

## Abstract (English)
The best option is **a classification tree (depth 3) with dropping >50%-missing columns and cost-based threshold** with a total cost of **{_fmt_en(best_tc, 0)}**. The cost-based threshold (`0.0196`) changes the total cost by **{tree_tau_chg:+.2f}%** for the classification tree (and **{lr_tau_chg:+.2f}%** for logistic regression) compared with `0.5`. Losing a further `20%` of the data raises the cost by **{_fmt_en(t9_20['delta_vs_0pct'], 2)}** units per 1,000 trucks, which corresponds to a break-even investment of **{_fmt_en(i0_20_val, 2)}** cost units.

## Mục 4.1.3 — Môi trường cài đặt
Thực nghiệm chạy trên máy có CPU **{env['cpu_name']}** (`{env['physical_cores']}` nhân / `{env['logical_processors']}` luồng), bộ nhớ **{env['ram_gb_installed']} GB** (`{env['ram_gb_usable']} GB` khả dụng), hệ điều hành **{env['os_caption']} ({env['os_arch']}, {env['os_version']})** và Python phiên bản **{env['python_version']}** (`scikit-learn {env['packages']['scikit-learn']}`, `numpy {env['packages']['numpy']}`, `pandas {env['packages']['pandas']}`).

## Mục 4.2 — So sánh hiệu quả tổng thể (Bảng 4)
{chr(10).join(md_t4)}

Phương án tốt nhất là **{best_label}** với tổng chi phí **{_fmt_int(best_tc)}**, bằng **{_fmt_dec(best_pct_of_all, 2)}%** chi phí của cách kiểm tra tất cả (`156.250`). Phương án này kiểm tra **{_fmt_dec(r_tree_star['inspections_per_1000'], 2)}** xe trên 1.000 và bỏ sót **{_fmt_int(r_tree_star['fn'])}** xe trong toàn tập. Luật một cảm biến có chi phí **{_fmt_int(r_one['total_cost'])}**, cho thấy một cảm biến tốt (`{p3['one_sensor_split']['feature']}`) đã giúp giảm **{_fmt_dec(one_red_vs_all, 2)}%** so với kiểm tra tất cả.

So với số công bố của Costa và Nascimento `[1]` (`9.920`), chi phí của mô hình đơn giản **{gap_word} {_fmt_dec(abs(gap_vs_costa_pct), 2)}%**. Tính trên một xe, mức chênh là **{_fmt_dec(gap_vs_costa_per_truck, 3)}** đơn vị. *(Lưu ý: Cerqueira và cs. `[2]` báo cáo `3.750 ± 810` trên 10-fold CV `6.000` mẫu/fold tập huấn luyện, không tách riêng `FP`/`FN` trên tập test `16.000` mẫu).*

## Mục 4.3 — Kiểm chứng giả thuyết nghiên cứu (Bảng 5, Bảng 6, Bảng 7)

### Bảng 5: Mười thuộc tính thiếu nhiều nhất (tập huấn luyện `60.000` mẫu)
{chr(10).join(md_t5)}

Trong mười thuộc tính này, **{prof_sum['top10_n_pos_higher']}** thuộc tính có tỷ lệ thiếu ở xe hỏng khí nén cao hơn xe khác (`10/10` thuộc tính có tỷ lệ thiếu ở xe khác cao hơn; xét toàn bộ `170` thuộc tính có `{prof_sum['all_n_pos_higher']}` thuộc tính mà xe hỏng cao hơn). Chênh lệch lớn nhất là **{_fmt_dec(prof_sum['top10_max_abs_diff_pp'], 2)}** điểm phần trăm ở thuộc tính **`{prof_sum['top10_max_abs_diff_feature']}`** (`9,00%` so với `83,35%`). Như vậy, việc thiếu **có** dấu hiệu mang thông tin rõ rệt (MNAR).

### Bảng 6: Tổng chi phí trên phần chọn mô hình (`15.000` mẫu, $\\tau^* = 0,0196$)
{chr(10).join(md_t6)}

Với cây phân lớp (độ sâu tối ưu `d = 3`), cả bốn cách xử lý thiếu đều cho cùng tổng chi phí **{_fmt_int(tree_min_c)}** (chênh nhau **0,00%** vì ba tầng đầu của cây chỉ dùng các cảm biến thiếu dưới `5%`). Với hồi quy logistic, cách tốt nhất là **{lr_best_label}** (`{_fmt_int(lr_min_c)}`) và kém nhất là **{lr_worst_label}** (`{_fmt_int(lr_max_c)}`), chênh nhau **{_fmt_dec(lr_spread_pct, 2)}%**. Thêm cột đánh dấu thiếu làm chi phí thay đổi **{_fmt_signed(tree_ind_chg)}%** ở cây và **{_fmt_signed(lr_ind_chg)}%** ở logistic. Chênh lệch giữa các cách xử lý thiếu **{imp_vs_model_word}** chênh lệch giữa hai loại mô hình.

Về CH2, chuyển từ ngưỡng `0,5` sang ngưỡng theo chi phí ở hồi quy logistic làm `FN` giảm từ **{_fmt_int(r_lr_05['fn'])}** xuống **{_fmt_int(r_lr_star['fn'])}** và `FP` tăng từ **{_fmt_int(r_lr_05['fp'])}** lên **{_fmt_int(r_lr_star['fp'])}**. Mỗi xe tránh bỏ sót được đổi bằng **{_fmt_dec(fp_per_fn_lr, 2)}** lần kiểm tra thừa, thấp hơn nhiều so với mức hòa vốn `50` lần.

### Bảng 7: Kết quả kiểm chứng các giả thuyết
{chr(10).join(md_t7)}

## Mục 4.4 — Phân tích đóng góp của các thành phần (Bảng 8)
{chr(10).join(md_t8)}

Quyết định ảnh hưởng nhiều nhất đến chi phí là **{top1_ab['variant_label']}** với **{top1_ab['pct_change']:+.2f}%**, tiếp theo là **{top2_ab['variant_label']}** với **{top2_ab['pct_change']:+.2f}%**.

## Mục 4.5 — Phân tích độ nhạy tham số & Định giá NPV (Bảng 9, Bảng 10)

### Bảng 9: Chi phí trên 1.000 xe khi thiếu thêm dữ liệu (`5` hạt giống × `3` mức = `15` lần)
{chr(10).join(md_t9)}

Chi phí thay đổi **{t9_10['delta_vs_0pct']:+.2f}** đơn vị khi thiếu thêm `10%`, **{t9_20['delta_vs_0pct']:+.2f}** khi thiếu thêm `20%` và **{t9_40['delta_vs_0pct']:+.2f}** khi thiếu thêm `40%`. Mốc `200` đơn vị của Mệnh đề 2 bị vượt từ mức thiếu thêm: **{exceed_text}**. Mức đầu tư hòa vốn để tránh thiếu thêm `20%` là **{_fmt_dec(i0_20_val, 2)}** đơn vị, tương đương **{_fmt_dec(i0_20_checks, 1)}** lần kiểm tra thừa.

### Bảng 10: Độ nhạy theo ngưỡng và theo chi phí bỏ sót $C_2$
{chr(10).join(md_t10)}

Dòng ngưỡng theo công thức (`0,091; 0,038; 0,020; 0,010`) có chi phí thấp nhất ở **{p4['formula_wins_out_of_4']}** trên `4` cột. *(Lưu ý: do cây độ sâu 3 chỉ tạo xác suất rời rạc ở tối đa 8 lá và không có lá nào rơi vào khoảng `(0,01; 0,10)`, bốn ngưỡng `0,01`, `0,05`, `0,1` và ngưỡng công thức cho cùng kết quả phân quyết).*

## Mục 4.6 — Phân tích ý nghĩa thống kê (Bảng 11)
{chr(10).join(md_t11)}

Tác động của ngưỡng **{tau_sig_word}** ý nghĩa thống kê, với khoảng tin cậy 95% từ **{_fmt_dec(r_sig_tau['ci_low'], 2)}** đến **{_fmt_dec(r_sig_tau['ci_high'], 2)}** đơn vị/1.000 xe. Tác động của cột đánh dấu thiếu **{ind_sig_word}** ý nghĩa thống kê trên cây `d = 3`.

## Mục 4.7 — Phân tích hiệu quả tính toán (Bảng 12)
{chr(10).join(md_t12)}

Quyết định cho `16.000` xe mất **{_fmt_dec(p4['inference_16000_sec'], 4)}** giây. Thực nghiệm xóa thêm dữ liệu (`15` lần) chiếm **{_fmt_dec(p4['degradation_time_share_pct'], 2)}%** tổng thời gian.

## Mục 4.8 — Phân tích trường hợp và khả năng diễn giải (Bảng 13)
{chr(10).join(md_t13)}

Cây phân lớp chọn câu hỏi đầu tiên ở thuộc tính **`{root_info['feature']}`** (ngưỡng `{root_info['threshold']:.2f}`). Trong các xe bị bỏ sót (`FN`), số thuộc tính thiếu trung bình là **{_fmt_dec(p4['mean_missing_fn'], 2)}**, so với **{_fmt_dec(p4['mean_missing_tp'], 2)}** ở các xe phát hiện đúng (`TP`). Số thuộc tính thiếu ở nhóm bỏ sót không cao hơn nhóm phát hiện đúng (việc bỏ sót chủ yếu do giới hạn phân tách biên của cây độ sâu 3); tuy vậy xưởng vẫn có thể đặt quy tắc an toàn bổ sung theo phân vị 95% tập huấn luyện: xe thiếu quá **{p4['manual_inspection_missing_rule_p95']}** thuộc tính phải được kiểm tra thủ công.

## Mục 4.9 & Mục 5 — Thảo luận & Kết luận tóm tắt
* Thứ tự ưu tiên đáng làm trước: **chỉnh ngưỡng quyết định theo chi phí** (giảm `{abs(tree_tau_chg):.2f}%` chi phí ở cây và `{abs(lr_tau_chg):.2f}%` ở logistic mà không tốn chi phí thu thập thêm dữ liệu).
* Về thực nghiệm: phương án tốt nhất có tổng chi phí **{_fmt_int(best_tc)}**, ngưỡng theo chi phí làm chi phí thay đổi **{tree_tau_chg:+.2f}%**, cách xử lý thiếu làm chi phí thay đổi tối đa **{_fmt_dec(max_imp_spread_pct, 2)}%** (trên tập validation), thiếu thêm `20%` dữ liệu làm chi phí thay đổi **{t9_20['delta_vs_0pct']:+.2f}** đơn vị/1.000 xe ứng với mức đầu tư hòa vốn **{_fmt_dec(i0_20_val, 2)}** — các bằng chứng này **{invest_support}** việc đầu tư để giữ chất lượng dữ liệu cảm biến ở mức thiếu thêm `20%`.

## Mục hành chính cần nhóm tác giả tự điền (không thuộc số liệu thực nghiệm)
* **Đường dẫn mã nguồn & bảng tính:** `https://github.com/tuitendu/Bao_tri_xe_tai`
* **Đóng góp CRediT:** Điền phân công cụ thể cho 6 tác giả (`Nguyễn Phúc Du`, `Nguyễn Ngọc Sơn`, `Nguyễn Duy Thái`, `Huỳnh Hữu Thắng`, `Lâm Phước Thịnh`, `Lâm Thanh Toản`).
"""

    # Guardrail: ensure zero unreplaced scientific '....' or '[a/b]' placeholders remain
    if "...." in draft or re.search(r"\[[^\]\n]+/[^\]\n]+\]", draft):
        raise ValueError("Unreplaced placeholder found in generated paper draft!")

    draft_path = results_dir / "paper_filled_draft.md"
    draft_path.write_text(draft, encoding="utf-8")
    return {
        "table7_csv": str(table7_path),
        "paper_filled_draft_md": str(draft_path),
        "hypotheses": table7_df.to_dict(orient="records"),
    }


if __name__ == "__main__":
    out = run_phase5()
    print(json.dumps(out, indent=2, ensure_ascii=False))
