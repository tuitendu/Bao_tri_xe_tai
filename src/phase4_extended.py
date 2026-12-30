"""Phase 4: Data degradation & NPV (Table 9), sensitivity (Table 10), 10-split stats
(Table 11), compute benchmarks (Table 12), and case studies (Table 13).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import tracemalloc

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import (
    COST_FP,
    COST_THRESHOLD,
    DEGRADATION_RATES,
    DEGRADATION_SEEDS,
    FIGURES_DIR,
    LOGISTIC_TOP_K,
    N_STAT_SPLITS,
    RANDOM_SEED,
    RESULTS_DIR,
    SENSITIVITY_C2_VALUES,
    SENSITIVITY_THRESHOLDS,
    TEST_CLEAN_PATH,
    TRAIN_CLEAN_PATH,
)
from src.metrics import (
    compute_breakeven_i0,
    compute_classification_metrics,
    compute_total_cost,
    cost_threshold,
    paired_split_stats,
    predict_with_threshold,
)
from src.phase2_validation import compute_missing_profile
from src.pipeline import (
    ImputationMethod,
    MissingDataPreprocessor,
    fit_model_pipeline,
    load_clean_dataset,
)


def mask_extra_missing(X: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Randomly mask ``rate`` fraction of currently observed (non-NaN) entries."""
    X_deg = X.copy()
    observed = ~np.isnan(X_deg)
    drop_mask = observed & (rng.random(X_deg.shape) < rate)
    X_deg[drop_mask] = np.nan
    return X_deg


def _measure_step(fn) -> tuple[object, float, float]:
    """Run ``fn()`` and return (result, elapsed_seconds, peak_traced_mb)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    res = fn()
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return res, float(elapsed), float(peak_bytes / (1024**2))


def plot_degradation_npv(table9_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot Fig 4.1: Extra missingness cost increase & break-even I0 vs 200-unit cutoff."""
    rates = table9_df["extra_missing_pct"].to_numpy(dtype=np.float64)
    costs = table9_df["cost_per_1000"].to_numpy(dtype=np.float64)
    deltas = table9_df["delta_vs_0pct"].fillna(0.0).to_numpy(dtype=np.float64)
    i0_vals = table9_df["breakeven_i0"].fillna(0.0).to_numpy(dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=200, layout="constrained")

    # Panel A: Cost per 1,000 trucks and delta vs Proposition 2 (200-unit threshold)
    ax = axes[0]
    ax.plot(rates, deltas, marker="o", linewidth=2.2, color="#1F4E78", label="Tăng chi phí (TC_x − TC_0)")
    ax.axhline(200.0, color="#C0392B", linestyle="--", linewidth=1.5, label="Mốc hòa vốn Mệnh đề 2 (200 đv/1.000 xe)")
    for r, d, c in zip(rates, deltas, costs):
        ax.annotate(f"+{d:.1f}\n(TC={c:.1f})", (r, d), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.3)
    ax.set_xticks(rates)
    ax.set_xticklabels([f"{int(r)}%" for r in rates])
    ax.set_xlabel("Tỷ lệ dữ liệu bị xóa thêm (%)")
    ax.set_ylabel("Chi phí tăng thêm trên 1.000 xe")
    ax.set_title("A. Thiệt hại tăng thêm theo mức thiếu dữ liệu")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.3)

    # Panel B: Break-even I_0 (5-year NPV = 0)
    ax2 = axes[1]
    sub = table9_df[table9_df["extra_missing_pct"] > 0]
    r_sub = sub["extra_missing_pct"].to_numpy(dtype=np.float64)
    i0_sub = sub["breakeven_i0"].to_numpy(dtype=np.float64)
    bar_colors = ["#2E7D32" if v > 0 else "#C0392B" for v in i0_sub]
    bars = ax2.bar([f"{int(r)}%" for r in r_sub], i0_sub, color=bar_colors, width=0.52)
    ax2.axhline(0.0, color="#222222", linewidth=1.0)
    for bar, v in zip(bars, i0_sub):
        va = "bottom" if v >= 0 else "top"
        dy = max(abs(i0_sub).max(), 1000.0) * 0.03 * (1 if v >= 0 else -1)
        ax2.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v:,.0f}", ha="center", va=va, fontsize=8.8, fontweight="bold")
    ax2.set_xlabel("Mức thiếu thêm tránh được (%)")
    ax2.set_ylabel("Mức đầu tư hòa vốn I₀ (đơn vị chi phí)")
    ax2.set_title("B. Mức đầu tư hòa vốn I₀ (NPV = 0, 5 năm, r = 10%)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Hình 4.1: Tác động xóa thêm dữ liệu và định giá hòa vốn NPV (Bảng 9)", fontsize=11.5, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_sensitivity_c2_tau(table10_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot Fig 4.2: Total cost sensitivity across C2 and thresholds (Table 10)."""
    c2_cols = [f"C2_{int(c2)}" for c2 in SENSITIVITY_C2_VALUES]
    x = np.arange(len(SENSITIVITY_C2_VALUES))

    fig, ax = plt.subplots(figsize=(9.8, 5.0), dpi=200, layout="constrained")
    styles = [
        ("tau_0.01", "Ngưỡng 0,01", "--", "s", "#5C8AB8"),
        ("tau_0.05", "Ngưỡng 0,05", "--", "^", "#E67E22"),
        ("tau_0.10", "Ngưỡng 0,10", ":", "v", "#8E44AD"),
        ("tau_0.50", "Ngưỡng 0,50", "-.", "x", "#C0392B"),
        ("tau_formula", "Ngưỡng công thức τ*", "-", "o", "#1B5E20"),
    ]
    for key, label, ls, mk, color in styles:
        row = table10_df[table10_df["threshold_key"] == key].iloc[0]
        vals = [float(row[c]) for c in c2_cols]
        lw = 2.6 if key == "tau_formula" else 1.5
        ax.plot(x, vals, linestyle=ls, marker=mk, linewidth=lw, color=color, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels([f"C₂ = {int(c2)}\n(τ*={cost_threshold(COST_FP, c2):.3f})" for c2 in SENSITIVITY_C2_VALUES])
    ax.set_ylabel("Tổng chi phí trên 16.000 xe")
    ax.set_title("Hình 4.2: Độ nhạy tổng chi phí theo C₂ và ngưỡng quyết định (Bảng 10)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_ci95_splits(table11_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot Fig 4.3: 95% confidence intervals of paired cost reduction across 10 test splits."""
    df_plot = table11_df.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    means = df_plot["mean_delta"].to_numpy(dtype=np.float64)
    lows = df_plot["ci_low"].to_numpy(dtype=np.float64)
    highs = df_plot["ci_high"].to_numpy(dtype=np.float64)
    errs = np.vstack([means - lows, highs - means])

    fig, ax = plt.subplots(figsize=(10.2, 4.6), dpi=200, layout="constrained")
    ax.axvline(0.0, color="#C0392B", linestyle="--", linewidth=1.3, label="Không khác biệt (Δ = 0)")
    for i, row in df_plot.iterrows():
        color = "#1F4E78" if bool(row["significant"]) else "#7F8C8D"
        ax.errorbar(
            means[i],
            y_pos[i],
            xerr=[[errs[0, i]], [errs[1, i]]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.0,
            capsize=5,
            markersize=7,
        )
        ax.text(
            highs[i] + max(float(np.max(np.abs(highs))), 50.0) * 0.03,
            y_pos[i],
            f"Δ̄={means[i]:+.1f} [{lows[i]:.1f}, {highs[i]:.1f}] (d={row['effect_size_d']:.2f})",
            va="center",
            ha="left",
            fontsize=8.3,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["pair_label"], fontsize=9.2)
    ax.set_xlabel("Mức giảm chi phí trên 1.000 xe (Δ > 0: phương án đề xuất tốt hơn)")
    ax.set_title("Hình 4.3: Khoảng tin cậy 95% chênh lệch chi phí trên 10 phần tập kiểm tra (Bảng 11)", fontsize=10.8, fontweight="bold")
    span = max(float(np.max(np.abs(highs - lows))), 200.0)
    ax.set_xlim(min(-100.0, float(lows.min()) - span * 0.15), float(highs.max()) + span * 0.55)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def run_phase4(
    train_path: Path = TRAIN_CLEAN_PATH,
    test_path: Path = TEST_CLEAN_PATH,
    phase3_summary_path: Path = RESULTS_DIR / "phase3_summary.json",
    predictions_path: Path = RESULTS_DIR / "test_predictions.npz",
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict:
    """Execute full Phase 4 (Tables 9–13 and Figures 4.1–4.3)."""
    p3 = json.loads(phase3_summary_path.read_text(encoding="utf-8"))
    best_cfg = p3["selected_best_from_phase2"]
    best_imp: ImputationMethod = best_cfg["imputation"]
    best_depth: int = int(best_cfg["max_depth"])
    tc_0_per_1k = float(best_cfg["test_cost_per_1000"])

    X_train, y_train, feature_names = load_clean_dataset(train_path)
    X_test, y_test, _ = load_clean_dataset(test_path)
    preds = np.load(predictions_path)

    prob_one = preds["prob_one_sensor"]
    prob_tree = preds["prob_tree_best"]
    prob_tree_med = preds["prob_tree_median_all"]
    prob_tree_ind = preds["prob_tree_median_indicator"]
    prob_lr = preds["prob_logistic_best"]

    # =========================================================================
    # Task 4.1: Extra missingness (10%, 20%, 40% x 5 seeds = 15 runs) & NPV
    # =========================================================================
    def _run_degradation_15() -> tuple[list[dict], list[dict]]:
        run_details: list[dict] = []
        summary_rows: list[dict] = [
            {
                "extra_missing_pct": 0,
                "cost_per_1000": tc_0_per_1k,
                "cost_per_1000_std": 0.0,
                "delta_vs_0pct": np.nan,
                "breakeven_i0": np.nan,
            }
        ]
        for rate in DEGRADATION_RATES:
            costs_1k: list[float] = []
            for seed in DEGRADATION_SEEDS:
                rng = np.random.default_rng(seed)
                X_tr_deg = mask_extra_missing(X_train, rate, rng)
                X_te_deg = mask_extra_missing(X_test, rate, rng)
                pipe = fit_model_pipeline(
                    X_tr_deg,
                    y_train,
                    feature_names,
                    imputation=best_imp,
                    model_type="tree",
                    max_depth=best_depth,
                    random_state=RANDOM_SEED,
                )
                prob_deg = pipe.predict_failure_proba(X_te_deg)
                m_deg = compute_classification_metrics(y_test, predict_with_threshold(prob_deg, COST_THRESHOLD))
                costs_1k.append(float(m_deg["cost_per_1000"]))
                run_details.append(
                    {
                        "extra_missing_pct": int(round(rate * 100)),
                        "seed": int(seed),
                        "fp": int(m_deg["fp"]),
                        "fn": int(m_deg["fn"]),
                        "total_cost": float(m_deg["total_cost"]),
                        "cost_per_1000": float(m_deg["cost_per_1000"]),
                    }
                )
            mean_c = float(np.mean(costs_1k))
            std_c = float(np.std(costs_1k, ddof=1))
            delta = mean_c - tc_0_per_1k
            i0 = compute_breakeven_i0(mean_c, tc_0_per_1k)
            summary_rows.append(
                {
                    "extra_missing_pct": int(round(rate * 100)),
                    "cost_per_1000": mean_c,
                    "cost_per_1000_std": std_c,
                    "delta_vs_0pct": delta,
                    "breakeven_i0": i0,
                }
            )
        return summary_rows, run_details

    (table9_rows, degradation_details), deg_time_sec, deg_peak_mb = _measure_step(_run_degradation_15)
    table9_df = pd.DataFrame(table9_rows)
    table9_path = results_dir / "table9_degradation_npv.csv"
    table9_df.to_csv(table9_path, index=False, encoding="utf-8")
    pd.DataFrame(degradation_details).to_csv(results_dir / "phase4_degradation_15runs.csv", index=False, encoding="utf-8")

    # =========================================================================
    # Task 4.2: Sensitivity across C2 in {100, 250, 500, 1000} and thresholds
    # =========================================================================
    table10_rows: list[dict] = []
    for tau in SENSITIVITY_THRESHOLDS:
        rec: dict = {"threshold_key": f"tau_{tau:.2f}", "threshold_label": f"Ngưỡng {tau:g}"}
        for c2 in SENSITIVITY_C2_VALUES:
            yp = predict_with_threshold(prob_tree, tau)
            rec[f"C2_{int(c2)}"] = compute_total_cost(y_test, yp, c1=COST_FP, c2=c2)
        table10_rows.append(rec)

    rec_formula: dict = {"threshold_key": "tau_formula", "threshold_label": "Ngưỡng theo công thức"}
    for c2 in SENSITIVITY_C2_VALUES:
        tau_star = cost_threshold(COST_FP, c2)
        yp = predict_with_threshold(prob_tree, tau_star)
        rec_formula[f"C2_{int(c2)}"] = compute_total_cost(y_test, yp, c1=COST_FP, c2=c2)
    table10_rows.append(rec_formula)

    table10_df = pd.DataFrame(table10_rows)
    table10_path = results_dir / "table10_sensitivity.csv"
    table10_df.to_csv(table10_path, index=False, encoding="utf-8")

    formula_wins = 0
    for c2 in SENSITIVITY_C2_VALUES:
        col = f"C2_{int(c2)}"
        min_val = float(table10_df[col].min())
        formula_val = float(table10_df.loc[table10_df["threshold_key"] == "tau_formula", col].iloc[0])
        if formula_val <= min_val + 1e-9:
            formula_wins += 1

    # =========================================================================
    # Task 4.3: Statistical significance across 10 stratified splits of test set
    # =========================================================================
    skf = StratifiedKFold(n_splits=N_STAT_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    split_indices = [test_idx for _, test_idx in skf.split(np.zeros(len(y_test)), y_test)]

    def _split_costs_per_1k(y_pred: np.ndarray) -> np.ndarray:
        vals = []
        for idx in split_indices:
            tc = compute_total_cost(y_test[idx], y_pred[idx])
            vals.append(tc / len(idx) * 1000.0)
        return np.asarray(vals, dtype=np.float64)

    pred_tree_star = predict_with_threshold(prob_tree, COST_THRESHOLD)
    pred_tree_05 = predict_with_threshold(prob_tree, 0.5)
    pred_tree_med = predict_with_threshold(prob_tree_med, COST_THRESHOLD)
    pred_tree_ind = predict_with_threshold(prob_tree_ind, COST_THRESHOLD)
    pred_lr_star = predict_with_threshold(prob_lr, COST_THRESHOLD)
    pred_one_star = predict_with_threshold(prob_one, COST_THRESHOLD)

    pairs = [
        ("threshold_star_vs_05", "Ngưỡng τ* và ngưỡng 0,5", pred_tree_05, pred_tree_star),
        ("indicator_vs_median", "Có và không có cột đánh dấu", pred_tree_med, pred_tree_ind),
        ("tree_vs_logistic", "Cây và logistic", pred_lr_star, pred_tree_star),
        ("best_vs_one_sensor", "Phương án tốt nhất và luật một cảm biến", pred_one_star, pred_tree_star),
    ]
    table11_rows: list[dict] = []
    for pkey, plabel, base_pred, cand_pred in pairs:
        st = paired_split_stats(_split_costs_per_1k(base_pred), _split_costs_per_1k(cand_pred))
        table11_rows.append({"pair_key": pkey, "pair_label": plabel, **st})

    table11_df = pd.DataFrame(table11_rows)
    table11_path = results_dir / "table11_stats_significance.csv"
    table11_df.to_csv(table11_path, index=False, encoding="utf-8")

    # =========================================================================
    # Task 4.4A: Compute time & peak memory benchmark (Table 12)
    # =========================================================================
    _, prof_sec, prof_mb = _measure_step(lambda: compute_missing_profile(X_train, y_train, feature_names, top_n=10))
    (prep_bench, X_tr_imp), imp_sec, imp_mb = _measure_step(
        lambda: (p := MissingDataPreprocessor(best_imp), p.fit_transform(X_train, feature_names=feature_names))
    )
    tree_bench, tree_sec, tree_mb = _measure_step(
        lambda: fit_model_pipeline(
            X_train, y_train, feature_names, imputation=best_imp, model_type="tree", max_depth=best_depth, random_state=RANDOM_SEED
        )
    )
    lr_best_imp: ImputationMethod = p3.get("logistic_best_imputation", "median_indicator")
    _, lr_sec, lr_mb = _measure_step(
        lambda: fit_model_pipeline(
            X_train, y_train, feature_names, imputation=lr_best_imp, model_type="logistic", top_k=LOGISTIC_TOP_K, random_state=RANDOM_SEED
        )
    )
    _, inf_sec, inf_mb = _measure_step(
        lambda: predict_with_threshold(tree_bench.predict_failure_proba(X_test), COST_THRESHOLD)
    )

    table12_rows = [
        {"step_key": "profiling", "step_label": "Lập hồ sơ chất lượng", "time_sec": prof_sec, "peak_memory_mb": prof_mb},
        {"step_key": "imputation_one", "step_label": "Xử lý thiếu, một cách", "time_sec": imp_sec, "peak_memory_mb": imp_mb},
        {"step_key": "train_tree", "step_label": "Huấn luyện cây phân lớp", "time_sec": tree_sec, "peak_memory_mb": tree_mb},
        {"step_key": "train_logistic", "step_label": "Huấn luyện hồi quy logistic", "time_sec": lr_sec, "peak_memory_mb": lr_mb},
        {"step_key": "degradation_15", "step_label": "Thực nghiệm xóa thêm dữ liệu, 15 lần", "time_sec": deg_time_sec, "peak_memory_mb": deg_peak_mb},
    ]
    table12_df = pd.DataFrame(table12_rows)
    table12_path = results_dir / "table12_compute_cost.csv"
    table12_df.to_csv(table12_path, index=False, encoding="utf-8")

    # =========================================================================
    # Task 4.4B: Case studies & interpretability (Table 13)
    # =========================================================================
    row_miss_test = np.isnan(X_test).sum(axis=1)
    tp_idx = np.flatnonzero((y_test == 1) & (pred_tree_star == 1))
    fp_idx = np.flatnonzero((y_test == 0) & (pred_tree_star == 1))
    fn_idx = np.flatnonzero((y_test == 1) & (pred_tree_star == 0))

    mean_miss_tp = float(np.mean(row_miss_test[tp_idx])) if len(tp_idx) > 0 else 0.0
    mean_miss_fn = float(np.mean(row_miss_test[fn_idx])) if len(fn_idx) > 0 else 0.0
    p95_miss_train = float(np.percentile(np.isnan(X_train).sum(axis=1), 95))

    def _pick_representative(indices: np.ndarray, prefer_high_miss: bool = False) -> int:
        if prefer_high_miss:
            order = indices[np.argsort(-row_miss_test[indices], kind="stable")]
            return int(order[min(len(order) // 4, len(order) - 1)])
        med_miss = float(np.median(row_miss_test[indices]))
        best_pos = int(np.argmin(np.abs(row_miss_test[indices] - med_miss)))
        return int(indices[best_pos])

    cases = [
        ("TP", "Phát hiện đúng", _pick_representative(tp_idx), "Kiểm tra", "Hỏng khí nén"),
        ("FP", "Kiểm tra thừa", _pick_representative(fp_idx), "Kiểm tra", "Không hỏng khí nén"),
        ("FN", "Bỏ sót", _pick_representative(fn_idx, prefer_high_miss=True), "Không kiểm tra", "Hỏng khí nén"),
    ]
    table13_rows = [
        {
            "case_type": ctype,
            "case_label": clabel,
            "test_row_index": idx,
            "missing_features": int(row_miss_test[idx]),
            "p_hat": float(prob_tree[idx]),
            "decision": dec,
            "actual_outcome": actual,
        }
        for ctype, clabel, idx, dec, actual in cases
    ]
    table13_df = pd.DataFrame(table13_rows)
    table13_path = results_dir / "table13_case_studies.csv"
    table13_df.to_csv(table13_path, index=False, encoding="utf-8")

    # Figures 4.1 - 4.3
    fig4_1_path = plot_degradation_npv(table9_df, figures_dir / "fig4_1_degradation_npv.png")
    fig4_2_path = plot_sensitivity_c2_tau(table10_df, figures_dir / "fig4_2_sensitivity_c2_tau.png")
    fig4_3_path = plot_ci95_splits(table11_df, figures_dir / "fig4_3_ci95_splits.png")

    total_bench_sec = float(table12_df["time_sec"].sum())
    summary = {
        "formula_wins_out_of_4": int(formula_wins),
        "inference_16000_sec": float(inf_sec),
        "inference_16000_peak_mb": float(inf_mb),
        "degradation_time_share_pct": float(deg_time_sec / total_bench_sec * 100.0) if total_bench_sec > 0 else 0.0,
        "mean_missing_tp": mean_miss_tp,
        "mean_missing_fn": mean_miss_fn,
        "manual_inspection_missing_rule_p95": int(round(p95_miss_train)),
        "artifacts": {
            "table9_csv": str(table9_path),
            "table10_csv": str(table10_path),
            "table11_csv": str(table11_path),
            "table12_csv": str(table12_path),
            "table13_csv": str(table13_path),
            "fig4_1": str(fig4_1_path),
            "fig4_2": str(fig4_2_path),
            "fig4_3": str(fig4_3_path),
        },
    }
    (results_dir / "phase4_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = run_phase4()
    print(json.dumps(out, indent=2, ensure_ascii=False))
