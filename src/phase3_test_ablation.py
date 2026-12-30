"""Phase 3: Single hold-out test evaluation (Table 4) and ablation study (Table 8).

Refits models selected in Phase 2 on 100% of the training set (60,000 rows),
evaluates once on the 16,000-row test set, and saves predicted probabilities to
``results/test_predictions.npz`` for exact reuse across Phase 4 tables.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.baselines import PUBLISHED_BASELINES, TEST_SET_POSITIVES, TEST_SET_SIZE
from src.config import (
    COST_THRESHOLD,
    FIGURES_DIR,
    LOGISTIC_TOP_K,
    RANDOM_SEED,
    RESULTS_DIR,
    TEST_CLEAN_PATH,
    TRAIN_CLEAN_PATH,
)
from src.metrics import compute_classification_metrics, predict_with_threshold
from src.pipeline import (
    IMPUTATION_LABELS,
    ImputationMethod,
    fit_model_pipeline,
    load_clean_dataset,
)


def plot_test_cost_comparison(table4_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot Fig 3.1: Total cost on 16,000 test trucks across methods and baselines."""
    plot_df = table4_df[table4_df["method_key"] != "cerqueira_2016_cv"].copy()
    plot_df = plot_df.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=200, layout="constrained")
    colors = []
    for key in plot_df["method_key"]:
        if key in ("inspect_none", "inspect_all"):
            colors.append("#95A5A6")
        elif key == "costa_2016":
            colors.append("#2E7D32")
        elif "tau_star" in key:
            colors.append("#1F4E78")
        else:
            colors.append("#E67E22")

    y_pos = np.arange(len(plot_df))
    bars = ax.barh(y_pos, plot_df["total_cost"], color=colors, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["method_label"], fontsize=9.2)
    ax.set_xlabel("Tổng chi phí trên tập kiểm tra 16.000 xe (đơn vị chi phí)")
    ax.set_xlim(0, float(plot_df["total_cost"].max()) * 1.18)
    ax.set_title(
        "Hình 3.1: So sánh tổng chi phí trên tập kiểm tra (Bảng 4) — Ngưỡng 0,5 vs. τ* = 0,0196",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, (_, row) in zip(bars, plot_df.iterrows()):
        w = bar.get_width()
        ax.text(
            w + float(plot_df["total_cost"].max()) * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{int(round(w)):,} (FP={int(row['fp'])}, FN={int(row['fn'])})",
            va="center",
            ha="left",
            fontsize=8.3,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_ablation_impact(table8_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot Fig 3.2: Percentage cost change when altering/removing each component."""
    df_plot = table8_df.iloc[1:].iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    pcts = df_plot["pct_change"].to_numpy(dtype=np.float64)
    colors = ["#C0392B" if v > 0 else ("#2E7D32" if v < 0 else "#7F8C8D") for v in pcts]

    fig, ax = plt.subplots(figsize=(10.2, 4.8), dpi=200, layout="constrained")
    bars = ax.barh(y_pos, pcts, color=colors, height=0.58)
    ax.axvline(0.0, color="#222222", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["variant_label"], fontsize=9.2)
    ax.set_xlabel("Thay đổi tổng chi phí so với phương án tốt nhất (%)")
    ax.set_title(
        "Hình 3.2: Phân tích đóng góp từng thành phần thiết kế (Ablation — Bảng 8)",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    span = max(float(np.max(np.abs(pcts))), 10.0)
    ax.set_xlim(min(-10.0, float(pcts.min()) - span * 0.12), float(pcts.max()) + span * 0.22)
    for bar, (_, row) in zip(bars, df_plot.iterrows()):
        val = float(row["pct_change"])
        offset = span * 0.02 if val >= 0 else -span * 0.02
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f}% ({int(round(row['total_cost'])):,})",
            va="center",
            ha=ha,
            fontsize=8.5,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def run_phase3(
    train_path: Path = TRAIN_CLEAN_PATH,
    test_path: Path = TEST_CLEAN_PATH,
    phase2_config_path: Path = RESULTS_DIR / "phase2_best_config.json",
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict:
    """Execute Phase 3: Table 4, Table 8, figures, and saved test probabilities."""
    p2 = json.loads(phase2_config_path.read_text(encoding="utf-8"))["best_config"]
    best_tree_cfg = p2["best_by_model"]["tree"]
    best_lr_cfg = p2["best_by_model"]["logistic"]
    best_one_cfg = p2["best_by_model"]["one_sensor"]

    tree_imp: ImputationMethod = best_tree_cfg["imputation"]
    tree_depth: int = int(best_tree_cfg["max_depth"])
    lr_imp: ImputationMethod = best_lr_cfg["imputation"]
    one_imp: ImputationMethod = best_one_cfg["imputation"]

    X_train, y_train, feature_names = load_clean_dataset(train_path)
    X_test, y_test, _ = load_clean_dataset(test_path)

    # Fit final models on 100% of training data (60,000 rows)
    pipe_one = fit_model_pipeline(
        X_train, y_train, feature_names, imputation=one_imp, model_type="one_sensor", random_state=RANDOM_SEED
    )
    pipe_tree = fit_model_pipeline(
        X_train, y_train, feature_names, imputation=tree_imp, model_type="tree", max_depth=tree_depth, random_state=RANDOM_SEED
    )
    pipe_tree_median = fit_model_pipeline(
        X_train, y_train, feature_names, imputation="median_all", model_type="tree", max_depth=tree_depth, random_state=RANDOM_SEED
    )
    pipe_tree_ind = fit_model_pipeline(
        X_train, y_train, feature_names, imputation="median_indicator", model_type="tree", max_depth=tree_depth, random_state=RANDOM_SEED
    )
    pipe_tree_le5 = fit_model_pipeline(
        X_train, y_train, feature_names, imputation="keep_le5_median", model_type="tree", max_depth=tree_depth, random_state=RANDOM_SEED
    )
    pipe_lr = fit_model_pipeline(
        X_train, y_train, feature_names, imputation=lr_imp, model_type="logistic", top_k=LOGISTIC_TOP_K, indicator_mode="all", random_state=RANDOM_SEED
    )
    pipe_lr_opt_a = fit_model_pipeline(
        X_train, y_train, feature_names, imputation="median_indicator", model_type="logistic", top_k=LOGISTIC_TOP_K, indicator_mode="matched", random_state=RANDOM_SEED
    )
    pipe_lr_10 = fit_model_pipeline(
        X_train, y_train, feature_names, imputation=lr_imp, model_type="logistic", top_k=10, indicator_mode="all", random_state=RANDOM_SEED
    )

    # Predict probabilities ONCE on the 16,000-row hold-out test set
    prob_one = pipe_one.predict_failure_proba(X_test)
    prob_tree = pipe_tree.predict_failure_proba(X_test)
    prob_tree_median = pipe_tree_median.predict_failure_proba(X_test)
    prob_tree_ind = pipe_tree_ind.predict_failure_proba(X_test)
    prob_tree_le5 = pipe_tree_le5.predict_failure_proba(X_test)
    prob_lr = pipe_lr.predict_failure_proba(X_test)
    prob_lr_opt_a = pipe_lr_opt_a.predict_failure_proba(X_test)
    prob_lr_10 = pipe_lr_10.predict_failure_proba(X_test)

    results_dir.mkdir(parents=True, exist_ok=True)
    npz_path = results_dir / "test_predictions.npz"
    np.savez_compressed(
        npz_path,
        y_test=y_test,
        prob_one_sensor=prob_one,
        prob_tree_best=prob_tree,
        prob_tree_median_all=prob_tree_median,
        prob_tree_median_indicator=prob_tree_ind,
        prob_tree_keep_le5=prob_tree_le5,
        prob_logistic_best=prob_lr,
        prob_logistic_opt_a=prob_lr_opt_a,
        prob_logistic_top10=prob_lr_10,
    )

    # --- Table 4: Overall test-set comparison ---
    def _row(key: str, label: str, y_pred: np.ndarray, note: str = "") -> dict:
        m = compute_classification_metrics(y_test, y_pred)
        return {"method_key": key, "method_label": label, **m, "notes": note}

    costa = PUBLISHED_BASELINES["costa_2016"]
    cerq = PUBLISHED_BASELINES["cerqueira_2016_cv"]
    costa_tp = TEST_SET_POSITIVES - int(costa.fn or 0)
    costa_tn = (TEST_SET_SIZE - TEST_SET_POSITIVES) - int(costa.fp or 0)

    table4_rows = [
        _row("inspect_none", "Không kiểm tra xe nào", np.zeros_like(y_test)),
        _row("inspect_all", "Kiểm tra tất cả", np.ones_like(y_test)),
        _row(
            "one_sensor_tau_star",
            f"Luật một cảm biến ({IMPUTATION_LABELS[one_imp]})",
            predict_with_threshold(prob_one, COST_THRESHOLD),
        ),
        _row(
            "tree_05",
            f"Cây (d={tree_depth}), ngưỡng 0,5",
            predict_with_threshold(prob_tree, 0.5),
        ),
        _row(
            "tree_tau_star",
            f"Cây (d={tree_depth}), ngưỡng theo chi phí",
            predict_with_threshold(prob_tree, COST_THRESHOLD),
        ),
        _row(
            "logistic_05",
            "Logistic (20 đặc trưng), ngưỡng 0,5",
            predict_with_threshold(prob_lr, 0.5),
        ),
        _row(
            "logistic_tau_star",
            "Logistic (20 đặc trưng), ngưỡng theo chi phí",
            predict_with_threshold(prob_lr, COST_THRESHOLD),
        ),
        {
            "method_key": "costa_2016",
            "method_label": "Số công bố của [1] (Costa & Nascimento)",
            "n_samples": TEST_SET_SIZE,
            "tp": costa_tp,
            "fp": costa.fp,
            "tn": costa_tn,
            "fn": costa.fn,
            "total_cost": costa.total_cost,
            "cost_per_1000": costa.total_cost / TEST_SET_SIZE * 1000.0,
            "inspections_per_1000": costa.inspections_per_1000,
            "accuracy": (costa_tp + costa_tn) / TEST_SET_SIZE,
            "precision": costa_tp / (costa_tp + int(costa.fp or 0)),
            "recall": costa_tp / TEST_SET_POSITIVES,
            "notes": costa.evaluation_protocol,
        },
        {
            "method_key": "cerqueira_2016_cv",
            "method_label": "Số công bố của [2] (Cerqueira và cs., 10-fold CV)",
            "n_samples": 6000,
            "tp": None,
            "fp": None,
            "tn": None,
            "fn": None,
            "total_cost": cerq.total_cost,
            "cost_per_1000": cerq.total_cost / 6000.0 * 1000.0,
            "inspections_per_1000": None,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "notes": f"10-fold CV trên tập train (6.000 mẫu/fold): {cerq.total_cost:.0f} ± {cerq.std_dev:.0f}; không tách FP/FN trên 16.000 test.",
        },
    ]
    table4_df = pd.DataFrame(table4_rows)
    table4_path = results_dir / "table4_test_results.csv"
    table4_df.to_csv(table4_path, index=False, encoding="utf-8")

    # Sanity check theoretical baselines
    assert table4_df.loc[table4_df["method_key"] == "inspect_none", "total_cost"].iloc[0] == 187500.0
    assert table4_df.loc[table4_df["method_key"] == "inspect_all", "total_cost"].iloc[0] == 156250.0

    # --- Table 8: Ablation study starting from Phase 2 selected best method ---
    best_metrics = compute_classification_metrics(y_test, predict_with_threshold(prob_tree, COST_THRESHOLD))
    best_cost = float(best_metrics["total_cost"])

    def _ablation_row(key: str, label: str, y_pred: np.ndarray) -> dict:
        m = compute_classification_metrics(y_test, y_pred)
        pct = (float(m["total_cost"]) - best_cost) / best_cost * 100.0
        return {
            "variant_key": key,
            "variant_label": label,
            "fp": m["fp"],
            "fn": m["fn"],
            "total_cost": m["total_cost"],
            "cost_per_1000": m["cost_per_1000"],
            "pct_change": pct,
        }

    # Pick worst imputation among the 4 on tree d=3 (for honest reporting)
    imp_candidates = {
        "drop_gt50_median": prob_tree,
        "median_all": prob_tree_median,
        "median_indicator": prob_tree_ind,
        "keep_le5_median": prob_tree_le5,
    }
    worst_imp_key = max(
        imp_candidates,
        key=lambda k: compute_classification_metrics(
            y_test, predict_with_threshold(imp_candidates[k], COST_THRESHOLD)
        )["total_cost"],
    )

    table8_rows = [
        _ablation_row(
            "best_selected",
            f"Phương án tốt nhất (Cây d={tree_depth}, {IMPUTATION_LABELS[tree_imp]}, τ*)",
            predict_with_threshold(prob_tree, COST_THRESHOLD),
        ),
        _ablation_row(
            "no_missing_indicator",
            "Bỏ cột đánh dấu thiếu (Điền trung vị mọi cột)",
            predict_with_threshold(prob_tree_median, COST_THRESHOLD),
        ),
        _ablation_row(
            "threshold_05",
            "Thay ngưỡng chi phí bằng 0,5",
            predict_with_threshold(prob_tree, 0.5),
        ),
        _ablation_row(
            "worst_imputation",
            f"Thay bằng cách xử lý thiếu kém nhất ({IMPUTATION_LABELS[worst_imp_key]})",
            predict_with_threshold(imp_candidates[worst_imp_key], COST_THRESHOLD),
        ),
        _ablation_row(
            "weaker_model_logistic",
            "Thay bằng loại mô hình kém hơn (Logistic 20 đặc trưng)",
            predict_with_threshold(prob_lr, COST_THRESHOLD),
        ),
        _ablation_row(
            "logistic_top10",
            "Logistic dùng 10 thuộc tính thay cho 20",
            predict_with_threshold(prob_lr_10, COST_THRESHOLD),
        ),
    ]
    table8_df = pd.DataFrame(table8_rows)
    table8_path = results_dir / "table8_ablation.csv"
    table8_df.to_csv(table8_path, index=False, encoding="utf-8")

    fig3_1_path = plot_test_cost_comparison(table4_df, figures_dir / "fig3_1_test_cost_comparison.png")
    fig3_2_path = plot_ablation_impact(table8_df, figures_dir / "fig3_2_ablation_impact.png")

    # Root split interpretability of final tree (needed for Section 4.8 / Table 13)
    tree_est = pipe_tree.estimator
    root_feat_idx = int(tree_est.tree_.feature[0])
    root_threshold = float(tree_est.tree_.threshold[0])
    root_feat_name = pipe_tree.preprocessor.output_feature_names_[root_feat_idx]

    one_est = pipe_one.estimator
    one_feat_idx = int(one_est.tree_.feature[0])
    one_feat_name = pipe_one.preprocessor.output_feature_names_[one_feat_idx]
    one_threshold = float(one_est.tree_.threshold[0])

    # Side-by-side Option A vs Option B on Test for Logistic (median_indicator)
    m_lr_a_05 = compute_classification_metrics(y_test, predict_with_threshold(prob_lr_opt_a, 0.5))
    m_lr_a_star = compute_classification_metrics(y_test, predict_with_threshold(prob_lr_opt_a, COST_THRESHOLD))
    m_lr_b_05 = compute_classification_metrics(y_test, predict_with_threshold(prob_lr, 0.5))
    m_lr_b_star = compute_classification_metrics(y_test, predict_with_threshold(prob_lr, COST_THRESHOLD))
    ab_test_df = pd.DataFrame(
        [
            {"variant": "Option A (Top-20 + 19 matched indicators)", "threshold": "0.5", "n_inputs": len(pipe_lr_opt_a.estimator.selected_feature_names_), **m_lr_a_05},
            {"variant": "Option A (Top-20 + 19 matched indicators)", "threshold": "tau*", "n_inputs": len(pipe_lr_opt_a.estimator.selected_feature_names_), **m_lr_a_star},
            {"variant": "Option B (Top-20 + all 169 indicators)", "threshold": "0.5", "n_inputs": len(pipe_lr.estimator.selected_feature_names_), **m_lr_b_05},
            {"variant": "Option B (Top-20 + all 169 indicators)", "threshold": "tau*", "n_inputs": len(pipe_lr.estimator.selected_feature_names_), **m_lr_b_star},
        ]
    )
    ab_test_path = results_dir / "phase3_logistic_indicator_ab.csv"
    ab_test_df.to_csv(ab_test_path, index=False, encoding="utf-8")

    summary = {
        "selected_best_from_phase2": {
            "imputation": tree_imp,
            "imputation_label": IMPUTATION_LABELS[tree_imp],
            "model_type": "tree",
            "max_depth": tree_depth,
            "test_total_cost": best_cost,
            "test_fp": int(best_metrics["fp"]),
            "test_fn": int(best_metrics["fn"]),
            "test_cost_per_1000": float(best_metrics["cost_per_1000"]),
            "test_inspections_per_1000": float(best_metrics["inspections_per_1000"]),
        },
        "tree_root_split": {
            "feature": root_feat_name,
            "threshold": root_threshold,
        },
        "one_sensor_split": {
            "feature": one_feat_name,
            "threshold": one_threshold,
        },
        "logistic_best_imputation": lr_imp,
        "logistic_option_a_test_tau_star": m_lr_a_star,
        "logistic_option_b_test_tau_star": m_lr_b_star,
        "logistic_top20_features": pipe_lr.estimator.selected_feature_names_[:20],
        "logistic_top10_features": pipe_lr_10.estimator.selected_feature_names_[:10],
        "artifacts": {
            "table4_csv": str(table4_path),
            "table8_csv": str(table8_path),
            "ab_test_csv": str(ab_test_path),
            "predictions_npz": str(npz_path),
            "fig3_1": str(fig3_1_path),
            "fig3_2": str(fig3_2_path),
        },
    }
    summary_path = results_dir / "phase3_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = run_phase3()
    print(json.dumps(out["selected_best_from_phase2"], indent=2, ensure_ascii=False))
    print("Tree root split:", out["tree_root_split"])
