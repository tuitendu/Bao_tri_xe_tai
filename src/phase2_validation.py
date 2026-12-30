"""Phase 2: Training data quality profile (Table 5) and 75/25 validation (Table 6).

Strictly operates on ``aps_failure_training_set_clean.csv`` only; the 16,000-row
test set is never loaded or touched during Phase 2.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    COST_THRESHOLD,
    FIGURES_DIR,
    LOGISTIC_TOP_K,
    RANDOM_SEED,
    RESULTS_DIR,
    TRAIN_CLEAN_PATH,
    TREE_MAX_DEPTHS,
    VAL_SIZE,
)
from src.metrics import compute_classification_metrics, predict_with_threshold
from src.pipeline import (
    IMPUTATION_LABELS,
    MODEL_LABELS,
    ImputationMethod,
    MissingDataPreprocessor,
    fit_model_pipeline,
    load_clean_dataset,
)


def compute_missing_profile(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    top_n: int = 10,
) -> tuple[pd.DataFrame, dict]:
    """Compute Table 5 missingness profile by class strictly on training data."""
    pos_mask = y == 1
    neg_mask = y == 0
    miss_all = np.isnan(X).mean(axis=0) * 100.0
    miss_pos = np.isnan(X[pos_mask]).mean(axis=0) * 100.0
    miss_neg = np.isnan(X[neg_mask]).mean(axis=0) * 100.0
    diff_pp = miss_pos - miss_neg
    abs_diff_pp = np.abs(diff_pp)

    full_df = pd.DataFrame(
        {
            "feature": feature_names,
            "missing_all_pct": miss_all,
            "missing_pos_pct": miss_pos,
            "missing_neg_pct": miss_neg,
            "diff_pos_minus_neg_pp": diff_pp,
            "abs_diff_pp": abs_diff_pp,
            "missing_cells": np.isnan(X).sum(axis=0).astype(int),
        }
    ).sort_values(["missing_all_pct", "feature"], ascending=[False, True], kind="mergesort")

    top_df = full_df.head(top_n).reset_index(drop=True)
    top_df.insert(0, "rank", np.arange(1, len(top_df) + 1))

    max_row = top_df.loc[top_df["abs_diff_pp"].idxmax()]
    summary = {
        "total_missing_cells": int(full_df["missing_cells"].sum()),
        "n_features": int(len(full_df)),
        "top10_n_pos_higher": int((top_df["diff_pos_minus_neg_pp"] > 0).sum()),
        "top10_n_neg_higher": int((top_df["diff_pos_minus_neg_pp"] < 0).sum()),
        "all_n_pos_higher": int((full_df["diff_pos_minus_neg_pp"] > 0).sum()),
        "top10_max_abs_diff_feature": str(max_row["feature"]),
        "top10_max_abs_diff_pp": float(max_row["abs_diff_pp"]),
        "top10_max_signed_diff_pp": float(max_row["diff_pos_minus_neg_pp"]),
    }
    return top_df, summary


def run_validation_selection(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    val_size: float = VAL_SIZE,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, list[dict], dict]:
    """Run stratified 75/25 validation across 4 imputations x 3 model types."""
    X_tr, X_val, y_tr, y_val = train_test_split(
        X,
        y,
        test_size=val_size,
        stratify=y,
        random_state=random_state,
    )

    methods: list[ImputationMethod] = list(IMPUTATION_LABELS.keys())
    rows: list[dict] = []
    tree_sweep: list[dict] = []

    for method in methods:
        # Fit preprocessor ONCE per imputation method (avoids redundant 8x refits)
        prep = MissingDataPreprocessor(method)
        X_tr_imp = prep.fit_transform(X_tr, feature_names=feature_names)
        X_val_imp = prep.transform(X_val)

        # 1. One-sensor rule (Decision Stump)
        pipe_one = fit_model_pipeline(
            X_tr,
            y_tr,
            feature_names,
            imputation=method,
            model_type="one_sensor",
            random_state=random_state,
            fitted_preprocessor=prep,
            X_train_imputed=X_tr_imp,
        )
        prob_one = pipe_one.estimator.predict_proba(X_val_imp)[:, 1]
        pred_one = predict_with_threshold(prob_one, COST_THRESHOLD)
        m_one = compute_classification_metrics(y_val, pred_one)
        rows.append(
            {
                "imputation": method,
                "imputation_label": IMPUTATION_LABELS[method],
                "model_type": "one_sensor",
                "model_label": MODEL_LABELS["one_sensor"],
                "max_depth": 1,
                "n_features_after_imp": len(prep.output_feature_names_),
                **m_one,
            }
        )

        # 2. Classification Tree (select best max_depth in 3..8 on validation)
        best_tree_row: dict | None = None
        for depth in TREE_MAX_DEPTHS:
            pipe_t = fit_model_pipeline(
                X_tr,
                y_tr,
                feature_names,
                imputation=method,
                model_type="tree",
                max_depth=depth,
                random_state=random_state,
                fitted_preprocessor=prep,
                X_train_imputed=X_tr_imp,
            )
            prob_t = pipe_t.estimator.predict_proba(X_val_imp)[:, 1]
            pred_t = predict_with_threshold(prob_t, COST_THRESHOLD)
            m_t = compute_classification_metrics(y_val, pred_t)
            rec = {
                "imputation": method,
                "imputation_label": IMPUTATION_LABELS[method],
                "model_type": "tree",
                "model_label": MODEL_LABELS["tree"],
                "max_depth": depth,
                "n_features_after_imp": len(prep.output_feature_names_),
                **m_t,
            }
            tree_sweep.append(rec)
            if best_tree_row is None or rec["total_cost"] < best_tree_row["total_cost"]:
                best_tree_row = rec
        assert best_tree_row is not None
        rows.append(best_tree_row)

        # 3. Logistic Regression (Top-20 sensors + indicators for median_indicator: Option B = all)
        pipe_lr = fit_model_pipeline(
            X_tr,
            y_tr,
            feature_names,
            imputation=method,
            model_type="logistic",
            top_k=LOGISTIC_TOP_K,
            indicator_mode="all",
            random_state=random_state,
            fitted_preprocessor=prep,
            X_train_imputed=X_tr_imp,
        )
        prob_lr = pipe_lr.estimator.predict_proba(X_val_imp)[:, 1]
        pred_lr = predict_with_threshold(prob_lr, COST_THRESHOLD)
        m_lr = compute_classification_metrics(y_val, pred_lr)
        rows.append(
            {
                "imputation": method,
                "imputation_label": IMPUTATION_LABELS[method],
                "model_type": "logistic",
                "model_label": MODEL_LABELS["logistic"],
                "max_depth": None,
                "n_features_after_imp": len(prep.output_feature_names_),
                "selected_features": ",".join(pipe_lr.estimator.selected_feature_names_[:20]),
                "n_model_inputs": len(pipe_lr.estimator.selected_feature_names_),
                **m_lr,
            }
        )

        # Also evaluate Option A (matched indicators only) when method == median_indicator
        if method == "median_indicator":
            pipe_lr_a = fit_model_pipeline(
                X_tr,
                y_tr,
                feature_names,
                imputation=method,
                model_type="logistic",
                top_k=LOGISTIC_TOP_K,
                indicator_mode="matched",
                random_state=random_state,
                fitted_preprocessor=prep,
                X_train_imputed=X_tr_imp,
            )
            prob_lr_a = pipe_lr_a.estimator.predict_proba(X_val_imp)[:, 1]
            m_lr_a = compute_classification_metrics(y_val, predict_with_threshold(prob_lr_a, COST_THRESHOLD))
            option_a_val = {
                "variant": "Option A (Top-20 + matched indicators)",
                "n_model_inputs": len(pipe_lr_a.estimator.selected_feature_names_),
                **m_lr_a,
            }
            option_b_val = {
                "variant": "Option B (Top-20 + all indicators)",
                "n_model_inputs": len(pipe_lr.estimator.selected_feature_names_),
                **m_lr,
            }

    val_df = pd.DataFrame(rows)

    best_overall = val_df.loc[val_df["total_cost"].idxmin()]
    best_by_model = {}
    worst_by_model = {}
    for mtype in ("one_sensor", "tree", "logistic"):
        sub = val_df[val_df["model_type"] == mtype]
        b = sub.loc[sub["total_cost"].idxmin()]
        w = sub.loc[sub["total_cost"].idxmax()]
        best_by_model[mtype] = {
            "imputation": str(b["imputation"]),
            "imputation_label": str(b["imputation_label"]),
            "max_depth": None if pd.isna(b["max_depth"]) else int(b["max_depth"]),
            "val_total_cost": float(b["total_cost"]),
            "val_fp": int(b["fp"]),
            "val_fn": int(b["fn"]),
        }
        worst_by_model[mtype] = {
            "imputation": str(w["imputation"]),
            "imputation_label": str(w["imputation_label"]),
            "max_depth": None if pd.isna(w["max_depth"]) else int(w["max_depth"]),
            "val_total_cost": float(w["total_cost"]),
        }

    best_config = {
        "train_split_size": int(len(y_tr)),
        "val_split_size": int(len(y_val)),
        "val_positives": int(np.sum(y_val == 1)),
        "threshold": float(COST_THRESHOLD),
        "best_overall": {
            "imputation": str(best_overall["imputation"]),
            "imputation_label": str(best_overall["imputation_label"]),
            "model_type": str(best_overall["model_type"]),
            "model_label": str(best_overall["model_label"]),
            "max_depth": None if pd.isna(best_overall["max_depth"]) else int(best_overall["max_depth"]),
            "val_total_cost": float(best_overall["total_cost"]),
            "val_fp": int(best_overall["fp"]),
            "val_fn": int(best_overall["fn"]),
        },
        "best_by_model": best_by_model,
        "worst_by_model": worst_by_model,
        "logistic_indicator_ab_val": [option_a_val, option_b_val],
    }
    return val_df, tree_sweep, best_config


def plot_missing_profile_top10(top_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot Fig 2.1: Top 10 missing attributes comparing APS failure vs other trucks."""
    df_plot = top_df.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    height = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=200, layout="constrained")
    b_neg = ax.barh(
        y_pos - height / 2,
        df_plot["missing_neg_pct"],
        height,
        label="Xe không hỏng APS (lớp 0)",
        color="#2B5B84",
    )
    b_pos = ax.barh(
        y_pos + height / 2,
        df_plot["missing_pos_pct"],
        height,
        label="Xe hỏng APS (lớp 1)",
        color="#D95F02",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["feature"], fontsize=9.5)
    ax.set_xlabel("Tỷ lệ giá trị thiếu (%)")
    ax.set_xlim(0, 102)
    ax.set_title(
        "Hình 2.1: Top 10 thuộc tính thiếu nhiều nhất trên tập Train — Xe hỏng APS vs. Xe khác",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=9)

    for idx, row in df_plot.iterrows():
        max_x = max(float(row["missing_neg_pct"]), float(row["missing_pos_pct"]))
        ax.text(
            max_x + 1.2,
            idx,
            f"Δ = {row['diff_pos_minus_neg_pp']:+.1f} pp",
            va="center",
            ha="left",
            fontsize=8.3,
            color="#333333",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_validation_cost_heatmap(val_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot Fig 2.2: 4x3 heatmap of validation total cost at tau* = 0.0196."""
    methods = list(IMPUTATION_LABELS.keys())
    models = ["one_sensor", "tree", "logistic"]

    matrix = np.zeros((len(methods), len(models)), dtype=np.float64)
    annots: list[list[str]] = []
    for i, m in enumerate(methods):
        row_annots = []
        for j, mt in enumerate(models):
            rec = val_df[(val_df["imputation"] == m) & (val_df["model_type"] == mt)].iloc[0]
            matrix[i, j] = float(rec["total_cost"])
            extra = f"\n(d={int(rec['max_depth'])})" if mt == "tree" else ""
            row_annots.append(f"{int(rec['total_cost']):,}{extra}\nFP={int(rec['fp'])}, FN={int(rec['fn'])}")
        annots.append(row_annots)

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=200, layout="constrained")
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels([MODEL_LABELS[mt] for mt in models], fontsize=10)
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels([IMPUTATION_LABELS[m] for m in methods], fontsize=9.5)

    vmin, vmax = float(matrix.min()), float(matrix.max())
    mid = vmin + 0.55 * (vmax - vmin)
    for i in range(len(methods)):
        for j in range(len(models)):
            color = "white" if matrix[i, j] >= mid else "#111111"
            weight = "bold" if matrix[i, j] == vmin else "normal"
            ax.text(j, i, annots[i][j], ha="center", va="center", color=color, fontsize=8.8, fontweight=weight)

    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label("Tổng chi phí Validation (15.000 xe)", fontsize=9)
    ax.set_title(
        "Hình 2.2: Tổng chi phí Validation (Bảng 6) — 4 cách xử lý thiếu × 3 loại mô hình (τ* = 0,0196)",
        fontsize=11,
        fontweight="bold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def run_phase2(
    train_path: Path = TRAIN_CLEAN_PATH,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict:
    """Execute full Phase 2 (Table 5, Table 6, figures, and best-config JSON)."""
    X, y, feature_names = load_clean_dataset(train_path)

    # Task 2.1: Missingness profile (Table 5)
    top10_df, profile_summary = compute_missing_profile(X, y, feature_names, top_n=10)
    results_dir.mkdir(parents=True, exist_ok=True)
    table5_path = results_dir / "table5_missing_profile.csv"
    top10_df.to_csv(table5_path, index=False, encoding="utf-8")

    # Task 2.3: 75/25 Validation model selection (Table 6)
    val_df, tree_sweep, best_config = run_validation_selection(X, y, feature_names)
    table6_path = results_dir / "table6_validation_costs.csv"
    val_df.to_csv(table6_path, index=False, encoding="utf-8")

    sweep_path = results_dir / "phase2_tree_depth_sweep.csv"
    pd.DataFrame(tree_sweep).to_csv(sweep_path, index=False, encoding="utf-8")

    fig2_1_path = plot_missing_profile_top10(top10_df, figures_dir / "fig2_1_missing_profile_top10.png")
    fig2_2_path = plot_validation_cost_heatmap(val_df, figures_dir / "fig2_2_validation_cost_heatmap.png")

    payload = {
        "profile_summary": profile_summary,
        "best_config": best_config,
        "artifacts": {
            "table5_csv": str(table5_path),
            "table6_csv": str(table6_path),
            "tree_sweep_csv": str(sweep_path),
            "fig2_1": str(fig2_1_path),
            "fig2_2": str(fig2_2_path),
        },
    }
    config_path = results_dir / "phase2_best_config.json"
    config_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = run_phase2()
    print(json.dumps(out["profile_summary"], indent=2, ensure_ascii=False))
    print(json.dumps(out["best_config"], indent=2, ensure_ascii=False))
