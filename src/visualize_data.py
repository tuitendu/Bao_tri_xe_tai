"""Phase 1 visualization: raw-vs-clean data verification and training EDA charts.

Generates reproducible figures in ``results/figures/`` without using test-set
feature distributions or class breakdowns for feature engineering decisions
(preserving test-set independence per Section 4.1.2).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    FIGURES_DIR,
    RESULTS_DIR,
    TEST_CLEAN_PATH,
    TEST_RAW_PATH,
    TRAIN_CLEAN_PATH,
    TRAIN_RAW_PATH,
)


def summarize_raw_csv(raw_path: Path) -> dict[str, int | float]:
    """Read raw UCI CSV read-only and count rows, classes, and 'na' cells."""
    with raw_path.open("r", encoding="utf-8", newline="") as f:
        lines = f.readlines()
    hdr_idx = next(i for i, line in enumerate(lines) if line.strip().startswith("class,"))
    reader = csv.reader(lines[hdr_idx:])
    header = next(reader)
    n_features = len(header) - 1

    neg_count = 0
    pos_count = 0
    missing_cells = 0
    n_rows = 0
    for row in reader:
        if not row:
            continue
        n_rows += 1
        if row[0] == "neg":
            neg_count += 1
        elif row[0] == "pos":
            pos_count += 1
        else:
            raise ValueError(f"Unexpected class label {row[0]!r} in {raw_path.name}")
        missing_cells += sum(1 for v in row[1:] if v == "na" or v == "")

    total_cells = n_rows * n_features
    return {
        "rows": n_rows,
        "features": n_features,
        "neg_count": neg_count,
        "pos_count": pos_count,
        "missing_cells": missing_cells,
        "missing_pct": missing_cells / total_cells * 100.0,
    }


def summarize_clean_df(df: pd.DataFrame) -> dict[str, int | float]:
    """Summarize clean DataFrame rows, class counts, and missingness statistics."""
    feature_df = df.drop(columns=["class"])
    n_rows, n_features = feature_df.shape
    neg_count = int((df["class"] == 0).sum())
    pos_count = int((df["class"] == 1).sum())
    missing_cells = int(feature_df.isna().sum().sum())
    total_cells = n_rows * n_features

    col_missing_pct = feature_df.isna().mean() * 100.0
    row_missing_counts = feature_df.isna().sum(axis=1)

    return {
        "rows": int(n_rows),
        "features": int(n_features),
        "neg_count": neg_count,
        "pos_count": pos_count,
        "pos_pct": pos_count / n_rows * 100.0,
        "missing_cells": missing_cells,
        "missing_pct": missing_cells / total_cells * 100.0,
        "cols_le_5pct": int((col_missing_pct <= 5.0).sum()),
        "cols_5_to_50pct": int(((col_missing_pct > 5.0) & (col_missing_pct <= 50.0)).sum()),
        "cols_gt_50pct": int((col_missing_pct > 50.0).sum()),
        "row_missing_min": int(row_missing_counts.min()),
        "row_missing_median": float(row_missing_counts.median()),
        "row_missing_mean": float(row_missing_counts.mean()),
        "row_missing_p95": float(np.percentile(row_missing_counts, 95)),
        "row_missing_max": int(row_missing_counts.max()),
    }


def plot_raw_vs_clean_verification(
    raw_train: dict,
    clean_train: dict,
    raw_test: dict,
    clean_test: dict,
    output_path: Path,
) -> Path:
    """Create Fig 1.1 comparing class balance and missingness before/after cleaning."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=200, layout="constrained")

    # Panel A: Class counts (Raw vs Clean)
    ax = axes[0]
    labels = ["Train\n(Raw)", "Train\n(Clean)", "Test\n(Raw)", "Test\n(Clean)"]
    x = np.arange(len(labels))
    width = 0.36
    neg_vals = [raw_train["neg_count"], clean_train["neg_count"], raw_test["neg_count"], clean_test["neg_count"]]
    pos_vals = [raw_train["pos_count"], clean_train["pos_count"], raw_test["pos_count"], clean_test["pos_count"]]

    b_neg = ax.bar(x - width / 2, neg_vals, width, label="Lớp 0 / neg (Không hỏng APS)", color="#2B5B84")
    b_pos = ax.bar(x + width / 2, pos_vals, width, label="Lớp 1 / pos (Hỏng APS)", color="#D95F02")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Số lượng xe (mẫu)")
    ax.set_title("A. Bảo toàn phân bố lớp trước & sau làm sạch")
    ax.set_ylim(0, max(neg_vals) * 1.16)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5)

    y1_offset = max(max(neg_vals), 1) * 0.015
    for bar in b_neg:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + y1_offset, f"{int(h):,}", ha="center", va="bottom", fontsize=8)
    for bar in b_pos:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + y1_offset, f"{int(h):,}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel B: Missing cell count & percentage (Raw vs Clean)
    ax2 = axes[1]
    miss_k = [
        raw_train["missing_cells"] / 1000.0,
        clean_train["missing_cells"] / 1000.0,
        raw_test["missing_cells"] / 1000.0,
        clean_test["missing_cells"] / 1000.0,
    ]
    miss_pct = [
        raw_train["missing_pct"],
        clean_train["missing_pct"],
        raw_test["missing_pct"],
        clean_test["missing_pct"],
    ]
    colors = ["#5C8AB8", "#1F4E78", "#7FB069", "#2E7D32"]
    bars = ax2.bar(x, miss_k, width=0.52, color=colors)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Số ô thiếu (nghìn ô)")
    ax2.set_title("B. Bảo toàn giá trị thiếu ('na' -> NaN)")
    ax2.set_ylim(0, max(miss_k) * 1.20)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    y2_offset = max(max(miss_k), 1e-3) * 0.02
    for bar, cnt, pct in zip(bars, miss_k, miss_pct):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + y2_offset,
            f"{int(round(cnt * 1000)):,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.suptitle(
        "Hình 1.1: Kiểm chứng toàn vẹn dữ liệu Scania APS trước và sau làm sạch (Khớp 100%)",
        fontsize=12,
        fontweight="bold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_train_missingness_eda(train_df: pd.DataFrame, output_path: Path) -> Path:
    """Create Fig 1.2 visualizing column-wise and truck-wise missingness on train set."""
    feature_df = train_df.drop(columns=["class"])
    col_miss_pct = (feature_df.isna().mean() * 100.0).sort_values(ascending=False).to_numpy()
    row_miss_counts = feature_df.isna().sum(axis=1).to_numpy()
    n_features = len(col_miss_pct)
    n_samples = len(train_df)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=200, layout="constrained")

    # Panel A: Features sorted by missing rate with Table 3 cutoffs (5%, 50%)
    ax = axes[0]
    ranks = np.arange(1, n_features + 1)
    bar_colors = np.where(
        col_miss_pct > 50.0,
        "#C0392B",
        np.where(col_miss_pct > 5.0, "#E67E22", "#2B5B84"),
    )
    n_gt50 = int(np.sum(col_miss_pct > 50.0))
    n_mid = int(np.sum((col_miss_pct > 5.0) & (col_miss_pct <= 50.0)))
    n_le5 = int(np.sum(col_miss_pct <= 5.0))

    ax.bar(ranks, col_miss_pct, width=1.0, color=bar_colors, edgecolor="none")
    ax.axhline(50.0, color="#C0392B", linestyle="--", linewidth=1.3, label=f"Ngưỡng >50% (loại {n_gt50} cột)")
    ax.axhline(5.0, color="#2B5B84", linestyle=":", linewidth=1.5, label=f"Ngưỡng <=5% (giữ {n_le5} cột)")

    ax.text(
        0.97,
        0.74,
        f"Tổng {n_features} cột cảm biến:\n"
        f"• > 50% thiếu: {n_gt50} cột\n"
        f"• 5% – 50% thiếu: {n_mid} cột\n"
        f"• <= 5% thiếu: {n_le5} cột",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
    )
    ax.set_xlabel(f"Thứ hạng thuộc tính theo tỷ lệ thiếu giảm dần (1..{n_features})")
    ax.set_ylabel("Tỷ lệ thiếu (%)")
    ax.set_title(f"A. Tỷ lệ thiếu của {n_features} cột theo ngưỡng Bảng 3 (Train)")
    ax.set_xlim(0.2, n_features + 0.8)
    ax.set_ylim(0, max(92.0, float(col_miss_pct.max()) * 1.15))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel B: Histogram of missing feature count per truck
    ax2 = axes[1]
    step = 5 if n_features >= 20 else 1
    bins = np.arange(0, n_features + step + 1, step)
    ax2.hist(row_miss_counts, bins=bins, color="#3B7A57", edgecolor="white", alpha=0.9)
    med = float(np.median(row_miss_counts))
    mean_v = float(np.mean(row_miss_counts))
    p95 = float(np.percentile(row_miss_counts, 95))
    ax2.axvline(med, color="#1F4E78", linestyle="--", linewidth=1.6, label=f"Trung vị = {med:.0f} cột")
    ax2.axvline(mean_v, color="#D95F02", linestyle="-.", linewidth=1.6, label=f"Trung bình = {mean_v:.2f} cột")
    ax2.axvline(p95, color="#8E44AD", linestyle=":", linewidth=1.6, label=f"Phân vị 95% = {p95:.1f} cột")

    ax2.set_xlabel(f"Số thuộc tính bị thiếu trên mỗi xe (tối đa {n_features})")
    ax2.set_ylabel("Số lượng xe (tần suất)")
    ax2.set_title(f"B. Phân bố số cột thiếu trên từng xe ({n_samples:,} mẫu Train)")
    ax2.set_xlim(0, n_features + 2)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        f"Hình 1.2: Khám phá cấu trúc dữ liệu thiếu trên tập huấn luyện ({n_samples:,} xe × {n_features} cảm biến)",
        fontsize=12,
        fontweight="bold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def run_phase1_visualization(
    raw_train_path: Path = TRAIN_RAW_PATH,
    clean_train_path: Path = TRAIN_CLEAN_PATH,
    raw_test_path: Path = TEST_RAW_PATH,
    clean_test_path: Path = TEST_CLEAN_PATH,
    figures_dir: Path = FIGURES_DIR,
    summary_path: Path | None = None,
) -> dict:
    """Generate Phase 1 verification + training EDA charts and save summary JSON."""
    raw_train = summarize_raw_csv(raw_train_path)
    raw_test = summarize_raw_csv(raw_test_path)

    train_df = pd.read_csv(clean_train_path)
    test_df = pd.read_csv(clean_test_path)
    clean_train = summarize_clean_df(train_df)
    clean_test = summarize_clean_df(test_df)

    # Guardrail: raw and clean counts must match identically before plotting
    for split_name, raw_s, cln_s in [
        ("train", raw_train, clean_train),
        ("test", raw_test, clean_test),
    ]:
        for key in ("rows", "features", "neg_count", "pos_count", "missing_cells"):
            if raw_s[key] != cln_s[key]:
                raise ValueError(f"{split_name} mismatch on {key}: {raw_s[key]} != {cln_s[key]}")

    fig1_path = plot_raw_vs_clean_verification(
        raw_train,
        clean_train,
        raw_test,
        clean_test,
        figures_dir / "fig1_1_data_cleaning_verification.png",
    )
    fig2_path = plot_train_missingness_eda(
        train_df,
        figures_dir / "fig1_2_train_missingness_eda.png",
    )

    payload = {
        "raw_train": raw_train,
        "clean_train": clean_train,
        "raw_test": raw_test,
        "clean_test": clean_test,
        "figures": [
            str(fig1_path.relative_to(RESULTS_DIR.parent)).replace("\\", "/"),
            str(fig2_path.relative_to(RESULTS_DIR.parent)).replace("\\", "/"),
        ],
    }
    target_json = summary_path or (RESULTS_DIR / "phase1_data_summary.json")
    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    summary = run_phase1_visualization()
    print(json.dumps(summary, indent=2, ensure_ascii=False))

