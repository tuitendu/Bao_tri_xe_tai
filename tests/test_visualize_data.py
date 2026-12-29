"""Unit and integration tests for Phase 1 verification and EDA charts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, RESULTS_DIR, TEST_CLEAN_PATH, TRAIN_CLEAN_PATH
from src.visualize_data import (
    plot_raw_vs_clean_verification,
    plot_train_missingness_eda,
    summarize_clean_df,
)


def test_summarize_clean_df_counts_and_cutoffs():
    """Verify summary counts missingness bands (<=5%, 5-50%, >50%) accurately."""
    df = pd.DataFrame(
        {
            "class": [0, 0, 0, 1],
            "f_le5": [1.0, 2.0, 3.0, 4.0],  # 0% missing
            "f_mid": [1.0, np.nan, 3.0, 4.0],  # 25% missing
            "f_gt50": [np.nan, np.nan, np.nan, 4.0],  # 75% missing
        }
    )
    summary = summarize_clean_df(df)
    assert summary["rows"] == 4
    assert summary["features"] == 3
    assert summary["neg_count"] == 3
    assert summary["pos_count"] == 1
    assert summary["missing_cells"] == 4
    assert summary["cols_le_5pct"] == 1
    assert summary["cols_5_to_50pct"] == 1
    assert summary["cols_gt_50pct"] == 1
    assert summary["row_missing_min"] == 0
    assert summary["row_missing_max"] == 2


def test_plot_functions_create_pngs_on_synthetic_data(tmp_path):
    """Ensure both chart builders produce non-empty PNG files on synthetic inputs."""
    dummy_train = {"neg_count": 90, "pos_count": 10, "missing_cells": 50, "missing_pct": 10.0}
    dummy_test = {"neg_count": 45, "pos_count": 5, "missing_cells": 25, "missing_pct": 10.0}
    fig1 = plot_raw_vs_clean_verification(
        dummy_train, dummy_train, dummy_test, dummy_test, tmp_path / "fig1.png"
    )
    assert fig1.exists() and fig1.stat().st_size > 5_000

    df = pd.DataFrame(
        {
            "class": [0, 0, 1, 1],
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [1.0, np.nan, 3.0, 4.0],
            "c": [np.nan, np.nan, np.nan, 4.0],
        }
    )
    fig2 = plot_train_missingness_eda(df, tmp_path / "fig2.png")
    assert fig2.exists() and fig2.stat().st_size > 5_000


def test_phase1_generated_outputs_match_real_dataset():
    """Verify generated Phase 1 figures and JSON summary match dataset invariants."""
    if not TRAIN_CLEAN_PATH.exists() or not TEST_CLEAN_PATH.exists():
        return

    fig1 = FIGURES_DIR / "fig1_1_data_cleaning_verification.png"
    fig2 = FIGURES_DIR / "fig1_2_train_missingness_eda.png"
    summary_json = RESULTS_DIR / "phase1_data_summary.json"

    assert fig1.exists() and fig1.stat().st_size > 20_000
    assert fig2.exists() and fig2.stat().st_size > 20_000
    assert summary_json.exists()

    import json

    data = json.loads(summary_json.read_text(encoding="utf-8"))
    assert data["raw_train"]["missing_cells"] == data["clean_train"]["missing_cells"] == 850_015
    assert data["raw_test"]["missing_cells"] == data["clean_test"]["missing_cells"] == 228_680
    assert data["clean_train"]["cols_le_5pct"] == 128
    assert data["clean_train"]["cols_5_to_50pct"] == 34
    assert data["clean_train"]["cols_gt_50pct"] == 8

