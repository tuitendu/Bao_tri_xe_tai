"""Unit tests for Phase 2 preprocessing, zero-leakage, models, and profiling."""

from __future__ import annotations

import numpy as np
import pytest

from src.phase2_validation import compute_missing_profile
from src.pipeline import (
    IMPUTATION_LABELS,
    MissingDataPreprocessor,
    fit_model_pipeline,
)


def _make_synthetic_data(seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    n_samples = 120
    y = np.zeros(n_samples, dtype=np.int64)
    y[:20] = 1

    # f0: 0% missing, informative
    f0 = rng.normal(0.0, 1.0, n_samples) + y * 3.0
    # f1: ~3% missing (<= 5%)
    f1 = rng.normal(10.0, 2.0, n_samples) + y * 2.0
    f1[[0, 30, 60]] = np.nan
    # f2: ~25% missing (5-50%)
    f2 = rng.normal(5.0, 1.0, n_samples)
    f2[:30] = np.nan
    # f3: ~65% missing (> 50%)
    f3 = rng.normal(1.0, 1.0, n_samples)
    f3[:78] = np.nan
    # cd_000: constant non-NaN value with class-dependent missingness
    cd_000 = np.full(n_samples, 1209600.0, dtype=np.float64)
    cd_000[:4] = np.nan  # 20% missing in pos vs 0% in neg

    X = np.column_stack([f0, f1, f2, f3, cd_000])
    names = ["f0", "f1", "f2", "f3", "cd_000"]
    return X, y, names


def test_imputation_zero_leakage_and_shapes() -> None:
    X, _, names = _make_synthetic_data()
    X_train = X[:80]
    X_val = np.full((10, 5), np.nan, dtype=np.float64)
    X_val[:, 0] = 9999.0  # Extreme value in val must NOT affect train median

    expected_cols = {
        "drop_gt50_median": 4,   # drops f3 (>50%)
        "median_all": 5,         # keeps all 5
        "median_indicator": 9,   # 5 values + 4 indicators (f1, f2, f3, cd_000 have NaN)
        "keep_le5_median": 3,    # keeps f0 (0%), f1 (~3.75%), cd_000 (5%)
    }

    for method, exp_n_cols in expected_cols.items():
        prep = MissingDataPreprocessor(method)
        Xt_tr = prep.fit_transform(X_train, feature_names=names)
        Xt_val = prep.transform(X_val)

        assert Xt_tr.shape == (80, exp_n_cols)
        assert Xt_val.shape == (10, exp_n_cols)
        assert not np.isnan(Xt_tr).any()
        assert not np.isnan(Xt_val).any()
        assert len(prep.output_feature_names_) == exp_n_cols

        # Zero-leakage check: NaN in X_val[:, 1] must be filled with train median of f1
        expected_f1_med = float(np.nanmedian(X_train[:, 1]))
        assert np.allclose(Xt_val[:, 1], expected_f1_med)


def test_all_nan_column_fallback_for_degradation() -> None:
    X = np.array([[1.0, np.nan], [3.0, np.nan], [5.0, np.nan]], dtype=np.float64)
    prep = MissingDataPreprocessor("median_all")
    Xt = prep.fit_transform(X, feature_names=["a", "all_nan"])
    assert not np.isnan(Xt).any()
    assert np.allclose(Xt[:, 1], 0.0)


@pytest.mark.parametrize("method", list(IMPUTATION_LABELS.keys()))
def test_models_handle_constant_cd000_and_output_valid_probs(method: str) -> None:
    X, y, names = _make_synthetic_data()
    for mtype, depth in [("one_sensor", 1), ("tree", 3), ("logistic", None)]:
        pipe = fit_model_pipeline(
            X,
            y,
            names,
            imputation=method,  # type: ignore[arg-type]
            model_type=mtype,   # type: ignore[arg-type]
            max_depth=depth,
            top_k=3,
        )
        probs = pipe.predict_failure_proba(X)
        assert probs.shape == (len(y),)
        assert np.all(np.isfinite(probs))
        assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_compute_missing_profile_counts_exact() -> None:
    X, y, names = _make_synthetic_data()
    top_df, summary = compute_missing_profile(X, y, names, top_n=3)
    assert len(top_df) == 3
    assert summary["total_missing_cells"] == int(np.isnan(X).sum())
    assert top_df.iloc[0]["feature"] == "f3"
