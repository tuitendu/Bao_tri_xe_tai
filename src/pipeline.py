"""Shared missing-data treatments and classification models (Section 3.4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import LOGISTIC_TOP_K, RANDOM_SEED
from src.metrics import normalized_mean_differences

ImputationMethod = Literal[
    "drop_gt50_median",
    "median_all",
    "median_indicator",
    "keep_le5_median",
]
ModelType = Literal["one_sensor", "tree", "logistic"]

IMPUTATION_LABELS: dict[ImputationMethod, str] = {
    "drop_gt50_median": "Bỏ cột thiếu trên 50%",
    "median_all": "Điền trung vị",
    "median_indicator": "Trung vị và đánh dấu thiếu",
    "keep_le5_median": "Chỉ cột thiếu dưới 5%",
}

MODEL_LABELS: dict[ModelType, str] = {
    "one_sensor": "Luật một cảm biến",
    "tree": "Cây phân lớp",
    "logistic": "Hồi quy logistic",
}


def load_clean_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load a cleaned Scania APS CSV into (X float64, y int64, feature_names)."""
    df = pd.read_csv(path)
    y = df["class"].to_numpy(dtype=np.int64)
    feature_names = [c for c in df.columns if c != "class"]
    X = df[feature_names].to_numpy(dtype=np.float64)
    return X, y, feature_names


class MissingDataPreprocessor:
    """Zero-leakage fit/transform preprocessor for the 4 Table 3 strategies."""

    def __init__(self, method: ImputationMethod) -> None:
        if method not in IMPUTATION_LABELS:
            raise ValueError(f"Unknown imputation method: {method!r}")
        self.method: ImputationMethod = method
        self.keep_idx_: np.ndarray | None = None
        self.medians_: np.ndarray | None = None
        self.indicator_idx_: np.ndarray | None = None
        self.output_feature_names_: list[str] = []

    def fit(self, X: np.ndarray, feature_names: list[str] | None = None) -> MissingDataPreprocessor:
        """Learn kept columns, medians, and indicator columns strictly on train."""
        X_arr = np.asarray(X, dtype=np.float64)
        n_features = X_arr.shape[1]
        names = feature_names or [f"f_{i}" for i in range(n_features)]
        if len(names) != n_features:
            raise ValueError(f"feature_names length {len(names)} != {n_features}")

        miss_rate = np.isnan(X_arr).mean(axis=0)
        if self.method == "drop_gt50_median":
            keep = np.flatnonzero(miss_rate <= 0.50)
        elif self.method == "keep_le5_median":
            keep = np.flatnonzero(miss_rate <= 0.05)
        else:
            keep = np.arange(n_features, dtype=np.int64)

        if len(keep) == 0:
            raise ValueError(f"No columns remain after applying {self.method!r}.")

        X_kept = X_arr[:, keep]
        # Compute column medians safely even if a column is 100% NaN after degradation
        medians = np.zeros(len(keep), dtype=np.float64)
        for j in range(len(keep)):
            col = X_kept[:, j]
            valid = col[~np.isnan(col)]
            medians[j] = float(np.median(valid)) if len(valid) > 0 else 0.0

        self.keep_idx_ = keep
        self.medians_ = medians
        kept_names = [names[i] for i in keep]

        if self.method == "median_indicator":
            ind_idx = np.flatnonzero(miss_rate > 0.0)
            self.indicator_idx_ = ind_idx
            self.output_feature_names_ = kept_names + [f"{names[i]}_isna" for i in ind_idx]
        else:
            self.indicator_idx_ = np.empty(0, dtype=np.int64)
            self.output_feature_names_ = kept_names
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply learned column filter, medians, and optional missing indicators."""
        if self.keep_idx_ is None or self.medians_ is None or self.indicator_idx_ is None:
            raise RuntimeError("MissingDataPreprocessor must be fitted before transform.")
        X_arr = np.asarray(X, dtype=np.float64)
        X_kept = X_arr[:, self.keep_idx_].copy()
        nan_mask = np.isnan(X_kept)
        if nan_mask.any():
            _, col_idx = np.nonzero(nan_mask)
            X_kept[nan_mask] = self.medians_[col_idx]

        if len(self.indicator_idx_) > 0:
            indicators = np.isnan(X_arr[:, self.indicator_idx_]).astype(np.float64)
            return np.hstack([X_kept, indicators])
        return X_kept

    def fit_transform(
        self,
        X: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> np.ndarray:
        """Fit on X and return transformed array."""
        return self.fit(X, feature_names=feature_names).transform(X)


class TopKLogisticClassifier:
    """Logistic regression on top-K sensor features plus optional missing indicators."""

    def __init__(
        self,
        top_k: int = LOGISTIC_TOP_K,
        indicator_mode: Literal["none", "matched", "all"] = "all",
        max_iter: int = 1000,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.top_k = int(top_k)
        self.indicator_mode: Literal["none", "matched", "all"] = indicator_mode
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.selected_idx_: np.ndarray | None = None
        self.indicator_idx_: np.ndarray | None = None
        self.selected_feature_names_: list[str] = []
        self.scaler_: StandardScaler | None = None
        self.model_: LogisticRegression | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> TopKLogisticClassifier:
        """Select top-K value features, standardize on train, append indicators, and fit."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        names = feature_names or [f"f_{i}" for i in range(X_arr.shape[1])]

        value_idx = np.array([i for i, n in enumerate(names) if not n.endswith("_isna")], dtype=np.int64)
        ind_all_idx = np.array([i for i, n in enumerate(names) if n.endswith("_isna")], dtype=np.int64)

        scores = normalized_mean_differences(X_arr[:, value_idx], y_arr)
        valid_count = int(np.sum(scores > 0.0))
        k = min(self.top_k, valid_count)
        if k == 0:
            raise ValueError("No non-constant features available for logistic regression.")

        order = np.argsort(-scores, kind="stable")
        self.selected_idx_ = value_idx[order[:k]]
        sel_names = [names[i] for i in self.selected_idx_]

        if self.indicator_mode == "all" and len(ind_all_idx) > 0:
            self.indicator_idx_ = ind_all_idx
        elif self.indicator_mode == "matched" and len(ind_all_idx) > 0:
            name_to_idx = {names[i]: int(i) for i in ind_all_idx}
            matched = [name_to_idx[f"{n}_isna"] for n in sel_names if f"{n}_isna" in name_to_idx]
            self.indicator_idx_ = np.array(matched, dtype=np.int64)
        else:
            self.indicator_idx_ = np.empty(0, dtype=np.int64)

        self.selected_feature_names_ = sel_names + [names[i] for i in self.indicator_idx_]

        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_arr[:, self.selected_idx_])
        if len(self.indicator_idx_) > 0:
            X_fit = np.hstack([X_scaled, X_arr[:, self.indicator_idx_]])
        else:
            X_fit = X_scaled

        self.model_ = LogisticRegression(
            max_iter=self.max_iter,
            solver="lbfgs",
            random_state=self.random_state,
        )
        self.model_.fit(X_fit, y_arr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability array of shape (n_samples, 2)."""
        if (
            self.selected_idx_ is None
            or self.indicator_idx_ is None
            or self.scaler_ is None
            or self.model_ is None
        ):
            raise RuntimeError("TopKLogisticClassifier must be fitted before predict_proba.")
        X_arr = np.asarray(X, dtype=np.float64)
        X_scaled = self.scaler_.transform(X_arr[:, self.selected_idx_])
        if len(self.indicator_idx_) > 0:
            X_in = np.hstack([X_scaled, X_arr[:, self.indicator_idx_]])
        else:
            X_in = X_scaled
        return self.model_.predict_proba(X_in)


@dataclass
class FittedPipeline:
    """Bundled preprocessor + classifier fitted strictly on a training split."""

    imputation: ImputationMethod
    model_type: ModelType
    max_depth: int | None
    top_k: int | None
    preprocessor: MissingDataPreprocessor
    estimator: DecisionTreeClassifier | TopKLogisticClassifier

    def predict_failure_proba(self, X_raw: np.ndarray) -> np.ndarray:
        """Transform raw features and return P(y=1 | x) in [0, 1]."""
        X_imp = self.preprocessor.transform(X_raw)
        return self.estimator.predict_proba(X_imp)[:, 1]


def fit_model_pipeline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    imputation: ImputationMethod,
    model_type: ModelType,
    max_depth: int | None = None,
    top_k: int = LOGISTIC_TOP_K,
    indicator_mode: Literal["none", "matched", "all"] = "all",
    random_state: int = RANDOM_SEED,
    fitted_preprocessor: MissingDataPreprocessor | None = None,
    X_train_imputed: np.ndarray | None = None,
) -> FittedPipeline:
    """Fit missing-data preprocessor and chosen model strictly on training data."""
    if fitted_preprocessor is not None and X_train_imputed is not None:
        prep = fitted_preprocessor
        X_imp = X_train_imputed
    else:
        prep = MissingDataPreprocessor(imputation)
        X_imp = prep.fit_transform(X_train, feature_names=feature_names)

    if model_type == "one_sensor":
        est: DecisionTreeClassifier | TopKLogisticClassifier = DecisionTreeClassifier(
            max_depth=1,
            criterion="gini",
            random_state=random_state,
        )
        est.fit(X_imp, y_train)
        used_depth: int | None = 1
        used_k: int | None = None
    elif model_type == "tree":
        if max_depth is None:
            raise ValueError("max_depth must be specified for model_type='tree'.")
        est = DecisionTreeClassifier(
            max_depth=int(max_depth),
            criterion="gini",
            random_state=random_state,
        )
        est.fit(X_imp, y_train)
        used_depth = int(max_depth)
        used_k = None
    elif model_type == "logistic":
        est = TopKLogisticClassifier(
            top_k=top_k,
            indicator_mode=indicator_mode,
            random_state=random_state,
        )
        est.fit(X_imp, y_train, feature_names=prep.output_feature_names_)
        used_depth = None
        used_k = int(top_k)
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")

    return FittedPipeline(
        imputation=imputation,
        model_type=model_type,
        max_depth=used_depth,
        top_k=used_k,
        preprocessor=prep,
        estimator=est,
    )
