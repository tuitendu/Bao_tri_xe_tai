"""Cross-table consistency tests across Phase 2–5 generated outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import RESULTS_DIR
from src.metrics import compute_breakeven_i0

REQUIRED_TABLES = [
    "table4_test_results.csv",
    "table5_missing_profile.csv",
    "table6_validation_costs.csv",
    "table7_hypotheses.csv",
    "table8_ablation.csv",
    "table9_degradation_npv.csv",
    "table10_sensitivity.csv",
    "table11_stats_significance.csv",
    "table12_compute_cost.csv",
    "table13_case_studies.csv",
]


@pytest.mark.skipif(
    not (RESULTS_DIR / "table4_test_results.csv").exists(),
    reason="Phase 3-5 outputs not yet generated",
)
def test_all_tables_exist_and_cross_check() -> None:
    for fn in REQUIRED_TABLES:
        assert (RESULTS_DIR / fn).exists(), f"Missing {fn}"

    t4 = pd.read_csv(RESULTS_DIR / "table4_test_results.csv")
    t5 = pd.read_csv(RESULTS_DIR / "table5_missing_profile.csv")
    t8 = pd.read_csv(RESULTS_DIR / "table8_ablation.csv")
    t9 = pd.read_csv(RESULTS_DIR / "table9_degradation_npv.csv")
    t10 = pd.read_csv(RESULTS_DIR / "table10_sensitivity.csv")
    t11 = pd.read_csv(RESULTS_DIR / "table11_stats_significance.csv")
    t12 = pd.read_csv(RESULTS_DIR / "table12_compute_cost.csv")
    t13 = pd.read_csv(RESULTS_DIR / "table13_case_studies.csv")

    # Table 4 baselines
    assert float(t4.loc[t4["method_key"] == "inspect_none", "total_cost"].iloc[0]) == 187500.0
    assert float(t4.loc[t4["method_key"] == "inspect_all", "total_cost"].iloc[0]) == 156250.0

    # Table 8 row 0 matches Table 4 best tree row
    t4_best = t4.loc[t4["method_key"] == "tree_tau_star"].iloc[0]
    assert float(t8.iloc[0]["total_cost"]) == float(t4_best["total_cost"])
    assert int(t8.iloc[0]["fp"]) == int(t4_best["fp"])
    assert int(t8.iloc[0]["fn"]) == int(t4_best["fn"])
    assert abs(float(t8.iloc[0]["pct_change"])) < 1e-9

    # Table 10 C2=500 column matches Table 4 tree_05 and tree_tau_star
    t4_tree_05 = t4.loc[t4["method_key"] == "tree_05"].iloc[0]
    assert float(t10.loc[t10["threshold_key"] == "tau_0.50", "C2_500"].iloc[0]) == float(t4_tree_05["total_cost"])
    assert float(t10.loc[t10["threshold_key"] == "tau_formula", "C2_500"].iloc[0]) == float(t4_best["total_cost"])

    # Table 9 NPV formula consistency
    tc0 = float(t9.loc[t9["extra_missing_pct"] == 0, "cost_per_1000"].iloc[0])
    assert np.isclose(tc0, float(t4_best["cost_per_1000"]))
    for _, row in t9[t9["extra_missing_pct"] > 0].iterrows():
        expected_i0 = compute_breakeven_i0(float(row["cost_per_1000"]), tc0)
        assert np.isclose(float(row["breakeven_i0"]), expected_i0, rtol=1e-6)

    # Row counts
    assert len(t5) == 10
    assert len(t11) == 4
    assert len(t12) == 5
    assert len(t13) == 3
