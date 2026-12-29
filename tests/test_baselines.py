"""Tests verifying published IDA 2016 baseline benchmark figures."""

from src.baselines import PUBLISHED_BASELINES, validate_all_baselines


def test_published_baselines_cost_consistency():
    """Verify FP*10 + FN*500 == total_cost for all IDA 2016 official test baselines."""
    validate_all_baselines()
    costa = PUBLISHED_BASELINES["costa_2016"]
    assert costa.fp == 542
    assert costa.fn == 9
    assert costa.total_cost == 9920.0
    assert costa.inspections_per_1000 == 56.75

    gondek = PUBLISHED_BASELINES["gondek_2016"]
    assert gondek.total_cost == 10900.0
    assert gondek.inspections_per_1000 == 53.3125

    garnaik = PUBLISHED_BASELINES["garnaik_2016"]
    assert garnaik.total_cost == 11480.0
    assert garnaik.inspections_per_1000 == 47.375


def test_cerqueira_2016_cv_metadata():
    """Verify Cerqueira et al. [2] records 10-fold CV caveat honestly."""
    cerq = PUBLISHED_BASELINES["cerqueira_2016_cv"]
    assert cerq.fp is None and cerq.fn is None
    assert cerq.total_cost == 3750.0
    assert cerq.std_dev == 810.0
    assert "10-fold" in cerq.evaluation_protocol

