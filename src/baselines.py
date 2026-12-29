"""Published benchmark figures from IDA 2016 competition and references [1], [2]."""

from __future__ import annotations

from dataclasses import dataclass
from src.config import COST_FN, COST_FP

TEST_SET_SIZE = 16_000
TEST_SET_POSITIVES = 375
TEST_SET_NEGATIVES = 15_625


@dataclass(frozen=True)
class PublishedBaseline:
    """Structured record for a published benchmark baseline."""

    key: str
    citation: str
    evaluation_protocol: str
    fp: int | None
    fn: int | None
    total_cost: float
    std_dev: float | None = None
    notes: str = ""

    @property
    def inspections_per_1000(self) -> float | None:
        """Compute inspected trucks per 1,000 on the 16,000-truck test set."""
        if self.fp is None or self.fn is None:
            return None
        tp = TEST_SET_POSITIVES - self.fn
        return (tp + self.fp) / TEST_SET_SIZE * 1000.0

    def verify_cost_consistency(self) -> None:
        """Verify 10*FP + 500*FN == total_cost whenever FP and FN are reported."""
        if self.fp is not None and self.fn is not None:
            expected = COST_FP * self.fp + COST_FN * self.fn
            if abs(expected - self.total_cost) > 1e-9:
                raise ValueError(
                    f"{self.key}: 10*{self.fp} + 500*{self.fn} = {expected} != {self.total_cost}"
                )


PUBLISHED_BASELINES: dict[str, PublishedBaseline] = {
    "costa_2016": PublishedBaseline(
        key="costa_2016",
        citation="Costa & Nascimento [1] (IDA 2016 1st Place)",
        evaluation_protocol="Official 16,000-truck test set",
        fp=542,
        fn=9,
        total_cost=9920.0,
        notes="Verified in aps_failure_description.txt; TP=375-9=366 -> 908/16=56.75 checks/1000.",
    ),
    "gondek_2016": PublishedBaseline(
        key="gondek_2016",
        citation="Gondek, Hafner & Sampson (IDA 2016 2nd Place)",
        evaluation_protocol="Official 16,000-truck test set",
        fp=490,
        fn=12,
        total_cost=10900.0,
        notes="Verified in aps_failure_description.txt; TP=375-12=363 -> 853/16=53.3125 checks/1000.",
    ),
    "garnaik_2016": PublishedBaseline(
        key="garnaik_2016",
        citation="Garnaik, Das, Sreepada & Patra (IDA 2016 3rd Place)",
        evaluation_protocol="Official 16,000-truck test set",
        fp=398,
        fn=15,
        total_cost=11480.0,
        notes="Verified in aps_failure_description.txt; TP=375-15=360 -> 758/16=47.375 checks/1000.",
    ),
    "cerqueira_2016_cv": PublishedBaseline(
        key="cerqueira_2016_cv",
        citation="Cerqueira et al. [2] (XGBoost + metafeatures)",
        evaluation_protocol="10-fold cross-validation on 60,000 training set (6,000/fold)",
        fp=None,
        fn=None,
        total_cost=3750.0,
        std_dev=810.0,
        notes=(
            "Paper reports 10-fold CV average cost 3750 (SD=810) per 6,000-sample fold "
            "without breaking out FP/FN or publishing an official 16,000-test-set rank in top 3."
        ),
    ),
}


def validate_all_baselines() -> None:
    """Validate arithmetic consistency of all published baselines."""
    for item in PUBLISHED_BASELINES.values():
        item.verify_cost_consistency()

