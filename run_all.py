"""End-to-end reproducible runner for Phases 2 through 5."""

from __future__ import annotations

import time

from src.config import save_environment_metadata
from src.phase2_validation import run_phase2
from src.phase3_test_ablation import run_phase3
from src.phase4_extended import run_phase4
from src.phase5_report import run_phase5


def main() -> None:
    t0 = time.perf_counter()
    print("[1/5] Capturing environment metadata...")
    save_environment_metadata()
    print("[2/5] Running Phase 2 (Table 5, Table 6, validation selection)...")
    run_phase2()
    print("[3/5] Running Phase 3 (Table 4, Table 8, test evaluation & ablation)...")
    run_phase3()
    print("[4/5] Running Phase 4 (Tables 9-13, degradation/NPV, sensitivity, stats, benchmarks)...")
    run_phase4()
    print("[5/5] Running Phase 5 (Table 7, paper_filled_draft.md)...")
    run_phase5()
    print(f"Done in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
