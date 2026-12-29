"""Preprocess raw Scania APS Failure CSV files into clean research-ready CSVs.

Preserves original raw files untouched as backups and strictly maintains all
missing values, class balance, and feature columns (including ``cd_000``)
required for downstream missing-data experiments.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import math
from pathlib import Path
import numpy as np


CLASS_MAP = {"neg": 0, "pos": 1}


@dataclass(frozen=True)
class DatasetSpec:
    """Configuration and expected integrity targets for a dataset split."""

    name: str
    raw_filename: str
    clean_filename: str
    expected_rows: int
    expected_cols: int
    expected_neg: int
    expected_pos: int
    expected_missing: int


SPECS = (
    DatasetSpec(
        name="training",
        raw_filename="aps_failure_training_set.csv",
        clean_filename="aps_failure_training_set_clean.csv",
        expected_rows=60_000,
        expected_cols=171,
        expected_neg=59_000,
        expected_pos=1_000,
        expected_missing=850_015,
    ),
    DatasetSpec(
        name="test",
        raw_filename="aps_failure_test_set.csv",
        clean_filename="aps_failure_test_set_clean.csv",
        expected_rows=16_000,
        expected_cols=171,
        expected_neg=15_625,
        expected_pos=375,
        expected_missing=228_680,
    ),
)


def file_snapshot(path: Path) -> dict:
    """Return size, nanosecond mtime, and SHA-256 digest of a file."""
    stat = path.stat()
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "mtime_iso": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        "sha256": hasher.hexdigest(),
    }


def find_header_index(lines: list[str]) -> int:
    """Find the 0-based index of the CSV header row starting with 'class,'."""
    for idx, line in enumerate(lines):
        if line.strip().startswith("class,"):
            return idx
    raise ValueError("Could not find header row starting with 'class,'")


def clean_dataset(raw_path: Path, clean_path: Path) -> dict:
    """Read a raw APS CSV read-only, normalize formatting, and write a new CSV."""
    if raw_path.resolve() == clean_path.resolve():
        raise ValueError("Output path must be distinct from raw backup path.")
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing input file: {raw_path}")

    with raw_path.open("r", encoding="utf-8", newline="") as f:
        lines = f.readlines()

    header_idx = find_header_index(lines)
    reader = csv.reader(lines[header_idx:])
    raw_header = next(reader)
    cleaned_header = [col.strip() for col in raw_header]

    header_ws_trimmed = sum(1 for a, b in zip(raw_header, cleaned_header) if a != b)
    if cleaned_header[0] != "class":
        raise ValueError(f"Expected first column 'class', got {cleaned_header[0]!r}")

    n_features = len(cleaned_header) - 1
    value_ws_trimmed = 0
    non_numeric_errors = 0
    duplicate_raw_rows = 0
    seen_rows: set[tuple[str, ...]] = set()
    class_counts = {0: 0, 1: 0}
    missing_count = 0
    total_rows = 0

    with clean_path.open("w", encoding="utf-8", newline="") as out_f:
        writer = csv.writer(out_f, lineterminator="\n")
        writer.writerow(cleaned_header)

        for row_num, raw_row in enumerate(reader, start=header_idx + 2):
            if not raw_row:
                continue
            if len(raw_row) != len(cleaned_header):
                raise ValueError(
                    f"{raw_path.name} line {row_num}: expected {len(cleaned_header)} cols, got {len(raw_row)}"
                )

            stripped = [cell.strip() for cell in raw_row]
            value_ws_trimmed += sum(1 for a, b in zip(raw_row, stripped) if a != b)

            row_key = tuple(stripped)
            if row_key in seen_rows:
                duplicate_raw_rows += 1
            seen_rows.add(row_key)

            raw_label = stripped[0]
            if raw_label not in CLASS_MAP:
                raise ValueError(f"{raw_path.name} line {row_num}: unexpected label {raw_label!r}")
            label = CLASS_MAP[raw_label]
            class_counts[label] += 1

            out_row: list[str] = [str(label)]
            for col_idx, val in enumerate(stripped[1:], start=1):
                if val.lower() == "na" or val == "":
                    missing_count += 1
                    out_row.append("")
                    continue
                try:
                    fval = float(np.float64(val))
                except ValueError as exc:
                    non_numeric_errors += 1
                    raise ValueError(
                        f"{raw_path.name} line {row_num} col {cleaned_header[col_idx]}: non-numeric {val!r}"
                    ) from exc
                if not math.isfinite(fval):
                    raise ValueError(
                        f"{raw_path.name} line {row_num} col {cleaned_header[col_idx]}: non-finite {val!r}"
                    )
                out_row.append(repr(fval))

            writer.writerow(out_row)
            total_rows += 1

    return {
        "preamble_lines_skipped": header_idx,
        "header_line_number": header_idx + 1,
        "rows_written": total_rows,
        "columns": len(cleaned_header),
        "n_features": n_features,
        "header_ws_trimmed": header_ws_trimmed,
        "value_ws_trimmed": value_ws_trimmed,
        "duplicate_raw_rows": duplicate_raw_rows,
        "non_numeric_errors": non_numeric_errors,
        "class_counts": class_counts,
        "missing_count": missing_count,
        "missing_pct": missing_count / (total_rows * n_features) * 100.0,
    }


def verify_clean_csv(clean_path: Path, spec: DatasetSpec) -> dict:
    """Reload clean CSV into NumPy float64/int64 arrays and verify all invariants."""
    with clean_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    n_rows = len(rows)
    n_cols = len(header)
    n_features = n_cols - 1

    y = np.empty(n_rows, dtype=np.int64)
    X = np.full((n_rows, n_features), np.nan, dtype=np.float64)

    for i, row in enumerate(rows):
        y[i] = int(row[0])
        for j, val in enumerate(row[1:]):
            if val != "":
                X[i, j] = np.float64(val)

    neg_count = int(np.sum(y == 0))
    pos_count = int(np.sum(y == 1))
    missing_cells = int(np.isnan(X).sum())
    total_cells = X.size
    missing_pct = missing_cells / total_cells * 100.0

    cd_idx = header.index("cd_000") - 1
    cd_col = X[:, cd_idx]
    cd_missing_neg = int(np.isnan(cd_col[y == 0]).sum())
    cd_missing_pos = int(np.isnan(cd_col[y == 1]).sum())
    cd_unique_non_nan = np.unique(cd_col[~np.isnan(cd_col)]).tolist()

    assert n_rows == spec.expected_rows, f"{clean_path.name}: rows {n_rows} != {spec.expected_rows}"
    assert n_cols == spec.expected_cols, f"{clean_path.name}: cols {n_cols} != {spec.expected_cols}"
    assert neg_count == spec.expected_neg, f"{clean_path.name}: neg {neg_count} != {spec.expected_neg}"
    assert pos_count == spec.expected_pos, f"{clean_path.name}: pos {pos_count} != {spec.expected_pos}"
    assert missing_cells == spec.expected_missing, (
        f"{clean_path.name}: missing {missing_cells} != {spec.expected_missing}"
    )
    assert X.dtype == np.float64
    assert not np.isinf(X).any()

    return {
        "rows": n_rows,
        "cols": n_cols,
        "y_dtype": str(y.dtype),
        "X_dtype": str(X.dtype),
        "neg_count": neg_count,
        "pos_count": pos_count,
        "missing_cells": missing_cells,
        "total_cells": total_cells,
        "missing_pct": missing_pct,
        "cd_000_preserved": True,
        "cd_000_unique_non_nan": cd_unique_non_nan,
        "cd_000_missing_neg": cd_missing_neg,
        "cd_000_missing_pos": cd_missing_pos,
    }


def format_report(results: list[dict]) -> str:
    """Build a human-readable verification report comparing raw vs. clean datasets."""
    lines = [
        "BAO CAO LAM SACH DU LIEU - APS FAILURE AT SCANIA TRUCKS",
        f"Thoi gian chay: {datetime.now().isoformat(timespec='seconds')}",
        "=" * 72,
    ]
    for item in results:
        spec: DatasetSpec = item["spec"]
        before = item["raw_before"]
        after = item["raw_after"]
        stats = item["clean_stats"]
        ver = item["verify"]
        clean_snap = item["clean_snap"]
        backup_intact = (
            before["size"] == after["size"]
            and before["mtime_ns"] == after["mtime_ns"]
            and before["sha256"] == after["sha256"]
        )
        lines.extend(
            [
                f"\n[{spec.name.upper()}] {spec.raw_filename} -> {spec.clean_filename}",
                f"  - Bo dong ban quyen dau file: {stats['preamble_lines_skipped']} dong "
                f"(tieu de goc o dong {stats['header_line_number']})",
                f"  - Khoang trang thua da cat: tieu de={stats['header_ws_trimmed']}, "
                f"gia tri={stats['value_ws_trimmed']}",
                f"  - Dong trung lap trong du lieu tho: {stats['duplicate_raw_rows']}",
                f"  - Loi ky tu khong phai so (ngoai 'na'): {stats['non_numeric_errors']}",
                f"  - Kich thuoc file sach: {ver['rows']:,} dong x {ver['cols']} cot "
                f"(1 nhan + {ver['cols'] - 1} dac trung)",
                f"  - Kieu du lieu kiem chung (NumPy): class={ver['y_dtype']}, "
                f"features={ver['X_dtype']}",
                f"  - Phan bo nhan: 0 (neg) = {ver['neg_count']:,} | 1 (pos) = {ver['pos_count']:,}",
                f"  - Gia tri thieu (NaN / o trong): {ver['missing_cells']:,} / "
                f"{ver['total_cells']:,} ({ver['missing_pct']:.2f}%)",
                f"  - Cot cd_000 (giu nguyen): gia tri khong thieu={ver['cd_000_unique_non_nan']}, "
                f"thieu o lop 0={ver['cd_000_missing_neg']}, thieu o lop 1={ver['cd_000_missing_pos']}",
                f"  - File sach ({spec.clean_filename}): size={clean_snap['size']:,} bytes, "
                f"sha256={clean_snap['sha256'][:16]}...",
                f"  - Backup goc ({spec.raw_filename}): NGUYEN VEN = {backup_intact} "
                f"(size={after['size']:,} bytes, mtime={after['mtime_iso']}, "
                f"sha256={after['sha256'][:16]}...)",
            ]
        )
    lines.append("\n" + "=" * 72)
    lines.append("KET LUAN: Tat ca kiem tra khop tuyet doi yeu cau nghien cuu.")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Clean training and test raw CSVs, verify invariants, and write report."""
    base_dir = Path(__file__).resolve().parent
    results = []

    for spec in SPECS:
        raw_path = base_dir / spec.raw_filename
        clean_path = base_dir / spec.clean_filename

        raw_before = file_snapshot(raw_path)
        clean_stats = clean_dataset(raw_path, clean_path)
        verify = verify_clean_csv(clean_path, spec)
        raw_after = file_snapshot(raw_path)
        clean_snap = file_snapshot(clean_path)

        assert raw_before == raw_after, f"Raw backup modified unexpectedly: {raw_path}"
        results.append(
            {
                "spec": spec,
                "raw_before": raw_before,
                "raw_after": raw_after,
                "clean_stats": clean_stats,
                "verify": verify,
                "clean_snap": clean_snap,
            }
        )

    report_text = format_report(results)
    report_path = base_dir / "clean_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()

