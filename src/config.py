"""Shared configuration, paper constants, and environment metadata capture."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import subprocess
import matplotlib
import numpy as np
import openpyxl
import pandas as pd
import psutil
import pytest
import scipy
import sklearn

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_RAW_PATH = ROOT_DIR / "aps_failure_training_set.csv"
TEST_RAW_PATH = ROOT_DIR / "aps_failure_test_set.csv"
TRAIN_CLEAN_PATH = ROOT_DIR / "aps_failure_training_set_clean.csv"
TEST_CLEAN_PATH = ROOT_DIR / "aps_failure_test_set_clean.csv"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
VERIFICATION_DIR = ROOT_DIR / "verification"

# Cost matrix & threshold (Section 3.1 & 3.2)
COST_FP = 10.0
COST_FN = 500.0
COST_THRESHOLD = COST_FP / (COST_FP + COST_FN)  # 10 / 510 ~= 0.01960784

# Model selection & reproducibility (Section 4.1.2)
RANDOM_SEED = 42
VAL_SIZE = 0.25
TREE_MAX_DEPTHS = (3, 4, 5, 6, 7, 8)
LOGISTIC_TOP_K = 20

# Data degradation & NPV assumptions (Section 3.4.4, 3.6, 4.1.2)
DEGRADATION_RATES = (0.10, 0.20, 0.40)
DEGRADATION_SEEDS = (42, 43, 44, 45, 46)
NPV_TRUCKS_PER_YEAR = 5000
NPV_ANNUAL_OP_COST = 1000.0
NPV_DISCOUNT_RATE = 0.10
NPV_HORIZON_YEARS = 5

# Sensitivity & statistical testing (Section 4.1.2, 4.1.4, 4.5, 4.6)
SENSITIVITY_C2_VALUES = (100.0, 250.0, 500.0, 1000.0)
SENSITIVITY_THRESHOLDS = (0.01, 0.05, 0.10, 0.50)
N_STAT_SPLITS = 10
T_CRIT_95_DF9 = 2.262


def _get_windows_hardware_info() -> dict[str, str | int]:
    """Query CPU model and OS caption on Windows (CIM with registry/psutil fallback)."""
    if platform.system() != "Windows":
        return {
            "cpu_name": platform.processor() or "Unknown",
            "cores": psutil.cpu_count(logical=False),
            "logical_processors": psutil.cpu_count(logical=True),
            "os_caption": platform.platform(),
        }

    data: dict = {}
    ps_script = (
        "$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 Name, NumberOfCores, NumberOfLogicalProcessors;"
        "$os = Get-CimInstance Win32_OperatingSystem | Select-Object -First 1 Caption, Version, OSArchitecture;"
        "$ram = (Get-CimInstance Win32_PhysicalMemory | Measure-Object -Property Capacity -Sum).Sum / 1GB;"
        "[PSCustomObject]@{cpu_name=$cpu.Name; cores=$cpu.NumberOfCores; "
        "logical_processors=$cpu.NumberOfLogicalProcessors; ram_gb_installed=$ram; "
        "os_caption=$os.Caption; os_version=$os.Version; os_arch=$os.OSArchitecture} | ConvertTo-Json"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps_script],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        parsed = json.loads(out)
        if isinstance(parsed, dict):
            data = parsed
    except Exception:
        data = {}

    # Fallback to Windows Registry + psutil when CIM is unavailable
    import winreg

    if not data.get("cpu_name"):
        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as k:
                data["cpu_name"] = str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            data["cpu_name"] = platform.processor() or "Unknown"
    elif isinstance(data.get("cpu_name"), str):
        data["cpu_name"] = data["cpu_name"].strip()

    data["cores"] = data.get("cores") or psutil.cpu_count(logical=False)
    data["logical_processors"] = data.get("logical_processors") or psutil.cpu_count(logical=True)

    if not data.get("os_caption") or not data.get("os_version"):
        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Microsoft\Windows NT\CurrentVersion",
            ) as k:
                prod = str(winreg.QueryValueEx(k, "ProductName")[0])
                build = int(winreg.QueryValueEx(k, "CurrentBuildNumber")[0])
                if build >= 22000 and prod.startswith("Windows 10"):
                    prod = prod.replace("Windows 10", "Windows 11", 1)
                data["os_caption"] = data.get("os_caption") or f"Microsoft {prod}"
                data["os_version"] = data.get("os_version") or f"10.0.{build}"
        except OSError:
            data["os_caption"] = data.get("os_caption") or platform.platform()
            data["os_version"] = data.get("os_version") or platform.version()

    data["os_arch"] = data.get("os_arch") or ("64-bit" if platform.machine().endswith("64") else platform.machine())
    return data


def collect_environment_metadata() -> dict:
    """Collect hardware, OS, and Python package versions for Section 4.1.3."""
    hw = _get_windows_hardware_info()
    ram_bytes = psutil.virtual_memory().total
    ram_usable = round(ram_bytes / (1024**3), 2)
    ram_installed = hw.get("ram_gb_installed")
    if isinstance(ram_installed, (int, float)) and ram_installed > 0:
        ram_installed = int(round(ram_installed))
    else:
        ram_installed = round(ram_usable)
    return {
        "cpu_name": hw.get("cpu_name"),
        "physical_cores": hw.get("cores"),
        "logical_processors": hw.get("logical_processors"),
        "ram_gb_installed": ram_installed,
        "ram_gb_usable": ram_usable,
        "os_caption": hw.get("os_caption"),
        "os_version": hw.get("os_version"),
        "os_arch": hw.get("os_arch"),
        "python_version": platform.python_version(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "openpyxl": openpyxl.__version__,
            "psutil": psutil.__version__,
            "pytest": pytest.__version__,
        },
    }


def save_environment_metadata(output_path: Path | None = None) -> Path:
    """Save environment metadata JSON into results/ for paper Section 4.1.3."""
    target = output_path or (RESULTS_DIR / "environment_metadata.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = collect_environment_metadata()
    target.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


if __name__ == "__main__":
    saved = save_environment_metadata()
    print(saved.read_text(encoding="utf-8"))
