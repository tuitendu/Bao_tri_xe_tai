# Progress Log

## Session: 2026-12-29

### Phase 1: Nền tảng, Môi trường & Kiểm chứng công thức
- **Status:** complete
- **Started:** 2026-12-29 13:30
- **Completed:** 2026-12-29 14:36
- Actions taken:
  - Đọc và phân tích toàn bộ 13 trang `main.pdf` (mục tiêu, CH1–CH3, H1–H3, Thuật toán 1, Bảng 4–13 còn trống).
  - Kiểm tra cấu trúc thực tế của `aps_failure_training_set.csv`, `aps_failure_test_set.csv` và `aps_failure_description.txt`.
  - Chạy Task 1.1: viết và chạy `clean_data.py` làm sạch định dạng (bỏ 20 dòng bản quyền, `"na"` -> ô trống CSV, `neg/pos` -> `0/1`, giữ nguyên `cd_000` và toàn bộ giá trị thiếu), xác nhận SHA-256 backup gốc nguyên vẹn.
  - Chạy Task 1.2: cài đặt `pandas==3.1.2`, `scikit-learn==1.9.1`, `scipy==1.17.1`, `openpyxl==3.1.5`, `pytest==9.2.0`; tạo `requirements.txt`, `pyproject.toml`, `.gitignore`, `src/__init__.py`, `src/config.py`; xử lý lỗi `python311._pth` bằng editable install; ghi nhận thông số phần cứng vào `results/environment_metadata.json`.
  - Chạy Task 1.3: viết `src/metrics.py`, `verification/build_formula_check.py`, sinh `verification/formula_check.xlsx` (4 sheet), viết `tests/test_formulas_excel.py`; sửa lỗi import `verification` trong `pytest` và đổi `STDEV.S` -> `STDEV` để tránh `#NAME?`; chạy `python -m pytest -v` đạt `6/6 PASSED`.
  - Chạy Task 1.4: khóa mốc đối sánh `[1]` (`9.920`, `FP=542, FN=9, 56.75 checks/1000`), top 3 IDA 2016 (`10.900`, `11.480`) và xác minh báo cáo thực nghiệm của `[2]` (Cerqueira và cs.: `3.750 ± 810` trên 10-fold CV `6.000` mẫu/fold, không tách `FP`/`FN` trên tập test `16.000`); tạo `src/baselines.py` và `tests/test_baselines.py`.
  - Chạy Task 1.5: cài `matplotlib==3.11.2`, thêm `FIGURES_DIR` vào `src/config.py`, viết `src/visualize_data.py` và `tests/test_visualize_data.py`; xuất `results/phase1_data_summary.json`, `fig1_1_data_cleaning_verification.png` và `fig1_2_train_missingness_eda.png`; sửa offset nhãn tỷ lệ theo trục & `layout="constrained"` để sạch 100% cảnh báo (`11 passed in 6.90s`).
  - Cập nhật `README.md`, `task_plan.md`, `findings.md`, `progress.md` và bàn giao sẵn sàng cho thành viên nhóm triển khai Phase 2.
- Files created/modified:
  - `clean_data.py`, `aps_failure_training_set_clean.csv`, `aps_failure_test_set_clean.csv`, `clean_report.txt`
  - `task_plan.md`, `findings.md`, `progress.md`
  - `requirements.txt`, `pyproject.toml`, `.gitignore`
  - `src/__init__.py`, `src/config.py`, `src/metrics.py`, `src/baselines.py`, `src/visualize_data.py`
  - `results/environment_metadata.json`, `results/phase1_data_summary.json`
  - `results/figures/fig1_1_data_cleaning_verification.png`, `results/figures/fig1_2_train_missingness_eda.png`
  - `verification/__init__.py`, `verification/build_formula_check.py`, `verification/formula_check.xlsx`
  - `tests/conftest.py`, `tests/test_formulas_excel.py`, `tests/test_baselines.py`, `tests/test_visualize_data.py`
  - `README.md` (updated)

### Phase 2: Hồ sơ chất lượng, Xử lý thiếu & Chọn mô hình (Validation)
- **Status:** in_progress
- Actions taken:
  - Chuẩn bị thực hiện Task 2.1 (lập hồ sơ chất lượng dữ liệu - Bảng 5).
- Files created/modified:
  - -

### Phase 3: Đánh giá tập kiểm tra & Phân tích thành phần (Ablation)
- **Status:** pending
- Actions taken:
  - Chưa bắt đầu.
- Files created/modified:
  - -

### Phase 4: Độ nhạy tham số, Định giá NPV, Thống kê & Hiệu năng
- **Status:** pending
- Actions taken:
  - Chưa bắt đầu.
- Files created/modified:
  - -

### Phase 5: Kiểm chứng giả thuyết, Hoàn thiện bản thảo & Bàn giao
- **Status:** pending
- Actions taken:
  - Chưa bắt đầu.
- Files created/modified:
  - -

## Test Results
| Test | Input | Expected | Actual | Status |
|------|-------|----------|--------|--------|
| Data cleaning & NumPy verification (`python clean_data.py`) | `aps_failure_training_set.csv`, `aps_failure_test_set.csv` | Train `60.000x171` (`850.015` NaN), Test `16.000x171` (`228.680` NaN), `float64`/`int64`, backup nguyên vẹn | Khớp tuyệt đối 100%, SHA-256 backup không đổi, exit code 0 (21s) | ✓ |
| Environment setup & hardware export (`python -m src.config`) | Installed Python packages + Windows CIM | Import `numpy`, `pandas`, `sklearn`, `openpyxl`, `psutil`, `pytest` & export `results/environment_metadata.json` | Đủ gói và xuất JSON thông số CPU/RAM/OS/Python khớp | ✓ |
| Full pytest verification (`python -m pytest -v`) | `tests/test_formulas_excel.py` + `tests/test_baselines.py` + `tests/test_visualize_data.py` | Toàn bộ test công thức Excel, baselines `[1]`/`[2]`, và biểu đồ/dữ liệu Phase 1 pass không warning | `11 passed in 6.90s`, 0 warning | ✓ |
| Deep cell-by-cell & overlap audit | `*_raw.csv` vs `*_clean.csv` | Khớp từng ô `100%`, không Inf/âm/trùng lặp nội bộ hay chéo Train-Test | `label_err=0, na_err=0, val_err=0`, `0` overlap | ✓ |

## Error Log
| Timestamp | Error | Attempt | Resolution |
|-----------|-------|---------|------------|
| 2026-12-29 13:53 | `ModuleNotFoundError: No module named 'pandas'` | 1 | Chuyển bước kiểm tra & làm sạch sang stdlib + `numpy`; cài đủ gói ở Task 1.2. |
| 2026-12-29 14:23 | `No module named 'src'` khi chạy `python -m src.config` do `python311._pth` không thêm CWD vào `sys.path` | 1 | Thêm `pyproject.toml` và cài `pip install --no-build-isolation --no-deps -e .`, sau đó `python -m src.config` chạy thành công. |
| 2026-12-29 14:27 | `ModuleNotFoundError: No module named 'verification'` khi chạy `pytest` | 1 | Thêm `verification/__init__.py`, `tests/conftest.py` và `pythonpath = ["."]` vào `pyproject.toml`. |
| 2026-12-29 14:28 | Lỗi `#NAME?` ở hàm `STDEV.S` trên trình đánh giá Excel trong `formula_check.xlsx` | 1 | Đổi sang `STDEV` chuẩn phổ quát; toàn bộ 4 sheet hết `#NAME?` và diff = `0`. |

## 5-Question Reboot Check
| Question | Answer |
|----------|--------|
| Where am I? | Phase 1 hoàn tất (`5/5` task); sẵn sàng bàn giao cho Phase 2 (`Task 2.1`) |
| Where am I going? | Phase 2 (Bảng 5–6 + fig2) -> Phase 3 (Bảng 4 & 8 + fig3) -> Phase 4 (Bảng 9–13 + fig4) -> Phase 5 (điền bài báo) |
| What's the goal? | Chạy thực nghiệm Python kiểm chứng chuẩn xác cho Bảng 4–13, biểu đồ so sánh và điền hoàn chỉnh bản thảo `main.pdf`. |
| What have I learned? | Xem `findings.md` (dữ liệu khớp từng ô `100%`, `128` cột `<=5%`, `34` cột `5–50%`, `8` cột `>50%`, `0` overlap Train–Test, `[1]` = `9.920`, `[2]` báo cáo CV `3.750 ± 810`). |
| What have I done? | Hoàn thành 100% Phase 1: làm sạch dữ liệu, cài môi trường + `matplotlib`, Excel check 4 chữ số thập phân, khóa mốc `[1]`/`[2]`, vẽ 2 biểu đồ kiểm chứng Phase 1 và đẩy lên GitHub. |

---
*Cập nhật tệp này sau khi hoàn tất mỗi phase hoặc khi gặp lỗi mới.*
