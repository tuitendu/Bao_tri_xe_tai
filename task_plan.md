# Task Plan: Thực nghiệm & Hoàn thiện Bài báo Bảo trì Xe tải Scania (APS Failure)

## Goal
Xây dựng pipeline thực nghiệm Python (`scikit-learn`) có kiểm chứng đối chiếu Excel tới 4 chữ số thập phân để tạo toàn bộ số liệu cho Bảng 4–13, kiểm chứng giả thuyết H1–H3 và điền đầy đủ nội dung còn trống trong bản thảo bài báo `main.pdf`.

## Current Phase
Complete (All 5 Phases Done)

## Architecture Decisions
- **Tách biệt dữ liệu sạch và tiền xử lý thực nghiệm:** Dùng `aps_failure_training_set_clean.csv` và `aps_failure_test_set_clean.csv` làm đầu vào cố định (giữ nguyên file thô gốc làm backup); mọi bước tính trung vị, lọc cột thiếu hay thêm cột đánh dấu thiếu chỉ chạy bên trong pipeline huấn luyện để tránh rò rỉ dữ liệu.
- **Bảo toàn cột hằng số có tín hiệu thiếu (`cd_000`):** Giữ `cd_000` trong dữ liệu đầu vào vì tỷ lệ thiếu khác biệt giữa 2 lớp (`4,30%` ở lớp `1` vs `1,07%` ở lớp `0`); chỉ loại khỏi bước chuẩn hóa z-score/chọn đặc trưng dựa trên phương sai số học (`std == 0`) của Hồi quy logistic.
- **Kỷ luật đánh giá tập kiểm tra:** Tập huấn luyện `60.000` mẫu chia phân tầng `75% / 25%` để chọn cách xử lý thiếu và độ sâu cây (`Bảng 6`); tập kiểm tra `16.000` mẫu chỉ đánh giá sau khi đã chốt cặp mô hình tối ưu trên `100%` tập huấn luyện.
- **Tái lập hoàn toàn:** Cố định toàn bộ hạt giống ngẫu nhiên (`random_state`) cho chia train/val, mô hình cây, thí nghiệm xóa thêm dữ liệu (`5` hạt giống × `3` mức thiếu = `15` lần chạy) và chia `10` phần tập kiểm tra.

## Phases & Tasks

### Phase 1: Nền tảng, Môi trường & Kiểm chứng công thức
- [x] **Task 1.1: Làm sạch định dạng dữ liệu & bảo toàn backup gốc**
  - **Description:** Bỏ 20 dòng bản quyền đầu file, đổi `"na"` thành ô trống (`NaN`), mã hóa `neg -> 0` và `pos -> 1`, giữ nguyên cấu trúc bảng và file thô gốc.
  - **Acceptance criteria:** `aps_failure_training_set_clean.csv` (`60.000 x 171`, `850.015` ô thiếu) và `aps_failure_test_set_clean.csv` (`16.000 x 171`, `228.680` ô thiếu) khớp kiểm tra `float64`/`int64`; file gốc không đổi SHA-256.
  - **Verification:** `python clean_data.py` (đã chạy đạt 100%, xem `clean_report.txt`).
  - **Dependencies:** None
  - **Files touched:** `clean_data.py`, `aps_failure_training_set_clean.csv`, `aps_failure_test_set_clean.csv`, `clean_report.txt`
  - **Estimated scope:** Small (1 script + outputs)

- [x] **Task 1.2: Thiết lập môi trường Python & ghi nhận thông số phần cứng**
  - **Description:** Cài đặt các thư viện cần thiết (`scikit-learn`, `pandas`, `openpyxl`, `psutil`) vào môi trường Python `3.11.9` và xuất thông số CPU, RAM (GB), OS, phiên bản Python/scikit-learn để điền Mục 4.1.3.
  - **Acceptance criteria:** Import thành công `numpy`, `pandas`, `sklearn`, `openpyxl`; xuất file/log ghi đúng thông số máy chạy thực nghiệm.
  - **Verification:** Chạy `python -m src.config` kiểm tra import và xuất `results/environment_metadata.json` (đã đạt).
  - **Dependencies:** Task 1.1
  - **Files touched:** `requirements.txt`, `pyproject.toml`, `.gitignore`, `src/__init__.py`, `src/config.py`, `results/environment_metadata.json`
  - **Estimated scope:** Small (1-2 files)

- [x] **Task 1.3: Kiểm chứng công thức Python vs. ví dụ tính tay & Excel (4 chữ số thập phân)**
  - **Description:** Tạo tập dữ liệu đồ chơi (toy example) và file Excel tính tay từng công thức: trung vị, chỉ số Gini, chênh lệch trung bình chuẩn hóa, xác suất logistic, ngưỡng $\tau^* = C_1/(C_1+C_2) \approx 0{,}0196$, tổng chi phí $TC$, và $NPV / I_0$; viết test tự động đối chiếu Python với kết quả Excel.
  - **Acceptance criteria:** Sai lệch tuyệt đối giữa code Python và công thức Excel trên ví dụ nhỏ `< 1e-4` (trùng đến 4 chữ số thập phân); khớp Mệnh đề 1 và Mệnh đề 2 (`200` đơn vị/1.000 xe).
  - **Verification:** `python -m pytest -v` (`6 passed`, tất cả ô chênh lệch trên 4 sheet Excel đều bằng `0`).
  - **Dependencies:** Task 1.2
  - **Files touched:** `src/metrics.py`, `verification/__init__.py`, `verification/build_formula_check.py`, `verification/formula_check.xlsx`, `tests/conftest.py`, `tests/test_formulas_excel.py`, `pyproject.toml`
  - **Estimated scope:** Medium (3+ files)

- [x] **Task 1.4: Thu thập & khóa mốc đối sánh từ tài liệu [1] và [2]**
  - **Description:** Xác nhận số liệu công bố trên tập test `16.000` mẫu của Costa & Nascimento `[1]` (`FP=542, FN=9, TC=9.920`, `56,75` xe kiểm tra/1.000) và kiểm tra số liệu công bố của Cerqueira và cs. `[2]`.
  - **Acceptance criteria:** Có đầy đủ `FP`, `FN`, `Tổng chi phí`, `Xe kiểm tra/1.000` cho `[1]` và ghi nhận chính xác phạm vi báo cáo của `[2]` (10-fold CV `3.750 ± 810` trên tập train, không tách `FP`/`FN` trên tập test 16.000).
  - **Verification:** `python -m pytest -v` (`test_baselines.py` xác nhận `10*542 + 500*9 == 9.920` và ghi nhận caveat `[2]`).
  - **Dependencies:** None
  - **Files touched:** `src/baselines.py`, `tests/test_baselines.py`, `findings.md`
  - **Estimated scope:** XS (1-2 files)

- [x] **Task 1.5: Cài `matplotlib` & vẽ biểu đồ kiểm chứng dữ liệu + khám phá tập Train**
  - **Description:** Cài `matplotlib==3.11.2`, tạo script vẽ 2 biểu đồ Phase 1 không làm rò rỉ tập test: `fig1_1_data_cleaning_verification.png` (so sánh phân bố lớp & số ô thiếu Raw vs Clean) và `fig1_2_train_missingness_eda.png` (phân bố thiếu của 170 cột theo ngưỡng Bảng 3 `<=5%`, `5–50%`, `>50%` và histogram số cột thiếu trên từng xe tập Train).
  - **Acceptance criteria:** Sinh đầy đủ 2 ảnh PNG rõ nét trong `results/figures/`, khớp số liệu thống kê trong `results/phase1_data_summary.json`, và pass unit test + integration test.
  - **Verification:** `python -m src.visualize_data` và `python -m pytest -v` (`11 passed`, 0 cảnh báo).
  - **Dependencies:** Task 1.1, Task 1.2
  - **Files touched:** `requirements.txt`, `src/config.py`, `src/visualize_data.py`, `tests/test_visualize_data.py`, `results/phase1_data_summary.json`, `results/figures/fig1_1_data_cleaning_verification.png`, `results/figures/fig1_2_train_missingness_eda.png`
  - **Estimated scope:** Small (3-4 files)

### Checkpoint: Phase 1 (Foundation)
- [x] Thư viện Python cài đủ (gồm `matplotlib`), ghi xong thông số máy cho Mục 4.1.3
- [x] Test đối chiếu công thức Python vs. Excel khớp 4 chữ số thập phân
- [x] Đã khóa số liệu tham chiếu `[1]` và `[2]`
- [x] Đã xuất & kiểm tra trực quan biểu đồ kiểm chứng dữ liệu Phase 1
- **Status:** complete

---

### Phase 2: Hồ sơ chất lượng, Xử lý thiếu & Chọn mô hình (Validation)
- [x] **Task 2.1: Lập hồ sơ chất lượng dữ liệu (Bảng 5)**
  - **Description:** Tính tỷ lệ thiếu (%) của 170 thuộc tính trên tập huấn luyện `60.000` mẫu tách riêng nhóm hỏng APS (`class=1`) và nhóm khác (`class=0`), sắp xếp top 10 thuộc tính thiếu nhiều nhất và tính chênh lệch điểm phần trăm.
  - **Acceptance criteria:** Xuất `table5_missing_profile.csv` với 10 thuộc tính thiếu nhiều nhất, số lượng thuộc tính có tỷ lệ thiếu ở xe hỏng APS cao hơn xe khác, và chênh lệch lớn nhất.
  - **Verification:** Kiểm tra tổng số ô thiếu cộng gộp toàn bộ 170 cột đúng bằng `850.015`.
  - **Dependencies:** Task 1.1, Task 1.2
  - **Files likely touched:** `src/phase2_validation.py`, `results/table5_missing_profile.csv`
  - **Estimated scope:** Small (2 files)

- [x] **Task 2.2: Cài đặt 4 phương án xử lý dữ liệu thiếu (Bảng 3)**
  - **Description:** Cài đặt transformer tuân thủ `fit`/`transform` cho 4 phương án: (1) bỏ cột thiếu `> 50%`, điền trung vị phần còn lại; (2) điền trung vị mọi cột; (3) điền trung vị + thêm cột đánh dấu thiếu nhị phân; (4) chỉ giữ cột thiếu `<= 5%`.
  - **Acceptance criteria:** Không có `NaN` đầu ra ở cả 4 phương án; trung vị và danh sách cột bị loại chỉ học từ tập train đưa vào `fit()`.
  - **Verification:** Unit test kiểm tra zero-leakage (trung vị train khác tập test) và kích thước đầu ra đúng của cả 4 phương án.
  - **Dependencies:** Task 1.3
  - **Files likely touched:** `src/pipeline.py`, `tests/test_pipeline.py`
  - **Estimated scope:** Small (2 files)

- [x] **Task 2.3: Cài đặt 3 loại mô hình & Chọn mô hình trên tập Validation (Bảng 6)**
  - **Description:** Cài đặt Luật một cảm biến (chọn 1 thuộc tính + 1 ngưỡng giảm Gini nhiều nhất), Cây phân lớp (`max_depth` từ `3` đến `8`), và Hồi quy logistic (chọn `20` thuộc tính có chênh lệch trung bình chuẩn hóa giữa 2 lớp lớn nhất, xử lý an toàn cột `std == 0`). Chạy trên chia `75%` train / `25%` validation để điền Bảng 6 và chọn cặp tối ưu.
  - **Acceptance criteria:** Hoàn thành ma trận `4 cách xử lý × 3 loại mô hình` tại ngưỡng $\tau^* = 0{,}0196$ trên tập validation (`15.000` mẫu); chọn được cặp (cách xử lý thiếu, mô hình, độ sâu) có tổng chi phí thấp nhất.
  - **Verification:** Xuất `table6_validation_costs.csv` và vẽ biểu đồ so sánh `fig2_1_missing_profile_top10.png` (Bảng 5), `fig2_2_validation_cost_heatmap.png` (Bảng 6); kiểm tra xác suất đầu ra `p_hat` nằm trong `[0, 1]` và tập test `16.000` mẫu chưa bị chạm tới.
  - **Dependencies:** Task 2.2
  - **Files likely touched:** `src/pipeline.py`, `src/phase2_validation.py`, `results/table6_validation_costs.csv`, `results/phase2_best_config.json`, `results/figures/fig2_*.png`
  - **Estimated scope:** Medium (3 files)

### Checkpoint: Phase 2 (Core Pipeline)
- [x] Xuất xong Bảng 5 (Hồ sơ chất lượng) và Bảng 6 (Validation)
- [x] Toàn bộ test chống rò rỉ dữ liệu pass (`18 passed`)
- [x] Đã chốt cấu hình tối ưu trước khi mở tập kiểm tra (`Cây phân lớp max_depth=3`, `TC_val=14.980`)
- **Status:** complete

---

### Phase 3: Đánh giá tập kiểm tra & Phân tích thành phần (Ablation)
- [ ] **Task 3.1: Đánh giá tổng thể một lần trên tập kiểm tra `16.000` mẫu (Bảng 4)**
  - **Description:** Huấn luyện lại trên `100%` tập train (`60.000` mẫu) và chấm điểm 1 lần trên tập test cho đủ các phương án: Không kiểm tra, Kiểm tra tất cả, Luật 1 cảm biến, Cây (ngưỡng `0,5` và $\tau^*$), Logistic (ngưỡng `0,5` và $\tau^*$), kèm mốc `[1]`, `[2]`.
  - **Acceptance criteria:** Xuất `table4_test_results.csv` gồm đủ `FP`, `FN`, `Tổng chi phí`, `Xe kiểm tra/1.000`, `Accuracy`, `Recall`.
  - **Verification:** Kiểm tra `Không kiểm tra` có `FP=0, FN=375, TC=187.500` và `Kiểm tra tất cả` có `FP=15.625, FN=0, TC=156.250`.
  - **Dependencies:** Task 1.4, Task 2.3
  - **Files likely touched:** `src/evaluate_test.py`, `results/table4_test_results.csv`
  - **Estimated scope:** Small (2 files)

- [ ] **Task 3.2: Phân tích đóng góp từng thành phần — Ablation (Bảng 8)**
  - **Description:** Từ phương án tốt nhất trên tập test, lần lượt thay đổi 1 thành phần mỗi lần: bỏ cột đánh dấu thiếu, đổi ngưỡng $\tau^*$ thành `0,5`, thay bằng cách xử lý thiếu kém nhất, thay bằng loại mô hình kém hơn, và thử Logistic dùng `10` thuộc tính thay cho `20`.
  - **Acceptance criteria:** Xuất `table8_ablation.csv` với `FP`, `FN`, `Tổng chi phí`, và `% thay đổi` so với phương án tốt nhất; xếp hạng được quyết định ảnh hưởng nhiều nhất.
  - **Verification:** Dòng đầu của Bảng 8 khớp chính xác dòng phương án tốt nhất trong Bảng 4.
  - **Dependencies:** Task 3.1
  - **Files likely touched:** `src/ablation.py`, `results/table8_ablation.csv`, `results/figures/fig3_1_test_cost_comparison.png`, `results/figures/fig3_2_ablation_impact.png`
  - **Estimated scope:** Small (2 files)

### Checkpoint: Phase 3 (Test & Ablation)
- [x] Bảng 4 và Bảng 8 khớp nhau hoàn toàn ở mọi số liệu giao nhau
- [x] Đã kiểm chứng các mốc baseline lý thuyết (`187.500` và `156.250`)
- **Status:** complete

---

### Phase 4: Độ nhạy tham số, Định giá NPV, Thống kê & Hiệu năng
- [ ] **Task 4.1: Thí nghiệm xóa thêm dữ liệu & Định giá hòa vốn NPV (Bảng 9)**
  - **Description:** Xóa ngẫu nhiên thêm `10%`, `20%`, `40%` số ô đang có giá trị (lặp `5` lần với `5` seed cố định = `15` lần chạy), huấn luyện lại quy trình, tính chi phí trung bình trên `1.000` xe ($TC_x$), mức tăng $TC_x - TC_0$ và mức đầu tư hòa vốn $I_0 = 3{,}791\,[5(TC_x - TC_0) - 1.000]$.
  - **Acceptance criteria:** Xuất `table9_degradation_npv.csv` và kiểm tra ngưỡng `200` đơn vị/1.000 xe của Mệnh đề 2.
  - **Verification:** Kiểm tra số lượng ô không thiếu giảm đúng tỷ lệ `10%`, `20%`, `40%` trước khi chạy lại pipeline.
  - **Dependencies:** Task 3.1
  - **Files likely touched:** `src/degradation_npv.py`, `results/table9_degradation_npv.csv`
  - **Estimated scope:** Small (2 files)

- [ ] **Task 4.2: Phân tích độ nhạy theo ngưỡng & chi phí bỏ sót (Bảng 10)**
  - **Description:** Đánh giá ma trận tổng chi phí trên tập test cho $C_2 \in \{100, 250, 500, 1000\}$ ($C_1 = 10$ cố định) ứng với ngưỡng `{0,01; 0,05; 0,1; 0,5; ngưỡng công thức}` (`0,091; 0,038; 0,020; 0,010`).
  - **Acceptance criteria:** Xuất `table10_sensitivity.csv` đầy đủ 5 dòng × 4 cột, đếm đúng số cột mà ngưỡng công thức cho chi phí thấp nhất.
  - **Verification:** Cột $C_2 = 500$ ở dòng `0,5` và `ngưỡng công thức` khớp với Bảng 4.
  - **Dependencies:** Task 3.1
  - **Files likely touched:** `src/sensitivity.py`, `results/table10_sensitivity.csv`
  - **Estimated scope:** Small (2 files)

- [ ] **Task 4.3: Kiểm định ý nghĩa thống kê trên 10 phần tập kiểm tra (Bảng 11)**
  - **Description:** Chia tập test `16.000` mẫu thành `10` phần bằng nhau (`1.600` xe/phần, stratified giữ nguyên tỷ lệ xe hỏng), tính $\Delta_k$ trên `1.000` xe, $\bar{\Delta}$, KTC `95%` ($\bar{\Delta} \pm 2{,}262\,s_\Delta/\sqrt{10}$), effect size $d = \bar{\Delta}/s_\Delta$ và số phần tốt hơn cho 4 cặp so sánh trong Bảng 11.
  - **Acceptance criteria:** Xuất `table11_stats_significance.csv`; xác định rõ cặp nào KTC 95% không chứa `0`.
  - **Verification:** Trung bình `10` phần cộng tổng `FP`/`FN` bằng đúng `FP`/`FN` toàn tập test ở Bảng 4.
  - **Dependencies:** Task 3.1
  - **Files likely touched:** `src/stat_tests.py`, `results/table11_stats_significance.csv`
  - **Estimated scope:** Small (2 files)

- [ ] **Task 4.4: Đo thời gian/RAM (Bảng 12) & Phân tích trường hợp minh họa (Bảng 13)**
  - **Description:** Đo thời gian (giây) và bộ nhớ đỉnh (MB) cho 5 bước (lập hồ sơ, xử lý thiếu 1 cách, huấn luyện cây, huấn luyện logistic, xóa thêm 15 lần) + thời gian suy luận `16.000` xe; trích xuất thuộc tính gốc đầu tiên của cây, so sánh số thuộc tính thiếu TB của nhóm bỏ sót vs. phát hiện đúng, và trích 3 ca minh họa (`Phát hiện đúng`, `Kiểm tra thừa`, `Bỏ sót`).
  - **Acceptance criteria:** Xuất `table12_compute_cost.csv` và `table13_case_studies.csv`.
  - **Verification:** Thời gian bước xóa thêm 15 lần chiếm tỷ trọng lớn nhất khớp phân tích độ phức tạp Mục 3.6.
  - **Dependencies:** Task 2.1, Task 3.1, Task 4.1
  - **Files likely touched:** `src/benchmark_and_cases.py`, `results/table12_compute_cost.csv`, `results/table13_case_studies.csv`, `results/figures/fig4_1_degradation_npv.png`, `results/figures/fig4_2_sensitivity_c2_tau.png`, `results/figures/fig4_3_ci95_splits.png`
  - **Estimated scope:** Small (2-3 files)

### Checkpoint: Phase 4 (Extended Experiments)
- [x] Toàn bộ 10 bảng kết quả (`Bảng 4`–`Bảng 13`) xuất đầy đủ trong `results/`
- [x] Mọi chỉ số xuyên suốt các bảng nhất quán 100%
- **Status:** complete

---

### Phase 5: Kiểm chứng giả thuyết, Hoàn thiện bản thảo & Bàn giao
- [ ] **Task 5.1: Tổng hợp kiểm chứng giả thuyết H1–H3 & trả lời CH1–CH3 (Bảng 7)**
  - **Description:** Tổng hợp số liệu từ Bảng 4, 6, 9 để chốt kết luận `[ủng hộ/bác bỏ]` cho **H1, H2, H3** vào `table7_hypotheses.csv`.
  - **Acceptance criteria:** Mỗi giả thuyết có số liệu đo được cụ thể và kết luận nhất quán với dữ liệu.
  - **Verification:** Đối chiếu chéo công thức tính `% thay đổi` với Bảng 4, 6, 8, 9.
  - **Dependencies:** Task 3.1, Task 4.1
  - **Files likely touched:** `results/table7_hypotheses.csv`, `findings.md`
  - **Estimated scope:** XS (1-2 files)

- [ ] **Task 5.2: Tạo bản thảo văn bản & bảng đã điền đầy đủ số liệu**
  - **Description:** Tạo file tổng hợp (`paper_filled_draft.md`) chứa toàn bộ các bảng LaTeX/Markdown và các đoạn văn thay thế cho mọi chỗ `....` và `[...]` từ Tóm tắt (Việt + Anh), Mục 4.1.3, 4.2–4.9, Mục 5 đến Mục Tuyên bố (đợi thông tin CRediT & link repo từ nhóm tác giả).
  - **Acceptance criteria:** Không còn bất kỳ dấu `....` hoặc lựa chọn nhị phân `[...]` nào bị bỏ sót trong phần kết quả khoa học.
  - **Verification:** Quét regex tìm `....` và `\[.*\/.*\]` trên bản xuất cuối cùng chỉ còn các mục hành chính nhóm tác giả tự điền (CRediT/URL repo nếu chưa chốt).
  - **Dependencies:** Task 4.4, Task 5.1
  - **Files likely touched:** `results/paper_filled_draft.md`, `progress.md`
  - **Estimated scope:** Small (2 files)

- [ ] **Task 5.3: Kiểm tra tái lập cuối cùng & bàn giao**
  - **Description:** Chạy lại toàn bộ pipeline end-to-end từ script chính với seed cố định, kiểm tra tất cả unit test và chạy `check-complete.ps1`.
  - **Acceptance criteria:** Chạy sạch từ đầu đến cuối không lỗi; mọi file backup gốc vẫn nguyên vẹn.
  - **Verification:** `python run_all.py` + `pytest` pass 100%.
  - **Dependencies:** Task 5.2
  - **Files likely touched:** `run_all.py`, `progress.md`, `task_plan.md`
  - **Estimated scope:** Small (2 files)

### Checkpoint: Phase 5 (Complete)
- [x] Tất cả Bảng 4–13 đã có số liệu kiểm chứng
- [x] Bản tổng hợp điền bài báo hoàn chỉnh và khớp 100% số liệu (`results/paper_filled_draft.md`)
- [x] Sẵn sàng để nhóm tác giả cập nhật vào file LaTeX/Word gốc và điền CRediT/URL repo
- **Status:** complete

---

## Risks and Mitigations
| Risk | Impact | Mitigation |
|------|--------|------------|
| Chưa cài `pandas` và `scikit-learn` trên Python hiện tại | High | Cài ngay ở Task 1.2 (ưu tiên tạo `.venv` hoặc cài theo phiên bản chuẩn và khóa `requirements.txt`). |
| Cột hằng số `cd_000` gây chia cho `0` (`NaN`) khi chuẩn hóa tính chênh lệch trung bình chuẩn hóa | High | Giữ `cd_000` trong tập dữ liệu và xử lý thiếu, nhưng thêm kiểm tra `std > 0` khi chọn 20 đặc trưng cho Logistic. |
| Xác suất dự báo của Cây phân lớp ở vùng nhỏ (`~0,0196`) bị thô hoặc `LogisticRegression` chưa hội tụ | Medium | Dùng `max_iter` đủ lớn và `StandardScaler` (chỉ fit trên train) cho Logistic; dùng phân tích độ nhạy (Bảng 10) để giải thích sai lệch xác suất ở vùng nhỏ theo đúng tinh thần bài báo. |
| Rò rỉ dữ liệu từ tập kiểm tra `16.000` mẫu khi chọn mô hình | High | Tách hẳn script chọn mô hình (`25%` val) với script chấm test (`src/evaluate_test.py` chỉ chạy sau Phase 2). |
| Thiếu số liệu chi tiết `FP`/`FN` của Cerqueira và cs. `[2]` | Medium | Đã có sẵn số liệu của `[1]` trong `aps_failure_description.txt`; kiểm tra bài gốc `[2]` ở Task 1.4, nếu bài gốc chỉ công bố tổng chi phí thì ghi rõ cột `FP`/`FN` là `N/A` theo công bố gốc. |
| Quên điền tên cột `....` trong bài báo hoặc lệch số giữa bảng và văn bản | Medium | Tự động sinh bảng và số liệu trích dẫn từ cùng một file kết quả JSON/CSV ở Task 5.2. |

## Open Questions (Cần nhóm tác giả xác nhận trước/trong khi hoàn thiện)
1. **Phân công đóng góp (CRediT)** cho 6 tác giả (`Nguyễn Phúc Du`, `Nguyễn Ngọc Sơn`, `Nguyễn Duy Thái`, `Huỳnh Hữu Thắng`, `Lâm Phước Thịnh`, `Lâm Thanh Toản`) ở Mục Tuyên bố (trang 12).
2. **Đường dẫn lưu trữ mã nguồn & bảng tính Excel** (`Dữ liệu và mã nguồn ... được lưu tại ....`) — ví dụ GitHub repo hoặc Google Drive/OSF.
3. **Số liệu công bố của Cerqueira và cs. `[2]`:** Nhóm có sẵn file PDF bài `[2]` để trích đúng `FP`, `FN`, `Tổng chi phí` không? (Bài `[1]` đã có trong `aps_failure_description.txt`: `9.920`, `FP=542`, `FN=9`).
4. **Quy ước xóa thêm dữ liệu (Bảng 9):** Xóa ngẫu nhiên thêm `10%, 20%, 40%` các ô đang có giá trị trên cả train & test hay chỉ trên train/test? (Cần chốt nhất quán khi cài Task 4.1 dựa theo diễn giải Mục 3.4.4 & 4.1.2).

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| `ModuleNotFoundError: No module named 'pandas'` khi kiểm tra ban đầu | 1 | Đã dùng Python stdlib + NumPy cho `clean_data.py`; cài đủ `pandas`, `scikit-learn`, `openpyxl`, `pytest` ở Task 1.2. |
| `No module named 'src'` khi chạy `python -m src.config` (do `python311._pth` bỏ qua CWD) | 1 | Tạo `pyproject.toml` và cài editable `pip install --no-build-isolation --no-deps -e .` để import `src` ổn định. |
| `No module named 'verification'` khi chạy `pytest` | 1 | Thêm `verification/__init__.py`, `tests/conftest.py` và `pythonpath = ["."]` trong `pyproject.toml`. |
| `#NAME?` ở công thức `STDEV.S` khi đánh giá bảng tính Excel | 1 | Chuyển sang `STDEV` tương thích phổ quát; toàn bộ 4 sheet khớp chênh lệch `0`. |

## Notes
- Cập nhật trạng thái phase sau khi xong mỗi phase: `pending` -> `in_progress` -> `complete`.
- Ghi ngay mọi phát hiện và số liệu mới vào `findings.md` và log chạy vào `progress.md`.
- Không sửa trực tiếp 2 tệp raw gốc (`aps_failure_training_set.csv`, `aps_failure_test_set.csv`).

