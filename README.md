# Bảo trì Dự báo Xe tải Scania (APS Failure)

> **Đề tài:** *Ảnh hưởng của phương pháp xử lý dữ liệu thiếu đến chi phí quyết định bảo trì xe tải dựa trên dữ liệu cảm biến*  
> **Đơn vị:** Khoa Công nghệ thông tin, Trường Đại học Kỹ thuật – Công nghệ Cần Thơ  
> **Nhóm tác giả:** Nguyễn Phúc Du, Nguyễn Ngọc Sơn, Nguyễn Duy Thái, Huỳnh Hữu Thắng, Lâm Phước Thịnh, Lâm Thanh Toản *(liên hệ: `lttoan@ctuet.edu.vn`)*  
> **Repository:** <https://github.com/tuitendu/Bao_tri_xe_tai>

---

## 1. Tổng quan & Kết quả chính

Dự án triển khai toàn bộ pipeline thực nghiệm Python (`scikit-learn`), kiểm chứng công thức Excel (`< 1e-4`), và bản thảo bài báo XeLaTeX ([`papers/main.tex`](papers/main.tex) → [`papers/main.pdf`](papers/main.pdf)) trên bộ dữ liệu **APS Failure at Scania Trucks** (UCI ID `421`, `60.000` mẫu train / `16.000` mẫu test, `170` cảm biến).

* **Hàm chi phí mục tiêu:** $TC = 10 \cdot FP + 500 \cdot FN$ → ngưỡng kiểm tra tối ưu theo chi phí $\tau^* = \frac{10}{510} \approx 0{,}0196$.

### Kết quả kiểm chứng giả thuyết (Bảng 7)
| Giả thuyết | Đại lượng kiểm tra | Kết quả đo được | Kết luận |
| :---: | :--- | :--- | :---: |
| **H1** | Thay đổi chi phí khi thêm cột đánh dấu thiếu (so với điền trung vị, Bảng 6) | Cây: `0,00%`; Logistic: **`-15,47%`** | **Ủng hộ** |
| **H2** | Thay đổi chi phí khi dùng ngưỡng $\tau^* = 0{,}0196$ thay cho `0,5` (Bảng 4) | Cây: **`-71,79%`**; Logistic: **`-81,10%`** | **Ủng hộ** |
| **H3** | Chi phí trên 1.000 xe khi xóa thêm `0%`, `10%`, `20%`, `40%` dữ liệu (Bảng 9) | `1.795,00` → `2.083,12` → `2.545,38` → `3.800,12` | **Ủng hộ** |

### Kết quả chính trên tập kiểm tra `16.000` xe (Bảng 4)
| Phương án | FP | FN | Tổng chi phí | Xe kiểm tra/1.000 | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Không kiểm tra xe nào | `0` | `375` | `187.500` | `0,00` | `0,00%` |
| Kiểm tra tất cả | `15.625` | `0` | `156.250` | `1.000,00` | `100,00%` |
| Luật một cảm biến (`bj_000`) | `287` | `104` | `54.870` | `34,88` | `72,27%` |
| Cây (`d=3`), ngưỡng `0,5` | `31` | `203` | `101.810` | `12,69` | `45,87%` |
| **Cây (`d=3`), ngưỡng $\tau^*$** *(chọn trên Validation)* | `322` | `51` | **`28.720`** | `40,38` | `86,40%` |
| Logistic (`20` đặc trưng + `169` cờ thiếu), ngưỡng `0,5` | `44` | `207` | `103.940` | `13,25` | `44,80%` |
| **Logistic (`20` đặc trưng + `169` cờ thiếu), ngưỡng $\tau^*$** | `1.114` | `17` | **`19.640`** | `92,00` | `95,47%` |
| Mốc tham chiếu `[1]` (Costa & Nascimento, IDA 2016) | `542` | `9` | `9.920` | `56,75` | `97,60%` |

*(Số liệu đầy đủ Bảng 4–13 xem trong [`results/`](results/) và bản thảo [`papers/main.pdf`](papers/main.pdf)).*

---

## 2. Biểu đồ kết quả thực nghiệm

### Dữ liệu & Khám phá thiếu dữ liệu (Phase 1–2)
| Kiểm chứng làm sạch dữ liệu | Phân bố thiếu dữ liệu tập Train |
| :---: | :---: |
| ![Kiểm chứng Raw vs Clean](results/figures/fig1_1_data_cleaning_verification.png) | ![EDA dữ liệu thiếu Train](results/figures/fig1_2_train_missingness_eda.png) |

| Top 10 thuộc tính thiếu nhiều nhất (Bảng 5) | Ma trận chi phí Validation 4×3 (Bảng 6) |
| :---: | :---: |
| ![Top 10 thuộc tính thiếu](results/figures/fig2_1_missing_profile_top10.png) | ![Heatmap chi phí Validation](results/figures/fig2_2_validation_cost_heatmap.png) |

### Đánh giá tập kiểm tra & Phân tích thành phần (Phase 3)
| Tổng chi phí trên 16.000 xe test (Bảng 4) | Phân tích đóng góp thành phần — Ablation (Bảng 8) |
| :---: | :---: |
| ![So sánh chi phí tập Test](results/figures/fig3_1_test_cost_comparison.png) | ![Phân tích Ablation](results/figures/fig3_2_ablation_impact.png) |

### Định giá NPV, Độ nhạy & Ý nghĩa thống kê (Phase 4)
| Xóa thêm dữ liệu & Đầu tư hòa vốn NPV (Bảng 9) | Độ nhạy theo $C_2$ và ngưỡng (Bảng 10) |
| :---: | :---: |
| ![Xóa thêm dữ liệu & NPV](results/figures/fig4_1_degradation_npv.png) | ![Độ nhạy C2 và ngưỡng](results/figures/fig4_2_sensitivity_c2_tau.png) |

![Khoảng tin cậy 95% trên 10 phần tập kiểm tra](results/figures/fig4_3_ci95_splits.png)

---

## 3. Cài đặt & Chạy tái lập

### Yêu cầu môi trường
* **Python:** `3.11+` (đã kiểm chứng trên `Python 3.13.7`, `scikit-learn 1.8.0`, `numpy 2.4.2`, `pandas 3.0.0`).
* **Dữ liệu gốc:** Tải **APS Failure at Scania Trucks** tại [UCI ID 421](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks) (`doi:10.24432/C51S51`) và đặt 2 file sau vào thư mục gốc dự án *(được `.gitignore` loại trừ khỏi Git)*:
  * `aps_failure_training_set.csv`
  * `aps_failure_test_set.csv`

### Các bước chạy từ đầu
```powershell
# 1. Cài đặt thư viện & gói dự án (editable)
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# 2. Làm sạch định dạng CSV (giữ nguyên 2 file gốc làm backup)
python clean_data.py

# 3. Chạy toàn bộ thực nghiệm (Phase 2 -> Phase 5) và kiểm thử đối chiếu
python run_all.py
python -m pytest -v
```

### Biên dịch lại bài báo PDF *(tùy chọn, cần XeLaTeX / MiKTeX)*
```powershell
xelatex -interaction=nonstopmode -output-directory=papers papers/main.tex
xelatex -interaction=nonstopmode -output-directory=papers papers/main.tex
```

---

## 4. Cấu trúc thư mục

```text
Bao_tri_xe_tai/
├── clean_data.py                  # Tiền xử lý CSV thô -> *_clean.csv (bảo toàn cd_000 & NaN)
├── run_all.py                     # Script chạy tái lập toàn bộ Phase 2 -> Phase 5
├── pyproject.toml                 # Cấu hình package src/verification và pytest
├── requirements.txt               # Danh sách thư viện Python
├── aps_failure_description.txt    # Mô tả chuẩn bộ dữ liệu UCI & kết quả top 3 IDA 2016
├── clean_report.txt               # Báo cáo đối chiếu SHA-256 & kiểm tra toàn vẹn dữ liệu
├── papers/
│   ├── main.tex                   # Mã nguồn bài báo XeLaTeX (đã điền số liệu màu đỏ \kq{...})
│   └── main.pdf                   # Bản PDF 14 trang đã biên dịch
├── src/
│   ├── config.py                  # Tham số bài toán & thu thập cấu hình phần cứng/phần mềm
│   ├── metrics.py                 # Công thức TC, tau*, Gini, NMD, logistic NLL, NPV/I0, CI 95%
│   ├── baselines.py               # Mốc đối sánh [1] (Costa 2016) & [2] (Cerqueira 2016 CV)
│   ├── pipeline.py                # 4 phương án xử lý thiếu (fit/transform) & 3 mô hình
│   ├── visualize_data.py          # Phase 1: Biểu đồ kiểm chứng làm sạch & EDA tập Train
│   ├── phase2_validation.py       # Phase 2: Hồ sơ thiếu (Bảng 5) & Validation 75/25 (Bảng 6)
│   ├── phase3_test_ablation.py    # Phase 3: Chấm Test 1 lần (Bảng 4) & Ablation (Bảng 8)
│   ├── phase4_extended.py         # Phase 4: Xóa thêm/NPV, Độ nhạy, CI 95%, Hiệu năng, Ca (Bảng 9–13)
│   └── phase5_report.py           # Phase 5: Kiểm chứng giả thuyết H1–H3 (Bảng 7)
├── verification/
│   ├── build_formula_check.py     # Sinh sổ tính đối chiếu công thức Python vs Excel
│   └── formula_check.xlsx         # Sổ tính 4 sheet (sai lệch < 1e-4)
├── tests/                         # 19 unit & integration tests (zero-leakage, Excel, cross-table)
└── results/
    ├── table4..table13*.csv       # Toàn bộ bảng kết quả thực nghiệm (Bảng 4–13)
    ├── *.json                     # Metadata môi trường & tóm tắt từng phase
    └── figures/fig*.png           # 9 biểu đồ minh họa PNG (Phase 1–4)
```

---

## 5. Quy ước thực nghiệm & Đóng góp Git

| Thành phần | Quy ước bắt buộc |
| :--- | :--- |
| **Dữ liệu gốc (`aps_failure_*_set.csv`)** | **Chỉ đọc**, giữ nguyên làm backup kiểm chứng SHA-256, không commit lên Git. |
| **Tách biệt Train / Test** | Mọi bước fit trung vị, chuẩn hóa, chọn đặc trưng/độ sâu cây chỉ chạy trên `*_training_set_clean.csv` (`75%/25%`); tập test chỉ mở **1 lần** ở Phase 3. |
| **Số liệu & Bảng biểu (`results/`)** | Sinh tự động bởi `run_all.py`, tuyệt đối không sửa tay; luôn chạy `python -m pytest -v` (`19 passed`) trước khi `git push`. |
| **Nhật ký dự án** | Theo dõi lộ trình và quyết định kỹ thuật tại [`task_plan.md`](task_plan.md), [`findings.md`](findings.md) và [`progress.md`](progress.md). |
