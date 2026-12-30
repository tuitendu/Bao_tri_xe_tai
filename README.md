# Bảo trì Dự báo Xe tải Scania (APS Failure)

> **Đề tài:** *Ảnh hưởng của phương pháp xử lý dữ liệu thiếu đến chi phí quyết định bảo trì xe tải dựa trên dữ liệu cảm biến*  
> **Đơn vị:** Khoa Công nghệ thông tin, Trường Đại học Kỹ thuật – Công nghệ Cần Thơ  
> **Nhóm tác giả:** Nguyễn Phúc Du, Nguyễn Ngọc Sơn, Nguyễn Duy Thái, Huỳnh Hữu Thắng, Lâm Phước Thịnh, Lâm Thanh Toản *(liên hệ: `lttoan@ctuet.edu.vn`)*  
> **Repository:** <https://github.com/tuitendu/Bao_tri_xe_tai>

---

## 1. Tổng quan & Kết quả chính

Dự án triển khai toàn bộ pipeline thực nghiệm Python (`scikit-learn`), kiểm chứng công thức Excel (`< 1e-4`), và bản thảo bài báo XeLaTeX ([`papers/main.tex`](papers/main.tex) → [`papers/main.pdf`](papers/main.pdf)) trên bộ dữ liệu **APS Failure at Scania Trucks** (UCI ID `421`, `60.000` mẫu train / `16.000` mẫu test, `170` cảm biến).

* **Hàm chi phí mục tiêu:** $TC = 10 \cdot FP + 500 \cdot FN$ → ngưỡng kiểm tra tối ưu theo chi phí $\tau^* = \frac{10}{510} \approx 0{,}0196$.
* **Tóm tắt kết quả thực nghiệm (đã kiểm chứng 100%):**
  * **Phương án chọn trên tập Validation (`15.000` xe):** Cây phân lớp (`max_depth=3`) đạt `14.980` trên validation và **`28.720`** trên tập test (`FP=322, FN=51`, giảm `71,79%` so với ngưỡng `0,5`).
  * **Hồi quy Logistic kèm toàn bộ `169` cột đánh dấu thiếu (Phương án B):** Đạt `16.450` trên validation (giảm **`15,47%`** so với chỉ điền trung vị `19.460`) và **`19.640`** trên tập test (`FP=1.114, FN=17`, `Recall = 95,47%`, giảm `81,10%` so với ngưỡng `0,5`).
  * **Ba giả thuyết H1, H2, H3:** Đều được **ủng hộ** (`H1`: cờ thiếu giảm `-15,47%` ở Logistic; `H2`: $\tau^*$ giảm `71,79%–81,10%`; `H3`: chi phí tăng đơn điệu từ `1.795 → 3.800` đv/1.000 xe khi xóa thêm `10%–40%` dữ liệu, mức đầu tư hòa vốn $I_0 = 10.431{,}77$ ở mức `20%`).

---

## 2. Cài đặt & Chạy tái lập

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

## 3. Cấu trúc thư mục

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
    └── figures/fig*.png           # 7 biểu đồ minh họa PNG (Phase 1–4)
```

---

## 4. Quy ước thực nghiệm & Đóng góp Git

| Thành phần | Quy ước bắt buộc |
| :--- | :--- |
| **Dữ liệu gốc (`aps_failure_*_set.csv`)** | **Chỉ đọc**, giữ nguyên làm backup kiểm chứng SHA-256, không commit lên Git. |
| **Tách biệt Train / Test** | Mọi bước fit trung vị, chuẩn hóa, chọn đặc trưng/độ sâu cây chỉ chạy trên `*_training_set_clean.csv` (`75%/25%`); tập test chỉ mở **1 lần** ở Phase 3. |
| **Số liệu & Bảng biểu (`results/`)** | Sinh tự động bởi `run_all.py`, tuyệt đối không sửa tay; luôn chạy `python -m pytest -v` (`19 passed`) trước khi `git push`. |
| **Nhật ký dự án** | Theo dõi lộ trình và quyết định kỹ thuật tại [`task_plan.md`](task_plan.md), [`findings.md`](findings.md) và [`progress.md`](progress.md). |
