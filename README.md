# Bảo trì Dự báo Xe tải Scania dựa trên Dữ liệu Cảm biến (APS Failure)

> **Đề tài:** *Ảnh hưởng của phương pháp xử lý dữ liệu thiếu đến chi phí quyết định bảo trì xe tải dựa trên dữ liệu cảm biến*  
> (*The effect of missing data treatment on the cost of sensor-based truck maintenance decisions*)  
> **Đơn vị:** Khoa Công nghệ thông tin, Trường Đại học Kỹ thuật – Công nghệ Cần Thơ  
> **Nhóm tác giả:** Nguyễn Phúc Du, Nguyễn Ngọc Sơn, Nguyễn Duy Thái, Huỳnh Hữu Thắng, Lâm Phước Thịnh, Lâm Thanh Toản (Tác giả liên hệ)  
> **Repository:** <https://github.com/tuitendu/Bao_tri_xe_tai>

---

## 1. Giới thiệu dự án

Hệ thống khí nén (**APS – Air Pressure System**) trên xe tải hạng nặng cung cấp khí cho phanh và sang số. Khi hỏng, xe có thể dừng giữa đường, phát sinh chi phí cứu hộ và giao hàng trễ. Dự án này triển khai toàn bộ pipeline thực nghiệm và kiểm chứng số liệu cho bài báo trong `main.pdf`, đánh giá tác động của dữ liệu thiếu trực tiếp bằng **tổng chi phí bảo trì** và **giá trị hiện tại ròng (NPV)** thay vì chỉ dùng các độ đo phân lớp thông thường.

### Mô hình bài toán & Các chỉ số cốt lõi
* **Hàm mục tiêu chi phí (Mục 3.1):**
  $$TC = C_1 \cdot FP + C_2 \cdot FN \quad \text{với } C_1 = 10 \; (\text{kiểm tra thừa}), \; C_2 = 500 \; (\text{bỏ sót xe hỏng})$$
  *(Bỏ sót một xe hỏng tốn gấp **50 lần** kiểm tra thừa một xe).*
* **Ngưỡng kiểm tra theo chi phí (Mệnh đề 1):**
  $$\tau^* = \frac{C_1}{C_1 + C_2} = \frac{10}{510} \approx 0{,}0196$$
* **Ba câu hỏi nghiên cứu:**
  * **CH1:** Cách xử lý giá trị thiếu ảnh hưởng thế nào đến tổng chi phí quyết định kiểm tra? *(So sánh 4 phương án trên 3 mô hình: Luật một cảm biến, Cây phân lớp, Hồi quy logistic).*
  * **CH2:** Ngưỡng theo chi phí ($\tau^* \approx 0{,}0196$) giảm được bao nhiêu chi phí so với ngưỡng mặc định `0,5`?
  * **CH3:** Khi dữ liệu thiếu thêm (`10%`, `20%`, `40%`), chi phí tăng ra sao và mức đầu tư hòa vốn ($I_0$, từ phương trình $NPV$) là bao nhiêu? *(Mốc lý thuyết Mệnh đề 2: thiệt hại phải vượt `200` đơn vị/1.000 xe).*
* **Bộ dữ liệu:** *APS Failure at Scania Trucks* (UCI Machine Learning Repository, ID `421`):
  * Tập huấn luyện: `60.000` mẫu (`59.000` âm `0`, `1.000` dương `1`), `171` cột (`1` nhãn + `170` đặc trưng), tỷ lệ thiếu `8,33%` (`850.015` ô).
  * Tập kiểm tra: `16.000` mẫu (`15.625` âm `0`, `375` dương `1`), `171` cột, tỷ lệ thiếu `8,41%` (`228.680` ô).

---

## 2. Cấu trúc thư mục

```text
hetrogiupquyetdinh/
├── main.pdf                               # Bản thảo bài báo (định nghĩa bài toán, Thuật toán 1, Bảng 4–13)
├── aps_failure_description.txt            # Mô tả chuẩn bộ dữ liệu UCI & kết quả top 3 IDA 2016
├── aps_failure_training_set.csv           # [IGNORED] Dữ liệu thô gốc train (backup, không sửa/push)
├── aps_failure_test_set.csv               # [IGNORED] Dữ liệu thô gốc test (backup, không sửa/push)
├── aps_failure_training_set_clean.csv     # [IGNORED] Bản sạch train sinh bởi clean_data.py
├── aps_failure_test_set_clean.csv         # [IGNORED] Bản sạch test sinh bởi clean_data.py
├── clean_data.py                          # Script tiền xử lý định dạng từ CSV thô -> *_clean.csv
├── clean_report.txt                       # Báo cáo kiểm chứng làm sạch và toàn vẹn SHA-256 backup
├── requirements.txt                       # Danh sách thư viện Python & phiên bản đã khóa
├── pyproject.toml                         # Cấu hình gói src/verification và pytest
├── .gitignore                             # Loại trừ CSV lớn, __pycache__, .venv, *.egg-info
├── task_plan.md                           # Lộ trình 5 phase, danh sách task, tiêu chí nghiệm thu & lỗi
├── findings.md                            # Kiến thức nền, thông số máy, quyết định kỹ thuật & mốc [1]/[2]
├── progress.md                            # Nhật ký phiên làm việc, kết quả test & error log
├── src/
│   ├── __init__.py
│   ├── config.py                          # Tham số bài toán & hàm thu thập cấu hình phần cứng/phần mềm
│   ├── metrics.py                         # Toàn bộ công thức: TC, tau*, Gini, NMD, logistic NLL, NPV/I0, CI
│   ├── baselines.py                       # Mốc đối sánh đã kiểm chứng của [1], top 3 IDA 2016 & [2]
│   └── visualize_data.py                  # [Phase 1] Biểu đồ kiểm chứng Raw vs Clean & EDA tập Train
├── verification/
│   ├── __init__.py
│   ├── build_formula_check.py             # Script sinh sổ tính Excel đối chiếu công thức
│   └── formula_check.xlsx                 # Sổ tính 4 sheet kiểm chứng khớp Python tới 4 chữ số thập phân
├── tests/
│   ├── conftest.py                        # Đảm bảo import root ổn định trên Windows embedded Python
│   ├── test_formulas_excel.py             # Kiểm thử đối chiếu công thức Excel vs Python (< 1e-4)
│   ├── test_baselines.py                  # Kiểm thử tính nhất quán chi phí các mốc đối sánh [1], [2]
│   └── test_visualize_data.py             # Kiểm thử tổng hợp thiếu dữ liệu và sinh biểu đồ Phase 1
└── results/
    ├── environment_metadata.json          # Thông số phần cứng/phần mềm đã xuất cho Mục 4.1.3
    ├── phase1_data_summary.json           # Thống kê kiểm chứng Raw vs Clean và phân bố thiếu Train
    └── figures/                           # Thư mục ảnh biểu đồ PNG phục vụ đối chiếu & bài báo
        ├── fig1_1_data_cleaning_verification.png
        └── fig1_2_train_missingness_eda.png
```

---

## 3. Quy ước tương tác file (BẮT BUỘC tuân thủ)

Để tránh làm hỏng dữ liệu nghiên cứu, rò rỉ tập kiểm tra (*data leakage*) hoặc xung đột khi làm việc nhóm trên Git:

| Nhóm tệp | Các tệp cụ thể | Quy ước tương tác |
| :--- | :--- | :--- |
| **1. Dữ liệu thô gốc (Backup)** | `aps_failure_training_set.csv`, `aps_failure_test_set.csv` | **CHỈ ĐỌC — TUYỆT ĐỐI KHÔNG SỬA, KHÔNG GHI ĐÈ, KHÔNG PUSH**. Giữ nguyên làm bản dự phòng gốc để đối chứng SHA-256. |
| **2. Tài liệu chuẩn & Bản thảo** | `aps_failure_description.txt`, `main.pdf` | **CHỈ ĐỌC** trong quá trình lập trình thực nghiệm để đối chiếu công thức và yêu cầu bảng biểu. |
| **3. Dữ liệu sạch làm việc** | `aps_failure_training_set_clean.csv`, `aps_failure_test_set_clean.csv` | **SINH TỰ ĐỘNG** từ `clean_data.py`, **KHÔNG sửa tay**.<br>• Chỉ dùng `*_training_set_clean.csv` để lập hồ sơ thiếu, tính trung vị, chọn đặc trưng/độ sâu cây (`75%/25%`) và huấn luyện.<br>• Tập `*_test_set_clean.csv` là **hold-out độc lập**, tuyệt đối không dùng để fit trung vị hay chọn siêu tham số; chỉ dùng ở bước chấm điểm cuối & phân tích sau khi chốt mô hình.<br>• Không xóa cột `cd_000` ở bước dữ liệu sạch vì tỷ lệ thiếu của cột này khác biệt giữa 2 lớp (`4,30%` vs `1,07%`). |
| **4. Kế hoạch & Nhật ký (Working Memory)** | `task_plan.md`, `findings.md`, `progress.md` | **ĐỌC TRƯỚC KHI CODE, CẬP NHẬT SAU MỖI PHASE/LỖI**. Đánh dấu trạng thái phase (`pending` → `in_progress` → `complete`), ghi quyết định kỹ thuật vào `findings.md` và log chạy test vào `progress.md`. |
| **5. Mã nguồn & Kiểm thử** | `clean_data.py`, `src/*.py`, `verification/*.py`, `tests/*.py` | **NƠI CHỈNH SỬA & PHÁT TRIỂN CHÍNH**. Mọi công thức mới thêm vào `src/` đều phải giữ hàm tinh gọn, tách module rõ và có unit test trong `tests/`. |
| **6. Kết quả đầu ra & Biểu đồ** | `results/*.json`, `results/*.csv`, `results/figures/*.png`, `clean_report.txt`, `verification/formula_check.xlsx` | **SINH TỰ ĐỘNG BỞI SCRIPT**, không chỉnh sửa số liệu thủ công bằng tay để đảm bảo tái lập 100% và khớp giữa bảng với hình vẽ. Cho phép commit các file bảng tổng hợp và ảnh `.png` lên Git để cả nhóm xem và đưa vào bài báo. |

---

## 4. Hướng dẫn cài đặt & cấu hình môi trường

### 4.1. Yêu cầu hệ thống & Môi trường tham chiếu
* **Python:** `3.11+` (môi trường thực nghiệm tham chiếu: `Python 3.11.9`).
* **Thư viện chính (khóa trong `requirements.txt`):** `numpy==2.4.6`, `pandas==3.1.2`, `scipy==1.17.1`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`, `openpyxl==3.1.5`, `psutil==7.2.2`, `pytest==9.2.0`.

### 4.2. Các bước cài đặt cho thành viên mới (`git clone`)

1. **Clone repository:**
   ```powershell
   git clone https://github.com/tuitendu/Bao_tri_xe_tai.git
   cd Bao_tri_xe_tai
   ```

2. **(Khuyên dùng) Tạo và kích hoạt môi trường ảo (tùy chọn):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(Lưu ý: nếu chạy trực tiếp Python hệ thống trên Windows bản nhúng có tệp `._pth`, bước cài editable ở mục 4 bên dưới sẽ đảm bảo vẫn import được `src` và `verification`).*

3. **Cài đặt các gói phụ thuộc:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Cài đặt gói dự án ở chế độ editable (bắt buộc để chạy `python -m src...`):**
   ```powershell
   pip install --no-build-isolation --no-deps -e .
   ```

5. **Chuẩn bị dữ liệu đầu vào:**
   * Vì 4 file CSV lớn (`~134 MB`) được loại trừ trong `.gitignore`, hãy tải bộ *APS Failure at Scania Trucks* (UCI ID `421`) hoặc nhận 2 file thô gốc từ nhóm:
     * `aps_failure_training_set.csv`
     * `aps_failure_test_set.csv`
   * Đặt 2 file này vào thư mục gốc của dự án rồi chạy bước làm sạch định dạng:
     ```powershell
     python clean_data.py
     ```
   * Lệnh trên sẽ giữ nguyên 2 file gốc làm backup và tạo ra `aps_failure_training_set_clean.csv`, `aps_failure_test_set_clean.csv` cùng báo cáo đối chiếu `clean_report.txt`.

6. **Kiểm tra cấu hình, vẽ biểu đồ Phase 1 & chạy toàn bộ unit test:**
   ```powershell
   python -m src.config
   python verification/build_formula_check.py
   python -m src.visualize_data
   python -m pytest -v
   ```
   * Kết quả mong đợi: `11 passed` (`test_formulas_excel.py`, `test_baselines.py`, `test_visualize_data.py`), đồng thời sinh/cập nhật `results/environment_metadata.json`, `results/phase1_data_summary.json`, `verification/formula_check.xlsx` (sai lệch Excel vs Python bằng `0`) và 2 ảnh PNG trong `results/figures/`.

---

## 5. Sơ lược 5 Phase thực hiện dự án

Chi tiết tiêu chí nghiệm thu, bước kiểm chứng và rủi ro của từng tác vụ xem tại [`task_plan.md`](task_plan.md).

### Phase 1: Nền tảng, Môi trường & Kiểm chứng công thức — `Complete (5/5)`
* **Task 1.1:** Làm sạch định dạng 2 tệp CSV (`clean_data.py`), bỏ 20 dòng bản quyền đầu file, đổi `"na"` thành ô trống CSV (`float64`), mã hóa nhãn `0/1`, giữ nguyên toàn bộ giá trị thiếu và cột `cd_000`.
* **Task 1.2:** Cài thư viện (bao gồm `matplotlib`), khóa `requirements.txt`, cấu hình `pyproject.toml` / `.gitignore` / `src/config.py`, xuất `results/environment_metadata.json`.
* **Task 1.3:** Cài đặt toàn bộ công thức trong `src/metrics.py`, sinh sổ tính kiểm chứng `verification/formula_check.xlsx` (`4` sheet) và test `pytest` khớp tới 4 chữ số thập phân (`< 1e-4`).
* **Task 1.4:** Khóa mốc đối sánh trong `src/baselines.py`:
  * Costa & Nascimento `[1]` (tập test `16.000`): `FP = 542`, `FN = 9`, `Tổng chi phí = 9.920`, `56,75` xe kiểm tra/1.000.
  * Cerqueira và cs. `[2]`: ghi nhận đúng phạm vi báo cáo là 10-fold CV trên tập huấn luyện (`3.750 ± 810` mỗi fold `6.000` mẫu), kèm top 3 chính thức IDA 2016 (`10.900`, `11.480`).
* **Task 1.5 (Biểu đồ kiểm chứng & khám phá dữ liệu Phase 1):** Chạy `python -m src.visualize_data` xuất `2` biểu đồ trong `results/figures/` (tuân thủ không dùng tập test để chọn đặc trưng hay đánh giá mô hình):
  * `fig1_1_data_cleaning_verification.png`: Đối chiếu trực quan số lượng mẫu theo lớp (`0/1`) và số ô thiếu (`850.015` = `8,33%` Train; `228.680` = `8,41%` Test) giữa file thô (`Raw`) và file sạch (`Clean`) — xác nhận khớp 100%.
  * `fig1_2_train_missingness_eda.png`: Phân bố tỷ lệ thiếu của `170` cảm biến trên tập Train chia theo ngưỡng Bảng 3 (`128` cột `<= 5%`, `34` cột `5%–50%`, `8` cột `> 50%`) và histogram số cột thiếu trên từng xe (trung vị `8`, trung bình `14,17`, P95 `48`, max `168`).

### Phase 2: Hồ sơ chất lượng, Xử lý thiếu & Chọn mô hình — `In Progress (Bắt đầu chạy)`
* **Task 2.1:** Lập hồ sơ chất lượng dữ liệu trên `60.000` mẫu train, xuất top 10 thuộc tính thiếu nhiều nhất theo 2 lớp (**Bảng 5**).
* **Task 2.2:** Cài đặt 4 phương án xử lý thiếu tuân thủ `fit`/`transform` zero-leakage (bỏ cột `> 50%` + trung vị; điền trung vị mọi cột; điền trung vị + thêm cột đánh dấu thiếu; chỉ giữ cột `<= 5%`).
* **Task 2.3:** Cài đặt 3 mô hình (*Luật một cảm biến*, *Cây phân lớp độ sâu `3..8`*, *Hồi quy logistic chọn `20` đặc trưng chuẩn hóa*) và chạy chọn mô hình trên chia phân tầng `75% / 25%` (**Bảng 6**).
* **Biểu đồ so sánh Phase 2 (`results/figures/`):**
  * `fig2_1_missing_profile_top10.png`: So sánh tỷ lệ thiếu của top 10 thuộc tính giữa xe hỏng APS và xe khác (trực quan hóa Bảng 5).
  * `fig2_2_validation_cost_heatmap.png`: Heatmap / biểu đồ cột tổng chi phí validation của `4 cách xử lý thiếu × 3 loại mô hình` (trực quan hóa Bảng 6).

### Phase 3: Đánh giá tập kiểm tra & Phân tích thành phần (Ablation) — `Pending`
* **Task 3.1:** Huấn luyện lại trên `100%` tập train và đánh giá **1 lần** trên `16.000` mẫu test cho đủ các mốc (**Bảng 4**).
* **Task 3.2:** Phân tích đóng góp từng thành phần bằng cách lần lượt thay/bỏ cột đánh dấu thiếu, ngưỡng $\tau^* \to 0{,}5$, cách xử lý thiếu kém nhất, mô hình kém hơn, và Logistic `10` thuộc tính (**Bảng 8**).
* **Biểu đồ so sánh Phase 3 (`results/figures/`):**
  * `fig3_1_test_cost_comparison.png`: So sánh tổng chi phí trên tập test giữa các phương án (ngưỡng `0,5` vs. $\tau^* = 0{,}0196$ vs. mốc `[1]` `9.920` và `Kiểm tra tất cả`).
  * `fig3_2_ablation_impact.png`: Biểu đồ thanh ngang mức thay đổi `%` chi phí khi thay/bỏ từng thành phần thiết kế (Bảng 8).

### Phase 4: Độ nhạy tham số, Định giá NPV, Thống kê & Hiệu năng — `Pending`
* **Task 4.1:** Xóa ngẫu nhiên thêm `10%`, `20%`, `40%` ô có giá trị (`5` hạt giống × `3` mức = `15` lần), tính phần chi phí tăng và mức đầu tư hòa vốn $I_0$ (**Bảng 9**).
* **Task 4.2:** Phân tích độ nhạy ma trận chi phí với $C_2 \in \{100, 250, 500, 1000\}$ và các ngưỡng `{0,01; 0,05; 0,1; 0,5; ngưỡng công thức}` (**Bảng 10**).
* **Task 4.3:** Chia tập test thành `10` phần giữ nguyên tỷ lệ hỏng, tính $\bar{\Delta}$, khoảng tin cậy `95%` ($\bar{\Delta} \pm 2{,}262\, s_\Delta/\sqrt{10}$) và kích thước hiệu ứng $d$ (**Bảng 11**).
* **Task 4.4:** Đo thời gian chạy (giây) & RAM đỉnh (MB) (**Bảng 12**) và trích 3 trường hợp minh họa + quy tắc kiểm tra thủ công khi thiếu nhiều cảm biến (**Bảng 13**).
* **Biểu đồ so sánh Phase 4 (`results/figures/`):**
  * `fig4_1_degradation_npv.png`: Đường cong chi phí tăng thêm (`TC_x - TC_0`) & đầu tư hòa vốn `I_0` theo mức thiếu thêm `0%–40%` kèm đường mốc `200` đơn vị/1.000 xe (Mệnh đề 2).
  * `fig4_2_sensitivity_c2_tau.png`: Biểu đồ độ nhạy chi phí theo $C_2$ và ngưỡng $\tau$ (Bảng 10).
  * `fig4_3_ci95_splits.png`: Biểu đồ khoảng tin cậy `95%` chênh lệch chi phí trên `10` phần tập kiểm tra (Bảng 11).

### Phase 5: Kiểm chứng giả thuyết, Hoàn thiện bản thảo & Bàn giao — `Pending`
* **Task 5.1:** Tổng hợp kiểm chứng giả thuyết **H1, H2, H3** (**Bảng 7**) và trả lời **CH1–CH3**.
* **Task 5.2:** Xuất bản tổng hợp văn bản & bảng biểu điền đầy đủ toàn bộ `....` và `[...]` cho bản thảo bài báo.
* **Task 5.3:** Chạy tái lập end-to-end toàn bộ pipeline và kiểm tra lần cuối trước khi nộp/xuất bản.

---

## 6. Quy trình cập nhật Git khi làm việc nhóm

1. Luôn chạy `git pull` trước khi bắt đầu phiên làm việc mới.
2. Kiểm tra `git status` để chắc chắn không commit nhầm các tệp CSV lớn hay `.venv/` (đã được `.gitignore` chặn).
3. Chạy `python -m pytest -v` đảm bảo toàn bộ test đạt trước khi push:
   ```powershell
   git add .
   git commit -m "<Mo ta ngan gon nhung gi da hoan thanh>"
   git push
   ```
