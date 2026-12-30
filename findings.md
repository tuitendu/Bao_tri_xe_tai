# Findings & Decisions

## Requirements (Từ `main.pdf` và yêu cầu người dùng)
- Bài toán: Quyết định xe tải hạng nặng nào cần kiểm tra hệ thống khí nén (APS) dựa trên dữ liệu cảm biến có nhiều giá trị thiếu.
- Ma trận chi phí: `C1 = 10` (kiểm tra thừa - FP), `C2 = 500` (bỏ sót - FN). Hàm mục tiêu tối thiểu hóa `TC = 10 * FP + 500 * FN`.
- Ngưỡng theo chi phí (Mệnh đề 1): `tau* = C1 / (C1 + C2) = 10 / 510 ≈ 0.0196`.
- 4 phương án xử lý thiếu (Bảng 3):
  1. Bỏ cột thiếu > 50%, điền trung vị phần còn lại.
  2. Điền trung vị mọi cột.
  3. Điền trung vị + thêm cột đánh dấu thiếu.
  4. Chỉ dùng cột không thiếu quá 5%.
- 3 loại mô hình (Mục 3.4.3):
  1. Luật một cảm biến (1 thuộc tính + 1 ngưỡng giảm Gini nhiều nhất).
  2. Cây phân lớp (độ sâu tối đa `3..8` chọn trên 25% tập validation).
  3. Hồi quy logistic (20 thuộc tính có chênh lệch trung bình chuẩn hóa giữa 2 lớp lớn nhất).
- Quy trình đánh giá & mở rộng (Mục 3.5 & Mục 4):
  - Chia train `60.000` mẫu thành `75%` train / `25%` chọn mô hình, sau đó huấn luyện lại trên `100%` train và đánh giá **1 lần** trên test `16.000` mẫu.
  - Kiểm chứng công thức bằng ví dụ nhỏ tính tay + Excel khớp tới 4 chữ số thập phân.
  - Định giá chất lượng dữ liệu bằng NPV (Mệnh đề 2): xóa thêm `x ∈ {10%, 20%, 40%}` ô có giá trị (lặp `5` lần với `5` hạt giống); tham số tài chính `n = 5.000 xe/năm`, `O = 1.000`, `r = 10%`, thời hạn `5` năm → `I0 = 3.791 * [5 * (TC_x - TC_0) - 1000]`, mốc hòa vốn dương khi `TC_x - TC_0 > 200` đơn vị/1.000 xe.
  - Phân tích thành phần (Bảng 8), độ nhạy `C2 ∈ {100, 250, 500, 1000}` (Bảng 10), ý nghĩa thống kê trên 10 phần tập test với KTC 95% `Δ̄ ± 2.262 * s_Δ / sqrt(10)` (Bảng 11), hiệu quả tính toán (Bảng 12), phân tích 3 ca minh họa (Bảng 13).

## Research Findings (Quan sát thực tế trên dữ liệu & môi trường)
- Dữ liệu thô (`aps_failure_training_set.csv`, `aps_failure_test_set.csv`):
  - Có `20` dòng bản quyền/mô tả ở đầu; tiêu đề cột `class,aa_000,...` nằm ở dòng `21`.
  - Đã tạo bản sạch `aps_failure_training_set_clean.csv` (`60.000` dòng × `171` cột, `59.000` nhãn `0` / `1.000` nhãn `1`, `850.015` ô thiếu = `8,33%`) và `aps_failure_test_set_clean.csv` (`16.000` dòng × `171` cột, `15.625` nhãn `0` / `375` nhãn `1`, `228.680` ô thiếu = `8,41%`).
  - Không có dòng trùng lặp (`0`), không có cột trống 100%, không có giá trị âm hay ký tự lỗi ngoài `"na"`.
  - Cột `cd_000`: giá trị không thiếu duy nhất là `1209600.0`, nhưng tỷ lệ thiếu ở lớp `1` cao hơn rõ so với lớp `0` (Train: `43/1.000 = 4,30%` vs `633/59.000 = 1,07%`; Test: `12/375 = 3,20%` vs `173/15.625 = 1,11%`).
  - Phân bố mức thiếu trên tập huấn luyện (`phase1_data_summary.json` & `fig1_2_train_missingness_eda.png`): trong `170` cột có `128` cột thiếu `<= 5%`, `34` cột thiếu `5%–50%`, và `8` cột thiếu `> 50%`; mỗi xe thiếu từ `0` đến `168` cột (trung vị `8`, trung bình `14,17`, phân vị 95% `48`).
  - Kiểm tra rò rỉ Train–Test: `0` dòng trùng lặp nội bộ và `0` dòng trùng đặc trưng chéo giữa tập Train và tập Test.
- Kết quả thực nghiệm Phase 2 (chỉ dùng `60.000` mẫu Train; chưa mở tập Test):
  - **Bảng 5 (Hồ sơ chất lượng dữ liệu):** Trong top 10 cột thiếu nhiều nhất (`br_000`..`bk_000`), `0/10` cột có tỷ lệ thiếu ở xe hỏng APS cao hơn xe khác (`10/10` ngược lại, toàn tập có `86/170` cột `pos > neg`); chênh lệch cực đại là `br_000` với `-74,35` điểm phần trăm (`9,00%` ở xe hỏng vs `83,35%` ở xe khác) → bằng chứng MNAR rất mạnh.
  - **Bảng 6 (Validation `15.000` mẫu, `250` xe hỏng, $\tau^* = 0,0196$):**
    - Luật 1 cảm biến: `28.100` (`FP=310, FN=50`) đồng nhất cả 4 cách xử lý thiếu.
    - Cây phân lớp: tối ưu ở `max_depth=3` với **`14.980`** (`FP=348, FN=23`) đồng nhất cả 4 cách xử lý thiếu (các nút chia top-3 đều nằm ở cảm biến thiếu `<= 5%`; độ sâu `4..8` tăng dần lên `15.370–21.940` do quá khớp xác suất lá quanh `0,0196`).
    - Hồi quy logistic (top-20 NMD + `StandardScaler`): `18.620` (`FP=462, FN=28`) ở `Chỉ cột thiếu dưới 5%` (tốt nhất, giảm `4,32%`), và `19.460` (`FP=446, FN=30`) ở 3 cách còn lại (do top-20 NMD không chứa cột `>50%` hay indicator `*_isna`).
    - **Chốt cấu hình tốt nhất Phase 2:** `Cây phân lớp (max_depth=3)` (`TC_val = 14.980`), chênh lệch giữa loại mô hình lớn hơn nhiều so với chênh lệch giữa 4 cách xử lý thiếu.
- Mốc đối sánh từ `aps_failure_description.txt` & tra cứu tài liệu `[1]`, `[2]` (đã khóa ở Task 1.4 trong `src/baselines.py`):
  - Costa & Nascimento `[1]` (hạng 1 IDA 2016 trên tập test `16.000` mẫu): `Total_cost = 9.920` (`FP = 542`, `FN = 9`, `TP = 375 - 9 = 366`, tương đương `(366+542)/16 = 56,75` xe kiểm tra/1.000).
  - Các đội top 3 chính thức khác trong IDA 2016 trên tập test `16.000` mẫu (theo `aps_failure_description.txt`): Gondek và cs. (`10.900`, `FP=490, FN=12`, `53,3125` xe/1.000), Garnaik và cs. (`11.480`, `FP=398, FN=15`, `47,375` xe/1.000).
  - Cerqueira và cs. `[2]` (*Combining Boosted Trees with Metafeature Engineering for Predictive Maintenance*, LNCS 2016, tr. 393–397): báo cáo kết quả đánh giá qua **10-fold cross-validation trên tập huấn luyện** (mỗi fold `6.000` mẫu) đạt chi phí trung bình tốt nhất là **`3.750` (`± 810`)** với `XGBoost + metafeatures` (so với `XGBoost` `4.030 ± 910`, `RF + metafeatures` `4.440 ± 900`, `RF` `4.721 ± 882`), **không tách riêng `FP`/`FN` hay công bố điểm chính thức trong top 3 trên tập test `16.000` mẫu**. (Cần lưu ý khi trình bày dòng `[2]` trong Bảng 4 để tránh ghép nhầm hệ quy chiếu 6.000 mẫu CV với 16.000 mẫu test).
- Môi trường chạy thực nghiệm (đã cài đủ và xác thực ở Task 1.2 cho Mục 4.1.3):
  - CPU: `AMD Ryzen 5 6600H with Radeon Graphics` (`6` nhân / `12` luồng).
  - Bộ nhớ: `16 GB` RAM (`15,31 GB` khả dụng).
  - Hệ điều hành: `Microsoft Windows 11 Home Single Language` (`64-bit`, Build `10.0.26300`).
  - Python & thư viện: `Python 3.11.9`, `numpy==2.4.6`, `pandas==3.1.2`, `scipy==1.17.1`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`, `openpyxl==3.1.5`, `psutil==7.2.2`, `pytest==9.2.0`.

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Giữ nguyên 2 file CSV thô làm backup và đọc từ `*_clean.csv` | Tránh rủi ro ghi đè dữ liệu gốc; tiết kiệm thời gian parse tiêu đề bản quyền và `"na"`. |
| Giữ lại cột `cd_000` trong file sạch | Tỷ lệ thiếu của `cd_000` mang thông tin lớp (`4,30%` vs `1,07%`); chỉ loại khỏi phép chia `std` khi chuẩn hóa cho Logistic. |
| Dùng Python + `scikit-learn` + xuất JSON/CSV trung gian | Đảm bảo nhất quán số liệu xuyên suốt Bảng 4–13 và dễ kiểm chứng chéo với Excel tới 4 chữ số thập phân. |
| Chênh lệch trung bình chuẩn hóa = `|mean_1 - mean_0| / stdev_all` (mẫu `ddof=1`) | Tương thích trực tiếp công thức bảng tính `ABS(AVERAGEIF(...)-AVERAGEIF(...))/STDEV(...)`, an toàn khi `std=0` (`cd_000`), khớp 0 sai lệch với Excel. |
| Dùng hàm `STDEV` thay cho `STDEV.S` trong `formula_check.xlsx` | Tương thích mọi bộ đánh giá bảng tính (Excel/LibreOffice/openpyxl viewer), tránh lỗi `#NAME?`. |

## Issues Encountered
| Issue | Resolution |
|-------|------------|
| Python mặc định thiếu `pandas` và `scikit-learn` | Dùng stdlib + `numpy` hoàn thành làm sạch trước; lên kế hoạch cài đặt đầy đủ gói ở Task 1.2. |
| Số liệu của tài liệu `[2]` chưa có sẵn trong `aps_failure_description.txt` | Đưa vào Task 1.4 và mục Open Questions để nhóm tác giả kiểm tra bài báo gốc `[2]`. |

## Resources
- Bài báo bản thảo: `main.pdf`
- Mô tả dữ liệu gốc UCI: `aps_failure_description.txt`
- Dữ liệu sạch: `aps_failure_training_set_clean.csv`, `aps_failure_test_set_clean.csv`
- Dữ liệu thô backup: `aps_failure_training_set.csv`, `aps_failure_test_set.csv`
- Script làm sạch & báo cáo: `clean_data.py`, `clean_report.txt`
- Biểu đồ & tóm tắt Phase 1: `src/visualize_data.py`, `results/phase1_data_summary.json`, `results/figures/fig1_1_data_cleaning_verification.png`, `results/figures/fig1_2_train_missingness_eda.png`

## Visual/Browser Findings
- Đã đọc toàn bộ 13 trang `main.pdf`: xác nhận cấu trúc 5 mục, Thuật toán 1, Mệnh đề 1–2, Bảng 1–3 đã có chữ, Bảng 4–13 đang để trống `....` cùng các chỗ trống tương ứng trong Tóm tắt và phần văn bản kết quả/kết luận.

---
*Cập nhật tệp này sau mỗi 2 thao tác đọc/tìm kiếm mới hoặc khi có số liệu thực nghiệm mới.*

