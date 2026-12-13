# Tài liệu Ghi nhận Quá trình Thực hiện Đồ án Khai thác Dữ liệu

**Đề tài:** Dự đoán khả năng khách hàng chấp nhận mã giảm giá trên xe (*In-Vehicle Coupon Recommendation*)  
**Biến mục tiêu:** `Y` (`1` = Chấp nhận mã giảm giá, `0` = Từ chối)  
**Thư mục dự án:** `d:\Working\KTDL\DM_Project`

---

## 1. Tổng quan Quy trình & Môi trường Thực thi

### 1.1. Dữ liệu đầu vào
- **Dữ liệu gốc:** `in-vehicle-coupon-recommendation.xlsx` (sheet `in`, **12.684 dòng × 26 cột**).
- **Dữ liệu đã tiền xử lý sẵn (Baseline):** `Du_Lieu_Sau_Khi_PreProcess.xlsx` (sheet `Train`: **10.088 × 88**, sheet `Test`: **2.522 × 88**).

### 1.2. Môi trường phần mềm
- **Python:** `3.13.7` (Windows)
- **Các thư viện cốt lõi đã sử dụng:** `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `matplotlib 3.10.8`, `seaborn 0.13.2`, `xgboost 3.4.1`, `lightgbm 4.7.0`, `catboost 1.2.10`, `imbalanced-learn 0.14.2`, `mlxtend 0.25.0`, `openpyxl 3.1.5`, `joblib 1.6.0`, `tabulate 0.10.0`.
- **Quá trình thiết lập môi trường:** Khảo sát môi trường ban đầu phát hiện thiếu 5 gói (`openpyxl`, `seaborn`, `mlxtend`, `catboost`, `tabulate`) và đã tiến hành cài đặt đầy đủ thông qua `pip install`, đồng thời lưu danh sách tái lập vào `requirements.txt`.

### 1.3. Kiến trúc mã nguồn đã xây dựng

```text
DM_Project/
├── config.py                        # Cấu hình đường dẫn, RANDOM_STATE=42, thứ tự Ordinal, danh sách cột
├── utils.py                         # Hàm đọc/ghi Excel, chuẩn hóa style biểu đồ (300 DPI), lưu file
├── 01_eda.py                        # Bước 1: EDA & Kiểm tra chất lượng đầu vào
├── 02_datamining_rules.py           # Bước 2: Apriori vs FP-Growth, Luật kết hợp (Y=1, Y=0) & Phân cụm
├── 03_preprocessing_experiments.py  # Bước 3: Xây dựng 5 kịch bản tiền xử lý chống Data Leakage
├── 04_model_comparison.py           # Bước 4: Huấn luyện chéo 5 Kịch bản × 10 Mô hình + Class Weight
├── run_all.py                       # Script điều phối chạy tuần tự toàn bộ 4 bước
├── requirements.txt                 # Danh sách thư viện tái lập
├── docs/
│   ├── QUA_TRINH_THUC_HIEN.md                 # Tài liệu Markdown ghi nhận quá trình
│   └── Bao_Cao_Do_An_Khai_Thac_Du_Lieu.docx   # Báo cáo Word hoàn chỉnh (kèm bảng & 17 biểu đồ)
└── outputs/
    ├── models/                      # File lưu mô hình (.joblib) kèm bộ tiền xử lý & metadata JSON
    ├── processed/                   # Dữ liệu các kịch bản đã xử lý (scenarios.joblib)
    ├── tables/                      # Toàn bộ bảng CSV & báo cáo Excel (.xlsx)
    └── figures/                     # 17 biểu đồ PNG độ phân giải 300 DPI (eda/, datamining/, models/)
```

### 1.4. Hướng dẫn chạy lại toàn bộ quy trình
```powershell
# Cài đặt thư viện (nếu chạy trên máy mới)
python -m pip install -r requirements.txt

# Chạy toàn bộ pipeline 4 bước
python run_all.py

# Hoặc chạy riêng lẻ từng bước theo thứ tự
python 01_eda.py
python 02_datamining_rules.py
python 03_preprocessing_experiments.py
python 04_model_comparison.py
```

---

## 2. Bước 1: Khám phá Dữ liệu (EDA) & Kiểm tra Đầu vào (`01_eda.py`)

### 2.1. Thống kê tổng quan & kiểm tra trùng lặp

| Tập dữ liệu | Số dòng | Số cột | Ô khuyết thiếu | Số cột thiếu | Dòng trùng lặp | `Y = 0` | `Y = 1` | Tỷ lệ `Y = 1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw (`in`) | 12.684 | 26 | 13.370 | 6 | **74** | 5.474 | 7.210 | **56,84%** |
| Preprocessed — Train | 10.088 | 88 | 0 | 0 | 0 | 4.362 | 5.726 | 56,76% |
| Preprocessed — Test | 2.522 | 88 | 0 | 0 | 0 | 1.091 | 1.431 | 56,74% |
| Preprocessed — Tổng | 12.610 | 88 | 0 | 0 | 0 | 5.453 | 7.157 | 56,76% |

**Các phát hiện chất lượng dữ liệu quan trọng:**
1. **Giải thích chênh lệch kích thước:** `12.684 - 74 dòng trùng lặp = 12.610 dòng` — khớp chính xác tổng số dòng `Train (10.088) + Test (2.522)` (tỷ lệ chia 80/20 phân tầng) trong file `Du_Lieu_Sau_Khi_PreProcess.xlsx`.
2. **Dữ liệu khuyết thiếu:**
   - `car`: thiếu **12.576 / 12.684 (99,15%)** → không đủ thông tin, cần loại bỏ.
   - 5 cột tần suất hành vi thiếu nhẹ (<2%): `CoffeeHouse` (217 — 1,71%), `Restaurant20To50` (189 — 1,49%), `CarryAway` (151 — 1,19%), `RestaurantLessThan20` (130 — 1,02%), `Bar` (107 — 0,84%).
3. **Cột hằng số, đa cộng tuyến & lỗi tên cột:**
   - `toCoupon_GEQ5min` chỉ nhận duy nhất giá trị `1` trên mọi dòng (phương sai = 0 → loại bỏ).
   - `direction_same + direction_opp == 1` đúng trên **100% bản ghi** (đa cộng tuyến hoàn hảo → bỏ `direction_opp`).
   - Tên cột gốc bị sai chính tả `passanger` (được chuẩn hóa thành `passenger`).
4. **Nhận xét về file Baseline (`Du_Lieu_Sau_Khi_PreProcess.xlsx`):**
   - Đã mã hóa Ordinal cho 5 cột tần suất (`0..4`), nhưng lại One-Hot Encoding toàn bộ các biến có thứ tự tự nhiên (`age`, `income`, `education`) làm tăng số chiều lên 87 cột, đồng thời cột `temperature` (`30, 55, 80`) chưa được chuẩn hóa (scaling).

### 2.2. Các yếu tố ảnh hưởng mạnh đến tỷ lệ chấp nhận (`Y = 1`)
- **Loại Coupon:** `Carry out & Take away` (**73,55%**) và `Restaurant(<20)` (**70,71%**) có tỷ lệ chấp nhận rất cao; ngược lại `Bar` (**41,00%**) và `Restaurant(20-50)` (**44,10%**) thấp nhất; `Coffee House` ở mức trung bình (**49,92%**).
- **Thời hạn hiệu lực (`expiration`):** `1d` đạt **62,56%** so với chỉ **49,60%** ở `2h` (chênh lệch +12,96 điểm phần trăm).
- **Ngữ cảnh chuyến đi:** Đi `No Urgent Place` (**63,38%**) cao hơn hẳn đi làm `Work` (**50,22%**) hoặc về nhà `Home` (**50,63%**); đi cùng `Friend(s)` (**67,34%**) cao hơn đi một mình `Alone` (**52,58%**); trời nắng `Sunny` (**59,48%**) cao hơn `Rainy` (**46,28%**) và `Snowy` (**47,05%**); thời gian di chuyển ≥ 25 phút kéo tỷ lệ chấp nhận giảm sâu xuống **42,89%** (so với **61,42%** khi < 15 phút).

**Biểu đồ & bảng đã xuất (Bước 1):**
- Bảng: `outputs/tables/eda_summary.xlsx`, `eda_dataset_summary.csv`, `eda_column_audit.csv`, `eda_acceptance_by_feature.csv`.
- Biểu đồ (`outputs/figures/eda/`): `01_target_distribution.png`, `02_missing_values.png`, `03_coupon_expiration_acceptance.png`, `04_context_acceptance_rates.png`, `05_coupon_habit_interaction_heatmap.png`.

---

## 3. Bước 2: Kỹ thuật Khai thác Dữ liệu Bổ trợ (`02_datamining_rules.py`)

Dữ liệu gốc (12.684 giao dịch) được loại bỏ cột nhiễu/hằng số/trùng nghĩa, gộp `toCoupon_GEQ15min` & `toCoupon_GEQ25min` thành thuộc tính độc lập `travel_time` (`5-15min`, `15-25min`, `25min+`), nhóm thu nhập thành 3 bậc (`Low`, `Mid`, `High`) và chuyển đổi thành ma trận giao dịch nhị phân **12.684 × 74 mục (items)**.

### 3.1. Khai thác tập phổ biến: So sánh Apriori vs FP-Growth (`max_len = 4`)

| `min_support` | Số tập phổ biến (Apriori) | Số tập phổ biến (FP-Growth) | Khớp kết quả | Thời gian Apriori (s) | Thời gian FP-Growth (s) |
|---:|---:|---:|:---:|---:|---:|
| **0,65 (65%)** | 2 | 2 | Có (100%) | 0,003 | 0,034 |
| **0,20 (20%)** | 364 | 364 | Có (100%) | 0,036 | 0,375 |
| **0,15 (15%)** | 892 | 892 | Có (100%) | 0,089 | 0,595 |
| **0,10 (10%)** | 2.787 | 2.787 | Có (100%) | 0,238 | 1,048 |

> **Kiểm chứng ngưỡng `min_support = 65%`, `min_confidence = 70%`:**
> - Trên ma trận sạch (74 items): tại `min_support = 0.65` chỉ có 2 tập phổ biến đơn (`weather=Sunny` 79,38% và `direction=OppDir` 78,52%) → **0 luật**.
> - Trên ma trận nhị phân giữ `toCoupon_GEQ25min=0` (88,09%): thu được 5 tập phổ biến và 4 luật bối cảnh (`weather=Sunny ↔ toCoupon_GEQ25min=0` với Support 72,94%, Conf 91,89%/82,81%, Lift 1,04; `direction_same=0 ↔ toCoupon_GEQ25min=0` với Support 66,61%, Lift 0,96), **0 luật chứa Y**.
> - **Lý do toán học (tính chất đơn điệu Apriori):** Vì `P(Y=1) = 56,84% < 65%` và `P(Y=0) = 43,16% < 65%`, không thể tồn tại tập phổ biến nào chứa `Y=1` hoặc `Y=0` ở `min_support = 65%`. Do đó mục 3.2 giữ chặt **`min_confidence = 70%` (`0.70`) và `Lift > 1.2`** kết hợp `min_support = 3%` (`0.03`) để trích xuất đủ Top 15 luật chất lượng cao cho cả `Y=1` và `Y=0`.

### 3.2. Khai thác luật kết hợp (`min_support = 0.03`, `min_confidence = 0.70`, `lift > 1.2`)
Thuật toán trích xuất được **516 luật** có hệ quả `Y = 1` và **30 luật** có hệ quả `Y = 0` cùng thỏa đồng thời **`Confidence ≥ 70%`** và **`Lift > 1.2`**.

#### Top 15 luật có hệ quả `Y = 1` (Confidence 83,84% – 89,19%, Lift 1,47 – 1,57)

| # | Tiền đề (Antecedents) | Support | Confidence | Lift |
|---:|---|---:|---:|---:|
| 1 | `coupon=Restaurant(<20) ∧ expiration=1d ∧ time=2PM` | 0,0332 | **89,19%** | **1,5691** |
| 2 | `coupon=Restaurant(<20) ∧ expiration=1d ∧ income_grp=Mid(37.5k-75k)` | 0,0300 | 86,79% | 1,5268 |
| 3 | `coupon=Restaurant(<20) ∧ destination=No Urgent Place ∧ expiration=1d` | 0,0591 | 86,69% | 1,5251 |
| 4 | `CoffeeHouse=1~3 ∧ coupon=Restaurant(<20) ∧ destination=No Urgent Place` | 0,0306 | 86,61% | 1,5236 |
| 5 | `coupon=Restaurant(<20) ∧ destination=No Urgent Place ∧ time=6PM` | 0,0345 | 85,85% | 1,5104 |
| 6 | `coupon=Restaurant(<20) ∧ direction=OppDir ∧ time=6PM` | 0,0365 | 85,42% | 1,5028 |
| 7 | `coupon=Restaurant(<20) ∧ expiration=1d ∧ temperature=80F` | 0,0458 | 85,19% | 1,4987 |
| 8 | `coupon=Restaurant(<20) ∧ expiration=1d ∧ maritalStatus=Single` | 0,0352 | 84,95% | 1,4945 |
| 9 | `coupon=Restaurant(<20) ∧ expiration=1d ∧ weather=Sunny` | 0,0782 | 84,93% | 1,4941 |
| 10 | `coupon=Restaurant(<20) ∧ temperature=55F ∧ weather=Sunny` | 0,0328 | 84,38% | 1,4845 |
| 11 | `coupon=Restaurant(<20) ∧ expiration=1d ∧ has_children=No` | 0,0531 | 84,34% | 1,4837 |
| 12 | `coupon=Restaurant(<20) ∧ has_children=No ∧ time=6PM` | 0,0310 | 84,33% | 1,4836 |
| 13 | `coupon=Restaurant(<20) ∧ expiration=1d ∧ gender=Male` | 0,0439 | 84,27% | 1,4824 |
| 14 | `coupon=Restaurant(<20) ∧ passenger=Friend(s) ∧ temperature=80F` | 0,0400 | 84,22% | 1,4816 |
| 15 | `coupon=Restaurant(<20) ∧ expiration=1d ∧ travel_time=5-15min` | 0,0613 | 83,84% | 1,4749 |

#### Top 15 luật có hệ quả `Y = 0` (Confidence 79,30% – 88,79%, Lift 1,84 – 2,06)

| # | Tiền đề (Antecedents) | Support | Confidence | Lift |
|---:|---|---:|---:|---:|
| 1 | `Bar=never ∧ coupon=Bar ∧ has_children=Yes` | 0,0312 | **88,79%** | **2,0574** |
| 2 | `CoffeeHouse=never ∧ coupon=Coffee House ∧ expiration=2h` | 0,0337 | **85,26%** | **1,9756** |
| 3 | `CoffeeHouse=never ∧ coupon=Coffee House ∧ passenger=Alone` | 0,0360 | **85,10%** | **1,9719** |
| 4 | `Bar=never ∧ coupon=Bar ∧ gender=Female` | 0,0316 | 82,51% | 1,9119 |
| 5 | `Bar=never ∧ coupon=Bar ∧ direction=OppDir` | 0,0419 | 81,72% | 1,8936 |
| 6 | `CoffeeHouse=never ∧ coupon=Coffee House ∧ weather=Sunny` | 0,0520 | 81,66% | 1,8922 |
| 7 | `CoffeeHouse=never ∧ coupon=Coffee House ∧ direction=OppDir` | 0,0475 | 81,57% | 1,8901 |
| 8 | `Bar=never ∧ coupon=Bar ∧ passenger=Alone` | 0,0326 | 81,50% | 1,8884 |
| 9 | `Bar=never ∧ coupon=Bar ∧ expiration=1d` | 0,0411 | 81,41% | 1,8863 |
| 10 | `CoffeeHouse=never ∧ coupon=Coffee House ∧ temperature=80F` | 0,0361 | 81,21% | 1,8816 |
| 11 | `Bar=never ∧ coupon=Bar` | 0,0531 | 81,20% | 1,8816 |
| 12 | `CoffeeHouse=never ∧ coupon=Coffee House` | 0,0593 | 81,12% | 1,8797 |
| 13 | `CoffeeHouse=never ∧ coupon=Coffee House ∧ has_children=No` | 0,0367 | 80,31% | 1,8609 |
| 14 | `Bar=never ∧ coupon=Bar ∧ weather=Sunny` | 0,0347 | 80,29% | 1,8605 |
| 15 | `CoffeeHouse=never ∧ coupon=Coffee House ∧ gender=Male` | 0,0323 | 79,30% | 1,8376 |

### 3.3. Phân cụm khách hàng (K-Means & Hierarchical Clustering)
Phân cụm được thực hiện trên 9 đặc trưng hành vi & nhân khẩu học (không đưa nhãn `Y` vào) sau khi chuẩn hóa `StandardScaler`. Khảo sát $k \in [2..8]$ cho thấy **$k = 3$** đạt chỉ số Silhouette cao nhất (**0,1491**), đồng thuận khá tốt với Hierarchical Clustering — Ward (**ARI = 0,5643**).

| Cụm | Số lượng | Tỷ trọng | Tỷ lệ chấp nhận `Y=1` | Đặc trưng hành vi & nhân khẩu học nổi bật | Chân dung phân khúc |
|---:|---:|---:|---:|---|---|
| **Cụm 1** | 3.444 | 27,31% | **63,76%** | Tần suất đi ăn/uống cao nhất trên cả 5 loại (`CarryAway=2.99`, `Rest<20=3.05`, `Coffee=2.45`, `Bar=1.98`, `Rest20-50=1.97`), thu nhập cao nhất (`4.37`), ít con (`22,2%`) | **Nhóm năng động & xã giao** — mục tiêu ưu tiên cao nhất cho chiến dịch coupon |
| **Cụm 0** | 4.545 | 36,04% | **55,84%** | Trẻ nhất (`age_ord=2.01`), thu nhập thấp–trung bình (`2.89`), hầu như chưa có con (`4,2%`), hay mua mang đi (`CarryAway=2.17`) nhưng ít đi Bar/Coffee | **Nhóm trẻ tiết kiệm** — phù hợp với `CarryAway` và `Restaurant(<20)` |
| **Cụm 2** | 4.621 | 36,65% | **52,43%** | Lớn tuổi nhất (`age_ord=4.84`), **92,4% có con nhỏ**, học vấn & thu nhập khá (`3.39`/`4.09`), rất ít đi Bar (`0.58`) | **Nhóm gia đình có con nhỏ** — ít nhạy với coupon ngắn hạn/Bar, cần ưu đãi gia đình |

---

## 4. Bước 3: Thực nghiệm Đa dạng Phương pháp Tiền xử lý (`03_preprocessing_experiments.py`)

### 4.1. Cơ chế đảm bảo chống rò rỉ dữ liệu (No Data Leakage)
- Đối với các kịch bản xây dựng từ file gốc (`S2`, `S3`, `S3b`, `S4`), dữ liệu sau khi loại 74 dòng trùng lặp (còn 12.610 dòng) được chia **một lần duy nhất** theo tỷ lệ 80/20 phân tầng (`train_test_split(..., stratify=y, random_state=42)`).
- Mọi bộ biến đổi có học tham số (`SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `RandomForestClassifier` chọn lọc đặc trưng, `PCA`, `SMOTE`) đều **chỉ `fit` trên tập Train**, sau đó mới `transform` sang tập Test.
- Riêng `S4_Imbalance_SMOTE` chỉ sinh mẫu tổng hợp trên tập Train (tăng từ 10.088 lên 11.452 dòng, tỷ lệ 50/50); tập Test giữ nguyên 2.522 dòng tự nhiên (56,74% `Y=1`).

### 4.2. Tổng hợp 5 kịch bản tiền xử lý

| Kịch bản | Số đặc trưng | Train Rows | Train `Y=1` (%) | Test Rows | Test `Y=1` (%) | Mô tả kỹ thuật chính |
|---|---:|---:|---:|---:|---:|---|
| `S1_Baseline_Preprocessed` | 87 | 10.088 | 56,76% | 2.522 | 56,74% | Dùng trực tiếp 2 sheet `Train`/`Test` có sẵn |
| `S2_Clean_Ord_OHE_Scaler` | 62 | 10.088 | 56,76% | 2.522 | 56,74% | Bỏ cột nhiễu/trùng, impute mode Train, Ordinal + One-Hot + `StandardScaler` |
| `S3_FeatureEng_Selection` | **35** | 10.088 | 56,76% | 2.522 | 56,74% | S2 + 10 đặc trưng tương tác nghiệp vụ + chọn Top 35 đặc trưng (RF Importance trên Train) |
| `S3b_FeatureEng_PCA` | 49 | 10.088 | 56,76% | 2.522 | 56,74% | S2 + 10 đặc trưng tương tác + `PCA(0.95)` giữ 95% phương sai (fit Train) |
| `S4_Imbalance_SMOTE` | 35 | **11.452** | **50,00%** | 2.522 | 56,74% | Kịch bản S3 + `SMOTE` cân bằng lớp chỉ trên tập Train |

### 4.3. Hiệu quả của Feature Engineering (Kịch bản S3)
Trong số 10 đặc trưng tương tác mới tạo, có tới **6 đặc trưng lọt Top 10 quan trọng nhất** trên tập Train (đặc biệt đứng vị trí #1 và #2 theo cả Random Forest Importance lẫn Mutual Information):
1. `coupon_habit_x_exp` (RF = `0.0659`, MI = `0.0803`) — tương tác giữa tần suất khớp loại coupon và thời hạn coupon.
2. `coupon_habit_match` (RF = `0.0462`, MI = `0.0583`) — mức độ khớp trực tiếp giữa coupon được phát và thói quen đi địa điểm đó.
3. `mean_visit_freq` (`0.0433`) & `total_visit_freq` (`0.0428`) — tổng mức độ năng động đi ăn/uống ngoài.
4. `never_for_coupon` (MI = `0.0525`) & `is_frequent_for_coupon` (MI = `0.0470`) — cờ nhận diện khách hàng chưa bao giờ đi / khách quen của loại địa điểm ứng với coupon.

---

## 5. Bước 4: Huấn luyện và So sánh 10 Mô hình Phân lớp (`04_model_comparison.py`)

### 5.1. Bảng tổng hợp hiệu năng theo Kịch bản tiền xử lý (trung bình trên 10 mô hình)

| Kịch bản tiền xử lý | Mean Accuracy | Max Accuracy | Mean F1-Score | Max F1-Score | Mean ROC-AUC | Max ROC-AUC | Tổng thời gian huấn luyện (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S1_Baseline_Preprocessed` (87 cols) | 0,7148 | 0,7641 | 0,7547 | 0,8020 | 0,7733 | 0,8330 | 8,77s |
| `S2_Clean_Ord_OHE_Scaler` (62 cols) | 0,7121 | **0,7665** | 0,7520 | **0,8023** | 0,7714 | **0,8373** | **5,29s** |
| `S3_FeatureEng_Selection` (35 cols) | **0,7296** | 0,7625 | **0,7709** | 0,7980 | **0,7906** | 0,8350 | 6,20s |
| `S3b_FeatureEng_PCA` (49 PCs) | 0,7084 | 0,7335 | 0,7549 | 0,7775 | 0,7612 | 0,7949 | 8,51s |
| `S4_Imbalance_SMOTE` (35 cols) | 0,7213 | 0,7609 | 0,7560 | 0,7959 | 0,7892 | 0,8352 | 12,48s |

### 5.2. Ma trận so sánh chéo `Kịch bản tiền xử lý × Mô hình` (ROC-AUC / F1-Score trên tập Test)

| Mô hình | S1 Baseline (AUC / F1) | S2 Clean+Ord+Scale (AUC / F1) | S3 FE+Selection (AUC / F1) | S3b FE+PCA (AUC / F1) | S4 SMOTE (AUC / F1) |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | 0,8330 / 0,7974 | **0,8373** / 0,7980 | 0,8350 / 0,7969 | 0,7949 / 0,7741 | 0,8352 / 0,7934 |
| **CatBoost** | 0,8326 / 0,8020 | 0,8305 / **0,8023** | 0,8314 / 0,7980 | 0,7876 / 0,7773 | 0,8325 / 0,7959 |
| **LightGBM** | 0,8316 / 0,7965 | 0,8287 / 0,7866 | 0,8292 / 0,7969 | 0,7933 / 0,7738 | 0,8274 / 0,7927 |
| **Random Forest** | 0,8012 / 0,7790 | 0,8037 / 0,7814 | 0,8146 / **0,7840** | 0,7883 / 0,7716 | **0,8162** / 0,7785 |
| **Extra Trees** | 0,7973 / 0,7741 | 0,7907 / 0,7693 | **0,8059** / 0,7767 | 0,7904 / 0,7775 | 0,8033 / 0,7653 |
| **MLPClassifier** | 0,7796 / 0,7686 | 0,7794 / 0,7571 | **0,7836** / 0,7688 | 0,7761 / 0,7620 | 0,7796 / 0,7509 |
| **KNN** | 0,7366 / 0,7350 | 0,7335 / 0,7362 | **0,7837** / **0,7599** | 0,7577 / 0,7543 | 0,7756 / 0,7283 |
| **Logistic Regression** | 0,7202 / 0,7216 | 0,7184 / 0,7238 | **0,7586** / **0,7600** | 0,7512 / 0,7496 | 0,7581 / 0,7233 |
| **Decision Tree** | **0,7412** / 0,7281 | 0,7363 / 0,7150 | 0,7337 / **0,7365** | 0,6449 / 0,6794 | 0,7338 / 0,7028 |
| **Naive Bayes** | 0,6596 / 0,6447 | 0,6555 / 0,6498 | **0,7302** / **0,7311** | 0,7271 / 0,7293 | 0,7299 / 0,7293 |

### 5.3. Đối chiếu xử lý mất cân bằng: Default (S3) vs SMOTE (S4) vs Class Weight (S3)

| Mô hình | Default F1 / AUC | SMOTE (S4) F1 / AUC | Class Weight (S3) F1 / AUC | Nhận xét |
|---|---:|---:|---:|---|
| Logistic Regression | **0,7600** / 0,7586 | 0,7233 / 0,7581 | 0,7274 / **0,7587** | F1 giảm ~3,3–3,7%; AUC gần như giữ nguyên |
| Decision Tree | **0,7365** / 0,7337 | 0,7028 / 0,7338 | 0,7245 / **0,7350** | F1 giảm; AUC tăng rất nhẹ (+0,0013) |
| Random Forest | **0,7840** / 0,8146 | 0,7785 / 0,8162 | 0,7734 / **0,8175** | F1 giảm nhẹ; AUC cải thiện nhẹ (+0,0029) |
| Extra Trees | **0,7767** / **0,8059** | 0,7653 / 0,8033 | 0,7693 / 0,8047 | Default tốt nhất cả F1 lẫn AUC |
| XGBoost | **0,7969** / 0,8350 | 0,7934 / **0,8352** | 0,7807 / 0,8335 | SMOTE giữ AUC (+0,0002), giảm nhẹ F1 (-0,0035) |
| LightGBM | **0,7969** / **0,8292** | 0,7927 / 0,8274 | 0,7811 / 0,8286 | Default tốt nhất cả F1 lẫn AUC |
| CatBoost | **0,7980** / 0,8314 | 0,7959 / **0,8325** | 0,7751 / 0,8287 | SMOTE tăng nhẹ AUC (+0,0011), giảm nhẹ F1 |

### 5.4. Kết luận phân tích chính từ thực nghiệm
1. **Họ mô hình mạnh nhất:** **Gradient Boosting** (`XGBoost`, `CatBoost`, `LightGBM`) vượt trội hoàn toàn so với các họ còn lại (ROC-AUC đạt **0,829 – 0,837**, F1-Score đạt **0,797 – 0,802**).
   - **Tốt nhất theo ROC-AUC:** **XGBoost trên `S2_Clean_Ord_OHE_Scaler`** đạt **ROC-AUC = 0,8373**, Accuracy = **0,7633**, F1-Score = **0,7980**, thời gian huấn luyện chỉ **0,24 giây** (nhanh gần gấp 10 lần so với S1 là 2,21s nhờ giảm từ 87 xuống 62 đặc trưng tinh gọn).
   - **Tốt nhất theo Accuracy & F1-Score:** **CatBoost trên `S2_Clean_Ord_OHE_Scaler`** đạt **Accuracy = 0,7665**, **F1-Score = 0,8023**, ROC-AUC = **0,8305**.
2. **Tác động đột phá của Feature Engineering + Selection (`S3`):**
   - Kịch bản `S3` đạt **Mean ROC-AUC cao nhất toàn bảng (0,7906)** và **Mean F1-Score cao nhất (0,7709)** chỉ với **35 đặc trưng** (giảm 60% số chiều so với Baseline 87 cột).
   - Đặc biệt cải thiện mạnh các mô hình tuyến tính/khoảng cách/xác suất và Bagging: **Naive Bayes (+0,0706 AUC, +0,0864 F1)**, **KNN (+0,0471 AUC)**, **Logistic Regression (+0,0384 AUC)**, **Random Forest (+0,0134 AUC)**.
3. **Feature Selection (`S3`) vượt trội hơn PCA (`S3b`) trên dữ liệu bảng:**
   - PCA xoay hệ trục tọa độ làm mất cấu trúc phân tách trực giao theo đặc trưng của các thuật toán cây (Decision Tree giảm mạnh từ `0,7337` xuống `0,6449` AUC; XGBoost giảm từ `0,8350` xuống `0,7949`) và đánh mất khả năng giải thích nghiệp vụ.
4. **SMOTE và Class Weight không cải thiện F1-Score trên tập mất cân bằng nhẹ:**
   - Do tỷ lệ lớp gốc chỉ lệch nhẹ (**56,8% `Y=1` vs 43,2% `Y=0`**) và lớp `Y=1` thực chất là **lớp đa số**, việc dùng SMOTE hoặc `class_weight='balanced'` dịch chuyển ngưỡng quyết định sang phía `Y=0`, khiến Precision của `Y=1` tăng nhưng Recall giảm mạnh hơn → **F1-Score cho `Y=1` giảm nhẹ** trên mọi mô hình (trong khi ROC-AUC chỉ cải thiện không đáng kể ~0,001–0,003 ở vài mô hình và tốn gấp đôi thời gian huấn luyện). Do đó trong thực tế chỉ nên cân nhắc SMOTE/Class Weight nếu doanh nghiệp ưu tiên giảm chi phí phát nhầm coupon (tối đa hóa Precision thay vì F1).

---

## 6. Nhật ký Sự cố Kỹ thuật & Cách Khắc phục trong Quá trình Thực hiện

| Thời điểm | Vấn đề phát sinh | Nguyên nhân gốc rễ | Giải pháp đã áp dụng |
|---|---|---|---|
| Cài đặt môi trường | Thiếu `openpyxl`, `seaborn`, `mlxtend`, `catboost`, `tabulate` khi chạy script đầu tiên | Môi trường Python 3.13 mặc định chưa cài các gói mở rộng này | Cài đặt đầy đủ toàn bộ 5 gói (kể cả `catboost-1.2.10` tương thích Python 3.13) và chốt phiên bản trong `requirements.txt` |
| Chạy lần đầu `02_datamining_rules.py` | Lỗi `ValueError: Input X contains NaN` khi đưa dữ liệu vào `KMeans` | Khi đọc file Excel bằng `openpyxl`, cột `age` chứa đồng thời số nguyên (`21, 26, ..., 46` kiểu `int`) và chuỗi (`below21`, `50plus` kiểu `str`), khiến phép `.map()` với khóa dạng chuỗi biến các giá trị số thành `NaN` | Chuẩn hóa `.astype(str).str.strip()` trước khi ánh xạ `ORDINAL_MAPPINGS` ở cả `02_datamining_rules.py` và `03_preprocessing_experiments.py`, đồng thời bổ sung kiểm tra khẳng định không còn `NaN` sau ánh xạ |
| Kiểm soát thời gian khai thác luật | Apriori dễ chậm nếu đưa trực tiếp toàn bộ cột nhị phân dư thừa hoặc để `max_len=None` | Các cột phụ thuộc (`toCoupon_GEQ15min`/`25min`, `direction_opp`) tạo ra tổ hợp thừa và luật hiển nhiên | Loại bỏ cột hằng số/đa cộng tuyến, gộp `travel_time` thành 1 thuộc tính 3 mức độc lập, benchmark Apriori vs FP-Growth tại `min_support ∈ {0.20, 0.15, 0.10}` với `max_len=4` (khớp 100% tập phổ biến) |

---

## 7. Danh mục Toàn bộ Sản phẩm Đầu ra (`outputs/`)

### 7.1. Bảng số liệu (`outputs/tables/`)
- `eda_summary.xlsx` (+ `eda_dataset_summary.csv`, `eda_column_audit.csv`, `eda_acceptance_by_feature.csv`)
- `datamining_rules_and_clustering.xlsx` (+ `dm_apriori_vs_fpgrowth.csv`, `dm_top15_rules_Y1.csv`, `dm_top15_rules_Y0.csv`, `dm_cluster_profiles.csv`)
- `preprocessing_experiments.xlsx` (+ `preprocessing_scenarios_summary.csv`, `s3_feature_selection_scores.csv`)
- `model_comparison_report.xlsx` (+ `model_comparison_full.csv`, `scenario_summary.csv`, `imbalance_comparison.csv`, `best_model_feature_importance.csv`)

### 7.2. Biểu đồ trực quan độ phân giải cao (`outputs/figures/`)
- **EDA (`eda/`):**
  1. `01_target_distribution.png` — Phân bố nhãn `Y` trên Raw và Preprocessed Train/Test.
  2. `02_missing_values.png` — Tỷ lệ giá trị khuyết thiếu theo từng cột.
  3. `03_coupon_expiration_acceptance.png` — Tỷ lệ chấp nhận theo loại Coupon và Heatmap `Coupon × Expiration`.
  4. `04_context_acceptance_rates.png` — Tỷ lệ chấp nhận theo điểm đến, người đi cùng, khung giờ, thời tiết.
  5. `05_coupon_habit_interaction_heatmap.png` — Heatmap tương tác giữa loại Coupon và tần suất thói quen tương ứng.
- **Khai thác dữ liệu bổ trợ (`datamining/`):**
  1. `01_apriori_vs_fpgrowth_benchmark.png` — So sánh thời gian chạy và số lượng tập phổ biến Apriori vs FP-Growth.
  2. `02_association_rules_scatter.png` — Biểu đồ phân bố Support–Confidence–Lift của các luật hướng về `Y=1` và `Y=0`.
  3. `03_top15_rules_y1_y0.png` — Top 15 luật kết hợp cho `Y=1` và Top 15 luật cho `Y=0`.
  4. `04_clustering_elbow_silhouette.png` — Biểu đồ Elbow (Inertia) và Silhouette chọn số cụm tối ưu.
  5. `05_clustering_pca_dendrogram.png` — Trực quan hóa phân cụm K-Means trên PCA 2D và Dendrogram Hierarchical Ward.
- **Tiền xử lý & Mô hình phân lớp (`models/`):**
  1. `00_feature_selection_and_pca.png` — Top 20 đặc trưng quan trọng (S3) và đường cong phương sai tích lũy PCA (S3b).
  2. `01_heatmap_scenario_x_model.png` — Heatmap so sánh chéo `Kịch bản × Mô hình` (ROC-AUC & F1-Score).
  3. `02_model_roc_auc_by_scenario.png` — Biểu đồ cột nhóm ROC-AUC của 10 mô hình qua 5 kịch bản.
  4. `03_roc_curves_best_scenario.png` — Đường cong ROC các mô hình tốt nhất trên kịch bản tối ưu.
  5. `04_best_model_confusion_pr.png` — Confusion Matrix & Precision-Recall Curve của mô hình tốt nhất (`XGBoost` trên `S2`).
  6. `05_best_model_feature_importance.png` — Top 20 đặc trưng quan trọng nhất của mô hình tốt nhất.
  7. `06_imbalance_comparison_and_time_tradeoff.png` — Đối chiếu Default vs SMOTE vs Class Weight và đánh đổi Thời gian huấn luyện vs ROC-AUC.

### 7.3. File lưu Mô hình đã huấn luyện (`outputs/models/`)
Toàn bộ mô hình tốt nhất được đóng gói bằng `joblib` (nén `compress=3`) kèm theo bộ tiền xử lý (`preprocessor`), danh sách đặc trưng (`feature_names`) và độ đo đánh giá (`metrics`) để tái sử dụng hoặc dự đoán trực tiếp:

- `outputs/models/best_model_roc_auc.joblib` — Mô hình tốt nhất toàn cục theo **ROC-AUC** (`XGBoost` trên `S2_Clean_Ord_OHE_Scaler`, AUC = `0.8373`).
- `outputs/models/best_model_f1.joblib` — Mô hình tốt nhất toàn cục theo **F1-Score** (`CatBoost` trên `S2_Clean_Ord_OHE_Scaler`, F1 = `0.8023`, Accuracy = `0.7665`).
- `outputs/models/preprocessors.joblib` — Toàn bộ bộ biến đổi tiền xử lý (`SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `PCA`, `selected_features`) đã `fit` trên tập Train của 5 kịch bản.
- `outputs/models/best_per_scenario/` — Mô hình tốt nhất của từng kịch bản tiền xử lý (5 file `.joblib`).
- `outputs/models/all_models_best_scenario/` — Toàn bộ 10 mô hình đã huấn luyện trên kịch bản tối ưu (`S2_Clean_Ord_OHE_Scaler`).
- `outputs/models/saved_models_summary.json` & `outputs/tables/saved_models_index.csv` — Chỉ mục và siêu dữ liệu các file mô hình đã lưu.

**Ví dụ tải lại mô hình và dự đoán bằng Python:**
```python
import joblib

bundle = joblib.load("outputs/models/best_model_roc_auc.joblib")
model = bundle["model"]
print("Mô hình:", bundle["model_name"], "| Kịch bản:", bundle["scenario"])
print("Độ đo Test:", bundle["metrics"])

# Dự đoán trên dữ liệu X_test đã tiền xử lý theo đúng kịch bản
scenarios = joblib.load("outputs/processed/scenarios.joblib")
X_test = scenarios[bundle["scenario"]]["X_test"]
y_pred = model.predict(X_test[:5])
y_prob = model.predict_proba(X_test[:5])[:, 1]
print("Dự đoán 5 mẫu đầu:", y_pred, "| Xác suất Y=1:", y_prob.round(4))
```

