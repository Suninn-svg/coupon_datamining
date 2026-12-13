# DM_Project — In-Vehicle Coupon Recommendation (Data Mining, ML & Data Warehouse)

Đồ án môn **Khai thác dữ liệu (Data Mining)**: phân tích hành vi, khai thác tập phổ biến / luật kết hợp / phân cụm, xây dựng Data Warehouse chuẩn Star Schema, huấn luyện & tinh chỉnh mô hình phân lớp chống Data Leakage và triển khai Dashboard phân tích + giao diện dự đoán.

---

## 1. Kiến trúc Luồng Dữ liệu (Pipeline)

```text
in-vehicle-coupon-recommendation.xlsx (12.684 dòng)
   │
   ├──> [01_eda.py] Khám phá dữ liệu & kiểm định chất lượng (dq_*)
   │
   └──> [00_clean_common.py] Làm sạch chung -> outputs/processed/clean_coupon.csv
           (12.610 dòng, 567 profile_id, giữ nguyên NaN ở 5 cột thói quen)
           │
           ├──> [02_datamining_rules.py] Tập phổ biến, Luật kết hợp (INSIGHT), Phân cụm K-Means
           │       -> dm_rules_all.csv, dm_cluster_assignments.csv
           │
           ├──> NHÁNH ML (chỉ fit imputer/encoder/scaler/selection/SMOTE trên Train từng fold)
           │       ├──> [03_preprocessing_experiments.py] 5 kịch bản (S1, S2, S3, S3b_PCA, S4_SMOTE)
           │       ├──> [04_model_comparison.py] So sánh 5 kịch bản × 10 mô hình (random_split_reference)
           │       ├──> [06_a1_group_split.py] Random Split vs Group Split (567 hồ sơ người dùng)
           │       ├──> [07_a3_train_test_gap.py] Báo cáo Train vs Test & Overfit Gap
           │       ├──> [08_a2_cross_validation.py] 5-Fold CV toàn bộ Pipeline + Holdout niêm phong 1 lần
           │       ├──> [09_b1_b2_tuning_threshold.py] RandomizedSearchCV (GroupKFold) + Phân tích ngưỡng
           │       ├──> [10_c2_package_final_model.py] Đóng gói final_model.joblib + model_schema.json
           │       ├──> [scripts/smoke_test.py] Kiểm thử sai khác < 1e-6 & chặn đầu vào lạ
           │       └──> [11_export_oof_predictions.py] Dự đoán Out-of-Fold (0 user trùng) cho DW
           │
           └──> NHÁNH DATA WAREHOUSE & DASHBOARD (giữ giá trị chữ dễ đọc, không One-Hot/scale)
                   ├──> [12_build_warehouse.py] Nạp Star Schema (warehouse/sql/*.sql) -> DuckDB / PostgreSQL
                   ├──> [scripts/test_warehouse.py] Kiểm thử toàn vẹn số dòng, FK, accepted rate
                   ├──> [dashboard/app.py] Streamlit Dashboard 6 trang (đọc 100% từ DW)
                   └──> [05_generate_word_report.py] Báo cáo Word hoàn chỉnh (.docx)
```

---

## 2. Cài đặt Môi trường

```powershell
python -m pip install -r requirements.txt
```

Nếu muốn chuyển Data Warehouse sang **PostgreSQL**, cài thêm driver tùy chọn:
```powershell
python -m pip install psycopg2-binary
```

---

## 3. Cách Chạy Pipeline

### Chạy toàn bộ một lệnh
```powershell
python run_all.py
```
*(Mặc định `config.USE_RULE_FEATURES = False` nên bước tùy chọn `13_rule_features_experiment.py` không chạy. Đổi thành `True` trong `config.py` nếu muốn chạy thử nghiệm S5.)*

### Hoặc chạy riêng từng bước theo thứ tự
```powershell
python 00_clean_common.py
python 01_eda.py
python 02_datamining_rules.py
python 03_preprocessing_experiments.py
python 04_model_comparison.py
python 06_a1_group_split.py
python 07_a3_train_test_gap.py
python 08_a2_cross_validation.py
python 09_b1_b2_tuning_threshold.py
python 10_c2_package_final_model.py
python scripts/smoke_test.py
python 11_export_oof_predictions.py
python 12_build_warehouse.py
python scripts/test_warehouse.py
python 05_generate_word_report.py
```

---

## 4. Cấu hình Data Warehouse (DuckDB mặc định / PostgreSQL qua `WAREHOUSE_URL`)

Mặc định `12_build_warehouse.py`, `scripts/test_warehouse.py` và `dashboard/app.py` dùng **DuckDB** tại `warehouse/coupon_dw.duckdb`.

Để chuyển sang **PostgreSQL** mà không cần sửa mã nguồn, chỉ cần đặt biến môi trường `WAREHOUSE_URL` trước khi chạy:

```powershell
# PowerShell (Windows)
$env:WAREHOUSE_URL = "postgresql+psycopg2://user:password@localhost:5432/coupon_dw"
python 12_build_warehouse.py
python scripts/test_warehouse.py
streamlit run dashboard/app.py
```

Toàn bộ DDL/DML đặt trong `warehouse/sql/` (`01_schema.sql`, `02_dims.sql`, `03_fact.sql`, `04_views.sql`) sử dụng chuẩn ANSI SQL và tên cột chữ thường để tương thích trực tiếp cả DuckDB lẫn PostgreSQL.

---

## 5. Khởi chạy Giao diện & Dashboard

### 5.1. Streamlit Data Warehouse Dashboard (6 trang — đọc 100% từ Warehouse)
```powershell
streamlit run dashboard/app.py
```
Gồm 6 trang: **Tổng quan**, **Hồ sơ người dùng**, **Chất lượng dữ liệu**, **Hiệu quả mô hình** (kèm `v_calibration`), **Luật và Cụm**, và **Dự đoán** (form dựng từ `model_schema.json`, ngưỡng mặc định `0.50`).

### 5.2. Giao diện Web dự đoán tối giản (FastAPI — Nhập tay & Tải file CSV)
```powershell
python app.py
# Mở trình duyệt tại: http://127.0.0.1:8000
```

---

## 6. Tài liệu & Tóm tắt Quá trình
- Mục lục tóm tắt từng bước: `step_summaries/00_INDEX.md`
- Báo cáo Word hoàn chỉnh: `docs/Bao_Cao_Do_An_Khai_Thac_Du_Lieu.docx`
- Báo cáo Markdown chi tiết: `docs/QUA_TRINH_THUC_HIEN.md`
- Bản sao baseline đối chiếu hồi quy: `outputs/baseline_before_refactor/`
