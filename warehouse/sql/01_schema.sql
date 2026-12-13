-- Giai đoạn 5: Định nghĩa lược đồ Data Warehouse (chuẩn ANSI SQL, tương thích DuckDB & PostgreSQL)
-- Xóa theo thứ tự ngược phụ thuộc khóa ngoại để script có thể chạy lặp lại nhiều lần.

DROP VIEW IF EXISTS v_calibration;
DROP VIEW IF EXISTS v_offer_wide;

DROP TABLE IF EXISTS dm_cluster;
DROP TABLE IF EXISTS fact_prediction;
DROP TABLE IF EXISTS fact_coupon_offer;
DROP TABLE IF EXISTS model_run;
DROP TABLE IF EXISTS dim_coupon;
DROP TABLE IF EXISTS dim_context;
DROP TABLE IF EXISTS dim_user_profile;
DROP TABLE IF EXISTS dm_rules;
DROP TABLE IF EXISTS dq_column_audit;
DROP TABLE IF EXISTS dq_dataset_summary;
DROP TABLE IF EXISTS ml_model_metrics;
DROP TABLE IF EXISTS ml_feature_importance;
DROP TABLE IF EXISTS ml_threshold;
DROP TABLE IF EXISTS core_coupon_clean;
DROP TABLE IF EXISTS stg_coupon_raw;

-- 1. Tầng Staging: Dữ liệu gốc nguyên vẹn 12.684 dòng (giữ cả trùng lặp & cột car)
CREATE TABLE stg_coupon_raw (
    raw_row_id INTEGER PRIMARY KEY,
    loaded_at VARCHAR(32) NOT NULL,
    destination VARCHAR(64),
    passanger VARCHAR(64),
    weather VARCHAR(64),
    temperature INTEGER,
    time VARCHAR(32),
    coupon VARCHAR(64),
    expiration VARCHAR(16),
    gender VARCHAR(32),
    age VARCHAR(32),
    maritalstatus VARCHAR(64),
    has_children INTEGER,
    education VARCHAR(128),
    occupation VARCHAR(128),
    income VARCHAR(64),
    car VARCHAR(128),
    bar VARCHAR(32),
    coffeehouse VARCHAR(32),
    carryaway VARCHAR(32),
    restaurantlessthan20 VARCHAR(32),
    restaurant20to50 VARCHAR(32),
    tocoupon_geq5min INTEGER,
    tocoupon_geq15min INTEGER,
    tocoupon_geq25min INTEGER,
    direction_same INTEGER,
    direction_opp INTEGER,
    y INTEGER
);

-- 2. Tầng Core: Dữ liệu đã làm sạch chung (12.610 dòng, 5 cột thói quen đổi NaN -> 'Unknown')
CREATE TABLE core_coupon_clean (
    offer_id INTEGER PRIMARY KEY,
    source_row INTEGER NOT NULL,
    profile_id INTEGER NOT NULL,
    destination VARCHAR(64) NOT NULL,
    passenger VARCHAR(64) NOT NULL,
    weather VARCHAR(64) NOT NULL,
    temperature INTEGER NOT NULL,
    time VARCHAR(32) NOT NULL,
    coupon VARCHAR(64) NOT NULL,
    expiration VARCHAR(16) NOT NULL,
    gender VARCHAR(32) NOT NULL,
    age VARCHAR(32) NOT NULL,
    maritalstatus VARCHAR(64) NOT NULL,
    has_children INTEGER NOT NULL,
    education VARCHAR(128) NOT NULL,
    occupation VARCHAR(128) NOT NULL,
    income VARCHAR(64) NOT NULL,
    bar VARCHAR(32) NOT NULL,
    coffeehouse VARCHAR(32) NOT NULL,
    carryaway VARCHAR(32) NOT NULL,
    restaurantlessthan20 VARCHAR(32) NOT NULL,
    restaurant20to50 VARCHAR(32) NOT NULL,
    tocoupon_geq15min INTEGER NOT NULL,
    tocoupon_geq25min INTEGER NOT NULL,
    direction_same INTEGER NOT NULL,
    travel_time_bin VARCHAR(32) NOT NULL,
    y INTEGER NOT NULL
);

-- 3. Các bảng Dimension (Star Schema)
CREATE TABLE dim_user_profile (
    profile_id INTEGER PRIMARY KEY,
    gender VARCHAR(32) NOT NULL,
    age VARCHAR(32) NOT NULL,
    maritalstatus VARCHAR(64) NOT NULL,
    has_children INTEGER NOT NULL,
    education VARCHAR(128) NOT NULL,
    occupation VARCHAR(128) NOT NULL,
    income VARCHAR(64) NOT NULL,
    bar VARCHAR(32) NOT NULL,
    coffeehouse VARCHAR(32) NOT NULL,
    carryaway VARCHAR(32) NOT NULL,
    restaurantlessthan20 VARCHAR(32) NOT NULL,
    restaurant20to50 VARCHAR(32) NOT NULL
);

CREATE TABLE dim_context (
    context_id INTEGER PRIMARY KEY,
    destination VARCHAR(64) NOT NULL,
    passenger VARCHAR(64) NOT NULL,
    weather VARCHAR(64) NOT NULL,
    temperature INTEGER NOT NULL,
    time VARCHAR(32) NOT NULL
);

CREATE TABLE dim_coupon (
    coupon_id INTEGER PRIMARY KEY,
    coupon VARCHAR(64) NOT NULL,
    expiration VARCHAR(16) NOT NULL
);

-- 4. Bảng Fact chính: các lượt đề xuất mã giảm giá
CREATE TABLE fact_coupon_offer (
    offer_id INTEGER PRIMARY KEY,
    profile_id INTEGER NOT NULL,
    context_id INTEGER NOT NULL,
    coupon_id INTEGER NOT NULL,
    travel_time_bin VARCHAR(32) NOT NULL,
    tocoupon_geq15min INTEGER NOT NULL,
    tocoupon_geq25min INTEGER NOT NULL,
    direction_same INTEGER NOT NULL,
    accepted INTEGER NOT NULL,
    FOREIGN KEY (profile_id) REFERENCES dim_user_profile (profile_id),
    FOREIGN KEY (context_id) REFERENCES dim_context (context_id),
    FOREIGN KEY (coupon_id) REFERENCES dim_coupon (coupon_id)
);

-- 5. Metadata lượt chạy mô hình & Bảng dự đoán Out-of-Fold
CREATE TABLE model_run (
    model_run_id VARCHAR(128) PRIMARY KEY,
    model_name VARCHAR(64) NOT NULL,
    best_params TEXT,
    cv_scheme VARCHAR(128),
    opt_threshold DOUBLE PRECISION,
    oof_roc_auc DOUBLE PRECISION,
    oof_accuracy DOUBLE PRECISION,
    oof_f1 DOUBLE PRECISION,
    oof_f1_at_opt_threshold DOUBLE PRECISION,
    ref_dev_cv_auc DOUBLE PRECISION,
    created_at VARCHAR(32),
    python_version VARCHAR(32),
    sklearn_version VARCHAR(32),
    xgboost_version VARCHAR(32),
    lightgbm_version VARCHAR(32),
    catboost_version VARCHAR(32),
    note TEXT
);

CREATE TABLE fact_prediction (
    offer_id INTEGER PRIMARY KEY,
    model_run_id VARCHAR(128) NOT NULL,
    fold INTEGER NOT NULL,
    proba DOUBLE PRECISION NOT NULL,
    pred_at_0_50 INTEGER NOT NULL,
    pred_at_opt_threshold INTEGER NOT NULL,
    FOREIGN KEY (offer_id) REFERENCES fact_coupon_offer (offer_id),
    FOREIGN KEY (model_run_id) REFERENCES model_run (model_run_id)
);

-- 6. Bảng Khai thác dữ liệu mô tả: Luật kết hợp & Phân cụm
CREATE TABLE dm_rules (
    rule_id INTEGER PRIMARY KEY,
    antecedents TEXT NOT NULL,
    consequents TEXT NOT NULL,
    support DOUBLE PRECISION NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    lift DOUBLE PRECISION NOT NULL,
    rule_target VARCHAR(16) NOT NULL,
    min_support DOUBLE PRECISION NOT NULL
);

CREATE TABLE dm_cluster (
    offer_id INTEGER PRIMARY KEY,
    cluster_id INTEGER NOT NULL,
    algorithm VARCHAR(64) NOT NULL,
    FOREIGN KEY (offer_id) REFERENCES fact_coupon_offer (offer_id)
);

-- 7. Bảng Chất lượng dữ liệu (Data Quality)
CREATE TABLE dq_column_audit (
    column_name VARCHAR(64) PRIMARY KEY,
    dtype VARCHAR(32),
    non_null INTEGER,
    missing_count INTEGER,
    missing_pct DOUBLE PRECISION,
    unique_values INTEGER,
    mode_value VARCHAR(128),
    audit_note TEXT
);

CREATE TABLE dq_dataset_summary (
    dataset_name VARCHAR(128) PRIMARY KEY,
    row_count INTEGER,
    col_count INTEGER,
    total_missing_cells INTEGER,
    columns_with_missing INTEGER,
    exact_duplicate_rows INTEGER,
    y_0_count INTEGER,
    y_1_count INTEGER,
    y_0_pct DOUBLE PRECISION,
    y_1_pct DOUBLE PRECISION
);

-- 8. Các bảng tổng hợp hiệu năng ML
CREATE TABLE ml_model_metrics (
    metric_id INTEGER PRIMARY KEY,
    source_table VARCHAR(64) NOT NULL,
    split_protocol VARCHAR(32) NOT NULL,
    protocol VARCHAR(64),
    scenario VARCHAR(64),
    model VARCHAR(64) NOT NULL,
    stage VARCHAR(32),
    accuracy DOUBLE PRECISION,
    accuracy_std DOUBLE PRECISION,
    precision_score DOUBLE PRECISION,
    recall_score DOUBLE PRECISION,
    f1_score DOUBLE PRECISION,
    f1_std DOUBLE PRECISION,
    roc_auc DOUBLE PRECISION,
    roc_auc_std DOUBLE PRECISION,
    train_accuracy DOUBLE PRECISION,
    train_roc_auc DOUBLE PRECISION,
    gap_auc DOUBLE PRECISION,
    overlap_users_mean DOUBLE PRECISION,
    note TEXT
);

CREATE TABLE ml_feature_importance (
    importance_id INTEGER PRIMARY KEY,
    source_name VARCHAR(64) NOT NULL,
    feature_name VARCHAR(128) NOT NULL,
    importance DOUBLE PRECISION NOT NULL,
    mutual_info DOUBLE PRECISION
);

CREATE TABLE ml_threshold (
    threshold DOUBLE PRECISION PRIMARY KEY,
    oof_precision DOUBLE PRECISION NOT NULL,
    oof_recall DOUBLE PRECISION NOT NULL,
    oof_f1 DOUBLE PRECISION NOT NULL,
    oof_accuracy DOUBLE PRECISION NOT NULL
);
