"""Giai đoạn 5 — Bước 12: Xây dựng Data Warehouse (DuckDB mặc định / hỗ trợ PostgreSQL qua WAREHOUSE_URL).

Chạy lại được nhiều lần (idempotent): xóa và dựng lại toàn bộ bảng/view theo các file SQL
chuẩn trong `warehouse/sql/`:
  1. 01_schema.sql  -> Tạo toàn bộ schema (staging, core, dim, fact, dm, dq, ml).
  2. Python nạp dữ liệu vào stg_coupon_raw, core_coupon_clean, model_run, dm_rules, dq_*, ml_*.
  3. 02_dims.sql    -> Sinh dim_user_profile, dim_context, dim_coupon từ core_coupon_clean.
  4. 03_fact.sql    -> Sinh fact_coupon_offer nối các khóa ngoại.
  5. Python nạp fact_prediction (từ oof_predictions.csv) và dm_cluster (từ dm_cluster_assignments.csv).
  6. 04_views.sql   -> Tạo v_offer_wide và v_calibration.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from config import TABLES_DIR, WAREHOUSE_SQL_DIR, ensure_output_dirs
from utils import label_missing_as_unknown, load_clean_coupon, load_raw_data, print_section
from warehouse.db import execute_sql_file, get_warehouse_engine, get_warehouse_url


def _load_df(engine, table_name: str, df: pd.DataFrame) -> None:
    """Nạp DataFrame vào bảng đích đã tạo sẵn, chuẩn hóa tên cột chữ thường cho tương thích DuckDB/PostgreSQL."""
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    # Thay NaN bằng None để SQL nhận đúng NULL
    out = out.where(pd.notna(out), None)
    out.to_sql(table_name, con=engine, if_exists="append", index=False, chunksize=1000)


def _read_csv_if_exists(filename: str) -> pd.DataFrame:
    path = TABLES_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def build_ml_model_metrics_df() -> pd.DataFrame:
    """Hợp nhất toàn bộ bảng đánh giá mô hình thành bảng chuẩn `ml_model_metrics` có cột `split_protocol`."""
    rows: List[dict] = []
    mid = 1

    def _add(**kwargs):
        nonlocal mid
        rec = {
            "metric_id": mid,
            "source_table": kwargs.get("source_table"),
            "split_protocol": kwargs.get("split_protocol"),
            "protocol": kwargs.get("protocol"),
            "scenario": kwargs.get("scenario"),
            "model": kwargs.get("model"),
            "stage": kwargs.get("stage"),
            "accuracy": kwargs.get("accuracy"),
            "accuracy_std": kwargs.get("accuracy_std"),
            "precision_score": kwargs.get("precision_score"),
            "recall_score": kwargs.get("recall_score"),
            "f1_score": kwargs.get("f1_score"),
            "f1_std": kwargs.get("f1_std"),
            "roc_auc": kwargs.get("roc_auc"),
            "roc_auc_std": kwargs.get("roc_auc_std"),
            "train_accuracy": kwargs.get("train_accuracy"),
            "train_roc_auc": kwargs.get("train_roc_auc"),
            "gap_auc": kwargs.get("gap_auc"),
            "overlap_users_mean": kwargs.get("overlap_users_mean"),
            "note": kwargs.get("note"),
        }
        rows.append(rec)
        mid += 1

    # 1. group_split_comparison.csv (06)
    df_grp = _read_csv_if_exists("group_split_comparison.csv")
    for _, r in df_grp.iterrows():
        is_group = "Group" in str(r.get("Split_Type", ""))
        _add(
            source_table="group_split_comparison",
            split_protocol="group_split" if is_group else "random_split_reference",
            protocol=f"{r.get('Protocol')} | {r.get('Split_Type')}",
            scenario="S2_Clean_Ord_OHE_Scaler",
            model=str(r.get("Model")),
            stage="Default",
            accuracy=r.get("Accuracy_Mean"),
            accuracy_std=r.get("Accuracy_Std"),
            f1_score=r.get("F1_Mean"),
            f1_std=r.get("F1_Std"),
            roc_auc=r.get("ROC_AUC_Mean"),
            roc_auc_std=r.get("ROC_AUC_Std"),
            train_roc_auc=r.get("Train_AUC_Mean"),
            gap_auc=r.get("Gap_AUC_Mean"),
            overlap_users_mean=r.get("Overlap_Users_Mean"),
            note=r.get("Primary_Metric_Note"),
        )

    # 2. cv_scenario_comparison.csv (08)
    df_cv_sc = _read_csv_if_exists("cv_scenario_comparison.csv")
    for _, r in df_cv_sc.iterrows():
        is_group = "Group" in str(r.get("CV_Scheme", ""))
        _add(
            source_table="cv_scenario_comparison",
            split_protocol="group_split" if is_group else "random_split_reference",
            protocol=str(r.get("CV_Scheme")),
            scenario=str(r.get("Scenario")),
            model=str(r.get("Best_Model_In_Scenario")),
            stage="CV_Best_In_Scenario",
            f1_score=r.get("Best_F1_Mean"),
            f1_std=r.get("Best_F1_Std"),
            roc_auc=r.get("Best_AUC_Mean"),
            roc_auc_std=r.get("Best_AUC_Std"),
            note=r.get("Comparison_vs_Top"),
        )

    # 3. cv_final_holdout_report.csv (08)
    df_hold = _read_csv_if_exists("cv_final_holdout_report.csv")
    for _, r in df_hold.iterrows():
        _add(
            source_table="cv_final_holdout_report",
            split_protocol="group_split",
            protocol="Final_Group_Holdout_20pct",
            scenario=str(r.get("Winning_Scenario")),
            model=str(r.get("Winning_Model")),
            stage="Holdout_Once",
            accuracy=r.get("Final_Holdout_Accuracy"),
            precision_score=r.get("Final_Holdout_Precision"),
            recall_score=r.get("Final_Holdout_Recall"),
            f1_score=r.get("Final_Holdout_F1"),
            roc_auc=r.get("Final_Holdout_ROC_AUC"),
            train_roc_auc=r.get("Dev_Train_ROC_AUC"),
            gap_auc=r.get("Final_Gap_AUC"),
            note=str(r.get("Selected_By")),
        )

    # 4. hyperparameter_tuning.csv (09)
    df_tune = _read_csv_if_exists("hyperparameter_tuning.csv")
    for _, r in df_tune.iterrows():
        _add(
            source_table="hyperparameter_tuning",
            split_protocol="group_split",
            protocol="GroupKFold_5_Tuning",
            scenario="FE_Full_Scaled",
            model=str(r.get("Model")),
            stage=str(r.get("Stage")),
            accuracy=r.get("Holdout_Accuracy"),
            f1_score=r.get("CV_F1_Mean"),
            roc_auc=r.get("CV_ROC_AUC_Mean"),
            roc_auc_std=r.get("CV_ROC_AUC_Std"),
            train_roc_auc=r.get("Dev_Train_AUC"),
            gap_auc=r.get("Holdout_Gap_AUC"),
            note=f"Holdout_AUC={r.get('Holdout_ROC_AUC')} | Gap_Reduction={r.get('Gap_Reduction_vs_Default')}",
        )

    # 5. model_comparison_full.csv (04 - random split reference)
    df_mfull = _read_csv_if_exists("model_comparison_full.csv")
    for _, r in df_mfull.iterrows():
        _add(
            source_table="model_comparison_full",
            split_protocol=str(r.get("split_protocol", "random_split_reference")),
            protocol="Random_Holdout_80_20",
            scenario=str(r.get("Scenario")),
            model=str(r.get("Model")),
            stage="Default",
            accuracy=r.get("Accuracy"),
            precision_score=r.get("Precision"),
            recall_score=r.get("Recall"),
            f1_score=r.get("F1_Score"),
            roc_auc=r.get("ROC_AUC"),
            note=f"Train_Time_s={r.get('Train_Time_s')}",
        )

    # 6. model_comparison_train_test_gap.csv (07 - random split reference)
    df_gap = _read_csv_if_exists("model_comparison_train_test_gap.csv")
    for _, r in df_gap.iterrows():
        _add(
            source_table="model_comparison_train_test_gap",
            split_protocol=str(r.get("split_protocol", "random_split_reference")),
            protocol="Random_Holdout_80_20_Overfit",
            scenario=str(r.get("Scenario")),
            model=str(r.get("Model")),
            stage="Default",
            accuracy=r.get("Accuracy"),
            precision_score=r.get("Precision"),
            recall_score=r.get("Recall"),
            f1_score=r.get("F1_Score"),
            roc_auc=r.get("ROC_AUC"),
            train_accuracy=r.get("Train_Accuracy"),
            train_roc_auc=r.get("Train_ROC_AUC"),
            gap_auc=r.get("Gap_ROC_AUC"),
            note=f"Gap_Accuracy={r.get('Gap_Accuracy')}",
        )

    return pd.DataFrame(rows)


def build_feature_importance_df() -> pd.DataFrame:
    frames = []
    fid = 1
    df_s3 = _read_csv_if_exists("s3_feature_selection_scores.csv")
    if len(df_s3) > 0:
        f1 = pd.DataFrame(
            {
                "importance_id": np.arange(fid, fid + len(df_s3), dtype=int),
                "source_name": "S3_RF_Feature_Selection",
                "feature_name": df_s3["Feature"].astype(str),
                "importance": df_s3["RF_Importance"].astype(float),
                "mutual_info": df_s3["Mutual_Info"].astype(float),
            }
        )
        fid += len(df_s3)
        frames.append(f1)

    df_best = _read_csv_if_exists("best_model_feature_importance.csv")
    if len(df_best) > 0:
        f2 = pd.DataFrame(
            {
                "importance_id": np.arange(fid, fid + len(df_best), dtype=int),
                "source_name": "Best_Model_S2_XGBoost",
                "feature_name": df_best["Feature"].astype(str),
                "importance": df_best["Importance"].astype(float),
                "mutual_info": np.nan,
            }
        )
        frames.append(f2)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["importance_id", "source_name", "feature_name", "importance", "mutual_info"]
    )


def main() -> None:
    print_section("GIAI ĐOẠN 5 (12): XÂY DỰNG DATA WAREHOUSE")
    ensure_output_dirs()

    url = get_warehouse_url()
    print(f"WAREHOUSE_URL: {url}")
    engine = get_warehouse_engine(url)

    # Bước 1: Tạo lại schema hoàn chỉnh (idempotent)
    execute_sql_file(engine, WAREHOUSE_SQL_DIR / "01_schema.sql")
    print("[1/6] Đã khởi tạo lược đồ từ warehouse/sql/01_schema.sql")

    # Bước 2: Nạp stg_coupon_raw (12.684 dòng nguyên vẹn) & core_coupon_clean (12.610 dòng, NaN -> 'Unknown')
    loaded_at = datetime.now().isoformat(timespec="seconds")
    df_raw = load_raw_data(fix_column_typos=False)
    df_stg = df_raw.copy()
    df_stg.insert(0, "raw_row_id", np.arange(1, len(df_stg) + 1, dtype=int))
    df_stg.insert(1, "loaded_at", loaded_at)
    df_stg["age"] = df_stg["age"].where(df_stg["age"].notna(), None).astype(object)
    df_stg.loc[df_stg["age"].notna(), "age"] = df_stg.loc[df_stg["age"].notna(), "age"].astype(str).str.strip()
    _load_df(engine, "stg_coupon_raw", df_stg)

    df_clean = load_clean_coupon()
    df_core = label_missing_as_unknown(df_clean)
    df_core["age"] = df_core["age"].astype(str).str.strip()
    _load_df(engine, "core_coupon_clean", df_core)
    print(f"[2/6] Đã nạp stg_coupon_raw ({len(df_stg):,}) và core_coupon_clean ({len(df_core):,})")

    # Bước 3: Dựng Dimension & Fact bằng SQL chuẩn
    execute_sql_file(engine, WAREHOUSE_SQL_DIR / "02_dims.sql")
    execute_sql_file(engine, WAREHOUSE_SQL_DIR / "03_fact.sql")
    print("[3/6] Đã dựng dim_user_profile, dim_context, dim_coupon và fact_coupon_offer bằng SQL")

    # Bước 4: Nạp model_run, fact_prediction (OOF), dm_rules, dm_cluster
    df_mrun = _read_csv_if_exists("model_run.csv")
    _load_df(engine, "model_run", df_mrun)

    df_oof = _read_csv_if_exists("oof_predictions.csv")
    _load_df(engine, "fact_prediction", df_oof)

    df_rules = _read_csv_if_exists("dm_rules_all.csv")
    df_rules.insert(0, "rule_id", np.arange(1, len(df_rules) + 1, dtype=int))
    _load_df(engine, "dm_rules", df_rules)

    df_cl = _read_csv_if_exists("dm_cluster_assignments.csv")
    _load_df(engine, "dm_cluster", df_cl)
    print(
        f"[4/6] Đã nạp model_run ({len(df_mrun)}), fact_prediction ({len(df_oof):,}), "
        f"dm_rules ({len(df_rules):,}), dm_cluster ({len(df_cl):,})"
    )

    # Bước 5: Nạp dq_* và ml_*
    df_audit = _read_csv_if_exists("eda_column_audit.csv").rename(columns={"Column": "column_name"})
    _load_df(engine, "dq_column_audit", df_audit)

    df_dsum = _read_csv_if_exists("eda_dataset_summary.csv").rename(
        columns={"Dataset": "dataset_name", "Rows": "row_count", "Columns": "col_count"}
    )
    _load_df(engine, "dq_dataset_summary", df_dsum)

    df_ml_metrics = build_ml_model_metrics_df()
    _load_df(engine, "ml_model_metrics", df_ml_metrics)

    df_fi = build_feature_importance_df()
    _load_df(engine, "ml_feature_importance", df_fi)

    df_th = _read_csv_if_exists("threshold_analysis.csv")
    _load_df(engine, "ml_threshold", df_th)
    print(
        f"[5/6] Đã nạp dq_column_audit ({len(df_audit)}), dq_dataset_summary ({len(df_dsum)}), "
        f"ml_model_metrics ({len(df_ml_metrics)}), ml_feature_importance ({len(df_fi)}), ml_threshold ({len(df_th)})"
    )

    # Bước 6: Tạo các View phân tích (v_offer_wide, v_calibration)
    execute_sql_file(engine, WAREHOUSE_SQL_DIR / "04_views.sql")
    print("[6/6] Đã tạo các View phân tích v_offer_wide và v_calibration")

    engine.dispose()
    print("[HOÀN TẤT GĐ5] Data Warehouse đã sẵn sàng.")


if __name__ == "__main__":
    main()
