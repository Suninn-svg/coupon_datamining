"""Nhóm C2 & C3: Đóng gói Pipeline dự đoán hoàn chỉnh (final_model.joblib) và Schema đầu vào.

- Đọc mô hình tốt nhất đã được chọn theo GroupKFold CV (A2) và tinh chỉnh chống overfit (B1)
  từ outputs/models/tuned_selection.json.
- Xây dựng sklearn Pipeline hoàn chỉnh: CouponFeatureTransformer(use_domain_features=True) + Mô hình đã tune.
- Refit pipeline trên toàn bộ tập dữ liệu sau lọc trùng lặp (12.610 dòng) trước khi đóng gói
  (ghi nhận rõ ràng refit_on_full_data=True trong metadata để tách biệt với điểm CV/Holdout).
- Đóng gói trong lớp CouponPredictor (nhận dict/DataFrame thô, kiểm tra schema nghiêm ngặt,
  trả về xác suất chấp nhận Y=1) và lưu bằng joblib ra outputs/models/final_model.joblib.
- Xuất outputs/models/model_schema.json (tên cột, kiểu dữ liệu, nullable, danh sách giá trị hợp lệ
  để giao diện demo dựng dropdown) kèm metadata phiên bản Python/sklearn/xgboost/lightgbm/catboost
  và ngày huấn luyện (C3).
- Xuất file đối chiếu tham chiếu outputs/models/smoke_test_reference.json cho 20 dòng đầu dữ liệu gốc
  để scripts/smoke_test.py kiểm tra sai khác < 1e-6.
"""

from datetime import datetime
import json
import platform
import sys

import catboost
import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.pipeline import Pipeline

from config import (
    DROP_COLS_RAW,
    FREQ_COLS,
    MODELS_DIR,
    ORDINAL_MAPPINGS,
    PROJECT_ROOT,
    RANDOM_STATE,
    TARGET_COL,
    ensure_output_dirs,
)
from model_factory import build_tuned_estimator
from preprocessing import (
    CouponFeatureTransformer,
    CouponPredictor,
    RAW_INPUT_FEATURES,
    normalize_column_names,
)
from utils import load_raw_data, print_section


def build_input_schema(df_raw: pd.DataFrame) -> dict:
    """Sinh schema đầu vào liệt kê cột, kiểu dữ liệu và giá trị hợp lệ (cho dropdown giao diện demo)."""
    df = normalize_column_names(df_raw)
    int_cols = {"temperature", "has_children", "toCoupon_GEQ15min", "toCoupon_GEQ25min", "direction_same"}

    features_schema = {}
    for col in RAW_INPUT_FEATURES:
        if col in int_cols:
            vals = sorted(int(v) for v in df[col].dropna().unique().tolist())
            dtype = "int"
        elif col in ORDINAL_MAPPINGS:
            vals = list(ORDINAL_MAPPINGS[col].keys())
            dtype = "str"
        else:
            vals = sorted(df[col].dropna().astype(str).str.strip().unique().tolist())
            dtype = "str"

        features_schema[col] = {
            "dtype": dtype,
            "nullable": col in FREQ_COLS,
            "allowed_values": vals,
            "example": vals[0],
        }

    return {
        "schema_version": "1.0",
        "target": {
            "name": TARGET_COL,
            "positive_label": 1,
            "meaning": {"1": "Chấp nhận mã giảm giá", "0": "Từ chối mã giảm giá"},
        },
        "note": "Tên cột 'passanger' (nếu có từ file gốc) sẽ được tự động chuẩn hóa thành 'passenger'.",
        "num_input_features": len(features_schema),
        "features": features_schema,
    }


def main() -> None:
    print_section("NHÓM C2 & C3: ĐÓNG GÓI FINAL_MODEL.JOBLIB & MODEL_SCHEMA.JSON")
    ensure_output_dirs()

    sel_path = MODELS_DIR / "tuned_selection.json"
    if not sel_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {sel_path}. Hãy chạy 09_b1_b2_tuning_threshold.py trước.")
    with open(sel_path, "r", encoding="utf-8") as f:
        selection = json.load(f)

    model_name = selection["selected_model"]
    best_params = selection["best_params"]
    opt_threshold = float(selection["optimal_threshold_f1"])

    df_raw_full = load_raw_data(fix_column_typos=False)
    schema = build_input_schema(df_raw_full)

    df_dedup = normalize_column_names(df_raw_full).drop_duplicates().reset_index(drop=True)
    X_full = df_dedup[RAW_INPUT_FEATURES].copy()
    y_full = df_dedup[TARGET_COL].astype(int).values

    # Xây dựng sklearn Pipeline hoàn chỉnh (Tiền xử lý + Mô hình đã tune theo B1)
    estimator = build_tuned_estimator(model_name, best_params)
    full_pipeline = Pipeline(
        [
            (
                "prep",
                CouponFeatureTransformer(
                    use_domain_features=True,
                    select_top_k=None,
                    pca_variance=None,
                    scale=True,
                    random_state=RANDOM_STATE,
                ),
            ),
            ("clf", estimator),
        ]
    )

    # Refit trên toàn bộ dữ liệu sau bỏ trùng (12.610 dòng) trước khi lưu cho demo/production
    full_pipeline.fit(X_full, y_full)

    metadata = {
        "model_name": model_name,
        "selected_by": selection["selected_by"],
        "best_params": best_params,
        "optimal_threshold_f1": opt_threshold,
        "default_threshold": 0.5,
        "refit_on_full_data": True,
        "full_data_rows": int(len(X_full)),
        "note_refit": (
            "Mô hình được chọn theo GroupKFold CV (A2) và tinh chỉnh chống overfit (B1) trên tập Development (80%), "
            "sau đó refit trên toàn bộ 12.610 dòng (train+test sau bỏ trùng) trước khi đóng gói phục vụ demo."
        ),
        "cv_metrics_groupkfold": selection["cv_metrics"],
        "holdout_metrics_unseen_users": selection["holdout_metrics"],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__,
            "catboost": catboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "relative_model_path": str((MODELS_DIR / "final_model.joblib").relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "relative_schema_path": str((MODELS_DIR / "model_schema.json").relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }

    predictor = CouponPredictor(
        pipeline=full_pipeline,
        schema=schema,
        optimal_threshold=opt_threshold,
        metadata=metadata,
    )

    final_model_path = MODELS_DIR / "final_model.joblib"
    schema_path = MODELS_DIR / "model_schema.json"
    ref_path = MODELS_DIR / "smoke_test_reference.json"

    joblib.dump(predictor, final_model_path, compress=3)

    schema_out = dict(schema)
    schema_out["model_metadata"] = metadata
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(schema_out, f, ensure_ascii=False, indent=2)

    # Lưu xác suất tham chiếu từ pipeline lúc huấn luyện trên 20 dòng đầu dữ liệu gốc cho smoke_test.py
    sample20_raw = df_raw_full.head(20)
    sample20_clean = normalize_column_names(sample20_raw)[RAW_INPUT_FEATURES]
    ref_probs = full_pipeline.predict_proba(sample20_clean)[:, 1].tolist()
    with open(ref_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_rows": 20,
                "reference_probs": ref_probs,
                "optimal_threshold_f1": opt_threshold,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Kiểm tra nhanh dự đoán 1 tình huống đơn lẻ dạng dict
    demo_case = {
        "destination": "Home",
        "passenger": "Alone",
        "weather": "Sunny",
        "temperature": 55,
        "time": "6PM",
        "coupon": "Restaurant(<20)",
        "expiration": "1d",
        "gender": "Male",
        "age": "26",
        "maritalStatus": "Single",
        "has_children": 0,
        "education": "Bachelors degree",
        "occupation": "Computer & Mathematical",
        "income": "$25000 - $37499",
        "Bar": "1~3",
        "CoffeeHouse": "1~3",
        "CarryAway": "4~8",
        "RestaurantLessThan20": "4~8",
        "Restaurant20To50": "less1",
        "toCoupon_GEQ15min": 0,
        "toCoupon_GEQ25min": 0,
        "direction_same": 1,
    }
    demo_out = predictor.predict_one(demo_case)
    print(f"Mô hình đóng gói: {model_name} (refit trên {len(X_full):,} dòng)")
    print(f"Ngưỡng tối ưu F1: {opt_threshold:.2f} | Metadata môi trường: Python {metadata['environment']['python']}, sklearn {metadata['environment']['scikit_learn']}")
    print(f"Thử dự đoán 1 tình huống thô (dict): {demo_out}")
    print(f"[HOÀN TẤT C2] Đã lưu {final_model_path.relative_to(PROJECT_ROOT)} và {schema_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
