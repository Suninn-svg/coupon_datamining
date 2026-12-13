"""Ứng dụng Web tối giản kết nối trực tiếp với mô hình dự đoán Coupon (final_model.joblib).

Chức năng:
- Nhập tay 22 thông số theo schema chuẩn (outputs/models/model_schema.json).
- Tải lên file CSV dự đoán hàng loạt, tự tính độ đo nếu file có sẵn cột nhãn Y và cho tải về kết quả.
- Hiển thị đầy đủ các chỉ số đánh giá mô hình (GroupKFold CV, Holdout Test, Random vs Group Split,
  Trước/Sau tinh chỉnh siêu tham số, Phân tích ngưỡng quyết định).

Chạy ứng dụng:
    python app.py
Mở trình duyệt tại:
    http://127.0.0.1:8000
"""

from __future__ import annotations

import io
import json
import time
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import COUPON_TO_FREQ_COL, MODEL_FIG_DIR, MODELS_DIR, PROJECT_ROOT, TABLES_DIR
from preprocessing import RAW_INPUT_FEATURES, normalize_column_names
from utils import load_raw_data

WEB_DIR = PROJECT_ROOT / "web"
FINAL_MODEL_PATH = MODELS_DIR / "final_model.joblib"
MODEL_SCHEMA_PATH = MODELS_DIR / "model_schema.json"

app = FastAPI(title="Coupon Recommendation Predictor", version="1.0.0")

# Mount giao diện tĩnh & biểu đồ đánh giá mô hình
WEB_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
if MODEL_FIG_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(MODEL_FIG_DIR)), name="figures")

# Nạp mô hình & schema một lần khi khởi động
if not FINAL_MODEL_PATH.exists() or not MODEL_SCHEMA_PATH.exists():
    raise RuntimeError(
        "Chưa tìm thấy outputs/models/final_model.joblib hoặc model_schema.json. "
        "Hãy chạy 10_c2_package_final_model.py trước."
    )

PREDICTOR = joblib.load(FINAL_MODEL_PATH)
with open(MODEL_SCHEMA_PATH, "r", encoding="utf-8") as _f:
    MODEL_SCHEMA = json.load(_f)

# 3 tình huống mẫu để thử nhanh trên giao diện
PRESETS: List[Dict[str, Any]] = [
    {
        "id": "likely_accept",
        "name": "Dễ chấp nhận",
        "description": "Đi chơi không vội, bạn bè, nhà hàng <$20, hạn 1 ngày",
        "values": {
            "destination": "No Urgent Place",
            "passenger": "Friend(s)",
            "weather": "Sunny",
            "temperature": 80,
            "time": "2PM",
            "coupon": "Restaurant(<20)",
            "expiration": "1d",
            "gender": "Male",
            "age": "26",
            "maritalStatus": "Single",
            "has_children": 0,
            "education": "Bachelors degree",
            "occupation": "Computer & Mathematical",
            "income": "$50000 - $62499",
            "Bar": "1~3",
            "CoffeeHouse": "1~3",
            "CarryAway": "4~8",
            "RestaurantLessThan20": "4~8",
            "Restaurant20To50": "1~3",
            "toCoupon_GEQ15min": 0,
            "toCoupon_GEQ25min": 0,
            "direction_same": 1,
        },
    },
    {
        "id": "likely_reject",
        "name": "Dễ từ chối",
        "description": "Đi làm 7AM một mình, coupon Bar hạn 2h, chưa từng đi Bar",
        "values": {
            "destination": "Work",
            "passenger": "Alone",
            "weather": "Rainy",
            "temperature": 30,
            "time": "7AM",
            "coupon": "Bar",
            "expiration": "2h",
            "gender": "Female",
            "age": "41",
            "maritalStatus": "Married partner",
            "has_children": 1,
            "education": "Graduate degree (Masters or Doctorate)",
            "occupation": "Education&Training&Library",
            "income": "$75000 - $87499",
            "Bar": "never",
            "CoffeeHouse": "less1",
            "CarryAway": "1~3",
            "RestaurantLessThan20": "1~3",
            "Restaurant20To50": "less1",
            "toCoupon_GEQ15min": 1,
            "toCoupon_GEQ25min": 1,
            "direction_same": 0,
        },
    },
    {
        "id": "coffee_borderline",
        "name": "Tình huống trung tính",
        "description": "Về nhà 6PM, coupon Coffee House hạn 1d, thỉnh thoảng uống cà phê",
        "values": {
            "destination": "Home",
            "passenger": "Partner",
            "weather": "Sunny",
            "temperature": 55,
            "time": "6PM",
            "coupon": "Coffee House",
            "expiration": "1d",
            "gender": "Female",
            "age": "31",
            "maritalStatus": "Unmarried partner",
            "has_children": 0,
            "education": "Some college - no degree",
            "occupation": "Sales & Related",
            "income": "$37500 - $49999",
            "Bar": "less1",
            "CoffeeHouse": "less1",
            "CarryAway": "1~3",
            "RestaurantLessThan20": "1~3",
            "Restaurant20To50": "less1",
            "toCoupon_GEQ15min": 1,
            "toCoupon_GEQ25min": 0,
            "direction_same": 0,
        },
    },
]


class SinglePredictRequest(BaseModel):
    features: Dict[str, Any]
    threshold: Optional[float] = Field(default=None, ge=0.01, le=0.99)


class CsvPredictRequest(BaseModel):
    csv_text: str
    filename: str = "uploaded.csv"
    threshold: Optional[float] = Field(default=None, ge=0.01, le=0.99)


def _safe_read_csv_records(filename: str) -> List[Dict[str, Any]]:
    path = TABLES_DIR / filename
    if not path.exists():
        return []
    df = pd.read_csv(path)
    df = df.replace({np.nan: None})
    return df.to_dict(orient="records")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/schema")
def get_schema() -> JSONResponse:
    return JSONResponse(
        {
            "schema": MODEL_SCHEMA,
            "presets": PRESETS,
        }
    )


@app.post("/api/predict")
def predict_single(req: SinglePredictRequest) -> JSONResponse:
    t0 = time.perf_counter()
    th = PREDICTOR.optimal_threshold if req.threshold is None else float(req.threshold)

    # Chuyển chuỗi rỗng thành None đối với các cột nullable (5 cột tần suất)
    cleaned: Dict[str, Any] = {}
    for k, v in req.features.items():
        if isinstance(v, str) and v.strip() == "":
            cleaned[k] = None
        else:
            cleaned[k] = v

    try:
        res = PREDICTOR.predict_one(cleaned, threshold=th)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    # Trích xuất vài tín hiệu giải thích ngắn gọn (ngữ cảnh & khớp thói quen)
    coupon_val = cleaned.get("coupon")
    freq_col = COUPON_TO_FREQ_COL.get(coupon_val)
    habit_val = cleaned.get(freq_col) if freq_col else None
    signals = []
    if freq_col and habit_val is not None:
        if habit_val in ("1~3", "4~8", "gt8"):
            signals.append(f"Khớp thói quen: thường ghé {freq_col} ({habit_val}/tháng).")
        elif habit_val == "never":
            signals.append(f"Lệch thói quen: chưa từng ghé {freq_col} (never).")
        else:
            signals.append(f"Tần suất ghé {freq_col} thấp ({habit_val}/tháng).")
    if cleaned.get("expiration") == "1d":
        signals.append("Thời hạn dài (1d) làm tăng khả năng chấp nhận.")
    elif cleaned.get("expiration") == "2h":
        signals.append("Thời hạn ngắn (2h) tạo áp lực thời gian.")
    if str(cleaned.get("toCoupon_GEQ25min")) == "1":
        signals.append("Khoảng cách xa (≥ 25 phút) thường giảm tỷ lệ dùng mã.")
    elif str(cleaned.get("direction_same")) == "1":
        signals.append("Cùng hướng di chuyển giúp thuận tiện sử dụng.")

    return JSONResponse(
        {
            "probability_accept": res["probability_accept"],
            "probability_reject": round(1.0 - res["probability_accept"], 6),
            "prediction": res["prediction"],
            "label": res["label"],
            "threshold_used": th,
            "inference_ms": elapsed_ms,
            "signals": signals,
        }
    )


@app.post("/api/predict-csv")
def predict_csv(req: CsvPredictRequest) -> JSONResponse:
    t0 = time.perf_counter()
    th = PREDICTOR.optimal_threshold if req.threshold is None else float(req.threshold)

    if not req.csv_text or not req.csv_text.strip():
        raise HTTPException(status_code=422, detail="Nội dung file CSV đang trống.")

    try:
        df_in = pd.read_csv(io.StringIO(req.csv_text))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Không đọc được file CSV: {exc}") from exc

    if len(df_in) == 0:
        raise HTTPException(status_code=422, detail="File CSV không có dòng dữ liệu nào.")

    df_norm = normalize_column_names(df_in)
    has_ground_truth = "Y" in df_norm.columns

    try:
        probs = PREDICTOR.predict_proba(df_norm)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    preds = (probs >= th).astype(int)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    df_out = df_norm.copy()
    df_out["Prob_Y1"] = np.round(probs, 4)
    df_out["Predicted_Y"] = preds
    df_out["Predicted_Label"] = np.where(preds == 1, "Chấp nhận", "Từ chối")

    # Tính độ đo trực tiếp nếu CSV có cột nhãn thật Y
    live_metrics = None
    if has_ground_truth:
        valid_mask = df_norm["Y"].notna()
        y_true = df_norm.loc[valid_mask, "Y"].astype(int).values
        y_pred_eval = preds[valid_mask.values]
        y_prob_eval = probs[valid_mask.values]
        if len(y_true) > 0:
            cm = confusion_matrix(y_true, y_pred_eval, labels=[0, 1])
            roc_auc = (
                round(float(roc_auc_score(y_true, y_prob_eval)), 4)
                if len(np.unique(y_true)) == 2
                else None
            )
            live_metrics = {
                "evaluated_rows": int(len(y_true)),
                "accuracy": round(float(accuracy_score(y_true, y_pred_eval)), 4),
                "precision": round(float(precision_score(y_true, y_pred_eval, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred_eval, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_true, y_pred_eval, zero_division=0)), 4),
                "roc_auc": roc_auc,
                "confusion_matrix": {
                    "tn": int(cm[0, 0]),
                    "fp": int(cm[0, 1]),
                    "fn": int(cm[1, 0]),
                    "tp": int(cm[1, 1]),
                },
            }

    # Chuẩn bị bảng xem trước (tối đa 200 dòng để giao diện luôn nhẹ và mượt)
    preview_cols = [
        c
        for c in [
            "coupon",
            "expiration",
            "destination",
            "passenger",
            "weather",
            "time",
            "age",
            "Y",
            "Prob_Y1",
            "Predicted_Y",
            "Predicted_Label",
        ]
        if c in df_out.columns
    ]
    preview_df = df_out[preview_cols].head(200).replace({np.nan: None})
    preview_rows = preview_df.to_dict(orient="records")
    for idx, row in enumerate(preview_rows, start=1):
        row["_row"] = idx

    # Histogram phân bố xác suất 10 khoảng (0.0..1.0)
    hist_counts, _ = np.histogram(probs, bins=np.linspace(0.0, 1.0, 11))
    prob_bins = [
        {"range": f"{i*10}–{(i+1)*10}%", "count": int(hist_counts[i])} for i in range(10)
    ]

    csv_output = df_out.to_csv(index=False)

    return JSONResponse(
        {
            "filename": req.filename,
            "summary": {
                "total_rows": int(len(df_out)),
                "accepted_count": int((preds == 1).sum()),
                "rejected_count": int((preds == 0).sum()),
                "accept_rate": round(float((preds == 1).mean() * 100), 2),
                "avg_probability": round(float(probs.mean()), 4),
                "threshold_used": th,
                "inference_ms": elapsed_ms,
                "has_ground_truth": has_ground_truth,
            },
            "live_metrics": live_metrics,
            "prob_distribution": prob_bins,
            "preview_columns": preview_cols,
            "preview_rows": preview_rows,
            "preview_truncated": len(df_out) > 200,
            "csv_output": csv_output,
        }
    )


@app.get("/api/sample-csv")
def download_sample_csv() -> PlainTextResponse:
    """Trả về file CSV mẫu 30 dòng thật từ bộ dữ liệu gốc (gồm cột Y để test độ đo trực tiếp)."""
    df_raw = load_raw_data(fix_column_typos=True).drop_duplicates().reset_index(drop=True)
    sample = df_raw.sample(n=30, random_state=42)[RAW_INPUT_FEATURES + ["Y"]]
    csv_text = sample.to_csv(index=False)
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="coupon_sample_30rows.csv"'},
    )


@app.get("/api/metrics")
def get_metrics() -> JSONResponse:
    """Trả về toàn bộ chỉ số đánh giá của mô hình từ các thí nghiệm đã chạy."""
    tuned_sel_path = MODELS_DIR / "tuned_selection.json"
    tuned_sel = json.loads(tuned_sel_path.read_text(encoding="utf-8")) if tuned_sel_path.exists() else {}

    return JSONResponse(
        {
            "model_metadata": MODEL_SCHEMA.get("model_metadata", {}),
            "tuned_selection": tuned_sel,
            "group_split_comparison": _safe_read_csv_records("group_split_comparison.csv"),
            "hyperparameter_tuning": _safe_read_csv_records("hyperparameter_tuning.csv"),
            "cv_scenario_comparison": _safe_read_csv_records("cv_scenario_comparison.csv"),
            "cv_final_holdout": _safe_read_csv_records("cv_final_holdout_report.csv"),
            "scenario_summary": _safe_read_csv_records("scenario_summary.csv"),
            "figures": [
                {
                    "title": "Phân tích ngưỡng quyết định (Precision / Recall / F1)",
                    "url": "/figures/07_threshold_analysis.png",
                },
                {
                    "title": "Random Split vs Group Split (Thước đo khách hàng mới)",
                    "url": "/figures/08_group_split_vs_random_split.png",
                },
                {
                    "title": "Trước & Sau tinh chỉnh siêu tham số (Giảm Overfit Gap)",
                    "url": "/figures/11_hyperparameter_tuning_gap.png",
                },
            ],
        }
    )


if __name__ == "__main__":
    print("Đang khởi chạy giao diện Coupon Predictor tại: http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
