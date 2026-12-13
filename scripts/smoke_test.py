"""Smoke Test nghiệm thu mô hình đóng gói (Nhóm C2).

Kiểm tra:
1. Tải outputs/models/final_model.joblib và outputs/models/model_schema.json.
2. Lấy 20 dòng dữ liệu gốc từ in-vehicle-coupon-recommendation.xlsx, dự đoán qua
   final_model.joblib (cả batch DataFrame lẫn từng dòng dict qua predict_one) và
   so khớp với xác suất tham chiếu từ pipeline lúc huấn luyện (yêu cầu sai khác < 1e-6).
3. Kiểm tra đầu vào bất hợp lệ (giá trị lạ, thiếu cột, sai kiểu số) -> phải báo ValueError rõ ràng.
"""

import json
from pathlib import Path
import sys

import joblib
import numpy as np

# Đảm bảo import được config/preprocessing khi chạy từ bất kỳ thư mục nào
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MODELS_DIR
from utils import load_raw_data


def main() -> None:
    model_path = MODELS_DIR / "final_model.joblib"
    schema_path = MODELS_DIR / "model_schema.json"
    ref_path = MODELS_DIR / "smoke_test_reference.json"

    assert model_path.exists(), f"Thiếu file {model_path}"
    assert schema_path.exists(), f"Thiếu file {schema_path}"
    assert ref_path.exists(), f"Thiếu file {ref_path}"

    predictor = joblib.load(model_path)
    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)
    with open(ref_path, "r", encoding="utf-8") as f:
        ref_data = json.load(f)

    # 1. Lấy 20 dòng dữ liệu gốc (giữ nguyên tên cột gốc 'passanger' để kiểm tra tự động chuẩn hóa)
    df_raw20 = load_raw_data(fix_column_typos=False).head(20)
    probs_batch = predictor.predict_proba(df_raw20)
    ref_probs = np.asarray(ref_data["reference_probs"], dtype=float)

    max_diff_batch = float(np.max(np.abs(probs_batch - ref_probs)))
    assert max_diff_batch < 1e-6, f"Sai khác batch quá lớn: {max_diff_batch}"

    # 2. Kiểm tra dự đoán từng dòng dạng dict thô (giống giao diện demo)
    single_diffs = []
    for i in range(len(df_raw20)):
        rec = df_raw20.iloc[i].to_dict()
        out = predictor.predict_one(rec)
        assert out["threshold_used"] == 0.5, f"Ngưỡng mặc định phải là 0.5, nhận {out['threshold_used']}"
        assert "optimal_threshold_f1" in out
        assert 0.0 <= out["probability_accept"] <= 1.0
        assert out["prediction"] in (0, 1)
        single_diffs.append(abs(out["probability_accept"] - ref_probs[i]))
    max_diff_single = float(max(single_diffs))
    assert max_diff_single < 1e-5, f"Sai khác single-dict quá lớn: {max_diff_single}"

    # Kiểm tra tùy chọn truyền ngưỡng tối ưu F1 tường minh
    out_opt = predictor.predict_one(df_raw20.iloc[0].to_dict(), threshold=predictor.optimal_threshold)
    assert out_opt["threshold_used"] == predictor.optimal_threshold

    # 3. Kiểm tra đầu vào có giá trị lạ -> phải báo lỗi ValueError rõ ràng
    valid_record = df_raw20.iloc[0].to_dict()

    # 3a. Giá trị phân loại lạ
    bad_cat = dict(valid_record)
    bad_cat["destination"] = "Mars"
    try:
        predictor.predict_one(bad_cat)
        raise AssertionError("LỖI: Đầu vào destination='Mars' không báo lỗi!")
    except ValueError as err:
        print(f"[OK] Giá trị phân loại lạ bị chặn đúng: {err}")

    # 3b. Giá trị số ngoài miền hợp lệ
    bad_num = dict(valid_record)
    bad_num["temperature"] = 999
    try:
        predictor.predict_one(bad_num)
        raise AssertionError("LỖI: Đầu vào temperature=999 không báo lỗi!")
    except ValueError as err:
        print(f"[OK] Giá trị số ngoài miền bị chặn đúng: {err}")

    # 3c. Thiếu cột bắt buộc
    bad_missing_col = dict(valid_record)
    bad_missing_col.pop("coupon", None)
    try:
        predictor.predict_one(bad_missing_col)
        raise AssertionError("LỖI: Đầu vào thiếu cột 'coupon' không báo lỗi!")
    except ValueError as err:
        print(f"[OK] Đầu vào thiếu cột bị chặn đúng: {err}")

    # 3d. Giá trị NaN ở cột không cho phép null
    bad_null = dict(valid_record)
    bad_null["weather"] = None
    try:
        predictor.predict_one(bad_null)
        raise AssertionError("LỖI: Đầu vào weather=None không báo lỗi!")
    except ValueError as err:
        print(f"[OK] Đầu vào null bất hợp lệ bị chặn đúng: {err}")

    print("\n=== SMOKE TEST THÀNH CÔNG 100% ===")
    print(f"  Mô hình         : {predictor.metadata.get('model_name')} (refit={predictor.metadata.get('refit_on_full_data')})")
    print(f"  Schema features : {schema['num_input_features']} cột đầu vào")
    print(f"  Max diff batch  : {max_diff_batch:.2e} (< 1e-6)")
    print(f"  Max diff single : {max_diff_single:.2e}")
    print(f"  Mẫu dự đoán #1  : {predictor.predict_one(valid_record)}")


if __name__ == "__main__":
    main()
