"""Giai đoạn 4 — Bước 11: Xuất dự đoán Out-of-Fold (OOF) theo GroupKFold cho Data Warehouse.

Mục đích:
- Data Warehouse CHỈ chứa dự đoán mà mô hình CHƯA từng thấy người dùng đó trong quá trình huấn luyện
  (không dùng `final_model.joblib` vì mô hình cuối đã refit trên toàn bộ 12.610 dòng).
- Đọc cấu hình mô hình đã tune từ `outputs/models/tuned_selection.json`.
- Chạy GroupKFold(5) theo `profile_id` trên `outputs/processed/clean_coupon.csv`:
  mỗi fold fit `Pipeline([CouponFeatureTransformer(use_domain_features=True, select_top_k=None,
  pca_variance=None, scale=True, random_state=42), build_tuned_estimator(...)])` trên train
  và dự đoán xác suất trên fold giữ lại.

Đầu ra:
- outputs/tables/oof_predictions.csv
- outputs/tables/model_run.csv
"""

from datetime import datetime
import json
import sys
import warnings

import catboost
import lightgbm
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from config import MODELS_DIR, RANDOM_STATE, TABLES_DIR, TARGET_COL, ensure_output_dirs
from model_factory import build_tuned_estimator
from preprocessing import CouponFeatureTransformer, RAW_INPUT_FEATURES
from utils import load_clean_coupon, print_section

warnings.filterwarnings("ignore")


def main() -> None:
    print_section("GIAI ĐOẠN 4 (11): XUẤT DỰ ĐOÁN OUT-OF-FOLD (GROUPKFOLD 5-FOLD)")
    ensure_output_dirs()

    sel_path = MODELS_DIR / "tuned_selection.json"
    if not sel_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {sel_path}. Hãy chạy 09_b1_b2_tuning_threshold.py trước.")
    with open(sel_path, "r", encoding="utf-8") as f:
        selection = json.load(f)

    model_name = selection["selected_model"]
    best_params = selection["best_params"]
    opt_th = float(selection["optimal_threshold_f1"])
    ref_cv_auc = float(selection["cv_metrics"]["CV_ROC_AUC_Mean"])

    df_clean = load_clean_coupon()
    X_all = df_clean[RAW_INPUT_FEATURES].copy()
    y_all = df_clean[TARGET_COL].astype(int).values
    groups = df_clean["profile_id"].astype(int).values
    offer_ids = df_clean["offer_id"].astype(int).values

    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(df_clean), dtype=float)
    oof_folds = np.zeros(len(df_clean), dtype=int)

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_all, y_all, groups), start=1):
        # Kiểm tra 0 người dùng trùng giữa train và validation fold
        overlap = set(groups[tr_idx]).intersection(set(groups[va_idx]))
        assert len(overlap) == 0, f"Fold {fold_idx} bị trùng {len(overlap)} profile_id!"

        pipe = Pipeline(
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
                ("clf", build_tuned_estimator(model_name, best_params)),
            ]
        )
        pipe.fit(X_all.iloc[tr_idx], y_all[tr_idx])
        va_prob = pipe.predict_proba(X_all.iloc[va_idx])[:, 1]
        oof_probs[va_idx] = va_prob
        oof_folds[va_idx] = fold_idx

        fold_auc = roc_auc_score(y_all[va_idx], va_prob)
        print(
            f"  Fold {fold_idx}: train={len(tr_idx):,}, val={len(va_idx):,}, "
            f"overlap_users=0, fold_AUC={fold_auc:.4f}"
        )

    pred_050 = (oof_probs >= 0.50).astype(int)
    pred_opt = (oof_probs >= opt_th).astype(int)

    oof_auc = float(roc_auc_score(y_all, oof_probs))
    oof_acc = float(accuracy_score(y_all, pred_050))
    oof_f1 = float(f1_score(y_all, pred_050))
    oof_f1_opt = float(f1_score(y_all, pred_opt))

    # Kiểm tra nghiệm thu GĐ4
    assert (oof_folds > 0).all(), "Mọi dòng phải được dự đoán đúng 1 lần"
    assert len(np.unique(offer_ids)) == len(df_clean) == 12610, "Mỗi offer_id phải xuất hiện đúng 1 lần"
    auc_diff = abs(oof_auc - ref_cv_auc)
    assert auc_diff < 0.02, f"OOF AUC ({oof_auc:.4f}) lệch quá 0.02 so với CV ({ref_cv_auc:.4f})"

    run_id = f"oof_{model_name.lower().replace(' ', '_')}_gkf5_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    oof_df = pd.DataFrame(
        {
            "offer_id": offer_ids,
            "model_run_id": run_id,
            "fold": oof_folds,
            "proba": np.round(oof_probs, 6),
            "pred_at_0_50": pred_050,
            "pred_at_opt_threshold": pred_opt,
        }
    )

    model_run_df = pd.DataFrame(
        [
            {
                "model_run_id": run_id,
                "model_name": model_name,
                "best_params": json.dumps(best_params, ensure_ascii=False),
                "cv_scheme": "GroupKFold(n_splits=5, group=profile_id)",
                "opt_threshold": opt_th,
                "oof_roc_auc": round(oof_auc, 4),
                "oof_accuracy": round(oof_acc, 4),
                "oof_f1": round(oof_f1, 4),
                "oof_f1_at_opt_threshold": round(oof_f1_opt, 4),
                "ref_dev_cv_auc": round(ref_cv_auc, 4),
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "python_version": sys.version.split()[0],
                "sklearn_version": sklearn.__version__,
                "xgboost_version": xgboost.__version__,
                "lightgbm_version": lightgbm.__version__,
                "catboost_version": catboost.__version__,
                "note": "Tham số chọn bằng CV nên OOF này hơi lạc quan hơn holdout niêm phong",
            }
        ]
    )

    oof_df.to_csv(TABLES_DIR / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    model_run_df.to_csv(TABLES_DIR / "model_run.csv", index=False, encoding="utf-8-sig")

    print(
        f"\n[KẾT QUẢ OOF] Model={model_name} | OOF ROC-AUC={oof_auc:.4f} (CV tham chiếu={ref_cv_auc:.4f}, "
        f"chênh={auc_diff:.4f} < 0.02) | OOF Acc@0.50={oof_acc:.4f} | OOF F1@0.50={oof_f1:.4f} | "
        f"OOF F1@{opt_th:.2f}={oof_f1_opt:.4f}"
    )
    print(f"[HOÀN TẤT GĐ4] Đã xuất outputs/tables/oof_predictions.csv và outputs/tables/model_run.csv")


if __name__ == "__main__":
    main()
