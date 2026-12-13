"""Factory khởi tạo mô hình đã tinh chỉnh dùng chung cho 10_c2_package_final_model.py và 11_export_oof_predictions.py."""

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from config import RANDOM_STATE


def build_tuned_estimator(model_name: str, best_params: dict):
    """Khởi tạo estimator từ tên mô hình và bộ siêu tham số tối ưu."""
    if model_name == "XGBoost":
        return XGBClassifier(
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
            **best_params,
        )
    if model_name == "LightGBM":
        return LGBMClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
            **best_params,
        )
    if model_name == "CatBoost":
        return CatBoostClassifier(
            random_seed=RANDOM_STATE,
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
            **best_params,
        )
    if model_name == "Random Forest":
        return RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **best_params,
        )
    raise ValueError(f"Chưa hỗ trợ khởi tạo mô hình: {model_name}")
