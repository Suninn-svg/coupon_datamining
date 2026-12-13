"""Module tiền xử lý dùng chung cho toàn bộ pipeline (Nhóm C1).

Cung cấp cả:
1. Các hàm tiện ích rời (cho 03_preprocessing_experiments.py, 04_model_comparison.py, A1, A2).
2. Bộ biến đổi chuẩn scikit-learn (`CouponFeatureTransformer`) có thể lồng trực tiếp vào
   `sklearn.pipeline.Pipeline` hoặc `imblearn.pipeline.Pipeline` để đảm bảo fit độc lập
   trên tập Train của từng fold (chống Data Leakage tuyệt đối).
3. Lớp `CouponPredictor` nhận đầu vào dạng thô (DataFrame hoặc dict 1 tình huống), kiểm tra
   tính hợp lệ của giá trị đầu vào và trả về xác suất chấp nhận Y=1 (phục vụ C2 / Demo).

Ghi chú kỹ thuật (B3):
- PCA thường kém hiệu quả hơn chọn lọc đặc trưng trên dữ liệu bảng này vì phần lớn các cột
  là biến nhị phân / One-Hot (0/1); phép xoay tuyến tính trực giao làm mất cấu trúc phân tách
  theo trục của mô hình cây (XGBoost, LightGBM, CatBoost, Random Forest) và mất khả năng giải thích.
- SMOTE không cải thiện F1-Score vì nhãn gốc gần cân bằng (56,8% Y=1 vs 43,2% Y=0), đồng thời
  nội suy tuyến tính của SMOTE trên các cột One-Hot đã chuẩn hóa tạo ra các giá trị liên tục
  không còn mang bản chất 0/1 của biến phân loại.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    COUPON_TO_FREQ_COL,
    DROP_COLS_RAW,
    FREQ_COLS,
    NOMINAL_COLS,
    ORDINAL_MAPPINGS,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)

# 13 cột hồ sơ cá nhân dùng để xấp xỉ group_id (cùng một người trả lời) — tính TRƯỚC khi bỏ car
GROUP_PROFILE_COLS = [
    "gender",
    "age",
    "maritalStatus",
    "has_children",
    "education",
    "occupation",
    "income",
    "car",
    "Bar",
    "CoffeeHouse",
    "CarryAway",
    "RestaurantLessThan20",
    "Restaurant20To50",
]

# Các cột đầu vào thô cần thiết khi dự đoán cho 1 tình huống mới (sau khi đã chuẩn hóa passanger -> passenger)
RAW_INPUT_FEATURES = [
    "destination",
    "passenger",
    "weather",
    "temperature",
    "time",
    "coupon",
    "expiration",
    "gender",
    "age",
    "maritalStatus",
    "has_children",
    "education",
    "occupation",
    "income",
    "Bar",
    "CoffeeHouse",
    "CarryAway",
    "RestaurantLessThan20",
    "Restaurant20To50",
    "toCoupon_GEQ15min",
    "toCoupon_GEQ25min",
    "direction_same",
]


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Sửa lỗi chính tả tên cột passanger -> passenger."""
    out = df.copy()
    if "passanger" in out.columns:
        if "passenger" in out.columns:
            out = out.drop(columns=["passanger"])
        else:
            out = out.rename(columns={"passanger": "passenger"})
    return out


def assign_group_ids(df_raw: pd.DataFrame) -> pd.Series:
    """Tạo cột group_id từ 13 cột hồ sơ cá nhân TRƯỚC khi bỏ cột car; coi NaN là một giá trị riêng."""
    key_df = df_raw[GROUP_PROFILE_COLS].copy()
    for col in GROUP_PROFILE_COLS:
        key_df[col] = key_df[col].where(key_df[col].notna(), "__MISSING__").astype(str).str.strip()
    composite = key_df.agg("||".join, axis=1)
    codes, _ = pd.factorize(composite, sort=True)
    return pd.Series(codes, index=df_raw.index, name="group_id")


def clean_raw_dataframe(df_raw: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Chuẩn hóa tên cột, loại trùng lặp (tùy chọn) và bỏ các cột nhiễu/đa cộng tuyến."""
    df = df_raw.drop_duplicates().copy() if drop_duplicates else df_raw.copy()
    df = normalize_column_names(df)
    df = df.drop(columns=[c for c in DROP_COLS_RAW if c in df.columns])
    return df.reset_index(drop=True)


def prepare_base_split(
    df_raw: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Làm sạch mức cơ bản (bỏ trùng lặp, sửa tên cột, bỏ cột nhiễu) và chia Train/Test phân tầng."""
    df = clean_raw_dataframe(df_raw, drop_duplicates=True)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def apply_ordinal_mappings(df: pd.DataFrame) -> pd.DataFrame:
    """Ép kiểu chuỗi và ánh xạ Ordinal cho các cột có bản chất thứ tự."""
    out = df.copy()
    for col, mapping in ORDINAL_MAPPINGS.items():
        if col in out.columns:
            mapped = out[col].astype(str).str.strip().map(mapping)
            if mapped.isna().any():
                bad_vals = sorted(out.loc[mapped.isna(), col].astype(str).unique().tolist())
                raise ValueError(
                    f"Giá trị không hợp lệ ở cột '{col}': {bad_vals}. "
                    f"Các giá trị hợp lệ: {list(mapping.keys())}"
                )
            out[col] = mapped.astype(float)
    return out


def impute_and_ordinal_encode(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, SimpleImputer]:
    """Điền khuyết thiếu theo mode của tập Train (chống leakage) và mã hóa thứ tự (Ordinal)."""
    tr = X_train.copy()
    te = X_test.copy()

    imputer = SimpleImputer(strategy="most_frequent")
    tr[FREQ_COLS] = imputer.fit_transform(tr[FREQ_COLS])
    te[FREQ_COLS] = imputer.transform(te[FREQ_COLS])

    tr = apply_ordinal_mappings(tr)
    te = apply_ordinal_mappings(te)
    return tr, te, imputer


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo 10 đặc trưng tương tác nghiệp vụ theo từng dòng (không phụ thuộc phân bố toàn tập)."""
    out = df.copy()

    habit_match = np.zeros(len(out), dtype=float)
    for coupon_val, freq_col in COUPON_TO_FREQ_COL.items():
        mask = out["coupon"] == coupon_val
        habit_match[mask] = out.loc[mask, freq_col].values

    out["coupon_habit_match"] = habit_match
    out["is_frequent_for_coupon"] = (habit_match >= 2).astype(float)
    out["never_for_coupon"] = (habit_match == 0).astype(float)
    out["total_visit_freq"] = out[FREQ_COLS].sum(axis=1)
    out["mean_visit_freq"] = out[FREQ_COLS].mean(axis=1)
    out["travel_time_level"] = out["toCoupon_GEQ15min"].astype(float) + out["toCoupon_GEQ25min"].astype(float)
    out["same_dir_short_dist"] = out["direction_same"].astype(float) * (1.0 - out["toCoupon_GEQ15min"].astype(float))
    out["long_exp_no_urgent"] = (
        (out["expiration"].astype(float) == 1.0) & (out["destination"] == "No Urgent Place")
    ).astype(float)
    out["with_social_group"] = out["passenger"].isin(["Friend(s)", "Partner"]).astype(float)
    out["coupon_habit_x_exp"] = out["coupon_habit_match"] * (out["expiration"].astype(float) + 1.0)
    return out


def encode_and_scale(
    tr: pd.DataFrame, te: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    """One-Hot Encoding cho cột định danh + StandardScaler (cả hai chỉ fit trên Train)."""
    num_cols = [c for c in tr.columns if c not in NOMINAL_COLS]

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    tr_cat = ohe.fit_transform(tr[NOMINAL_COLS])
    te_cat = ohe.transform(te[NOMINAL_COLS])
    cat_names = list(ohe.get_feature_names_out(NOMINAL_COLS))

    X_tr_raw = np.hstack([tr[num_cols].astype(float).values, tr_cat])
    X_te_raw = np.hstack([te[num_cols].astype(float).values, te_cat])
    feature_names = num_cols + cat_names

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_raw)
    X_te_scaled = scaler.transform(X_te_raw)

    artifacts = {
        "num_cols": num_cols,
        "nominal_cols": list(NOMINAL_COLS),
        "ohe": ohe,
        "scaler": scaler,
        "feature_names": feature_names,
    }
    return X_tr_scaled, X_te_scaled, feature_names, artifacts


class CouponFeatureTransformer(BaseEstimator, TransformerMixin):
    """Bộ tiền xử lý chuẩn scikit-learn có thể đặt trực tiếp trong Pipeline/CV.

    Tham số:
    - use_domain_features: Bật/tắt tạo 10 đặc trưng tương tác nghiệp vụ.
    - select_top_k: Nếu đặt số nguyên (vd 35), chọn Top-k đặc trưng bằng RandomForest trên tập Train của fold.
    - pca_variance: Nếu đặt tỷ lệ phương sai (vd 0.95), áp dụng PCA trên tập Train của fold.
    - scale: Bật/tắt StandardScaler.
    """

    def __init__(
        self,
        use_domain_features: bool = False,
        select_top_k: Optional[int] = None,
        pca_variance: Optional[float] = None,
        scale: bool = True,
        random_state: int = RANDOM_STATE,
    ):
        self.use_domain_features = use_domain_features
        self.select_top_k = select_top_k
        self.pca_variance = pca_variance
        self.scale = scale
        self.random_state = random_state

    def _prepare_df(self, X: pd.DataFrame) -> pd.DataFrame:
        df = normalize_column_names(pd.DataFrame(X).copy())
        df = df.drop(columns=[c for c in DROP_COLS_RAW + [TARGET_COL] if c in df.columns])
        return df

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "CouponFeatureTransformer":
        df = self._prepare_df(X)

        self.imputer_ = SimpleImputer(strategy="most_frequent")
        df[FREQ_COLS] = self.imputer_.fit_transform(df[FREQ_COLS])
        df = apply_ordinal_mappings(df)

        if self.use_domain_features:
            df = add_domain_features(df)

        self.num_cols_ = [c for c in df.columns if c not in NOMINAL_COLS]
        self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        cat_mat = self.ohe_.fit_transform(df[NOMINAL_COLS])
        self.all_feature_names_ = self.num_cols_ + list(self.ohe_.get_feature_names_out(NOMINAL_COLS))

        mat = np.hstack([df[self.num_cols_].astype(float).values, cat_mat])

        if self.scale:
            self.scaler_ = StandardScaler()
            mat = self.scaler_.fit_transform(mat)
        else:
            self.scaler_ = None

        self.selected_idx_: Optional[List[int]] = None
        self.pca_: Optional[PCA] = None

        if self.select_top_k is not None:
            if y is None:
                raise ValueError("Cần nhãn y khi sử dụng select_top_k trong CouponFeatureTransformer.")
            rf = RandomForestClassifier(
                n_estimators=200, max_depth=16, random_state=self.random_state, n_jobs=-1
            )
            rf.fit(mat, y)
            order = np.argsort(rf.feature_importances_)[::-1][: self.select_top_k]
            self.selected_idx_ = order.tolist()
            self.feature_names_out_ = [self.all_feature_names_[i] for i in self.selected_idx_]
        elif self.pca_variance is not None:
            # Ghi chú B3: PCA trên dữ liệu chủ yếu nhị phân/one-hot thường làm giảm hiệu năng mô hình cây.
            self.pca_ = PCA(n_components=self.pca_variance, random_state=self.random_state)
            self.pca_.fit(mat)
            self.feature_names_out_ = [f"PC{i+1}" for i in range(self.pca_.n_components_)]
        else:
            self.feature_names_out_ = list(self.all_feature_names_)

        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = self._prepare_df(X)
        df[FREQ_COLS] = self.imputer_.transform(df[FREQ_COLS])
        df = apply_ordinal_mappings(df)

        if self.use_domain_features:
            df = add_domain_features(df)

        cat_mat = self.ohe_.transform(df[NOMINAL_COLS])
        mat = np.hstack([df[self.num_cols_].astype(float).values, cat_mat])

        if self.scaler_ is not None:
            mat = self.scaler_.transform(mat)

        if self.selected_idx_ is not None:
            mat = mat[:, self.selected_idx_]
        elif self.pca_ is not None:
            mat = self.pca_.transform(mat)

        return mat

    def get_feature_names_out(self) -> List[str]:
        return list(self.feature_names_out_)


class CouponPredictor:
    """Lớp đóng gói hoàn chỉnh (nhận dữ liệu thô dạng dict/DataFrame -> trả về xác suất Y=1).

    Thực hiện kiểm tra schema đầu vào nghiêm ngặt: báo lỗi ValueError rõ ràng nếu thiếu cột
    hoặc xuất hiện giá trị lạ ngoài danh mục đã biết (tránh dự đoán sai âm thầm trên demo).
    """

    def __init__(
        self,
        pipeline: Any,
        schema: Dict[str, Any],
        optimal_threshold: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.pipeline = pipeline
        self.schema = schema
        self.optimal_threshold = float(optimal_threshold)
        self.metadata = metadata or {}

    def _validate_and_to_df(self, data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame]) -> pd.DataFrame:
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        elif isinstance(data, list):
            df = pd.DataFrame(data)
        elif isinstance(data, pd.DataFrame):
            df = data.copy()
        else:
            raise TypeError(f"Đầu vào phải là dict, list[dict] hoặc DataFrame, nhận được: {type(data).__name__}")

        df = normalize_column_names(df)
        required_cols = list(self.schema["features"].keys())
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Thiếu các cột bắt buộc trong đầu vào: {missing_cols}")

        df = df[required_cols].copy()

        # Kiểm tra giá trị hợp lệ theo schema (cho phép NaN ở 5 cột tần suất vốn có thể khuyết thiếu)
        for col, spec in self.schema["features"].items():
            allowed = spec.get("allowed_values")
            nullable = spec.get("nullable", False)
            series = df[col]

            if not nullable and series.isna().any():
                raise ValueError(f"Cột '{col}' không được để trống (NaN/None).")

            non_null = series.dropna()
            if allowed is not None and len(non_null) > 0:
                if spec["dtype"] == "int":
                    try:
                        vals_num = non_null.astype(float)
                    except Exception as exc:
                        raise ValueError(f"Cột '{col}' yêu cầu giá trị số hợp lệ thuộc {allowed}.") from exc
                    if not np.all(np.isclose(vals_num, np.round(vals_num))):
                        raise ValueError(f"Cột '{col}' yêu cầu số nguyên thuộc {allowed}.")
                    vals_check = vals_num.astype(int)
                    invalid = sorted(set(vals_check.tolist()) - set(allowed))
                    if invalid:
                        raise ValueError(f"Giá trị lạ ở cột '{col}': {invalid}. Hợp lệ: {allowed}")
                else:
                    vals_str = non_null.astype(str).str.strip()
                    allowed_str = {str(v) for v in allowed}
                    invalid = sorted(set(vals_str.tolist()) - allowed_str)
                    if invalid:
                        raise ValueError(f"Giá trị lạ ở cột '{col}': {invalid}. Hợp lệ: {allowed}")
                    df[col] = df[col].astype(object)
                    df.loc[non_null.index, col] = vals_str.tolist()

        return df

    def predict_proba(self, data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame]) -> np.ndarray:
        """Trả về mảng xác suất P(Y=1) (dạng 1D numpy array)."""
        df = self._validate_and_to_df(data)
        return self.pipeline.predict_proba(df)[:, 1]

    def predict_one(self, record: Dict[str, Any], threshold: Optional[float] = None) -> Dict[str, Any]:
        """Dự đoán cho 1 tình huống đơn lẻ ở dạng dict thô (mặc định ngưỡng 0.50; optimal_threshold lưu trong metadata)."""
        th = 0.5 if threshold is None else float(threshold)
        prob = float(self.predict_proba(record)[0])
        return {
            "probability_accept": round(prob, 6),
            "prediction": int(prob >= th),
            "threshold_used": th,
            "optimal_threshold_f1": self.optimal_threshold,
            "label": "Chấp nhận (Y=1)" if prob >= th else "Từ chối (Y=0)",
        }

    def predict(
        self,
        data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame],
        threshold: Optional[float] = None,
    ) -> np.ndarray:
        """Trả về nhãn dự đoán nhị phân (0/1) theo ngưỡng đã chọn (mặc định 0.50)."""
        th = 0.5 if threshold is None else float(threshold)
        probs = self.predict_proba(data)
        return (probs >= th).astype(int)
