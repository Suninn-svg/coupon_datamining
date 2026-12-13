"""Giai đoạn 3 (Tùy chọn, mặc định TẮT): Thực nghiệm biến Top-K luật kết hợp thành đặc trưng cho mô hình (S5).

Chỉ chạy khi `config.USE_RULE_FEATURES = True`. Nếu cờ là False thì thoát sớm với thông báo rõ ràng.
Quy trình chống Data Leakage khi bật True:
- Chia theo người dùng (GroupKFold 5-fold theo profile_id) TRƯỚC.
- Trong từng fold, khai thác luật kết hợp (hệ quả Y=1) CHỈ trên tập train của fold đó.
- Biến Top-K luật thành K đặc trưng nhị phân (0/1), ghép vào tập đặc trưng S3 -> tạo kịch bản S5.
- So sánh S5 vs S3 trên cùng GroupKFold (mean ± std). Chỉ kết luận "có ích" nếu ΔAUC > std.
"""

import warnings

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

import config
from config import RANDOM_STATE, TABLES_DIR, TARGET_COL
from preprocessing import CouponFeatureTransformer, RAW_INPUT_FEATURES
from utils import label_missing_as_unknown, load_clean_coupon, print_section

warnings.filterwarnings("ignore")


def _to_rule_basket(df_part: pd.DataFrame, include_y: bool) -> pd.DataFrame:
    df = label_missing_as_unknown(df_part)
    df["travel_time"] = df["travel_time_bin"].astype(str)
    df["direction"] = df["direction_same"].map({1: "SameDir", 0: "OppDir"})
    df["has_children"] = df["has_children"].map({1: "Yes", 0: "No"})
    df["temperature"] = df["temperature"].astype(int).astype(str) + "F"
    cols = [
        "destination",
        "passenger",
        "weather",
        "temperature",
        "time",
        "coupon",
        "expiration",
        "has_children",
        "travel_time",
        "direction",
        "Bar",
        "CoffeeHouse",
        "CarryAway",
        "RestaurantLessThan20",
        "Restaurant20To50",
    ]
    if include_y:
        df["Y"] = df[TARGET_COL].map({1: "1", 0: "0"})
        cols = cols + ["Y"]
    return pd.get_dummies(df[cols], prefix_sep="=", dtype=bool)


def _extract_top_k_y1_rules(df_train: pd.DataFrame, top_k: int = 15) -> list[frozenset]:
    basket = _to_rule_basket(df_train, include_y=True)
    fi = fpgrowth(basket, min_support=0.04, use_colnames=True, max_len=3)
    rules = association_rules(fi, metric="confidence", min_threshold=0.70)
    y1 = rules[(rules["consequents"] == frozenset({"Y=1"})) & (rules["lift"] > 1.2)]
    y1 = y1.sort_values(by=["lift", "confidence", "support"], ascending=False).head(top_k)
    return list(y1["antecedents"].values)


def _apply_rules(df_part: pd.DataFrame, rule_antecedents: list[frozenset]) -> np.ndarray:
    basket = _to_rule_basket(df_part, include_y=False)
    feats = np.zeros((len(df_part), len(rule_antecedents)), dtype=float)
    for j, ant in enumerate(rule_antecedents):
        if all(item in basket.columns for item in ant):
            feats[:, j] = basket[list(ant)].all(axis=1).astype(float).values
    return feats


def main() -> None:
    print_section("GIAI ĐOẠN 3 (TÙY CHỌN): THỰC NGHIỆM ĐẶC TRƯNG TỪ LUẬT KẾT HỢP (S5 vs S3)")
    if not config.USE_RULE_FEATURES:
        print("[THOÁT SỚM] config.USE_RULE_FEATURES = False (mặc định tắt). Không chạy thực nghiệm S5.")
        return

    df_clean = load_clean_coupon()
    X_raw = df_clean[RAW_INPUT_FEATURES].copy()
    y = df_clean[TARGET_COL].astype(int).values
    groups = df_clean["profile_id"].astype(int).values

    gkf = GroupKFold(n_splits=5)
    models = {
        "XGBoost": lambda: XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.85,
            colsample_bytree=0.8, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=8, random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }

    rows = []
    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_raw, y, groups), start=1):
        prep = CouponFeatureTransformer(use_domain_features=True, select_top_k=35, scale=True, random_state=RANDOM_STATE)
        X_tr_s3 = prep.fit_transform(X_raw.iloc[tr_idx], y[tr_idx])
        X_va_s3 = prep.transform(X_raw.iloc[va_idx])

        # Khai thác luật CHỈ trên tập train của fold hiện tại
        top_rules = _extract_top_k_y1_rules(df_clean.iloc[tr_idx], top_k=15)
        R_tr = _apply_rules(df_clean.iloc[tr_idx], top_rules)
        R_va = _apply_rules(df_clean.iloc[va_idx], top_rules)

        X_tr_s5 = np.hstack([X_tr_s3, R_tr])
        X_va_s5 = np.hstack([X_va_s3, R_va])

        for m_name, make_clf in models.items():
            for sc_name, Xtr, Xva in [("S3_FeatureEng_Selection", X_tr_s3, X_va_s3), ("S5_S3_Plus_Rules", X_tr_s5, X_va_s5)]:
                clf = make_clf()
                clf.fit(Xtr, y[tr_idx])
                prob = clf.predict_proba(Xva)[:, 1]
                pred = (prob >= 0.5).astype(int)
                rows.append(
                    {
                        "Fold": fold_idx,
                        "Scenario": sc_name,
                        "Model": m_name,
                        "ROC_AUC": roc_auc_score(y[va_idx], prob),
                        "F1": f1_score(y[va_idx], pred),
                    }
                )

    res_df = pd.DataFrame(rows)
    agg = (
        res_df.groupby(["Model", "Scenario"])
        .agg(AUC_Mean=("ROC_AUC", "mean"), AUC_Std=("ROC_AUC", "std"), F1_Mean=("F1", "mean"))
        .round(4)
        .reset_index()
    )
    agg.to_csv(TABLES_DIR / "rule_features_s5_vs_s3.csv", index=False, encoding="utf-8-sig")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
