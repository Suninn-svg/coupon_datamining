"""Bước 3: Thực nghiệm đa dạng phương pháp Tiền xử lý dữ liệu (chống Data Leakage).

Xây dựng và lưu trữ 5 kịch bản tiền xử lý (4 kịch bản chính + nhánh đối chứng PCA):
- S1_Baseline_Preprocessed: Sử dụng trực tiếp 2 sheet Train & Test từ Du_Lieu_Sau_Khi_PreProcess.xlsx.
- S2_Clean_Ord_OHE_Scaler: Làm sạch dữ liệu gốc, điền thiếu theo mode tập Train, mã hóa Ordinal + One-Hot và StandardScaler (fit trên Train).
- S3_FeatureEng_Selection: Bổ sung đặc trưng tương tác nghiệp vụ + chọn lọc Top 35 đặc trưng (fit trên Train).
- S3b_FeatureEng_PCA: Bổ sung đặc trưng tương tác nghiệp vụ + giảm chiều PCA giữ 95% phương sai (fit trên Train).
- S4_Imbalance_SMOTE: Áp dụng SMOTE cân bằng lớp chỉ trên tập Train của kịch bản S3 (giữ nguyên tập Test).
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

from config import (
    MODEL_FIG_DIR,
    MODELS_DIR,
    ORDINAL_MAPPINGS,
    PROCESSED_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    TARGET_COL,
    ensure_output_dirs,
)
from preprocessing import (
    add_domain_features,
    encode_and_scale,
    impute_and_ordinal_encode,
    prepare_base_split,
)
from utils import (
    configure_plot_style,
    load_preprocessed_data,
    load_raw_data,
    print_section,
    save_dataframe_excel,
    save_fig,
)


def plot_feature_selection_and_pca(fs_df: pd.DataFrame, pca: PCA, top_k: int) -> None:
    """Biểu đồ Top đặc trưng quan trọng (S3) và phương sai tích lũy PCA (S3b)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))

    top20 = fs_df.head(20).iloc[::-1]
    axes[0].barh(top20["Feature"], top20["RF_Importance"], color="#2A9D8F")
    axes[0].set_title(f"Top 20 Đặc trưng quan trọng nhất (S3 - chọn Top {top_k} trên Train)")
    axes[0].set_xlabel("Random Forest Feature Importance")

    cum_var = np.cumsum(pca.explained_variance_ratio_) * 100
    comps = np.arange(1, len(cum_var) + 1)
    axes[1].plot(comps, cum_var, marker=".", linewidth=2, color="#264653")
    axes[1].axhline(95.0, color="crimson", linestyle="--", label="Ngưỡng 95% phương sai")
    axes[1].axvline(len(cum_var), color="#E76F51", linestyle=":", label=f"{len(cum_var)} thành phần chính")
    axes[1].set_title("Phương sai tích lũy của PCA (Kịch bản S3b)")
    axes[1].set_xlabel("Số thành phần chính (Principal Components)")
    axes[1].set_ylabel("Phương sai tích lũy (%)")
    axes[1].set_ylim(0, 102)
    axes[1].legend(loc="lower right")
    plt.tight_layout()
    save_fig(fig, MODEL_FIG_DIR / "00_feature_selection_and_pca.png")


def main() -> None:
    print_section("BƯỚC 3: XÂY DỰNG & SO SÁNH CÁC KỊCH BẢN TIỀN XỬ LÝ DỮ LIỆU")
    ensure_output_dirs()
    configure_plot_style()

    # ------------------------------------------------------------------
    # KỊCH BẢN 1: Baseline từ file Du_Lieu_Sau_Khi_PreProcess.xlsx
    # ------------------------------------------------------------------
    df_pre_tr, df_pre_te = load_preprocessed_data()
    s1_features = [c for c in df_pre_tr.columns if c != TARGET_COL]
    X1_tr = df_pre_tr[s1_features].astype(float).values
    y1_tr = df_pre_tr[TARGET_COL].astype(int).values
    X1_te = df_pre_te[s1_features].astype(float).values
    y1_te = df_pre_te[TARGET_COL].astype(int).values

    # ------------------------------------------------------------------
    # Chuẩn bị chia Train/Test duy nhất từ dữ liệu gốc cho S2, S3, S3b, S4
    # ------------------------------------------------------------------
    df_raw = load_raw_data(fix_column_typos=True)
    X_tr_base, X_te_base, y_tr_base, y_te_base = prepare_base_split(df_raw)
    tr_ord, te_ord, freq_imputer = impute_and_ordinal_encode(X_tr_base, X_te_base)

    # ------------------------------------------------------------------
    # KỊCH BẢN 2: Raw -> Clean + Ordinal + One-Hot + StandardScaler
    # ------------------------------------------------------------------
    X2_tr, X2_te, s2_features, s2_artifacts = encode_and_scale(tr_ord, te_ord)

    # ------------------------------------------------------------------
    # KỊCH BẢN 3: Feature Engineering + Feature Selection (fit trên Train)
    # ------------------------------------------------------------------
    tr_fe = add_domain_features(tr_ord)
    te_fe = add_domain_features(te_ord)
    X3_tr_all, X3_te_all, s3_all_features, s3_artifacts = encode_and_scale(tr_fe, te_fe)

    # Tính cả RF Importance và Mutual Information chỉ trên tập Train
    rf_sel = RandomForestClassifier(
        n_estimators=250, max_depth=16, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf_sel.fit(X3_tr_all, y_tr_base)
    mi_scores = mutual_info_classif(X3_tr_all, y_tr_base, random_state=RANDOM_STATE)

    fs_df = pd.DataFrame(
        {
            "Feature": s3_all_features,
            "RF_Importance": rf_sel.feature_importances_,
            "Mutual_Info": mi_scores,
        }
    ).sort_values("RF_Importance", ascending=False).reset_index(drop=True)

    top_k = 35
    selected_features = fs_df["Feature"].head(top_k).tolist()
    selected_idx = [s3_all_features.index(f) for f in selected_features]

    X3_tr = X3_tr_all[:, selected_idx]
    X3_te = X3_te_all[:, selected_idx]

    # ------------------------------------------------------------------
    # KỊCH BẢN 3b: Feature Engineering + PCA (giữ 95% phương sai, fit trên Train)
    # ------------------------------------------------------------------
    pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
    X3b_tr = pca.fit_transform(X3_tr_all)
    X3b_te = pca.transform(X3_te_all)
    s3b_features = [f"PC{i+1}" for i in range(X3b_tr.shape[1])]

    plot_feature_selection_and_pca(fs_df, pca, top_k=top_k)

    # ------------------------------------------------------------------
    # KỊCH BẢN 4: Xử lý mất cân bằng bằng SMOTE (CHỈ trên tập Train của S3)
    # ------------------------------------------------------------------
    smote = SMOTE(random_state=RANDOM_STATE)
    X4_tr, y4_tr = smote.fit_resample(X3_tr, y_tr_base.values)
    X4_te = X3_te.copy()
    y4_te = y_te_base.values.copy()

    scenarios = {
        "S1_Baseline_Preprocessed": {
            "X_train": X1_tr,
            "y_train": y1_tr,
            "X_test": X1_te,
            "y_test": y1_te,
            "features": s1_features,
            "description": "Sử dụng trực tiếp 2 sheet Train & Test từ Du_Lieu_Sau_Khi_PreProcess.xlsx (chưa scale temperature)",
        },
        "S2_Clean_Ord_OHE_Scaler": {
            "X_train": X2_tr,
            "y_train": y_tr_base.values,
            "X_test": X2_te,
            "y_test": y_te_base.values,
            "features": s2_features,
            "description": "Từ file gốc: bỏ trùng lặp & cột nhiễu, impute mode Train, Ordinal + One-Hot + StandardScaler",
        },
        "S3_FeatureEng_Selection": {
            "X_train": X3_tr,
            "y_train": y_tr_base.values,
            "X_test": X3_te,
            "y_test": y_te_base.values,
            "features": selected_features,
            "description": f"S2 + 10 đặc trưng tương tác nghiệp vụ + chọn Top {top_k} đặc trưng theo RF Importance (fit Train)",
        },
        "S3b_FeatureEng_PCA": {
            "X_train": X3b_tr,
            "y_train": y_tr_base.values,
            "X_test": X3b_te,
            "y_test": y_te_base.values,
            "features": s3b_features,
            "description": f"S2 + 10 đặc trưng tương tác nghiệp vụ + PCA giữ 95% phương sai ({len(s3b_features)} PCs, fit Train)",
        },
        "S4_Imbalance_SMOTE": {
            "X_train": X4_tr,
            "y_train": y4_tr,
            "X_test": X4_te,
            "y_test": y4_te,
            "features": selected_features,
            "description": "Kịch bản S3 + cân bằng lớp bằng SMOTE chỉ trên tập Train (Test giữ phân bố gốc)",
        },
    }

    # Tổng hợp bảng thông tin các kịch bản
    summary_rows = []
    for name, sc in scenarios.items():
        tr_pos = int((sc["y_train"] == 1).sum())
        tr_neg = int((sc["y_train"] == 0).sum())
        te_pos = int((sc["y_test"] == 1).sum())
        te_neg = int((sc["y_test"] == 0).sum())
        summary_rows.append(
            {
                "Scenario": name,
                "Num_Features": sc["X_train"].shape[1],
                "Train_Rows": len(sc["y_train"]),
                "Train_Y0": tr_neg,
                "Train_Y1": tr_pos,
                "Train_Y1_Pct": round(tr_pos / len(sc["y_train"]) * 100, 2),
                "Test_Rows": len(sc["y_test"]),
                "Test_Y0": te_neg,
                "Test_Y1": te_pos,
                "Test_Y1_Pct": round(te_pos / len(sc["y_test"]) * 100, 2),
                "Description": sc["description"],
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    print("\n[1] Tổng hợp 5 kịch bản tiền xử lý (đảm bảo chống Data Leakage):")
    print(summary_df.drop(columns=["Description"]).to_string(index=False))

    print("\n[2] Top 12 đặc trưng quan trọng nhất trong kịch bản S3 (tính trên tập Train):")
    print(fs_df.head(12).to_string(index=False))

    preprocessors = {
        "S1_Baseline_Preprocessed": {
            "type": "passthrough_preprocessed_excel",
            "features": s1_features,
        },
        "S2_Clean_Ord_OHE_Scaler": {
            "type": "raw_ord_ohe_scaler",
            "freq_imputer": freq_imputer,
            "ordinal_mappings": ORDINAL_MAPPINGS,
            "add_domain_features": False,
            **s2_artifacts,
        },
        "S3_FeatureEng_Selection": {
            "type": "raw_fe_selection",
            "freq_imputer": freq_imputer,
            "ordinal_mappings": ORDINAL_MAPPINGS,
            "add_domain_features": True,
            **s3_artifacts,
            "selected_features": selected_features,
            "selected_idx": selected_idx,
        },
        "S3b_FeatureEng_PCA": {
            "type": "raw_fe_pca",
            "freq_imputer": freq_imputer,
            "ordinal_mappings": ORDINAL_MAPPINGS,
            "add_domain_features": True,
            **s3_artifacts,
            "pca": pca,
        },
        "S4_Imbalance_SMOTE": {
            "type": "raw_fe_selection_smote_train",
            "freq_imputer": freq_imputer,
            "ordinal_mappings": ORDINAL_MAPPINGS,
            "add_domain_features": True,
            **s3_artifacts,
            "selected_features": selected_features,
            "selected_idx": selected_idx,
        },
    }

    # Lưu dữ liệu kịch bản, bộ tiền xử lý và bảng báo cáo
    joblib.dump(scenarios, PROCESSED_DIR / "scenarios.joblib", compress=3)
    joblib.dump(preprocessors, MODELS_DIR / "preprocessors.joblib", compress=3)
    summary_df.to_csv(TABLES_DIR / "preprocessing_scenarios_summary.csv", index=False, encoding="utf-8-sig")
    fs_df.to_csv(TABLES_DIR / "s3_feature_selection_scores.csv", index=False, encoding="utf-8-sig")
    save_dataframe_excel(
        {
            "Scenarios_Summary": summary_df,
            "S3_Feature_Importance": fs_df,
        },
        TABLES_DIR / "preprocessing_experiments.xlsx",
    )

    print(f"\n[HOÀN TẤT BƯỚC 3] Đã lưu bộ kịch bản vào {PROCESSED_DIR / 'scenarios.joblib'} và bộ tiền xử lý vào {MODELS_DIR / 'preprocessors.joblib'}")


if __name__ == "__main__":
    main()
