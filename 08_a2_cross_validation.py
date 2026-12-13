"""Nhóm A2: Đánh giá Cross-Validation 5-Fold (StratifiedKFold & GroupKFold) toàn bộ Pipeline.

Quy trình chuẩn chống Data Leakage và chống chọn mô hình theo tập Test:
1. Tách trước tập Holdout Test (20% người dùng hoàn toàn mới bằng GroupShuffleSplit, seed=42).
   Tập Holdout Test này được niêm phong, KHÔNG dùng trong chọn kịch bản hay chọn mô hình.
2. Trên tập Development (80%), chạy Cross-Validation 5-fold:
   - GroupKFold (5-fold, theo group_id): thước đo chính để chọn mô hình cho khách mới.
   - StratifiedKFold (5-fold): thước đo tham chiếu (chia ngẫu nhiên).
   Cho 4 kịch bản từ dữ liệu gốc (S2, S3, S3b_PCA, S4_SMOTE) × 10 mô hình phân lớp.
   Toàn bộ bước tiền xử lý (Imputer, Ordinal, Domain Features, OHE, Scaler, Feature Selection,
   PCA, SMOTE) được fit lại hoàn toàn bên trong tập Train của từng fold.
3. So sánh kịch bản theo quy tắc sai số chuẩn: chỉ kết luận "Tốt hơn" khi |Δmean| > std,
   ngược lại ghi rõ "Tương đương".
4. Chọn duy nhất (Kịch bản, Mô hình) tốt nhất dựa trên GroupKFold CV ROC-AUC trên Development,
   sau đó refit trên toàn bộ Development và đánh giá ĐÚNG MỘT LẦN trên Holdout Test cuối cùng.

Đầu ra mới:
- outputs/tables/cv_5fold_results.csv
- outputs/tables/cv_scenario_comparison.csv
- outputs/tables/cv_final_holdout_report.csv
- outputs/figures/models/10_cv_5fold_comparison.png
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import DROP_COLS_RAW, MODEL_FIG_DIR, RANDOM_STATE, TABLES_DIR, TARGET_COL, ensure_output_dirs
from preprocessing import CouponFeatureTransformer, assign_group_ids, normalize_column_names
from utils import configure_plot_style, print_section, load_raw_data, save_fig

warnings.filterwarnings("ignore")

SCENARIO_SPECS = {
    "S2_Clean_Ord_OHE_Scaler": {"use_domain_features": False, "select_top_k": None, "pca_variance": None, "use_smote": False},
    "S3_FeatureEng_Selection": {"use_domain_features": True, "select_top_k": 35, "pca_variance": None, "use_smote": False},
    "S3b_FeatureEng_PCA": {"use_domain_features": True, "select_top_k": None, "pca_variance": 0.95, "use_smote": False},
    "S4_Imbalance_SMOTE": {"use_domain_features": True, "select_top_k": 35, "pca_variance": None, "use_smote": True},
}


def build_model_factories() -> dict:
    return {
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "KNN": lambda: KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=-1),
        "Naive Bayes": lambda: GaussianNB(),
        "Decision Tree": lambda: DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=RANDOM_STATE),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=150, max_depth=16, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Extra Trees": lambda: ExtraTreesClassifier(
            n_estimators=150, max_depth=18, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.07, subsample=0.85, colsample_bytree=0.85,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
        ),
        "LightGBM": lambda: LGBMClassifier(
            n_estimators=200, max_depth=6, num_leaves=31, learning_rate=0.07, subsample=0.85, colsample_bytree=0.85,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        ),
        "CatBoost": lambda: CatBoostClassifier(
            iterations=220, depth=6, learning_rate=0.07, random_seed=RANDOM_STATE,
            verbose=0, allow_writing_files=False, thread_count=-1,
        ),
        "MLPClassifier": lambda: MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3, batch_size=256,
            learning_rate_init=2e-3, max_iter=60, early_stopping=True, n_iter_no_change=8,
            random_state=RANDOM_STATE,
        ),
    }


def _prob(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.predict(X).astype(float)


def run_cv_scheme(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    cv_name: str,
) -> list[dict]:
    """Chạy 5-fold CV cho toàn bộ 4 kịch bản × 10 mô hình (fit tiền xử lý bên trong từng fold)."""
    factories = build_model_factories()
    fold_records = []

    for sc_name, spec in SCENARIO_SPECS.items():
        print(f"  [{cv_name}] Đang chạy kịch bản {sc_name}...", flush=True)
        for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
            X_tr_raw, y_tr = X_dev.iloc[tr_idx], y_dev[tr_idx]
            X_va_raw, y_va = X_dev.iloc[va_idx], y_dev[va_idx]

            # Fit tiền xử lý ĐỘC LẬP trên Train của fold hiện tại
            prep = CouponFeatureTransformer(
                use_domain_features=spec["use_domain_features"],
                select_top_k=spec["select_top_k"],
                pca_variance=spec["pca_variance"],
                scale=True,
                random_state=RANDOM_STATE,
            )
            X_tr = prep.fit_transform(X_tr_raw, y_tr)
            X_va = prep.transform(X_va_raw)

            # SMOTE chỉ áp dụng trên tập Train của fold (tuyệt đối không chạm Validation)
            if spec["use_smote"]:
                sm = SMOTE(random_state=RANDOM_STATE)
                X_tr_fit, y_tr_fit = sm.fit_resample(X_tr, y_tr)
            else:
                X_tr_fit, y_tr_fit = X_tr, y_tr

            for m_name, make_clf in factories.items():
                clf = make_clf()
                clf.fit(X_tr_fit, y_tr_fit)

                y_va_pred = clf.predict(X_va)
                y_va_prob = _prob(clf, X_va)
                y_tr_pred = clf.predict(X_tr)
                y_tr_prob = _prob(clf, X_tr)

                fold_records.append(
                    {
                        "CV_Scheme": cv_name,
                        "Scenario": sc_name,
                        "Model": m_name,
                        "Fold": fold_idx,
                        "Train_Accuracy": accuracy_score(y_tr, y_tr_pred),
                        "Train_ROC_AUC": roc_auc_score(y_tr, y_tr_prob),
                        "Val_Accuracy": accuracy_score(y_va, y_va_pred),
                        "Val_F1": f1_score(y_va, y_va_pred),
                        "Val_ROC_AUC": roc_auc_score(y_va, y_va_prob),
                    }
                )
    return fold_records


def compare_scenarios_with_std(summary_df: pd.DataFrame) -> pd.DataFrame:
    """So sánh các kịch bản theo quy tắc: chỉ ghi 'Tốt hơn' khi |Δmean| > std, ngược lại 'Tương đương'."""
    rows = []
    for cv_name in summary_df["CV_Scheme"].unique():
        sub = summary_df[summary_df["CV_Scheme"] == cv_name]
        # Lấy mô hình tốt nhất của từng kịch bản và trung bình kịch bản
        best_per_sc = (
            sub.sort_values("Val_ROC_AUC_Mean", ascending=False)
            .groupby("Scenario", as_index=False)
            .first()
            .sort_values("Val_ROC_AUC_Mean", ascending=False)
            .reset_index(drop=True)
        )
        top_sc = best_per_sc.iloc[0]
        for _, r in best_per_sc.iterrows():
            diff = top_sc["Val_ROC_AUC_Mean"] - r["Val_ROC_AUC_Mean"]
            ref_std = max(top_sc["Val_ROC_AUC_Std"], r["Val_ROC_AUC_Std"])
            if r["Scenario"] == top_sc["Scenario"]:
                verdict = "Cao nhất (Mốc đối chiếu)"
            elif diff > ref_std:
                verdict = f"Thấp hơn rõ rệt (Δ={diff:.4f} > std={ref_std:.4f})"
            else:
                verdict = f"Tương đương (Δ={diff:.4f} ≤ std={ref_std:.4f})"

            sc_mean_auc = sub[sub["Scenario"] == r["Scenario"]]["Val_ROC_AUC_Mean"].mean()
            rows.append(
                {
                    "CV_Scheme": cv_name,
                    "Scenario": r["Scenario"],
                    "Best_Model_In_Scenario": r["Model"],
                    "Best_AUC_Mean": round(float(r["Val_ROC_AUC_Mean"]), 4),
                    "Best_AUC_Std": round(float(r["Val_ROC_AUC_Std"]), 4),
                    "Best_F1_Mean": round(float(r["Val_F1_Mean"]), 4),
                    "Best_F1_Std": round(float(r["Val_F1_Std"]), 4),
                    "Scenario_Mean_AUC_All10": round(float(sc_mean_auc), 4),
                    "Comparison_vs_Top": verdict,
                }
            )
    return pd.DataFrame(rows)


def plot_cv_comparison(summary_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), sharey=True)
    for ax, cv_name, title in [
        (axes[0], "GroupKFold_5", "GroupKFold 5-Fold (Khách mới — Thước đo chọn mô hình)"),
        (axes[1], "StratifiedKFold_5", "StratifiedKFold 5-Fold (Chia ngẫu nhiên — Tham chiếu)"),
    ]:
        sub = summary_df[summary_df["CV_Scheme"] == cv_name]
        piv = sub.pivot(index="Model", columns="Scenario", values="Val_ROC_AUC_Mean")
        order = piv.mean(axis=1).sort_values(ascending=False).index.tolist()
        piv = piv.loc[order, list(SCENARIO_SPECS.keys())]
        sns.heatmap(piv, annot=True, fmt=".4f", cmap="YlGnBu", linewidths=0.5, ax=ax, cbar_kws={"label": "Mean ROC-AUC"})
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("Kịch bản tiền xử lý")
        ax.set_ylabel("Mô hình phân lớp")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    plt.tight_layout()
    save_fig(fig, MODEL_FIG_DIR / "10_cv_5fold_comparison.png")


def main() -> None:
    print_section("NHÓM A2: CROSS-VALIDATION 5-FOLD (GROUPKFOLD & STRATIFIEDKFOLD)")
    ensure_output_dirs()
    configure_plot_style()

    df_raw = load_raw_data(fix_column_typos=True).drop_duplicates().reset_index(drop=True)
    groups_all = assign_group_ids(df_raw).values
    df_clean = normalize_column_names(df_raw).drop(columns=[c for c in DROP_COLS_RAW if c in df_raw.columns])
    X_all = df_clean.drop(columns=[TARGET_COL])
    y_all = df_clean[TARGET_COL].astype(int).values

    # Niêm phong Holdout Test 20% theo nhóm người dùng (không dùng để chọn mô hình)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    dev_idx, holdout_idx = next(gss.split(X_all, y_all, groups_all))

    X_dev, y_dev, g_dev = X_all.iloc[dev_idx].reset_index(drop=True), y_all[dev_idx], groups_all[dev_idx]
    X_hold, y_hold, g_hold = X_all.iloc[holdout_idx].reset_index(drop=True), y_all[holdout_idx], groups_all[holdout_idx]

    print(
        f"Development (CV): {len(X_dev):,} dòng ({len(np.unique(g_dev))} người) | "
        f"Holdout Test niêm phong: {len(X_hold):,} dòng ({len(np.unique(g_hold))} người mới, 0 người trùng)"
    )

    gkf = GroupKFold(n_splits=5)
    grp_splits = list(gkf.split(X_dev, y_dev, g_dev))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    str_splits = list(skf.split(X_dev, y_dev))

    all_fold_rows = []
    all_fold_rows.extend(run_cv_scheme(X_dev, y_dev, grp_splits, "GroupKFold_5"))
    all_fold_rows.extend(run_cv_scheme(X_dev, y_dev, str_splits, "StratifiedKFold_5"))

    folds_df = pd.DataFrame(all_fold_rows)
    folds_df["Gap_ROC_AUC"] = folds_df["Train_ROC_AUC"] - folds_df["Val_ROC_AUC"]

    summary_df = (
        folds_df.groupby(["CV_Scheme", "Scenario", "Model"], sort=False)
        .agg(
            Train_AUC_Mean=("Train_ROC_AUC", "mean"),
            Val_Accuracy_Mean=("Val_Accuracy", "mean"),
            Val_Accuracy_Std=("Val_Accuracy", "std"),
            Val_F1_Mean=("Val_F1", "mean"),
            Val_F1_Std=("Val_F1", "std"),
            Val_ROC_AUC_Mean=("Val_ROC_AUC", "mean"),
            Val_ROC_AUC_Std=("Val_ROC_AUC", "std"),
            Gap_ROC_AUC_Mean=("Gap_ROC_AUC", "mean"),
        )
        .round(4)
        .reset_index()
    )
    summary_df["Val_ROC_AUC (mean±std)"] = summary_df.apply(
        lambda r: f"{r['Val_ROC_AUC_Mean']:.4f} ± {r['Val_ROC_AUC_Std']:.4f}", axis=1
    )
    summary_df["Val_F1 (mean±std)"] = summary_df.apply(
        lambda r: f"{r['Val_F1_Mean']:.4f} ± {r['Val_F1_Std']:.4f}", axis=1
    )

    sc_comp_df = compare_scenarios_with_std(summary_df)

    # CHỌN MÔ HÌNH TỐT NHẤT DỰA TRÊN GROUPKFOLD CV (KHÔNG NHÌN TẬP TEST)
    grp_sub = summary_df[summary_df["CV_Scheme"] == "GroupKFold_5"].sort_values(
        by=["Val_ROC_AUC_Mean", "Val_F1_Mean"], ascending=False
    )
    winner = grp_sub.iloc[0]
    win_sc = winner["Scenario"]
    win_model_name = winner["Model"]

    print("\n=== SO SÁNH KỊCH BẢN THEO QUY TẮC STD (|Δmean| > std) ===")
    print(sc_comp_df.to_string(index=False))

    print("\n=== TOP 8 TỔ HỢP TRÊN GROUPKFOLD 5-FOLD (CHỌN MÔ HÌNH TỪ CV) ===")
    print(
        grp_sub.head(8)[
            ["Scenario", "Model", "Val_ROC_AUC (mean±std)", "Val_F1 (mean±std)", "Gap_ROC_AUC_Mean"]
        ].to_string(index=False)
    )

    # Đánh giá DUY NHẤT MỘT LẦN trên Holdout Test bằng mô hình được chọn từ CV
    spec = SCENARIO_SPECS[win_sc]
    prep_final = CouponFeatureTransformer(
        use_domain_features=spec["use_domain_features"],
        select_top_k=spec["select_top_k"],
        pca_variance=spec["pca_variance"],
        scale=True,
        random_state=RANDOM_STATE,
    )
    X_dev_mat = prep_final.fit_transform(X_dev, y_dev)
    X_hold_mat = prep_final.transform(X_hold)
    if spec["use_smote"]:
        X_dev_fit, y_dev_fit = SMOTE(random_state=RANDOM_STATE).fit_resample(X_dev_mat, y_dev)
    else:
        X_dev_fit, y_dev_fit = X_dev_mat, y_dev

    clf_final = build_model_factories()[win_model_name]()
    clf_final.fit(X_dev_fit, y_dev_fit)
    hold_pred = clf_final.predict(X_hold_mat)
    hold_prob = _prob(clf_final, X_hold_mat)
    dev_prob = _prob(clf_final, X_dev_mat)

    # Dòng baseline "luôn dự đoán chấp nhận (Y=1)" trên cùng Holdout Test (GĐ7.1)
    always_pred = np.ones_like(y_hold)
    always_prob = np.full(len(y_hold), 0.5, dtype=float)
    holdout_report = pd.DataFrame(
        [
            {
                "Selected_By": "GroupKFold_5 CV on Development (80%)",
                "Winning_Scenario": win_sc,
                "Winning_Model": win_model_name,
                "CV_ROC_AUC_Mean": winner["Val_ROC_AUC_Mean"],
                "CV_ROC_AUC_Std": winner["Val_ROC_AUC_Std"],
                "Dev_Train_ROC_AUC": round(float(roc_auc_score(y_dev, dev_prob)), 4),
                "Final_Holdout_Accuracy": round(float(accuracy_score(y_hold, hold_pred)), 4),
                "Final_Holdout_Precision": round(float(precision_score(y_hold, hold_pred)), 4),
                "Final_Holdout_Recall": round(float(recall_score(y_hold, hold_pred)), 4),
                "Final_Holdout_F1": round(float(f1_score(y_hold, hold_pred)), 4),
                "Final_Holdout_ROC_AUC": round(float(roc_auc_score(y_hold, hold_prob)), 4),
                "Final_Gap_AUC": round(float(roc_auc_score(y_dev, dev_prob) - roc_auc_score(y_hold, hold_prob)), 4),
            },
            {
                "Selected_By": "Dummy Baseline (Always Predict Y=1)",
                "Winning_Scenario": "Baseline_Always_Accept",
                "Winning_Model": "Always Accept (Baseline)",
                "CV_ROC_AUC_Mean": 0.5,
                "CV_ROC_AUC_Std": 0.0,
                "Dev_Train_ROC_AUC": 0.5,
                "Final_Holdout_Accuracy": round(float(accuracy_score(y_hold, always_pred)), 4),
                "Final_Holdout_Precision": round(float(precision_score(y_hold, always_pred)), 4),
                "Final_Holdout_Recall": round(float(recall_score(y_hold, always_pred)), 4),
                "Final_Holdout_F1": round(float(f1_score(y_hold, always_pred)), 4),
                "Final_Holdout_ROC_AUC": round(float(roc_auc_score(y_hold, always_prob)), 4),
                "Final_Gap_AUC": 0.0,
            },
        ]
    )

    print("\n=== BÁO CÁO ĐÁNH GIÁ MỘT LẦN TRÊN HOLDOUT TEST (KHÁCH HÀNG MỚI) ===")
    print(holdout_report.to_string(index=False))

    summary_df.to_csv(TABLES_DIR / "cv_5fold_results.csv", index=False, encoding="utf-8-sig")
    sc_comp_df.to_csv(TABLES_DIR / "cv_scenario_comparison.csv", index=False, encoding="utf-8-sig")
    holdout_report.to_csv(TABLES_DIR / "cv_final_holdout_report.csv", index=False, encoding="utf-8-sig")
    plot_cv_comparison(summary_df)

    print(f"\n[HOÀN TẤT A2] Đã lưu cv_5fold_results.csv, cv_scenario_comparison.csv, cv_final_holdout_report.csv và 10_cv_5fold_comparison.png")


if __name__ == "__main__":
    main()
