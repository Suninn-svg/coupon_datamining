"""Nhóm A1: Thí nghiệm đánh giá chia theo người dùng (Group Split vs Random Split).

Mục đích:
- Bộ dữ liệu không có cột user_id thật; mỗi người trả lời nhiều tình huống khác nhau.
- Tạo cột group_id xấp xỉ hồ sơ cá nhân từ 13 cột nhân khẩu học & thói quen
  (tính TRƯỚC khi bỏ cột car; coi NaN là một giá trị hợp lệ).
- So sánh công bằng Random Split vs Group Split bằng:
  + ShuffleSplit / GroupShuffleSplit (test_size=0.2, 5 seeds: 42, 52, 62, 72, 82)
  + StratifiedKFold (5 fold) vs GroupKFold (5 fold)
  cho 5 mô hình đại diện: XGBoost, CatBoost, LightGBM, Random Forest, Logistic Regression.
- Mọi bước tiền xử lý (SimpleImputer, OneHotEncoder, StandardScaler) chỉ fit trên tập Train
  của từng lần chia/fold để đảm bảo tuyệt đối không Data Leakage.

Đầu ra mới (không ghi đè file cũ):
- outputs/tables/group_split_comparison.csv
- outputs/tables/group_split_per_seed_details.csv
- outputs/figures/models/08_group_split_vs_random_split.png
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from xgboost import XGBClassifier

from config import (
    DROP_COLS_RAW,
    MODEL_FIG_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    TARGET_COL,
    ensure_output_dirs,
)
from preprocessing import assign_group_ids, encode_and_scale, impute_and_ordinal_encode
from utils import configure_plot_style, load_raw_data, print_section, save_fig

warnings.filterwarnings("ignore")

SEEDS = [42, 52, 62, 72, 82]


def fit_transform_s2(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Tiền xử lý S2 dùng chung từ preprocessing.py (chỉ fit trên Train)."""
    tr_ord, te_ord, _ = impute_and_ordinal_encode(X_train, X_test)
    X_tr, X_te, _, _ = encode_and_scale(tr_ord, te_ord)
    return X_tr, X_te


def build_models() -> dict:
    return {
        "XGBoost": lambda: XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
        "CatBoost": lambda: CatBoostClassifier(
            iterations=400,
            depth=6,
            learning_rate=0.07,
            random_seed=RANDOM_STATE,
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
        ),
        "LightGBM": lambda: LGBMClassifier(
            n_estimators=300,
            max_depth=8,
            num_leaves=31,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=250,
            max_depth=18,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Logistic Regression": lambda: LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Always Accept (Baseline)": lambda: DummyClassifier(strategy="constant", constant=1),
    }


def eval_splits(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray, str]],
    eval_protocol: str,
    split_type: str,
) -> list[dict]:
    rows = []
    model_factories = build_models()
    for tr_idx, te_idx, fold_label in splits:
        X_tr, X_te = fit_transform_s2(X.iloc[tr_idx], X.iloc[te_idx])
        y_tr, y_te = y[tr_idx], y[te_idx]

        # Kiểm tra độ trùng lặp người dùng giữa train và test
        overlap_groups = len(set(groups[tr_idx]).intersection(set(groups[te_idx])))
        test_groups = len(set(groups[te_idx]))

        for m_name, factory in model_factories.items():
            clf = factory()
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_te)
            y_prob = clf.predict_proba(X_te)[:, 1]
            y_tr_pred = clf.predict(X_tr)
            y_tr_prob = clf.predict_proba(X_tr)[:, 1]

            rows.append(
                {
                    "Protocol": eval_protocol,
                    "Split_Type": split_type,
                    "Fold_or_Seed": fold_label,
                    "Model": m_name,
                    "Overlap_Users_Train_Test": overlap_groups,
                    "Test_Users": test_groups,
                    "Train_Accuracy": accuracy_score(y_tr, y_tr_pred),
                    "Train_ROC_AUC": roc_auc_score(y_tr, y_tr_prob),
                    "Accuracy": accuracy_score(y_te, y_pred),
                    "F1_Score": f1_score(y_te, y_pred),
                    "ROC_AUC": roc_auc_score(y_te, y_prob),
                }
            )
    return rows


def plot_group_vs_random(summary_df: pd.DataFrame) -> None:
    """Biểu đồ cột so sánh Random Split vs Group Split (Holdout 5-seed & 5-fold CV)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), sharey=True)
    model_order = [
        "XGBoost",
        "CatBoost",
        "LightGBM",
        "Random Forest",
        "Logistic Regression",
        "Always Accept (Baseline)",
    ]
    protocols = [
        ("Holdout_80_20 (5 seeds)", "Holdout 80/20 (trung bình ± std qua 5 seeds)"),
        ("CV_5_Fold", "Cross-Validation 5-Fold (trung bình ± std)"),
    ]
    colors = {"Random Split": "#457B9D", "Group Split (Khách mới)": "#E76F51"}
    x = np.arange(len(model_order))
    w = 0.35

    for ax, (proto, title) in zip(axes, protocols):
        sub = summary_df[summary_df["Protocol"] == proto]
        for offset, stype in [(-w / 2, "Random Split"), (w / 2, "Group Split (Khách mới)")]:
            s = sub[sub["Split_Type"] == stype].set_index("Model").loc[model_order]
            bars = ax.bar(
                x + offset,
                s["ROC_AUC_Mean"],
                width=w,
                yerr=s["ROC_AUC_Std"],
                capsize=4,
                label=stype,
                color=colors[stype],
                alpha=0.9,
            )
            for bar, mean_v, std_v in zip(bars, s["ROC_AUC_Mean"], s["ROC_AUC_Std"]):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    mean_v + std_v + 0.008,
                    f"{mean_v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    fontweight="bold",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(model_order, rotation=18, ha="right")
        ax.set_title(title)
        ax.set_ylabel("ROC-AUC")
        ax.set_ylim(0.55, 0.91)
        ax.legend(loc="lower right")

    fig.suptitle(
        "So sánh Random Split vs Group Split (Thước đo chính cho khách hàng mới)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    save_fig(fig, MODEL_FIG_DIR / "08_group_split_vs_random_split.png")


def main() -> None:
    print_section("NHÓM A1: THÍ NGHIỆM GROUP SPLIT VS RANDOM SPLIT (ĐÁNH GIÁ KHÁCH MỚI)")
    ensure_output_dirs()
    configure_plot_style()

    # Đọc dữ liệu gốc, bỏ dòng trùng lặp TRƯỚC rồi gán group_id TRƯỚC khi bỏ cột car
    df_raw = load_raw_data(fix_column_typos=True).drop_duplicates().reset_index(drop=True)
    groups = assign_group_ids(df_raw).values
    n_groups = len(np.unique(groups))
    rows_per_group = pd.Series(groups).value_counts()

    print(f"Tổng số dòng sau bỏ trùng lặp: {len(df_raw):,}")
    print(
        f"Số hồ sơ người dùng xấp xỉ (group_id): {n_groups:,} "
        f"(trung bình {rows_per_group.mean():.1f} dòng/người, min={rows_per_group.min()}, max={rows_per_group.max()})"
    )

    df_model = df_raw.drop(columns=[c for c in DROP_COLS_RAW if c in df_raw.columns])
    X = df_model.drop(columns=[TARGET_COL])
    y = df_model[TARGET_COL].astype(int).values

    all_rows = []

    # 1. Holdout 80/20 qua 5 seed: StratifiedShuffleSplit vs GroupShuffleSplit
    rand_holdout_splits = []
    grp_holdout_splits = []
    for seed in SEEDS:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
        tr_r, te_r = next(sss.split(X, y))
        rand_holdout_splits.append((tr_r, te_r, f"seed_{seed}"))

        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
        tr_g, te_g = next(gss.split(X, y, groups))
        grp_holdout_splits.append((tr_g, te_g, f"seed_{seed}"))

    print("\n[1/4] Chạy Random Split Holdout (5 seeds)...")
    all_rows.extend(eval_splits(X, y, groups, rand_holdout_splits, "Holdout_80_20 (5 seeds)", "Random Split"))

    print("[2/4] Chạy Group Split Holdout (5 seeds)...")
    all_rows.extend(eval_splits(X, y, groups, grp_holdout_splits, "Holdout_80_20 (5 seeds)", "Group Split (Khách mới)"))

    # 2. Cross-Validation 5-fold: StratifiedKFold vs GroupKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rand_cv_splits = [(tr, te, f"fold_{i+1}") for i, (tr, te) in enumerate(skf.split(X, y))]

    gkf = GroupKFold(n_splits=5)
    grp_cv_splits = [(tr, te, f"fold_{i+1}") for i, (tr, te) in enumerate(gkf.split(X, y, groups))]

    print("[3/4] Chạy StratifiedKFold (5-fold)...")
    all_rows.extend(eval_splits(X, y, groups, rand_cv_splits, "CV_5_Fold", "Random Split"))

    print("[4/4] Chạy GroupKFold (5-fold)...")
    all_rows.extend(eval_splits(X, y, groups, grp_cv_splits, "CV_5_Fold", "Group Split (Khách mới)"))

    details_df = pd.DataFrame(all_rows)
    details_df["Gap_AUC"] = details_df["Train_ROC_AUC"] - details_df["ROC_AUC"]

    summary_df = (
        details_df.groupby(["Protocol", "Split_Type", "Model"], sort=False)
        .agg(
            Overlap_Users_Mean=("Overlap_Users_Train_Test", "mean"),
            Accuracy_Mean=("Accuracy", "mean"),
            Accuracy_Std=("Accuracy", "std"),
            F1_Mean=("F1_Score", "mean"),
            F1_Std=("F1_Score", "std"),
            ROC_AUC_Mean=("ROC_AUC", "mean"),
            ROC_AUC_Std=("ROC_AUC", "std"),
            Train_AUC_Mean=("Train_ROC_AUC", "mean"),
            Gap_AUC_Mean=("Gap_AUC", "mean"),
        )
        .round(4)
        .reset_index()
    )

    # Thêm cột định dạng mean ± std để dễ đưa thẳng vào báo cáo
    summary_df["Accuracy (mean±std)"] = summary_df.apply(
        lambda r: f"{r['Accuracy_Mean']:.4f} ± {r['Accuracy_Std']:.4f}", axis=1
    )
    summary_df["F1 (mean±std)"] = summary_df.apply(
        lambda r: f"{r['F1_Mean']:.4f} ± {r['F1_Std']:.4f}", axis=1
    )
    summary_df["ROC_AUC (mean±std)"] = summary_df.apply(
        lambda r: f"{r['ROC_AUC_Mean']:.4f} ± {r['ROC_AUC_Std']:.4f}", axis=1
    )
    summary_df["Primary_Metric_Note"] = summary_df["Split_Type"].apply(
        lambda s: "Thước đo chính cho khách hàng mới" if "Group" in s else "Tham chiếu (cùng người xuất hiện ở cả train & test)"
    )

    print("\n=== BẢNG SO SÁNH RANDOM SPLIT VS GROUP SPLIT ===")
    view_cols = [
        "Protocol",
        "Split_Type",
        "Model",
        "Overlap_Users_Mean",
        "Accuracy (mean±std)",
        "F1 (mean±std)",
        "ROC_AUC (mean±std)",
        "Gap_AUC_Mean",
    ]
    print(summary_df[view_cols].to_string(index=False))

    details_df.round(4).to_csv(TABLES_DIR / "group_split_per_seed_details.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(TABLES_DIR / "group_split_comparison.csv", index=False, encoding="utf-8-sig")
    plot_group_vs_random(summary_df)

    print(f"\n[HOÀN TẤT A1] Đã lưu outputs/tables/group_split_comparison.csv và 08_group_split_vs_random_split.png")


if __name__ == "__main__":
    main()
