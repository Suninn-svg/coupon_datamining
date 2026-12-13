"""Nhóm A3: Báo cáo đối chiếu Train vs Test và độ chênh Overfit (Gap = Train - Test).

Chạy lại đầy đủ 5 kịch bản × 10 mô hình trên tập scenarios.joblib đã lưu,
ghi nhận cả chỉ số trên Train và Test để phát hiện mức độ overfit của từng họ mô hình.

Đầu ra mới (không ghi đè model_comparison_full.csv cũ):
- outputs/tables/model_comparison_train_test_gap.csv
- outputs/figures/models/09_train_test_overfit_gap.png
"""

import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import MODEL_FIG_DIR, PROCESSED_DIR, RANDOM_STATE, TABLES_DIR, ensure_output_dirs
from utils import configure_plot_style, print_section, save_fig

warnings.filterwarnings("ignore")


def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=-1),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=18, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=250, max_depth=20, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.07, subsample=0.85, colsample_bytree=0.85,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300, max_depth=8, num_leaves=31, learning_rate=0.07, subsample=0.85, colsample_bytree=0.85,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=400, depth=6, learning_rate=0.07, random_seed=RANDOM_STATE,
            verbose=0, allow_writing_files=False, thread_count=-1,
        ),
        "MLPClassifier": MLPClassifier(
            hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-3, batch_size=128,
            learning_rate_init=1e-3, max_iter=120, early_stopping=True, n_iter_no_change=12,
            random_state=RANDOM_STATE,
        ),
    }


def _prob(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        s = model.decision_function(X)
        return (s - s.min()) / (s.max() - s.min() + 1e-12)
    return model.predict(X).astype(float)


def plot_overfit_gap(df: pd.DataFrame) -> None:
    sub = df[df["Scenario"] == "S2_Clean_Ord_OHE_Scaler"].sort_values("ROC_AUC", ascending=True)
    y_pos = np.arange(len(sub))

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))
    axes[0].barh(y_pos - 0.18, sub["Train_ROC_AUC"], height=0.35, label="Train ROC-AUC", color="#E76F51", alpha=0.85)
    axes[0].barh(y_pos + 0.18, sub["ROC_AUC"], height=0.35, label="Test ROC-AUC", color="#2A9D8F", alpha=0.92)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(sub["Model"])
    axes[0].set_xlim(0.55, 1.05)
    axes[0].set_xlabel("ROC-AUC")
    axes[0].set_title("Train vs Test ROC-AUC (Kịch bản S2)")
    axes[0].legend(loc="lower right")

    gap_sorted = sub.sort_values("Gap_ROC_AUC", ascending=True)
    colors = ["#2A9D8F" if g < 0.05 else ("#E9C46A" if g < 0.12 else "#E63946") for g in gap_sorted["Gap_ROC_AUC"]]
    bars = axes[1].barh(gap_sorted["Model"], gap_sorted["Gap_ROC_AUC"], color=colors)
    axes[1].axvline(0.05, color="gray", linestyle="--", linewidth=1, label="Ngưỡng gap nhẹ (0.05)")
    axes[1].set_xlabel("Overfit Gap (Train ROC-AUC − Test ROC-AUC)")
    axes[1].set_title("Mức độ Overfit (Gap AUC) theo Mô hình (Kịch bản S2)")
    axes[1].set_xlim(0, max(gap_sorted["Gap_ROC_AUC"].max() * 1.18, 0.15))
    axes[1].legend(loc="lower right")
    for bar, v in zip(bars, gap_sorted["Gap_ROC_AUC"]):
        axes[1].text(v + 0.004, bar.get_y() + bar.get_height() / 2, f"{v:+.4f}", va="center", fontsize=8.8)

    plt.tight_layout()
    save_fig(fig, MODEL_FIG_DIR / "09_train_test_overfit_gap.png")


def main() -> None:
    print_section("NHÓM A3: ĐÁNH GIÁ TRAIN VS TEST VÀ ĐỘ CHÊNH OVERFIT (GAP)")
    ensure_output_dirs()
    configure_plot_style()

    scenarios = joblib.load(PROCESSED_DIR / "scenarios.joblib")
    rows = []

    for sc_name, sc in scenarios.items():
        X_tr, y_tr = sc["X_train"], sc["y_train"]
        X_te, y_te = sc["X_test"], sc["y_test"]
        for m_name, model in get_models().items():
            model.fit(X_tr, y_tr)
            y_tr_pred = model.predict(X_tr)
            y_tr_prob = _prob(model, X_tr)
            y_te_pred = model.predict(X_te)
            y_te_prob = _prob(model, X_te)

            tr_acc = accuracy_score(y_tr, y_tr_pred)
            tr_auc = roc_auc_score(y_tr, y_tr_prob)
            te_acc = accuracy_score(y_te, y_te_pred)
            te_auc = roc_auc_score(y_te, y_te_prob)

            rows.append(
                {
                    "Scenario": sc_name,
                    "Model": m_name,
                    "split_protocol": "random_split_reference",
                    "Train_Accuracy": round(float(tr_acc), 4),
                    "Accuracy": round(float(te_acc), 4),
                    "Gap_Accuracy": round(float(tr_acc - te_acc), 4),
                    "Train_ROC_AUC": round(float(tr_auc), 4),
                    "ROC_AUC": round(float(te_auc), 4),
                    "Gap_ROC_AUC": round(float(tr_auc - te_auc), 4),
                    "Precision": round(float(precision_score(y_te, y_te_pred, zero_division=0)), 4),
                    "Recall": round(float(recall_score(y_te, y_te_pred, zero_division=0)), 4),
                    "F1_Score": round(float(f1_score(y_te, y_te_pred, zero_division=0)), 4),
                }
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(TABLES_DIR / "model_comparison_train_test_gap.csv", index=False, encoding="utf-8-sig")
    plot_overfit_gap(out_df)

    print("\n[Tổng hợp Gap trung bình theo từng Mô hình qua 5 kịch bản]:")
    agg = (
        out_df.groupby("Model")
        .agg(
            Train_Acc=("Train_Accuracy", "mean"),
            Test_Acc=("Accuracy", "mean"),
            Gap_Acc=("Gap_Accuracy", "mean"),
            Train_AUC=("Train_ROC_AUC", "mean"),
            Test_AUC=("ROC_AUC", "mean"),
            Gap_AUC=("Gap_ROC_AUC", "mean"),
        )
        .round(4)
        .sort_values("Gap_AUC", ascending=False)
    )
    print(agg.to_string())
    print("\n[Chi tiết Kịch bản S2_Clean_Ord_OHE_Scaler]:")
    print(
        out_df[out_df["Scenario"] == "S2_Clean_Ord_OHE_Scaler"][
            ["Model", "Train_Accuracy", "Accuracy", "Gap_Accuracy", "Train_ROC_AUC", "ROC_AUC", "Gap_ROC_AUC"]
        ].to_string(index=False)
    )
    print(f"\n[HOÀN TẤT A3] Đã lưu outputs/tables/model_comparison_train_test_gap.csv và 09_train_test_overfit_gap.png")


if __name__ == "__main__":
    main()
