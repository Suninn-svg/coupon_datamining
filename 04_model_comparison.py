"""Bước 4: Huấn luyện và So sánh 10 Mô hình Phân lớp trên các Kịch bản Tiền xử lý.

Thử nghiệm chéo 5 kịch bản tiền xử lý × 10 mô hình thuộc 3 họ:
- Tuyến tính, Khoảng cách & Xác suất: Logistic Regression, KNN, Naive Bayes.
- Cây quyết định & Bagging: Decision Tree, Random Forest, Extra Trees.
- Gradient Boosting & Neural Net: XGBoost, LightGBM, CatBoost, MLPClassifier.

Đồng thời chạy đối chứng xử lý mất cân bằng: Default vs SMOTE (S4) vs Class Weight.
Xuất toàn bộ bảng CSV/Excel và các biểu đồ trực quan vào outputs/.
"""

from datetime import datetime
import json
import re
import sys
import time
import warnings

import catboost
import joblib
import lightgbm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import xgboost
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import (
    MODEL_FIG_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    TABLES_DIR,
    ensure_output_dirs,
)
from preprocessing import RAW_INPUT_FEATURES
from utils import (
    configure_plot_style,
    print_section,
    save_dataframe_excel,
    save_fig,
)

warnings.filterwarnings("ignore")


def get_models(use_class_weight: bool = False, scale_pos_weight: float = 1.0) -> dict:
    """Khởi tạo 10 mô hình phân lớp với siêu tham số hợp lý, tái lập được."""
    cw = "balanced" if use_class_weight else None
    spw = scale_pos_weight if use_class_weight else 1.0

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight=cw, random_state=RANDOM_STATE
        ),
        "KNN": KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=-1),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=5, class_weight=cw, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=18,
            min_samples_leaf=2,
            class_weight=cw,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=250,
            max_depth=20,
            min_samples_leaf=2,
            class_weight=cw,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            max_depth=8,
            num_leaves=31,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight=cw,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=400,
            depth=6,
            learning_rate=0.07,
            auto_class_weights="Balanced" if use_class_weight else None,
            random_seed=RANDOM_STATE,
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
        ),
        "MLPClassifier": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=1e-3,
            batch_size=128,
            learning_rate_init=1e-3,
            max_iter=120,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=RANDOM_STATE,
        ),
    }


MODEL_FAMILY = {
    "Logistic Regression": "Linear / Distance / Prob",
    "KNN": "Linear / Distance / Prob",
    "Naive Bayes": "Linear / Distance / Prob",
    "Decision Tree": "Tree & Bagging",
    "Random Forest": "Tree & Bagging",
    "Extra Trees": "Tree & Bagging",
    "XGBoost": "Boosting & Neural Net",
    "LightGBM": "Boosting & Neural Net",
    "CatBoost": "Boosting & Neural Net",
    "MLPClassifier": "Boosting & Neural Net",
}


def evaluate_model(model, X_train, y_train, X_test, y_test) -> dict:
    """Huấn luyện và đánh giá 1 mô hình, trả về đầy đủ độ đo và xác suất dự đoán."""
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        y_prob = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
    else:
        y_prob = y_pred.astype(float)

    return {
        "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
        "Train_Time_s": round(float(train_time), 3),
        "y_pred": y_pred,
        "y_prob": y_prob,
        "fitted_model": model,
    }


def plot_scenario_model_heatmaps(results_df: pd.DataFrame) -> None:
    """Vẽ Heatmap Kịch bản × Mô hình cho ROC-AUC và F1-Score."""
    scenario_order = list(results_df["Scenario"].unique())
    model_order = (
        results_df.groupby("Model")["ROC_AUC"].mean().sort_values(ascending=False).index.tolist()
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
    for ax, metric, title, cmap in [
        (axes[0], "ROC_AUC", "So sánh ROC-AUC (Kịch bản × Mô hình)", "YlGnBu"),
        (axes[1], "F1_Score", "So sánh F1-Score (Kịch bản × Mô hình)", "YlOrRd"),
    ]:
        piv = results_df.pivot(index="Model", columns="Scenario", values=metric)
        piv = piv.loc[model_order, scenario_order]
        sns.heatmap(
            piv,
            annot=True,
            fmt=".4f",
            cmap=cmap,
            linewidths=0.6,
            ax=ax,
            cbar_kws={"label": metric},
        )
        ax.set_title(title)
        ax.set_xlabel("Kịch bản tiền xử lý")
        ax.set_ylabel("Mô hình phân lớp")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=22, ha="right")
    plt.tight_layout()
    save_fig(fig, MODEL_FIG_DIR / "01_heatmap_scenario_x_model.png")


def plot_grouped_scenario_comparison(results_df: pd.DataFrame) -> None:
    """Biểu đồ cột nhóm so sánh ROC-AUC của 10 mô hình qua các kịch bản tiền xử lý."""
    model_order = (
        results_df.groupby("Model")["ROC_AUC"].mean().sort_values(ascending=False).index.tolist()
    )
    fig, ax = plt.subplots(figsize=(14.5, 5.8))
    sns.barplot(
        data=results_df,
        x="Model",
        y="ROC_AUC",
        hue="Scenario",
        order=model_order,
        palette="Set2",
        ax=ax,
    )
    ax.set_ylim(0.55, 0.90)
    ax.set_title("Hiệu năng ROC-AUC của 10 mô hình theo từng kịch bản tiền xử lý")
    ax.set_xlabel("Mô hình")
    ax.set_ylabel("ROC-AUC trên tập Test")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=22, ha="right")
    ax.legend(title="Kịch bản tiền xử lý", bbox_to_anchor=(1.01, 1), loc="upper left")
    save_fig(fig, MODEL_FIG_DIR / "02_model_roc_auc_by_scenario.png")


def plot_best_scenario_roc_curves(
    best_scenario: str, predictions_store: dict, y_test: np.ndarray, results_df: pd.DataFrame
) -> None:
    """Vẽ đường cong ROC so sánh Top 7 mô hình tốt nhất trên kịch bản có ROC-AUC cao nhất."""
    sub = (
        results_df[results_df["Scenario"] == best_scenario]
        .sort_values("ROC_AUC", ascending=False)
        .head(7)
    )
    fig, ax = plt.subplots(figsize=(8.8, 6.8))
    colors = sns.color_palette("tab10", len(sub))
    for color, (_, row) in zip(colors, sub.iterrows()):
        m_name = row["Model"]
        y_prob = predictions_store[(best_scenario, m_name)]["y_prob"]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax.plot(
            fpr,
            tpr,
            linewidth=2.2,
            color=color,
            label=f"{m_name} (AUC = {row['ROC_AUC']:.4f}, F1 = {row['F1_Score']:.4f})",
        )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Random Classifier (AUC = 0.5000)")
    ax.set_title(f"Đường cong ROC các mô hình tốt nhất trên kịch bản {best_scenario}")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.legend(loc="lower right", fontsize=9)
    save_fig(fig, MODEL_FIG_DIR / "03_roc_curves_best_scenario.png")


def plot_best_model_diagnostics(
    best_row: pd.Series,
    best_artifacts: dict,
    y_test: np.ndarray,
    feature_names: list[str],
) -> None:
    """Vẽ Confusion Matrix và Precision-Recall Curve (cùng Feature Importance nếu có) của mô hình tốt nhất."""
    y_pred = best_artifacts["y_pred"]
    y_prob = best_artifacts["y_prob"]
    model = best_artifacts["fitted_model"]
    title_prefix = f"{best_row['Model']} ({best_row['Scenario']})"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Từ chối (Y=0)", "Chấp nhận (Y=1)"])
    disp.plot(ax=axes[0], cmap="Blues", colorbar=False, values_format="d")
    axes[0].grid(False)
    axes[0].set_title(
        f"Confusion Matrix — {title_prefix}\n"
        f"Acc={best_row['Accuracy']:.4f} | F1={best_row['F1_Score']:.4f} | AUC={best_row['ROC_AUC']:.4f}"
    )

    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    axes[1].plot(rec, prec, color="#2A9D8F", linewidth=2.3)
    axes[1].axhline(y_test.mean(), color="crimson", linestyle="--", label=f"Baseline Positive Rate ({y_test.mean():.3f})")
    axes[1].set_title(f"Precision-Recall Curve — {title_prefix}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    plt.tight_layout()
    save_fig(fig, MODEL_FIG_DIR / "04_best_model_confusion_pr.png")

    # Feature importance của mô hình tốt nhất (nếu hỗ trợ)
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "get_feature_importance"):
        importances = np.asarray(model.get_feature_importance(), dtype=float)

    if importances is not None and len(importances) == len(feature_names):
        imp_df = (
            pd.DataFrame({"Feature": feature_names, "Importance": importances})
            .sort_values("Importance", ascending=False)
            .head(20)
        )
        imp_df.to_csv(TABLES_DIR / "best_model_feature_importance.csv", index=False, encoding="utf-8-sig")

        fig, ax = plt.subplots(figsize=(9.5, 6.2))
        plot_df = imp_df.iloc[::-1]
        ax.barh(plot_df["Feature"], plot_df["Importance"], color="#264653")
        ax.set_title(f"Top 20 Đặc trưng ảnh hưởng nhất — {title_prefix}")
        ax.set_xlabel("Độ quan trọng (Feature Importance)")
        save_fig(fig, MODEL_FIG_DIR / "05_best_model_feature_importance.png")


def plot_imbalance_and_time(imb_df: pd.DataFrame, results_df: pd.DataFrame) -> None:
    """Biểu đồ đối chiếu Default vs SMOTE vs Class Weight và đánh đổi Thời gian huấn luyện vs ROC-AUC."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    # Subplot 1: So sánh F1-Score giữa S3 (Default), S4 (SMOTE) và S3 + Class Weight
    sns.barplot(
        data=imb_df,
        x="Model",
        y="F1_Score",
        hue="Strategy",
        palette=["#457B9D", "#E76F51", "#2A9D8F"],
        ax=axes[0],
    )
    axes[0].set_ylim(0.60, 0.86)
    axes[0].set_title("So sánh xử lý mất cân bằng lớp trên S3 (F1-Score)")
    axes[0].set_xlabel("Mô hình")
    axes[0].set_ylabel("F1-Score (Test)")
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=22, ha="right")
    axes[0].legend(title="Chiến lược")

    # Subplot 2: Scatter Training Time vs ROC-AUC trung bình qua các kịch bản
    agg = (
        results_df.groupby(["Model", "Family"])
        .agg(Mean_AUC=("ROC_AUC", "mean"), Mean_Time=("Train_Time_s", "mean"))
        .reset_index()
    )
    sns.scatterplot(
        data=agg,
        x="Mean_Time",
        y="Mean_AUC",
        hue="Family",
        s=130,
        palette="Dark2",
        ax=axes[1],
    )
    for _, r in agg.iterrows():
        axes[1].text(r["Mean_Time"] * 1.03, r["Mean_AUC"] + 0.001, r["Model"], fontsize=8.5)
    axes[1].set_xscale("log")
    axes[1].set_title("Đánh đổi Thời gian huấn luyện (log) vs ROC-AUC trung bình")
    axes[1].set_xlabel("Thời gian huấn luyện trung bình (giây - thang log)")
    axes[1].set_ylabel("ROC-AUC trung bình")
    plt.tight_layout()
    save_fig(fig, MODEL_FIG_DIR / "06_imbalance_comparison_and_time_tradeoff.png")


def _slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


def _rel_path(path) -> str:
    """Trả về đường dẫn tương đối so với PROJECT_ROOT (dùng dấu '/' chuẩn đa nền tảng)."""
    return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")


def _env_metadata() -> dict:
    return {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "lightgbm": lightgbm.__version__,
        "catboost": catboost.__version__,
    }


def save_trained_models(
    results_df: pd.DataFrame,
    predictions_store: dict,
    scenarios: dict,
    preprocessors: dict,
    best_auc_row: pd.Series,
    best_f1_row: pd.Series,
) -> pd.DataFrame:
    """Lưu mô hình tốt nhất toàn cục và mô hình tốt nhất từng kịch bản với đường dẫn tương đối & metadata môi trường."""
    per_sc_dir = MODELS_DIR / "best_per_scenario"
    per_sc_dir.mkdir(parents=True, exist_ok=True)
    env_meta = _env_metadata()

    saved_records = []

    def _build_bundle(sc_name: str, m_name: str, row: pd.Series) -> dict:
        return {
            "model_name": m_name,
            "scenario": sc_name,
            "family": MODEL_FAMILY[m_name],
            "model": predictions_store[(sc_name, m_name)]["fitted_model"],
            "preprocessor": preprocessors.get(sc_name),
            "feature_names": scenarios[sc_name]["features"],
            "metadata": env_meta,
            "metrics": {
                "Accuracy": float(row["Accuracy"]),
                "Precision": float(row["Precision"]),
                "Recall": float(row["Recall"]),
                "F1_Score": float(row["F1_Score"]),
                "ROC_AUC": float(row["ROC_AUC"]),
                "Train_Time_s": float(row["Train_Time_s"]),
            },
        }

    # 1. Mô hình tốt nhất toàn cục theo ROC-AUC
    auc_path = MODELS_DIR / "best_model_roc_auc.joblib"
    joblib.dump(
        _build_bundle(best_auc_row["Scenario"], best_auc_row["Model"], best_auc_row),
        auc_path,
        compress=3,
    )
    saved_records.append(
        {
            "Role": "Best Overall (ROC-AUC)",
            "Scenario": best_auc_row["Scenario"],
            "Model": best_auc_row["Model"],
            "Accuracy": best_auc_row["Accuracy"],
            "F1_Score": best_auc_row["F1_Score"],
            "ROC_AUC": best_auc_row["ROC_AUC"],
            "File_Path": _rel_path(auc_path),
        }
    )

    # 2. Mô hình tốt nhất toàn cục theo F1-Score
    f1_path = MODELS_DIR / "best_model_f1.joblib"
    joblib.dump(
        _build_bundle(best_f1_row["Scenario"], best_f1_row["Model"], best_f1_row),
        f1_path,
        compress=3,
    )
    saved_records.append(
        {
            "Role": "Best Overall (F1-Score)",
            "Scenario": best_f1_row["Scenario"],
            "Model": best_f1_row["Model"],
            "Accuracy": best_f1_row["Accuracy"],
            "F1_Score": best_f1_row["F1_Score"],
            "ROC_AUC": best_f1_row["ROC_AUC"],
            "File_Path": _rel_path(f1_path),
        }
    )

    # 3. Mô hình tốt nhất của từng kịch bản tiền xử lý (5 file)
    for sc_name in scenarios.keys():
        sc_top = (
            results_df[results_df["Scenario"] == sc_name]
            .sort_values(by=["ROC_AUC", "F1_Score"], ascending=False)
            .iloc[0]
        )
        m_name = sc_top["Model"]
        p = per_sc_dir / f"{sc_name}__{_slugify(m_name)}.joblib"
        joblib.dump(_build_bundle(sc_name, m_name, sc_top), p, compress=3)
        saved_records.append(
            {
                "Role": f"Best of {sc_name}",
                "Scenario": sc_name,
                "Model": m_name,
                "Accuracy": sc_top["Accuracy"],
                "F1_Score": sc_top["F1_Score"],
                "ROC_AUC": sc_top["ROC_AUC"],
                "File_Path": _rel_path(p),
            }
        )

    index_df = pd.DataFrame(saved_records)
    index_df.to_csv(TABLES_DIR / "saved_models_index.csv", index=False, encoding="utf-8-sig")

    summary_json = {
        "metadata": env_meta,
        "best_model_roc_auc": {
            "file": _rel_path(auc_path),
            "scenario": best_auc_row["Scenario"],
            "model": best_auc_row["Model"],
            "metrics": {
                "Accuracy": float(best_auc_row["Accuracy"]),
                "Precision": float(best_auc_row["Precision"]),
                "Recall": float(best_auc_row["Recall"]),
                "F1_Score": float(best_auc_row["F1_Score"]),
                "ROC_AUC": float(best_auc_row["ROC_AUC"]),
            },
        },
        "best_model_f1": {
            "file": _rel_path(f1_path),
            "scenario": best_f1_row["Scenario"],
            "model": best_f1_row["Model"],
            "metrics": {
                "Accuracy": float(best_f1_row["Accuracy"]),
                "Precision": float(best_f1_row["Precision"]),
                "Recall": float(best_f1_row["Recall"]),
                "F1_Score": float(best_f1_row["F1_Score"]),
                "ROC_AUC": float(best_f1_row["ROC_AUC"]),
            },
        },
        "final_demo_model": "outputs/models/final_model.joblib",
        "final_demo_schema": "outputs/models/model_schema.json",
        "preprocessors_file": _rel_path(MODELS_DIR / "preprocessors.joblib"),
        "best_per_scenario_dir": _rel_path(per_sc_dir),
    }
    with open(MODELS_DIR / "saved_models_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)

    return index_df


def main() -> None:
    print_section("BƯỚC 4: HUẤN LUYỆN & SO SÁNH 10 MÔ HÌNH PHÂN LỚP")
    ensure_output_dirs()
    configure_plot_style()

    scenarios = joblib.load(PROCESSED_DIR / "scenarios.joblib")
    preprocessors_path = MODELS_DIR / "preprocessors.joblib"
    preprocessors = joblib.load(preprocessors_path) if preprocessors_path.exists() else {}

    all_rows = []
    predictions_store = {}

    for sc_name, sc in scenarios.items():
        print(f"\n>>> Đang chạy kịch bản: {sc_name} (Train={sc['X_train'].shape}, Test={sc['X_test'].shape})")
        models = get_models(use_class_weight=False)
        for m_name, model in models.items():
            res = evaluate_model(model, sc["X_train"], sc["y_train"], sc["X_test"], sc["y_test"])
            predictions_store[(sc_name, m_name)] = res
            all_rows.append(
                {
                    "Scenario": sc_name,
                    "Model": m_name,
                    "Family": MODEL_FAMILY[m_name],
                    "split_protocol": "random_split_reference",
                    "Num_Features": sc["X_train"].shape[1],
                    "Accuracy": res["Accuracy"],
                    "Precision": res["Precision"],
                    "Recall": res["Recall"],
                    "F1_Score": res["F1_Score"],
                    "ROC_AUC": res["ROC_AUC"],
                    "Train_Time_s": res["Train_Time_s"],
                }
            )
            print(
                f"    {m_name:20s} | Acc={res['Accuracy']:.4f} | Prec={res['Precision']:.4f} | "
                f"Rec={res['Recall']:.4f} | F1={res['F1_Score']:.4f} | AUC={res['ROC_AUC']:.4f} | "
                f"Time={res['Train_Time_s']:.2f}s"
            )

    results_df = pd.DataFrame(all_rows)

    # Nhánh đối chứng Class Weight trên kịch bản S3 (để so sánh trực tiếp Default vs SMOTE vs Class Weight)
    print("\n>>> Chạy đối chứng Class Weight trên kịch bản S3_FeatureEng_Selection:")
    s3 = scenarios["S3_FeatureEng_Selection"]
    neg_cnt = int((s3["y_train"] == 0).sum())
    pos_cnt = int((s3["y_train"] == 1).sum())
    spw = neg_cnt / pos_cnt  # ~0.76 cho XGBoost khi Y=1 nhiều hơn Y=0

    cw_models = get_models(use_class_weight=True, scale_pos_weight=spw)
    supported_cw = [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Extra Trees",
        "XGBoost",
        "LightGBM",
        "CatBoost",
    ]
    imb_rows = []
    for m_name in supported_cw:
        # 1. Default (S3)
        r_def = results_df[(results_df["Scenario"] == "S3_FeatureEng_Selection") & (results_df["Model"] == m_name)].iloc[0]
        imb_rows.append(
            {
                "Model": m_name,
                "Strategy": "Default (S3)",
                "Accuracy": r_def["Accuracy"],
                "Precision": r_def["Precision"],
                "Recall": r_def["Recall"],
                "F1_Score": r_def["F1_Score"],
                "ROC_AUC": r_def["ROC_AUC"],
            }
        )
        # 2. SMOTE (S4)
        r_sm = results_df[(results_df["Scenario"] == "S4_Imbalance_SMOTE") & (results_df["Model"] == m_name)].iloc[0]
        imb_rows.append(
            {
                "Model": m_name,
                "Strategy": "SMOTE (S4)",
                "Accuracy": r_sm["Accuracy"],
                "Precision": r_sm["Precision"],
                "Recall": r_sm["Recall"],
                "F1_Score": r_sm["F1_Score"],
                "ROC_AUC": r_sm["ROC_AUC"],
            }
        )
        # 3. Class Weight (S3 + balanced)
        res_cw = evaluate_model(cw_models[m_name], s3["X_train"], s3["y_train"], s3["X_test"], s3["y_test"])
        imb_rows.append(
            {
                "Model": m_name,
                "Strategy": "Class Weight (S3)",
                "Accuracy": res_cw["Accuracy"],
                "Precision": res_cw["Precision"],
                "Recall": res_cw["Recall"],
                "F1_Score": res_cw["F1_Score"],
                "ROC_AUC": res_cw["ROC_AUC"],
            }
        )
        print(
            f"    {m_name:20s} | Default F1={r_def['F1_Score']:.4f}/AUC={r_def['ROC_AUC']:.4f} | "
            f"SMOTE F1={r_sm['F1_Score']:.4f}/AUC={r_sm['ROC_AUC']:.4f} | "
            f"ClassWeight F1={res_cw['F1_Score']:.4f}/AUC={res_cw['ROC_AUC']:.4f}"
        )

    imb_df = pd.DataFrame(imb_rows)

    # Tìm mô hình tốt nhất theo ROC-AUC và theo F1-Score
    best_idx = results_df.sort_values(by=["ROC_AUC", "F1_Score"], ascending=False).index[0]
    best_row = results_df.loc[best_idx]
    best_f1_idx = results_df.sort_values(by=["F1_Score", "ROC_AUC"], ascending=False).index[0]
    best_f1_row = results_df.loc[best_f1_idx]
    best_scenario = best_row["Scenario"]
    best_model_name = best_row["Model"]

    # Lưu các mô hình đã huấn luyện kèm bộ tiền xử lý ra outputs/models/
    saved_models_df = save_trained_models(
        results_df, predictions_store, scenarios, preprocessors, best_row, best_f1_row
    )
    print("\n[Đã lưu các mô hình phân lớp ra thư mục outputs/models/]:")
    print(saved_models_df[["Role", "Scenario", "Model", "F1_Score", "ROC_AUC"]].to_string(index=False))

    print("\n" + "*" * 78)
    print(
        f"MÔ HÌNH TỐT NHẤT TOÀN CỤC: {best_model_name} trên kịch bản {best_scenario}\n"
        f"  Accuracy = {best_row['Accuracy']:.4f} | Precision = {best_row['Precision']:.4f} | "
        f"Recall = {best_row['Recall']:.4f} | F1-Score = {best_row['F1_Score']:.4f} | "
        f"ROC-AUC = {best_row['ROC_AUC']:.4f} | Train Time = {best_row['Train_Time_s']:.2f}s"
    )
    print("*" * 78)

    # Tạo các bảng Pivot tổng hợp Kịch bản × Mô hình
    pivot_auc = results_df.pivot(index="Model", columns="Scenario", values="ROC_AUC").reset_index()
    pivot_f1 = results_df.pivot(index="Model", columns="Scenario", values="F1_Score").reset_index()
    pivot_acc = results_df.pivot(index="Model", columns="Scenario", values="Accuracy").reset_index()
    pivot_time = results_df.pivot(index="Model", columns="Scenario", values="Train_Time_s").reset_index()

    # Tóm tắt theo từng kịch bản
    scenario_summary = (
        results_df.groupby("Scenario", sort=False)
        .agg(
            Mean_Accuracy=("Accuracy", "mean"),
            Max_Accuracy=("Accuracy", "max"),
            Mean_F1=("F1_Score", "mean"),
            Max_F1=("F1_Score", "max"),
            Mean_ROC_AUC=("ROC_AUC", "mean"),
            Max_ROC_AUC=("ROC_AUC", "max"),
            Total_Train_Time_s=("Train_Time_s", "sum"),
        )
        .round(4)
        .reset_index()
    )
    print("\n[Tổng hợp trung bình & cao nhất theo Kịch bản tiền xử lý]:")
    print(scenario_summary.to_string(index=False))

    # Lưu bảng CSV & Excel
    results_df.to_csv(TABLES_DIR / "model_comparison_full.csv", index=False, encoding="utf-8-sig")
    imb_df.to_csv(TABLES_DIR / "imbalance_comparison.csv", index=False, encoding="utf-8-sig")
    scenario_summary.to_csv(TABLES_DIR / "scenario_summary.csv", index=False, encoding="utf-8-sig")

    save_dataframe_excel(
        {
            "Full_Results": results_df,
            "Pivot_ROC_AUC": pivot_auc,
            "Pivot_F1_Score": pivot_f1,
            "Pivot_Accuracy": pivot_acc,
            "Pivot_Train_Time": pivot_time,
            "Scenario_Summary": scenario_summary,
            "Imbalance_Compare": imb_df,
        },
        TABLES_DIR / "model_comparison_report.xlsx",
    )

    # Vẽ toàn bộ biểu đồ đánh giá
    plot_scenario_model_heatmaps(results_df)
    plot_grouped_scenario_comparison(results_df)
    plot_best_scenario_roc_curves(
        best_scenario, predictions_store, scenarios[best_scenario]["y_test"], results_df
    )
    plot_best_model_diagnostics(
        best_row,
        predictions_store[(best_scenario, best_model_name)],
        scenarios[best_scenario]["y_test"],
        scenarios[best_scenario]["features"],
    )
    plot_imbalance_and_time(imb_df, results_df)

    print(
        f"\n[HOÀN TẤT BƯỚC 4] Đã lưu báo cáo vào {TABLES_DIR}, biểu đồ vào {MODEL_FIG_DIR} "
        f"và mô hình vào {MODELS_DIR}"
    )


if __name__ == "__main__":
    main()
