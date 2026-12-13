"""Nhóm B1 & B2: Tinh chỉnh siêu tham số chống Overfit (GroupKFold) và Phân tích ngưỡng quyết định.

B1:
- Dùng RandomizedSearchCV với GroupKFold (5 fold theo group_id) trên tập Development (80%),
  tuyệt đối không chạm tập Holdout Test (20% người dùng mới) trong quá trình tune.
- Tinh chỉnh 4 mô hình: XGBoost, LightGBM, CatBoost, Random Forest, tập trung tham số chống overfit:
  max_depth, min_child_weight/min_child_samples/min_samples_leaf, reg_lambda, reg_alpha,
  subsample, colsample_bytree, learning_rate, n_estimators.
- Xuất bảng so sánh Trước/Sau tune (CV score, Train AUC, Holdout Test AUC, Gap Train−Test, best_params)
  ra outputs/tables/hyperparameter_tuning.csv.

B2:
- Trên mô hình tốt nhất theo GroupKFold CV, dùng xác suất Out-of-Fold (OOF trên Development)
  để quét ngưỡng quyết định 0.10..0.90 -> tìm ngưỡng tối ưu F1 (không rò rỉ tập Test).
- Vẽ biểu đồ Precision, Recall, F1 theo ngưỡng (đánh dấu ngưỡng tối ưu F1 và ngưỡng mặc định 0.50)
  ra outputs/figures/models/07_threshold_analysis.png.
- Lưu thông tin lựa chọn mô hình cuối ra outputs/models/tuned_selection.json phục vụ bước C2.
"""

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from config import DROP_COLS_RAW, MODEL_FIG_DIR, MODELS_DIR, RANDOM_STATE, TABLES_DIR, TARGET_COL, ensure_output_dirs
from preprocessing import CouponFeatureTransformer, assign_group_ids, normalize_column_names
from utils import configure_plot_style, load_raw_data, print_section, save_fig

warnings.filterwarnings("ignore")


def make_pipeline(clf) -> Pipeline:
    return Pipeline(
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
            ("clf", clf),
        ]
    )


def eval_cv_and_holdout(
    clf_factory,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    g_dev: np.ndarray,
    X_hold: pd.DataFrame,
    y_hold: np.ndarray,
) -> dict:
    """Đánh giá 5-fold GroupKFold trên Development + đánh giá Holdout Test + trả về OOF probs."""
    gkf = GroupKFold(n_splits=5)
    cv_aucs, cv_f1s, tr_aucs = [], [], []
    oof_probs = np.zeros(len(y_dev), dtype=float)

    for tr_idx, va_idx in gkf.split(X_dev, y_dev, g_dev):
        pipe = make_pipeline(clf_factory())
        pipe.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
        va_prob = pipe.predict_proba(X_dev.iloc[va_idx])[:, 1]
        tr_prob = pipe.predict_proba(X_dev.iloc[tr_idx])[:, 1]
        oof_probs[va_idx] = va_prob
        cv_aucs.append(roc_auc_score(y_dev[va_idx], va_prob))
        cv_f1s.append(f1_score(y_dev[va_idx], (va_prob >= 0.5).astype(int)))
        tr_aucs.append(roc_auc_score(y_dev[tr_idx], tr_prob))

    # Refit trên toàn bộ Development để báo cáo 1 lần trên Holdout Test
    full_pipe = make_pipeline(clf_factory())
    full_pipe.fit(X_dev, y_dev)
    dev_prob = full_pipe.predict_proba(X_dev)[:, 1]
    hold_prob = full_pipe.predict_proba(X_hold)[:, 1]
    hold_pred = (hold_prob >= 0.5).astype(int)

    dev_auc = roc_auc_score(y_dev, dev_prob)
    hold_auc = roc_auc_score(y_hold, hold_prob)

    return {
        "CV_ROC_AUC_Mean": round(float(np.mean(cv_aucs)), 4),
        "CV_ROC_AUC_Std": round(float(np.std(cv_aucs, ddof=1)), 4),
        "CV_F1_Mean": round(float(np.mean(cv_f1s)), 4),
        "CV_Train_AUC_Mean": round(float(np.mean(tr_aucs)), 4),
        "CV_Gap_AUC": round(float(np.mean(tr_aucs) - np.mean(cv_aucs)), 4),
        "Dev_Train_AUC": round(float(dev_auc), 4),
        "Holdout_Accuracy": round(float(accuracy_score(y_hold, hold_pred)), 4),
        "Holdout_F1": round(float(f1_score(y_hold, hold_pred)), 4),
        "Holdout_ROC_AUC": round(float(hold_auc), 4),
        "Holdout_Gap_AUC": round(float(dev_auc - hold_auc), 4),
        "oof_probs": oof_probs,
        "hold_probs": hold_prob,
    }


def plot_tuning_gap_comparison(tune_df: pd.DataFrame) -> None:
    models = ["XGBoost", "LightGBM", "CatBoost", "Random Forest"]
    x = np.arange(len(models))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Subplot 1: GroupKFold CV ROC-AUC Trước vs Sau tune
    for offset, stage, color in [(-w / 2, "Default", "#457B9D"), (w / 2, "Tuned", "#2A9D8F")]:
        s = tune_df[tune_df["Stage"] == stage].set_index("Model").loc[models]
        bars = axes[0].bar(
            x + offset, s["CV_ROC_AUC_Mean"], width=w, yerr=s["CV_ROC_AUC_Std"], capsize=4, label=stage, color=color
        )
        for b, v, sd in zip(bars, s["CV_ROC_AUC_Mean"], s["CV_ROC_AUC_Std"]):
            axes[0].text(b.get_x() + b.get_width() / 2, v + sd + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8.3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].set_ylim(0.70, 0.84)
    axes[0].set_ylabel("GroupKFold CV ROC-AUC")
    axes[0].set_title("Hiệu năng CV trên khách mới: Trước vs Sau Tune")
    axes[0].legend()

    # Subplot 2: Overfit Gap (Train AUC - Test AUC) Trước vs Sau tune
    for offset, stage, color in [(-w / 2, "Default", "#E76F51"), (w / 2, "Tuned", "#264653")]:
        s = tune_df[tune_df["Stage"] == stage].set_index("Model").loc[models]
        bars = axes[1].bar(x + offset, s["Holdout_Gap_AUC"], width=w, label=stage, color=color)
        for b, v in zip(bars, s["Holdout_Gap_AUC"]):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models)
    axes[1].set_ylabel("Overfit Gap (Dev Train AUC − Holdout Test AUC)")
    axes[1].set_title("Giảm Overfit (Gap Train − Test): Trước vs Sau Tune")
    axes[1].legend()

    plt.tight_layout()
    save_fig(fig, MODEL_FIG_DIR / "11_hyperparameter_tuning_gap.png")


def run_threshold_analysis(
    model_name: str,
    y_dev: np.ndarray,
    oof_probs: np.ndarray,
    y_hold: np.ndarray,
    hold_probs: np.ndarray,
) -> tuple[float, pd.DataFrame, dict]:
    """Quét ngưỡng trên xác suất Out-of-Fold CV, chọn ngưỡng tối ưu F1 và vẽ 07_threshold_analysis.png."""
    thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
    rows = []
    for th in thresholds:
        pred = (oof_probs >= th).astype(int)
        rows.append(
            {
                "Threshold": float(th),
                "OOF_Precision": round(float(precision_score(y_dev, pred, zero_division=0)), 4),
                "OOF_Recall": round(float(recall_score(y_dev, pred, zero_division=0)), 4),
                "OOF_F1": round(float(f1_score(y_dev, pred, zero_division=0)), 4),
                "OOF_Accuracy": round(float(accuracy_score(y_dev, pred)), 4),
            }
        )
    th_df = pd.DataFrame(rows)
    best_row = th_df.loc[th_df["OOF_F1"].idxmax()]
    opt_th = float(best_row["Threshold"])

    # So sánh trên Holdout Test ở ngưỡng mặc định 0.50 vs ngưỡng tối ưu F1 từ CV
    def _eval_at(th: float) -> dict:
        p = (hold_probs >= th).astype(int)
        return {
            "threshold": th,
            "accuracy": round(float(accuracy_score(y_hold, p)), 4),
            "precision": round(float(precision_score(y_hold, p, zero_division=0)), 4),
            "recall": round(float(recall_score(y_hold, p, zero_division=0)), 4),
            "f1": round(float(f1_score(y_hold, p, zero_division=0)), 4),
        }

    hold_at_05 = _eval_at(0.50)
    hold_at_opt = _eval_at(opt_th)

    # Vẽ biểu đồ 07_threshold_analysis.png
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.plot(th_df["Threshold"], th_df["OOF_Precision"], label="Precision (OOF CV)", linewidth=2.2, color="#457B9D")
    ax.plot(th_df["Threshold"], th_df["OOF_Recall"], label="Recall (OOF CV)", linewidth=2.2, color="#E76F51")
    ax.plot(th_df["Threshold"], th_df["OOF_F1"], label="F1-Score (OOF CV)", linewidth=2.8, color="#2A9D8F")

    ax.axvline(0.50, color="gray", linestyle="--", linewidth=1.4, label=f"Ngưỡng mặc định = 0.50 (OOF F1={th_df.loc[th_df['Threshold']==0.50, 'OOF_F1'].iloc[0]:.4f})")
    ax.axvline(opt_th, color="crimson", linestyle="-.", linewidth=1.8, label=f"Ngưỡng tối ưu F1 = {opt_th:.2f} (OOF F1={best_row['OOF_F1']:.4f})")
    ax.scatter([opt_th], [best_row["OOF_F1"]], color="crimson", s=70, zorder=5)

    ax.set_title(
        f"Phân tích Ngưỡng Quyết Định — {model_name} (Tuned, GroupKFold OOF)\n"
        f"Lưu ý: Ngưỡng 0.50 chỉ là mặc định; ngưỡng tối ưu F1 = {opt_th:.2f} (Holdout F1: {hold_at_05['f1']:.4f} → {hold_at_opt['f1']:.4f})",
        fontsize=11.5,
    )
    ax.set_xlabel("Ngưỡng xác suất quyết định (Decision Threshold)")
    ax.set_ylabel("Giá trị độ đo")
    ax.set_xlim(0.10, 0.90)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower left", fontsize=9)
    plt.tight_layout()
    save_fig(fig, MODEL_FIG_DIR / "07_threshold_analysis.png")

    return opt_th, th_df, {"default_0.50": hold_at_05, "optimal_f1": hold_at_opt, "oof_best_f1": float(best_row["OOF_F1"])}


def main() -> None:
    print_section("NHÓM B1 & B2: TINH CHỈNH SIÊU THAM SỐ (GROUPKFOLD) & PHÂN TÍCH NGƯỠNG")
    ensure_output_dirs()
    configure_plot_style()

    df_raw = load_raw_data(fix_column_typos=True).drop_duplicates().reset_index(drop=True)
    groups_all = assign_group_ids(df_raw).values
    df_clean = normalize_column_names(df_raw).drop(columns=[c for c in DROP_COLS_RAW if c in df_raw.columns])
    X_all = df_clean.drop(columns=[TARGET_COL])
    y_all = df_clean[TARGET_COL].astype(int).values

    # Dùng cùng GroupShuffleSplit (80/20, seed=42) như A2 để niêm phong Holdout Test
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    dev_idx, hold_idx = next(gss.split(X_all, y_all, groups_all))
    X_dev, y_dev, g_dev = X_all.iloc[dev_idx].reset_index(drop=True), y_all[dev_idx], groups_all[dev_idx]
    X_hold, y_hold = X_all.iloc[hold_idx].reset_index(drop=True), y_all[hold_idx]

    gkf = GroupKFold(n_splits=5)

    # Định nghĩa 4 mô hình Default và không gian tìm kiếm chống Overfit
    search_configs = {
        "XGBoost": {
            "default": lambda: XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.07, subsample=0.85, colsample_bytree=0.85,
                eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
            ),
            "base": XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1, verbosity=0),
            "param_dist": {
                "clf__max_depth": [3, 4, 5],
                "clf__min_child_weight": [5, 10, 15, 25, 35],
                "clf__reg_lambda": [2.0, 5.0, 10.0, 20.0, 40.0],
                "clf__reg_alpha": [0.0, 0.5, 1.0, 3.0, 5.0],
                "clf__subsample": [0.6, 0.7, 0.8, 0.9],
                "clf__colsample_bytree": [0.5, 0.65, 0.8],
                "clf__learning_rate": [0.02, 0.03, 0.05, 0.07],
                "clf__n_estimators": [150, 250, 350, 500],
            },
            "n_iter": 20,
        },
        "LightGBM": {
            "default": lambda: LGBMClassifier(
                n_estimators=300, max_depth=8, num_leaves=31, learning_rate=0.07, subsample=0.85, colsample_bytree=0.85,
                random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
            ),
            "base": LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1),
            "param_dist": {
                "clf__max_depth": [3, 4, 5, 6],
                "clf__num_leaves": [7, 12, 15, 23, 31],
                "clf__min_child_samples": [25, 40, 60, 100, 140],
                "clf__reg_lambda": [2.0, 5.0, 10.0, 25.0],
                "clf__reg_alpha": [0.0, 0.5, 1.0, 3.0, 5.0],
                "clf__subsample": [0.6, 0.75, 0.85],
                "clf__subsample_freq": [1],
                "clf__colsample_bytree": [0.5, 0.65, 0.8],
                "clf__learning_rate": [0.02, 0.03, 0.05, 0.07],
                "clf__n_estimators": [150, 250, 350, 500],
            },
            "n_iter": 20,
        },
        "CatBoost": {
            "default": lambda: CatBoostClassifier(
                iterations=400, depth=6, learning_rate=0.07, random_seed=RANDOM_STATE,
                verbose=0, allow_writing_files=False, thread_count=-1,
            ),
            "base": CatBoostClassifier(
                random_seed=RANDOM_STATE, verbose=0, allow_writing_files=False, thread_count=-1
            ),
            "param_dist": {
                "clf__depth": [3, 4, 5],
                "clf__l2_leaf_reg": [5.0, 10.0, 20.0, 35.0, 50.0],
                "clf__learning_rate": [0.02, 0.03, 0.05],
                "clf__iterations": [250, 400, 550],
                "clf__subsample": [0.65, 0.75, 0.85],
                "clf__min_data_in_leaf": [10, 25, 50],
            },
            "n_iter": 12,
        },
        "Random Forest": {
            "default": lambda: RandomForestClassifier(
                n_estimators=250, max_depth=18, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
            ),
            "base": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "param_dist": {
                "clf__max_depth": [6, 8, 10, 12],
                "clf__min_samples_leaf": [8, 15, 25, 40],
                "clf__min_samples_split": [15, 30, 50],
                "clf__max_features": ["sqrt", 0.3, 0.45],
                "clf__n_estimators": [200, 300],
            },
            "n_iter": 16,
        },
    }

    records = []
    tuned_store = {}

    for m_name, cfg in search_configs.items():
        print(f"\n>>> [{m_name}] Đánh giá bản mặc định (Default)...", flush=True)
        def_res = eval_cv_and_holdout(cfg["default"], X_dev, y_dev, g_dev, X_hold, y_hold)
        records.append(
            {
                "Model": m_name,
                "Stage": "Default",
                "CV_ROC_AUC_Mean": def_res["CV_ROC_AUC_Mean"],
                "CV_ROC_AUC_Std": def_res["CV_ROC_AUC_Std"],
                "CV_F1_Mean": def_res["CV_F1_Mean"],
                "CV_Train_AUC_Mean": def_res["CV_Train_AUC_Mean"],
                "CV_Gap_AUC": def_res["CV_Gap_AUC"],
                "Dev_Train_AUC": def_res["Dev_Train_AUC"],
                "Holdout_Accuracy": def_res["Holdout_Accuracy"],
                "Holdout_F1": def_res["Holdout_F1"],
                "Holdout_ROC_AUC": def_res["Holdout_ROC_AUC"],
                "Holdout_Gap_AUC": def_res["Holdout_Gap_AUC"],
                "Gap_Reduction_vs_Default": 0.0,
                "Best_Params": "default",
            }
        )

        print(f">>> [{m_name}] Đang RandomizedSearchCV ({cfg['n_iter']} thử nghiệm × 5-fold GroupKFold)...", flush=True)
        search = RandomizedSearchCV(
            estimator=make_pipeline(cfg["base"]),
            param_distributions=cfg["param_dist"],
            n_iter=cfg["n_iter"],
            scoring="roc_auc",
            cv=gkf,
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=False,
        )
        search.fit(X_dev, y_dev, groups=g_dev)
        clean_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}

        def _make_tuned(base_cls=type(cfg["base"]), base_init=cfg["base"].get_params(), bp=clean_params):
            p = dict(base_init)
            p.update(bp)
            return base_cls(**p)

        tun_res = eval_cv_and_holdout(_make_tuned, X_dev, y_dev, g_dev, X_hold, y_hold)
        gap_red = round(def_res["Holdout_Gap_AUC"] - tun_res["Holdout_Gap_AUC"], 4)

        records.append(
            {
                "Model": m_name,
                "Stage": "Tuned",
                "CV_ROC_AUC_Mean": tun_res["CV_ROC_AUC_Mean"],
                "CV_ROC_AUC_Std": tun_res["CV_ROC_AUC_Std"],
                "CV_F1_Mean": tun_res["CV_F1_Mean"],
                "CV_Train_AUC_Mean": tun_res["CV_Train_AUC_Mean"],
                "CV_Gap_AUC": tun_res["CV_Gap_AUC"],
                "Dev_Train_AUC": tun_res["Dev_Train_AUC"],
                "Holdout_Accuracy": tun_res["Holdout_Accuracy"],
                "Holdout_F1": tun_res["Holdout_F1"],
                "Holdout_ROC_AUC": tun_res["Holdout_ROC_AUC"],
                "Holdout_Gap_AUC": tun_res["Holdout_Gap_AUC"],
                "Gap_Reduction_vs_Default": gap_red,
                "Best_Params": json.dumps(clean_params, ensure_ascii=False),
            }
        )
        tuned_store[m_name] = {
            "params": clean_params,
            "res": tun_res,
            "default_res": def_res,
        }
        print(
            f"    Default: CV AUC={def_res['CV_ROC_AUC_Mean']:.4f}±{def_res['CV_ROC_AUC_Std']:.4f}, "
            f"Holdout AUC={def_res['Holdout_ROC_AUC']:.4f}, Gap={def_res['Holdout_Gap_AUC']:.4f}",
            flush=True,
        )
        print(
            f"    Tuned  : CV AUC={tun_res['CV_ROC_AUC_Mean']:.4f}±{tun_res['CV_ROC_AUC_Std']:.4f}, "
            f"Holdout AUC={tun_res['Holdout_ROC_AUC']:.4f}, Gap={tun_res['Holdout_Gap_AUC']:.4f} "
            f"(Giảm gap {gap_red:+.4f})",
            flush=True,
        )

    tune_df = pd.DataFrame(records)
    tune_df.to_csv(TABLES_DIR / "hyperparameter_tuning.csv", index=False, encoding="utf-8-sig")
    plot_tuning_gap_comparison(tune_df)

    # Chọn mô hình Tuned tốt nhất theo GroupKFold CV ROC-AUC (KHÔNG chọn bằng Holdout Test)
    tuned_only = tune_df[tune_df["Stage"] == "Tuned"].sort_values(
        by=["CV_ROC_AUC_Mean", "CV_F1_Mean"], ascending=False
    )
    winner = tuned_only.iloc[0]
    win_name = winner["Model"]
    win_info = tuned_store[win_name]

    print(f"\n=== MÔ HÌNH ĐƯỢC CHỌN THEO GROUPKFOLD CV (B1): {win_name} ===")
    print(f"  CV ROC-AUC = {winner['CV_ROC_AUC_Mean']:.4f} ± {winner['CV_ROC_AUC_Std']:.4f} | "
          f"Holdout AUC = {winner['Holdout_ROC_AUC']:.4f} | Holdout Gap = {winner['Holdout_Gap_AUC']:.4f}")
    print(f"  Best Params: {win_info['params']}")

    # B2: Phân tích ngưỡng quyết định cho mô hình thắng cuộc trên OOF CV
    opt_th, th_df, th_summary = run_threshold_analysis(
        win_name, y_dev, win_info["res"]["oof_probs"], y_hold, win_info["res"]["hold_probs"]
    )
    th_df.to_csv(TABLES_DIR / "threshold_analysis.csv", index=False, encoding="utf-8-sig")

    print(f"\n=== PHÂN TÍCH NGƯỠNG QUYẾT ĐỊNH (B2) — {win_name} ===")
    print(f"  Ngưỡng tối ưu F1 trên GroupKFold OOF: {opt_th:.2f} (OOF F1 = {th_summary['oof_best_f1']:.4f})")
    print(f"  Holdout @ 0.50 : {th_summary['default_0.50']}")
    print(f"  Holdout @ {opt_th:.2f} : {th_summary['optimal_f1']}")

    # Lưu thông tin cấu hình thắng cuộc để bước C2 đóng gói final_model.joblib
    selection_payload = {
        "selected_model": win_name,
        "selected_by": "GroupKFold_5 CV ROC-AUC on Development (80%)",
        "feature_pipeline": "CouponFeatureTransformer(use_domain_features=True, select_top_k=None, scale=True)",
        "best_params": win_info["params"],
        "cv_metrics": {
            "CV_ROC_AUC_Mean": float(winner["CV_ROC_AUC_Mean"]),
            "CV_ROC_AUC_Std": float(winner["CV_ROC_AUC_Std"]),
            "CV_F1_Mean": float(winner["CV_F1_Mean"]),
            "CV_Gap_AUC": float(winner["CV_Gap_AUC"]),
        },
        "holdout_metrics": {
            "Holdout_Accuracy": float(winner["Holdout_Accuracy"]),
            "Holdout_F1": float(winner["Holdout_F1"]),
            "Holdout_ROC_AUC": float(winner["Holdout_ROC_AUC"]),
            "Holdout_Gap_AUC": float(winner["Holdout_Gap_AUC"]),
        },
        "optimal_threshold_f1": opt_th,
        "threshold_comparison_holdout": th_summary,
    }
    with open(MODELS_DIR / "tuned_selection.json", "w", encoding="utf-8") as f:
        json.dump(selection_payload, f, ensure_ascii=False, indent=2)

    print(
        f"\n[HOÀN TẤT B1 & B2] Đã lưu hyperparameter_tuning.csv, threshold_analysis.csv, "
        f"07_threshold_analysis.png, 11_hyperparameter_tuning_gap.png và tuned_selection.json"
    )


if __name__ == "__main__":
    main()
