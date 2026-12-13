"""Bước 2: Áp dụng các kỹ thuật Khai thác dữ liệu (KTDL) bổ trợ (Giai đoạn 2).

Đọc dữ liệu đã làm sạch chung từ `outputs/processed/clean_coupon.csv` (12.610 dòng, đã loại 74 dòng trùng lặp).

LƯU Ý PHƯƠNG PHÁP LUẬN:
- Luật kết hợp và phân cụm trong script này dùng cho INSIGHT (phân tích mô tả / kho dữ liệu / dashboard),
  KHÔNG đưa làm đặc trưng đầu vào cho mô hình phân lớp chính, do đó việc khai thác trên toàn bộ
  12.610 giao dịch đã làm sạch là hoàn toàn hợp lệ (không gây Data Leakage cho nhánh ML).

Đầu ra:
- Toàn bộ các bảng cũ (dm_apriori_vs_fpgrowth.csv, dm_top15_rules_Y1.csv, dm_top15_rules_Y0.csv, ...)
- Bảng mới cho Data Warehouse:
  + outputs/tables/dm_rules_all.csv (mọi luật kèm rule_target & min_support)
  + outputs/tables/dm_cluster_assignments.csv (offer_id, cluster_id, algorithm cho đủ 12.610 offer_id)
"""

import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from config import (
    DM_FIG_DIR,
    FREQ_COLS,
    ORDINAL_MAPPINGS,
    RANDOM_STATE,
    TABLES_DIR,
    TARGET_COL,
    ensure_output_dirs,
)
from utils import (
    configure_plot_style,
    label_missing_as_unknown,
    load_clean_coupon,
    print_section,
    save_dataframe_excel,
    save_fig,
)

warnings.filterwarnings("ignore", category=DeprecationWarning)


def build_transaction_matrix(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Rời rạc hóa bảng clean_coupon.csv (12.610 dòng) thành ma trận giao dịch nhị phân (One-Hot boolean)."""
    df = label_missing_as_unknown(df_clean)

    df["travel_time"] = df["travel_time_bin"].astype(str)
    df["direction"] = df["direction_same"].map({1: "SameDir", 0: "OppDir"})
    df["has_children"] = df["has_children"].map({1: "Yes", 0: "No"})
    df["temperature"] = df["temperature"].astype(int).astype(str) + "F"
    df["Y"] = df[TARGET_COL].map({1: "1", 0: "0"})

    # Nhóm thu nhập thành 3 mức gọn để tăng khả năng phát hiện luật ngữ nghĩa
    low_inc = {"Less than $12500", "$12500 - $24999", "$25000 - $37499"}
    mid_inc = {"$37500 - $49999", "$50000 - $62499", "$62500 - $74999"}
    df["income_grp"] = df["income"].apply(
        lambda x: "Low(<37.5k)" if x in low_inc else ("Mid(37.5k-75k)" if x in mid_inc else "High(75k+)")
    )

    selected_cols = [
        "destination",
        "passenger",
        "weather",
        "temperature",
        "time",
        "coupon",
        "expiration",
        "gender",
        "maritalStatus",
        "has_children",
        "income_grp",
        "travel_time",
        "direction",
        "Bar",
        "CoffeeHouse",
        "CarryAway",
        "RestaurantLessThan20",
        "Restaurant20To50",
        "Y",
    ]
    tx_df = df[selected_cols].copy()
    basket = pd.get_dummies(tx_df, prefix_sep="=", dtype=bool)
    return basket


def benchmark_apriori_vs_fpgrowth(
    basket: pd.DataFrame, supports: list[float], max_len: int = 3
) -> pd.DataFrame:
    """So sánh thời gian chạy và số lượng tập phổ biến giữa Apriori và FP-Growth."""
    records = []
    for sup in supports:
        t0 = time.perf_counter()
        fi_ap = apriori(basket, min_support=sup, use_colnames=True, max_len=max_len)
        t_ap = time.perf_counter() - t0

        t0 = time.perf_counter()
        fi_fp = fpgrowth(basket, min_support=sup, use_colnames=True, max_len=max_len)
        t_fp = time.perf_counter() - t0

        speedup = t_ap / t_fp if t_fp > 0 else np.nan
        records.append(
            {
                "Min_Support": sup,
                "Max_Len": max_len,
                "Apriori_Itemsets": len(fi_ap),
                "FPGrowth_Itemsets": len(fi_fp),
                "Counts_Match": len(fi_ap) == len(fi_fp),
                "Apriori_Time_s": round(t_ap, 4),
                "FPGrowth_Time_s": round(t_fp, 4),
                "Speedup_FPGrowth_x": round(speedup, 2),
            }
        )
        print(
            f"  min_support={sup:.2f} | Itemsets: Apriori={len(fi_ap):,} vs FP-Growth={len(fi_fp):,} | "
            f"Time: Apriori={t_ap:.3f}s vs FP-Growth={t_fp:.3f}s (Nhanh hơn {speedup:.2f}x)"
        )
    return pd.DataFrame(records)


def format_itemset(items: frozenset) -> str:
    return " ∧ ".join(sorted(list(items)))


def interpret_rule(antecedents: str, target_val: str, conf: float, lift: float) -> str:
    """Sinh diễn giải ngắn gọn ý nghĩa thực tiễn của luật kết hợp."""
    action = "chấp nhận mã giảm giá (Y=1)" if target_val == "1" else "từ chối mã giảm giá (Y=0)"
    return (
        f"Khi thỏa [{antecedents}], xác suất khách hàng {action} đạt {conf*100:.1f}%, "
        f"cao gấp {lift:.2f} lần so với trung bình ngẫu nhiên."
    )


def run_high_threshold_experiment(
    df_clean: pd.DataFrame,
    basket_clean: pd.DataFrame,
    min_support: float = 0.65,
    min_confidence: float = 0.70,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Thực nghiệm đúng ngưỡng yêu cầu min_support=0.65 (65%) và min_confidence=0.70 (70%).

    Kiểm chứng trên cả ma trận sạch (đã gộp travel_time) và ma trận nhị phân giữ nguyên toCoupon_GEQ15/25min,
    đồng thời ghi nhận kết quả thực tế (do P(Y=1)=56.76% < 65% và P(Y=0)=43.24% < 65% nên không tồn tại luật chứa Y).
    """
    df_bin = label_missing_as_unknown(df_clean)
    df_bin = df_bin.drop(columns=[c for c in ["offer_id", "source_row", "profile_id", "travel_time_bin"] if c in df_bin.columns])
    basket_raw_bin = pd.get_dummies(df_bin.astype(str), prefix_sep="=", dtype=bool)

    summary_rows = []
    rules_frames = []

    for label, b_df in [
        ("Clean_Transaction_Matrix (74 items)", basket_clean),
        ("Raw_Binary_Matrix (giữ toCoupon_GEQ25min=0)", basket_raw_bin),
    ]:
        fi = fpgrowth(b_df, min_support=min_support, use_colnames=True)
        if len(fi) > 0:
            r = association_rules(fi, metric="confidence", min_threshold=min_confidence)
        else:
            r = pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])

        y_rules = 0
        if len(r) > 0:
            y_rules = int(
                r["consequents"].apply(lambda s: "Y=1" in s or "Y=0" in s).sum()
            )
            r_fmt = r.copy()
            r_fmt.insert(0, "Matrix_Type", label)
            r_fmt["Antecedents"] = r_fmt["antecedents"].apply(format_itemset)
            r_fmt["Consequents"] = r_fmt["consequents"].apply(format_itemset)
            r_fmt["Support"] = r_fmt["support"].round(4)
            r_fmt["Confidence"] = r_fmt["confidence"].round(4)
            r_fmt["Lift"] = r_fmt["lift"].round(4)
            rules_frames.append(
                r_fmt[["Matrix_Type", "Antecedents", "Consequents", "Support", "Confidence", "Lift"]]
            )

        summary_rows.append(
            {
                "Matrix_Type": label,
                "Min_Support": min_support,
                "Min_Confidence": min_confidence,
                "Frequent_Itemsets": len(fi),
                "Total_Rules": len(r),
                "Rules_With_Y_Consequent": y_rules,
                "Note": (
                    "Không có luật chứa Y do P(Y=1)=56.84% < 65% và P(Y=0)=43.16% < 65% (tính chất đơn điệu Apriori)"
                ),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    rules_65_70 = (
        pd.concat(rules_frames, ignore_index=True)
        if rules_frames
        else pd.DataFrame(columns=["Matrix_Type", "Antecedents", "Consequents", "Support", "Confidence", "Lift"])
    )
    return summary_df, rules_65_70


def mine_target_association_rules(
    basket: pd.DataFrame,
    min_support: float = 0.03,
    min_confidence: float = 0.70,
    min_lift: float = 1.2,
    max_len: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Khai thác luật kết hợp bằng FP-Growth với ngưỡng Confidence >= 70% và Lift > 1.2."""
    fi = fpgrowth(basket, min_support=min_support, use_colnames=True, max_len=max_len)
    rules = association_rules(fi, metric="confidence", min_threshold=min_confidence)
    rules = rules[rules["lift"] > min_lift].copy()

    # Bảng tổng hợp mọi luật đã tìm được dùng cho Data Warehouse (dm_rules_all.csv)
    def _classify_target(cons: frozenset) -> str:
        if cons == frozenset({"Y=1"}):
            return "Y=1"
        if cons == frozenset({"Y=0"}):
            return "Y=0"
        return "khác"

    rules_all = pd.DataFrame(
        {
            "antecedents": rules["antecedents"].apply(format_itemset),
            "consequents": rules["consequents"].apply(format_itemset),
            "support": rules["support"].round(4),
            "confidence": rules["confidence"].round(4),
            "lift": rules["lift"].round(4),
            "rule_target": rules["consequents"].apply(_classify_target),
            "min_support": float(min_support),
        }
    ).sort_values(by=["rule_target", "lift", "confidence"], ascending=[True, False, False]).reset_index(drop=True)

    # Lọc các luật có hệ quả đơn là Y=1 hoặc Y=0
    rules_y1 = rules[rules["consequents"] == frozenset({"Y=1"})].copy()
    rules_y0 = rules[rules["consequents"] == frozenset({"Y=0"})].copy()

    def _clean_top(df_r: pd.DataFrame, target_val: str, top_n: int = 15) -> pd.DataFrame:
        df_r = df_r.sort_values(by=["lift", "confidence", "support"], ascending=False).head(top_n).copy()
        df_r["Antecedents"] = df_r["antecedents"].apply(format_itemset)
        df_r["Consequent"] = f"Y={target_val}"
        df_r["Antecedent_Len"] = df_r["antecedents"].apply(len)
        df_r["Support"] = df_r["support"].round(4)
        df_r["Confidence"] = df_r["confidence"].round(4)
        df_r["Lift"] = df_r["lift"].round(4)
        df_r["Leverage"] = df_r["leverage"].round(4)
        df_r["Conviction"] = df_r["conviction"].replace([np.inf, -np.inf], np.nan).round(4)
        df_r["Practical_Meaning"] = [
            interpret_rule(ant, target_val, c, l)
            for ant, c, l in zip(df_r["Antecedents"], df_r["confidence"], df_r["lift"])
        ]
        cols = [
            "Antecedents",
            "Consequent",
            "Antecedent_Len",
            "Support",
            "Confidence",
            "Lift",
            "Leverage",
            "Conviction",
            "Practical_Meaning",
        ]
        return df_r[cols].reset_index(drop=True)

    top_y1 = _clean_top(rules_y1, "1", top_n=15)
    top_y0 = _clean_top(rules_y0, "0", top_n=15)

    # Tập toàn bộ luật hướng về Y (phục vụ biểu đồ scatter)
    all_target_rules = pd.concat(
        [
            rules_y1.assign(Target="Y=1"),
            rules_y0.assign(Target="Y=0"),
        ],
        ignore_index=True,
    )
    return top_y1, top_y0, all_target_rules, rules_all


def run_customer_clustering(
    df_clean: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Phân cụm khách hàng bằng K-Means trên clean_coupon.csv (12.610 dòng) và đối chiếu Hierarchical Ward."""
    df = df_clean.copy()

    cluster_cols = FREQ_COLS + ["age", "income", "education", "has_children"]
    X_cl = df[cluster_cols].copy()

    # Điền khuyết thiếu bằng mode cho phân cụm khám phá
    for col in FREQ_COLS:
        X_cl[col] = X_cl[col].fillna(X_cl[col].mode().iloc[0])

    for col in FREQ_COLS + ["age", "income", "education"]:
        X_cl[col] = X_cl[col].astype(str).str.strip().map(ORDINAL_MAPPINGS[col]).astype(float)
    X_cl["has_children"] = X_cl["has_children"].astype(float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cl)

    # Đánh giá K-Means với k = 2..8
    eval_rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=15, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels, sample_size=4000, random_state=RANDOM_STATE)
        ch = calinski_harabasz_score(X_scaled, labels)
        eval_rows.append(
            {
                "k": k,
                "Inertia": round(float(km.inertia_), 2),
                "Silhouette_Score": round(float(sil), 4),
                "Calinski_Harabasz": round(float(ch), 2),
            }
        )
    eval_df = pd.DataFrame(eval_rows)

    # Chọn k tối ưu trong đoạn [3..6] để phân khúc hành vi có ý nghĩa kinh doanh sâu
    cand = eval_df[eval_df["k"].between(3, 6)]
    best_k = int(cand.loc[cand["Silhouette_Score"].idxmax(), "k"])

    km_best = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_STATE)
    df["Cluster_KMeans"] = km_best.fit_predict(X_scaled)

    # Đối chiếu bằng Hierarchical Clustering (Ward) trên mẫu phân tầng 3,000 bản ghi để tối ưu RAM & thời gian
    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = rng.choice(len(X_scaled), size=min(3000, len(X_scaled)), replace=False)
    X_sub = X_scaled[sample_idx]
    hier = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
    hier_labels = hier.fit_predict(X_sub)
    ari = adjusted_rand_score(df["Cluster_KMeans"].iloc[sample_idx], hier_labels)
    sil_hier = silhouette_score(X_sub, hier_labels)

    compare_cl = pd.DataFrame(
        [
            {
                "Algorithm": f"K-Means (k={best_k}, full N={len(X_scaled):,})",
                "Silhouette_Score": round(
                    float(silhouette_score(X_scaled, df["Cluster_KMeans"], sample_size=4000, random_state=RANDOM_STATE)),
                    4,
                ),
                "Agreement_ARI_vs_KMeans": 1.0,
            },
            {
                "Algorithm": f"Hierarchical Ward (k={best_k}, sample N={len(X_sub):,})",
                "Silhouette_Score": round(float(sil_hier), 4),
                "Agreement_ARI_vs_KMeans": round(float(ari), 4),
            },
        ]
    )

    # Lập hồ sơ từng cụm (Cluster Profiling) kết hợp tỷ lệ chấp nhận Y=1 (không dùng Y khi phân cụm)
    prof_data = X_cl.copy()
    prof_data["Cluster"] = df["Cluster_KMeans"].values
    prof_data["Y"] = df[TARGET_COL].values

    profile_df = (
        prof_data.groupby("Cluster")
        .agg(
            Count=("Y", "count"),
            Share_Pct=("Y", lambda s: round(len(s) / len(prof_data) * 100, 2)),
            Accept_Rate_Pct=("Y", lambda s: round(s.mean() * 100, 2)),
            Avg_Bar=("Bar", "mean"),
            Avg_CoffeeHouse=("CoffeeHouse", "mean"),
            Avg_CarryAway=("CarryAway", "mean"),
            Avg_RestLow=("RestaurantLessThan20", "mean"),
            Avg_RestMid=("Restaurant20To50", "mean"),
            Avg_Age_Ord=("age", "mean"),
            Avg_Income_Ord=("income", "mean"),
            Avg_Edu_Ord=("education", "mean"),
            Has_Children_Pct=("has_children", lambda s: round(s.mean() * 100, 1)),
        )
        .round(2)
        .reset_index()
    )

    # Trực quan hóa Elbow + Silhouette
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].plot(eval_df["k"], eval_df["Inertia"], marker="o", linewidth=2, color="#2A9D8F")
    axes[0].axvline(best_k, color="crimson", linestyle="--", label=f"k được chọn = {best_k}")
    axes[0].set_title("Phương pháp Elbow (K-Means Inertia)")
    axes[0].set_xlabel("Số cụm (k)")
    axes[0].set_ylabel("Inertia (SSE)")
    axes[0].legend()

    axes[1].plot(eval_df["k"], eval_df["Silhouette_Score"], marker="s", linewidth=2, color="#E76F51")
    axes[1].axvline(best_k, color="crimson", linestyle="--", label=f"k được chọn = {best_k}")
    axes[1].set_title("Chỉ số Silhouette theo số cụm k")
    axes[1].set_xlabel("Số cụm (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()
    save_fig(fig, DM_FIG_DIR / "04_clustering_elbow_silhouette.png")

    # Trực quan hóa PCA 2D các cụm + Dendrogram mẫu
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    palette = sns.color_palette("tab10", best_k)
    for cl in range(best_k):
        mask = df["Cluster_KMeans"].values == cl
        acc = profile_df.loc[profile_df["Cluster"] == cl, "Accept_Rate_Pct"].iloc[0]
        axes[0].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=12,
            alpha=0.55,
            color=palette[cl],
            label=f"Cụm {cl} (n={mask.sum():,}, Y=1: {acc:.1f}%)",
        )
    axes[0].set_title(f"Phân cụm khách hàng K-Means (k={best_k}) trên không gian PCA 2D")
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% phương sai)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% phương sai)")
    axes[0].legend(markerscale=2, fontsize=8.5)

    # Dendrogram cắt nhánh trên mẫu 300 điểm đại diện
    Z = linkage(X_sub[:300], method="ward")
    dendrogram(Z, truncate_mode="lastp", p=20, ax=axes[1], leaf_rotation=45, leaf_font_size=8.5)
    axes[1].set_title("Dendrogram (Hierarchical Ward - 20 nhánh cuối)")
    axes[1].set_xlabel("Kích thước nhánh (Cluster size)")
    axes[1].set_ylabel("Khoảng cách Ward")
    save_fig(fig, DM_FIG_DIR / "05_clustering_pca_dendrogram.png")

    assignments_df = pd.DataFrame(
        {
            "offer_id": df["offer_id"].astype(int).values,
            "cluster_id": df["Cluster_KMeans"].astype(int).values,
            "algorithm": f"KMeans_k{best_k}",
        }
    )

    return eval_df, profile_df, compare_cl, assignments_df


def plot_apriori_fpgrowth(bench_df: pd.DataFrame) -> None:
    """Biểu đồ so sánh thời gian chạy và số lượng tập phổ biến giữa Apriori và FP-Growth."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(bench_df))
    w = 0.35

    axes[0].bar(x - w / 2, bench_df["Apriori_Time_s"], width=w, label="Apriori", color="#E76F51")
    axes[0].bar(x + w / 2, bench_df["FPGrowth_Time_s"], width=w, label="FP-Growth", color="#2A9D8F")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{s:.2f}" for s in bench_df["Min_Support"]])
    axes[0].set_xlabel("Ngưỡng min_support")
    axes[0].set_ylabel("Thời gian thực thi (giây)")
    axes[0].set_title("So sánh thời gian chạy: Apriori vs FP-Growth")
    axes[0].legend()
    for i, row in bench_df.iterrows():
        axes[0].text(i - w / 2, row["Apriori_Time_s"], f"{row['Apriori_Time_s']:.2f}s", ha="center", va="bottom", fontsize=8.5)
        axes[0].text(i + w / 2, row["FPGrowth_Time_s"], f"{row['FPGrowth_Time_s']:.2f}s", ha="center", va="bottom", fontsize=8.5)

    axes[1].plot(
        bench_df["Min_Support"],
        bench_df["FPGrowth_Itemsets"],
        marker="o",
        linewidth=2.2,
        color="#264653",
        label="Số tập phổ biến (Apriori = FP-Growth)",
    )
    axes[1].invert_xaxis()
    axes[1].set_xlabel("Ngưỡng min_support (giảm dần)")
    axes[1].set_ylabel("Số lượng tập phổ biến")
    axes[1].set_title("Số lượng tập phổ biến tìm được theo min_support")
    axes[1].legend()
    for _, row in bench_df.iterrows():
        axes[1].text(
            row["Min_Support"],
            row["FPGrowth_Itemsets"],
            f" {int(row['FPGrowth_Itemsets']):,}",
            ha="left",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    save_fig(fig, DM_FIG_DIR / "01_apriori_vs_fpgrowth_benchmark.png")


def plot_association_rules(top_y1: pd.DataFrame, top_y0: pd.DataFrame, all_target_rules: pd.DataFrame) -> None:
    """Trực quan hóa Top 15 luật cho Y=1, Top 15 luật cho Y=0 và phân bố Support–Confidence–Lift."""
    # Biểu đồ 1: Scatter Support vs Confidence tô màu theo Lift
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for tgt, marker, cmap in [("Y=1", "o", "Greens"), ("Y=0", "^", "Reds")]:
        sub = all_target_rules[all_target_rules["Target"] == tgt]
        sc = ax.scatter(
            sub["support"],
            sub["confidence"],
            c=sub["lift"],
            cmap=cmap,
            marker=marker,
            alpha=0.72,
            edgecolors="black",
            linewidth=0.4,
            s=55,
            label=f"Hệ quả {tgt} (n={len(sub):,})",
        )
    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    ax.set_title("Phân bố các luật kết hợp hướng tới Y=1 và Y=0 (Confidence ≥ 70%, Lift > 1.2)")
    ax.legend()
    save_fig(fig, DM_FIG_DIR / "02_association_rules_scatter.png")

    # Biểu đồ 2: Top 15 luật Y=1 và Top 15 luật Y=0 theo Lift
    fig, axes = plt.subplots(2, 1, figsize=(13, 12.5))
    for ax, df_top, title, color in [
        (axes[0], top_y1, "Top 15 Luật kết hợp dẫn đến CHẤP NHẬN mã giảm giá (Y = 1, Conf ≥ 70%)", "#2A9D8F"),
        (axes[1], top_y0, "Top 15 Luật kết hợp dẫn đến TỪ CHỐI mã giảm giá (Y = 0, Conf ≥ 70%)", "#E76F51"),
    ]:
        plot_df = df_top.iloc[::-1]
        bars = ax.barh(plot_df["Antecedents"], plot_df["Lift"], color=color, alpha=0.88)
        ax.set_xlabel("Lift")
        ax.set_title(title)
        ax.set_xlim(1.0, plot_df["Lift"].max() * 1.18)
        for bar, (_, row) in zip(bars, plot_df.iterrows()):
            ax.text(
                bar.get_width() + 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"Lift={row['Lift']:.2f} | Conf={row['Confidence']*100:.1f}% | Sup={row['Support']*100:.1f}%",
                va="center",
                fontsize=8.2,
            )
    plt.tight_layout()
    save_fig(fig, DM_FIG_DIR / "03_top15_rules_y1_y0.png")


def main() -> None:
    print_section("BƯỚC 2: KHAI THÁC TẬP PHỔ BIẾN, LUẬT KẾT HỢP & PHÂN CỤM KHÁCH HÀNG")
    ensure_output_dirs()
    configure_plot_style()

    df_clean = load_clean_coupon()
    basket = build_transaction_matrix(df_clean)
    print(f"[1] Ma trận giao dịch rời rạc hóa (từ clean_coupon.csv): {basket.shape[0]:,} giao dịch × {basket.shape[1]} mục (items).")

    print("\n[2] So sánh thuật toán Apriori và FP-Growth (bao gồm ngưỡng min_support = 0.65):")
    supports = [0.65, 0.20, 0.15, 0.10]
    bench_df = benchmark_apriori_vs_fpgrowth(basket, supports=supports, max_len=4)
    plot_apriori_fpgrowth(bench_df)

    print("\n[2b] Kiểm chứng thực nghiệm tại ngưỡng min_support = 65% (0.65) và min_confidence = 70% (0.70):")
    high_summary_df, rules_65_70 = run_high_threshold_experiment(
        df_clean, basket, min_support=0.65, min_confidence=0.70
    )
    print(high_summary_df.drop(columns=["Note"]).to_string(index=False))
    if len(rules_65_70) > 0:
        print("\n  Các luật tìm được tại min_support=0.65, min_confidence=0.70 (ma trận nhị phân):")
        print(rules_65_70.to_string(index=False))

    print("\n[3] Khai thác luật kết hợp hướng tới Y=1 và Y=0 (FP-Growth, min_support=0.03, min_confidence=0.70, lift > 1.2):")
    top_y1, top_y0, all_target_rules, rules_all_df = mine_target_association_rules(
        basket, min_support=0.03, min_confidence=0.70, min_lift=1.2, max_len=4
    )
    print(f"  Tổng số luật thỏa Conf >= 70% & Lift > 1.2 (mọi hệ quả): {len(rules_all_df):,}")
    print(f"  Tổng số luật thỏa Conf >= 70% & Lift > 1.2 hướng tới Y=1: {(all_target_rules['Target'] == 'Y=1').sum():,}")
    print(f"  Tổng số luật thỏa Conf >= 70% & Lift > 1.2 hướng tới Y=0: {(all_target_rules['Target'] == 'Y=0').sum():,}")
    print("\n  Top 5 luật tiêu biểu cho Y=1:")
    print(top_y1[["Antecedents", "Support", "Confidence", "Lift"]].head(5).to_string(index=False))
    print("\n  Top 5 luật tiêu biểu cho Y=0:")
    print(top_y0[["Antecedents", "Support", "Confidence", "Lift"]].head(5).to_string(index=False))
    plot_association_rules(top_y1, top_y0, all_target_rules)

    print("\n[4] Phân cụm khách hàng (K-Means & Hierarchical Ward):")
    eval_df, profile_df, compare_cl, cluster_assignments_df = run_customer_clustering(df_clean)
    assert len(cluster_assignments_df) == 12610 and cluster_assignments_df["offer_id"].is_unique
    print("  Đánh giá số cụm k (K-Means):")
    print(eval_df.to_string(index=False))
    print("\n  Hồ sơ các cụm khách hàng (Cluster Profiles):")
    print(profile_df.to_string(index=False))
    print("\n  Đối chiếu K-Means vs Hierarchical Ward:")
    print(compare_cl.to_string(index=False))

    # Lưu toàn bộ kết quả bảng (giữ nguyên các file cũ + xuất thêm 2 file mới cho Warehouse)
    bench_df.to_csv(TABLES_DIR / "dm_apriori_vs_fpgrowth.csv", index=False, encoding="utf-8-sig")
    high_summary_df.to_csv(TABLES_DIR / "dm_minsup65_minconf70_summary.csv", index=False, encoding="utf-8-sig")
    rules_65_70.to_csv(TABLES_DIR / "dm_rules_minsup65_minconf70.csv", index=False, encoding="utf-8-sig")
    top_y1.to_csv(TABLES_DIR / "dm_top15_rules_Y1.csv", index=False, encoding="utf-8-sig")
    top_y0.to_csv(TABLES_DIR / "dm_top15_rules_Y0.csv", index=False, encoding="utf-8-sig")
    profile_df.to_csv(TABLES_DIR / "dm_cluster_profiles.csv", index=False, encoding="utf-8-sig")
    rules_all_df.to_csv(TABLES_DIR / "dm_rules_all.csv", index=False, encoding="utf-8-sig")
    cluster_assignments_df.to_csv(TABLES_DIR / "dm_cluster_assignments.csv", index=False, encoding="utf-8-sig")

    save_dataframe_excel(
        {
            "Apriori_vs_FPGrowth": bench_df,
            "MinSup65_MinConf70_Summary": high_summary_df,
            "Rules_MinSup65_MinConf70": rules_65_70,
            "Top15_Rules_Y1_Conf70": top_y1,
            "Top15_Rules_Y0_Conf70": top_y0,
            "Cluster_K_Eval": eval_df,
            "Cluster_Profiles": profile_df,
            "KMeans_vs_Hierarchical": compare_cl,
        },
        TABLES_DIR / "datamining_rules_and_clustering.xlsx",
    )

    print(f"\n[HOÀN TẤT BƯỚC 2] Đã lưu bảng vào {TABLES_DIR} và 5 biểu đồ vào {DM_FIG_DIR}")


if __name__ == "__main__":
    main()
