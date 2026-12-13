"""Bước 1: Khám phá dữ liệu (EDA) & Kiểm tra chất lượng dữ liệu đầu vào.

Đọc đồng thời:
- in-vehicle-coupon-recommendation.xlsx (sheet 'in')
- Du_Lieu_Sau_Khi_PreProcess.xlsx (sheet 'Train' và 'Test')

Xuất toàn bộ bảng thống kê ra outputs/tables/ và biểu đồ ra outputs/figures/eda/.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    EDA_FIG_DIR,
    FREQ_COLS,
    FREQ_ORDER,
    TABLES_DIR,
    TARGET_COL,
    ensure_output_dirs,
)
from utils import (
    configure_plot_style,
    load_preprocessed_data,
    load_raw_data,
    print_section,
    save_dataframe_excel,
    save_fig,
)


def summarize_datasets(
    df_raw: pd.DataFrame, df_train: pd.DataFrame, df_test: pd.DataFrame
) -> pd.DataFrame:
    """Tổng hợp quy mô, số giá trị thiếu, trùng lặp và tỷ lệ nhãn Y của các tập dữ liệu."""
    rows = []
    for name, df in [
        ("Raw (in-vehicle-coupon-recommendation)", df_raw),
        ("Preprocessed - Train", df_train),
        ("Preprocessed - Test", df_test),
        ("Preprocessed - Total (Train+Test)", pd.concat([df_train, df_test], ignore_index=True)),
    ]:
        y_counts = df[TARGET_COL].value_counts()
        n = len(df)
        rows.append(
            {
                "Dataset": name,
                "Rows": n,
                "Columns": df.shape[1],
                "Total_Missing_Cells": int(df.isna().sum().sum()),
                "Columns_With_Missing": int((df.isna().sum() > 0).sum()),
                "Exact_Duplicate_Rows": int(df.duplicated().sum()),
                "Y_0_Count": int(y_counts.get(0, 0)),
                "Y_1_Count": int(y_counts.get(1, 0)),
                "Y_0_Pct": round(y_counts.get(0, 0) / n * 100, 2),
                "Y_1_Pct": round(y_counts.get(1, 0) / n * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def missing_and_column_audit(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Kiểm tra chi tiết từng cột trong dữ liệu gốc: kiểu dữ liệu, thiếu, số giá trị duy nhất, vấn đề."""
    records = []
    n = len(df_raw)
    for col in df_raw.columns:
        miss = int(df_raw[col].isna().sum())
        nunique = int(df_raw[col].nunique(dropna=True))
        top_val = df_raw[col].mode(dropna=True).iloc[0] if nunique > 0 else None
        note = []
        if miss / n > 0.9:
            note.append("Thiếu >90% -> nên loại bỏ")
        elif miss > 0:
            note.append("Cần điền khuyết thiếu (Impute)")
        if nunique <= 1:
            note.append("Cột hằng số -> không mang thông tin")
        if col == "passanger":
            note.append("Lỗi chính tả tên cột (passanger -> passenger)")
        if col == "direction_opp":
            note.append("Đa cộng tuyến hoàn hảo với direction_same")
        records.append(
            {
                "Column": col,
                "Dtype": str(df_raw[col].dtype),
                "Non_Null": n - miss,
                "Missing_Count": miss,
                "Missing_Pct": round(miss / n * 100, 2),
                "Unique_Values": nunique,
                "Mode_Value": str(top_val),
                "Audit_Note": "; ".join(note) if note else "Hợp lệ",
            }
        )
    return pd.DataFrame(records).sort_values(
        by=["Missing_Count", "Column"], ascending=[False, True]
    ).reset_index(drop=True)


def acceptance_rate_table(df_raw: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Tính số lượng mẫu và tỷ lệ chấp nhận coupon (Y=1) theo từng giá trị của các cột phân loại."""
    frames = []
    for col in group_cols:
        grp = (
            df_raw.assign(**{col: df_raw[col].fillna("Missing").astype(str)})
            .groupby(col)[TARGET_COL]
            .agg(Total="count", Accepted="sum", Accept_Rate="mean")
            .reset_index()
            .rename(columns={col: "Category"})
        )
        grp.insert(0, "Feature", col)
        grp["Accept_Rate_Pct"] = (grp["Accept_Rate"] * 100).round(2)
        frames.append(grp.drop(columns=["Accept_Rate"]))
    return pd.concat(frames, ignore_index=True)


def plot_target_distribution(df_raw: pd.DataFrame, df_train: pd.DataFrame, df_test: pd.DataFrame) -> None:
    """Biểu đồ phân bố nhãn Y trên dữ liệu gốc và Train/Test đã tiền xử lý."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)
    datasets = [
        ("Dữ liệu gốc (Raw: 12,684)", df_raw),
        ("Preprocessed - Train (10,088)", df_train),
        ("Preprocessed - Test (2,522)", df_test),
    ]
    palette = ["#E07A5F", "#3D405B"]
    for ax, (title, df) in zip(axes, datasets):
        counts = df[TARGET_COL].value_counts().sort_index()
        pcts = counts / len(df) * 100
        bars = ax.bar(["Từ chối (Y=0)", "Chấp nhận (Y=1)"], counts.values, color=palette, width=0.55)
        ax.set_title(title, fontsize=11.5)
        ax.set_ylabel("Số lượng mẫu")
        ax.set_ylim(0, counts.max() * 1.18)
        for bar, cnt, pct in zip(bars, counts.values, pcts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + counts.max() * 0.02,
                f"{cnt:,}\n({pct:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
    fig.suptitle("Phân bố biến mục tiêu Y trên các tập dữ liệu đầu vào", fontsize=14, fontweight="bold", y=1.03)
    save_fig(fig, EDA_FIG_DIR / "01_target_distribution.png")


def plot_missing_values(audit_df: pd.DataFrame) -> None:
    """Biểu đồ tỷ lệ giá trị khuyết thiếu ở dữ liệu gốc."""
    miss_df = audit_df[audit_df["Missing_Count"] > 0].sort_values("Missing_Pct", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#457B9D" if pct < 50 else "#E63946" for pct in miss_df["Missing_Pct"]]
    bars = ax.barh(miss_df["Column"], miss_df["Missing_Pct"], color=colors)
    ax.set_xlabel("Tỷ lệ khuyết thiếu (%)")
    ax.set_title("Các cột có giá trị khuyết thiếu trong dữ liệu gốc (N = 12,684)")
    ax.set_xlim(0, 115)
    for bar, (_, row) in zip(bars, miss_df.iterrows()):
        ax.text(
            bar.get_width() + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{row['Missing_Count']:,} ({row['Missing_Pct']:.2f}%)",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    save_fig(fig, EDA_FIG_DIR / "02_missing_values.png")


def plot_coupon_and_expiration(df_raw: pd.DataFrame) -> None:
    """Biểu đồ tỷ lệ chấp nhận coupon theo loại mã giảm giá và thời hạn hiệu lực."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Subplot 1: Theo loại coupon
    c_grp = (
        df_raw.groupby("coupon")[TARGET_COL]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=True)
    )
    bars = axes[0].barh(c_grp.index, c_grp["mean"] * 100, color=sns.color_palette("viridis", len(c_grp)))
    axes[0].axvline(df_raw[TARGET_COL].mean() * 100, color="crimson", linestyle="--", label="Trung bình chung (56.8%)")
    axes[0].set_xlim(0, 90)
    axes[0].set_xlabel("Tỷ lệ chấp nhận Y=1 (%)")
    axes[0].set_title("Tỷ lệ chấp nhận theo loại Coupon")
    axes[0].legend(loc="lower right")
    for bar, (idx, row) in zip(bars, c_grp.iterrows()):
        axes[0].text(
            bar.get_width() + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{row['mean']*100:.1f}% (n={int(row['count']):,})",
            va="center",
            fontsize=9,
        )

    # Subplot 2: Heatmap Coupon × Expiration
    piv = df_raw.pivot_table(index="coupon", columns="expiration", values=TARGET_COL, aggfunc="mean") * 100
    piv = piv.loc[c_grp.index[::-1], ["2h", "1d"]]
    sns.heatmap(
        piv,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        ax=axes[1],
        cbar_kws={"label": "Tỷ lệ chấp nhận (%)"},
        linewidths=0.6,
    )
    axes[1].set_title("Tỷ lệ chấp nhận (%) theo Coupon × Thời hạn (Expiration)")
    axes[1].set_xlabel("Thời hạn hiệu lực")
    axes[1].set_ylabel("")
    save_fig(fig, EDA_FIG_DIR / "03_coupon_expiration_acceptance.png")


def plot_context_acceptance(df_raw: pd.DataFrame) -> None:
    """Biểu đồ tỷ lệ chấp nhận theo ngữ cảnh di chuyển: điểm đến, người đi cùng, khung giờ, thời tiết."""
    context_cols = [
        ("destination", "Điểm đến (Destination)"),
        ("passanger", "Người đi cùng (Passenger)"),
        ("time", "Khung giờ (Time)"),
        ("weather", "Thời tiết (Weather)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
    overall = df_raw[TARGET_COL].mean() * 100
    for ax, (col, title) in zip(axes.flat, context_cols):
        grp = df_raw.groupby(col)[TARGET_COL].agg(["count", "mean"]).sort_values("mean", ascending=False)
        bars = ax.bar(grp.index.astype(str), grp["mean"] * 100, color=sns.color_palette("Set2", len(grp)))
        ax.axhline(overall, color="crimson", linestyle="--", linewidth=1.2, label=f"TB chung ({overall:.1f}%)")
        ax.set_title(title)
        ax.set_ylabel("Tỷ lệ chấp nhận Y=1 (%)")
        ax.set_ylim(0, 88)
        ax.legend(loc="upper right", fontsize=8.5)
        for bar, (_, row) in zip(bars, grp.iterrows()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{row['mean']*100:.1f}%\n(n={int(row['count']):,})",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    fig.suptitle("Tỷ lệ chấp nhận mã giảm giá theo ngữ cảnh chuyến đi", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig(fig, EDA_FIG_DIR / "04_context_acceptance_rates.png")


def plot_habit_coupon_interaction(df_raw: pd.DataFrame) -> None:
    """Biểu đồ chứng minh sự tương tác mạnh giữa loại Coupon và tần suất thói quen tương ứng."""
    pairs = [
        ("Bar", "Bar"),
        ("Coffee House", "CoffeeHouse"),
        ("Carry out & Take away", "CarryAway"),
        ("Restaurant(<20)", "RestaurantLessThan20"),
        ("Restaurant(20-50)", "Restaurant20To50"),
    ]
    matrix = pd.DataFrame(index=[p[0] for p in pairs], columns=FREQ_ORDER, dtype=float)
    for coupon_val, freq_col in pairs:
        sub = df_raw[df_raw["coupon"] == coupon_val]
        rates = sub.groupby(freq_col)[TARGET_COL].mean() * 100
        for f in FREQ_ORDER:
            matrix.loc[coupon_val, f] = rates.get(f, np.nan)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.heatmap(
        matrix.astype(float),
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        vmin=20,
        vmax=90,
        ax=ax,
        linewidths=0.6,
        cbar_kws={"label": "Tỷ lệ chấp nhận Y=1 (%)"},
    )
    ax.set_title("Tỷ lệ chấp nhận (%) khi khớp Loại Coupon với Tần suất đi địa điểm tương ứng")
    ax.set_xlabel("Tần suất ghé thăm địa điểm tương ứng mỗi tháng")
    ax.set_ylabel("Loại Coupon được phát")
    save_fig(fig, EDA_FIG_DIR / "05_coupon_habit_interaction_heatmap.png")


def main() -> None:
    print_section("BƯỚC 1: KHÁM PHÁ DỮ LIỆU (EDA) & KIỂM TRA ĐẦU VÀO")
    ensure_output_dirs()
    configure_plot_style()

    df_raw = load_raw_data(fix_column_typos=False)
    df_train, df_test = load_preprocessed_data()

    # 1. Tổng quan các tập dữ liệu
    summary_df = summarize_datasets(df_raw, df_train, df_test)
    print("\n[1] Tổng quan các tập dữ liệu:")
    print(summary_df.to_string(index=False))

    # 2. Kiểm tra cột & khuyết thiếu
    audit_df = missing_and_column_audit(df_raw)
    print("\n[2] Các cột có giá trị khuyết thiếu hoặc vấn đề chất lượng:")
    print(audit_df[audit_df["Audit_Note"] != "Hợp lệ"].to_string(index=False))

    # 3. Kiểm tra trùng lặp và tính đa cộng tuyến
    n_dups_raw = int(df_raw.duplicated().sum())
    same_opp_check = int(((df_raw["direction_same"] + df_raw["direction_opp"]) == 1).all())
    print(f"\n[3] Số bản ghi trùng lặp hoàn toàn ở file gốc: {n_dups_raw} "
          f"(12,684 - {n_dups_raw} = {len(df_raw) - n_dups_raw} == {len(df_train) + len(df_test)} dòng ở file PreProcess)")
    print(f"    Kiểm tra direction_same + direction_opp == 1 trên mọi dòng: {bool(same_opp_check)}")
    print(f"    Kiểm tra cột hằng số toCoupon_GEQ5min unique values: {df_raw['toCoupon_GEQ5min'].unique().tolist()}")

    # 4. Bảng tỷ lệ chấp nhận theo đặc trưng chính
    key_features = [
        "coupon",
        "expiration",
        "destination",
        "passanger",
        "time",
        "weather",
        "temperature",
        "direction_same",
        "toCoupon_GEQ15min",
        "toCoupon_GEQ25min",
        "gender",
        "age",
        "maritalStatus",
        "has_children",
        "education",
        "income",
    ] + FREQ_COLS
    accept_df = acceptance_rate_table(df_raw, key_features)

    # 5. Xuất bảng kết quả
    summary_df.to_csv(TABLES_DIR / "eda_dataset_summary.csv", index=False, encoding="utf-8-sig")
    audit_df.to_csv(TABLES_DIR / "eda_column_audit.csv", index=False, encoding="utf-8-sig")
    accept_df.to_csv(TABLES_DIR / "eda_acceptance_by_feature.csv", index=False, encoding="utf-8-sig")

    save_dataframe_excel(
        {
            "Dataset_Summary": summary_df,
            "Column_Audit": audit_df,
            "Acceptance_By_Feature": accept_df,
        },
        TABLES_DIR / "eda_summary.xlsx",
    )

    # 6. Vẽ & lưu biểu đồ EDA
    plot_target_distribution(df_raw, df_train, df_test)
    plot_missing_values(audit_df)
    plot_coupon_and_expiration(df_raw)
    plot_context_acceptance(df_raw)
    plot_habit_coupon_interaction(df_raw)

    print(f"\n[HOÀN TẤT BƯỚC 1] Đã lưu bảng vào {TABLES_DIR} và 5 biểu đồ vào {EDA_FIG_DIR}")


if __name__ == "__main__":
    main()
