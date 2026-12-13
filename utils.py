"""Các hàm tiện ích dùng chung cho đọc/ghi dữ liệu và trực quan hóa."""

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import (
    CLEAN_COUPON_PATH,
    FREQ_COLS,
    PREPROCESSED_DATA_PATH,
    PREPROCESSED_TEST_SHEET,
    PREPROCESSED_TRAIN_SHEET,
    RAW_DATA_PATH,
    RAW_SHEET_NAME,
    ensure_output_dirs,
)


def configure_plot_style() -> None:
    """Thiết lập phong cách biểu đồ sắc nét, đồng nhất cho báo cáo."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
        }
    )


def load_raw_data(fix_column_typos: bool = False) -> pd.DataFrame:
    """Đọc dữ liệu gốc từ sheet 'in' của file Excel."""
    df = pd.read_excel(RAW_DATA_PATH, sheet_name=RAW_SHEET_NAME, engine="openpyxl")
    if fix_column_typos and "passanger" in df.columns:
        df = df.rename(columns={"passanger": "passenger"})
    return df


def load_preprocessed_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc hai sheet Train và Test từ file Du_Lieu_Sau_Khi_PreProcess.xlsx."""
    df_train = pd.read_excel(
        PREPROCESSED_DATA_PATH, sheet_name=PREPROCESSED_TRAIN_SHEET, engine="openpyxl"
    )
    df_test = pd.read_excel(
        PREPROCESSED_DATA_PATH, sheet_name=PREPROCESSED_TEST_SHEET, engine="openpyxl"
    )
    return df_train, df_test


def load_clean_coupon() -> pd.DataFrame:
    """Đọc bảng làm sạch chung outputs/processed/clean_coupon.csv (giữ NaN ở 5 cột thói quen)."""
    if not CLEAN_COUPON_PATH.exists():
        raise FileNotFoundError(
            f"Chưa tìm thấy {CLEAN_COUPON_PATH}. Hãy chạy 00_clean_common.py trước."
        )
    return pd.read_csv(CLEAN_COUPON_PATH, encoding="utf-8-sig", keep_default_na=True)


def label_missing_as_unknown(df: pd.DataFrame) -> pd.DataFrame:
    """Đổi giá trị khuyết thiếu (NaN) ở 5 cột thói quen thành 'Unknown' cho warehouse và khai thác luật."""
    out = df.copy()
    for col in FREQ_COLS:
        if col in out.columns:
            out[col] = out[col].where(out[col].notna(), "Unknown").astype(str).str.strip()
            out.loc[out[col] == "", col] = "Unknown"
    return out


def save_dataframe_excel(sheets: Dict[str, pd.DataFrame], path: Path) -> None:
    """Lưu nhiều DataFrame vào một file Excel nhiều sheet kèm tự động căn độ rộng cột."""
    ensure_output_dirs()
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            safe_name = sheet_name[:31]
            df.to_excel(writer, sheet_name=safe_name, index=False)
            ws = writer.sheets[safe_name]
            for idx, col in enumerate(df.columns, start=1):
                col_series = df[col].astype(str)
                max_len = max(col_series.map(len).max() if len(col_series) else 0, len(str(col)))
                ws.column_dimensions[ws.cell(row=1, column=idx).column_letter].width = min(
                    max_len + 3, 48
                )


def save_fig(fig: plt.Figure, path: Path) -> None:
    """Lưu biểu đồ và giải phóng bộ nhớ."""
    ensure_output_dirs()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def print_section(title: str) -> None:
    """In tiêu đề phần rõ ràng trên console."""
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")
