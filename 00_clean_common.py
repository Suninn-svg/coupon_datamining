"""Giai đoạn 1 — Bước 00: Làm sạch chung dữ liệu gốc thành outputs/processed/clean_coupon.csv.

Tái sử dụng hoàn toàn `clean_raw_dataframe` và `assign_group_ids` từ `preprocessing.py`:
- Loại bỏ 74 dòng trùng lặp hoàn toàn, giữ thứ tự gốc.
- Tính `profile_id` bằng `assign_group_ids` TRƯỚC khi loại bỏ cột `car` (coi NaN là một giá trị).
- Chuẩn hóa tên cột `passanger -> passenger` và bỏ các cột nhiễu/đa cộng tuyến (`car`, `toCoupon_GEQ5min`, `direction_opp`).
- GIỮ NGUYÊN NaN ở 5 cột thói quen (`Bar`, `CoffeeHouse`, `CarryAway`, `RestaurantLessThan20`, `Restaurant20To50`)
  để nhánh ML tự impute độc lập bên trong từng split/fold (chống Data Leakage).
- Bổ sung `offer_id` (1..N), `source_row` (vị trí dòng 1-based đầu tiên trong file gốc),
  và `travel_time_bin` ("5-15min", "15-25min", "25min+").
"""

import numpy as np
import pandas as pd

from config import CLEAN_COUPON_PATH, DROP_COLS_RAW, FREQ_COLS, ensure_output_dirs
from preprocessing import assign_group_ids, clean_raw_dataframe
from utils import load_raw_data, print_section


def compute_travel_time_bin(df: pd.DataFrame) -> pd.Series:
    """Suy ra khoảng thời gian di chuyển từ toCoupon_GEQ15min và toCoupon_GEQ25min."""
    geq25 = df["toCoupon_GEQ25min"].astype(int) == 1
    geq15 = df["toCoupon_GEQ15min"].astype(int) == 1
    return pd.Series(
        np.where(geq25, "25min+", np.where(geq15, "15-25min", "5-15min")),
        index=df.index,
        name="travel_time_bin",
    )


def build_clean_coupon() -> pd.DataFrame:
    df_raw = load_raw_data(fix_column_typos=False)

    # Giữ thứ tự gốc, ghi nhận source_row (1-based) trước khi bỏ dòng trùng lặp
    dedup_mask = ~df_raw.duplicated(keep="first")
    df_dedup = df_raw.loc[dedup_mask].copy()
    source_rows = (df_dedup.index.to_numpy() + 1).astype(int)

    # Tính profile_id TRƯỚC khi bỏ cột car (đúng như 06_a1_group_split.py)
    profile_ids = assign_group_ids(df_dedup).to_numpy(dtype=int)

    # Làm sạch chuẩn bằng clean_raw_dataframe (sửa passanger -> passenger, bỏ car/toCoupon_GEQ5min/direction_opp)
    df_clean = clean_raw_dataframe(df_dedup, drop_duplicates=False)

    # Chuẩn hóa kiểu cột age thành chuỗi sạch (tránh lẫn int/str từ Excel) mà không đụng NaN ở 5 cột thói quen
    df_clean["age"] = df_clean["age"].astype(str).str.strip()

    # Bổ sung khóa và thuộc tính dẫn xuất dễ đọc
    df_clean.insert(0, "offer_id", np.arange(1, len(df_clean) + 1, dtype=int))
    df_clean.insert(1, "source_row", source_rows)
    df_clean.insert(2, "profile_id", profile_ids)
    df_clean["travel_time_bin"] = compute_travel_time_bin(df_clean)

    return df_clean


def main() -> None:
    print_section("GIAI ĐOẠN 1 (00): LÀM SẠCH CHUNG -> outputs/processed/clean_coupon.csv")
    ensure_output_dirs()

    df_clean = build_clean_coupon()
    df_clean.to_csv(CLEAN_COUPON_PATH, index=False, encoding="utf-8-sig")

    # Kiểm tra nghiệm thu tự động
    assert len(df_clean) == 12610, f"Kỳ vọng 12.610 dòng, nhận được {len(df_clean)}"
    assert df_clean["offer_id"].is_unique, "offer_id phải duy nhất"
    assert df_clean["profile_id"].nunique() == 567, f"Kỳ vọng 567 profile_id, nhận {df_clean['profile_id'].nunique()}"
    for forbidden in DROP_COLS_RAW:
        assert forbidden not in df_clean.columns, f"Cột '{forbidden}' đáng lẽ đã bị bỏ"
    miss_habits = {c: int(df_clean[c].isna().sum()) for c in FREQ_COLS}
    assert all(v > 0 for v in miss_habits.values()), f"5 cột thói quen phải giữ NaN, hiện có: {miss_habits}"

    print(f"Đã xuất : {CLEAN_COUPON_PATH}")
    print(f"Kích thước: {len(df_clean):,} dòng × {df_clean.shape[1]} cột")
    print(f"Số profile_id duy nhất: {df_clean['profile_id'].nunique():,}")
    print(f"Số ô NaN được GIỮ NGUYÊN ở 5 cột thói quen: {miss_habits}")
    print(f"Phân bố travel_time_bin: {df_clean['travel_time_bin'].value_counts().to_dict()}")
    print("[HOÀN TẤT GĐ1] Nghiệm thu clean_coupon.csv đạt 100%.")


if __name__ == "__main__":
    main()
