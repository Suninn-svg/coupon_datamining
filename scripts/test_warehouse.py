"""Kiểm thử toàn vẹn Data Warehouse (Giai đoạn 5).

Kiểm tra bắt buộc:
- stg_coupon_raw = 12.684, core_coupon_clean = 12.610, fact_coupon_offer = 12.610,
  dim_user_profile = 567, fact_prediction = 12.610, dm_cluster = 12.610, v_offer_wide = 12.610.
- Không có khóa ngoại mồ côi trên mọi mối quan hệ.
- Tỷ lệ accepted tổng khớp tuyệt đối với pandas (`clean_coupon.csv`).
- Không có offer_id trùng lặp ở fact_coupon_offer, fact_prediction, dm_cluster, v_offer_wide.
- Tổng số dòng trong v_calibration == 12.610.
Báo lỗi rõ ràng (AssertionError) nếu bất kỳ tiêu chí nào không đạt.
"""

from pathlib import Path
import sys

from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import load_clean_coupon
from warehouse.db import get_warehouse_engine, get_warehouse_url


def _scalar(conn, sql: str):
    return conn.execute(text(sql)).scalar()


def main() -> None:
    url = get_warehouse_url()
    engine = get_warehouse_engine(url)
    df_clean = load_clean_coupon()
    expected_accept_rate = float(df_clean["Y"].mean())

    expected_counts = {
        "stg_coupon_raw": 12684,
        "core_coupon_clean": 12610,
        "fact_coupon_offer": 12610,
        "dim_user_profile": 567,
        "fact_prediction": 12610,
        "dm_cluster": 12610,
        "v_offer_wide": 12610,
    }

    with engine.connect() as conn:
        # 1. Kiểm tra số lượng dòng
        print(f"=== KIỂM THỬ DATA WAREHOUSE ({url}) ===")
        for tbl, exp in expected_counts.items():
            cnt = int(_scalar(conn, f"SELECT COUNT(*) FROM {tbl}"))
            assert cnt == exp, f"[LỖI] Bảng/View '{tbl}' có {cnt:,} dòng, kỳ vọng {exp:,}."
            print(f"  [OK] {tbl:22s}: {cnt:,} dòng")

        # 2. Kiểm tra không có khóa ngoại mồ côi
        orphan_checks = [
            (
                "fact_coupon_offer.profile_id -> dim_user_profile",
                "SELECT COUNT(*) FROM fact_coupon_offer f LEFT JOIN dim_user_profile u ON f.profile_id = u.profile_id WHERE u.profile_id IS NULL",
            ),
            (
                "fact_coupon_offer.context_id -> dim_context",
                "SELECT COUNT(*) FROM fact_coupon_offer f LEFT JOIN dim_context c ON f.context_id = c.context_id WHERE c.context_id IS NULL",
            ),
            (
                "fact_coupon_offer.coupon_id -> dim_coupon",
                "SELECT COUNT(*) FROM fact_coupon_offer f LEFT JOIN dim_coupon p ON f.coupon_id = p.coupon_id WHERE p.coupon_id IS NULL",
            ),
            (
                "fact_prediction.offer_id -> fact_coupon_offer",
                "SELECT COUNT(*) FROM fact_prediction p LEFT JOIN fact_coupon_offer f ON p.offer_id = f.offer_id WHERE f.offer_id IS NULL",
            ),
            (
                "fact_prediction.model_run_id -> model_run",
                "SELECT COUNT(*) FROM fact_prediction p LEFT JOIN model_run m ON p.model_run_id = m.model_run_id WHERE m.model_run_id IS NULL",
            ),
            (
                "dm_cluster.offer_id -> fact_coupon_offer",
                "SELECT COUNT(*) FROM dm_cluster cl LEFT JOIN fact_coupon_offer f ON cl.offer_id = f.offer_id WHERE f.offer_id IS NULL",
            ),
        ]
        for label, sql in orphan_checks:
            orphans = int(_scalar(conn, sql))
            assert orphans == 0, f"[LỖI] Phát hiện {orphans} khóa ngoại mồ côi ở {label}"
            print(f"  [OK] Không có FK mồ côi: {label}")

        # 3. Kiểm tra không có offer_id trùng lặp
        for tbl in ["fact_coupon_offer", "fact_prediction", "dm_cluster", "v_offer_wide"]:
            dup = int(_scalar(conn, f"SELECT COUNT(*) - COUNT(DISTINCT offer_id) FROM {tbl}"))
            assert dup == 0, f"[LỖI] Phát hiện {dup} offer_id trùng lặp trong {tbl}"
        print("  [OK] Không có offer_id trùng lặp ở fact/prediction/cluster/v_offer_wide")

        # 4. Kiểm tra tỷ lệ accepted tổng khớp pandas
        dw_accept_rate = float(_scalar(conn, "SELECT AVG(CAST(accepted AS DOUBLE PRECISION)) FROM fact_coupon_offer"))
        diff = abs(dw_accept_rate - expected_accept_rate)
        assert diff < 1e-9, f"[LỖI] Tỷ lệ accepted DW ({dw_accept_rate:.8f}) khác pandas ({expected_accept_rate:.8f})"
        print(f"  [OK] Tỷ lệ accepted tổng khớp pandas: DW={dw_accept_rate:.6f} vs Pandas={expected_accept_rate:.6f} (diff={diff:.2e})")

        # 5. Kiểm tra v_calibration và các bảng phân tích phụ trợ
        cal_total = int(_scalar(conn, "SELECT SUM(n_offers) FROM v_calibration"))
        assert cal_total == 12610, f"[LỖI] Tổng n_offers trong v_calibration là {cal_total}, kỳ vọng 12.610"
        n_rules = int(_scalar(conn, "SELECT COUNT(*) FROM dm_rules"))
        n_metrics = int(_scalar(conn, "SELECT COUNT(*) FROM ml_model_metrics"))
        assert n_rules > 0 and n_metrics > 0, "[LỖI] dm_rules hoặc ml_model_metrics trống"
        print(f"  [OK] v_calibration tổng={cal_total:,} | dm_rules={n_rules:,} | ml_model_metrics={n_metrics:,}")

    engine.dispose()
    print("\n=== TEST DATA WAREHOUSE THÀNH CÔNG 100% ===")


if __name__ == "__main__":
    main()
