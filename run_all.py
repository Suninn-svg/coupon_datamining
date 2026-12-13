"""Script điều phối chạy trọn bộ quy trình Đồ án Khai thác Dữ liệu (GĐ8).

Thứ tự chuẩn:
00_clean_common → 01 → 02 → 03 → 04 → 06 → 07 → 08 → 09 → 10 → smoke_test
→ 11_export_oof_predictions → 12_build_warehouse → scripts/test_warehouse → 05_generate_word_report
(13_rule_features_experiment chỉ chạy khi config.USE_RULE_FEATURES = True).

Dừng ngay và báo lỗi rõ ràng kèm mã lỗi nếu bất kỳ bước nào thất bại.
"""

import subprocess
import sys
import time

import config


def build_steps() -> list[tuple[str, str]]:
    steps = [
        ("00: Làm sạch chung -> clean_coupon.csv", "00_clean_common.py"),
        ("01: Khám phá dữ liệu (EDA) & Kiểm định chất lượng", "01_eda.py"),
        ("02: Khai thác tập phổ biến, Luật kết hợp & Phân cụm", "02_datamining_rules.py"),
        ("03: Thực nghiệm 5 kịch bản Tiền xử lý dữ liệu", "03_preprocessing_experiments.py"),
        ("04: Huấn luyện & So sánh 10 Mô hình Phân lớp", "04_model_comparison.py"),
        ("06 (A1): Đánh giá Group Split vs Random Split (Khách mới)", "06_a1_group_split.py"),
        ("07 (A3): Báo cáo Train vs Test & Overfit Gap", "07_a3_train_test_gap.py"),
        ("08 (A2): Cross-Validation 5-Fold toàn bộ Pipeline", "08_a2_cross_validation.py"),
        ("09 (B1 & B2): Tinh chỉnh siêu tham số (GroupKFold) & Phân tích ngưỡng", "09_b1_b2_tuning_threshold.py"),
        ("10 (C2 & C3): Đóng gói final_model.joblib & model_schema.json", "10_c2_package_final_model.py"),
        ("Smoke Test: Kiểm thử mô hình đóng gói (sai khác < 1e-6)", "scripts/smoke_test.py"),
        ("11 (GĐ4): Xuất dự đoán Out-of-Fold (GroupKFold 5-fold)", "11_export_oof_predictions.py"),
        ("12 (GĐ5): Xây dựng Data Warehouse (DuckDB / PostgreSQL)", "12_build_warehouse.py"),
        ("DW Test: Kiểm thử toàn vẹn Data Warehouse", "scripts/test_warehouse.py"),
        ("05 (E): Xuất báo cáo Word (.docx) hoàn chỉnh", "05_generate_word_report.py"),
    ]
    if config.USE_RULE_FEATURES:
        # Chạy thực nghiệm GĐ3 ngay sau bước 08 nếu cờ USE_RULE_FEATURES được bật True
        insert_pos = next(i for i, (_, s) in enumerate(steps) if s == "09_b1_b2_tuning_threshold.py")
        steps.insert(
            insert_pos,
            ("13 (GĐ3): Thực nghiệm đặc trưng từ luật kết hợp (S5 vs S3)", "13_rule_features_experiment.py"),
        )
    return steps


def main() -> None:
    steps = build_steps()
    t_start = time.perf_counter()
    for idx, (label, script) in enumerate(steps, start=1):
        print(f"\n{'#' * 78}\n# [{idx}/{len(steps)}] ĐANG CHẠY: {label} ({script})\n{'#' * 78}", flush=True)
        t0 = time.perf_counter()
        result = subprocess.run([sys.executable, "-u", script], check=False)
        elapsed = time.perf_counter() - t0
        if result.returncode != 0:
            print(
                f"\n[THẤT BẠI] Bước [{idx}/{len(steps)}] ({script}) dừng với mã lỗi {result.returncode} "
                f"sau {elapsed:.1f}s. Pipeline đã dừng lại để tránh lan truyền lỗi.",
                file=sys.stderr,
                flush=True,
            )
            sys.exit(result.returncode)
        print(f"[OK] Hoàn tất {script} trong {elapsed:.1f}s.", flush=True)

    total = time.perf_counter() - t_start
    print(f"\n{'=' * 78}\nHOÀN TẤT TOÀN BỘ {len(steps)} BƯỚC PIPELINE TRONG {total:.1f} GIÂY!\n{'=' * 78}", flush=True)


if __name__ == "__main__":
    main()
