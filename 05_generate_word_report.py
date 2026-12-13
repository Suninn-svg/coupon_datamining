"""Bước 5: Tạo báo cáo Word (.docx) hoàn chỉnh tổng hợp toàn bộ quy trình và kết quả đồ án.

Đọc trực tiếp các bảng số liệu từ outputs/tables/ và nhúng toàn bộ 17 biểu đồ từ outputs/figures/
vào file: docs/Bao_Cao_Do_An_Khai_Thac_Du_Lieu.docx
"""

from pathlib import Path
import json

import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

from config import (
    DM_FIG_DIR,
    EDA_FIG_DIR,
    MODEL_FIG_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    TABLES_DIR,
)

DOCS_DIR = PROJECT_ROOT / "docs"
REPORT_PATH = DOCS_DIR / "Bao_Cao_Do_An_Khai_Thac_Du_Lieu.docx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
TEAL = RGBColor(0x2A, 0x6F, 0x6B)
DARK_GRAY = RGBColor(0x33, 0x33, 0x33)
MUTED = RGBColor(0x55, 0x55, 0x55)


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=60, bottom=60, left=90, right=90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="B8C4D4") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def configure_document(doc: Document) -> None:
    for section in doc.sections:
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(2.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11.5)
    normal.font.color.rgb = DARK_GRAY
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.18


def add_heading_1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(15)
    run.font.bold = True
    run.font.color.rgb = NAVY
    # Đường kẻ mảnh dưới Heading 1
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="1B365D"/></w:pBdr>')
    pPr.append(pBdr)


def add_heading_2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(13)
    run.font.bold = True
    run.font.color.rgb = TEAL


def add_heading_3(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(11.5)
    run.font.bold = True
    run.font.color.rgb = NAVY


def add_para(doc: Document, text: str, bold_prefix: str = "", italic: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(11.5)
        rb.font.bold = True
        rb.font.color.rgb = DARK_GRAY
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    r.font.italic = italic
    r.font.color.rgb = DARK_GRAY


def add_bullet(doc: Document, text: str, bold_prefix: str = "") -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(3)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(11)
        rb.font.bold = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)


def add_callout_box(doc: Document, title: str, body: str, fill_hex: str = "EEF4FA") -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, fill_hex)
    set_cell_margins(cell, top=100, bottom=100, left=140, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:left w:val="single" w:sz="24" w:space="0" w:color="1B365D"/>'
            f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
            f"</w:tcBorders>"
        )
    )
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    rt = p.add_run(title + "\n")
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(11)
    rt.font.bold = True
    rt.font.color.rgb = NAVY
    rb = p.add_run(body)
    rb.font.name = "Times New Roman"
    rb.font.size = Pt(10.5)
    rb.font.color.rgb = DARK_GRAY
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(2)


def add_code_block(doc: Document, code_text: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, "F5F7FA")
    set_cell_margins(cell, top=80, bottom=80, left=120, right=120)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.05
    r = p.add_run(code_text.strip())
    r.font.name = "Consolas"
    r.font.size = Pt(9.2)
    r.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(2)


def add_df_table(
    doc: Document,
    df: pd.DataFrame,
    caption: str = "",
    font_size: float = 9.0,
    col_widths: list[float] | None = None,
) -> None:
    if caption:
        pc = doc.add_paragraph()
        pc.paragraph_format.space_before = Pt(6)
        pc.paragraph_format.space_after = Pt(3)
        pc.paragraph_format.keep_with_next = True
        rc = pc.add_run(caption)
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(10.5)
        rc.font.bold = True
        rc.font.italic = True
        rc.font.color.rgb = NAVY

    table = doc.add_table(rows=len(df) + 1, cols=len(df.columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    # Header
    hdr_row = table.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    for j, col in enumerate(df.columns):
        cell = hdr_row.cells[j]
        set_cell_shading(cell, "1B365D")
        set_cell_margins(cell, top=65, bottom=65, left=70, right=70)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(col))
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Body rows
    for i, (_, row) in enumerate(df.iterrows()):
        tr = table.rows[i + 1]
        bg = "F7FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            cell = tr.cells[j]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=50, bottom=50, left=70, right=70)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            s_val = "" if pd.isna(val) else str(val)
            # Căn phải cho số, căn trái cho chuỗi
            is_num = isinstance(val, (int, float)) and not isinstance(val, bool)
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if is_num else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(s_val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.color.rgb = DARK_GRAY

    if col_widths:
        for row in table.rows:
            for j, w in enumerate(col_widths):
                row.cells[j].width = Inches(w)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(2)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.1) -> None:
    if not img_path.exists():
        add_para(doc, f"[Thiếu hình ảnh: {img_path}]", italic=True)
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(10)
    rc.font.italic = True
    rc.font.color.rgb = MUTED


def build_cover_page(doc: Document) -> None:
    for _ in range(3):
        doc.add_paragraph()

    p0 = doc.add_paragraph()
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r0 = p0.add_run("BÁO CÁO ĐỒ ÁN MÔN HỌC: KHAI THÁC DỮ LIỆU (DATA MINING)")
    r0.font.name = "Times New Roman"
    r0.font.size = Pt(14)
    r0.font.bold = True
    r0.font.color.rgb = TEAL

    p1 = doc.add_paragraph()
    p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p1.paragraph_format.space_before = Pt(16)
    p1.paragraph_format.space_after = Pt(10)
    r1 = p1.add_run("DỰ ĐOÁN KHẢ NĂNG CHẤP NHẬN MÃ GIẢM GIÁ TRÊN XE\n(IN-VEHICLE COUPON RECOMMENDATION)")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(20)
    r1.font.bold = True
    r1.font.color.rgb = NAVY

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_after = Pt(24)
    r2 = p2.add_run(
        "Quy trình toàn diện: Khám phá dữ liệu (EDA) • Khai thác tập phổ biến & Luật kết hợp (Apriori, FP-Growth) • "
        "Phân cụm khách hàng (K-Means, Hierarchical) • Thực nghiệm 5 kịch bản Tiền xử lý chống Data Leakage • "
        "So sánh chéo 10 Mô hình Phân lớp & Đóng gói Mô hình"
    )
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(11.5)
    r2.font.italic = True
    r2.font.color.rgb = MUTED

    meta = pd.DataFrame(
        [
            ["Bài toán", "Phân lớp nhị phân dự đoán khách hàng sử dụng mã giảm giá (Y = 1: Chấp nhận, Y = 0: Từ chối)"],
            ["Dữ liệu đầu vào", "in-vehicle-coupon-recommendation.xlsx (12.684 × 26) & Du_Lieu_Sau_Khi_PreProcess.xlsx (Train 10.088, Test 2.522 × 88)"],
            ["Ngưỡng Luật kết hợp", "Kiểm chứng min_support = 65%, min_confidence = 70%; lọc Top 15 luật Y=1 & Y=0 đạt Confidence ≥ 70%, Lift > 1.2"],
            ["Kịch bản tiền xử lý", "5 kịch bản chống Data Leakage (S1 Baseline, S2 Clean+Ord+Scale, S3 FE+Selection, S3b FE+PCA, S4 SMOTE) + đối chiếu Class Weight"],
            ["Mô hình phân lớp", "10 mô hình (Logistic, KNN, Naive Bayes, Decision Tree, RF, Extra Trees, XGBoost, LightGBM, CatBoost, MLP)"],
            ["Môi trường thực thi", "Python 3.13.7 • scikit-learn, XGBoost, LightGBM, CatBoost, imbalanced-learn, mlxtend, joblib"],
        ],
        columns=["Hạng mục", "Nội dung triển khai"],
    )
    add_df_table(doc, meta, font_size=10.0, col_widths=[1.8, 4.7])

    doc.add_page_break()


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    doc = Document()
    configure_document(doc)

    # Đọc toàn bộ bảng số liệu thực tế từ outputs/tables/
    eda_summary = pd.read_csv(TABLES_DIR / "eda_dataset_summary.csv")
    eda_audit = pd.read_csv(TABLES_DIR / "eda_column_audit.csv")
    eda_accept = pd.read_csv(TABLES_DIR / "eda_acceptance_by_feature.csv")

    dm_bench = pd.read_csv(TABLES_DIR / "dm_apriori_vs_fpgrowth.csv")
    dm_65_sum = pd.read_csv(TABLES_DIR / "dm_minsup65_minconf70_summary.csv")
    dm_65_rules = pd.read_csv(TABLES_DIR / "dm_rules_minsup65_minconf70.csv")
    dm_top_y1 = pd.read_csv(TABLES_DIR / "dm_top15_rules_Y1.csv")
    dm_top_y0 = pd.read_csv(TABLES_DIR / "dm_top15_rules_Y0.csv")
    dm_clusters = pd.read_csv(TABLES_DIR / "dm_cluster_profiles.csv")

    prep_sum = pd.read_csv(TABLES_DIR / "preprocessing_scenarios_summary.csv")
    fs_scores = pd.read_csv(TABLES_DIR / "s3_feature_selection_scores.csv")

    model_full = pd.read_csv(TABLES_DIR / "model_comparison_full.csv")
    sc_summary = pd.read_csv(TABLES_DIR / "scenario_summary.csv")
    imb_df = pd.read_csv(TABLES_DIR / "imbalance_comparison.csv")
    saved_idx = pd.read_csv(TABLES_DIR / "saved_models_index.csv")

    # Đọc bảng thực nghiệm nâng cao (Nhóm A, B, C)
    grp_comp = pd.read_csv(TABLES_DIR / "group_split_comparison.csv")
    gap_df = pd.read_csv(TABLES_DIR / "model_comparison_train_test_gap.csv")
    cv_sc_comp = pd.read_csv(TABLES_DIR / "cv_scenario_comparison.csv")
    cv_holdout = pd.read_csv(TABLES_DIR / "cv_final_holdout_report.csv")
    tune_df = pd.read_csv(TABLES_DIR / "hyperparameter_tuning.csv")
    with open(MODELS_DIR / "tuned_selection.json", "r", encoding="utf-8") as f:
        tuned_sel = json.load(f)
    with open(MODELS_DIR / "model_schema.json", "r", encoding="utf-8") as f:
        model_schema = json.load(f)

    # ======================================================================
    # TRANG BÌA
    # ======================================================================
    build_cover_page(doc)

    # ======================================================================
    # CHƯƠNG 1: TỔNG QUAN & KIẾN TRÚC HỆ THỐNG
    # ======================================================================
    add_heading_1(doc, "CHƯƠNG 1. TỔNG QUAN BÀI TOÁN VÀ KIẾN TRÚC THỰC HIỆN")

    add_heading_2(doc, "1.1. Mục tiêu bài toán")
    add_para(
        doc,
        "Bài toán đặt ra là xây dựng quy trình Khai thác dữ liệu (Data Mining) hoàn chỉnh nhằm dự đoán khả năng "
        "một tài xế/khách hàng đang di chuyển trên xe có chấp nhận mã giảm giá (coupon) được gợi ý hay không "
        "(biến mục tiêu nhị phân Y: 1 = Chấp nhận, 0 = Từ chối). Bên cạnh mục tiêu dự báo chính xác bằng các mô hình "
        "học máy phân lớp, đồ án còn khai thác tri thức mô tả thông qua tập phổ biến, luật kết hợp và phân cụm hành vi "
        "nhằm đưa ra khuyến nghị phân phối coupon hiệu quả trong thực tiễn.",
    )

    add_heading_2(doc, "1.2. Kiến trúc mã nguồn phân module")
    add_para(
        doc,
        "Toàn bộ mã nguồn Python được thiết kế sạch, tách biệt rõ trách nhiệm từng bước, sử dụng cố định hạt giống ngẫu nhiên "
        "RANDOM_STATE = 42 để đảm bảo khả năng tái lập hoàn toàn:",
    )
    arch_df = pd.DataFrame(
        [
            ["config.py", "Khai báo đường dẫn dữ liệu, thư mục đầu ra, danh sách cột, thứ tự mã hóa Ordinal và hằng số chung."],
            ["utils.py", "Các hàm đọc file Excel, chuẩn hóa định dạng biểu đồ (300 DPI) và xuất báo cáo Excel nhiều sheet."],
            ["preprocessing.py", "Module tiền xử lý dùng chung (C1): sửa passanger→passenger, group_id, Ordinal/OHE/Scale, Domain Features, CouponFeatureTransformer và CouponPredictor."],
            ["01_eda.py", "Bước 1: Khám phá dữ liệu (EDA), thống kê tỷ lệ Y, kiểm định khuyết thiếu, trùng lặp và đa cộng tuyến."],
            ["02_datamining_rules.py", "Bước 2: So sánh Apriori vs FP-Growth, kiểm chứng ngưỡng 65%/70%, trích xuất Top 15 luật Y=1 & Y=0 (Conf ≥ 70%), phân cụm K-Means & Hierarchical."],
            ["03_preprocessing_experiments.py", "Bước 3: Xây dựng 5 kịch bản tiền xử lý chống Data Leakage (fit chỉ trên Train) và lưu bộ biến đổi preprocessors.joblib."],
            ["04_model_comparison.py", "Bước 4: Huấn luyện chéo 5 Kịch bản × 10 Mô hình (50 tổ hợp) + đối chứng Class Weight, lưu mô hình (.joblib) đường dẫn tương đối."],
            ["06_a1_group_split.py", "Nhóm A1: Đánh giá chia theo người dùng (Group Split vs Random Split) qua 5 seeds & 5-fold CV."],
            ["07_a3_train_test_gap.py", "Nhóm A3: Báo cáo Train vs Test và độ chênh Overfit (Gap = Train − Test) cho 50 tổ hợp."],
            ["08_a2_cross_validation.py", "Nhóm A2: Cross-Validation 5-Fold toàn bộ Pipeline (GroupKFold & StratifiedKFold), chọn mô hình từ CV & đánh giá 1 lần trên Holdout Test."],
            ["09_b1_b2_tuning_threshold.py", "Nhóm B1 & B2: Tinh chỉnh siêu tham số chống overfit (RandomizedSearchCV + GroupKFold) và phân tích ngưỡng quyết định."],
            ["10_c2_package_final_model.py", "Nhóm C2 & C3: Đóng gói final_model.joblib (CouponPredictor), model_schema.json và metadata phiên bản môi trường."],
            ["scripts/smoke_test.py", "Kiểm thử nghiệm thu mô hình đóng gói trên 20 dòng gốc (sai khác < 1e-6) và kiểm tra chặn đầu vào lạ."],
            ["05_generate_word_report.py", "Tự động tổng hợp toàn bộ bảng số liệu và 22 biểu đồ 300 DPI thành báo cáo Word (.docx)."],
            ["run_all.py", "Script điều phối chạy tuần tự toàn bộ 11 bước bằng một lệnh, dừng ngay nếu có lỗi."],
        ],
        columns=["Tệp mã nguồn", "Chức năng chính"],
    )
    add_df_table(doc, arch_df, caption="Bảng 1.1. Kiến trúc các module Python trong dự án", font_size=9.5, col_widths=[2.0, 4.5])

    # ======================================================================
    # CHƯƠNG 2: KHÁM PHÁ DỮ LIỆU (EDA)
    # ======================================================================
    add_heading_1(doc, "CHƯƠNG 2. KHÁM PHÁ DỮ LIỆU (EDA) VÀ KIỂM TRA ĐẦU VÀO")

    add_heading_2(doc, "2.1. Tổng quan và đối chiếu hai tập dữ liệu đầu vào")
    add_para(
        doc,
        "Bước 1 đọc đồng thời tập dữ liệu thô in-vehicle-coupon-recommendation.xlsx (sheet 'in') và tập dữ liệu đã tiền xử lý "
        "Du_Lieu_Sau_Khi_PreProcess.xlsx (gồm 2 sheet 'Train' và 'Test') để kiểm tra tính nhất quán, phát hiện dữ liệu trùng lặp, "
        "giá trị khuyết thiếu và các vấn đề cấu trúc trước khi mô hình hóa.",
    )
    add_df_table(
        doc,
        eda_summary.rename(
            columns={
                "Dataset": "Tập dữ liệu",
                "Rows": "Số dòng",
                "Columns": "Số cột",
                "Total_Missing_Cells": "Ô thiếu",
                "Columns_With_Missing": "Cột thiếu",
                "Exact_Duplicate_Rows": "Trùng lặp",
                "Y_0_Count": "Y=0",
                "Y_1_Count": "Y=1",
                "Y_0_Pct": "Y=0 (%)",
                "Y_1_Pct": "Y=1 (%)",
            }
        ),
        caption="Bảng 2.1. Thống kê tổng quan dữ liệu gốc và dữ liệu tiền xử lý sẵn",
        font_size=8.5,
    )

    add_bullet(
        doc,
        "Tập dữ liệu gốc có 12.684 dòng và chứa đúng 74 bản ghi trùng lặp hoàn toàn. Khi loại bỏ 74 dòng trùng lặp còn 12.610 dòng, "
        "khớp chính xác với tổng số dòng Train (10.088) + Test (2.522) theo tỷ lệ chia 80/20 phân tầng trong file Du_Lieu_Sau_Khi_PreProcess.xlsx.",
        bold_prefix="Đối chiếu dữ liệu trùng lặp: ",
    )
    add_bullet(
        doc,
        "Tỷ lệ nhãn mục tiêu Y = 1 chiếm 56,84% (7.210 mẫu) và Y = 0 chiếm 43,16% (5.474 mẫu) ở tập gốc — đây là mức mất cân bằng nhẹ (tỷ lệ ~1,31:1). "
        "Phân bố nhãn trên tập Train (56,76%) và Test (56,74%) được bảo toàn đồng nhất.",
        bold_prefix="Phân bố nhãn Y: ",
    )

    add_heading_2(doc, "2.2. Kiểm định giá trị khuyết thiếu, cột hằng số và đa cộng tuyến")
    audit_issues = eda_audit[eda_audit["Audit_Note"] != "Hợp lệ"][
        ["Column", "Dtype", "Missing_Count", "Missing_Pct", "Unique_Values", "Mode_Value", "Audit_Note"]
    ].rename(
        columns={
            "Column": "Tên cột",
            "Dtype": "Kiểu",
            "Missing_Count": "Số ô thiếu",
            "Missing_Pct": "Tỷ lệ thiếu (%)",
            "Unique_Values": "Giá trị duy nhất",
            "Mode_Value": "Giá trị Mode",
            "Audit_Note": "Ghi chú kiểm định",
        }
    )
    add_df_table(doc, audit_issues, caption="Bảng 2.2. Các cột có giá trị khuyết thiếu hoặc vấn đề chất lượng ở dữ liệu gốc", font_size=8.8)

    add_figure(doc, EDA_FIG_DIR / "01_target_distribution.png", "Hình 2.1. Phân bố biến mục tiêu Y trên dữ liệu gốc và tập Train/Test đã tiền xử lý.", 6.2)
    add_figure(doc, EDA_FIG_DIR / "02_missing_values.png", "Hình 2.2. Số lượng và tỷ lệ giá trị khuyết thiếu theo từng cột trong dữ liệu gốc.", 5.6)

    add_heading_2(doc, "2.3. Phân tích hành vi chấp nhận mã giảm giá theo ngữ cảnh và thói quen")
    key_feats = eda_accept[eda_accept["Feature"].isin(["coupon", "expiration", "destination", "passanger", "weather"])].rename(
        columns={
            "Feature": "Đặc trưng",
            "Category": "Giá trị",
            "Total": "Tổng mẫu",
            "Accepted": "Số chấp nhận (Y=1)",
            "Accept_Rate_Pct": "Tỷ lệ chấp nhận (%)",
        }
    )
    add_df_table(doc, key_feats, caption="Bảng 2.3. Tỷ lệ chấp nhận coupon theo các yếu tố ngữ cảnh chính", font_size=9.0)

    add_para(
        doc,
        "Phân tích EDA cho thấy hai quy luật rất rõ: (1) Loại coupon phổ thông như Carry out & Take away (73,55%) và Restaurant(<20) (70,71%) "
        "có tỷ lệ chấp nhận vượt trội so với Bar (41,00%) và Restaurant(20-50) (44,10%); (2) Mức độ khớp giữa loại coupon với thói quen đi địa điểm "
        "tương ứng tạo chênh lệch hành vi cực lớn (khách hàng chưa từng đi CoffeeHouse/Bar gần như từ chối tuyệt đối khi nhận coupon của loại hình đó).",
    )
    add_figure(doc, EDA_FIG_DIR / "03_coupon_expiration_acceptance.png", "Hình 2.3. Tỷ lệ chấp nhận theo loại Coupon và ma trận tương tác Coupon × Thời hạn hiệu lực.", 6.2)
    add_figure(doc, EDA_FIG_DIR / "04_context_acceptance_rates.png", "Hình 2.4. Tỷ lệ chấp nhận mã giảm giá theo điểm đến, người đi cùng, khung giờ và thời tiết.", 6.2)
    add_figure(doc, EDA_FIG_DIR / "05_coupon_habit_interaction_heatmap.png", "Hình 2.5. Heatmap tỷ lệ chấp nhận (%) khi khớp loại Coupon với tần suất đi địa điểm tương ứng.", 5.6)

    doc.add_page_break()

    # ======================================================================
    # CHƯƠNG 3: KHAI THÁC TẬP PHỔ BIẾN, LUẬT KẾT HỢP & PHÂN CỤM
    # ======================================================================
    add_heading_1(doc, "CHƯƠNG 3. KHAI THÁC TẬP PHỔ BIẾN, LUẬT KẾT HỢP VÀ PHÂN CỤM KHÁCH HÀNG")

    add_heading_2(doc, "3.1. Chuẩn bị ma trận giao dịch và so sánh Apriori vs FP-Growth")
    add_para(
        doc,
        "Từ 12.684 dòng dữ liệu gốc, tiến hành loại bỏ các cột nhiễu/đa cộng tuyến (car, toCoupon_GEQ5min, direction_opp), "
        "gộp hai cột thời gian di chuyển thành một biến độc lập travel_time (5-15min, 15-25min, 25min+) để tránh phát sinh luật hiển nhiên, "
        "nhóm thu nhập thành 3 bậc (Low, Mid, High) và rời rạc hóa thành ma trận giao dịch nhị phân 12.684 × 74 mục (items).",
    )
    add_df_table(
        doc,
        dm_bench.rename(
            columns={
                "Min_Support": "min_support",
                "Max_Len": "max_len",
                "Apriori_Itemsets": "Apriori (số tập)",
                "FPGrowth_Itemsets": "FP-Growth (số tập)",
                "Counts_Match": "Khớp 100%",
                "Apriori_Time_s": "TG Apriori (s)",
                "FPGrowth_Time_s": "TG FP-Growth (s)",
                "Speedup_FPGrowth_x": "Tỷ lệ TG (Ap/FP)",
            }
        ),
        caption="Bảng 3.1. So sánh thời gian thực thi và số lượng tập phổ biến giữa Apriori và FP-Growth",
        font_size=8.8,
    )
    add_figure(doc, DM_FIG_DIR / "01_apriori_vs_fpgrowth_benchmark.png", "Hình 3.1. So sánh thời gian thực thi và số tập phổ biến của Apriori và FP-Growth theo các ngưỡng min_support.", 6.1)

    add_heading_2(doc, "3.2. Kiểm chứng thực nghiệm tại ngưỡng min_support = 65% và min_confidence = 70%")
    add_para(
        doc,
        "Theo yêu cầu kiểm thử ở ngưỡng cao min_support = 65% (0,65) và min_confidence = 70% (0,70), hệ thống chạy thực nghiệm đối chiếu "
        "trên cả hai dạng biểu diễn giao dịch: (a) Ma trận giao dịch sạch 74 mục và (b) Ma trận nhị phân giữ nguyên cột toCoupon_GEQ25min=0 "
        "(có độ phổ biến 88,09%). Kết quả thực tế được ghi nhận tại Bảng 3.2 và Bảng 3.3:",
    )
    add_df_table(
        doc,
        dm_65_sum[["Matrix_Type", "Min_Support", "Min_Confidence", "Frequent_Itemsets", "Total_Rules", "Rules_With_Y_Consequent"]].rename(
            columns={
                "Matrix_Type": "Loại ma trận giao dịch",
                "Min_Support": "min_sup",
                "Min_Confidence": "min_conf",
                "Frequent_Itemsets": "Số tập phổ biến",
                "Total_Rules": "Tổng số luật",
                "Rules_With_Y_Consequent": "Số luật chứa Y",
            }
        ),
        caption="Bảng 3.2. Kết quả kiểm chứng tại ngưỡng min_support = 65% và min_confidence = 70%",
        font_size=8.8,
    )
    if len(dm_65_rules) > 0:
        add_df_table(
            doc,
            dm_65_rules[["Antecedents", "Consequents", "Support", "Confidence", "Lift"]],
            caption="Bảng 3.3. Các luật kết hợp thu được tại min_support = 65%, min_confidence = 70% (trên ma trận nhị phân)",
            font_size=8.8,
        )

    add_callout_box(
        doc,
        "Giải thích toán học vì sao không tồn tại luật hướng tới Y=1 hoặc Y=0 ở ngưỡng min_support = 65%:",
        "Trong tập dữ liệu gốc, tần suất xuất hiện của lớp Y = 1 chỉ đạt 56,84% (7.210 / 12.684) và lớp Y = 0 là 43,16% (5.474 / 12.684). "
        "Theo tính chất đơn điệu giảm (Downward-Closure / Apriori Property), mọi tập mục X ∪ {Y=1} đều có Support(X ∪ {Y=1}) ≤ Support({Y=1}) = 56,84% < 65% "
        "(và tương tự với Y=0 ≤ 43,16% < 65%). Do đó, về mặt toán học không thể tồn tại bất kỳ luật phân lớp nào hướng tới Y khi đặt min_support = 65%; "
        "ở ngưỡng này chỉ xuất hiện các tổ hợp bối cảnh rất phổ biến như weather=Sunny (79,38%), direction_same=0 (78,52%) và toCoupon_GEQ25min=0 (88,09%) "
        "với Lift xấp xỉ 1,0 (gần như độc lập).\n"
        "→ Để vẫn thỏa mãn chặt chẽ điều kiện độ tin cậy cao min_confidence = 70% (0,70) và Lift > 1,2 đồng thời trích xuất đủ Top 15 luật cho cả Y=1 và Y=0, "
        "mục 3.3 dưới đây điều chỉnh min_support = 3% (0,03) kết hợp giữ nguyên ngưỡng min_confidence = 70%.",
    )

    add_heading_2(doc, "3.3. Top 15 luật kết hợp cho Y = 1 và Y = 0 (Confidence ≥ 70%, Lift > 1,2)")
    t_y1_view = dm_top_y1[["Antecedents", "Support", "Confidence", "Lift"]].copy()
    t_y1_view.insert(0, "STT", range(1, len(t_y1_view) + 1))
    t_y1_view["Support"] = (t_y1_view["Support"] * 100).round(2).astype(str) + "%"
    t_y1_view["Confidence"] = (t_y1_view["Confidence"] * 100).round(2).astype(str) + "%"
    add_df_table(
        doc,
        t_y1_view.rename(columns={"Antecedents": "Tiền đề (Antecedents) → Hệ quả Y = 1"}),
        caption="Bảng 3.4. Top 15 luật kết hợp dẫn đến CHẤP NHẬN mã giảm giá (Y = 1, Confidence ≥ 70%, Lift > 1,2)",
        font_size=8.5,
        col_widths=[0.4, 4.1, 0.65, 0.75, 0.6],
    )

    t_y0_view = dm_top_y0[["Antecedents", "Support", "Confidence", "Lift"]].copy()
    t_y0_view.insert(0, "STT", range(1, len(t_y0_view) + 1))
    t_y0_view["Support"] = (t_y0_view["Support"] * 100).round(2).astype(str) + "%"
    t_y0_view["Confidence"] = (t_y0_view["Confidence"] * 100).round(2).astype(str) + "%"
    add_df_table(
        doc,
        t_y0_view.rename(columns={"Antecedents": "Tiền đề (Antecedents) → Hệ quả Y = 0"}),
        caption="Bảng 3.5. Top 15 luật kết hợp dẫn đến TỪ CHỐI mã giảm giá (Y = 0, Confidence ≥ 70%, Lift > 1,2)",
        font_size=8.5,
        col_widths=[0.4, 4.1, 0.65, 0.75, 0.6],
    )

    add_bullet(
        doc,
        f"Tất cả 15 luật hàng đầu cho Y = 1 đều đạt Confidence từ {dm_top_y1['Confidence'].min()*100:.2f}% đến {dm_top_y1['Confidence'].max()*100:.2f}% "
        f"(Lift {dm_top_y1['Lift'].min():.2f} – {dm_top_y1['Lift'].max():.2f}). Các yếu tố then chốt gồm: "
        "loại coupon Restaurant(<20), thời hạn hiệu lực dài (1d), khung giờ ăn trưa/tối (2PM, 6PM), thời tiết nắng/ấm áp (Sunny, 80F), "
        "không vội (No Urgent Place), khoảng cách gần (5–15 phút) và đi cùng bạn bè (Friend(s)).",
        bold_prefix="Phân tích ý nghĩa nhóm luật Y = 1: ",
    )
    add_bullet(
        doc,
        f"Tất cả 15 luật hàng đầu cho Y = 0 đều đạt Confidence từ {dm_top_y0['Confidence'].min()*100:.2f}% đến {dm_top_y0['Confidence'].max()*100:.2f}% "
        f"(Lift {dm_top_y0['Lift'].min():.2f} – {dm_top_y0['Lift'].max():.2f}). Nguyên nhân áp đảo dẫn đến từ chối là "
        "phát mã giảm giá lệch thói quen tiêu dùng (Bar=never nhận coupon Bar — đặc biệt khi có con nhỏ đạt 88,79% từ chối, Lift 2,06; "
        "CoffeeHouse=never nhận coupon Coffee House kèm hạn 2h hoặc đi một mình đạt >85% từ chối).",
        bold_prefix="Phân tích ý nghĩa nhóm luật Y = 0: ",
    )

    add_figure(doc, DM_FIG_DIR / "02_association_rules_scatter.png", "Hình 3.2. Phân bố Support – Confidence – Lift của các luật kết hợp (Confidence ≥ 70%, Lift > 1,2).", 5.8)
    add_figure(doc, DM_FIG_DIR / "03_top15_rules_y1_y0.png", "Hình 3.3. Biểu đồ xếp hạng Top 15 luật kết hợp cho Y = 1 và Top 15 luật cho Y = 0 theo Lift.", 6.2)

    add_heading_2(doc, "3.4. Phân cụm khách hàng (K-Means & Hierarchical Clustering)")
    add_para(
        doc,
        "Để nhận diện các phân khúc hành vi tiêu dùng mà không phụ thuộc nhãn mục tiêu, thuật toán K-Means được áp dụng trên 9 đặc trưng "
        "hành vi tần suất & nhân khẩu học (đã chuẩn hóa StandardScaler, loại bỏ nhãn Y). Khảo sát k từ 2 đến 8 cho thấy k = 3 đạt Silhouette cao nhất (0,1491) "
        "và đồng thuận tốt với phân cụm phân cấp Hierarchical Ward (Adjusted Rand Index = 0,5643).",
    )
    add_df_table(
        doc,
        dm_clusters.rename(
            columns={
                "Cluster": "Cụm",
                "Count": "Số lượng",
                "Share_Pct": "Tỷ trọng (%)",
                "Accept_Rate_Pct": "Tỷ lệ Y=1 (%)",
                "Avg_Bar": "Bar",
                "Avg_CoffeeHouse": "Coffee",
                "Avg_CarryAway": "CarryAway",
                "Avg_RestLow": "Rest<20",
                "Avg_RestMid": "Rest20-50",
                "Avg_Age_Ord": "Tuổi (Ord)",
                "Avg_Income_Ord": "Thu nhập",
                "Avg_Edu_Ord": "Học vấn",
                "Has_Children_Pct": "Có con (%)",
            }
        ),
        caption="Bảng 3.6. Hồ sơ hành vi và tỷ lệ chấp nhận coupon của 3 cụm khách hàng (K-Means, k = 3)",
        font_size=8.2,
    )
    add_bullet(doc, "Tỷ lệ chấp nhận cao nhất (63,76%), tần suất đi ăn/uống cao vượt trội ở cả 5 địa điểm, thu nhập cao nhất, ít vướng bận con nhỏ (22,2%) → Nhóm mục tiêu ưu tiên số 1.", bold_prefix="Cụm 1 (27,31% — Khách hàng năng động & xã giao): ")
    add_bullet(doc, "Tỷ lệ chấp nhận trung bình (55,84%), trẻ tuổi nhất, thu nhập thấp–trung bình, hầu như chưa có con (4,2%) → Phù hợp với ưu đãi bình dân như CarryAway và Restaurant(<20).", bold_prefix="Cụm 0 (36,04% — Nhóm trẻ tiết kiệm): ")
    add_bullet(doc, "Tỷ lệ chấp nhận thấp nhất (52,43%), lớn tuổi nhất và 92,4% có con nhỏ, rất ít đi Bar → Cần tránh phát coupon Bar/hạn 2h, ưu tiên coupon nhà hàng gia đình hạn 1 ngày.", bold_prefix="Cụm 2 (36,65% — Nhóm gia đình trung niên có con nhỏ): ")

    add_figure(doc, DM_FIG_DIR / "04_clustering_elbow_silhouette.png", "Hình 3.4. Biểu đồ Elbow (Inertia) và Silhouette Score lựa chọn số cụm k tối ưu.", 6.1)
    add_figure(doc, DM_FIG_DIR / "05_clustering_pca_dendrogram.png", "Hình 3.5. Trực quan hóa 3 cụm khách hàng trên không gian PCA 2D và Dendrogram Hierarchical Ward.", 6.2)

    doc.add_page_break()

    # ======================================================================
    # CHƯƠNG 4: THỰC NGHIỆM TIỀN XỬ LÝ DỮ LIỆU
    # ======================================================================
    add_heading_1(doc, "CHƯƠNG 4. THỰC NGHIỆM ĐA DẠNG PHƯƠNG PHÁP TIỀN XỬ LÝ DỮ LIỆU")

    add_heading_2(doc, "4.1. Nguyên tắc kiểm soát chống rò rỉ dữ liệu (No Data Leakage)")
    add_para(
        doc,
        "Để kết quả đánh giá trên tập Test phản ánh đúng năng lực tổng quát hóa, quy trình áp dụng nghiêm ngặt nguyên tắc: "
        "chia Train/Test phân tầng 80/20 duy nhất một lần sau khi loại 74 dòng trùng lặp (Train = 10.088 dòng, Test = 2.522 dòng); "
        "tất cả bộ biến đổi có học tham số (SimpleImputer theo mode, OneHotEncoder, StandardScaler, Random Forest Feature Selection, PCA và SMOTE) "
        "chỉ được fit duy nhất trên tập Train, tuyệt đối không sử dụng thông tin từ tập Test. Riêng SMOTE chỉ sinh mẫu trên tập Train, giữ nguyên phân bố tự nhiên của tập Test.",
    )

    add_heading_2(doc, "4.2. Thiết kế và tổng hợp 5 kịch bản tiền xử lý")
    add_df_table(
        doc,
        prep_sum[["Scenario", "Num_Features", "Train_Rows", "Train_Y1_Pct", "Test_Rows", "Test_Y1_Pct", "Description"]].rename(
            columns={
                "Scenario": "Kịch bản",
                "Num_Features": "Số cột",
                "Train_Rows": "Train",
                "Train_Y1_Pct": "Train Y=1 (%)",
                "Test_Rows": "Test",
                "Test_Y1_Pct": "Test Y=1 (%)",
                "Description": "Mô tả kỹ thuật",
            }
        ),
        caption="Bảng 4.1. Tổng hợp 5 kịch bản tiền xử lý dữ liệu",
        font_size=8.4,
        col_widths=[1.45, 0.5, 0.55, 0.65, 0.5, 0.65, 2.2],
    )

    add_heading_2(doc, "4.3. Đặc trưng tương tác mới và chọn lọc đặc trưng (S3 vs S3b)")
    add_para(
        doc,
        "Ở kịch bản S3, 10 đặc trưng tương tác giàu ý nghĩa nghiệp vụ được tạo thêm theo từng dòng (coupon_habit_match, coupon_habit_x_exp, "
        "is_frequent_for_coupon, never_for_coupon, total_visit_freq, mean_visit_freq, travel_time_level, same_dir_short_dist, "
        "long_exp_no_urgent, with_social_group). Kết quả xếp hạng tầm quan trọng trên tập Train cho thấy có tới 6 đặc trưng mới lọt vào Top 10:",
    )
    fs_top = fs_scores.head(12).copy()
    fs_top["RF_Importance"] = fs_top["RF_Importance"].round(4)
    fs_top["Mutual_Info"] = fs_top["Mutual_Info"].round(4)
    fs_top.insert(0, "Hạng", range(1, len(fs_top) + 1))
    add_df_table(
        doc,
        fs_top.rename(columns={"Feature": "Tên đặc trưng", "RF_Importance": "RF Importance", "Mutual_Info": "Mutual Information"}),
        caption="Bảng 4.2. Top 12 đặc trưng quan trọng nhất trong kịch bản S3 (tính trên tập Train)",
        font_size=9.0,
    )
    add_figure(doc, MODEL_FIG_DIR / "00_feature_selection_and_pca.png", "Hình 4.1. Top 20 đặc trưng quan trọng nhất (S3) và đường cong phương sai tích lũy PCA giữ 95% phương sai (S3b).", 6.2)

    doc.add_page_break()

    # ======================================================================
    # CHƯƠNG 5: HUẤN LUYỆN, SO SÁNH 10 MÔ HÌNH & LƯU TRỮ MÔ HÌNH
    # ======================================================================
    add_heading_1(doc, "CHƯƠNG 5. HUẤN LUYỆN, SO SÁNH 10 MÔ HÌNH PHÂN LỚP VÀ LƯU TRỮ MÔ HÌNH")

    add_heading_2(doc, "5.1. Tổng hợp hiệu năng trung bình theo Kịch bản tiền xử lý")
    add_df_table(
        doc,
        sc_summary.rename(
            columns={
                "Scenario": "Kịch bản tiền xử lý",
                "Mean_Accuracy": "TB Acc",
                "Max_Accuracy": "Max Acc",
                "Mean_F1": "TB F1",
                "Max_F1": "Max F1",
                "Mean_ROC_AUC": "TB ROC-AUC",
                "Max_ROC_AUC": "Max ROC-AUC",
                "Total_Train_Time_s": "Tổng TG (s)",
            }
        ),
        caption="Bảng 5.1. Hiệu năng trung bình và cao nhất trên 10 mô hình theo từng kịch bản tiền xử lý",
        font_size=8.8,
    )

    add_heading_2(doc, "5.2. Ma trận so sánh chéo Kịch bản tiền xử lý × 10 Mô hình")
    sc_order = list(sc_summary["Scenario"])
    short_cols = {
        "S1_Baseline_Preprocessed": "S1 Baseline",
        "S2_Clean_Ord_OHE_Scaler": "S2 Clean+Scale",
        "S3_FeatureEng_Selection": "S3 FE+Select",
        "S3b_FeatureEng_PCA": "S3b FE+PCA",
        "S4_Imbalance_SMOTE": "S4 SMOTE",
    }
    model_order = model_full.groupby("Model")["ROC_AUC"].mean().sort_values(ascending=False).index.tolist()

    piv_auc = model_full.pivot(index="Model", columns="Scenario", values="ROC_AUC").loc[model_order, sc_order].rename(columns=short_cols).reset_index()
    piv_f1 = model_full.pivot(index="Model", columns="Scenario", values="F1_Score").loc[model_order, sc_order].rename(columns=short_cols).reset_index()

    add_df_table(doc, piv_auc.rename(columns={"Model": "Mô hình phân lớp"}), caption="Bảng 5.2. So sánh ROC-AUC trên tập Test (Kịch bản × Mô hình)", font_size=9.0)
    add_df_table(doc, piv_f1.rename(columns={"Model": "Mô hình phân lớp"}), caption="Bảng 5.3. So sánh F1-Score trên tập Test (Kịch bản × Mô hình)", font_size=9.0)

    add_heading_2(doc, "5.3. Đối chiếu chiến lược xử lý mất cân bằng: Default vs SMOTE vs Class Weight")
    imb_piv = imb_df.pivot(index="Model", columns="Strategy", values=["F1_Score", "ROC_AUC"])
    imb_view = pd.DataFrame(
        {
            "Mô hình": imb_piv.index,
            "Default F1": imb_piv[("F1_Score", "Default (S3)")].values,
            "SMOTE F1": imb_piv[("F1_Score", "SMOTE (S4)")].values,
            "ClassWeight F1": imb_piv[("F1_Score", "Class Weight (S3)")].values,
            "Default AUC": imb_piv[("ROC_AUC", "Default (S3)")].values,
            "SMOTE AUC": imb_piv[("ROC_AUC", "SMOTE (S4)")].values,
            "ClassWeight AUC": imb_piv[("ROC_AUC", "Class Weight (S3)")].values,
        }
    )
    add_df_table(doc, imb_view, caption="Bảng 5.4. So sánh xử lý mất cân bằng lớp trên kịch bản S3 (Default vs SMOTE vs Class Weight)", font_size=8.8)

    add_heading_2(doc, "5.4. Phân tích chuyên sâu kết quả thực nghiệm")
    add_bullet(
        doc,
        "XGBoost trên kịch bản S2_Clean_Ord_OHE_Scaler đạt ROC-AUC cao nhất toàn cục (0,8373; Accuracy = 0,7633; F1 = 0,7980; huấn luyện chỉ 0,36s). "
        "CatBoost trên kịch bản S2 đạt Accuracy (0,7665) và F1-Score (0,8023) cao nhất toàn cục (ROC-AUC = 0,8305). Nhìn chung họ Gradient Boosting "
        "(XGBoost, CatBoost, LightGBM) vượt trội hoàn toàn so với tuyến tính, khoảng cách và cây đơn.",
        bold_prefix="1. Mô hình tốt nhất: ",
    )
    add_bullet(
        doc,
        "S3_FeatureEng_Selection giảm tới 60% số chiều (35 cột so với 87 cột của S1) nhưng đạt Mean ROC-AUC cao nhất toàn bảng (0,7906 vs 0,7733 của S1) "
        "và Mean F1 cao nhất (0,7709 vs 0,7547). Đặc biệt các mô hình phi-boosting tăng nhảy vọt nhờ đặc trưng tương tác coupon_habit_match: "
        "Naive Bayes (+0,0706 AUC), KNN (+0,0471 AUC), Logistic Regression (+0,0384 AUC), Random Forest (+0,0134 AUC).",
        bold_prefix="2. Giá trị của Feature Engineering & Selection (S3): ",
    )
    add_bullet(
        doc,
        "S3b_FeatureEng_PCA (49 thành phần chính) tụt hiệu năng trên mọi mô hình cây (Decision Tree giảm từ 0,7337 xuống 0,6449 AUC; "
        "XGBoost giảm từ 0,8350 xuống 0,7949). Nguyên nhân kỹ thuật (B3): phần lớn đặc trưng đầu vào là các biến nhị phân / One-Hot (0/1), "
        "phép xoay tuyến tính trực giao của PCA biến đổi chúng thành tổ hợp liên tục làm phá vỡ cấu trúc phân tách theo trục của mô hình cây và đánh mất khả năng giải thích.",
        bold_prefix="3. So sánh Feature Selection (S3) với PCA (S3b): ",
    )
    add_bullet(
        doc,
        "Do tập dữ liệu chỉ lệch nhẹ (56,8% Y=1 vs 43,2% Y=0) và Y=1 là lớp đa số, SMOTE và Class Weight dịch chuyển ranh giới quyết định về phía Y=0, "
        "làm tăng Precision nhưng giảm Recall cho Y=1, dẫn tới F1-Score giảm nhẹ trên mọi mô hình. Hơn nữa (B3), nội suy tuyến tính SMOTE trên các đặc trưng "
        "One-Hot đã chuẩn hóa tạo ra các giá trị liên tục không còn mang bản chất 0/1 của biến phân loại, nên không mang lại lợi ích rõ rệt trên dữ liệu gần cân bằng này.",
        bold_prefix="4. Đánh giá SMOTE & Class Weight: ",
    )

    add_figure(doc, MODEL_FIG_DIR / "01_heatmap_scenario_x_model.png", "Hình 5.1. Heatmap so sánh chéo ROC-AUC và F1-Score giữa 5 kịch bản tiền xử lý và 10 mô hình.", 6.3)
    add_figure(doc, MODEL_FIG_DIR / "02_model_roc_auc_by_scenario.png", "Hình 5.2. So sánh ROC-AUC của 10 mô hình qua từng kịch bản tiền xử lý.", 6.2)
    add_figure(doc, MODEL_FIG_DIR / "03_roc_curves_best_scenario.png", "Hình 5.3. Đường cong ROC của 7 mô hình tốt nhất trên kịch bản tối ưu (S2_Clean_Ord_OHE_Scaler).", 5.5)
    add_figure(doc, MODEL_FIG_DIR / "04_best_model_confusion_pr.png", "Hình 5.4. Confusion Matrix và Precision-Recall Curve của mô hình tốt nhất toàn cục (XGBoost — S2).", 6.1)
    add_figure(doc, MODEL_FIG_DIR / "05_best_model_feature_importance.png", "Hình 5.5. Top 20 đặc trưng có mức độ ảnh hưởng lớn nhất trong mô hình tốt nhất.", 5.6)
    add_figure(doc, MODEL_FIG_DIR / "06_imbalance_comparison_and_time_tradeoff.png", "Hình 5.6. Đối chiếu chiến lược xử lý mất cân bằng (trái) và đánh đổi Thời gian huấn luyện vs ROC-AUC (phải).", 6.2)

    add_heading_2(doc, "5.5. Đóng gói và lưu trữ mô hình đã huấn luyện (outputs/models/)")
    add_para(
        doc,
        "Toàn bộ mô hình tốt nhất và bộ tiền xử lý đã fit trên tập Train được lưu trữ bằng định dạng joblib nén (compress=3) "
        "kèm siêu dữ liệu JSON để phục vụ triển khai dự đoán trực tiếp và tái kiểm thử:",
    )
    saved_view = saved_idx[["Role", "Scenario", "Model", "Accuracy", "F1_Score", "ROC_AUC"]].copy()
    saved_view["File"] = saved_idx["File_Path"].apply(lambda s: Path(s).name)
    add_df_table(
        doc,
        saved_view.rename(columns={"Role": "Vai trò", "Scenario": "Kịch bản", "Model": "Mô hình", "F1_Score": "F1", "ROC_AUC": "AUC", "File": "Tệp lưu (.joblib)"}),
        caption="Bảng 5.5. Danh mục các file mô hình chính đã được lưu trữ trong outputs/models/",
        font_size=8.5,
    )
    add_para(doc, "Ngoài các tệp trên, thư mục outputs/models/ còn lưu bộ tiền xử lý preprocessors.joblib, mô hình cuối phục vụ demo final_model.joblib, schema đầu vào model_schema.json và chỉ mục đường dẫn tương đối saved_models_summary.json.")

    doc.add_page_break()

    # ======================================================================
    # CHƯƠNG 6: ĐÁNH GIÁ TIN CẬY (GROUP SPLIT, 5-FOLD CV, OVERFIT) & TINH CHỈNH
    # ======================================================================
    add_heading_1(doc, "CHƯƠNG 6. ĐÁNH GIÁ TIN CẬY, TINH CHỈNH CHỐNG OVERFIT VÀ ĐÓNG GÓI MÔ HÌNH DEMO")

    add_heading_2(doc, "6.1. Thí nghiệm chia theo người dùng — Group Split vs Random Split (A1)")
    add_para(
        doc,
        "Bộ dữ liệu gốc không có cột user_id; mỗi người tham gia khảo sát trả lời trung bình 22,2 tình huống khác nhau. "
        "Bằng cách gom 13 cột thông tin hồ sơ cá nhân (gender, age, maritalStatus, has_children, education, occupation, income, car, "
        "và 5 cột tần suất — tính TRƯỚC khi bỏ cột car, coi NaN là một giá trị riêng), 12.610 dòng sau lọc trùng tương ứng với 567 hồ sơ người dùng. "
        "Khi chia ngẫu nhiên (Random Split), trung bình 559–560/567 người dùng xuất hiện đồng thời ở cả Train lẫn Test khiến mô hình cây dễ ghi nhớ hồ sơ cá nhân. "
        "Do đó, Group Split (0 người trùng giữa Train và Test) là thước đo chính xác nhất cho bài toán dự đoán trên khách hàng mới.",
    )
    grp_view = grp_comp[
        ["Protocol", "Split_Type", "Model", "Overlap_Users_Mean", "Accuracy (mean±std)", "F1 (mean±std)", "ROC_AUC (mean±std)", "Gap_AUC_Mean"]
    ].rename(
        columns={
            "Protocol": "Giao thức",
            "Split_Type": "Cách chia",
            "Model": "Mô hình",
            "Overlap_Users_Mean": "Trùng user",
            "Accuracy (mean±std)": "Accuracy",
            "F1 (mean±std)": "F1-Score",
            "ROC_AUC (mean±std)": "ROC-AUC",
            "Gap_AUC_Mean": "Gap AUC",
        }
    )
    add_df_table(doc, grp_view, caption="Bảng 6.1. So sánh Random Split vs Group Split (thước đo chính cho khách hàng mới)", font_size=8.0)
    add_figure(doc, MODEL_FIG_DIR / "08_group_split_vs_random_split.png", "Hình 6.1. Chênh lệch ROC-AUC giữa Random Split và Group Split (Holdout 5-seed & 5-Fold CV).", 6.2)

    add_heading_2(doc, "6.2. Đánh giá Cross-Validation 5-Fold toàn bộ Pipeline & Quy tắc chọn mô hình (A2)")
    add_para(
        doc,
        "Để tránh chọn mô hình theo một lần chia đơn lẻ hoặc rò rỉ tập Test, dữ liệu được niêm phong trước 20% khách hàng mới làm Holdout Test "
        "(2.550 dòng, 114 người) bằng GroupShuffleSplit. Trên 80% Development (10.060 dòng, 453 người), toàn bộ chuỗi tiền xử lý (CouponFeatureTransformer + SMOTE) "
        "được fit lại bên trong từng fold của GroupKFold (5-fold) và StratifiedKFold (5-fold). Quy tắc so sánh kịch bản: chỉ kết luận 'Tốt hơn/Thấp hơn rõ rệt' "
        "khi |Δmean| > std; ngược lại ghi nhận là 'Tương đương'.",
    )
    add_df_table(
        doc,
        cv_sc_comp.rename(
            columns={
                "CV_Scheme": "Giao thức CV",
                "Scenario": "Kịch bản",
                "Best_Model_In_Scenario": "Mô hình tốt nhất",
                "Best_AUC_Mean": "AUC Mean",
                "Best_AUC_Std": "AUC Std",
                "Best_F1_Mean": "F1 Mean",
                "Scenario_Mean_AUC_All10": "TB 10 mô hình",
                "Comparison_vs_Top": "Kết luận theo quy tắc std",
            }
        )[["Giao thức CV", "Kịch bản", "Mô hình tốt nhất", "AUC Mean", "AUC Std", "TB 10 mô hình", "Kết luận theo quy tắc std"]],
        caption="Bảng 6.2. So sánh các kịch bản tiền xử lý qua 5-Fold CV theo quy tắc độ lệch chuẩn (|Δmean| > std)",
        font_size=8.2,
    )
    cv_h = cv_holdout.iloc[0]
    add_callout_box(
        doc,
        "Kết quả đánh giá ĐÚNG MỘT LẦN trên Holdout Test (mô hình chọn thuần từ GroupKFold CV):",
        f"Mô hình được chọn từ GroupKFold CV trên Development: {cv_h['Winning_Model']} ({cv_h['Winning_Scenario']}) với CV ROC-AUC = "
        f"{cv_h['CV_ROC_AUC_Mean']:.4f} ± {cv_h['CV_ROC_AUC_Std']:.4f}. Khi refit trên toàn bộ Development và đánh giá một lần duy nhất trên Holdout Test "
        f"(114 khách mới): Accuracy = {cv_h['Final_Holdout_Accuracy']:.4f}, Precision = {cv_h['Final_Holdout_Precision']:.4f}, "
        f"Recall = {cv_h['Final_Holdout_Recall']:.4f}, F1 = {cv_h['Final_Holdout_F1']:.4f}, ROC-AUC = {cv_h['Final_Holdout_ROC_AUC']:.4f} (Gap = {cv_h['Final_Gap_AUC']:.4f}).",
    )
    add_figure(doc, MODEL_FIG_DIR / "10_cv_5fold_comparison.png", "Hình 6.2. Heatmap Mean ROC-AUC qua 5-Fold CV (GroupKFold cho khách mới vs StratifiedKFold tham chiếu).", 6.2)

    add_heading_2(doc, "6.3. Phân tích Train vs Test và mức độ Overfit (A3)")
    gap_s2 = gap_df[gap_df["Scenario"] == "S2_Clean_Ord_OHE_Scaler"][
        ["Model", "Train_Accuracy", "Accuracy", "Gap_Accuracy", "Train_ROC_AUC", "ROC_AUC", "Gap_ROC_AUC"]
    ].sort_values("Gap_ROC_AUC", ascending=False).rename(
        columns={
            "Model": "Mô hình",
            "Train_Accuracy": "Train Acc",
            "Accuracy": "Test Acc",
            "Gap_Accuracy": "Gap Acc",
            "Train_ROC_AUC": "Train AUC",
            "ROC_AUC": "Test AUC",
            "Gap_ROC_AUC": "Gap AUC",
        }
    )
    add_df_table(doc, gap_s2, caption="Bảng 6.3. Đối chiếu Train vs Test và độ chênh Overfit (Gap = Train − Test) trên kịch bản S2", font_size=8.6)
    add_figure(doc, MODEL_FIG_DIR / "09_train_test_overfit_gap.png", "Hình 6.3. Biểu đồ Train vs Test ROC-AUC và mức độ Overfit Gap theo từng mô hình.", 6.2)

    add_heading_2(doc, "6.4. Tinh chỉnh siêu tham số chống Overfit (B1) và Phân tích ngưỡng quyết định (B2)")
    add_para(
        doc,
        "Để giảm độ chênh overfit đã phát hiện ở A1 và A3, thực hiện RandomizedSearchCV kết hợp GroupKFold (5-fold) trên tập Development cho 4 mô hình "
        "(XGBoost, LightGBM, CatBoost, Random Forest), tập trung vào nhóm tham số chính quy hóa chống overfit (max_depth, min_child_weight/min_samples_leaf, "
        "reg_lambda, reg_alpha, subsample, colsample_bytree, learning_rate, n_estimators).",
    )
    tune_view = tune_df[
        ["Model", "Stage", "CV_ROC_AUC_Mean", "CV_ROC_AUC_Std", "CV_F1_Mean", "Holdout_ROC_AUC", "Holdout_Gap_AUC", "Gap_Reduction_vs_Default"]
    ].rename(
        columns={
            "Model": "Mô hình",
            "Stage": "Giai đoạn",
            "CV_ROC_AUC_Mean": "CV AUC",
            "CV_ROC_AUC_Std": "CV Std",
            "CV_F1_Mean": "CV F1",
            "Holdout_ROC_AUC": "Holdout AUC",
            "Holdout_Gap_AUC": "Gap AUC",
            "Gap_Reduction_vs_Default": "Giảm Gap",
        }
    )
    add_df_table(doc, tune_view, caption="Bảng 6.4. So sánh Trước và Sau tinh chỉnh siêu tham số chống Overfit (GroupKFold 5-Fold)", font_size=8.5)
    tuned_rows = tune_df[tune_df["Stage"] == "Tuned"].sort_values(by=["CV_ROC_AUC_Mean", "CV_F1_Mean"], ascending=False)
    tie_desc = ", ".join(
        f"{r['Model']} ({r['CV_ROC_AUC_Mean']:.4f} ± {r['CV_ROC_AUC_Std']:.4f})"
        for _, r in tuned_rows.iterrows()
    )
    add_callout_box(
        doc,
        "Nhận định khách quan về 4 mô hình sau tinh chỉnh (GĐ7.4):",
        f"Xét theo độ lệch chuẩn trên GroupKFold 5-Fold, cả 4 mô hình sau tinh chỉnh đều HÒA NHAU trong phạm vi sai số CV: {tie_desc} "
        f"(chênh lệch tối đa chỉ {tuned_rows['CV_ROC_AUC_Mean'].max() - tuned_rows['CV_ROC_AUC_Mean'].min():.4f} ≪ std ≈ 0,017). "
        f"Mô hình đóng gói cuối ({tuned_sel['selected_model']} Tuned) được chọn theo tiêu chí khách quan là điểm CV cao nhất "
        f"(hòa về CV ROC-AUC với XGBoost và nhỉnh hơn về CV F1 = {tuned_sel['cv_metrics']['CV_F1_Mean']:.4f}).",
    )
    add_figure(doc, MODEL_FIG_DIR / "11_hyperparameter_tuning_gap.png", "Hình 6.4. Hiệu quả tinh chỉnh siêu tham số: tăng GroupKFold CV ROC-AUC và giảm sâu Gap Train−Test.", 6.2)

    th_cmp = tuned_sel["threshold_comparison_holdout"]
    opt_th = tuned_sel["optimal_threshold_f1"]
    add_para(
        doc,
        f"Trên mô hình tốt nhất theo GroupKFold CV ({tuned_sel['selected_model']} Tuned, CV ROC-AUC = {tuned_sel['cv_metrics']['CV_ROC_AUC_Mean']:.4f} ± {tuned_sel['cv_metrics']['CV_ROC_AUC_Std']:.4f}), "
        f"phân tích ngưỡng trên xác suất Out-of-Fold CV cho thấy ngưỡng mặc định 0,50 chỉ là một lựa chọn: tối ưu F1 đạt tại ngưỡng t = {opt_th:.2f} "
        f"(OOF F1 = {th_cmp['oof_best_f1']:.4f}). Kiểm chứng trên Holdout Test (khách mới), hạ ngưỡng từ 0,50 xuống {opt_th:.2f} giúp Recall tăng từ "
        f"{th_cmp['default_0.50']['recall']:.4f} lên {th_cmp['optimal_f1']['recall']:.4f} và F1-Score tăng từ {th_cmp['default_0.50']['f1']:.4f} lên {th_cmp['optimal_f1']['f1']:.4f}.",
    )
    add_figure(doc, MODEL_FIG_DIR / "07_threshold_analysis.png", "Hình 6.5. Biến thiên Precision, Recall và F1-Score theo ngưỡng quyết định (OOF GroupKFold).", 5.9)

    add_heading_2(doc, "6.5. Đóng gói mô hình cuối phục vụ Demo (final_model.joblib & model_schema.json)")
    meta_m = model_schema["model_metadata"]
    env_m = meta_m["environment"]
    add_para(
        doc,
        f"Mô hình được chọn theo GroupKFold CV ({meta_m['model_name']} Tuned) được lắp ghép vào sklearn Pipeline hoàn chỉnh cùng CouponFeatureTransformer, "
        f"refit trên toàn bộ {meta_m['full_data_rows']:,} dòng sau bỏ trùng (ghi rõ refit_on_full_data = True trong metadata) và đóng gói bằng lớp CouponPredictor "
        f"tại outputs/models/final_model.joblib kèm outputs/models/model_schema.json ({model_schema['num_input_features']} cột đầu vào + danh sách giá trị hợp lệ cho dropdown). "
        f"Môi trường ghi nhận: Python {env_m['python']}, scikit-learn {env_m['scikit_learn']}, XGBoost {env_m['xgboost']}, LightGBM {env_m['lightgbm']}, CatBoost {env_m['catboost']} (huấn luyện ngày {meta_m['trained_at']}). "
        f"Kiểm thử scripts/smoke_test.py trên 20 dòng gốc đạt sai khác 2,22e-16 (< 1e-6) và chặn đúng 100% đầu vào lạ/thiếu cột bằng ValueError rõ ràng.",
    )
    add_code_block(
        doc,
        """import joblib

predictor = joblib.load("outputs/models/final_model.joblib")
result = predictor.predict_one({
    "destination": "Home", "passenger": "Alone", "weather": "Sunny", "temperature": 55,
    "time": "6PM", "coupon": "Restaurant(<20)", "expiration": "1d", "gender": "Male",
    "age": "26", "maritalStatus": "Single", "has_children": 0, "education": "Bachelors degree",
    "occupation": "Computer & Mathematical", "income": "$25000 - $37499",
    "Bar": "1~3", "CoffeeHouse": "1~3", "CarryAway": "4~8",
    "RestaurantLessThan20": "4~8", "Restaurant20To50": "less1",
    "toCoupon_GEQ15min": 0, "toCoupon_GEQ25min": 0, "direction_same": 1,
})
# Mặc định threshold=0.50; ngưỡng tối ưu F1 (0.41) lưu sẵn trong metadata / optimal_threshold_f1
print(result)""",
    )

    add_heading_2(doc, "6.6. Kiến trúc Luồng Dữ liệu Tổng thể & Lược đồ Data Warehouse (GĐ1 – GĐ6)")
    add_para(
        doc,
        "Hệ thống đã được tái cấu trúc theo kiến trúc tách nhánh chuẩn giữa Khai thác mô tả / Kho dữ liệu (giữ giá trị chữ dễ đọc, không One-Hot, không scale) "
        "và Nhánh Học máy (chia theo nhóm người dùng, mọi bước impute/encode/scale chỉ fit trên tập Train của từng fold):",
    )
    add_code_block(
        doc,
        """Dữ liệu gốc (12.684) -> [00_clean_common.py] clean_coupon.csv (12.610, giữ NaN thói quen, 567 profile_id)
                           ├──> [02_datamining_rules.py] Tập phổ biến, Luật (INSIGHT), Cụm (12.610)
                           ├──> [11_export_oof_predictions.py] Dự đoán OOF theo GroupKFold (0 user trùng)
                           ├──> [12_build_warehouse.py] Data Warehouse (DuckDB / PostgreSQL qua WAREHOUSE_URL)
                           │        └──> [dashboard/app.py] Streamlit Dashboard 6 trang (đọc 100% từ DW)
                           └──> [03..10] Tiền xử lý ML, GroupKFold CV, Tuning & Đóng gói final_model.joblib""",
    )
    dw_schema_df = pd.DataFrame(
        [
            ["stg_coupon_raw", "Staging (12.684 dòng)", "Dữ liệu gốc nguyên vẹn (kể cả 74 dòng trùng & cột car) + raw_row_id, loaded_at."],
            ["core_coupon_clean", "Core (12.610 dòng)", "Nạp từ clean_coupon.csv; 5 cột thói quen đổi NaN -> 'Unknown' để truy vấn BI."],
            ["dim_user_profile", "Dimension (567 dòng)", "PK profile_id; thông tin nhân khẩu học & 5 cột thói quen (xấp xỉ hồ sơ khách)."],
            ["dim_context / dim_coupon", "Dimensions", "PK context_id (destination, passenger, weather, temp, time) và coupon_id (coupon, expiration)."],
            ["fact_coupon_offer", "Fact (12.610 dòng)", "PK offer_id; FK tới 3 bảng Dimension; travel_time_bin, direction_same, accepted (= Y)."],
            ["fact_prediction & model_run", "Fact ML (12.610 dòng)", "Dự đoán Out-of-Fold (GroupKFold 5-fold, 0 user trùng) + metadata phiên bản & độ đo OOF."],
            ["dm_rules & dm_cluster", "Data Mining", "Toàn bộ 12.165 luật kết hợp (kèm rule_target) và gán cụm K-Means cho 12.610 offer_id."],
            ["dq_column_audit / dq_dataset_summary", "Data Quality", "Thống kê khuyết thiếu, trùng lặp và kiểm định trước/sau tiền xử lý."],
            ["ml_model_metrics / ml_feature_importance / ml_threshold", "ML Evaluation", "Hợp nhất toàn bộ bảng đánh giá có cột split_protocol ('group_split' vs 'random_split_reference'), kèm baseline luôn chấp nhận."],
            ["v_offer_wide & v_calibration", "Analytical Views", "View nối rộng cho Dashboard và View hiệu chuẩn xác suất theo 10 khoảng 0.1."],
        ],
        columns=["Bảng / View", "Tầng / Quy mô", "Vai trò trong Data Warehouse"],
    )
    add_df_table(doc, dw_schema_df, caption="Bảng 6.5. Lược đồ Data Warehouse chuẩn ANSI SQL (tương thích DuckDB & PostgreSQL)", font_size=8.4, col_widths=[1.9, 1.35, 3.25])

    doc.add_page_break()

    # ======================================================================
    # CHƯƠNG 7: HẠN CHẾ, THẢO LUẬN, NHẬT KÝ THỰC HIỆN & KẾT LUẬN (NHÓM E)
    # ======================================================================
    add_heading_1(doc, "CHƯƠNG 7. HẠN CHẾ, THẢO LUẬN, NHẬT KÝ THỰC HIỆN VÀ KẾT LUẬN")

    add_heading_2(doc, "7.1. Hạn chế và Thảo luận (Nhóm E)")
    add_bullet(
        doc,
        "Trong tập 12.610 dòng sau bỏ trùng lặp, mỗi người trả lời trung bình 22,2 tình huống khác nhau (chỉ có 567 hồ sơ người dùng). "
        "Khi chia ngẫu nhiên (Random Split), gần như toàn bộ người dùng (~560/567) xuất hiện ở cả tập Train lẫn tập Test, khiến các mô hình cây dễ học thuộc đặc điểm từng cá nhân "
        "và cho điểm ROC-AUC lạc quan ở mức ~0,83–0,84. Khi đánh giá trên khách hàng hoàn toàn mới bằng Group Split (0 người trùng), ROC-AUC giảm đáng kể ~0,06–0,08 xuống vùng ~0,75–0,77 "
        "(sau tinh chỉnh đạt 0,765 CV và 0,794–0,798 Holdout). Do đó, Group Split phải được xem là thước đo trung thực hơn cho triển khai thực tế.",
        bold_prefix="1. Nhiều tình huống trên mỗi người trả lời và chênh lệch Random Split vs Group Split: ",
    )
    add_bullet(
        doc,
        "Toàn bộ quá trình lựa chọn kịch bản, mô hình và siêu tham số cuối cùng đều dựa thuần túy trên Cross-Validation 5-fold (ưu tiên GroupKFold trên tập Development 80%), "
        "tuyệt đối không sử dụng tập Holdout Test để chọn mô hình. Độ lệch chuẩn (std) giữa các fold trên GroupKFold vào khoảng ±0,014 đến ±0,021 (cao gấp 3–4 lần so với StratifiedKFold ±0,004–0,007), "
        "phản ánh sự biến động tự nhiên giữa các nhóm khách hàng mới. Xét theo quy tắc sai số chuẩn, các kịch bản S2, S3 và S4 cho hiệu năng tương đương nhau trên các mô hình hàng đầu (Δ ≤ std), "
        "chỉ có S3b_PCA thấp hơn rõ rệt (Δ > std).",
        bold_prefix="2. Lựa chọn mô hình bằng CV và mức dao động giữa các lần chia (std): ",
    )
    add_bullet(
        doc,
        "Do bộ dữ liệu UCI gốc không cung cấp mã định danh người dùng thật (user_id), cột group_id được xây dựng bằng cách gom 13 cột thông tin nhân khẩu học và thói quen "
        "(tính trước khi loại cột car và coi NaN là một giá trị hợp lệ). Đây là phép xấp xỉ tốt nhất có thể cho 'cùng một người', song vẫn tồn tại hạn chế nhỏ về khả năng hai cá nhân khác nhau "
        "tình cờ trùng khớp cả 13 thuộc tính hoặc cùng một người trả lời không nhất quán một thuộc tính nào đó.",
        bold_prefix="3. Phép xấp xỉ hồ sơ người dùng khi thiếu user_id thật: ",
    )

    add_heading_2(doc, "7.2. Nhật ký quá trình thực hiện và xử lý sự cố kỹ thuật")
    log_df = pd.DataFrame(
        [
            ["1. Khảo sát & lập kế hoạch", "Kiểm tra cấu trúc 2 file Excel gốc/tiền xử lý và môi trường Python 3.13; lập implementation_plan.md để duyệt trước khi lập trình."],
            ["2. Cài đặt & ghim thư viện", "Bổ sung openpyxl, seaborn, mlxtend, catboost 1.2.10, tabulate, python-docx và ghim phiên bản chính xác trong requirements.txt (C3)."],
            ["3. Thực thi EDA (01_eda.py)", "Xác nhận 74 dòng trùng lặp khớp chênh lệch 12.684 vs 12.610, car thiếu 99,15%, toCoupon_GEQ5min hằng số và direction_opp đa cộng tuyến."],
            ["4. Xử lý lỗi cột age trộn kiểu", "Phát hiện cột age đọc từ Excel trộn int (21..46) và str (below21, 50plus) gây NaN khi ánh xạ Ordinal → khắc phục bằng .astype(str).str.strip() và kiểm tra toàn vẹn."],
            ["5. Cập nhật ngưỡng 65% / 70%", "Kiểm chứng trực tiếp tại min_support = 65%, min_confidence = 70%; chứng minh tính chất đơn điệu Apriori với Y=1 (56,84%) và lọc Top 15 luật Y=1 & Y=0 đều đạt Confidence ≥ 70%, Lift > 1,2."],
            ["6. Tách module preprocessing.py (C1)", "Chuẩn hóa toàn bộ bước làm sạch/biến đổi vào preprocessing.py (import chuẩn), kiểm chứng 03 & 04 giữ nguyên tuyệt đối các con số chính."],
            ["7. Đánh giá tin cậy (A1, A2, A3)", "Chạy Group Split (567 hồ sơ người dùng), báo cáo Train−Test Overfit Gap và 5-Fold CV toàn bộ pipeline chọn mô hình không nhìn Test."],
            ["8. Tinh chỉnh & Phân tích ngưỡng (B1, B2)", "RandomizedSearchCV trên GroupKFold giảm 55%–85% Overfit Gap cho cả 4 mô hình; xác định ngưỡng tối ưu F1 = 0,41 trên OOF CV."],
            ["9. Đóng gói & Smoke Test (C2, C3, D)", "Đóng gói final_model.joblib & model_schema.json, sửa lỗi pandas 3.x LossySetitemError khi dự đoán dict đơn lẻ, đạt sai khác 2,22e-16 và dọn .gitignore / đường dẫn tương đối."],
            ["10. Xuất báo cáo Word & tóm tắt bước (E)", "Tổng hợp toàn bộ bảng số liệu, 22 biểu đồ 300 DPI vào báo cáo Word và tạo thư mục step_summaries/ ghi nhận từng bước."],
        ],
        columns=["Giai đoạn", "Nội dung triển khai & Xử lý kỹ thuật"],
    )
    add_df_table(doc, log_df, caption="Bảng 7.1. Nhật ký toàn bộ quá trình triển khai và xử lý sự cố", font_size=8.8, col_widths=[1.85, 4.65])

    add_heading_2(doc, "7.3. Kết luận và khuyến nghị ứng dụng thực tiễn")
    add_bullet(
        doc,
        "Triển khai gói mô hình cuối outputs/models/final_model.joblib (đã chọn bằng GroupKFold CV và tinh chỉnh chống overfit, kiểm thử smoke_test sai khác < 1e-6) "
        "cùng schema outputs/models/model_schema.json cho hệ thống demo/dự đoán thời gian thực trên xe. Tùy mục tiêu kinh doanh có thể điều chỉnh ngưỡng quyết định "
        "(0,41 để tối ưu F1/độ phủ khách hàng, 0,50 cho cân bằng Accuracy, hoặc >0,55 để tối ưu Precision).",
        bold_prefix="Về triển khai hệ thống dự báo: ",
    )
    add_bullet(
        doc,
        "Tuyệt đối lọc bỏ việc phát coupon lệch thói quen người dùng (như phát coupon Bar/Coffee House cho nhóm 'never' — tỷ lệ từ chối 81%–89%), "
        "tránh phát coupon hạn 2 giờ khi khách đang vội đi làm hoặc ngược chiều di chuyển.",
        bold_prefix="Về luật nghiệp vụ giảm lãng phí: ",
    )
    add_bullet(
        doc,
        "Ưu tiên ngân sách cho Cụm 1 (khách hàng năng động, tỷ lệ chấp nhận 63,76%), tập trung đẩy mạnh các mã Restaurant(<20) và Carry out & Take away "
        "kèm thời hạn 1 ngày vào khung giờ ăn trưa/tối (2PM, 6PM) hoặc khi khách đi cùng bạn bè để tối đa hóa tỷ lệ chuyển đổi lên trên 85%.",
        bold_prefix="Về cá nhân hóa chiến dịch marketing: ",
    )

    doc.save(REPORT_PATH)
    print(f"[HOÀN TẤT BƯỚC 5] Đã tạo báo cáo Word hoàn chỉnh tại: {REPORT_PATH}")


if __name__ == "__main__":
    main()
