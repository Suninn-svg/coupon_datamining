"""Giai đoạn 6: Dashboard Streamlit 6 trang đọc trực tiếp từ Data Warehouse (DuckDB / PostgreSQL).

Nguyên tắc:
- Mọi dữ liệu phân tích đọc trực tiếp từ Data Warehouse thông qua SQLAlchemy (`warehouse.db`),
  KHÔNG đọc các file CSV báo cáo.
- Mọi con số KPI, biểu đồ và nhận xét đều được tính động từ dữ liệu truy vấn.
- Trang Dự đoán dựng form từ `outputs/models/model_schema.json` và gọi `CouponPredictor.predict_one`
  từ `outputs/models/final_model.joblib` (dùng lại `preprocessing.py`, không viết lại tiền xử lý).

Cách chạy:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import AGE_ORDER, INCOME_ORDER, MODELS_DIR
from warehouse.db import get_warehouse_engine, get_warehouse_url

st.set_page_config(
    page_title="Coupon Recommendation — Data Warehouse Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Bảng màu tối giản dịu mắt
TEAL = "#3D6B68"
CLAY = "#A35247"
SLATE = "#52606D"
SAND = "#C7A27C"
PALETTE = [TEAL, "#6C9A96", CLAY, SAND, "#7A8B99", "#9FB5B2"]

st.markdown(
    """
    <style>
    .stApp { background-color: #F6F6F3; color: #1F272D; }
    section[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E5E6E0; }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF; border: 1px solid #E5E6E0;
        border-radius: 10px; padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_engine():
    return get_warehouse_engine()


@st.cache_data(ttl=300)
def query_df(sql: str) -> pd.DataFrame:
    engine = get_engine()
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)


@st.cache_resource
def load_predictor_and_schema():
    predictor = joblib.load(MODELS_DIR / "final_model.joblib")
    with open(MODELS_DIR / "model_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    return predictor, schema


def _style_fig(fig: go.Figure, height: int = 370) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=42, b=20),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Inter, sans-serif", color="#1F272D", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="#ECEEE8", linecolor="#D7DAD2")
    fig.update_yaxes(gridcolor="#ECEEE8", linecolor="#D7DAD2")
    return fig


def apply_common_filters(df: pd.DataFrame, sel_coupons, sel_exp, sel_travel) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    if sel_coupons:
        mask &= df["coupon"].isin(sel_coupons)
    if sel_exp:
        mask &= df["expiration"].isin(sel_exp)
    if sel_travel:
        mask &= df["travel_time_bin"].isin(sel_travel)
    return df.loc[mask].copy()


# ======================================================================
# TRANG 1: TỔNG QUAN
# ======================================================================
def page_overview(df_filtered: pd.DataFrame, df_all: pd.DataFrame) -> None:
    st.title("1. Tổng quan chiến dịch Mã giảm giá")
    if df_filtered.empty:
        st.warning("Không có dữ liệu phù hợp với bộ lọc hiện tại.")
        return

    n_offers = len(df_filtered)
    n_profiles = df_filtered["profile_id"].nunique()
    accept_rate = df_filtered["accepted"].mean() * 100
    overall_rate = df_all["accepted"].mean() * 100
    avg_proba = df_filtered["proba"].mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số lượt gợi ý", f"{n_offers:,}", f"{n_offers / len(df_all) * 100:.1f}% toàn bộ")
    c2.metric("Hồ sơ người dùng", f"{n_profiles:,}")
    c3.metric("Tỷ lệ chấp nhận thực tế", f"{accept_rate:.2f}%", f"{accept_rate - overall_rate:+.2f} đpt so với tổng")
    c4.metric("Xác suất dự đoán OOF TB", f"{avg_proba:.2f}%")

    # Hàng biểu đồ 1: Coupon & Thời hạn
    col1, col2 = st.columns(2)
    with col1:
        g_cpn = (
            df_filtered.groupby("coupon", as_index=False)
            .agg(offers=("offer_id", "count"), accept_rate=("accepted", "mean"))
            .sort_values("accept_rate", ascending=True)
        )
        g_cpn["accept_pct"] = g_cpn["accept_rate"] * 100
        fig = px.bar(
            g_cpn, x="accept_pct", y="coupon", orientation="h", text=g_cpn["accept_pct"].map(lambda v: f"{v:.1f}%"),
            title="Tỷ lệ chấp nhận (%) theo loại Coupon",
            labels={"accept_pct": "Tỷ lệ chấp nhận (%)", "coupon": ""},
            color_discrete_sequence=[TEAL],
        )
        fig.update_traces(textposition="outside")
        fig.update_xaxes(range=[0, min(105, g_cpn["accept_pct"].max() + 14)])
        st.plotly_chart(_style_fig(fig), width="stretch")

    with col2:
        g_exp = (
            df_filtered.groupby(["coupon", "expiration"], as_index=False)
            .agg(accept_rate=("accepted", "mean"), offers=("offer_id", "count"))
        )
        g_exp["accept_pct"] = g_exp["accept_rate"] * 100
        fig = px.bar(
            g_exp, x="coupon", y="accept_pct", color="expiration", barmode="group",
            title="Tỷ lệ chấp nhận (%) theo Coupon × Thời hạn",
            labels={"accept_pct": "Tỷ lệ chấp nhận (%)", "coupon": "", "expiration": "Thời hạn"},
            color_discrete_sequence=[TEAL, CLAY],
        )
        st.plotly_chart(_style_fig(fig), width="stretch")

    # Hàng biểu đồ 2: Khoảng cách, Khung giờ, Thời tiết
    col3, col4, col5 = st.columns(3)
    for col, feat, title, order in [
        (col3, "travel_time_bin", "Theo khoảng cách di chuyển", ["5-15min", "15-25min", "25min+"]),
        (col4, "time", "Theo khung giờ", ["7AM", "10AM", "2PM", "6PM", "10PM"]),
        (col5, "weather", "Theo thời tiết", ["Sunny", "Rainy", "Snowy"]),
    ]:
        with col:
            g = df_filtered.groupby(feat, as_index=False).agg(accept_rate=("accepted", "mean"), offers=("offer_id", "count"))
            g["accept_pct"] = g["accept_rate"] * 100
            fig = px.bar(
                g, x=feat, y="accept_pct", text=g["accept_pct"].map(lambda v: f"{v:.1f}%"),
                category_orders={feat: order},
                title=title,
                labels={"accept_pct": "Tỷ lệ (%)", feat: ""},
                color_discrete_sequence=[TEAL],
            )
            fig.update_traces(textposition="outside")
            fig.update_yaxes(range=[0, min(105, g["accept_pct"].max() + 14)])
            st.plotly_chart(_style_fig(fig, height=330), width="stretch")

    # Nhận xét động
    best_cpn = g_cpn.iloc[-1]
    worst_cpn = g_cpn.iloc[0]
    st.info(
        f"**Nhận xét tự động từ dữ liệu đang lọc ({n_offers:,} lượt):** "
        f"Loại coupon có tỷ lệ chấp nhận cao nhất là **{best_cpn['coupon']}** ({best_cpn['accept_pct']:.1f}%, {int(best_cpn['offers']):,} lượt), "
        f"thấp nhất là **{worst_cpn['coupon']}** ({worst_cpn['accept_pct']:.1f}%, {int(worst_cpn['offers']):,} lượt)."
    )


# ======================================================================
# TRANG 2: HỒ SƠ NGƯỜI DÙNG & CỤM
# ======================================================================
def page_user_profile(df_filtered: pd.DataFrame) -> None:
    st.title("2. Hồ sơ người dùng & Phân cụm hành vi")
    if df_filtered.empty:
        st.warning("Không có dữ liệu phù hợp với bộ lọc hiện tại.")
        return

    col1, col2 = st.columns(2)
    with col1:
        g_age = df_filtered.groupby("age", as_index=False).agg(offers=("offer_id", "count"), accept_rate=("accepted", "mean"))
        g_age["accept_pct"] = g_age["accept_rate"] * 100
        fig = px.bar(
            g_age, x="age", y="accept_pct", category_orders={"age": AGE_ORDER},
            text=g_age["accept_pct"].map(lambda v: f"{v:.1f}%"),
            title="Tỷ lệ chấp nhận (%) theo nhóm tuổi",
            labels={"accept_pct": "Tỷ lệ (%)", "age": "Nhóm tuổi"},
            color_discrete_sequence=[TEAL],
        )
        fig.update_traces(textposition="outside")
        fig.update_yaxes(range=[0, min(105, g_age["accept_pct"].max() + 14)])
        st.plotly_chart(_style_fig(fig), width="stretch")

    with col2:
        g_inc = df_filtered.groupby("income", as_index=False).agg(offers=("offer_id", "count"), accept_rate=("accepted", "mean"))
        g_inc["accept_pct"] = g_inc["accept_rate"] * 100
        fig = px.bar(
            g_inc, x="accept_pct", y="income", orientation="h", category_orders={"income": INCOME_ORDER},
            text=g_inc["accept_pct"].map(lambda v: f"{v:.1f}%"),
            title="Tỷ lệ chấp nhận (%) theo bậc thu nhập",
            labels={"accept_pct": "Tỷ lệ (%)", "income": ""},
            color_discrete_sequence=["#5C8A86"],
        )
        fig.update_traces(textposition="outside")
        fig.update_xaxes(range=[0, min(105, g_inc["accept_pct"].max() + 14)])
        st.plotly_chart(_style_fig(fig), width="stretch")

    # Top nghề nghiệp
    g_occ = (
        df_filtered.groupby("occupation", as_index=False)
        .agg(offers=("offer_id", "count"), profiles=("profile_id", "nunique"), accept_rate=("accepted", "mean"))
        .sort_values("offers", ascending=False)
        .head(12)
        .sort_values("accept_rate", ascending=True)
    )
    g_occ["accept_pct"] = g_occ["accept_rate"] * 100
    fig_occ = px.bar(
        g_occ, x="accept_pct", y="occupation", orientation="h",
        text=g_occ.apply(lambda r: f"{r['accept_pct']:.1f}% (n={int(r['offers'])})", axis=1),
        title="Top 12 nghề nghiệp phổ biến nhất và tỷ lệ chấp nhận (%)",
        labels={"accept_pct": "Tỷ lệ chấp nhận (%)", "occupation": ""},
        color_discrete_sequence=[SLATE],
    )
    fig_occ.update_traces(textposition="outside")
    fig_occ.update_xaxes(range=[0, min(110, g_occ["accept_pct"].max() + 18)])
    st.plotly_chart(_style_fig(fig_occ, height=420), width="stretch")

    # Theo cụm khách hàng (dm_cluster)
    st.subheader("Phân tích theo Cụm khách hàng (dm_cluster)")
    g_cl = (
        df_filtered.groupby(["cluster_id", "cluster_algorithm"], as_index=False)
        .agg(
            offers=("offer_id", "count"),
            profiles=("profile_id", "nunique"),
            accept_rate=("accepted", "mean"),
            avg_proba=("proba", "mean"),
            has_children_pct=("has_children", "mean"),
        )
        .sort_values("cluster_id")
    )
    g_cl["accept_pct"] = (g_cl["accept_rate"] * 100).round(2)
    g_cl["avg_proba_pct"] = (g_cl["avg_proba"] * 100).round(2)
    g_cl["has_children_pct"] = (g_cl["has_children_pct"] * 100).round(1)
    g_cl["cluster_name"] = g_cl["cluster_id"].map(lambda c: f"Cụm {int(c)}")

    c_left, c_right = st.columns([1.2, 1.8])
    with c_left:
        fig_cl = px.bar(
            g_cl, x="cluster_name", y="accept_pct", text=g_cl["accept_pct"].map(lambda v: f"{v:.1f}%"),
            title="Tỷ lệ chấp nhận (%) theo cụm",
            labels={"cluster_name": "", "accept_pct": "Tỷ lệ chấp nhận (%)"},
            color="cluster_name",
            color_discrete_sequence=PALETTE,
        )
        fig_cl.update_layout(showlegend=False)
        fig_cl.update_traces(textposition="outside")
        fig_cl.update_yaxes(range=[0, min(105, g_cl["accept_pct"].max() + 14)])
        st.plotly_chart(_style_fig(fig_cl, height=340), width="stretch")
    with c_right:
        st.dataframe(
            g_cl[["cluster_name", "cluster_algorithm", "offers", "profiles", "accept_pct", "avg_proba_pct", "has_children_pct"]].rename(
                columns={
                    "cluster_name": "Cụm",
                    "cluster_algorithm": "Thuật toán",
                    "offers": "Số lượt gợi ý",
                    "profiles": "Số hồ sơ",
                    "accept_pct": "Chấp nhận (%)",
                    "avg_proba_pct": "Xác suất OOF (%)",
                    "has_children_pct": "Có con nhỏ (%)",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        top_cl = g_cl.loc[g_cl["accept_pct"].idxmax()]
        low_cl = g_cl.loc[g_cl["accept_pct"].idxmin()]
        st.caption(
            f"Cụm có tỷ lệ chấp nhận cao nhất là **{top_cl['cluster_name']}** ({top_cl['accept_pct']:.2f}%), "
            f"cao hơn **{top_cl['accept_pct'] - low_cl['accept_pct']:.2f} điểm %** so với **{low_cl['cluster_name']}** ({low_cl['accept_pct']:.2f}%)."
        )


# ======================================================================
# TRANG 3: CHẤT LƯỢNG DỮ LIỆU
# ======================================================================
def page_data_quality() -> None:
    st.title("3. Chất lượng dữ liệu — Trước và Sau tiền xử lý")

    dq_sum = query_df("SELECT * FROM dq_dataset_summary")
    dq_audit = query_df("SELECT * FROM dq_column_audit ORDER BY missing_count DESC, column_name ASC")
    stg_cnt = int(query_df("SELECT COUNT(*) AS c FROM stg_coupon_raw")["c"].iloc[0])
    core_cnt = int(query_df("SELECT COUNT(*) AS c FROM core_coupon_clean")["c"].iloc[0])
    n_profiles = int(query_df("SELECT COUNT(*) AS c FROM dim_user_profile")["c"].iloc[0])
    stg_y = float(query_df("SELECT AVG(CAST(y AS DOUBLE PRECISION)) AS r FROM stg_coupon_raw")["r"].iloc[0]) * 100
    core_y = float(query_df("SELECT AVG(CAST(y AS DOUBLE PRECISION)) AS r FROM core_coupon_clean")["r"].iloc[0]) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Staging gốc (stg_coupon_raw)", f"{stg_cnt:,} dòng")
    c2.metric("Sau làm sạch (core_coupon_clean)", f"{core_cnt:,} dòng", f"Loại {stg_cnt - core_cnt} trùng lặp")
    c3.metric("Hồ sơ người dùng (dim_user_profile)", f"{n_profiles:,}")
    c4.metric("Tỷ lệ Y=1 (Staging → Core)", f"{core_y:.2f}%", f"{core_y - stg_y:+.2f} đpt")

    col1, col2 = st.columns(2)
    with col1:
        miss_df = dq_audit[dq_audit["missing_count"] > 0].sort_values("missing_pct", ascending=True)
        fig = px.bar(
            miss_df, x="missing_pct", y="column_name", orientation="h",
            text=miss_df.apply(lambda r: f"{int(r['missing_count']):,} ({r['missing_pct']:.2f}%)", axis=1),
            title="Giá trị khuyết thiếu ở dữ liệu gốc (stg_coupon_raw)",
            labels={"missing_pct": "Tỷ lệ thiếu (%)", "column_name": ""},
            color_discrete_sequence=[CLAY],
        )
        fig.update_traces(textposition="outside")
        fig.update_xaxes(range=[0, 120])
        st.plotly_chart(_style_fig(fig), width="stretch")

    with col2:
        # Đối chiếu số lượng 'Unknown' ở 5 cột thói quen sau khi nạp vào core_coupon_clean
        unk_df = query_df(
            """
            SELECT 'Bar' AS col_name, SUM(CASE WHEN bar = 'Unknown' THEN 1 ELSE 0 END) AS unknown_count FROM core_coupon_clean
            UNION ALL SELECT 'CoffeeHouse', SUM(CASE WHEN coffeehouse = 'Unknown' THEN 1 ELSE 0 END) FROM core_coupon_clean
            UNION ALL SELECT 'CarryAway', SUM(CASE WHEN carryaway = 'Unknown' THEN 1 ELSE 0 END) FROM core_coupon_clean
            UNION ALL SELECT 'RestaurantLessThan20', SUM(CASE WHEN restaurantlessthan20 = 'Unknown' THEN 1 ELSE 0 END) FROM core_coupon_clean
            UNION ALL SELECT 'Restaurant20To50', SUM(CASE WHEN restaurant20to50 = 'Unknown' THEN 1 ELSE 0 END) FROM core_coupon_clean
            """
        )
        fig_u = px.bar(
            unk_df, x="col_name", y="unknown_count", text="unknown_count",
            title="Số dòng gắn nhãn 'Unknown' trong core_coupon_clean (Warehouse)",
            labels={"col_name": "Cột thói quen", "unknown_count": "Số dòng 'Unknown'"},
            color_discrete_sequence=[TEAL],
        )
        fig_u.update_traces(textposition="outside")
        st.plotly_chart(_style_fig(fig_u), width="stretch")

    st.subheader("Tổng quan kiểm định chất lượng dữ liệu (dq_dataset_summary & dq_column_audit)")
    st.dataframe(dq_sum, width="stretch", hide_index=True)
    st.dataframe(dq_audit, width="stretch", hide_index=True)


# ======================================================================
# TRANG 4: HIỆU QUẢ MÔ HÌNH
# ======================================================================
def page_model_performance() -> None:
    st.title("4. Hiệu quả Mô hình, Chống Overfit & Calibration")

    mrun = query_df("SELECT * FROM model_run")
    metrics = query_df("SELECT * FROM ml_model_metrics")
    fi_df = query_df("SELECT * FROM ml_feature_importance")
    th_df = query_df("SELECT * FROM ml_threshold ORDER BY threshold")
    cal_df = query_df("SELECT * FROM v_calibration ORDER BY bin_idx")

    if not mrun.empty:
        mr = mrun.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mô hình OOF chính", str(mr["model_name"]))
        c2.metric("OOF ROC-AUC (GroupKFold 5)", f"{mr['oof_roc_auc']:.4f}", f"CV tham chiếu: {mr['ref_dev_cv_auc']:.4f}")
        c3.metric("OOF Accuracy (@0.50)", f"{mr['oof_accuracy']:.4f}")
        c4.metric(f"OOF F1 (@0.50 / @{mr['opt_threshold']:.2f})", f"{mr['oof_f1']:.4f} / {mr['oof_f1_at_opt_threshold']:.4f}")
        st.caption(f"Ghi chú phương pháp luận: {mr['note']}")

    # 1. Random Split vs Group Split (kèm std)
    st.subheader("So sánh Random Split vs Group Split (Thước đo khách hàng mới)")
    grp_m = metrics[metrics["source_table"] == "group_split_comparison"].copy()
    if not grp_m.empty:
        proto_choice = st.radio(
            "Chọn giao thức đánh giá:",
            options=sorted(grp_m["protocol"].map(lambda s: s.split(" | ")[0]).unique().tolist()),
            horizontal=True,
        )
        sub_g = grp_m[grp_m["protocol"].str.startswith(proto_choice)].copy()
        sub_g["split_label"] = sub_g["protocol"].map(lambda s: s.split(" | ")[-1])
        fig_g = px.bar(
            sub_g, x="model", y="roc_auc", color="split_label", error_y="roc_auc_std", barmode="group",
            title=f"ROC-AUC (mean ± std) — {proto_choice}",
            labels={"model": "", "roc_auc": "ROC-AUC", "split_label": "Cách chia"},
            color_discrete_sequence=[SLATE, TEAL, CLAY],
        )
        fig_g.update_yaxes(range=[0.45, 0.92])
        st.plotly_chart(_style_fig(fig_g), width="stretch")
        st.dataframe(
            sub_g[["split_label", "model", "accuracy", "accuracy_std", "f1_score", "f1_std", "roc_auc", "roc_auc_std", "gap_auc"]],
            width="stretch",
            hide_index=True,
        )

    # 2. Overfit Gap (Trước & Sau tinh chỉnh siêu tham số)
    col_a, col_b = st.columns(2)
    with col_a:
        tune_m = metrics[metrics["source_table"] == "hyperparameter_tuning"].copy()
        if not tune_m.empty:
            fig_t = px.bar(
                tune_m, x="model", y="gap_auc", color="stage", barmode="group",
                text=tune_m["gap_auc"].map(lambda v: f"{v:.4f}"),
                title="Giảm Overfit Gap (Train − Test AUC): Trước vs Sau Tune",
                labels={"model": "", "gap_auc": "Overfit Gap (AUC)", "stage": "Giai đoạn"},
                color_discrete_sequence=[CLAY, TEAL],
            )
            fig_t.update_traces(textposition="outside")
            st.plotly_chart(_style_fig(fig_t), width="stretch")

    with col_b:
        if not fi_df.empty:
            src_opts = fi_df["source_name"].unique().tolist()
            fi_src = st.selectbox("Nguồn Feature Importance:", src_opts, index=0)
            top_fi = fi_df[fi_df["source_name"] == fi_src].sort_values("importance", ascending=False).head(15).iloc[::-1]
            fig_fi = px.bar(
                top_fi, x="importance", y="feature_name", orientation="h",
                title=f"Top 15 Đặc trưng quan trọng ({fi_src})",
                labels={"importance": "Độ quan trọng", "feature_name": ""},
                color_discrete_sequence=[TEAL],
            )
            st.plotly_chart(_style_fig(fig_fi, height=340), width="stretch")

    # 3. Ngưỡng quyết định & Calibration
    col_c, col_d = st.columns(2)
    with col_c:
        if not th_df.empty:
            best_row = th_df.loc[th_df["oof_f1"].idxmax()]
            fig_th = go.Figure()
            fig_th.add_trace(go.Scatter(x=th_df["threshold"], y=th_df["oof_precision"], name="Precision", line=dict(color=SLATE, width=2)))
            fig_th.add_trace(go.Scatter(x=th_df["threshold"], y=th_df["oof_recall"], name="Recall", line=dict(color=CLAY, width=2)))
            fig_th.add_trace(go.Scatter(x=th_df["threshold"], y=th_df["oof_f1"], name="F1-Score", line=dict(color=TEAL, width=3)))
            fig_th.add_vline(x=0.50, line_dash="dash", line_color="gray", annotation_text="0.50")
            fig_th.add_vline(x=float(best_row["threshold"]), line_dash="dot", line_color=CLAY, annotation_text=f"Opt F1={best_row['threshold']:.2f}")
            fig_th.update_layout(title="Precision / Recall / F1 theo ngưỡng (OOF CV)", xaxis_title="Ngưỡng quyết định", yaxis_title="Độ đo")
            st.plotly_chart(_style_fig(fig_th), width="stretch")

    with col_d:
        if not cal_df.empty:
            fig_cal = go.Figure()
            fig_cal.add_trace(
                go.Scatter(
                    x=cal_df["avg_predicted_proba"],
                    y=cal_df["actual_accept_rate"],
                    mode="lines+markers",
                    name="OOF thực tế",
                    marker=dict(size=9, color=TEAL),
                    line=dict(color=TEAL, width=2.5),
                    text=cal_df.apply(lambda r: f"Bin {r['proba_bin']} (n={int(r['n_offers'])})", axis=1),
                )
            )
            fig_cal.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Hiệu chuẩn lý tưởng", line=dict(dash="dash", color="gray"))
            )
            fig_cal.update_layout(
                title="Đường cong hiệu chuẩn (v_calibration — OOF GroupKFold)",
                xaxis_title="Xác suất dự đoán trung bình",
                yaxis_title="Tỷ lệ chấp nhận thực tế",
                xaxis=dict(range=[0, 1]),
                yaxis=dict(range=[0, 1]),
            )
            st.plotly_chart(_style_fig(fig_cal), width="stretch")

    with st.expander("Xem bảng chi tiết hiệu chuẩn (v_calibration) & so sánh kịch bản CV"):
        st.dataframe(cal_df, width="stretch", hide_index=True)
        cv_sc = metrics[metrics["source_table"] == "cv_scenario_comparison"]
        st.dataframe(cv_sc[["protocol", "scenario", "model", "roc_auc", "roc_auc_std", "f1_score", "note"]], width="stretch", hide_index=True)


# ======================================================================
# TRANG 5: LUẬT KẾT HỢP & CỤM
# ======================================================================
def page_rules_and_clusters() -> None:
    st.title("5. Luật kết hợp & Cụm hành vi (INSIGHT mô tả)")
    st.caption("Các luật kết hợp và cụm khách hàng được khai thác cho mục đích giải thích nghiệp vụ, không đưa làm đặc trưng vào mô hình phân lớp chính.")

    rules_df = query_df("SELECT * FROM dm_rules")
    c1, c2, c3 = st.columns(3)
    target_opt = c1.selectbox("Hệ quả luật (rule_target):", ["Y=1", "Y=0", "khác"], index=0)
    min_conf = c2.slider("Lọc Confidence tối thiểu:", 0.70, 0.95, 0.70, 0.01)
    min_lift = c3.slider("Lọc Lift tối thiểu:", 1.20, 2.10, 1.20, 0.05)

    sub = rules_df[
        (rules_df["rule_target"] == target_opt)
        & (rules_df["confidence"] >= min_conf)
        & (rules_df["lift"] >= min_lift)
    ].sort_values(by=["lift", "confidence", "support"], ascending=False)

    st.metric(f"Số luật thỏa điều kiện ({target_opt})", f"{len(sub):,}")

    if not sub.empty:
        top15 = sub.head(15).copy()
        action_txt = "chấp nhận mã giảm giá (Y=1)" if target_opt == "Y=1" else ("từ chối mã giảm giá (Y=0)" if target_opt == "Y=0" else f"thỏa {target_opt}")
        top15["diễn_giải"] = top15.apply(
            lambda r: f"Khi [{r['antecedents']}], xác suất {action_txt} đạt {r['confidence']*100:.1f}% (gấp {r['lift']:.2f} lần trung bình).",
            axis=1,
        )

        fig_sc = px.scatter(
            sub.head(200), x="support", y="confidence", color="lift", size="lift",
            hover_data=["antecedents", "consequents"],
            title=f"Phân bố Support – Confidence – Lift (Hệ quả {target_opt})",
            color_continuous_scale="Teal" if target_opt == "Y=1" else "Reds",
        )
        st.plotly_chart(_style_fig(fig_sc, height=340), width="stretch")

        st.dataframe(
            top15[["antecedents", "consequents", "support", "confidence", "lift", "diễn_giải"]].rename(
                columns={
                    "antecedents": "Tiền đề (Antecedents)",
                    "consequents": "Hệ quả",
                    "support": "Support",
                    "confidence": "Confidence",
                    "lift": "Lift",
                    "diễn_giải": "Diễn giải thực tiễn",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Không có luật nào thỏa bộ lọc hiện tại — hãy hạ nhẹ ngưỡng Confidence hoặc Lift.")

    # Tổng hợp nhanh các cụm từ DW
    st.subheader("Hồ sơ tóm tắt các cụm khách hàng (từ v_offer_wide)")
    cl_summary = query_df(
        """
        SELECT
            cluster_id,
            cluster_algorithm,
            COUNT(*) AS total_offers,
            COUNT(DISTINCT profile_id) AS unique_profiles,
            ROUND(AVG(CAST(accepted AS DOUBLE PRECISION)) * 100.0, 2) AS accept_rate_pct,
            ROUND(AVG(CAST(has_children AS DOUBLE PRECISION)) * 100.0, 1) AS has_children_pct
        FROM v_offer_wide
        GROUP BY cluster_id, cluster_algorithm
        ORDER BY cluster_id
        """
    )
    st.dataframe(cl_summary, width="stretch", hide_index=True)


# ======================================================================
# TRANG 6: DỰ ĐOÁN (DỰNG FORM TỪ model_schema.json)
# ======================================================================
def page_predict() -> None:
    st.title("6. Dự đoán tình huống mới (CouponPredictor)")
    predictor, schema = load_predictor_and_schema()
    meta = schema.get("model_metadata", {})
    opt_th = float(meta.get("optimal_threshold_f1", 0.41))

    st.warning(
        "**Lưu ý quan trọng:** Mô hình đóng gói `final_model.joblib` đã được **refit trên toàn bộ 12.610 dòng** "
        "sau khi chọn và tinh chỉnh bằng GroupKFold CV. Do đó, **KHÔNG dùng các dòng dữ liệu gốc để minh họa độ chính xác** "
        "trên trang này; độ chính xác khách quan trên khách hàng mới được trình bày ở Trang 4 (GroupKFold CV & OOF)."
    )

    features_spec = schema["features"]
    groups = [
        ("Ngữ cảnh chuyến đi", ["destination", "passenger", "weather", "temperature", "time"]),
        ("Mã giảm giá & Khoảng cách", ["coupon", "expiration", "toCoupon_GEQ15min", "toCoupon_GEQ25min", "direction_same"]),
        ("Hồ sơ khách hàng", ["gender", "age", "maritalStatus", "has_children", "education", "occupation", "income"]),
        ("Thói quen ghé thăm (lần/tháng)", ["Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20", "Restaurant20To50"]),
    ]

    threshold = st.slider(
        f"Ngưỡng quyết định (mặc định 0.50; ngưỡng tối ưu F1 từ CV là {opt_th:.2f})",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.01,
    )

    with st.form("predict_form"):
        record = {}
        for grp_title, cols in groups:
            st.markdown(f"**{grp_title}**")
            ui_cols = st.columns(3)
            for i, col_name in enumerate(cols):
                spec = features_spec[col_name]
                opts = list(spec["allowed_values"])
                if spec.get("nullable"):
                    opts = [None] + opts
                with ui_cols[i % 3]:
                    val = st.selectbox(
                        col_name,
                        options=opts,
                        index=1 if spec.get("nullable") and len(opts) > 1 else 0,
                        format_func=lambda x: "(Trống — impute mode)" if x is None else str(x),
                        key=f"pred_{col_name}",
                    )
                    record[col_name] = val

        submitted = st.form_submit_button("Dự đoán khả năng chấp nhận", type="primary")

    if submitted:
        try:
            res = predictor.predict_one(record, threshold=threshold)
            prob = res["probability_accept"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Xác suất chấp nhận P(Y = 1)", f"{prob * 100:.2f}%")
            c2.metric("Kết luận", res["label"])
            c3.metric("Ngưỡng đang dùng", f"{res['threshold_used']:.2f}")
            st.progress(min(1.0, max(0.0, prob)))
        except Exception as exc:
            st.error(f"Đầu vào không hợp lệ: {exc}")


# ======================================================================
# ĐIỀU HƯỚNG CHÍNH & BỘ LỌC DÙNG CHUNG
# ======================================================================
def main() -> None:
    st.sidebar.title("Coupon DW Dashboard")
    st.sidebar.caption(f"Nguồn: `{get_warehouse_url().split('///')[-1].split('/')[-1]}`")

    pages = [
        "1. Tổng quan",
        "2. Hồ sơ người dùng",
        "3. Chất lượng dữ liệu",
        "4. Hiệu quả mô hình",
        "5. Luật và Cụm",
        "6. Dự đoán",
    ]
    selected_page = st.sidebar.radio("Điều hướng trang", pages, index=0)

    df_wide = query_df("SELECT * FROM v_offer_wide")

    # Bộ lọc chung cho Trang 1 và Trang 2
    sel_coupons, sel_exp, sel_travel = [], [], []
    if selected_page in (pages[0], pages[1]):
        st.sidebar.markdown("---")
        st.sidebar.subheader("Bộ lọc chung (Trang 1 & 2)")
        all_coupons = sorted(df_wide["coupon"].dropna().unique().tolist())
        all_exp = sorted(df_wide["expiration"].dropna().unique().tolist())
        all_travel = ["5-15min", "15-25min", "25min+"]

        sel_coupons = st.sidebar.multiselect("Loại Coupon", all_coupons, default=all_coupons)
        sel_exp = st.sidebar.multiselect("Thời hạn", all_exp, default=all_exp)
        sel_travel = st.sidebar.multiselect("Khoảng cách", all_travel, default=all_travel)

    df_filtered = apply_common_filters(df_wide, sel_coupons, sel_exp, sel_travel)

    if selected_page == pages[0]:
        page_overview(df_filtered, df_wide)
    elif selected_page == pages[1]:
        page_user_profile(df_filtered)
    elif selected_page == pages[2]:
        page_data_quality()
    elif selected_page == pages[3]:
        page_model_performance()
    elif selected_page == pages[4]:
        page_rules_and_clusters()
    elif selected_page == pages[5]:
        page_predict()


if __name__ == "__main__":
    main()
