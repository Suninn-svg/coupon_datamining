"""Dashboard & Giao diện dự đoán hợp nhất bằng Streamlit (đọc trực tiếp từ Data Warehouse).

Tính năng:
- Trang 1..5: Phân tích toàn diện đọc 100% từ Data Warehouse (DuckDB / PostgreSQL qua SQLAlchemy),
  KHÔNG đọc các file CSV báo cáo; mọi số liệu & nhận xét tính động.
- Trang 6 (Dự đoán):
  + Nhập tay đủ 22 thông số theo `outputs/models/model_schema.json`, kèm 3 tình huống mẫu chọn nhanh
    và thanh trượt ngưỡng quyết định (mặc định 0.50; hiển thị ngưỡng tối ưu F1 từ CV như tùy chọn).
  + Tải file CSV dự đoán hàng loạt (có nút tải CSV mẫu từ Warehouse, lọc kết quả, tải kết quả CSV,
    biểu đồ phân bố xác suất và tự động tính Accuracy/Precision/Recall/F1/ROC-AUC + Confusion Matrix
    nếu file CSV tải lên có sẵn cột nhãn Y).
- Phong cách tối giản dịu mắt (warm alabaster #F6F6F3, trắng #FFFFFF, xanh rêu trầm #3D6B68, đất nung dịu #A35247).

Cách chạy:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import AGE_ORDER, COUPON_TO_FREQ_COL, INCOME_ORDER, MODELS_DIR
from preprocessing import RAW_INPUT_FEATURES, normalize_column_names
from warehouse.db import get_warehouse_engine, get_warehouse_url

st.set_page_config(
    page_title="Coupon Predictor — Streamlit Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Bảng màu tối giản (không rực rỡ, không quá tối)
TEAL = "#3D6B68"
CLAY = "#A35247"
SLATE = "#52606D"
SAND = "#C7A27C"
PALETTE = [TEAL, "#6C9A96", CLAY, SAND, "#7A8B99", "#9FB5B2"]

PRESETS = {
    "Dễ chấp nhận": {
        "destination": "No Urgent Place",
        "passenger": "Friend(s)",
        "weather": "Sunny",
        "temperature": 80,
        "time": "2PM",
        "coupon": "Restaurant(<20)",
        "expiration": "1d",
        "gender": "Male",
        "age": "26",
        "maritalStatus": "Single",
        "has_children": 0,
        "education": "Bachelors degree",
        "occupation": "Computer & Mathematical",
        "income": "$50000 - $62499",
        "Bar": "1~3",
        "CoffeeHouse": "1~3",
        "CarryAway": "4~8",
        "RestaurantLessThan20": "4~8",
        "Restaurant20To50": "1~3",
        "toCoupon_GEQ15min": 0,
        "toCoupon_GEQ25min": 0,
        "direction_same": 1,
    },
    "Dễ từ chối": {
        "destination": "Work",
        "passenger": "Alone",
        "weather": "Rainy",
        "temperature": 30,
        "time": "7AM",
        "coupon": "Bar",
        "expiration": "2h",
        "gender": "Female",
        "age": "41",
        "maritalStatus": "Married partner",
        "has_children": 1,
        "education": "Graduate degree (Masters or Doctorate)",
        "occupation": "Education&Training&Library",
        "income": "$75000 - $87499",
        "Bar": "never",
        "CoffeeHouse": "less1",
        "CarryAway": "1~3",
        "RestaurantLessThan20": "1~3",
        "Restaurant20To50": "less1",
        "toCoupon_GEQ15min": 1,
        "toCoupon_GEQ25min": 1,
        "direction_same": 0,
    },
    "Trung tính": {
        "destination": "Home",
        "passenger": "Partner",
        "weather": "Sunny",
        "temperature": 55,
        "time": "6PM",
        "coupon": "Coffee House",
        "expiration": "1d",
        "gender": "Female",
        "age": "31",
        "maritalStatus": "Unmarried partner",
        "has_children": 0,
        "education": "Some college - no degree",
        "occupation": "Sales & Related",
        "income": "$37500 - $49999",
        "Bar": "less1",
        "CoffeeHouse": "less1",
        "CarryAway": "1~3",
        "RestaurantLessThan20": "1~3",
        "Restaurant20To50": "less1",
        "toCoupon_GEQ15min": 1,
        "toCoupon_GEQ25min": 0,
        "direction_same": 0,
    },
}

st.markdown(
    """
    <style>
    .stApp { background-color: #F6F6F3; color: #1F272D; }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E5E6E0;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E6E0;
        border-radius: 10px;
        padding: 12px 16px;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E6E0;
        border-radius: 8px 8px 0 0;
        padding: 8px 16px;
        color: #52606D;
    }
    .stTabs [aria-selected="true"] {
        color: #3D6B68 !important;
        border-bottom: 2px solid #3D6B68 !important;
        font-weight: 600;
    }
    div.stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
        background-color: #3D6B68;
        border-color: #3D6B68;
        color: #FFFFFF;
    }
    div.stButton > button[kind="primary"]:hover,
    div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
        background-color: #2F5653;
        border-color: #2F5653;
    }
    .result-banner {
        background-color: #FFFFFF;
        border: 1px solid #E5E6E0;
        border-left: 4px solid #3D6B68;
        border-radius: 10px;
        padding: 16px 20px;
        margin: 10px 0 14px;
    }
    .result-banner.reject {
        border-left-color: #A35247;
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


@st.cache_data(ttl=300)
def build_sample_csv_bytes() -> bytes:
    """Tạo file CSV mẫu 30 dòng trực tiếp từ Data Warehouse (không đọc file CSV ngoài)."""
    df_sample = query_df(
        """
        SELECT
            destination, passenger, weather, temperature, time,
            coupon, expiration, gender, age,
            maritalstatus AS "maritalStatus",
            has_children, education, occupation, income,
            bar AS "Bar",
            coffeehouse AS "CoffeeHouse",
            carryaway AS "CarryAway",
            restaurantlessthan20 AS "RestaurantLessThan20",
            restaurant20to50 AS "Restaurant20To50",
            tocoupon_geq15min AS "toCoupon_GEQ15min",
            tocoupon_geq25min AS "toCoupon_GEQ25min",
            direction_same,
            accepted AS "Y"
        FROM v_offer_wide
        WHERE bar <> 'Unknown' AND coffeehouse <> 'Unknown'
          AND carryaway <> 'Unknown' AND restaurantlessthan20 <> 'Unknown'
          AND restaurant20to50 <> 'Unknown'
        ORDER BY offer_id
        LIMIT 30
        """
    )
    return df_sample.to_csv(index=False).encode("utf-8-sig")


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

    col1, col2 = st.columns(2)
    with col1:
        g_cpn = (
            df_filtered.groupby("coupon", as_index=False)
            .agg(offers=("offer_id", "count"), accept_rate=("accepted", "mean"))
            .sort_values("accept_rate", ascending=True)
        )
        g_cpn["accept_pct"] = g_cpn["accept_rate"] * 100
        fig = px.bar(
            g_cpn, x="accept_pct", y="coupon", orientation="h",
            text=g_cpn["accept_pct"].map(lambda v: f"{v:.1f}%"),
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

    with st.expander("Xem bảng chi tiết hiệu chuẩn (v_calibration), Holdout cuối & so sánh kịch bản CV"):
        st.dataframe(cal_df, width="stretch", hide_index=True)
        hold_m = metrics[metrics["source_table"] == "cv_final_holdout_report"]
        if not hold_m.empty:
            st.markdown("**Holdout Test niêm phong (kèm Always Accept Baseline):**")
            st.dataframe(hold_m[["model", "scenario", "accuracy", "precision_score", "recall_score", "f1_score", "roc_auc", "gap_auc"]], width="stretch", hide_index=True)
        cv_sc = metrics[metrics["source_table"] == "cv_scenario_comparison"]
        st.markdown("**So sánh kịch bản qua 5-Fold CV (quy tắc std):**")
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
# TRANG 6: DỰ ĐOÁN (NHẬP TAY 22 THÔNG SỐ + TẢI FILE CSV HÀNG LOẠT)
# ======================================================================
def _extract_signals(record: dict) -> list[str]:
    signals = []
    coupon_val = record.get("coupon")
    freq_col = COUPON_TO_FREQ_COL.get(coupon_val)
    habit_val = record.get(freq_col) if freq_col else None
    if freq_col and habit_val is not None:
        if habit_val in ("1~3", "4~8", "gt8"):
            signals.append(f"Khớp thói quen: thường ghé `{freq_col}` ({habit_val}/tháng).")
        elif habit_val == "never":
            signals.append(f"Lệch thói quen: chưa từng ghé `{freq_col}` (never).")
        else:
            signals.append(f"Tần suất ghé `{freq_col}` thấp ({habit_val}/tháng).")
    if record.get("expiration") == "1d":
        signals.append("Thời hạn dài (`1d`) làm tăng khả năng chấp nhận.")
    elif record.get("expiration") == "2h":
        signals.append("Thời hạn ngắn (`2h`) tạo áp lực thời gian.")
    if str(record.get("toCoupon_GEQ25min")) == "1":
        signals.append("Khoảng cách xa (≥ 25 phút) thường làm giảm tỷ lệ dùng mã.")
    elif str(record.get("direction_same")) == "1":
        signals.append("Cùng hướng di chuyển giúp thuận tiện sử dụng.")
    return signals


def page_predict() -> None:
    st.title("6. Dự đoán tình huống mới (Nhập tay & Tải file CSV)")
    predictor, schema = load_predictor_and_schema()
    meta = schema.get("model_metadata", {})
    opt_th = float(meta.get("optimal_threshold_f1", 0.41))
    cv_m = meta.get("cv_metrics_groupkfold", {})
    hold_m = meta.get("holdout_metrics_unseen_users", {})

    st.warning(
        f"**Lưu ý phương pháp luận:** Mô hình đóng gói `{meta.get('model_name', 'Model')} (Tuned)` trong `final_model.joblib` "
        f"đã được **refit trên toàn bộ {int(meta.get('full_data_rows', 12610)):,} dòng** sau khi chọn & tinh chỉnh bằng GroupKFold CV. "
        "Do đó, **KHÔNG dùng dòng dữ liệu gốc để minh họa độ chính xác**; độ chính xác khách quan trên khách mới được trình bày ở Trang 4."
    )

    # Dải chỉ số tóm tắt của mô hình đang kết nối
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Mô hình đang chạy", f"{meta.get('model_name', '—')} (Tuned)")
    mc2.metric("GroupKFold CV AUC", f"{cv_m.get('CV_ROC_AUC_Mean', 0):.4f}", f"± {cv_m.get('CV_ROC_AUC_Std', 0):.4f}")
    mc3.metric("Holdout Test AUC", f"{hold_m.get('Holdout_ROC_AUC', 0):.4f}", f"Acc {hold_m.get('Holdout_Accuracy', 0):.4f}")
    mc4.metric("Holdout Overfit Gap", f"{hold_m.get('Holdout_Gap_AUC', 0):.4f}", f"Opt F1 th={opt_th:.2f}")

    tab_manual, tab_csv = st.tabs(["Nhập tay từng thông số", "Tải file CSV (Dự đoán hàng loạt)"])

    # ---------- TAB 6A: NHẬP TAY ----------
    with tab_manual:
        st.caption("Chọn nhanh một tình huống mẫu hoặc tự điều chỉnh 22 thông số bên dưới:")
        pcols = st.columns(3)
        for col, pname in zip(pcols, PRESETS.keys()):
            if col.button(f"Mẫu: {pname}", width="stretch", key=f"preset_btn_{pname}"):
                for k, v in PRESETS[pname].items():
                    st.session_state[f"pred_{k}"] = v

        threshold_m = st.slider(
            f"Ngưỡng quyết định (mặc định 0.50; tùy chọn tối ưu F1 từ CV: {opt_th:.2f})",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.01,
            key="manual_threshold_slider",
        )

        features_spec = schema["features"]
        groups = [
            ("1. Ngữ cảnh chuyến đi", ["destination", "passenger", "weather", "temperature", "time"]),
            ("2. Mã giảm giá & Khoảng cách", ["coupon", "expiration", "toCoupon_GEQ15min", "toCoupon_GEQ25min", "direction_same"]),
            ("3. Hồ sơ khách hàng", ["gender", "age", "maritalStatus", "has_children", "education", "occupation", "income"]),
            ("4. Thói quen ghé thăm (lần/tháng)", ["Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20", "Restaurant20To50"]),
        ]

        default_preset = PRESETS["Dễ chấp nhận"]
        with st.form("predict_manual_form"):
            record = {}
            for grp_title, cols in groups:
                st.markdown(f"**{grp_title}**")
                ui_cols = st.columns(3)
                for i, col_name in enumerate(cols):
                    spec = features_spec[col_name]
                    opts = list(spec["allowed_values"])
                    if spec.get("nullable"):
                        opts = [None] + opts
                    state_key = f"pred_{col_name}"
                    if state_key not in st.session_state:
                        init_val = default_preset.get(col_name, spec["example"])
                        st.session_state[state_key] = init_val if init_val in opts else opts[0]
                    with ui_cols[i % 3]:
                        val = st.selectbox(
                            col_name,
                            options=opts,
                            format_func=lambda x: "(Trống — tự điền mode)" if x is None else str(x),
                            key=state_key,
                        )
                        record[col_name] = val

            submitted = st.form_submit_button("Dự đoán ngay", type="primary", width="stretch")

        if submitted:
            t0 = time.perf_counter()
            try:
                res = predictor.predict_one(record, threshold=threshold_m)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                prob = res["probability_accept"]
                cls_css = "" if res["prediction"] == 1 else "reject"
                st.markdown(
                    f"""
                    <div class="result-banner {cls_css}">
                        <div style="font-size:13px;color:#606C76;">Kết quả dự đoán ({elapsed_ms:.1f} ms · Ngưỡng {res['threshold_used']:.2f})</div>
                        <div style="font-size:28px;font-weight:600;margin:4px 0;">{prob*100:.2f}% — {res['label']}</div>
                        <div style="font-size:12.5px;color:#606C76;">Xác suất từ chối P(Y=0): {(1-prob)*100:.2f}% · Ngưỡng tối ưu F1 gợi ý: {res['optimal_threshold_f1']:.2f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(min(1.0, max(0.0, prob)))

                signals = _extract_signals(record)
                if signals:
                    st.markdown("**Tín hiệu ngữ cảnh chính:**")
                    for s in signals:
                        st.markdown(f"- {s}")
            except Exception as exc:
                st.error(f"Đầu vào không hợp lệ: {exc}")

    # ---------- TAB 6B: TẢI FILE CSV ----------
    with tab_csv:
        top_l, top_r = st.columns([2.2, 1.0])
        with top_l:
            st.caption(
                "Tải lên file `.csv` gồm 22 cột đầu vào (tự chuẩn hóa `passanger → passenger`). "
                "Nếu file có sẵn cột nhãn thực tế `Y` (0/1), hệ thống tự động tính các chỉ số đánh giá ngay lập tức."
            )
        with top_r:
            st.download_button(
                "Tải CSV mẫu (30 dòng)",
                data=build_sample_csv_bytes(),
                file_name="coupon_sample_30rows.csv",
                mime="text/csv",
                width="stretch",
            )

        up_col, th_col = st.columns([2.0, 1.0])
        with up_col:
            uploaded = st.file_uploader("Chọn file CSV để dự đoán hàng loạt", type=["csv"], key="csv_uploader")
        with th_col:
            threshold_c = st.slider(
                f"Ngưỡng quyết định CSV (mặc định 0.50; Opt F1: {opt_th:.2f})",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.01,
                key="csv_threshold_slider",
            )

        if uploaded is not None:
            t0 = time.perf_counter()
            try:
                df_in = pd.read_csv(uploaded, encoding="utf-8-sig")
                if df_in.empty:
                    st.error("File CSV không có dòng dữ liệu nào.")
                else:
                    df_norm = normalize_column_names(df_in)
                    probs = predictor.predict_proba(df_norm)
                    preds = (probs >= threshold_c).astype(int)
                    elapsed_ms = (time.perf_counter() - t0) * 1000

                    df_out = df_norm.copy()
                    df_out["Prob_Y1"] = np.round(probs, 4)
                    df_out["Predicted_Y"] = preds
                    df_out["Predicted_Label"] = np.where(preds == 1, "Chấp nhận", "Từ chối")

                    # KPI tổng hợp batch
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Tổng số dòng", f"{len(df_out):,}", f"{elapsed_ms:.1f} ms")
                    k2.metric("Dự đoán Chấp nhận (Y=1)", f"{int((preds == 1).sum()):,}", f"{(preds == 1).mean()*100:.1f}%")
                    k3.metric("Dự đoán Từ chối (Y=0)", f"{int((preds == 0).sum()):,}", f"{(preds == 0).mean()*100:.1f}%")
                    k4.metric("Xác suất P(Y=1) TB", f"{probs.mean()*100:.1f}%", f"Ngưỡng {threshold_c:.2f}")

                    # Nếu có cột nhãn thật Y -> hiển thị độ đo trực tiếp & Confusion Matrix
                    if "Y" in df_norm.columns and df_norm["Y"].notna().any():
                        mask_y = df_norm["Y"].notna()
                        y_true = df_norm.loc[mask_y, "Y"].astype(int).values
                        y_pred_e = preds[mask_y.values]
                        y_prob_e = probs[mask_y.values]

                        st.subheader("Chỉ số độ đo trực tiếp trên file CSV vừa tải lên")
                        acc = accuracy_score(y_true, y_pred_e)
                        prec = precision_score(y_true, y_pred_e, zero_division=0)
                        rec = recall_score(y_true, y_pred_e, zero_division=0)
                        f1v = f1_score(y_true, y_pred_e, zero_division=0)
                        aucv = roc_auc_score(y_true, y_prob_e) if len(np.unique(y_true)) == 2 else None

                        e1, e2, e3, e4, e5 = st.columns(5)
                        e1.metric("Accuracy", f"{acc:.4f}")
                        e2.metric("Precision", f"{prec:.4f}")
                        e3.metric("Recall", f"{rec:.4f}")
                        e4.metric("F1-Score", f"{f1v:.4f}")
                        e5.metric("ROC-AUC", f"{aucv:.4f}" if aucv is not None else "—")

                        cm = confusion_matrix(y_true, y_pred_e, labels=[0, 1])
                        cm_df = pd.DataFrame(
                            cm,
                            index=["Thực tế: Từ chối (0)", "Thực tế: Chấp nhận (1)"],
                            columns=["Dự đoán: Từ chối (0)", "Dự đoán: Chấp nhận (1)"],
                        )
                        st.dataframe(cm_df, width="stretch")

                    # Biểu đồ phân bố xác suất dự đoán
                    fig_h = px.histogram(
                        df_out, x="Prob_Y1", nbins=15,
                        title="Phân bố xác suất dự đoán P(Y = 1) trên file CSV",
                        labels={"Prob_Y1": "Xác suất dự đoán P(Y=1)", "count": "Số dòng"},
                        color_discrete_sequence=[TEAL],
                    )
                    fig_h.add_vline(x=threshold_c, line_dash="dash", line_color=CLAY, annotation_text=f"Ngưỡng {threshold_c:.2f}")
                    st.plotly_chart(_style_fig(fig_h, height=300), width="stretch")

                    # Lọc bảng kết quả & nút tải CSV kết quả
                    flt_col, dl_col = st.columns([1.2, 1.0])
                    with flt_col:
                        flt = st.selectbox("Lọc kết quả hiển thị:", ["Tất cả", "Chỉ Chấp nhận (Y=1)", "Chỉ Từ chối (Y=0)"])
                    with dl_col:
                        st.download_button(
                            "Tải kết quả dự đoán (.csv)",
                            data=df_out.to_csv(index=False).encode("utf-8-sig"),
                            file_name=f"du_doan_{uploaded.name}",
                            mime="text/csv",
                            type="primary",
                            width="stretch",
                        )

                    view_df = df_out.copy()
                    if flt == "Chỉ Chấp nhận (Y=1)":
                        view_df = view_df[view_df["Predicted_Y"] == 1]
                    elif flt == "Chỉ Từ chối (Y=0)":
                        view_df = view_df[view_df["Predicted_Y"] == 0]

                    show_cols = [
                        c
                        for c in ["coupon", "expiration", "destination", "passenger", "weather", "time", "age", "Y", "Prob_Y1", "Predicted_Y", "Predicted_Label"]
                        if c in view_df.columns
                    ]
                    st.dataframe(view_df[show_cols].head(300), width="stretch", hide_index=True)
            except Exception as exc:
                st.error(f"Lỗi khi xử lý file CSV: {exc}")


# ======================================================================
# ĐIỀU HƯỚNG CHÍNH & BỘ LỌC DÙNG CHUNG
# ======================================================================
def main() -> None:
    st.sidebar.title("Coupon Predictor")
    st.sidebar.caption(f"Data Warehouse: `{get_warehouse_url().split('///')[-1].split('/')[-1]}`")

    pages = [
        "1. Tổng quan",
        "2. Hồ sơ người dùng",
        "3. Chất lượng dữ liệu",
        "4. Hiệu quả mô hình",
        "5. Luật và Cụm",
        "6. Dự đoán (Nhập tay & CSV)",
    ]
    selected_page = st.sidebar.radio("Điều hướng", pages, index=5)

    df_wide = query_df("SELECT * FROM v_offer_wide")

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
