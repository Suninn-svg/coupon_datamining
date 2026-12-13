"""Tiện ích kết nối Data Warehouse qua SQLAlchemy (hỗ trợ DuckDB mặc định và PostgreSQL qua WAREHOUSE_URL)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from config import WAREHOUSE_DIR


def get_warehouse_url(override_url: Optional[str] = None) -> str:
    """Trả về chuỗi kết nối SQLAlchemy từ biến môi trường WAREHOUSE_URL hoặc mặc định DuckDB."""
    url = override_url or os.environ.get("WAREHOUSE_URL")
    if url:
        return url
    WAREHOUSE_DIR.mkdir(parents=True, exist_ok=True)
    db_path = (WAREHOUSE_DIR / "coupon_dw.duckdb").resolve().as_posix()
    return f"duckdb:///{db_path}"


def get_warehouse_engine(override_url: Optional[str] = None) -> Engine:
    """Khởi tạo SQLAlchemy Engine (tương thích DuckDB và PostgreSQL)."""
    url = get_warehouse_url(override_url)
    return create_engine(url, future=True)


def execute_sql_file(engine: Engine, sql_path: Path) -> None:
    """Đọc và thực thi lần lượt từng câu lệnh SQL chuẩn trong một file .sql."""
    raw_sql = sql_path.read_text(encoding="utf-8")
    # Tách theo dấu ';' (loại bỏ dòng comment trống)
    lines = [ln for ln in raw_sql.splitlines() if not ln.strip().startswith("--")]
    cleaned = "\n".join(lines)
    statements = [stmt.strip() for stmt in cleaned.split(";") if stmt.strip()]

    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))
