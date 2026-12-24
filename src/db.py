from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import pandas as pd

from src.config import DB_PATH, ensure_dirs

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS market_data (
    symbol TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    adj_close REAL,
    volume REAL,
    delivery_qty REAL,
    delivery_pct REAL,
    source TEXT NOT NULL DEFAULT 'yfinance',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (symbol, date)
);

CREATE INDEX IF NOT EXISTS idx_market_data_date ON market_data(date);
CREATE INDEX IF NOT EXISTS idx_market_data_symbol_date ON market_data(symbol, date);

CREATE TABLE IF NOT EXISTS universe_constituents (
    symbol TEXT PRIMARY KEY,
    nse_symbol TEXT NOT NULL,
    company_name TEXT,
    sector TEXT,
    source TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS index_forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    forecast_for_date TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    model_version TEXT NOT NULL,
    role TEXT NOT NULL,
    last_close REAL,
    pred_direction TEXT NOT NULL,
    prob_up REAL,
    pred_return_pct REAL,
    pred_low_pct REAL,
    pred_high_pct REAL,
    confidence REAL,
    top_drivers_json TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(forecast_for_date, symbol, model_version)
);

CREATE TABLE IF NOT EXISTS stock_suggestions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    as_of_date TEXT NOT NULL,
    horizon TEXT NOT NULL,
    horizon_days INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    role TEXT NOT NULL,
    rank INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    company_name TEXT,
    sector TEXT,
    entry_price REAL NOT NULL,
    pred_return_pct REAL,
    score REAL,
    atr_pct REAL,
    target_upside_pct REAL NOT NULL,
    max_downside_pct REAL NOT NULL,
    target_price REAL NOT NULL,
    stop_price REAL NOT NULL,
    risk_reward REAL,
    threshold_mode TEXT,
    signals_json TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(as_of_date, horizon, model_version, symbol)
);

CREATE TABLE IF NOT EXISTS index_evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    forecast_id INTEGER NOT NULL UNIQUE,
    forecast_for_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    model_version TEXT NOT NULL,
    actual_close REAL,
    prev_close REAL,
    actual_return_pct REAL,
    actual_direction TEXT,
    direction_hit INTEGER,
    abs_error_pct REAL,
    sq_error_pct REAL,
    in_range INTEGER,
    evaluated_at TEXT NOT NULL,
    FOREIGN KEY(forecast_id) REFERENCES index_forecasts(id)
);

CREATE TABLE IF NOT EXISTS stock_evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    suggestion_id INTEGER NOT NULL UNIQUE,
    as_of_date TEXT NOT NULL,
    horizon TEXT NOT NULL,
    model_version TEXT NOT NULL,
    symbol TEXT NOT NULL,
    status TEXT NOT NULL,
    days_elapsed INTEGER NOT NULL,
    latest_date TEXT,
    latest_price REAL,
    realized_return_pct REAL,
    nifty_return_pct REAL,
    alpha_pct REAL,
    max_favorable_pct REAL,
    max_adverse_pct REAL,
    target_hit INTEGER NOT NULL DEFAULT 0,
    stop_hit INTEGER NOT NULL DEFAULT 0,
    outcome TEXT,
    evaluated_at TEXT NOT NULL,
    FOREIGN KEY(suggestion_id) REFERENCES stock_suggestions(id)
);

CREATE TABLE IF NOT EXISTS governance_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_date TEXT NOT NULL,
    item_type TEXT NOT NULL,
    item_key TEXT NOT NULL,
    action TEXT NOT NULL,
    rationale TEXT,
    params_json TEXT,
    created_at TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    ensure_dirs()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_SQL)
    conn.commit()


def upsert_market_data(conn: sqlite3.Connection, rows: Sequence[Dict[str, Any]]) -> int:
    if not rows:
        return 0
    now = utc_now_iso()
    payload = [
        (
            r["symbol"],
            r["date"],
            _to_float(r.get("open")),
            _to_float(r.get("high")),
            _to_float(r.get("low")),
            _to_float(r.get("close")),
            _to_float(r.get("adj_close", r.get("close"))),
            _to_float(r.get("volume")),
            _to_float(r.get("delivery_qty")),
            _to_float(r.get("delivery_pct")),
            r.get("source", "yfinance"),
            now,
        )
        for r in rows
    ]
    conn.executemany(
        """
        INSERT INTO market_data (
            symbol, date, open, high, low, close, adj_close, volume,
            delivery_qty, delivery_pct, source, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, date) DO UPDATE SET
            open = COALESCE(excluded.open, market_data.open),
            high = COALESCE(excluded.high, market_data.high),
            low = COALESCE(excluded.low, market_data.low),
            close = COALESCE(excluded.close, market_data.close),
            adj_close = COALESCE(excluded.adj_close, market_data.adj_close),
            volume = COALESCE(excluded.volume, market_data.volume),
            delivery_qty = COALESCE(excluded.delivery_qty, market_data.delivery_qty),
            delivery_pct = COALESCE(excluded.delivery_pct, market_data.delivery_pct),
            source = excluded.source,
            updated_at = excluded.updated_at
        """,
        payload,
    )
    conn.commit()
    return len(payload)


def update_delivery_metrics(conn: sqlite3.Connection, rows: Sequence[Dict[str, Any]]) -> int:
    if not rows:
        return 0
    now = utc_now_iso()
    payload = [
        (
            _to_float(r.get("delivery_qty")),
            _to_float(r.get("delivery_pct")),
            now,
            r["symbol"],
            r["date"],
        )
        for r in rows
    ]
    cur = conn.executemany(
        """
        UPDATE market_data
        SET delivery_qty = ?, delivery_pct = ?, updated_at = ?
        WHERE symbol = ? AND date = ?
        """,
        payload,
    )
    conn.commit()
    return cur.rowcount


def upsert_universe(conn: sqlite3.Connection, records: Sequence[Dict[str, Any]]) -> int:
    if not records:
        return 0
    now = utc_now_iso()
    conn.execute("UPDATE universe_constituents SET is_active = 0")
    payload = [
        (
            rec["symbol"],
            rec["nse_symbol"],
            rec.get("company_name"),
            rec.get("sector"),
            rec.get("source", "nse"),
            1,
            now,
        )
        for rec in records
    ]
    conn.executemany(
        """
        INSERT INTO universe_constituents (
            symbol, nse_symbol, company_name, sector, source, is_active, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol) DO UPDATE SET
            nse_symbol = excluded.nse_symbol,
            company_name = COALESCE(excluded.company_name, universe_constituents.company_name),
            sector = COALESCE(excluded.sector, universe_constituents.sector),
            source = excluded.source,
            is_active = 1,
            updated_at = excluded.updated_at
        """,
        payload,
    )
    conn.commit()
    return len(payload)


def get_active_universe(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT symbol, nse_symbol, company_name, sector, source FROM universe_constituents WHERE is_active = 1 ORDER BY symbol",
        conn,
    )


def get_last_dates_by_symbol(conn: sqlite3.Connection) -> Dict[str, str]:
    cur = conn.execute("SELECT symbol, MAX(date) AS max_date FROM market_data GROUP BY symbol")
    return {row["symbol"]: row["max_date"] for row in cur.fetchall() if row["max_date"]}


def load_market_data(
    conn: sqlite3.Connection,
    symbols: Optional[Iterable[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    clauses: List[str] = []
    params: List[Any] = []
    if symbols:
        sym_list = list(symbols)
        if not sym_list:
            return pd.DataFrame()
        placeholders = ",".join("?" for _ in sym_list)
        clauses.append(f"symbol IN ({placeholders})")
        params.extend(sym_list)
    if start_date:
        clauses.append("date >= ?")
        params.append(start_date)
    if end_date:
        clauses.append("date <= ?")
        params.append(end_date)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT symbol, date, open, high, low, close, adj_close, volume, delivery_qty, delivery_pct, source
        FROM market_data
        {where}
        ORDER BY date ASC, symbol ASC
    """
    df = pd.read_sql_query(query, conn, params=params)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def upsert_index_forecast(conn: sqlite3.Connection, record: Dict[str, Any]) -> None:
    now = utc_now_iso()
    conn.execute(
        """
        INSERT INTO index_forecasts (
            forecast_for_date, as_of_date, symbol, model_version, role,
            last_close, pred_direction, prob_up, pred_return_pct,
            pred_low_pct, pred_high_pct, confidence, top_drivers_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(forecast_for_date, symbol, model_version) DO UPDATE SET
            as_of_date = excluded.as_of_date,
            role = excluded.role,
            last_close = excluded.last_close,
            pred_direction = excluded.pred_direction,
            prob_up = excluded.prob_up,
            pred_return_pct = excluded.pred_return_pct,
            pred_low_pct = excluded.pred_low_pct,
            pred_high_pct = excluded.pred_high_pct,
            confidence = excluded.confidence,
            top_drivers_json = excluded.top_drivers_json,
            created_at = excluded.created_at
        """,
        (
            record["forecast_for_date"],
            record["as_of_date"],
            record["symbol"],
            record["model_version"],
            record["role"],
            _to_float(record.get("last_close")),
            record["pred_direction"],
            _to_float(record.get("prob_up")),
            _to_float(record.get("pred_return_pct")),
            _to_float(record.get("pred_low_pct")),
            _to_float(record.get("pred_high_pct")),
            _to_float(record.get("confidence")),
            json.dumps(record.get("top_drivers", [])),
            now,
        ),
    )
    conn.commit()


def upsert_stock_suggestions(conn: sqlite3.Connection, records: Sequence[Dict[str, Any]]) -> None:
    if not records:
        return
    now = utc_now_iso()
    payload = [
        (
            r["as_of_date"],
            r["horizon"],
            int(r["horizon_days"]),
            r["model_version"],
            r["role"],
            int(r["rank"]),
            r["symbol"],
            r.get("company_name"),
            r.get("sector"),
            float(r["entry_price"]),
            _to_float(r.get("pred_return_pct")),
            _to_float(r.get("score")),
            _to_float(r.get("atr_pct")),
            float(r["target_upside_pct"]),
            float(r["max_downside_pct"]),
            float(r["target_price"]),
            float(r["stop_price"]),
            _to_float(r.get("risk_reward")),
            r.get("threshold_mode"),
            json.dumps(r.get("signals", [])),
            now,
        )
        for r in records
    ]
    conn.executemany(
        """
        INSERT INTO stock_suggestions (
            as_of_date, horizon, horizon_days, model_version, role, rank,
            symbol, company_name, sector, entry_price, pred_return_pct, score,
            atr_pct, target_upside_pct, max_downside_pct, target_price, stop_price,
            risk_reward, threshold_mode, signals_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(as_of_date, horizon, model_version, symbol) DO UPDATE SET
            role = excluded.role,
            rank = excluded.rank,
            company_name = excluded.company_name,
            sector = excluded.sector,
            entry_price = excluded.entry_price,
            pred_return_pct = excluded.pred_return_pct,
            score = excluded.score,
            atr_pct = excluded.atr_pct,
            target_upside_pct = excluded.target_upside_pct,
            max_downside_pct = excluded.max_downside_pct,
            target_price = excluded.target_price,
            stop_price = excluded.stop_price,
            risk_reward = excluded.risk_reward,
            threshold_mode = excluded.threshold_mode,
            signals_json = excluded.signals_json,
            created_at = excluded.created_at
        """,
        payload,
    )
    conn.commit()


def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if pd.isna(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


LEDGER_TABLES: Sequence[str] = (
    "index_forecasts",
    "stock_suggestions",
    "index_evaluations",
    "stock_evaluations",
    "governance_decisions",
)


def export_ledger(conn: sqlite3.Connection, path: Path) -> Dict[str, int]:
    """Export the 5 compact parallel-run ledger tables to a portable JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "exported_at": utc_now_iso(),
        "tables": {},
    }
    counts: Dict[str, int] = {}
    for table in LEDGER_TABLES:
        rows = [dict(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY id ASC").fetchall()]
        payload["tables"][table] = rows
        counts[table] = len(rows)

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    return counts


def import_ledger(conn: sqlite3.Connection, path: Path) -> Dict[str, int]:
    """Idempotently restore parallel-run ledger tables from JSON while preserving IDs and foreign keys."""
    if not path.exists():
        return {t: 0 for t in LEDGER_TABLES}

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    tables = payload.get("tables", {})
    counts: Dict[str, int] = {}

    conn.execute("PRAGMA foreign_keys=OFF;")
    try:
        for table in LEDGER_TABLES:
            rows = tables.get(table, [])
            counts[table] = len(rows)
            if not rows:
                continue
            cols = list(rows[0].keys())
            col_list = ", ".join(cols)
            placeholders = ", ".join("?" for _ in cols)
            values = [tuple(r.get(c) for c in cols) for r in rows]
            conn.executemany(
                f"INSERT OR REPLACE INTO {table} ({col_list}) VALUES ({placeholders})",
                values,
            )
        conn.commit()
    finally:
        conn.execute("PRAGMA foreign_keys=ON;")

    return counts
