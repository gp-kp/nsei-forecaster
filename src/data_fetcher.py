from __future__ import annotations

import io
import sqlite3
import time
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
import yfinance as yf

from src.config import (
    ALL_MACRO_SYMBOLS,
    BHAVCOPY_DIR,
    BROWSER_HEADERS,
    FALLBACK_NIFTY100_SYMBOLS,
    SOURCE_HEALTH_PATH,
    STOOQ_FALLBACK_MAP,
    save_json,
)
from src.db import (
    get_active_universe,
    get_last_dates_by_symbol,
    update_delivery_metrics,
    upsert_market_data,
    upsert_universe,
)

NSE_NIFTY100_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv"
NSE_BHAVCOPY_URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"
STOOQ_CSV_URL = "https://stooq.com/q/d/l/?s={code}&i=d"


def fetch_nifty100_universe(conn: sqlite3.Connection) -> Tuple[List[Dict[str, Any]], str]:
    """Fetch official Nifty 100 constituents from NSE archive; fallback to curated list."""
    records: List[Dict[str, Any]] = []
    source = "nse_archive"

    try:
        resp = requests.get(NSE_NIFTY100_URL, headers=BROWSER_HEADERS, timeout=20)
        if resp.status_code == 200 and "Symbol" in resp.text:
            df = pd.read_csv(io.StringIO(resp.text))
            df.columns = [c.strip() for c in df.columns]
            sym_col = "Symbol"
            name_col = "Company Name" if "Company Name" in df.columns else None
            sector_col = "Industry" if "Industry" in df.columns else None
            for _, row in df.iterrows():
                nse_sym = str(row[sym_col]).strip()
                if not nse_sym or nse_sym.lower() == "nan":
                    continue
                records.append(
                    {
                        "symbol": f"{nse_sym}.NS",
                        "nse_symbol": nse_sym,
                        "company_name": str(row[name_col]).strip() if name_col else nse_sym,
                        "sector": str(row[sector_col]).strip() if sector_col else "Unknown",
                        "source": source,
                    }
                )
    except Exception as exc:
        print(f"[WARN] Could not fetch NSE Nifty 100 CSV ({exc}). Using fallback list.")

    if len(records) < 70:
        source = "fallback_static"
        records = [
            {
                "symbol": f"{sym}.NS",
                "nse_symbol": sym,
                "company_name": sym,
                "sector": "Unknown",
                "source": source,
            }
            for sym in FALLBACK_NIFTY100_SYMBOLS
        ]

    upsert_universe(conn, records)
    print(f"[UNIVERSE] Loaded {len(records)} Nifty 100 constituents (source={source}).")
    return records, source


def _normalize_single_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a single-ticker DataFrame (handling MultiIndex columns from yfinance)."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        # yfinance >= 0.2.50 may return (Price, Ticker) or (Ticker, Price)
        lvl0 = [str(c) for c in out.columns.get_level_values(0)]
        price_fields = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        if any(p in lvl0 for p in price_fields):
            out.columns = out.columns.get_level_values(0)
        else:
            out.columns = out.columns.get_level_values(-1)

    out = out.loc[:, ~out.columns.duplicated()]
    out = out.reset_index()
    date_col = "Date" if "Date" in out.columns else out.columns[0]
    out = out.rename(columns={date_col: "date"})
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d")

    col_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    }
    out = out.rename(columns=col_map)
    for col in ("open", "high", "low", "close", "adj_close", "volume"):
        if col not in out.columns:
            out[col] = None

    out = out.dropna(subset=["close"])
    return out[["date", "open", "high", "low", "close", "adj_close", "volume"]]


def _df_to_rows(symbol: str, df: pd.DataFrame, source: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if df.empty:
        return rows
    for rec in df.to_dict(orient="records"):
        rows.append(
            {
                "symbol": symbol,
                "date": rec["date"],
                "open": rec["open"],
                "high": rec["high"],
                "low": rec["low"],
                "close": rec["close"],
                "adj_close": rec["adj_close"] if rec["adj_close"] is not None else rec["close"],
                "volume": rec["volume"],
                "source": source,
            }
        )
    return rows


def _extract_ticker_from_batch(batch_df: pd.DataFrame, symbol: str, batch_size: int) -> pd.DataFrame:
    if batch_df is None or batch_df.empty:
        return pd.DataFrame()
    if batch_size == 1 or not isinstance(batch_df.columns, pd.MultiIndex):
        return _normalize_single_df(batch_df)

    # Check which level holds the ticker symbol
    lvl0 = set(batch_df.columns.get_level_values(0))
    lvl1 = set(batch_df.columns.get_level_values(1))
    if symbol in lvl0:
        sub = batch_df[symbol].copy()
        return _normalize_single_df(sub)
    if symbol in lvl1:
        sub = batch_df.xs(symbol, axis=1, level=1).copy()
        return _normalize_single_df(sub)
    return pd.DataFrame()


def fetch_yfinance_history(
    symbols: List[str],
    start_date: str,
    end_date: str,
    batch_size: int = 25,
    retries: int = 2,
) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    """Batched download from yfinance with per-symbol retry fallback."""
    results: Dict[str, pd.DataFrame] = {}
    failed: List[str] = []

    for i in range(0, len(symbols), batch_size):
        chunk = symbols[i : i + batch_size]
        chunk_df: Optional[pd.DataFrame] = None
        for attempt in range(retries):
            try:
                chunk_df = yf.download(
                    tickers=chunk,
                    start=start_date,
                    end=end_date,
                    interval="1d",
                    auto_adjust=False,
                    progress=False,
                    group_by="ticker",
                    threads=True,
                )
                if chunk_df is not None and not chunk_df.empty:
                    break
            except Exception as exc:
                print(f"[WARN] yfinance batch {i // batch_size + 1} attempt {attempt + 1} failed: {exc}")
                time.sleep(1.5 * (attempt + 1))

        missing_in_chunk: List[str] = []
        for sym in chunk:
            norm = _extract_ticker_from_batch(chunk_df, sym, len(chunk)) if chunk_df is not None else pd.DataFrame()
            if not norm.empty:
                results[sym] = norm
            else:
                missing_in_chunk.append(sym)

        # Retry missing symbols individually
        for sym in missing_in_chunk:
            ok = False
            for attempt in range(retries):
                try:
                    tdf = yf.download(
                        tickers=sym,
                        start=start_date,
                        end=end_date,
                        interval="1d",
                        auto_adjust=False,
                        progress=False,
                    )
                    norm = _normalize_single_df(tdf)
                    if not norm.empty:
                        results[sym] = norm
                        ok = True
                        break
                except Exception:
                    time.sleep(0.8)
            if not ok:
                failed.append(sym)

        if i + batch_size < len(symbols):
            time.sleep(0.5)

    return results, failed


def fetch_stooq_fallback(symbol: str, stooq_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch historical daily CSV from Stooq as a backup for global indices/commodities."""
    url = STOOQ_CSV_URL.format(code=stooq_code)
    try:
        resp = requests.get(url, headers=BROWSER_HEADERS, timeout=20)
        if resp.status_code != 200 or "Date" not in resp.text:
            return pd.DataFrame()
        df = pd.read_csv(io.StringIO(resp.text))
        if df.empty or "Date" not in df.columns or "Close" not in df.columns:
            return pd.DataFrame()
        df = df.rename(
            columns={
                "Date": "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        )
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
        if "volume" not in df.columns:
            df["volume"] = None
        df["adj_close"] = df["close"]
        df = df.dropna(subset=["close"])
        return df[["date", "open", "high", "low", "close", "adj_close", "volume"]]
    except Exception as exc:
        print(f"[WARN] Stooq fallback failed for {symbol} ({stooq_code}): {exc}")
        return pd.DataFrame()


def fetch_nse_bhavcopy_recent(conn: sqlite3.Connection, nse_symbols: set[str], days: int = 20) -> Dict[str, Any]:
    """Download recent NSE Full Bhavcopies to enrich equities with delivery_qty & delivery_pct."""
    BHAVCOPY_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today()
    files_downloaded = 0
    files_cached = 0
    files_missing = 0
    rows_updated = 0

    for delta in range(days):
        d = today - timedelta(days=delta)
        if d.weekday() >= 5:
            continue

        file_path = BHAVCOPY_DIR / f"sec_bhavdata_full_{d.strftime('%Y%m%d')}.csv"
        raw_text: Optional[str] = None

        if file_path.exists():
            raw_text = file_path.read_text(encoding="utf-8", errors="ignore")
            files_cached += 1
        else:
            url = NSE_BHAVCOPY_URL.format(ddmmyyyy=d.strftime("%d%m%Y"))
            try:
                resp = requests.get(url, headers=BROWSER_HEADERS, timeout=15)
                if resp.status_code == 200 and "SYMBOL" in resp.text:
                    file_path.write_text(resp.text, encoding="utf-8")
                    raw_text = resp.text
                    files_downloaded += 1
                else:
                    files_missing += 1
            except Exception:
                files_missing += 1
            time.sleep(0.4)

        if not raw_text:
            continue

        try:
            df = pd.read_csv(io.StringIO(raw_text))
            df.columns = [c.strip() for c in df.columns]
            if "SYMBOL" not in df.columns or "SERIES" not in df.columns:
                continue
            df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip()
            df["SERIES"] = df["SERIES"].astype(str).str.strip()
            df = df[(df["SERIES"] == "EQ") & (df["SYMBOL"].isin(nse_symbols))]
            if df.empty:
                continue

            date_str = d.strftime("%Y-%m-%d")
            updates: List[Dict[str, Any]] = []
            for _, row in df.iterrows():
                deliv_qty = pd.to_numeric(str(row.get("DELIV_QTY", "")).strip(), errors="coerce")
                deliv_per = pd.to_numeric(str(row.get("DELIV_PER", "")).strip(), errors="coerce")
                if pd.isna(deliv_qty) and pd.isna(deliv_per):
                    continue
                updates.append(
                    {
                        "symbol": f"{row['SYMBOL']}.NS",
                        "date": date_str,
                        "delivery_qty": None if pd.isna(deliv_qty) else float(deliv_qty),
                        "delivery_pct": None if pd.isna(deliv_per) else float(deliv_per),
                    }
                )
            rows_updated += update_delivery_metrics(conn, updates)
        except Exception as exc:
            print(f"[WARN] Could not parse bhavcopy for {d}: {exc}")

    return {
        "files_downloaded": files_downloaded,
        "files_cached": files_cached,
        "files_missing_or_holiday": files_missing,
        "rows_updated": rows_updated,
    }


def ingest_all(conn: sqlite3.Connection, full: bool = False, lookback_years: int = 5, bhavcopy_days: int = 20) -> Dict[str, Any]:
    """Ingest macro indices, commodities, Nifty 100 equities, and recent NSE delivery metrics."""
    universe_records, universe_source = fetch_nifty100_universe(conn)
    universe_df = get_active_universe(conn)
    equity_symbols = universe_df["symbol"].tolist()
    nse_symbols = set(universe_df["nse_symbol"].tolist())

    macro_symbols = list(ALL_MACRO_SYMBOLS.keys())
    all_symbols = macro_symbols + equity_symbols

    # End date is tomorrow so yfinance includes today's latest completed bar
    end_date = (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    full_start = (date.today() - timedelta(days=365 * lookback_years + 30)).strftime("%Y-%m-%d")

    last_dates = get_last_dates_by_symbol(conn)
    is_initial = len(last_dates) == 0

    if full or is_initial:
        start_date = full_start
        mode = "full"
    else:
        # Use earliest of the latest dates minus 7-day buffer for safety
        sample_max = min(last_dates.get(s, full_start) for s in ["^NSEI", "^GSPC"] if s in last_dates) if last_dates else full_start
        buf_dt = date.fromisoformat(sample_max) - timedelta(days=7)
        start_date = buf_dt.strftime("%Y-%m-%d")
        mode = "incremental"

    print(f"[INGEST] Mode={mode}, window={start_date} -> {end_date}, symbols={len(all_symbols)}")

    yf_data, yf_failed = fetch_yfinance_history(all_symbols, start_date=start_date, end_date=end_date)

    # Also backfill any symbol that exists in universe but has no history yet (e.g., new constituent)
    missing_hist_syms = [s for s in all_symbols if s not in last_dates and s not in yf_data]
    if missing_hist_syms and mode == "incremental":
        extra_data, extra_failed = fetch_yfinance_history(missing_hist_syms, start_date=full_start, end_date=end_date)
        yf_data.update(extra_data)
        yf_failed = sorted(set(yf_failed) | set(extra_failed))

    # Stooq fallback for failed macro symbols
    stooq_recovered: List[str] = []
    still_failed: List[str] = []
    for sym in yf_failed:
        if sym in STOOQ_FALLBACK_MAP:
            sdf = fetch_stooq_fallback(sym, STOOQ_FALLBACK_MAP[sym], start_date=start_date, end_date=end_date)
            if not sdf.empty:
                rows = _df_to_rows(sym, sdf, source="stooq")
                upsert_market_data(conn, rows)
                stooq_recovered.append(sym)
                continue
        still_failed.append(sym)

    # Persist yfinance data
    total_rows = 0
    macro_ok = 0
    equity_ok = 0
    for sym, df in yf_data.items():
        rows = _df_to_rows(sym, df, source="yfinance")
        total_rows += upsert_market_data(conn, rows)
        if sym in ALL_MACRO_SYMBOLS:
            macro_ok += 1
        else:
            equity_ok += 1

    # Enrich recent NSE delivery metrics
    bhav_stats = fetch_nse_bhavcopy_recent(conn, nse_symbols=nse_symbols, days=bhavcopy_days)

    # Verify latest date stored in DB
    cur = conn.execute("SELECT MAX(date) AS max_date, COUNT(*) AS total_rows, COUNT(DISTINCT symbol) AS n_symbols FROM market_data")
    db_summary = dict(cur.fetchone())

    health = {
        "mode": mode,
        "window_start": start_date,
        "window_end": end_date,
        "universe_source": universe_source,
        "universe_count": len(universe_records),
        "macro_requested": len(macro_symbols),
        "macro_ok_yfinance": macro_ok,
        "macro_recovered_stooq": stooq_recovered,
        "equity_requested": len(equity_symbols),
        "equity_ok_yfinance": equity_ok,
        "failed_symbols": still_failed,
        "rows_upserted": total_rows,
        "bhavcopy": bhav_stats,
        "db_max_date": db_summary["max_date"],
        "db_total_rows": db_summary["total_rows"],
        "db_distinct_symbols": db_summary["n_symbols"],
    }
    save_json(SOURCE_HEALTH_PATH, health)

    print(
        f"[INGEST DONE] Macro OK: {macro_ok}/{len(macro_symbols)} (Stooq recovered: {len(stooq_recovered)}), "
        f"Equities OK: {equity_ok}/{len(equity_symbols)}, Failed: {len(still_failed)}, "
        f"Upserted: {total_rows} rows, Bhavcopy updated: {bhav_stats['rows_updated']} rows, "
        f"DB latest: {db_summary['max_date']} ({db_summary['total_rows']} total rows)."
    )
    if still_failed:
        print(f"[WARN] Failed symbols: {', '.join(still_failed[:20])}{'...' if len(still_failed) > 20 else ''}")

    return health
