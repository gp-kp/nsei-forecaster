from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
BHAVCOPY_DIR = DATA_DIR / "bhavcopy"
MODELS_DIR = DATA_DIR / "models"

DB_PATH = DATA_DIR / "market_forecaster.db"
ACTIVE_CONFIG_PATH = CONFIG_DIR / "active_config.json"
THRESHOLDS_PATH = CONFIG_DIR / "thresholds.json"
BACKTEST_SUMMARY_PATH = DATA_DIR / "backtest_summary.json"
STOCK_BACKTEST_PREDS_PATH = DATA_DIR / "stock_backtest_preds.csv"
SOURCE_HEALTH_PATH = DATA_DIR / "source_health.json"

# Target Indian Indices
TARGET_INDICES: Dict[str, str] = {
    "^NSEI": "Nifty 50",
    "^BSESN": "Sensex",
}

# Indian context indices
INDIAN_INDICES: Dict[str, str] = {
    "^NSEI": "Nifty 50",
    "^BSESN": "Sensex",
    "^INDIAVIX": "India VIX",
    "^NSEBANK": "Nifty Bank",
    "^CNXIT": "Nifty IT",
}

# Global Stock Exchanges
GLOBAL_INDICES: Dict[str, str] = {
    "^GSPC": "S&P 500",
    "^IXIC": "Nasdaq Composite",
    "^DJI": "Dow Jones",
    "^VIX": "CBOE VIX",
    "^FTSE": "FTSE 100",
    "^GDAXI": "DAX",
    "^N225": "Nikkei 225",
    "^HSI": "Hang Seng",
    "^KS11": "KOSPI",
}

# Commodities, FX & Rates
COMMODITIES_MACRO: Dict[str, str] = {
    "BZ=F": "Brent Crude",
    "CL=F": "WTI Crude",
    "GC=F": "Gold",
    "SI=F": "Silver",
    "INR=X": "USD/INR",
    "DX-Y.NYB": "US Dollar Index",
    "^TNX": "US 10Y Yield",
}

ALL_MACRO_SYMBOLS: Dict[str, str] = {
    **INDIAN_INDICES,
    **GLOBAL_INDICES,
    **COMMODITIES_MACRO,
}

# Stooq fallback mapping for global indices, FX, and commodities
STOOQ_FALLBACK_MAP: Dict[str, str] = {
    "^GSPC": "^spx",
    "^IXIC": "^ndq",
    "^DJI": "^dji",
    "^FTSE": "^ukx",
    "^GDAXI": "^dax",
    "^N225": "^nkx",
    "^HSI": "^hsi",
    "^KS11": "^kospi",
    "BZ=F": "cb.f",
    "CL=F": "cl.f",
    "GC=F": "gc.f",
    "SI=F": "si.f",
    "INR=X": "usdinr",
}

# Multi-horizon definitions (trading days)
HORIZONS: Dict[str, int] = {
    "1W": 5,
    "1M": 21,
    "3M": 63,
}

# Curated fallback Nifty 100 tickers (without .NS suffix) if NSE CSV download is blocked
FALLBACK_NIFTY100_SYMBOLS: List[str] = [
    "ABB", "ADANIENSOL", "ADANIENT", "ADANIGREEN", "ADANIPORTS",
    "ADANIPOWER", "AMBUJACEM", "APOLLOHOSP", "ASIANPAINT", "ATGL",
    "AXISBANK", "BAJAJ-AUTO", "BAJAJFINSV", "BAJAJHLDNG", "BAJFINANCE",
    "BANKBARODA", "BEL", "BHARTIARTL", "BHEL", "BOSCHLTD",
    "BPCL", "BRITANNIA", "CANBK", "CGPOWER", "CHOLAFIN",
    "CIPLA", "COALINDIA", "DABUR", "DIVISLAB", "DLF",
    "DMART", "DRREDDY", "EICHERMOT", "GAIL", "GODREJCP",
    "GRASIM", "HAL", "HAVELLS", "HCLTECH", "HDFCBANK",
    "HDFCLIFE", "HEROMOTOCO", "HINDALCO", "HINDUNILVR", "ICICIBANK",
    "ICICIGI", "ICICIPRULI", "INDHOTEL", "INDIGO", "INDUSINDBK",
    "INFY", "IOC", "IRCTC", "IRFC", "ITC",
    "JINDALSTEL", "JIOFIN", "JSWENERGY", "JSWSTEEL", "KOTAKBANK",
    "LICI", "LODHA", "LT", "LTIM", "M&M",
    "MARUTI", "MOTHERSON", "NAUKRI", "NESTLEIND", "NHPC",
    "NTPC", "ONGC", "PFC", "PIDILITIND", "PNB",
    "POWERGRID", "RECLTD", "RELIANCE", "SBILIFE", "SBIN",
    "SHREECEM", "SHRIRAMFIN", "SIEMENS", "SUNPHARMA", "TATACONSUM",
    "TATAMOTORS", "TATAPOWER", "TATASTEEL", "TCS", "TECHM",
    "TITAN", "TORNTPHARM", "TRENT", "TVSMOTOR", "ULTRACEMCO",
    "UNIONBANK", "UNITDSPR", "VBL", "VEDL", "WIPRO",
    "ZOMATO", "ZYDUSLIFE",
]

BROWSER_HEADERS: Dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def ensure_dirs() -> None:
    for d in (CONFIG_DIR, DATA_DIR, REPORTS_DIR, BHAVCOPY_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def load_active_config() -> Dict[str, Any]:
    return load_json(ACTIVE_CONFIG_PATH, {})


def save_active_config(cfg: Dict[str, Any]) -> None:
    save_json(ACTIVE_CONFIG_PATH, cfg)


def load_thresholds() -> Dict[str, Any]:
    return load_json(THRESHOLDS_PATH, {})


def save_thresholds(thresholds: Dict[str, Any]) -> None:
    save_json(THRESHOLDS_PATH, thresholds)
