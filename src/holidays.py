from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Dict, Tuple

import requests

from src.config import BROWSER_HEADERS

NSE_HOLIDAY_API = "https://www.nseindia.com/api/holiday-master?type=trading"

# Curated fallback list of major NSE India equity trading holidays (2026-2027)
FALLBACK_HOLIDAYS: Dict[str, str] = {
    # 2026
    "2026-01-26": "Republic Day",
    "2026-03-03": "Holi",
    "2026-03-26": "Shri Ram Navami",
    "2026-03-31": "Shri Mahavir Jayanti",
    "2026-04-03": "Good Friday",
    "2026-04-14": "Dr. Baba Saheb Ambedkar Jayanti",
    "2026-05-01": "Maharashtra Day",
    "2026-05-28": "Bakri Id",
    "2026-06-26": "Muharram",
    "2026-09-14": "Ganesh Chaturthi",
    "2026-10-02": "Mahatma Gandhi Jayanti",
    "2026-10-20": "Dussehra",
    "2026-11-10": "Diwali-Balipratipada",
    "2026-11-24": "Prakash Gurpurb Sri Guru Nanak Dev",
    "2026-12-25": "Christmas",
    # 2027 (fixed national + tentative major holidays; live NSE API overrides when reachable)
    "2027-01-26": "Republic Day",
    "2027-03-22": "Holi",
    "2027-03-26": "Good Friday",
    "2027-04-14": "Dr. Baba Saheb Ambedkar Jayanti",
    "2027-05-01": "Maharashtra Day",
    "2027-08-15": "Independence Day",
    "2027-10-02": "Mahatma Gandhi Jayanti",
    "2027-12-25": "Christmas",
}


def today_ist() -> date:
    """Return current date in IST (Asia/Kolkata, UTC+05:30)."""
    return datetime.now(timezone(timedelta(hours=5, minutes=30))).date()


def _fetch_nse_holidays() -> Dict[str, str]:
    """Fetch CM (equity) trading holidays from NSE's official holiday-master endpoint."""
    session = requests.Session()
    session.headers.update(
        {
            **BROWSER_HEADERS,
            "Accept": "application/json, text/plain, */*",
            "Referer": "https://www.nseindia.com/resources/exchange-communication-holidays",
        }
    )
    # Warm up cookie lightly (optional — NSE sometimes accepts direct API call too)
    try:
        session.get("https://www.nseindia.com", timeout=6)
    except Exception:
        pass

    resp = session.get(NSE_HOLIDAY_API, timeout=10)
    resp.raise_for_status()
    payload = resp.json()
    cm_list = payload.get("CM") or []
    holidays: Dict[str, str] = {}
    for item in cm_list:
        raw_dt = str(item.get("tradingDate", "")).strip()
        desc = str(item.get("description", "NSE Holiday")).strip()
        if not raw_dt:
            continue
        for fmt in ("%d-%b-%Y", "%d-%B-%Y", "%Y-%m-%d"):
            try:
                parsed = datetime.strptime(raw_dt, fmt).date()
                holidays[parsed.strftime("%Y-%m-%d")] = desc
                break
            except ValueError:
                continue
    return holidays


def is_nse_open(target_date: date | None = None) -> Tuple[bool, str]:
    """Return (is_open, reason) for the NSE India equity segment on target_date (default: today IST)."""
    d = target_date or today_ist()
    if d.weekday() >= 5:
        return False, f"Weekend ({d.strftime('%A')})"

    d_str = d.strftime("%Y-%m-%d")
    source_label = "fallback"
    holidays: Dict[str, str] = {}
    try:
        live = _fetch_nse_holidays()
        if live:
            holidays = live
            source_label = "nse_api"
    except Exception:
        holidays = {}

    if not holidays:
        holidays = FALLBACK_HOLIDAYS
    else:
        # Merge fallback fixed holidays in case NSE API only covers one year
        for k, v in FALLBACK_HOLIDAYS.items():
            holidays.setdefault(k, v)

    if d_str in holidays:
        return False, f"NSE Holiday: {holidays[d_str]} ({source_label})"
    return True, f"NSE open ({source_label})"
