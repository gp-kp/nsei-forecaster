from __future__ import annotations

import sqlite3
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import COMMODITIES_MACRO, GLOBAL_INDICES, INDIAN_INDICES
from src.db import get_active_universe, load_market_data


def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _compute_atr_pct(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    return (atr / close.replace(0.0, np.nan)) * 100.0


def _compute_macd_norm(close: pd.Series) -> pd.Series:
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return ((macd - signal) / close.replace(0.0, np.nan)) * 100.0


def _safe_sym_name(sym: str) -> str:
    return sym.replace("^", "").replace("=", "_").replace("-", "_").replace(".", "_").lower()


def compute_breadth_features(conn: sqlite3.Connection) -> pd.DataFrame:
    """Compute daily Nifty 100 market breadth (% above SMA20/SMA50, % advancing)."""
    uni = get_active_universe(conn)
    if uni.empty:
        return pd.DataFrame()
    symbols = uni["symbol"].tolist()
    df = load_market_data(conn, symbols=symbols)
    if df.empty:
        return pd.DataFrame()

    close_mat = df.pivot_table(index="date", columns="symbol", values="close").sort_index()
    close_mat = close_mat.ffill(limit=5)
    sma20 = close_mat.rolling(20, min_periods=15).mean()
    sma50 = close_mat.rolling(50, min_periods=35).mean()
    rets = close_mat.pct_change()

    breadth = pd.DataFrame(index=close_mat.index)
    breadth["breadth_pct_above_sma20"] = (close_mat > sma20).mean(axis=1) * 100.0
    breadth["breadth_pct_above_sma50"] = (close_mat > sma50).mean(axis=1) * 100.0
    breadth["breadth_adv_ratio_1d"] = (rets > 0).mean(axis=1) * 100.0
    breadth["breadth_median_ret_5d"] = rets.rolling(5).sum().median(axis=1) * 100.0
    return breadth


def build_index_dataset(
    conn: sqlite3.Connection,
    target_symbol: str,
    active_features: Optional[Dict[str, bool]] = None,
) -> Tuple[pd.DataFrame, List[str], pd.Series]:
    """
    Build a strictly point-in-time feature matrix for predicting target_symbol's
    NEXT trading day close-to-close return.

    Row indexed by date `t` contains ONLY information available at or before date `t`
    (Indian close at `t`, global/commodity closes at or before `t`), and target `y[t]`
    is the percentage return from close[t] to close[t+1].
    Thus:
      - Training/backtest rows have non-NaN `y[t]`.
      - The latest row (`t = last Indian close date`) predicts the upcoming trading session `T+1`.
    """
    if active_features is None:
        active_features = {
            "include_global_indices": True,
            "include_commodities": True,
            "include_fx_rates": True,
            "include_breadth": True,
        }

    all_macro = list(INDIAN_INDICES.keys()) + list(GLOBAL_INDICES.keys()) + list(COMMODITIES_MACRO.keys())
    raw = load_market_data(conn, symbols=sorted(set(all_macro)))
    if raw.empty:
        return pd.DataFrame(), [], pd.Series(dtype=float)

    tgt_df = raw[raw["symbol"] == target_symbol].sort_values("date").set_index("date")
    if tgt_df.empty or len(tgt_df) < 120:
        return pd.DataFrame(), [], pd.Series(dtype=float)

    idx = tgt_df.index
    close_tgt = tgt_df["close"].astype(float)
    high_tgt = tgt_df["high"].astype(float).fillna(close_tgt)
    low_tgt = tgt_df["low"].astype(float).fillna(close_tgt)

    feats = pd.DataFrame(index=idx)

    # Target domestic technicals (at date t)
    for k in (1, 2, 3, 5, 10, 21):
        feats[f"tgt_ret_{k}d"] = close_tgt.pct_change(k) * 100.0
    feats["tgt_rsi14"] = _compute_rsi(close_tgt, 14)
    feats["tgt_macd_norm"] = _compute_macd_norm(close_tgt)
    feats["tgt_atr14_pct"] = _compute_atr_pct(high_tgt, low_tgt, close_tgt, 14)
    for win in (10, 20, 50, 200):
        sma = close_tgt.rolling(win, min_periods=max(5, win // 2)).mean()
        feats[f"tgt_vs_sma{win}"] = ((close_tgt / sma) - 1.0) * 100.0

    # Bollinger %B (20d)
    bb_mid = close_tgt.rolling(20, min_periods=15).mean()
    bb_std = close_tgt.rolling(20, min_periods=15).std()
    feats["tgt_bb_pctb"] = (close_tgt - (bb_mid - 2 * bb_std)) / ((4 * bb_std).replace(0.0, np.nan))
    feats["tgt_vol_20d"] = close_tgt.pct_change().rolling(20).std() * np.sqrt(252) * 100.0
    feats["tgt_intraday_range_pct"] = ((high_tgt - low_tgt) / close_tgt.replace(0.0, np.nan)) * 100.0
    feats["tgt_close_pos"] = (close_tgt - low_tgt) / (high_tgt - low_tgt).replace(0.0, np.nan)

    # Day of week seasonality
    feats["dow"] = idx.dayofweek.astype(float)

    # Pivot all macro closes and strictly align via forward-fill onto Indian trading calendar
    # Using ONLY observations with date <= t (no future data)
    close_pivot = raw.pivot_table(index="date", columns="symbol", values="close").sort_index()
    # Reindex to union first, ffill, then select target dates so weekend/holiday bars don't leak forward
    union_pivot = close_pivot.ffill()
    aligned = union_pivot.reindex(idx).ffill()

    def _add_external(sym: str, prefix: str, include_level: bool = False) -> None:
        if sym not in aligned.columns:
            return
        s = aligned[sym].astype(float)
        if s.dropna().shape[0] < 60:
            return
        feats[f"{prefix}_ret_1d"] = s.pct_change(1) * 100.0
        feats[f"{prefix}_ret_5d"] = s.pct_change(5) * 100.0
        feats[f"{prefix}_ret_21d"] = s.pct_change(21) * 100.0
        if include_level:
            feats[f"{prefix}_level"] = s
            feats[f"{prefix}_z20"] = (s - s.rolling(20, min_periods=10).mean()) / s.rolling(20, min_periods=10).std().replace(0.0, np.nan)

    # Domestic context indices
    for sym in ("^INDIAVIX", "^NSEBANK", "^CNXIT"):
        _add_external(sym, _safe_sym_name(sym), include_level=(sym == "^INDIAVIX"))

    # Global indices
    if active_features.get("include_global_indices", True):
        for sym in GLOBAL_INDICES:
            _add_external(sym, _safe_sym_name(sym), include_level=(sym == "^VIX"))

    # Commodities
    if active_features.get("include_commodities", True):
        for sym in ("BZ=F", "CL=F", "GC=F", "SI=F"):
            _add_external(sym, _safe_sym_name(sym), include_level=False)

    # FX & Rates
    if active_features.get("include_fx_rates", True):
        for sym in ("INR=X", "DX-Y.NYB", "^TNX"):
            _add_external(sym, _safe_sym_name(sym), include_level=(sym == "^TNX"))

    # Market breadth from Nifty 100
    if active_features.get("include_breadth", True):
        breadth = compute_breadth_features(conn)
        if not breadth.empty:
            breadth = breadth.reindex(idx).ffill()
            for col in breadth.columns:
                feats[col] = breadth[col]

    # Target: next trading day return in %
    y_next_ret = (close_tgt.shift(-1) / close_tgt - 1.0) * 100.0
    y_next_ret.name = "target_next_ret_pct"

    # Drop columns that are almost entirely missing
    valid_cols = [c for c in feats.columns if feats[c].notna().mean() >= 0.45]
    feats = feats[valid_cols].copy()

    # Replace infinities with NaN
    feats = feats.replace([np.inf, -np.inf], np.nan)

    # Drop early warmup rows
    feats = feats.iloc[60:].copy()
    y_next_ret = y_next_ret.reindex(feats.index)

    feature_cols = list(feats.columns)
    return feats, feature_cols, y_next_ret


def build_stock_dataset(
    conn: sqlite3.Connection,
    horizon_days: int,
    include_delivery: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build a cross-sectional panel dataset across Nifty 100 for a given horizon (5, 21, 63 days).
    Includes OHLCV technicals, relative strength vs Nifty 50, macro correlations (Brent & USD/INR),
    optional NSE delivery %, and forward `horizon_days` close-to-close return (`target_ret_pct`)
    plus forward excess return vs Nifty 50 (`target_alpha_pct`).
    """
    uni = get_active_universe(conn)
    if uni.empty:
        return pd.DataFrame(), []

    symbols = uni["symbol"].tolist()
    meta_map = uni.set_index("symbol")[["company_name", "sector"]].to_dict(orient="index")

    raw_eq = load_market_data(conn, symbols=symbols)
    if raw_eq.empty:
        return pd.DataFrame(), []

    raw_macro = load_market_data(conn, symbols=["^NSEI", "BZ=F", "INR=X", "GC=F"])
    macro_close = (
        raw_macro.pivot_table(index="date", columns="symbol", values="close").sort_index().ffill()
        if not raw_macro.empty
        else pd.DataFrame()
    )

    nifty_close = macro_close["^NSEI"] if "^NSEI" in macro_close.columns else pd.Series(dtype=float)
    brent_ret = macro_close["BZ=F"].pct_change() if "BZ=F" in macro_close.columns else pd.Series(dtype=float)
    usdinr_ret = macro_close["INR=X"].pct_change() if "INR=X" in macro_close.columns else pd.Series(dtype=float)

    frames: List[pd.DataFrame] = []
    for sym, grp in raw_eq.groupby("symbol"):
        g = grp.sort_values("date").set_index("date").copy()
        if len(g) < 150:
            continue

        close = g["close"].astype(float)
        high = g["high"].astype(float).fillna(close)
        low = g["low"].astype(float).fillna(close)
        vol = g["volume"].astype(float).fillna(0.0)

        out = pd.DataFrame(index=g.index)
        out["symbol"] = sym
        out["close"] = close

        # Multi-horizon momentum returns
        for k in (5, 10, 21, 63, 126):
            out[f"ret_{k}d"] = close.pct_change(k) * 100.0

        # Technicals
        out["rsi14"] = _compute_rsi(close, 14)
        out["macd_norm"] = _compute_macd_norm(close)
        out["atr14_pct"] = _compute_atr_pct(high, low, close, 14)
        out["vol_21d"] = close.pct_change().rolling(21).std() * np.sqrt(252) * 100.0
        out["vol_63d"] = close.pct_change().rolling(63).std() * np.sqrt(252) * 100.0

        for win in (20, 50, 200):
            sma = close.rolling(win, min_periods=max(10, win // 2)).mean()
            out[f"dist_sma{win}"] = ((close / sma) - 1.0) * 100.0

        high_252 = close.rolling(252, min_periods=60).max()
        low_252 = close.rolling(252, min_periods=60).min()
        out["dist_52w_high"] = ((close / high_252) - 1.0) * 100.0
        out["dist_52w_low"] = ((close / low_252) - 1.0) * 100.0

        # Liquidity & volume surge
        vol_sma20 = vol.rolling(20, min_periods=10).mean().replace(0.0, np.nan)
        out["vol_ratio_20d"] = (vol / vol_sma20).clip(0.0, 10.0)
        out["ret_5d_x_vol"] = out["ret_5d"] * np.log1p(out["vol_ratio_20d"].fillna(1.0))

        # Delivery % (populated for recent NSE Bhavcopy days)
        if include_delivery and "delivery_pct" in g.columns:
            out["delivery_pct"] = pd.to_numeric(g["delivery_pct"], errors="coerce")
        else:
            out["delivery_pct"] = np.nan

        # Relative strength vs Nifty 50 & macro sensitivity
        if not nifty_close.empty:
            n_aligned = nifty_close.reindex(g.index).ffill()
            for k in (5, 21, 63):
                out[f"rs_nifty_{k}d"] = (close.pct_change(k) - n_aligned.pct_change(k)) * 100.0
            n_fwd = (n_aligned.shift(-horizon_days) / n_aligned - 1.0) * 100.0
        else:
            n_fwd = pd.Series(np.nan, index=g.index)

        stk_ret1 = close.pct_change()
        if not brent_ret.empty:
            out["corr_brent_63d"] = stk_ret1.rolling(63, min_periods=30).corr(brent_ret.reindex(g.index).fillna(0.0))
        if not usdinr_ret.empty:
            out["corr_usdinr_63d"] = stk_ret1.rolling(63, min_periods=30).corr(usdinr_ret.reindex(g.index).fillna(0.0))

        # Forward targets
        out["target_ret_pct"] = (close.shift(-horizon_days) / close - 1.0) * 100.0
        out["target_alpha_pct"] = out["target_ret_pct"] - n_fwd
        # Forward max high and min low over the horizon window for MFE/MAE threshold calibration
        # Shift by -1 so window covers [t+1 ... t+horizon_days]
        fwd_high = high.shift(-1).rolling(horizon_days, min_periods=horizon_days).max().shift(-(horizon_days - 1))
        fwd_low = low.shift(-1).rolling(horizon_days, min_periods=horizon_days).min().shift(-(horizon_days - 1))
        out["fwd_max_high_pct"] = (fwd_high / close - 1.0) * 100.0
        out["fwd_min_low_pct"] = (fwd_low / close - 1.0) * 100.0

        # Trim initial warmup
        out = out.iloc[65:].reset_index()
        frames.append(out)

    if not frames:
        return pd.DataFrame(), []

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.replace([np.inf, -np.inf], np.nan)
    panel["company_name"] = panel["symbol"].map(lambda s: meta_map.get(s, {}).get("company_name", s))
    panel["sector"] = panel["symbol"].map(lambda s: meta_map.get(s, {}).get("sector", "Unknown"))

    exclude = {
        "date", "symbol", "company_name", "sector", "close",
        "target_ret_pct", "target_alpha_pct", "fwd_max_high_pct", "fwd_min_low_pct",
    }
    feature_cols = [c for c in panel.columns if c not in exclude and c != "delivery_pct"]

    # Add cross-sectional rank features per date for stronger relative ranking
    for col in ("ret_5d", "ret_21d", "ret_63d", "rs_nifty_21d", "dist_52w_high", "vol_21d"):
        if col in panel.columns:
            rcol = f"{col}_xrank"
            panel[rcol] = panel.groupby("date")[col].rank(pct=True)
            feature_cols.append(rcol)

    return panel, feature_cols


def get_macro_snapshot(conn: sqlite3.Connection) -> List[Dict[str, object]]:
    """Return latest close, 1D %, and 5D % changes for global indices, Indian indices, and commodities."""
    all_syms = {**INDIAN_INDICES, **GLOBAL_INDICES, **COMMODITIES_MACRO}
    raw = load_market_data(conn, symbols=list(all_syms.keys()))
    if raw.empty:
        return []

    rows: List[Dict[str, object]] = []
    for sym, label in all_syms.items():
        sub = raw[raw["symbol"] == sym].sort_values("date")
        if sub.empty:
            continue
        last_close = float(sub["close"].iloc[-1])
        last_date = sub["date"].iloc[-1].strftime("%Y-%m-%d")
        prev_1d = float(sub["close"].iloc[-2]) if len(sub) >= 2 else None
        prev_5d = float(sub["close"].iloc[-6]) if len(sub) >= 6 else None
        ret_1d = ((last_close / prev_1d) - 1.0) * 100.0 if prev_1d else None
        ret_5d = ((last_close / prev_5d) - 1.0) * 100.0 if prev_5d else None

        if sym in INDIAN_INDICES:
            group = "India"
        elif sym in GLOBAL_INDICES:
            group = "Global"
        else:
            group = "Commodities & Macro"

        rows.append(
            {
                "group": group,
                "symbol": sym,
                "name": label,
                "date": last_date,
                "close": round(last_close, 2),
                "ret_1d_pct": round(ret_1d, 2) if ret_1d is not None else None,
                "ret_5d_pct": round(ret_5d, 2) if ret_5d is not None else None,
            }
        )
    return rows
