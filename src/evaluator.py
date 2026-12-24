from __future__ import annotations

import json
import sqlite3
from datetime import date
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import (
    HORIZONS,
    STOCK_BACKTEST_PREDS_PATH,
    load_active_config,
    load_thresholds,
    save_active_config,
    save_thresholds,
)
from src.db import utc_now_iso


def reconcile_actuals(conn: sqlite3.Connection) -> Dict[str, Any]:
    """
    Reconcile all logged index forecasts and stock suggestions against actual market prices.
    - Index forecasts: evaluated once the actual bar for `forecast_for_date` (or the next trading day > as_of_date) exists.
    - Stock suggestions: evaluated daily as interim (OPEN) until `horizon_days` trading bars pass, then finalized (CLOSED).
    """
    now = utc_now_iso()
    idx_evaluated = 0
    stk_evaluated = 0

    # 1. Reconcile Index Forecasts
    pending_idx = conn.execute(
        """
        SELECT f.*
        FROM index_forecasts f
        LEFT JOIN index_evaluations e ON e.forecast_id = f.id
        WHERE e.id IS NULL
        ORDER BY f.as_of_date ASC
        """
    ).fetchall()

    for f in pending_idx:
        # Find the first actual bar strictly after as_of_date
        nxt = conn.execute(
            """
            SELECT date, close FROM market_data
            WHERE symbol = ? AND date > ?
            ORDER BY date ASC
            LIMIT 1
            """,
            (f["symbol"], f["as_of_date"]),
        ).fetchone()
        if not nxt:
            continue

        prev_close = f["last_close"]
        if prev_close is None:
            pr = conn.execute(
                "SELECT close FROM market_data WHERE symbol = ? AND date = ?",
                (f["symbol"], f["as_of_date"]),
            ).fetchone()
            prev_close = float(pr["close"]) if pr else None
        if not prev_close:
            continue

        actual_close = float(nxt["close"])
        actual_ret_pct = ((actual_close / prev_close) - 1.0) * 100.0
        if actual_ret_pct > 0.05:
            actual_dir = "BULLISH"
        elif actual_ret_pct < -0.05:
            actual_dir = "BEARISH"
        else:
            actual_dir = "NEUTRAL"

        # Directional hit compares sign of actual return against predicted direction (or prob_up >= 0.5)
        pred_up = (f["prob_up"] is not None and f["prob_up"] >= 0.5) or (f["pred_direction"] == "BULLISH")
        actual_up = actual_ret_pct > 0
        dir_hit = 1 if pred_up == actual_up else 0

        abs_err = abs(actual_ret_pct - float(f["pred_return_pct"] or 0.0))
        sq_err = (actual_ret_pct - float(f["pred_return_pct"] or 0.0)) ** 2
        in_range = 1 if (float(f["pred_low_pct"]) <= actual_ret_pct <= float(f["pred_high_pct"])) else 0

        conn.execute(
            """
            INSERT INTO index_evaluations (
                forecast_id, forecast_for_date, symbol, model_version,
                actual_close, prev_close, actual_return_pct, actual_direction,
                direction_hit, abs_error_pct, sq_error_pct, in_range, evaluated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(forecast_id) DO UPDATE SET
                actual_close = excluded.actual_close,
                actual_return_pct = excluded.actual_return_pct,
                actual_direction = excluded.actual_direction,
                direction_hit = excluded.direction_hit,
                abs_error_pct = excluded.abs_error_pct,
                sq_error_pct = excluded.sq_error_pct,
                in_range = excluded.in_range,
                evaluated_at = excluded.evaluated_at
            """,
            (
                f["id"],
                nxt["date"],
                f["symbol"],
                f["model_version"],
                round(actual_close, 2),
                round(prev_close, 2),
                round(actual_ret_pct, 3),
                actual_dir,
                dir_hit,
                round(abs_err, 3),
                round(sq_err, 4),
                in_range,
                now,
            ),
        )
        idx_evaluated += 1

    # 2. Reconcile Stock Suggestions (all open + never-evaluated)
    stock_rows = conn.execute(
        """
        SELECT s.*, e.status AS existing_status
        FROM stock_suggestions s
        LEFT JOIN stock_evaluations e ON e.suggestion_id = s.id
        WHERE e.id IS NULL OR e.status = 'OPEN'
        ORDER BY s.as_of_date ASC
        """
    ).fetchall()

    for s in stock_rows:
        h_days = int(s["horizon_days"])
        bars = conn.execute(
            """
            SELECT date, high, low, close FROM market_data
            WHERE symbol = ? AND date > ?
            ORDER BY date ASC
            LIMIT ?
            """,
            (s["symbol"], s["as_of_date"], h_days),
        ).fetchall()

        if not bars:
            continue

        entry = float(s["entry_price"])
        target_up = float(s["target_upside_pct"])
        max_dn = float(s["max_downside_pct"])

        days_elapsed = len(bars)
        latest_bar = bars[-1]
        latest_date = latest_bar["date"]
        latest_price = float(latest_bar["close"])
        realized_ret = ((latest_price / entry) - 1.0) * 100.0

        highs = [float(b["high"]) if b["high"] is not None else float(b["close"]) for b in bars]
        lows = [float(b["low"]) if b["low"] is not None else float(b["close"]) for b in bars]
        mfe_pct = ((max(highs) / entry) - 1.0) * 100.0
        mae_pct = ((min(lows) / entry) - 1.0) * 100.0

        target_hit = 1 if mfe_pct >= target_up else 0
        stop_hit = 1 if mae_pct <= -max_dn else 0

        # Determine first-hit outcome conservatively (if both hit inside window, check day by day)
        outcome = "OPEN"
        if target_hit or stop_hit:
            for b in bars:
                bh = ((float(b["high"] or b["close"]) / entry) - 1.0) * 100.0
                bl = ((float(b["low"] or b["close"]) / entry) - 1.0) * 100.0
                if bl <= -max_dn and bh >= target_up:
                    outcome = "BOTH_HIT_STOP_FIRST"
                    break
                if bl <= -max_dn:
                    outcome = "STOP_HIT"
                    break
                if bh >= target_up:
                    outcome = "TARGET_HIT"
                    break

        status = "CLOSED" if days_elapsed >= h_days else "OPEN"
        if status == "CLOSED" and outcome == "OPEN":
            outcome = "EXPIRED_WIN" if realized_ret > 0 else "EXPIRED_LOSS"

        # Benchmark return vs Nifty 50 over exact same dates
        n_entry = conn.execute(
            "SELECT close FROM market_data WHERE symbol = '^NSEI' AND date <= ? ORDER BY date DESC LIMIT 1",
            (s["as_of_date"],),
        ).fetchone()
        n_latest = conn.execute(
            "SELECT close FROM market_data WHERE symbol = '^NSEI' AND date <= ? ORDER BY date DESC LIMIT 1",
            (latest_date,),
        ).fetchone()
        nifty_ret = ((float(n_latest["close"]) / float(n_entry["close"])) - 1.0) * 100.0 if (n_entry and n_latest) else None
        alpha_pct = (realized_ret - nifty_ret) if nifty_ret is not None else None

        conn.execute(
            """
            INSERT INTO stock_evaluations (
                suggestion_id, as_of_date, horizon, model_version, symbol,
                status, days_elapsed, latest_date, latest_price,
                realized_return_pct, nifty_return_pct, alpha_pct,
                max_favorable_pct, max_adverse_pct, target_hit, stop_hit,
                outcome, evaluated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(suggestion_id) DO UPDATE SET
                status = excluded.status,
                days_elapsed = excluded.days_elapsed,
                latest_date = excluded.latest_date,
                latest_price = excluded.latest_price,
                realized_return_pct = excluded.realized_return_pct,
                nifty_return_pct = excluded.nifty_return_pct,
                alpha_pct = excluded.alpha_pct,
                max_favorable_pct = excluded.max_favorable_pct,
                max_adverse_pct = excluded.max_adverse_pct,
                target_hit = excluded.target_hit,
                stop_hit = excluded.stop_hit,
                outcome = excluded.outcome,
                evaluated_at = excluded.evaluated_at
            """,
            (
                s["id"],
                s["as_of_date"],
                s["horizon"],
                s["model_version"],
                s["symbol"],
                status,
                days_elapsed,
                latest_date,
                round(latest_price, 2),
                round(realized_ret, 2),
                round(nifty_ret, 2) if nifty_ret is not None else None,
                round(alpha_pct, 2) if alpha_pct is not None else None,
                round(mfe_pct, 2),
                round(mae_pct, 2),
                target_hit,
                stop_hit,
                outcome,
                now,
            ),
        )
        stk_evaluated += 1

    conn.commit()
    return {
        "index_forecasts_evaluated": idx_evaluated,
        "stock_suggestions_updated": stk_evaluated,
    }


def get_parallel_run_scorecard(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Summarize live parallel-run evaluations for indices and stocks."""
    idx_df = pd.read_sql_query(
        """
        SELECT f.symbol, f.model_version, f.role, f.as_of_date, f.last_close,
               f.pred_direction, f.prob_up, f.pred_return_pct, f.pred_low_pct, f.pred_high_pct,
               e.actual_close, e.actual_return_pct, e.actual_direction,
               e.direction_hit, e.abs_error_pct, e.sq_error_pct, e.in_range, e.forecast_for_date
        FROM index_evaluations e
        JOIN index_forecasts f ON f.id = e.forecast_id
        ORDER BY e.forecast_for_date DESC, f.symbol ASC, f.role ASC
        """,
        conn,
    )
    index_summary: List[Dict[str, Any]] = []
    index_live_history: List[Dict[str, Any]] = []
    if not idx_df.empty:
        index_live_history = idx_df.to_dict(orient="records")
        for (sym, mver, role), grp in idx_df.groupby(["symbol", "model_version", "role"]):
            index_summary.append(
                {
                    "symbol": sym,
                    "model_version": mver,
                    "role": role,
                    "n_obs": int(len(grp)),
                    "dir_accuracy_pct": round(float(grp["direction_hit"].mean() * 100.0), 1),
                    "mae_pct": round(float(grp["abs_error_pct"].mean()), 3),
                    "rmse_pct": round(float(np.sqrt(grp["sq_error_pct"].mean())), 3),
                    "range_hit_pct": round(float(grp["in_range"].mean() * 100.0), 1),
                }
            )

    stk_df = pd.read_sql_query(
        """
        SELECT s.horizon, s.horizon_days, s.model_version, s.symbol, s.company_name,
               s.sector, s.rank, s.as_of_date, s.entry_price, s.pred_return_pct,
               s.target_upside_pct, s.max_downside_pct, s.target_price, s.stop_price,
               e.status, e.days_elapsed, e.latest_date, e.latest_price,
               e.realized_return_pct, e.nifty_return_pct, e.alpha_pct,
               e.max_favorable_pct, e.max_adverse_pct, e.target_hit,
               e.stop_hit, e.outcome
        FROM stock_evaluations e
        JOIN stock_suggestions s ON s.id = e.suggestion_id
        ORDER BY e.as_of_date DESC, s.horizon ASC, s.rank ASC
        """,
        conn,
    )
    stock_summary: List[Dict[str, Any]] = []
    all_evaluated_picks: List[Dict[str, Any]] = []
    if not stk_df.empty:
        all_evaluated_picks = stk_df.to_dict(orient="records")
        for (horizon, status), grp in stk_df.groupby(["horizon", "status"]):
            stock_summary.append(
                {
                    "horizon": horizon,
                    "status": status,
                    "n_picks": int(len(grp)),
                    "avg_ret_pct": round(float(grp["realized_return_pct"].mean()), 2),
                    "avg_alpha_pct": round(float(grp["alpha_pct"].dropna().mean()), 2) if grp["alpha_pct"].notna().any() else None,
                    "win_rate_pct": round(float((grp["realized_return_pct"] > 0).mean() * 100.0), 1),
                    "target_hit_pct": round(float(grp["target_hit"].mean() * 100.0), 1),
                    "stop_hit_pct": round(float(grp["stop_hit"].mean() * 100.0), 1),
                }
            )

    open_picks_df = pd.read_sql_query(
        """
        SELECT s.as_of_date, s.horizon, s.horizon_days, s.rank, s.symbol,
               s.company_name, s.sector, s.entry_price, s.pred_return_pct,
               s.target_upside_pct, s.max_downside_pct, s.target_price, s.stop_price,
               COALESCE(e.status, 'PENDING') AS status,
               COALESCE(e.days_elapsed, 0) AS days_elapsed,
               e.latest_date, e.latest_price,
               e.realized_return_pct, e.nifty_return_pct, e.alpha_pct,
               e.max_favorable_pct, e.max_adverse_pct,
               COALESCE(e.target_hit, 0) AS target_hit,
               COALESCE(e.stop_hit, 0) AS stop_hit,
               COALESCE(e.outcome, 'PENDING') AS outcome
        FROM stock_suggestions s
        LEFT JOIN stock_evaluations e ON e.suggestion_id = s.id
        WHERE COALESCE(e.status, 'PENDING') IN ('PENDING', 'OPEN')
        ORDER BY s.as_of_date DESC, s.horizon ASC, s.rank ASC
        LIMIT 60
        """,
        conn,
    )

    decisions_df = pd.read_sql_query(
        "SELECT decision_date, item_type, item_key, action, rationale FROM governance_decisions ORDER BY id DESC LIMIT 10",
        conn,
    )

    return {
        "index_live_summary": index_summary,
        "index_live_history": index_live_history,
        "stock_live_summary": stock_summary,
        "all_evaluated_picks": all_evaluated_picks,
        "total_index_logged": int(conn.execute("SELECT COUNT(*) FROM index_forecasts").fetchone()[0]),
        "total_stock_logged": int(conn.execute("SELECT COUNT(*) FROM stock_suggestions").fetchone()[0]),
        "open_stock_picks": open_picks_df.to_dict(orient="records"),
        "recent_decisions": decisions_df.to_dict(orient="records"),
    }


def run_threshold_calibration(conn: sqlite3.Connection, top_n: int = 5) -> Dict[str, List[Dict[str, Any]]]:
    """
    Evaluate candidate (upside_required_pct, downside_allowed_pct) grids per horizon
    against walk-forward backtest top-N picks (augmented by closed live picks if present).
    """
    grids: Dict[str, List[tuple[float, float]]] = {
        "1W": [(2.0, 1.5), (3.0, 2.0), (4.0, 2.5), (5.0, 2.5)],
        "1M": [(5.0, 3.0), (7.0, 4.0), (9.0, 5.0), (12.0, 6.0)],
        "3M": [(10.0, 6.0), (14.0, 7.0), (18.0, 9.0), (22.0, 10.0)],
    }

    if not STOCK_BACKTEST_PREDS_PATH.exists():
        return {}

    bt = pd.read_csv(STOCK_BACKTEST_PREDS_PATH)
    if bt.empty:
        return {}

    # Also grab any closed live picks to blend into the evaluation pool
    live_closed = pd.read_sql_query(
        """
        SELECT s.horizon, e.realized_return_pct AS target_ret_pct,
               e.max_favorable_pct AS fwd_max_high_pct,
               e.max_adverse_pct AS fwd_min_low_pct
        FROM stock_evaluations e
        JOIN stock_suggestions s ON s.id = e.suggestion_id
        WHERE e.status = 'CLOSED'
        """,
        conn,
    )

    results: Dict[str, List[Dict[str, Any]]] = {}
    for horizon in HORIZONS:
        hdf = bt[bt["horizon"] == horizon].copy()
        if hdf.empty:
            continue
        # Select top N ranked picks per date from the walk-forward out-of-sample predictions
        top_picks = (
            hdf.sort_values(["date", "pred_ensemble"], ascending=[True, False])
            .groupby("date")
            .head(top_n)[["target_ret_pct", "fwd_max_high_pct", "fwd_min_low_pct"]]
            .dropna()
        )
        if not live_closed.empty:
            lc = live_closed[live_closed["horizon"] == horizon][["target_ret_pct", "fwd_max_high_pct", "fwd_min_low_pct"]].dropna()
            if not lc.empty:
                top_picks = pd.concat([top_picks, lc], ignore_index=True)

        if top_picks.empty:
            continue

        grid_rows: List[Dict[str, Any]] = []
        for up_pct, dn_pct in grids.get(horizon, []):
            hit_up = top_picks["fwd_max_high_pct"] >= up_pct
            hit_dn = top_picks["fwd_min_low_pct"] <= -dn_pct
            # Conservative rule: if both barrier thresholds touched in the window, assume stop hit first
            sim_ret = np.where(
                hit_dn,
                -dn_pct,
                np.where(hit_up, up_pct, top_picks["target_ret_pct"]),
            )
            wins = sim_ret[sim_ret > 0]
            losses = -sim_ret[sim_ret < 0]
            pf = float(wins.sum() / losses.sum()) if losses.sum() > 0 else float("inf")

            grid_rows.append(
                {
                    "upside_pct": up_pct,
                    "downside_pct": dn_pct,
                    "rr_ratio": round(up_pct / dn_pct, 2),
                    "n_trades": int(len(top_picks)),
                    "target_hit_pct": round(float((hit_up & ~hit_dn).mean() * 100.0), 1),
                    "stop_hit_pct": round(float(hit_dn.mean() * 100.0), 1),
                    "win_rate_pct": round(float((sim_ret > 0).mean() * 100.0), 1),
                    "avg_sim_ret_pct": round(float(sim_ret.mean()), 2),
                    "profit_factor": round(pf, 2) if np.isfinite(pf) else 99.0,
                }
            )
        results[horizon] = grid_rows

    return results


def record_decision(
    conn: sqlite3.Connection,
    item_type: str,
    item_key: str,
    action: str,
    rationale: str = "",
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Record a human-in-the-loop ADOPT / DITCH / KEEP_TESTING decision and apply
    approved updates to config/active_config.json or config/thresholds.json.
    """
    action_u = action.upper().strip()
    if action_u not in {"ADOPT", "DITCH", "KEEP_TESTING"}:
        raise ValueError("action must be ADOPT, DITCH, or KEEP_TESTING")

    item_type_l = item_type.lower().strip()
    params = params or {}
    applied_note = "Logged decision only (no config change)."

    if action_u == "ADOPT":
        if item_type_l == "index_model":
            cfg = load_active_config()
            cfg["index_champion"] = item_key
            save_active_config(cfg)
            applied_note = f"Promoted index champion -> {item_key}"
        elif item_type_l == "stock_model":
            cfg = load_active_config()
            cfg["stock_champion"] = item_key
            save_active_config(cfg)
            applied_note = f"Promoted stock champion -> {item_key}"
        elif item_type_l == "threshold":
            # item_key expected as 1W / 1M / 3M; params: {"upside_pct": ..., "downside_pct": ...}
            hkey = item_key.upper()
            thresholds = load_thresholds()
            if hkey not in thresholds:
                raise ValueError(f"Unknown horizon key '{hkey}' for threshold update")
            if "upside_pct" in params and "downside_pct" in params:
                thresholds[hkey]["mode"] = "fixed"
                thresholds[hkey]["target_upside_pct"] = float(params["upside_pct"])
                thresholds[hkey]["max_downside_pct"] = float(params["downside_pct"])
                save_thresholds(thresholds)
                applied_note = f"Updated {hkey} threshold -> fixed +{params['upside_pct']}% / -{params['downside_pct']}%"
            elif "atr_upside_mult" in params and "atr_downside_mult" in params:
                thresholds[hkey]["mode"] = "atr"
                thresholds[hkey]["atr_upside_mult"] = float(params["atr_upside_mult"])
                thresholds[hkey]["atr_downside_mult"] = float(params["atr_downside_mult"])
                save_thresholds(thresholds)
                applied_note = f"Updated {hkey} ATR mults -> {params['atr_upside_mult']}x / {params['atr_downside_mult']}x"
        elif item_type_l == "feature":
            cfg = load_active_config()
            cfg.setdefault("active_features", {})[item_key] = True
            save_active_config(cfg)
            applied_note = f"Enabled feature flag '{item_key}'"

    elif action_u == "DITCH":
        if item_type_l == "index_model":
            cfg = load_active_config()
            cfg["index_challengers"] = [c for c in cfg.get("index_challengers", []) if c != item_key]
            save_active_config(cfg)
            applied_note = f"Removed index challenger '{item_key}'"
        elif item_type_l == "stock_model":
            cfg = load_active_config()
            cfg["stock_challengers"] = [c for c in cfg.get("stock_challengers", []) if c != item_key]
            save_active_config(cfg)
            applied_note = f"Removed stock challenger '{item_key}'"
        elif item_type_l == "feature":
            cfg = load_active_config()
            cfg.setdefault("active_features", {})[item_key] = False
            save_active_config(cfg)
            applied_note = f"Disabled feature flag '{item_key}'"

    today_str = date.today().strftime("%Y-%m-%d")
    now = utc_now_iso()
    conn.execute(
        """
        INSERT INTO governance_decisions (
            decision_date, item_type, item_key, action, rationale, params_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (today_str, item_type_l, item_key, action_u, rationale, json.dumps(params), now),
    )
    conn.commit()
    return {
        "decision_date": today_str,
        "item_type": item_type_l,
        "item_key": item_key,
        "action": action_u,
        "applied": applied_note,
    }
