from __future__ import annotations

import html
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import (
    BACKTEST_SUMMARY_PATH,
    REPORTS_DIR,
    SOURCE_HEALTH_PATH,
    TARGET_INDICES,
    load_active_config,
    load_json,
)
from src.evaluator import get_parallel_run_scorecard, run_threshold_calibration
from src.features import get_macro_snapshot


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val))


def _fmt_num(val: Any, decimals: int = 2) -> str:
    if val is None:
        return "—"
    try:
        return f"{float(val):,.{decimals}f}"
    except (TypeError, ValueError):
        return "—"


def _fmt_pct(val: Any, decimals: int = 2, signed: bool = True) -> str:
    if val is None:
        return "—"
    try:
        v = float(val)
        return f"{v:+.{decimals}f}%" if signed else f"{v:.{decimals}f}%"
    except (TypeError, ValueError):
        return "—"


def _tone_class(val: Any) -> str:
    if val is None:
        return "neutral"
    try:
        v = float(val)
        if v > 0.0001:
            return "pos"
        if v < -0.0001:
            return "neg"
        return "neutral"
    except (TypeError, ValueError):
        return "neutral"


def _dir_badge(direction: str) -> str:
    d = (direction or "NEUTRAL").upper()
    cls = "badge-pos" if d == "BULLISH" else ("badge-neg" if d == "BEARISH" else "badge-neu")
    return f'<span class="badge {cls}">{_esc(d)}</span>'


def _outcome_badge(outcome: str) -> str:
    o = (outcome or "PENDING").upper()
    if "TARGET" in o or o == "EXPIRED_WIN":
        cls = "badge-pos"
    elif "STOP" in o or o == "EXPIRED_LOSS":
        cls = "badge-neg"
    elif o == "OPEN":
        cls = "badge-info"
    else:
        cls = "badge-neu"
    return f'<span class="badge {cls}">{_esc(o.replace("_", " "))}</span>'


def _render_range_bar(low: float, high: float, pred: float) -> str:
    lo = min(low, -1.5)
    hi = max(high, 1.5)
    span = max(hi - lo, 0.5)
    left_pct = max(0.0, min(100.0, (low - lo) / span * 100.0))
    width_pct = max(2.0, min(100.0 - left_pct, (high - low) / span * 100.0))
    zero_pct = max(0.0, min(100.0, (0.0 - lo) / span * 100.0))
    pred_pct = max(0.0, min(100.0, (pred - lo) / span * 100.0))
    return (
        f'<div class="range-bar-wrap">'
        f'  <div class="range-track">'
        f'    <div class="range-fill" style="left:{left_pct:.1f}%;width:{width_pct:.1f}%;"></div>'
        f'    <div class="range-zero" style="left:{zero_pct:.1f}%;" title="0.00%"></div>'
        f'    <div class="range-marker" style="left:{pred_pct:.1f}%;" title="Expected {pred:+.2f}%"></div>'
        f'  </div>'
        f'  <div class="range-labels"><span>{low:+.2f}%</span><span>80% band</span><span>{high:+.2f}%</span></div>'
        f'</div>'
    )


def _render_stop_target_bar(
    target_up: float,
    max_dn: float,
    current_ret: Optional[float],
    mfe_pct: Optional[float],
    mae_pct: Optional[float],
) -> str:
    lo = -max(abs(max_dn), 1.0)
    hi = max(abs(target_up), 1.0)
    if mae_pct is not None:
        lo = min(lo, float(mae_pct))
    if mfe_pct is not None:
        hi = max(hi, float(mfe_pct))
    span = max(hi - lo, 1.0)

    def pos(x: float) -> float:
        return max(0.0, min(100.0, (x - lo) / span * 100.0))

    stop_p = pos(-abs(max_dn))
    entry_p = pos(0.0)
    tgt_p = pos(abs(target_up))

    range_html = ""
    if mfe_pct is not None and mae_pct is not None:
        r_l = pos(float(mae_pct))
        r_w = max(1.5, pos(float(mfe_pct)) - r_l)
        range_html = f'<div class="st-mfe" style="left:{r_l:.1f}%;width:{r_w:.1f}%;" title="MAE {mae_pct:+.2f}% to MFE {mfe_pct:+.2f}%"></div>'

    cur_html = ""
    if current_ret is not None:
        c_p = pos(float(current_ret))
        c_cls = "pos" if current_ret >= 0 else "neg"
        cur_html = f'<div class="st-dot {c_cls}" style="left:{c_p:.1f}%;" title="Current {current_ret:+.2f}%"></div>'

    return (
        f'<div class="st-wrap">'
        f'  <div class="st-track">'
        f'    {range_html}'
        f'    <div class="st-tick stop" style="left:{stop_p:.1f}%;" title="Stop -{max_dn:.2f}%"></div>'
        f'    <div class="st-tick entry" style="left:{entry_p:.1f}%;" title="Entry 0%"></div>'
        f'    <div class="st-tick target" style="left:{tgt_p:.1f}%;" title="Target +{target_up:.2f}%"></div>'
        f'    {cur_html}'
        f'  </div>'
        f'  <div class="st-labels"><span class="neg">-{max_dn:.1f}%</span><span>0%</span><span class="pos">+{target_up:.1f}%</span></div>'
        f'</div>'
    )


def _pf_heat_style(pf: float) -> str:
    if pf >= 1.25:
        return "background:rgba(16,185,129,0.22);color:var(--pos-ink);font-weight:700;"
    if pf >= 1.0:
        return "background:rgba(16,185,129,0.12);color:var(--pos-ink);font-weight:600;"
    if pf >= 0.8:
        return "background:rgba(245,158,11,0.14);color:var(--warn-ink);"
    return "background:rgba(239,68,68,0.14);color:var(--neg-ink);"


def load_latest_forecasts_from_db(conn: sqlite3.Connection) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load the most recent logged index forecasts and stock suggestions from SQLite."""
    idx_date_row = conn.execute("SELECT MAX(forecast_for_date) AS d FROM index_forecasts").fetchone()
    idx_forecasts: List[Dict[str, Any]] = []
    if idx_date_row and idx_date_row["d"]:
        rows = conn.execute(
            "SELECT * FROM index_forecasts WHERE forecast_for_date = ? ORDER BY symbol ASC, role ASC, model_version ASC",
            (idx_date_row["d"],),
        ).fetchall()
        for r in rows:
            d = dict(r)
            d["name"] = TARGET_INDICES.get(d["symbol"], d["symbol"])
            d["top_drivers"] = json.loads(d.get("top_drivers_json") or "[]")
            idx_forecasts.append(d)

    stk_date_row = conn.execute("SELECT MAX(as_of_date) AS d FROM stock_suggestions").fetchone()
    stk_picks: List[Dict[str, Any]] = []
    if stk_date_row and stk_date_row["d"]:
        rows = conn.execute(
            "SELECT * FROM stock_suggestions WHERE as_of_date = ? ORDER BY horizon ASC, rank ASC",
            (stk_date_row["d"],),
        ).fetchall()
        for r in rows:
            d = dict(r)
            d["signals"] = json.loads(d.get("signals_json") or "[]")
            stk_picks.append(d)

    return idx_forecasts, stk_picks


def generate_html_report(
    conn: sqlite3.Connection,
    index_forecasts: Optional[List[Dict[str, Any]]] = None,
    stock_suggestions: Optional[List[Dict[str, Any]]] = None,
    report_date: Optional[str] = None,
) -> tuple[Path, Path]:
    """Generate a self-contained interactive HTML dashboard and overwrite reports/latest.html."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if index_forecasts is None or stock_suggestions is None:
        db_idx, db_stk = load_latest_forecasts_from_db(conn)
        if index_forecasts is None:
            index_forecasts = db_idx
        if stock_suggestions is None:
            stock_suggestions = db_stk

    if not report_date:
        if index_forecasts:
            report_date = index_forecasts[0]["forecast_for_date"]
        else:
            report_date = datetime.now().strftime("%Y-%m-%d")

    cfg = load_active_config()
    bt_summary = load_json(BACKTEST_SUMMARY_PATH, {})
    health = load_json(SOURCE_HEALTH_PATH, {})
    macro_rows = get_macro_snapshot(conn)
    scorecard = get_parallel_run_scorecard(conn)
    calibration = run_threshold_calibration(conn, top_n=int(cfg.get("top_n_picks", 5)))

    # Key pulse pills for hero strip
    pulse_syms = ["^NSEI", "^INDIAVIX", "^GSPC", "^IXIC", "BZ=F", "GC=F", "INR=X", "^TNX"]
    macro_by_sym = {r["symbol"]: r for r in macro_rows}
    pulse_html_parts: List[str] = []
    for sym in pulse_syms:
        m = macro_by_sym.get(sym)
        if not m:
            continue
        tcls = _tone_class(m.get("ret_1d_pct"))
        pulse_html_parts.append(
            f'<div class="pulse-pill">'
            f'  <span class="pulse-name">{_esc(m["name"])}</span>'
            f'  <span class="pulse-val">{_fmt_num(m["close"])}</span>'
            f'  <span class="pulse-chg {tcls}">{_fmt_pct(m.get("ret_1d_pct"))}</span>'
            f'</div>'
        )
    pulse_html = "\n".join(pulse_html_parts)

    # Index Forecast cards (champion primary + challenger inline comparison)
    forecasts_by_sym: Dict[str, List[Dict[str, Any]]] = {}
    for f in index_forecasts:
        forecasts_by_sym.setdefault(f["symbol"], []).append(f)

    index_cards_html: List[str] = []
    for sym in ("^NSEI", "^BSESN"):
        group = forecasts_by_sym.get(sym, [])
        if not group:
            continue
        champ = next((x for x in group if x.get("role") == "champion"), group[0])
        challs = [x for x in group if x is not champ]
        drivers = champ.get("top_drivers", [])
        drv_tags = "".join(
            f'<span class="sig-tag {_tone_class(d.get("contribution"))}">'
            f'{_esc(d["feature"])} ({d["contribution"]:+.3f})</span>'
            for d in drivers[:5]
        )
        chall_rows = "".join(
            f'<div class="chall-line">'
            f'  <span>Challenger: <code>{_esc(c["model_version"])}</code></span>'
            f'  <span>{_dir_badge(c["pred_direction"])} · Prob Up {c["prob_up"]*100:.1f}% · '
            f'  <strong class="{_tone_class(c["pred_return_pct"])}">{_fmt_pct(c["pred_return_pct"])}</strong></span>'
            f'</div>'
            for c in challs
        )
        last_close = champ.get("last_close")
        est_level = last_close * (1.0 + float(champ["pred_return_pct"]) / 100.0) if last_close else None
        index_cards_html.append(
            f'<article class="card forecast-card">'
            f'  <div class="card-head">'
            f'    <div>'
            f'      <div class="eyebrow">{_esc(sym)} · As of {_esc(champ["as_of_date"])} → For {_esc(champ["forecast_for_date"])}</div>'
            f'      <h2>{_esc(champ.get("name", sym))}</h2>'
            f'    </div>'
            f'    {_dir_badge(champ["pred_direction"])}'
            f'  </div>'
            f'  <div class="fc-main">'
            f'    <div class="fc-metric">'
            f'      <div class="muted small">Expected Move</div>'
            f'      <div class="big-num {_tone_class(champ["pred_return_pct"])}">{_fmt_pct(champ["pred_return_pct"])}</div>'
            f'      <div class="muted tiny">Close {_fmt_num(last_close)} → Est {_fmt_num(est_level)}</div>'
            f'    </div>'
            f'    <div class="fc-stats">'
            f'      <div><span class="muted">Prob Up</span><strong>{champ["prob_up"]*100:.1f}%</strong></div>'
            f'      <div><span class="muted">Confidence</span><strong>{champ["confidence"]:.1f}</strong></div>'
            f'      <div><span class="muted">Champion</span><code>{_esc(champ["model_version"])}</code></div>'
            f'    </div>'
            f'  </div>'
            f'  {_render_range_bar(float(champ["pred_low_pct"]), float(champ["pred_high_pct"]), float(champ["pred_return_pct"]))}'
            f'  <div class="driver-row"><span class="muted tiny">Top drivers:</span> {drv_tags}</div>'
            f'  {chall_rows}'
            f'</article>'
        )

    # Parallel-run KPI summary tiles
    idx_hist = scorecard.get("index_live_history", [])
    eval_picks = scorecard.get("all_evaluated_picks", [])
    open_picks = scorecard.get("open_stock_picks", [])

    n_idx_eval = len(idx_hist)
    n_idx_days = len({r["forecast_for_date"] for r in idx_hist})
    avg_idx_mae = (sum(float(r["abs_error_pct"]) for r in idx_hist) / n_idx_eval) if n_idx_eval else None
    range_hit_rate = (sum(int(r["in_range"]) for r in idx_hist) / n_idx_eval * 100.0) if n_idx_eval else None

    if eval_picks:
        avg_stk_ret = sum(float(r["realized_return_pct"]) for r in eval_picks) / len(eval_picks)
        alphas = [float(r["alpha_pct"]) for r in eval_picks if r.get("alpha_pct") is not None]
        avg_stk_alpha = (sum(alphas) / len(alphas)) if alphas else None
        pos_rate = sum(1 for r in eval_picks if float(r["realized_return_pct"]) > 0) / len(eval_picks) * 100.0
        tgt_hits = sum(int(r.get("target_hit") or 0) for r in eval_picks)
        stp_hits = sum(int(r.get("stop_hit") or 0) for r in eval_picks)
        max_days = max(int(r.get("days_elapsed") or 0) for r in eval_picks)
    else:
        avg_stk_ret = avg_stk_alpha = pos_rate = None
        tgt_hits = stp_hits = max_days = 0

    pr_tiles_html = f"""
    <div class="kpi-grid">
      <div class="kpi-tile">
        <div class="kpi-label">Index Sessions Evaluated</div>
        <div class="kpi-val">{n_idx_days} <span class="kpi-sub">({n_idx_eval} rows)</span></div>
        <div class="kpi-foot">MAE: {_fmt_num(avg_idx_mae, 3) + '%' if avg_idx_mae is not None else '—'} · 80% Band: {_fmt_pct(range_hit_rate, 1, signed=False) if range_hit_rate is not None else '—'}</div>
      </div>
      <div class="kpi-tile">
        <div class="kpi-label">Evaluated Stock Picks</div>
        <div class="kpi-val">{len(eval_picks)} <span class="kpi-sub">({max_days}d elapsed)</span></div>
        <div class="kpi-foot">Total logged: {scorecard['total_stock_logged']} picks · {scorecard['total_index_logged']} index rows</div>
      </div>
      <div class="kpi-tile">
        <div class="kpi-label">Cumulative Avg Return</div>
        <div class="kpi-val {_tone_class(avg_stk_ret)}">{_fmt_pct(avg_stk_ret)}</div>
        <div class="kpi-foot">Alpha vs Nifty: <strong class="{_tone_class(avg_stk_alpha)}">{_fmt_pct(avg_stk_alpha)}</strong></div>
      </div>
      <div class="kpi-tile">
        <div class="kpi-label">Positive / Barriers</div>
        <div class="kpi-val">{_fmt_pct(pos_rate, 1, signed=False) if pos_rate is not None else '—'}</div>
        <div class="kpi-foot"><span class="pos">Target Hits: {tgt_hits}</span> · <span class="neg">Stop Hits: {stp_hits}</span></div>
      </div>
    </div>
    """

    # Live Index Champion vs Challenger Summary + History Table
    idx_sum_rows = "".join(
        f'<tr>'
        f'  <td><strong>{_esc(TARGET_INDICES.get(r["symbol"], r["symbol"]))}</strong></td>'
        f'  <td><code>{_esc(r["model_version"])}</code></td>'
        f'  <td><span class="badge badge-neu">{_esc(r["role"])}</span></td>'
        f'  <td class="num">{r["n_obs"]}</td>'
        f'  <td class="num">{r["dir_accuracy_pct"]:.1f}%</td>'
        f'  <td class="num">{r["mae_pct"]:.3f}%</td>'
        f'  <td class="num">{r["rmse_pct"]:.3f}%</td>'
        f'  <td class="num">{r["range_hit_pct"]:.1f}%</td>'
        f'</tr>'
        for r in scorecard.get("index_live_summary", [])
    )
    if not idx_sum_rows:
        idx_sum_rows = '<tr><td colspan="8" class="empty-cell">No reconciled T+1 index forecasts yet.</td></tr>'

    yes_badge = '<span class="badge badge-pos">YES</span>'
    no_badge = '<span class="badge badge-neg">NO</span>'
    hit_badge = '<span class="badge badge-pos">HIT</span>'
    miss_badge = '<span class="badge badge-neu">MISS</span>'
    idx_hist_rows = "".join(
        f'<tr>'
        f'  <td>{_esc(r["forecast_for_date"])}</td>'
        f'  <td><strong>{_esc(TARGET_INDICES.get(r["symbol"], r["symbol"]))}</strong></td>'
        f'  <td><code>{_esc(r["model_version"])}</code></td>'
        f'  <td>{_dir_badge(r["pred_direction"])}</td>'
        f'  <td class="num">{float(r["prob_up"])*100:.1f}%</td>'
        f'  <td class="num {_tone_class(r["pred_return_pct"])}">{_fmt_pct(r["pred_return_pct"], 3)}</td>'
        f'  <td class="num {_tone_class(r["actual_return_pct"])}">{_fmt_pct(r["actual_return_pct"], 3)}</td>'
        f'  <td class="num">{float(r["abs_error_pct"]):.3f}%</td>'
        f'  <td class="center">{yes_badge if r["in_range"] else no_badge}</td>'
        f'  <td class="center">{hit_badge if r["direction_hit"] else miss_badge}</td>'
        f'</tr>'
        for r in idx_hist
    )
    if not idx_hist_rows:
        idx_hist_rows = '<tr><td colspan="10" class="empty-cell">History populates automatically after each market close.</td></tr>'

    # Live Stock Horizon Summary
    stk_sum_rows = "".join(
        f'<tr>'
        f'  <td><strong>{_esc(r["horizon"])}</strong></td>'
        f'  <td><span class="badge badge-info">{_esc(r["status"])}</span></td>'
        f'  <td class="num">{r["n_picks"]}</td>'
        f'  <td class="num {_tone_class(r["avg_ret_pct"])}">{_fmt_pct(r["avg_ret_pct"])}</td>'
        f'  <td class="num {_tone_class(r["avg_alpha_pct"])}">{_fmt_pct(r["avg_alpha_pct"])}</td>'
        f'  <td class="num">{r["win_rate_pct"]:.1f}%</td>'
        f'  <td class="num pos">{r["target_hit_pct"]:.1f}%</td>'
        f'  <td class="num neg">{r["stop_hit_pct"]:.1f}%</td>'
        f'</tr>'
        for r in scorecard.get("stock_live_summary", [])
    )
    if not stk_sum_rows:
        stk_sum_rows = '<tr><td colspan="8" class="empty-cell">No evaluated stock picks yet.</td></tr>'

    # Tracked Stock Picks with Stop <-> Entry <-> Target bars
    # Combine evaluated picks first + any pending picks not yet evaluated
    seen_keys = {(p["as_of_date"], p["horizon"], p["symbol"]) for p in eval_picks}
    tracked_picks = list(eval_picks)
    for p in open_picks:
        if (p["as_of_date"], p["horizon"], p["symbol"]) not in seen_keys:
            tracked_picks.append(p)

    tracked_rows_html: List[str] = []
    for p in tracked_picks:
        bar = _render_stop_target_bar(
            float(p["target_upside_pct"]),
            float(p["max_downside_pct"]),
            p.get("realized_return_pct"),
            p.get("max_favorable_pct"),
            p.get("max_adverse_pct"),
        )
        tracked_rows_html.append(
            f'<tr data-horizon="{_esc(p["horizon"])}">'
            f'  <td>{_esc(p["as_of_date"])}</td>'
            f'  <td><span class="badge badge-neu">{_esc(p["horizon"])}</span></td>'
            f'  <td><strong>{_esc(p["symbol"])}</strong><div class="tiny muted">{_esc(p.get("sector") or "")}</div></td>'
            f'  <td class="num">{_fmt_num(p["entry_price"])}</td>'
            f'  <td class="num">{_fmt_num(p.get("latest_price"))}</td>'
            f'  <td class="num">{int(p.get("days_elapsed") or 0)}/{int(p.get("horizon_days") or 0)}d</td>'
            f'  <td class="num {_tone_class(p.get("realized_return_pct"))}"><strong>{_fmt_pct(p.get("realized_return_pct"))}</strong></td>'
            f'  <td class="num {_tone_class(p.get("alpha_pct"))}">{_fmt_pct(p.get("alpha_pct"))}</td>'
            f'  <td class="bar-cell">{bar}</td>'
            f'  <td class="center">{_outcome_badge(p.get("outcome"))}</td>'
            f'</tr>'
        )
    tracked_tbody = "\n".join(tracked_rows_html) if tracked_rows_html else '<tr><td colspan="10" class="empty-cell">No tracked picks yet.</td></tr>'

    # New Stock Suggestions tabs (1W / 1M / 3M)
    sug_as_of = stock_suggestions[0]["as_of_date"] if stock_suggestions else "—"
    sug_panels: List[str] = []
    for idx_h, (hkey, htitle) in enumerate([
        ("1W", "1-Week (5 Trading Days)"),
        ("1M", "1-Month (21 Trading Days)"),
        ("3M", "3-Month (63 Trading Days)"),
    ]):
        hpicks = [s for s in stock_suggestions if s["horizon"] == hkey]
        rows_html: List[str] = []
        for s in hpicks:
            sigs = "".join(f'<span class="sig-tag">{_esc(sig)}</span>' for sig in s.get("signals", []))
            rows_html.append(
                f'<tr>'
                f'  <td class="num">{int(s["rank"])}</td>'
                f'  <td><strong>{_esc(s["symbol"])}</strong><div class="tiny muted">{_esc(s.get("company_name") or "")} · {_esc(s.get("sector") or "")}</div></td>'
                f'  <td class="num" data-sort="{s["entry_price"]}">₹{_fmt_num(s["entry_price"])}</td>'
                f'  <td class="num pos" data-sort="{s["pred_return_pct"]}"><strong>{_fmt_pct(s["pred_return_pct"])}</strong></td>'
                f'  <td class="num pos" data-sort="{s["target_upside_pct"]}">+{float(s["target_upside_pct"]):.2f}%<div class="tiny muted">₹{_fmt_num(s["target_price"])}</div></td>'
                f'  <td class="num neg" data-sort="{s["max_downside_pct"]}">-{float(s["max_downside_pct"]):.2f}%<div class="tiny muted">₹{_fmt_num(s["stop_price"])}</div></td>'
                f'  <td class="num" data-sort="{s["risk_reward"]}"><strong>{float(s["risk_reward"]):.2f}x</strong></td>'
                f'  <td><code>{_esc(s.get("threshold_mode"))}</code></td>'
                f'  <td>{sigs}</td>'
                f'</tr>'
            )
        active_cls = "active" if idx_h == 0 else ""
        tbody = "\n".join(rows_html) if rows_html else '<tr><td colspan="9" class="empty-cell">No suggestions for this horizon.</td></tr>'
        sug_panels.append(
            f'<div class="tab-panel {active_cls}" id="sug-{hkey}">'
            f'  <div class="table-wrap">'
            f'    <table class="data-table sortable">'
            f'      <thead><tr>'
            f'        <th>#</th><th>Ticker</th><th class="num">Entry</th><th class="num">Pred Alpha</th>'
            f'        <th class="num">Target Upside</th><th class="num">Max Downside</th><th class="num">R:R</th>'
            f'        <th>Mode</th><th>Key Signals</th>'
            f'      </tr></thead>'
            f'      <tbody>{tbody}</tbody>'
            f'    </table>'
            f'  </div>'
            f'</div>'
        )

    # Global Markets & Commodities table
    macro_tbody = "\n".join(
        f'<tr data-group="{_esc(r["group"])}">'
        f'  <td><span class="badge badge-neu">{_esc(r["group"])}</span></td>'
        f'  <td><strong>{_esc(r["name"])}</strong></td>'
        f'  <td><code>{_esc(r["symbol"])}</code></td>'
        f'  <td>{_esc(r["date"])}</td>'
        f'  <td class="num">{_fmt_num(r["close"])}</td>'
        f'  <td class="num {_tone_class(r.get("ret_1d_pct"))}"><strong>{_fmt_pct(r.get("ret_1d_pct"))}</strong></td>'
        f'  <td class="num {_tone_class(r.get("ret_5d_pct"))}">{_fmt_pct(r.get("ret_5d_pct"))}</td>'
        f'</tr>'
        for r in macro_rows
    )

    # Walk-Forward Baselines
    bt_idx_rows = ""
    for sym, info in bt_summary.get("indices", {}).items():
        for mkey in ("base_ensemble_v1", "challenger_linear_v1"):
            m = info.get(mkey, {})
            if m.get("n_obs", 0) == 0:
                continue
            bt_idx_rows += (
                f'<tr><td>{_esc(info["name"])}</td><td><code>{mkey}</code></td>'
                f'<td class="num">{m["n_obs"]}</td><td class="num">{m["directional_accuracy_pct"]:.1f}%</td>'
                f'<td class="num muted">{m["baseline_always_up_pct"]:.1f}%</td>'
                f'<td class="num">{m["mae_pct"]:.3f}%</td><td class="num">{m["rmse_pct"]:.3f}%</td>'
                f'<td class="num">{m["range_hit_rate_pct"]:.1f}%</td></tr>'
            )

    bt_stk_rows = ""
    for hkey in ("1W", "1M", "3M"):
        info = bt_summary.get("stocks", {}).get(hkey)
        if not info:
            continue
        for mkey in ("stock_ensemble_v1", "stock_linear_v1"):
            m = info.get(mkey, {})
            if m.get("n_obs", 0) == 0:
                continue
            bt_stk_rows += (
                f'<tr><td><strong>{hkey}</strong> ({info["horizon_days"]}d)</td><td><code>{mkey}</code></td>'
                f'<td class="num">{m["n_eval_dates"]}</td><td class="num">{m["rank_ic"]:+.4f}</td>'
                f'<td class="num {_tone_class(m["top_n_avg_ret_pct"])}">{m["top_n_avg_ret_pct"]:+.2f}%</td>'
                f'<td class="num {_tone_class(m["top_n_avg_alpha_pct"])}"><strong>{m["top_n_avg_alpha_pct"]:+.2f}%</strong></td>'
                f'<td class="num">{m["top_n_win_rate_pct"]:.1f}%</td></tr>'
            )

    # Calibration Heatmap cards
    cal_cards: List[str] = []
    for hkey in ("1W", "1M", "3M"):
        rows = calibration.get(hkey, [])
        if not rows:
            continue
        tr_html = "".join(
            f'<tr>'
            f'  <td class="num pos">+{r["upside_pct"]:.1f}%</td>'
            f'  <td class="num neg">-{r["downside_pct"]:.1f}%</td>'
            f'  <td class="num">{r["rr_ratio"]:.2f}x</td>'
            f'  <td class="num">{r["target_hit_pct"]:.1f}%</td>'
            f'  <td class="num">{r["stop_hit_pct"]:.1f}%</td>'
            f'  <td class="num">{r["win_rate_pct"]:.1f}%</td>'
            f'  <td class="num {_tone_class(r["avg_sim_ret_pct"])}">{r["avg_sim_ret_pct"]:+.2f}%</td>'
            f'  <td class="num" style="{_pf_heat_style(float(r["profit_factor"]))}">{r["profit_factor"]:.2f}</td>'
            f'</tr>'
            for r in rows
        )
        cal_cards.append(
            f'<div class="cal-box">'
            f'  <h3>{hkey} Horizon</h3>'
            f'  <div class="table-wrap"><table class="data-table compact">'
            f'    <thead><tr><th class="num">Up</th><th class="num">Down</th><th class="num">R:R</th><th class="num">Tgt%</th><th class="num">Stop%</th><th class="num">Win%</th><th class="num">Avg</th><th class="num">PF</th></tr></thead>'
            f'    <tbody>{tr_html}</tbody>'
            f'  </table></div>'
            f'</div>'
        )
    cal_html = "".join(cal_cards) if cal_cards else '<div class="muted">Run <code>cli.py train</code> to populate calibration grids.</div>'

    # Governance decisions
    dec_rows = "".join(
        f'<li><code>{_esc(d["decision_date"])}</code> {_outcome_badge(d["action"])} '
        f'<strong>{_esc(d["item_type"])}:{_esc(d["item_key"])}</strong> — {_esc(d["rationale"])}</li>'
        for d in scorecard.get("recent_decisions", [])
    )
    dec_html = f'<ul class="decision-list">{dec_rows}</ul>' if dec_rows else '<p class="muted">No governance decisions recorded yet.</p>'

    bhav = health.get("bhavcopy", {})
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M IST")

    html_doc = f"""<!doctype html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="India Forecast">
<meta name="theme-color" content="#2563eb">
<title>India Pre-Market Report — {_esc(report_date)}</title>
<style>
  :root {{
    --bg: #f6f8fb;
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --pos: #10b981;
    --pos-ink: #047857;
    --pos-bg: #ecfdf5;
    --neg: #ef4444;
    --neg-ink: #b91c1c;
    --neg-bg: #fef2f2;
    --warn-ink: #92400e;
    --info-ink: #1d4ed8;
    --info-bg: #eff6ff;
    --accent: #2563eb;
    --shadow: 0 1px 3px rgba(15,23,42,0.06), 0 1px 2px rgba(15,23,42,0.04);
  }}
  [data-theme="dark"] {{
    --bg: #0b1120;
    --surface: #111827;
    --surface-2: #1e293b;
    --border: #273449;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --pos: #34d399;
    --pos-ink: #6ee7b7;
    --pos-bg: rgba(16,185,129,0.16);
    --neg: #f87171;
    --neg-ink: #fca5a5;
    --neg-bg: rgba(239,68,68,0.16);
    --warn-ink: #fcd34d;
    --info-ink: #93c5fd;
    --info-bg: rgba(59,130,246,0.18);
    --accent: #60a5fa;
    --shadow: 0 2px 8px rgba(0,0,0,0.35);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45; font-size: 14px;
  }}
  .container {{ max-width: 1320px; margin: 0 auto; padding: 20px 22px 48px; }}
  header.topbar {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
    padding: 16px 20px; background: var(--surface); border: 1px solid var(--border);
    border-radius: 14px; box-shadow: var(--shadow); margin-bottom: 16px;
  }}
  h1 {{ margin: 0; font-size: 20px; letter-spacing: -0.02em; }}
  h2 {{ margin: 2px 0 0; font-size: 18px; letter-spacing: -0.01em; }}
  h3 {{ margin: 0 0 10px; font-size: 14px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .meta-line {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px; font-size: 12px; color: var(--muted); align-items: center; }}
  code {{
    background: var(--surface-2); padding: 1px 6px; border-radius: 5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px;
  }}
  .theme-btn {{
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 999px; padding: 7px 14px; font-size: 12.5px; font-weight: 600; cursor: pointer;
  }}
  .theme-btn:hover {{ border-color: var(--accent); }}
  .pulse-strip {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 10px; margin-bottom: 18px;
  }}
  .pulse-pill {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px; box-shadow: var(--shadow); display: flex; flex-direction: column; gap: 2px;
  }}
  .pulse-name {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .pulse-val {{ font-size: 15px; font-weight: 700; font-variant-numeric: tabular-nums; }}
  .pulse-chg {{ font-size: 12px; font-weight: 600; font-variant-numeric: tabular-nums; }}
  .pos {{ color: var(--pos-ink); }}
  .neg {{ color: var(--neg-ink); }}
  .neutral {{ color: var(--muted); }}
  .muted {{ color: var(--muted); }}
  .small {{ font-size: 12px; }}
  .tiny {{ font-size: 11px; }}
  .eyebrow {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
  .section {{ margin-top: 24px; }}
  .section-head {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 10px; margin-bottom: 12px;
  }}
  .section-title {{ font-size: 16px; font-weight: 700; letter-spacing: -0.01em; margin: 0; }}
  .card {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 14px; padding: 18px; box-shadow: var(--shadow);
  }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 16px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; margin-bottom: 12px; }}
  .fc-main {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; margin-bottom: 12px; flex-wrap: wrap; }}
  .big-num {{ font-size: 28px; font-weight: 800; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; line-height: 1.1; }}
  .fc-stats {{ display: grid; grid-template-columns: repeat(3, auto); gap: 14px; }}
  .fc-stats div {{ display: flex; flex-direction: column; gap: 2px; font-size: 12px; }}
  .range-bar-wrap {{ margin: 10px 0 12px; }}
  .range-track {{ position: relative; height: 10px; background: var(--surface-2); border-radius: 999px; overflow: visible; }}
  .range-fill {{ position: absolute; top: 0; bottom: 0; background: rgba(37,99,235,0.28); border-radius: 999px; }}
  .range-zero {{ position: absolute; top: -3px; bottom: -3px; width: 2px; background: var(--muted); opacity: 0.6; }}
  .range-marker {{ position: absolute; top: -3px; width: 14px; height: 14px; margin-left: -7px; background: var(--accent); border: 2px solid var(--surface); border-radius: 50%; }}
  .range-labels {{ display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-top: 5px; font-variant-numeric: tabular-nums; }}
  .driver-row {{ display: flex; flex-wrap: wrap; gap: 5px; align-items: center; margin-top: 8px; }}
  .sig-tag {{
    display: inline-block; font-size: 11px; padding: 2px 7px; border-radius: 6px;
    background: var(--surface-2); border: 1px solid var(--border); margin: 1px 2px 1px 0;
  }}
  .sig-tag.pos {{ background: var(--pos-bg); color: var(--pos-ink); border-color: transparent; }}
  .sig-tag.neg {{ background: var(--neg-bg); color: var(--neg-ink); border-color: transparent; }}
  .chall-line {{
    margin-top: 10px; padding-top: 10px; border-top: 1px dashed var(--border);
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; font-size: 12px;
  }}
  .badge {{
    display: inline-block; font-size: 10.5px; font-weight: 700; padding: 3px 8px;
    border-radius: 999px; letter-spacing: 0.03em; white-space: nowrap;
  }}
  .badge-pos {{ background: var(--pos-bg); color: var(--pos-ink); }}
  .badge-neg {{ background: var(--neg-bg); color: var(--neg-ink); }}
  .badge-neu {{ background: var(--surface-2); color: var(--muted); }}
  .badge-info {{ background: var(--info-bg); color: var(--info-ink); }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 16px; }}
  .kpi-tile {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px; box-shadow: var(--shadow);
  }}
  .kpi-label {{ font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 24px; font-weight: 800; margin: 4px 0; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ font-size: 13px; font-weight: 500; color: var(--muted); }}
  .kpi-foot {{ font-size: 12px; color: var(--muted); }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .tab-btn {{
    background: var(--surface); border: 1px solid var(--border); color: var(--text);
    padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; cursor: pointer;
  }}
  .tab-btn.active {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}
  .table-wrap {{ overflow-x: auto; }}
  table.data-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  table.data-table.compact {{ font-size: 12px; }}
  table.data-table th {{
    text-align: left; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em;
    color: var(--muted); padding: 9px 10px; border-bottom: 1px solid var(--border);
    white-space: nowrap; user-select: none;
  }}
  table.data-table.sortable th {{ cursor: pointer; }}
  table.data-table.sortable th:hover {{ color: var(--accent); }}
  table.data-table td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: middle; }}
  table.data-table tbody tr:last-child td {{ border-bottom: none; }}
  table.data-table tbody tr:hover {{ background: var(--surface-2); }}
  th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  th.center, td.center {{ text-align: center; }}
  .empty-cell {{ text-align: center; color: var(--muted); padding: 18px !important; }}
  .bar-cell {{ min-width: 155px; }}
  .st-wrap {{ width: 100%; min-width: 140px; }}
  .st-track {{ position: relative; height: 8px; background: var(--surface-2); border-radius: 999px; margin-bottom: 3px; }}
  .st-mfe {{ position: absolute; top: 1px; bottom: 1px; background: rgba(37,99,235,0.28); border-radius: 999px; }}
  .st-tick {{ position: absolute; top: -2px; bottom: -2px; width: 2px; }}
  .st-tick.stop {{ background: var(--neg); }}
  .st-tick.entry {{ background: var(--muted); opacity: 0.7; }}
  .st-tick.target {{ background: var(--pos); }}
  .st-dot {{ position: absolute; top: -2px; width: 12px; height: 12px; margin-left: -6px; border-radius: 50%; border: 2px solid var(--surface); }}
  .st-dot.pos {{ background: var(--pos); }}
  .st-dot.neg {{ background: var(--neg); }}
  .st-labels {{ display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); font-variant-numeric: tabular-nums; }}
  .cal-box {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px; box-shadow: var(--shadow); }}
  .decision-list {{ margin: 0; padding-left: 18px; display: flex; flex-direction: column; gap: 6px; font-size: 12.5px; }}
  pre.cmd-box {{
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px; overflow-x: auto; font-size: 12px; margin: 10px 0 0;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  footer {{ margin-top: 28px; font-size: 11.5px; color: var(--muted); text-align: center; }}
  .sub-gap {{ margin-top: 14px; }}
  @media (max-width: 640px) {{
    .container {{ padding: 12px 12px 36px; }}
    header.topbar {{ padding: 12px 14px; }}
    h1 {{ font-size: 17px; }}
    .grid-2, .grid-3 {{ grid-template-columns: 1fr; }}
    .pulse-strip {{ grid-template-columns: repeat(2, 1fr); gap: 8px; }}
    .kpi-grid {{ grid-template-columns: repeat(2, 1fr); gap: 8px; }}
    .kpi-val {{ font-size: 20px; }}
    .big-num {{ font-size: 24px; }}
    .fc-stats {{ grid-template-columns: repeat(3, 1fr); width: 100%; gap: 8px; }}
    .card {{ padding: 14px; }}
    table.data-table {{ font-size: 12px; }}
    table.data-table th, table.data-table td {{ padding: 7px 8px; }}
  }}
</style>
</head>
<body>
<div class="container">
  <header class="topbar">
    <div>
      <h1>India Pre-Market Intelligence Dashboard</h1>
      <div class="meta-line">
        <span>Forecast For: <strong>{_esc(report_date)}</strong></span>
        <span>·</span>
        <span>Generated: {_esc(generated_at)}</span>
        <span>·</span>
        <span>Index Champ: <code>{_esc(cfg.get("index_champion", "base_ensemble_v1"))}</code></span>
        <span>·</span>
        <span>Stock Champ: <code>{_esc(cfg.get("stock_champion", "stock_ensemble_v1"))}</code></span>
        <span>·</span>
        <span>Universe: Nifty 100 ({_esc(health.get("universe_count", "?"))} tickers)</span>
      </div>
    </div>
    <button class="theme-btn" id="themeToggle" type="button">🌙 Dark Mode</button>
  </header>

  <section class="pulse-strip">
    {pulse_html}
  </section>

  <section class="section">
    <div class="section-head">
      <h2 class="section-title">Nifty 50 &amp; Sensex Pre-Market Forecast</h2>
      <span class="muted small">Strictly point-in-time cues as of latest close</span>
    </div>
    <div class="grid-2">
      {"".join(index_cards_html) if index_cards_html else '<div class="card muted">No index forecasts logged yet.</div>'}
    </div>
  </section>

  <section class="section">
    <div class="section-head">
      <h2 class="section-title">Parallel-Run Performance (Cumulative Live Actuals)</h2>
      <span class="muted small">DB latest close: <code>{_esc(health.get("db_max_date", "—"))}</code></span>
    </div>
    {pr_tiles_html}
    <div class="grid-2">
      <div class="card">
        <h3>Index Model Live Scorecard</h3>
        <div class="table-wrap">
          <table class="data-table compact">
            <thead><tr><th>Index</th><th>Model</th><th>Role</th><th class="num">Days</th><th class="num">Dir%</th><th class="num">MAE</th><th class="num">RMSE</th><th class="num">Band%</th></tr></thead>
            <tbody>{idx_sum_rows}</tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h3>Stock Horizon Live Summary</h3>
        <div class="table-wrap">
          <table class="data-table compact">
            <thead><tr><th>Horizon</th><th>Status</th><th class="num">Picks</th><th class="num">Avg Ret</th><th class="num">Alpha</th><th class="num">Win%</th><th class="num">Tgt Hit</th><th class="num">Stop Hit</th></tr></thead>
            <tbody>{stk_sum_rows}</tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card sub-gap">
      <h3>Daily Index Forecast vs. Actuals History</h3>
      <div class="table-wrap">
        <table class="data-table compact">
          <thead><tr><th>For Date</th><th>Index</th><th>Model</th><th>Pred Dir</th><th class="num">Prob Up</th><th class="num">Pred</th><th class="num">Actual</th><th class="num">Abs Err</th><th class="center">80% Band</th><th class="center">Sign Hit</th></tr></thead>
          <tbody>{idx_hist_rows}</tbody>
        </table>
      </div>
    </div>

    <div class="card sub-gap">
      <div class="section-head" style="margin-bottom:8px;">
        <h3 style="margin:0;">Tracked Stock Picks (Stop ↔ Entry ↔ Target)</h3>
        <div class="tabs" id="trackedFilter">
          <button class="tab-btn active" data-filter="ALL">All</button>
          <button class="tab-btn" data-filter="1W">1W</button>
          <button class="tab-btn" data-filter="1M">1M</button>
          <button class="tab-btn" data-filter="3M">3M</button>
        </div>
      </div>
      <div class="table-wrap">
        <table class="data-table compact" id="trackedTable">
          <thead><tr>
            <th>Entry Date</th><th>Horizon</th><th>Ticker</th><th class="num">Entry (₹)</th>
            <th class="num">Latest (₹)</th><th class="num">Days</th><th class="num">Return</th>
            <th class="num">Alpha</th><th>Stop ↔ Entry ↔ Target (blue=MAE..MFE)</th><th class="center">Outcome</th>
          </tr></thead>
          <tbody>{tracked_tbody}</tbody>
        </table>
      </div>
    </div>
  </section>

  <section class="section">
    <div class="section-head">
      <h2 class="section-title">Latest Stock Suggestions (As of {_esc(sug_as_of)})</h2>
      <div class="tabs" id="sugTabs">
        <button class="tab-btn active" data-target="sug-1W">1-Week (5d)</button>
        <button class="tab-btn" data-target="sug-1M">1-Month (21d)</button>
        <button class="tab-btn" data-target="sug-3M">3-Month (63d)</button>
      </div>
    </div>
    <div class="card">
      {"".join(sug_panels)}
      <div class="muted tiny" style="margin-top:8px;">Tip: Click any column header to sort picks by Entry, Pred Alpha, Target, Downside, or R:R.</div>
    </div>
  </section>

  <section class="section">
    <div class="section-head">
      <h2 class="section-title">Global Exchanges, Commodities &amp; Macro</h2>
      <div class="tabs" id="macroFilter">
        <button class="tab-btn active" data-group="ALL">All</button>
        <button class="tab-btn" data-group="India">India</button>
        <button class="tab-btn" data-group="Global">Global</button>
        <button class="tab-btn" data-group="Commodities &amp; Macro">Commodities &amp; Macro</button>
      </div>
    </div>
    <div class="card">
      <div class="table-wrap">
        <table class="data-table compact" id="macroTable">
          <thead><tr><th>Category</th><th>Instrument</th><th>Ticker</th><th>Last Date</th><th class="num">Close</th><th class="num">1D Chg</th><th class="num">5D Chg</th></tr></thead>
          <tbody>{macro_tbody}</tbody>
        </table>
      </div>
    </div>
  </section>

  <section class="section">
    <div class="section-head">
      <h2 class="section-title">Walk-Forward Baseline &amp; Threshold Calibration Heatmap</h2>
      <span class="muted small">Out-of-sample reference (conservative stop-first tie-break)</span>
    </div>
    <div class="grid-2" style="margin-bottom:14px;">
      <div class="card">
        <h3>Index Walk-Forward Baseline (250 Days)</h3>
        <div class="table-wrap"><table class="data-table compact">
          <thead><tr><th>Index</th><th>Model</th><th class="num">Days</th><th class="num">Dir%</th><th class="num">Always-Up</th><th class="num">MAE</th><th class="num">RMSE</th><th class="num">Band%</th></tr></thead>
          <tbody>{bt_idx_rows}</tbody>
        </table></div>
      </div>
      <div class="card">
        <h3>Nifty 100 Purged Stock Baseline (240 Dates)</h3>
        <div class="table-wrap"><table class="data-table compact">
          <thead><tr><th>Horizon</th><th>Model</th><th class="num">Dates</th><th class="num">Rank IC</th><th class="num">Avg Ret</th><th class="num">Alpha</th><th class="num">Win%</th></tr></thead>
          <tbody>{bt_stk_rows}</tbody>
        </table></div>
      </div>
    </div>
    <div class="grid-3">
      {cal_html}
    </div>
  </section>

  <section class="section">
    <div class="grid-2">
      <div class="card">
        <h3>Data Source Health</h3>
        <ul class="decision-list">
          <li><strong>DB Snapshot:</strong> Latest <code>{_esc(health.get("db_max_date", "—"))}</code> · {_esc(health.get("db_distinct_symbols", "—"))} symbols · {_esc(health.get("db_total_rows", "—"))} total rows</li>
          <li><strong>Macro / Commodities:</strong> {_esc(health.get("macro_ok_yfinance", "—"))}/{_esc(health.get("macro_requested", "—"))} Yahoo Finance (Stooq recovered: {len(health.get("macro_recovered_stooq", []))})</li>
          <li><strong>Equities &amp; Bhavcopy:</strong> {_esc(health.get("equity_ok_yfinance", "—"))}/{_esc(health.get("equity_requested", "—"))} Nifty 100 · Delivery rows updated: {_esc(bhav.get("rows_updated", 0))}</li>
          <li><strong>Failures:</strong> <code>{_esc(", ".join(health.get("failed_symbols", [])) or "None")}</code></li>
        </ul>
      </div>
      <div class="card">
        <h3>Governance Log &amp; Adopt / Ditch Commands</h3>
        {dec_html}
        <pre class="cmd-box"># Lock in upside/downside thresholds:
.venv/bin/python cli.py decide --type threshold --key 1M --action ADOPT --params '{{"upside_pct": 8.0, "downside_pct": 4.0}}' --rationale "Parallel-run tuning"

# Promote or ditch a challenger model:
.venv/bin/python cli.py decide --type index_model --key challenger_linear_v1 --action ADOPT --rationale "Higher live dir accuracy"</pre>
      </div>
    </div>
  </section>

  <footer>
    Research and parallel-run evaluation dashboard only — not SEBI-registered investment advice. Self-contained offline HTML generated by <code>src/html_report.py</code>.
  </footer>
</div>

<script>
(function() {{
  // Theme toggle
  const root = document.documentElement;
  const btn = document.getElementById('themeToggle');
  const saved = localStorage.getItem('imf_theme');
  if (saved === 'dark' || saved === 'light') {{
    root.setAttribute('data-theme', saved);
  }}
  function syncBtn() {{
    const isDark = root.getAttribute('data-theme') === 'dark';
    btn.textContent = isDark ? '☀️ Light Mode' : '🌙 Dark Mode';
  }}
  syncBtn();
  btn.addEventListener('click', () => {{
    const next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    localStorage.setItem('imf_theme', next);
    syncBtn();
  }});

  // Suggestion tabs
  document.querySelectorAll('#sugTabs .tab-btn').forEach(b => {{
    b.addEventListener('click', () => {{
      document.querySelectorAll('#sugTabs .tab-btn').forEach(x => x.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      b.classList.add('active');
      const target = document.getElementById(b.dataset.target);
      if (target) target.classList.add('active');
    }});
  }});

  // Tracked picks horizon filter
  document.querySelectorAll('#trackedFilter .tab-btn').forEach(b => {{
    b.addEventListener('click', () => {{
      document.querySelectorAll('#trackedFilter .tab-btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      const f = b.dataset.filter;
      document.querySelectorAll('#trackedTable tbody tr').forEach(tr => {{
        tr.style.display = (f === 'ALL' || tr.dataset.horizon === f) ? '' : 'none';
      }});
    }});
  }});

  // Macro category filter
  document.querySelectorAll('#macroFilter .tab-btn').forEach(b => {{
    b.addEventListener('click', () => {{
      document.querySelectorAll('#macroFilter .tab-btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      const g = b.dataset.group;
      document.querySelectorAll('#macroTable tbody tr').forEach(tr => {{
        tr.style.display = (g === 'ALL' || tr.dataset.group === g) ? '' : 'none';
      }});
    }});
  }});

  // Sortable tables
  document.querySelectorAll('table.sortable').forEach(table => {{
    const headers = table.querySelectorAll('thead th');
    headers.forEach((th, idx) => {{
      th.addEventListener('click', () => {{
        const tbody = table.querySelector('tbody');
        const rows = Array.from(tbody.querySelectorAll('tr'));
        const asc = th.dataset.asc !== '1';
        headers.forEach(h => delete h.dataset.asc);
        th.dataset.asc = asc ? '1' : '0';
        rows.sort((a, b) => {{
          const ac = a.children[idx], bc = b.children[idx];
          if (!ac || !bc) return 0;
          const av = ac.dataset.sort ?? ac.textContent.trim();
          const bv = bc.dataset.sort ?? bc.textContent.trim();
          const an = parseFloat(String(av).replace(/[₹,%+x]/g, ''));
          const bn = parseFloat(String(bv).replace(/[₹,%+x]/g, ''));
          if (!isNaN(an) && !isNaN(bn)) return asc ? an - bn : bn - an;
          return asc ? String(av).localeCompare(String(bv)) : String(bv).localeCompare(String(av));
        }});
        rows.forEach(r => tbody.appendChild(r));
      }});
    }});
  }});
}})();
</script>
</body>
</html>
"""

    dated_path = REPORTS_DIR / f"daily_report_{report_date}.html"
    latest_path = REPORTS_DIR / "latest.html"
    dated_path.write_text(html_doc, encoding="utf-8")
    latest_path.write_text(html_doc, encoding="utf-8")
    return dated_path, latest_path
