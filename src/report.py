from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from src.config import (
    BACKTEST_SUMMARY_PATH,
    REPORTS_DIR,
    SOURCE_HEALTH_PATH,
    load_active_config,
    load_json,
)
from src.evaluator import get_parallel_run_scorecard, run_threshold_calibration
from src.features import get_macro_snapshot


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "—"
    return f"{float(val):+.2f}%"


def generate_daily_report(
    conn: sqlite3.Connection,
    index_forecasts: List[Dict[str, Any]],
    stock_suggestions: List[Dict[str, Any]],
    report_date: str | None = None,
) -> Path:
    """Render a comprehensive pre-market Markdown report."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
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

    lines: List[str] = []
    lines.append(f"# India Pre-Market Intelligence Report — {report_date}")
    lines.append("")
    lines.append(
        f"> **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')} | "
        f"**Universe:** Nifty 100 ({health.get('universe_count', '?')} tickers) | "
        f"**Index Champion:** `{cfg.get('index_champion', 'base_ensemble_v1')}` | "
        f"**Stock Champion:** `{cfg.get('stock_champion', 'stock_ensemble_v1')}`"
    )
    lines.append("")
    lines.append(
        "> *Disclaimer: Research and parallel-run evaluation tool only; not SEBI-registered investment advice.*"
    )
    lines.append("")

    # Section 1: Global Markets & Commodities Snapshot
    lines.append("## 1. Global Exchanges, Commodities & Macro Snapshot")
    lines.append("")
    lines.append("| Category | Instrument | Ticker | Last Date | Close | 1D Chg | 5D Chg |")
    lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: |")
    for row in macro_rows:
        lines.append(
            f"| {row['group']} | {row['name']} | `{row['symbol']}` | {row['date']} | "
            f"{row['close']:,.2f} | {_fmt_pct(row['ret_1d_pct'])} | {_fmt_pct(row['ret_5d_pct'])} |"
        )
    lines.append("")

    # Section 2: Nifty 50 & Sensex Pre-Market Forecasts
    lines.append("## 2. Nifty 50 & Sensex Daily Pre-Market Forecast")
    lines.append("")
    lines.append("| Index | Model (Role) | As-Of Close | Forecast For | Direction | Prob Up | Expected Move | 80% Range | Confidence |")
    lines.append("| :--- | :--- | ---: | :--- | :--- | ---: | ---: | :---: | ---: |")
    for f in index_forecasts:
        last_close_str = f"{f['last_close']:,.2f}" if f.get("last_close") is not None else "—"
        lines.append(
            f"| **{f['name']}** | `{f['model_version']}` ({f['role']}) | {last_close_str} | "
            f"{f['forecast_for_date']} | **{f['pred_direction']}** | {f['prob_up']*100:.1f}% | "
            f"{f['pred_return_pct']:+.2f}% | [{f['pred_low_pct']:+.2f}%, {f['pred_high_pct']:+.2f}%] | {f['confidence']:.1f} |"
        )
    lines.append("")

    # Top drivers from champion forecasts
    champ_forecasts = [f for f in index_forecasts if f.get("role") == "champion"]
    if champ_forecasts:
        lines.append("### Key Forecast Drivers (Champion Model)")
        lines.append("")
        for f in champ_forecasts:
            drv_strs = [
                f"`{d['feature']}` ({d['value'] if d['value'] is not None else 'NA'}, impact {d['contribution']:+.3f})"
                for d in f.get("top_drivers", [])
            ]
            lines.append(f"- **{f['name']} ({f['symbol']}):** " + "; ".join(drv_strs))
        lines.append("")

    # Section 3: Multi-Horizon Stock Suggestions
    lines.append("## 3. Nifty 100 Stock Suggestions (1-Week, 1-Month, 3-Month)")
    lines.append("")
    for horizon, title in [
        ("1W", "1-Week Horizon (5 Trading Days)"),
        ("1M", "1-Month Horizon (21 Trading Days)"),
        ("3M", "3-Month Horizon (63 Trading Days)"),
    ]:
        h_picks = [s for s in stock_suggestions if s["horizon"] == horizon]
        lines.append(f"### {title}")
        lines.append("")
        if not h_picks:
            lines.append("_No suggestions generated for this horizon._")
            lines.append("")
            continue
        lines.append("| # | Ticker | Sector | Entry (₹) | Pred Alpha | Target Upside (₹) | Max Downside (₹) | R:R | Mode | Signals |")
        lines.append("| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |")
        for p in h_picks:
            sig_text = "; ".join(p.get("signals", []))
            lines.append(
                f"| {p['rank']} | **{p['symbol']}** | {p.get('sector', '—')} | {p['entry_price']:,.2f} | "
                f"{p['pred_return_pct']:+.2f}% | +{p['target_upside_pct']:.2f}% ({p['target_price']:,.2f}) | "
                f"-{p['max_downside_pct']:.2f}% ({p['stop_price']:,.2f}) | {p['risk_reward']:.2f} | "
                f"`{p['threshold_mode']}` | {sig_text} |"
            )
        lines.append("")

    # Section 4: Walk-Forward Baseline & Parallel-Run Scorecard
    lines.append("## 4. Walk-Forward Baseline & Parallel-Run Scorecard")
    lines.append("")
    if bt_summary.get("indices"):
        lines.append("### Historical Walk-Forward Baseline — Indices")
        lines.append("")
        lines.append("| Index | Model | Eval Days | Dir Acc | Always-Up Baseline | MAE | RMSE | 80% Range Hit |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for sym, info in bt_summary["indices"].items():
            for mkey in ("base_ensemble_v1", "challenger_linear_v1"):
                m = info.get(mkey, {})
                if m.get("n_obs", 0) == 0:
                    continue
                lines.append(
                    f"| {info['name']} | `{mkey}` | {m['n_obs']} | {m['directional_accuracy_pct']:.1f}% | "
                    f"{m['baseline_always_up_pct']:.1f}% | {m['mae_pct']:.3f}% | {m['rmse_pct']:.3f}% | {m['range_hit_rate_pct']:.1f}% |"
                )
        lines.append("")

    if bt_summary.get("stocks"):
        lines.append("### Historical Purged Walk-Forward Baseline — Nifty 100 Stocks")
        lines.append("")
        lines.append("| Horizon | Model | Eval Dates | Rank IC | Top-N Avg Return | Top-N Avg Alpha | Top-N Win Rate |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        for hkey in ("1W", "1M", "3M"):
            info = bt_summary["stocks"].get(hkey)
            if not info:
                continue
            for mkey in ("stock_ensemble_v1", "stock_linear_v1"):
                m = info.get(mkey, {})
                if m.get("n_obs", 0) == 0:
                    continue
                lines.append(
                    f"| {hkey} ({info['horizon_days']}d) | `{mkey}` | {m['n_eval_dates']} | "
                    f"{m['rank_ic']:+.4f} | {m['top_n_avg_ret_pct']:+.2f}% | "
                    f"{m['top_n_avg_alpha_pct']:+.2f}% | {m['top_n_win_rate_pct']:.1f}% |"
                )
        lines.append("")

    lines.append("### Live Parallel-Run Tracker")
    lines.append("")
    lines.append(
        f"- **Logged Forecasts:** {scorecard['total_index_logged']} index rows, "
        f"{scorecard['total_stock_logged']} stock picks."
    )
    if scorecard["index_live_summary"]:
        lines.append("")
        lines.append("| Index | Model | Role | Eval Days | Live Dir Acc | Live MAE | Range Hit |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: |")
        for r in scorecard["index_live_summary"]:
            lines.append(
                f"| {r['symbol']} | `{r['model_version']}` | {r['role']} | {r['n_obs']} | "
                f"{r['dir_accuracy_pct']:.1f}% | {r['mae_pct']:.3f}% | {r['range_hit_pct']:.1f}% |"
            )
    else:
        lines.append("- _No completed T+1 live index evaluations yet — will populate automatically after next session close._")

    if scorecard["stock_live_summary"]:
        lines.append("")
        lines.append("| Horizon | Status | Picks | Avg Ret | Avg Alpha | Win Rate | Target Hit | Stop Hit |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in scorecard["stock_live_summary"]:
            alpha_str = _fmt_pct(r["avg_alpha_pct"])
            lines.append(
                f"| {r['horizon']} | {r['status']} | {r['n_picks']} | {_fmt_pct(r['avg_ret_pct'])} | "
                f"{alpha_str} | {r['win_rate_pct']:.1f}% | {r['target_hit_pct']:.1f}% | {r['stop_hit_pct']:.1f}% |"
            )
    lines.append("")

    # Section 5: Upside / Downside Threshold Calibration Grid
    lines.append("## 5. Upside / Downside Threshold Calibration Workbench")
    lines.append("")
    lines.append(
        "_Simulated barrier outcomes on out-of-sample top-N picks (conservative stop-first tie-break). "
        "Use this table alongside live parallel-run results to lock in your required upside & allowed downside._"
    )
    lines.append("")
    if calibration:
        for horizon in ("1W", "1M", "3M"):
            rows = calibration.get(horizon, [])
            if not rows:
                continue
            lines.append(f"**{horizon} Horizon**")
            lines.append("")
            lines.append("| Upside Target | Downside Stop | R:R | Trades | Target Hit | Stop Hit | Win Rate | Avg Sim Ret | Profit Factor |")
            lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for r in rows:
                lines.append(
                    f"| +{r['upside_pct']:.1f}% | -{r['downside_pct']:.1f}% | {r['rr_ratio']:.2f} | "
                    f"{r['n_trades']} | {r['target_hit_pct']:.1f}% | {r['stop_hit_pct']:.1f}% | "
                    f"{r['win_rate_pct']:.1f}% | {r['avg_sim_ret_pct']:+.2f}% | {r['profit_factor']:.2f} |"
                )
            lines.append("")
    else:
        lines.append("_Run `cli.py train` to generate walk-forward calibration grids._")
        lines.append("")

    # Section 6: Data Health & Adopt / Ditch Controls
    lines.append("## 6. Data Source Health & Adopt / Ditch Governance")
    lines.append("")
    if health:
        bhav = health.get("bhavcopy", {})
        lines.append(
            f"- **DB Snapshot:** Latest bar `{health.get('db_max_date')}`, "
            f"{health.get('db_distinct_symbols')} symbols, {health.get('db_total_rows')} total rows."
        )
        lines.append(
            f"- **Macro Sources:** {health.get('macro_ok_yfinance')}/{health.get('macro_requested')} Yahoo Finance "
            f"(Stooq recovered: {len(health.get('macro_recovered_stooq', []))})."
        )
        lines.append(
            f"- **Equities & Bhavcopy:** {health.get('equity_ok_yfinance')}/{health.get('equity_requested')} Nifty 100 tickers; "
            f"NSE delivery rows updated: {bhav.get('rows_updated', 0)} (downloaded={bhav.get('files_downloaded', 0)}, cached={bhav.get('files_cached', 0)})."
        )
        if health.get("failed_symbols"):
            lines.append(f"- **Failed Symbols:** `{', '.join(health['failed_symbols'])}`")
    lines.append("")
    if scorecard["recent_decisions"]:
        lines.append("### Recent Governance Decisions")
        lines.append("")
        for d in scorecard["recent_decisions"]:
            lines.append(f"- `{d['decision_date']}` **{d['action']}** `{d['item_type']}:{d['item_key']}` — {d['rationale']}")
        lines.append("")

    lines.append("### Quick Governance Commands")
    lines.append("")
    lines.append("```bash")
    lines.append("# Lock in custom upside/downside thresholds after reviewing parallel-run actuals:")
    lines.append('.venv/bin/python cli.py decide --type threshold --key 1M --action ADOPT --params \'{"upside_pct": 8.0, "downside_pct": 4.0}\' --rationale "Preferred R:R from parallel run"')
    lines.append("")
    lines.append("# Promote a challenger model to champion (or ditch it):")
    lines.append('.venv/bin/python cli.py decide --type index_model --key challenger_linear_v1 --action ADOPT --rationale "Higher live dir accuracy"')
    lines.append('.venv/bin/python cli.py decide --type index_model --key challenger_linear_v1 --action DITCH --rationale "Underperformed base ensemble"')
    lines.append("```")
    lines.append("")

    out_path = REPORTS_DIR / f"daily_report_{report_date}.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
