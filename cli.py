from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

from src.config import BACKTEST_SUMMARY_PATH, DATA_DIR, load_active_config, save_json
from src.data_fetcher import ingest_all
from src.db import (
    export_ledger,
    get_connection,
    import_ledger,
    init_db,
    upsert_index_forecast,
    upsert_stock_suggestions,
)
from src.holidays import is_nse_open
from src.evaluator import (
    get_parallel_run_scorecard,
    reconcile_actuals,
    record_decision,
    run_threshold_calibration,
)
from src.models.index_model import generate_index_forecasts, train_and_backtest_indices
from src.models.stock_model import generate_stock_suggestions, train_and_backtest_stocks
from src.html_report import generate_html_report
from src.report import generate_daily_report


def cmd_ingest(args: argparse.Namespace) -> None:
    conn = get_connection()
    init_db(conn)
    ingest_all(conn, full=args.full, lookback_years=args.years, bhavcopy_days=args.bhavcopy_days)
    conn.close()


def cmd_train(args: argparse.Namespace) -> None:
    conn = get_connection()
    init_db(conn)
    cfg = load_active_config()
    top_n = int(cfg.get("top_n_picks", 5))

    print("[TRAIN] Training index forecasting models (Nifty 50 & Sensex)...")
    idx_summary = train_and_backtest_indices(conn, test_window_days=args.index_test_days, refit_every=args.refit_every)

    print("[TRAIN] Training multi-horizon Nifty 100 stock models (1W, 1M, 3M)...")
    stk_summary = train_and_backtest_stocks(conn, top_n=top_n)

    payload = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "indices": idx_summary,
        "stocks": stk_summary,
    }
    save_json(BACKTEST_SUMMARY_PATH, payload)
    print(f"[TRAIN DONE] Saved backtest summary to {BACKTEST_SUMMARY_PATH}")
    conn.close()


def cmd_run_daily(args: argparse.Namespace) -> None:
    conn = get_connection()
    init_db(conn)

    if not args.skip_ingest:
        ingest_all(conn, full=False, bhavcopy_days=15)

    # Reconcile prior forecasts with newly arrived actuals
    rec = reconcile_actuals(conn)
    print(f"[RECONCILE] Index evals={rec['index_forecasts_evaluated']}, Stock evals updated={rec['stock_suggestions_updated']}")

    # Generate new pre-market forecasts & stock suggestions
    idx_forecasts = generate_index_forecasts(conn)
    for f in idx_forecasts:
        upsert_index_forecast(conn, f)

    stk_picks = generate_stock_suggestions(conn)
    upsert_stock_suggestions(conn, stk_picks)

    report_path = generate_daily_report(conn, idx_forecasts, stk_picks)
    html_dated, html_latest = generate_html_report(conn, idx_forecasts, stk_picks)
    print(f"[DAILY DONE] Logged {len(idx_forecasts)} index forecasts, {len(stk_picks)} stock picks.")
    print(f"[REPORT MD]   {report_path}")
    print(f"[REPORT HTML] {html_dated}")
    print(f"[LATEST HTML] {html_latest}")
    conn.close()


def cmd_render_html(args: argparse.Namespace) -> None:
    conn = get_connection()
    init_db(conn)
    html_dated, html_latest = generate_html_report(conn, report_date=args.date or None)
    print(f"[REPORT HTML] {html_dated}")
    print(f"[LATEST HTML] {html_latest}")
    conn.close()


def cmd_check_market_open(args: argparse.Namespace) -> None:
    target = date.fromisoformat(args.date) if args.date else None
    is_open, reason = is_nse_open(target)
    print(f"[MARKET CHECK] {'OPEN' if is_open else 'CLOSED'} — {reason}")
    if not is_open:
        sys.exit(2)


def cmd_export_ledger(args: argparse.Namespace) -> None:
    conn = get_connection()
    init_db(conn)
    counts = export_ledger(conn, Path(args.path))
    print(f"[EXPORT LEDGER] {args.path} -> {json.dumps(counts)}")
    conn.close()


def cmd_import_ledger(args: argparse.Namespace) -> None:
    conn = get_connection()
    init_db(conn)
    counts = import_ledger(conn, Path(args.path))
    print(f"[IMPORT LEDGER] {args.path} -> {json.dumps(counts)}")
    conn.close()


def cmd_evaluate(_: argparse.Namespace) -> None:
    conn = get_connection()
    init_db(conn)
    rec = reconcile_actuals(conn)
    scorecard = get_parallel_run_scorecard(conn)
    calibration = run_threshold_calibration(conn)

    print(f"[EVALUATE] Index evals={rec['index_forecasts_evaluated']}, Stock updates={rec['stock_suggestions_updated']}")
    print(f"[TOTAL LOGGED] Index forecasts={scorecard['total_index_logged']}, Stock picks={scorecard['total_stock_logged']}")
    if scorecard["index_live_summary"]:
        print("\nLive Index Scorecard:")
        print(json.dumps(scorecard["index_live_summary"], indent=2))
    if scorecard["stock_live_summary"]:
        print("\nLive Stock Scorecard:")
        print(json.dumps(scorecard["stock_live_summary"], indent=2))
    if calibration:
        print("\nThreshold Calibration Grid (sample):")
        print(json.dumps(calibration, indent=2))
    conn.close()


def cmd_decide(args: argparse.Namespace) -> None:
    conn = get_connection()
    init_db(conn)
    params = json.loads(args.params) if args.params else {}
    res = record_decision(
        conn,
        item_type=args.type,
        item_key=args.key,
        action=args.action,
        rationale=args.rationale,
        params=params,
    )
    print(json.dumps(res, indent=2))
    conn.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="India Market Forecaster & Parallel-Run CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Download historical or incremental market data")
    p_ing.add_argument("--full", action="store_true", help="Force full multi-year backfill")
    p_ing.add_argument("--years", type=int, default=5, help="Years of history for full backfill")
    p_ing.add_argument("--bhavcopy-days", type=int, default=20, help="Recent days of NSE bhavcopy to check")
    p_ing.set_defaults(func=cmd_ingest)

    p_tr = sub.add_parser("train", help="Train and walk-forward backtest index & stock models")
    p_tr.add_argument("--index-test-days", type=int, default=250, help="Walk-forward test window for indices")
    p_tr.add_argument("--refit-every", type=int, default=20, help="Refit interval in trading days")
    p_tr.set_defaults(func=cmd_train)

    p_rd = sub.add_parser("run-daily", help="Reconcile actuals, forecast, and write pre-market report")
    p_rd.add_argument("--skip-ingest", action="store_true", help="Skip incremental web download step")
    p_rd.set_defaults(func=cmd_run_daily)

    p_ev = sub.add_parser("evaluate", help="Reconcile actuals and display parallel-run scorecard")
    p_ev.set_defaults(func=cmd_evaluate)

    p_rh = sub.add_parser("render-html", help="Regenerate interactive HTML dashboard from latest DB state")
    p_rh.add_argument("--date", default="", help="Optional report date label (YYYY-MM-DD)")
    p_rh.set_defaults(func=cmd_render_html)

    p_cm = sub.add_parser("check-market-open", help="Exit 0 if NSE equity market is open, 2 if holiday/weekend")
    p_cm.add_argument("--date", default="", help="Optional date to check (YYYY-MM-DD; default today IST)")
    p_cm.set_defaults(func=cmd_check_market_open)

    p_ex = sub.add_parser("export-ledger", help="Export parallel-run ledger tables to compact JSON")
    p_ex.add_argument("--path", default=str(DATA_DIR / "ledger.json"), help="Output JSON path")
    p_ex.set_defaults(func=cmd_export_ledger)

    p_im = sub.add_parser("import-ledger", help="Restore parallel-run ledger tables from JSON")
    p_im.add_argument("--path", default=str(DATA_DIR / "ledger.json"), help="Input JSON path")
    p_im.set_defaults(func=cmd_import_ledger)

    p_dec = sub.add_parser("decide", help="Record ADOPT / DITCH / KEEP_TESTING decision")
    p_dec.add_argument("--type", required=True, choices=["index_model", "stock_model", "threshold", "feature"])
    p_dec.add_argument("--key", required=True, help="Model name, horizon (1W/1M/3M), or feature flag")
    p_dec.add_argument("--action", required=True, choices=["ADOPT", "DITCH", "KEEP_TESTING"])
    p_dec.add_argument("--rationale", default="", help="Reason for the decision")
    p_dec.add_argument("--params", default="", help="JSON string for threshold updates")
    p_dec.set_defaults(func=cmd_decide)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
