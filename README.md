# India Pre-Market Forecaster & Parallel-Run Evaluator

Automated daily forecasting system for **Nifty 50** and **Sensex**, multi-horizon (**1W / 1M / 3M**) **Nifty 100** stock suggestions, live parallel-run evaluation against actuals, upside/downside threshold calibration, and human-in-the-loop **Adopt / Ditch** governance.

## Project Structure

- `config/active_config.json` — Active champion/challenger models and feature flags.
- `config/thresholds.json` — Upside target & downside stop rules (ATR-based or fixed `%`).
- `src/data_fetcher.py` — Automated web ingestion (`yfinance` primary, Stooq CSV fallback, NSE Nifty 100 list & Full Bhavcopy delivery-% enrichment).
- `src/features.py` — Strictly point-in-time feature engineering (zero look-ahead bias).
- `src/models/index_model.py` — Nifty 50 & Sensex base ensemble (`base_ensemble_v1`) + linear challenger (`challenger_linear_v1`) with walk-forward validation.
- `src/models/stock_model.py` — Purged walk-forward ranking models for 1-Week (5d), 1-Month (21d), and 3-Month (63d) horizons.
- `src/evaluator.py` — Actuals reconciliation, MFE/MAE tracking, threshold calibration grid, and `ADOPT` / `DITCH` decision log.
- `src/report.py` — Pre-market Markdown report generator (`reports/daily_report_YYYY-MM-DD.md`).
- `src/html_report.py` — Self-contained interactive HTML dashboard generator (`reports/daily_report_YYYY-MM-DD.html` & `reports/latest.html`).
- `cli.py` — Command-line entrypoint.

## Quick Start

```bash
# 1. Backfill 5 years of historical data (macro + commodities + Nifty 100 + recent NSE delivery %)
.venv/bin/python cli.py ingest --full

# 2. Train base & challenger models and run walk-forward backtests
.venv/bin/python cli.py train

# 3. Generate today's pre-market report (reconciles prior forecasts first)
.venv/bin/python cli.py run-daily

# 4. Inspect live parallel-run scorecard & threshold calibration workbench
.venv/bin/python cli.py evaluate

# 5. Re-render interactive HTML dashboard (reports/latest.html) after evaluating
.venv/bin/python cli.py render-html
```

## Recording Adopt / Ditch Decisions

```bash
# Lock in fixed upside/downside thresholds after reviewing parallel-run actuals
.venv/bin/python cli.py decide \
  --type threshold --key 1M --action ADOPT \
  --params '{"upside_pct": 8.0, "downside_pct": 4.0}' \
  --rationale "Optimal R:R observed during parallel run"

# Promote a challenger model to champion
.venv/bin/python cli.py decide \
  --type index_model --key challenger_linear_v1 --action ADOPT \
  --rationale "Beat base ensemble on live directional accuracy"

# Keep testing or ditch a feature / challenger
.venv/bin/python cli.py decide \
  --type feature --key include_delivery_pct --action KEEP_TESTING \
  --rationale "Accumulating more bhavcopy delivery history"
```

## Scheduling Pre-Market Runs (~8:15 AM IST)

### Option A: Cloud (Recommended — Phone Ready, Mac Can Be Off)
Runs via `.github/workflows/daily_forecast.yml` (Mon–Fri at `02:45 UTC` / `08:15 AM IST`), checks NSE holidays automatically, persists the parallel-run ledger in `data/ledger.json`, and publishes the mobile-responsive dashboard to **GitHub Pages** (`index.html`).

1. Create a new GitHub repo (e.g. `india-market-forecaster`) — note **GitHub Pages on the free tier requires a public repo** (or GitHub Pro for private repos).
2. Push this folder:
   ```bash
   git remote add origin https://github.com/<your-username>/india-market-forecaster.git
   git push -u origin main
   ```
3. In GitHub: **Settings → Pages → Source: GitHub Actions**.
4. In GitHub: **Actions → Daily India Pre-Market Forecast → Run workflow** (set `force_run: true` if testing on a holiday/weekend).
5. Open your Pages URL (`https://<your-username>.github.io/india-market-forecaster/`) on your phone and tap **Share → Add to Home Screen** (or bookmark it).

### Option B: Local Cron / Antigravity Automation

```cron
15 8 * * 1-5 cd /Users/gpkp/.gemini/antigravity/scratch/india-market-forecaster && .venv/bin/python cli.py run-daily >> data/daily_run.log 2>&1
```

Or use `/schedule` in Antigravity to trigger `.venv/bin/python cli.py run-daily` automatically every weekday morning.
