from __future__ import annotations

import pickle
import sqlite3
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    HORIZONS,
    MODELS_DIR,
    STOCK_BACKTEST_PREDS_PATH,
    load_active_config,
    load_thresholds,
)
from src.features import build_stock_dataset


def _make_stock_models() -> Dict[str, Any]:
    return {
        "ridge": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=200.0)),
        ]),
        "hgb": HistGradientBoostingRegressor(
            max_iter=150,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=50,
            l2_regularization=5.0,
            random_state=42,
        ),
    }


def _resolve_thresholds(horizon: str, atr_pct: float, thresholds_cfg: Dict[str, Any]) -> Tuple[float, float, str]:
    hcfg = thresholds_cfg.get(horizon, {})
    mode = hcfg.get("mode", "atr")
    if mode == "fixed" and hcfg.get("target_upside_pct") is not None and hcfg.get("max_downside_pct") is not None:
        return round(float(hcfg["target_upside_pct"]), 2), round(float(hcfg["max_downside_pct"]), 2), "fixed"

    safe_atr = atr_pct if (atr_pct is not None and not np.isnan(atr_pct) and atr_pct > 0.2) else 1.8
    up = safe_atr * float(hcfg.get("atr_upside_mult", 2.0))
    dn = safe_atr * float(hcfg.get("atr_downside_mult", 1.2))
    up = float(np.clip(up, hcfg.get("min_upside_pct", 1.5), hcfg.get("max_upside_pct", 40.0)))
    dn = float(np.clip(dn, hcfg.get("min_downside_pct", 1.0), hcfg.get("max_downside_pct_cap", 22.0)))
    return round(up, 2), round(dn, 2), f"atr({hcfg.get('atr_upside_mult')}x/{hcfg.get('atr_downside_mult')}x)"


def _explain_stock_signals(row: pd.Series) -> List[str]:
    signals: List[str] = []
    if pd.notna(row.get("rs_nifty_21d")) and row["rs_nifty_21d"] > 2.0:
        signals.append(f"RS vs Nifty 21D: {row['rs_nifty_21d']:+.1f}%")
    if pd.notna(row.get("ret_63d")) and row["ret_63d"] > 5.0:
        signals.append(f"3M mom: {row['ret_63d']:+.1f}%")
    elif pd.notna(row.get("ret_5d")) and abs(row["ret_5d"]) > 2.0:
        signals.append(f"1W move: {row['ret_5d']:+.1f}%")
    if pd.notna(row.get("rsi14")):
        rsi = row["rsi14"]
        if 45 <= rsi <= 68:
            signals.append(f"RSI14: {rsi:.0f} (constructive)")
        elif rsi > 68:
            signals.append(f"RSI14: {rsi:.0f} (extended)")
        else:
            signals.append(f"RSI14: {rsi:.0f} (oversold)")
    if pd.notna(row.get("dist_52w_high")) and row["dist_52w_high"] > -8.0:
        signals.append(f"Near 52W high ({row['dist_52w_high']:.1f}%)")
    if pd.notna(row.get("vol_ratio_20d")) and row["vol_ratio_20d"] > 1.3:
        signals.append(f"Vol surge {row['vol_ratio_20d']:.1f}x")
    if pd.notna(row.get("delivery_pct")) and row["delivery_pct"] > 50.0:
        signals.append(f"High delivery {row['delivery_pct']:.0f}%")
    return signals[:4]


def train_and_backtest_stocks(conn: sqlite3.Connection, top_n: int = 5) -> Dict[str, Any]:
    """
    Train horizon-specific stock ranking models (1W, 1M, 3M) using purged walk-forward
    validation (purging `horizon_days` trading dates between train end and test start).
    Writes historical out-of-sample predictions to `data/stock_backtest_preds.csv`
    for immediate upside/downside threshold calibration.
    """
    cfg = load_active_config()
    include_delivery = cfg.get("active_features", {}).get("include_delivery_pct", True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    all_bt_rows: List[pd.DataFrame] = []
    summary: Dict[str, Any] = {}

    for horizon, h_days in HORIZONS.items():
        panel, feature_cols = build_stock_dataset(conn, horizon_days=h_days, include_delivery=include_delivery)
        if panel.empty:
            print(f"[WARN] Empty stock dataset for horizon {horizon}.")
            continue

        valid = panel.dropna(subset=["target_ret_pct"]).copy()
        unique_dates = sorted(valid["date"].unique())
        if len(unique_dates) < 250:
            print(f"[WARN] Insufficient dates for stock horizon {horizon} ({len(unique_dates)} dates).")
            continue

        # Purged walk-forward evaluation: test over last ~240 trading dates in 4 folds
        test_span = min(240, len(unique_dates) // 3)
        test_start_idx = len(unique_dates) - test_span
        fold_size = max(40, test_span // 4)

        bt_preds: List[pd.DataFrame] = []
        for f_start in range(test_start_idx, len(unique_dates), fold_size):
            f_end = min(f_start + fold_size, len(unique_dates))
            train_cutoff_idx = f_start - h_days  # PURGE gap prevents target overlap!
            if train_cutoff_idx < 100:
                continue

            train_cutoff_date = unique_dates[train_cutoff_idx]
            test_dates = set(unique_dates[f_start:f_end])

            tr_df = valid[valid["date"] <= train_cutoff_date]
            te_df = valid[valid["date"].isin(test_dates)].copy()
            if tr_df.empty or te_df.empty:
                continue

            models = _make_stock_models()
            # Clip extreme outlier returns in training for stability
            y_tr = tr_df["target_alpha_pct"].fillna(tr_df["target_ret_pct"]).clip(-35.0, 35.0)
            models["ridge"].fit(tr_df[feature_cols], y_tr)
            models["hgb"].fit(tr_df[feature_cols], y_tr)

            p_lin = models["ridge"].predict(te_df[feature_cols])
            p_hgb = models["hgb"].predict(te_df[feature_cols])
            te_df["pred_linear"] = p_lin
            te_df["pred_ensemble"] = 0.45 * p_lin + 0.55 * p_hgb
            te_df["horizon"] = horizon
            te_df["horizon_days"] = h_days
            bt_preds.append(
                te_df[
                    [
                        "date", "symbol", "horizon", "horizon_days", "atr14_pct",
                        "target_ret_pct", "target_alpha_pct", "fwd_max_high_pct", "fwd_min_low_pct",
                        "pred_ensemble", "pred_linear",
                    ]
                ]
            )

        if bt_preds:
            bt_df = pd.concat(bt_preds, ignore_index=True)
            all_bt_rows.append(bt_df)
            ens_metrics = _evaluate_stock_bt(bt_df, "pred_ensemble", top_n=top_n)
            lin_metrics = _evaluate_stock_bt(bt_df, "pred_linear", top_n=top_n)
        else:
            ens_metrics = {"n_obs": 0}
            lin_metrics = {"n_obs": 0}

        # Final fit on ALL completed rows for live pre-market picks
        final_models = _make_stock_models()
        y_all = valid["target_alpha_pct"].fillna(valid["target_ret_pct"]).clip(-35.0, 35.0)
        final_models["ridge"].fit(valid[feature_cols], y_all)
        final_models["hgb"].fit(valid[feature_cols], y_all)

        artifact = {
            "horizon": horizon,
            "horizon_days": h_days,
            "feature_cols": feature_cols,
            "models": final_models,
            "n_train_rows": int(len(valid)),
            "last_train_date": pd.Timestamp(unique_dates[-1]).strftime("%Y-%m-%d"),
        }
        model_path = MODELS_DIR / f"stock_{horizon.lower()}.pkl"
        with model_path.open("wb") as f:
            pickle.dump(artifact, f)

        summary[horizon] = {
            "horizon_days": h_days,
            "n_train_rows": int(len(valid)),
            "n_features": len(feature_cols),
            "stock_ensemble_v1": ens_metrics,
            "stock_linear_v1": lin_metrics,
        }
        print(
            f"[STOCK TRAIN] {horizon} ({h_days}d): rows={len(valid)}, "
            f"top{top_n}_avg_ret={ens_metrics.get('top_n_avg_ret_pct')}%, "
            f"top{top_n}_alpha={ens_metrics.get('top_n_avg_alpha_pct')}%, "
            f"IC={ens_metrics.get('rank_ic')}"
        )

    if all_bt_rows:
        combined_bt = pd.concat(all_bt_rows, ignore_index=True)
        combined_bt["date"] = pd.to_datetime(combined_bt["date"]).dt.strftime("%Y-%m-%d")
        combined_bt.to_csv(STOCK_BACKTEST_PREDS_PATH, index=False)

    return summary


def _evaluate_stock_bt(bt_df: pd.DataFrame, pred_col: str, top_n: int = 5) -> Dict[str, Any]:
    if bt_df.empty:
        return {"n_obs": 0}

    ics: List[float] = []
    top_rets: List[float] = []
    top_alphas: List[float] = []
    top_wins: List[int] = []

    for _, grp in bt_df.groupby("date"):
        if len(grp) < 20:
            continue
        ic, _ = spearmanr(grp[pred_col], grp["target_ret_pct"])
        if pd.notna(ic):
            ics.append(float(ic))
        top = grp.nlargest(top_n, pred_col)
        top_rets.extend(top["target_ret_pct"].dropna().tolist())
        top_alphas.extend(top["target_alpha_pct"].dropna().tolist())
        top_wins.extend((top["target_ret_pct"].dropna() > 0).astype(int).tolist())

    return {
        "n_obs": int(len(bt_df)),
        "n_eval_dates": int(len(ics)),
        "rank_ic": round(float(np.mean(ics)), 4) if ics else 0.0,
        "top_n_avg_ret_pct": round(float(np.mean(top_rets)), 2) if top_rets else 0.0,
        "top_n_avg_alpha_pct": round(float(np.mean(top_alphas)), 2) if top_alphas else 0.0,
        "top_n_win_rate_pct": round(float(np.mean(top_wins) * 100.0), 1) if top_wins else 0.0,
    }


def generate_stock_suggestions(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    """Generate Top N stock suggestions for 1W, 1M, and 3M horizons."""
    cfg = load_active_config()
    thresholds_cfg = load_thresholds()
    champion = cfg.get("stock_champion", "stock_ensemble_v1")
    top_n = int(cfg.get("top_n_picks", 5))
    include_delivery = cfg.get("active_features", {}).get("include_delivery_pct", True)

    suggestions: List[Dict[str, Any]] = []
    for horizon, h_days in HORIZONS.items():
        model_path = MODELS_DIR / f"stock_{horizon.lower()}.pkl"
        if not model_path.exists():
            continue
        with model_path.open("rb") as f:
            artifact = pickle.load(f)

        panel, _ = build_stock_dataset(conn, horizon_days=h_days, include_delivery=include_delivery)
        if panel.empty:
            continue

        # Take each stock's latest available bar (within last 5 trading days of global max date)
        max_dt = panel["date"].max()
        recent = panel[panel["date"] >= (max_dt - pd.Timedelta(days=10))].copy()
        latest = recent.sort_values("date").groupby("symbol").tail(1).copy()
        if latest.empty:
            continue

        feature_cols = artifact["feature_cols"]
        for c in feature_cols:
            if c not in latest.columns:
                latest[c] = np.nan

        models = artifact["models"]
        p_lin = models["ridge"].predict(latest[feature_cols])
        p_hgb = models["hgb"].predict(latest[feature_cols])
        latest["pred_linear"] = p_lin
        latest["pred_ensemble"] = 0.45 * p_lin + 0.55 * p_hgb

        score_col = "pred_ensemble" if champion == "stock_ensemble_v1" else "pred_linear"
        latest["score"] = latest[score_col]

        # Select top N picks for active champion
        top_df = latest.nlargest(top_n, "score").reset_index(drop=True)
        for rank_idx, row in top_df.iterrows():
            entry = float(row["close"])
            atr_pct = float(row["atr14_pct"]) if pd.notna(row.get("atr14_pct")) else 1.8
            up_pct, dn_pct, mode_str = _resolve_thresholds(horizon, atr_pct, thresholds_cfg)
            target_price = entry * (1.0 + up_pct / 100.0)
            stop_price = entry * (1.0 - dn_pct / 100.0)
            rr = up_pct / dn_pct if dn_pct > 0 else None

            suggestions.append(
                {
                    "as_of_date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
                    "horizon": horizon,
                    "horizon_days": h_days,
                    "model_version": champion,
                    "role": "champion",
                    "rank": int(rank_idx + 1),
                    "symbol": row["symbol"],
                    "company_name": row.get("company_name", row["symbol"]),
                    "sector": row.get("sector", "Unknown"),
                    "entry_price": round(entry, 2),
                    "pred_return_pct": round(float(row["score"]), 2),
                    "score": round(float(row["score"]), 3),
                    "atr_pct": round(atr_pct, 2),
                    "target_upside_pct": up_pct,
                    "max_downside_pct": dn_pct,
                    "target_price": round(target_price, 2),
                    "stop_price": round(stop_price, 2),
                    "risk_reward": round(rr, 2) if rr is not None else None,
                    "threshold_mode": mode_str,
                    "signals": _explain_stock_signals(row),
                }
            )

    return suggestions
