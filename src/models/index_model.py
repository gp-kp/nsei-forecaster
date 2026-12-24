from __future__ import annotations

import pickle
import sqlite3
from datetime import date, timedelta
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, TARGET_INDICES, load_active_config
from src.features import build_index_dataset


def _make_models() -> Dict[str, Any]:
    return {
        "ridge": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=50.0)),
        ]),
        "logreg": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=0.2, max_iter=500)),
        ]),
        "hgb_reg": HistGradientBoostingRegressor(
            max_iter=120,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=25,
            l2_regularization=2.0,
            random_state=42,
        ),
        "hgb_clf": HistGradientBoostingClassifier(
            max_iter=120,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=25,
            l2_regularization=2.0,
            random_state=42,
        ),
    }


def _direction_label(ret_pct: float, prob_up: float) -> str:
    if prob_up >= 0.54 and ret_pct > 0.05:
        return "BULLISH"
    if prob_up <= 0.46 and ret_pct < -0.05:
        return "BEARISH"
    return "NEUTRAL"


def _top_drivers(pipe_ridge: Pipeline, X_row: pd.DataFrame, feature_cols: List[str], top_k: int = 5) -> List[Dict[str, Any]]:
    imputer = pipe_ridge.named_steps["imputer"]
    scaler = pipe_ridge.named_steps["scaler"]
    model = pipe_ridge.named_steps["model"]

    x_imp = imputer.transform(X_row[feature_cols])
    x_scaled = scaler.transform(x_imp)[0]
    contribs = x_scaled * model.coef_

    pairs = sorted(zip(feature_cols, contribs, X_row[feature_cols].iloc[0].tolist()), key=lambda t: abs(t[1]), reverse=True)
    drivers: List[Dict[str, Any]] = []
    for name, contrib, raw_val in pairs[:top_k]:
        drivers.append(
            {
                "feature": name,
                "contribution": round(float(contrib), 4),
                "value": round(float(raw_val), 3) if pd.notna(raw_val) else None,
            }
        )
    return drivers


def _next_weekday(d_str: str) -> str:
    d = date.fromisoformat(d_str) + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def _compute_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {"n_obs": 0}
    actual = df["actual_ret_pct"].values
    pred = df["pred_ret_pct"].values
    prob_up = df["prob_up"].values
    y_true_up = (actual > 0).astype(int)
    y_pred_up = (prob_up >= 0.5).astype(int)

    dir_acc = float((y_true_up == y_pred_up).mean() * 100.0)
    mae = float(np.mean(np.abs(actual - pred)))
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    in_range = float(((actual >= df["pred_low_pct"].values) & (actual <= df["pred_high_pct"].values)).mean() * 100.0)
    baseline_up_rate = float(y_true_up.mean() * 100.0)
    return {
        "n_obs": int(len(df)),
        "directional_accuracy_pct": round(dir_acc, 2),
        "baseline_always_up_pct": round(baseline_up_rate, 2),
        "mae_pct": round(mae, 3),
        "rmse_pct": round(rmse, 3),
        "range_hit_rate_pct": round(in_range, 2),
    }


def train_and_backtest_indices(
    conn: sqlite3.Connection,
    test_window_days: int = 250,
    refit_every: int = 20,
) -> Dict[str, Any]:
    """
    Train base_ensemble_v1 and challenger_linear_v1 for ^NSEI and ^BSESN.
    Runs expanding-window walk-forward validation and saves fitted models to disk.
    """
    cfg = load_active_config()
    active_features = cfg.get("active_features")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}

    for sym, label in TARGET_INDICES.items():
        X, feature_cols, y = build_index_dataset(conn, sym, active_features=active_features)
        if X.empty or len(X) < 350:
            print(f"[WARN] Insufficient data for index {sym} ({len(X)} rows). Skipping.")
            continue

        # Training rows have known next-day return
        valid_mask = y.notna()
        X_train_all = X.loc[valid_mask, feature_cols].copy()
        y_train_all = y.loc[valid_mask].copy()
        y_dir_all = (y_train_all > 0).astype(int)

        n_total = len(X_train_all)
        start_idx = max(250, n_total - test_window_days)

        wf_rows_ens: List[Dict[str, Any]] = []
        wf_rows_lin: List[Dict[str, Any]] = []
        models = None

        for i in range(start_idx, n_total):
            if models is None or (i - start_idx) % refit_every == 0:
                models = _make_models()
                Xtr = X_train_all.iloc[:i]
                ytr = y_train_all.iloc[:i].clip(-5.0, 5.0)
                ydir = y_dir_all.iloc[:i]
                models["ridge"].fit(Xtr, ytr)
                models["logreg"].fit(Xtr, ydir)
                models["hgb_reg"].fit(Xtr, ytr)
                models["hgb_clf"].fit(Xtr, ydir)
                # Empirical residual std from recent training window for prediction band
                tr_pred_ens = 0.5 * models["ridge"].predict(Xtr) + 0.5 * models["hgb_reg"].predict(Xtr)
                tr_pred_lin = models["ridge"].predict(Xtr)
                resid_std_ens = float(np.clip(np.std(ytr - tr_pred_ens), 0.35, 2.5))
                resid_std_lin = float(np.clip(np.std(ytr - tr_pred_lin), 0.35, 2.5))

            Xte = X_train_all.iloc[i : i + 1]
            actual_ret = float(y_train_all.iloc[i])

            pr_lin = float(np.clip(models["ridge"].predict(Xte)[0], -3.0, 3.0))
            pp_lin = float(models["logreg"].predict_proba(Xte)[0, 1])

            pr_hgb = float(np.clip(models["hgb_reg"].predict(Xte)[0], -3.0, 3.0))
            pp_hgb = float(models["hgb_clf"].predict_proba(Xte)[0, 1])

            pr_ens = 0.5 * pr_lin + 0.5 * pr_hgb
            pp_ens = 0.5 * pp_lin + 0.5 * pp_hgb

            wf_rows_ens.append(
                {
                    "date": X_train_all.index[i].strftime("%Y-%m-%d"),
                    "actual_ret_pct": actual_ret,
                    "pred_ret_pct": pr_ens,
                    "prob_up": pp_ens,
                    "pred_low_pct": pr_ens - 1.28 * resid_std_ens,
                    "pred_high_pct": pr_ens + 1.28 * resid_std_ens,
                }
            )
            wf_rows_lin.append(
                {
                    "date": X_train_all.index[i].strftime("%Y-%m-%d"),
                    "actual_ret_pct": actual_ret,
                    "pred_ret_pct": pr_lin,
                    "prob_up": pp_lin,
                    "pred_low_pct": pr_lin - 1.28 * resid_std_lin,
                    "pred_high_pct": pr_lin + 1.28 * resid_std_lin,
                }
            )

        # Final fit on ALL completed rows
        final_models = _make_models()
        y_fit = y_train_all.clip(-5.0, 5.0)
        final_models["ridge"].fit(X_train_all, y_fit)
        final_models["logreg"].fit(X_train_all, y_dir_all)
        final_models["hgb_reg"].fit(X_train_all, y_fit)
        final_models["hgb_clf"].fit(X_train_all, y_dir_all)

        # Use out-of-sample residual std if available for calibrated 80% interval
        df_ens = pd.DataFrame(wf_rows_ens)
        df_lin = pd.DataFrame(wf_rows_lin)
        oof_std_ens = float(np.clip(np.std(df_ens["actual_ret_pct"] - df_ens["pred_ret_pct"]), 0.35, 2.5)) if not df_ens.empty else 0.85
        oof_std_lin = float(np.clip(np.std(df_lin["actual_ret_pct"] - df_lin["pred_ret_pct"]), 0.35, 2.5)) if not df_lin.empty else 0.85

        artifact = {
            "symbol": sym,
            "label": label,
            "feature_cols": feature_cols,
            "models": final_models,
            "oof_std_ens": oof_std_ens,
            "oof_std_lin": oof_std_lin,
            "last_train_date": X_train_all.index[-1].strftime("%Y-%m-%d"),
            "n_train_rows": int(len(X_train_all)),
        }
        model_path = MODELS_DIR / f"index_{sym.replace('^', '').lower()}.pkl"
        with model_path.open("wb") as f:
            pickle.dump(artifact, f)

        summary[sym] = {
            "name": label,
            "n_train_rows": int(len(X_train_all)),
            "n_features": len(feature_cols),
            "base_ensemble_v1": _compute_metrics(df_ens),
            "challenger_linear_v1": _compute_metrics(df_lin),
        }
        print(
            f"[INDEX TRAIN] {label} ({sym}): rows={len(X_train_all)}, "
            f"base_ensemble dir_acc={summary[sym]['base_ensemble_v1'].get('directional_accuracy_pct')}%, "
            f"MAE={summary[sym]['base_ensemble_v1'].get('mae_pct')}%"
        )

    return summary


def generate_index_forecasts(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    """Generate pre-market next-day forecasts for Nifty 50 and Sensex (champion + challenger)."""
    cfg = load_active_config()
    champion = cfg.get("index_champion", "base_ensemble_v1")
    challengers = set(cfg.get("index_challengers", ["challenger_linear_v1"]))
    active_features = cfg.get("active_features")

    # Fetch last closes directly from DB
    forecasts: List[Dict[str, Any]] = []
    for sym, label in TARGET_INDICES.items():
        model_path = MODELS_DIR / f"index_{sym.replace('^', '').lower()}.pkl"
        if not model_path.exists():
            continue
        with model_path.open("rb") as f:
            artifact = pickle.load(f)

        X, _, _ = build_index_dataset(conn, sym, active_features=active_features)
        if X.empty:
            continue

        feature_cols = artifact["feature_cols"]
        # Align feature columns defensively
        for c in feature_cols:
            if c not in X.columns:
                X[c] = np.nan

        X_latest = X.iloc[-1:]
        as_of_date = X_latest.index[0].strftime("%Y-%m-%d")
        forecast_for_date = _next_weekday(as_of_date)

        cur = conn.execute("SELECT close FROM market_data WHERE symbol = ? AND date = ?", (sym, as_of_date))
        row = cur.fetchone()
        last_close = float(row["close"]) if row else None

        models = artifact["models"]
        pr_lin = float(np.clip(models["ridge"].predict(X_latest[feature_cols])[0], -3.0, 3.0))
        pp_lin = float(models["logreg"].predict_proba(X_latest[feature_cols])[0, 1])

        pr_hgb = float(np.clip(models["hgb_reg"].predict(X_latest[feature_cols])[0], -3.0, 3.0))
        pp_hgb = float(models["hgb_clf"].predict_proba(X_latest[feature_cols])[0, 1])

        pr_ens = 0.5 * pr_lin + 0.5 * pr_hgb
        pp_ens = 0.5 * pp_lin + 0.5 * pp_hgb

        drivers = _top_drivers(models["ridge"], X_latest, feature_cols, top_k=5)

        model_outputs = [
            ("base_ensemble_v1", pr_ens, pp_ens, artifact["oof_std_ens"]),
            ("challenger_linear_v1", pr_lin, pp_lin, artifact["oof_std_lin"]),
        ]

        for mver, pred_ret, prob_up, std_band in model_outputs:
            role = "champion" if mver == champion else ("challenger" if mver in challengers else "shadow")
            confidence = round(abs(prob_up - 0.5) * 200.0, 1)  # 0..100 scale
            forecasts.append(
                {
                    "forecast_for_date": forecast_for_date,
                    "as_of_date": as_of_date,
                    "symbol": sym,
                    "name": label,
                    "model_version": mver,
                    "role": role,
                    "last_close": round(last_close, 2) if last_close is not None else None,
                    "pred_direction": _direction_label(pred_ret, prob_up),
                    "prob_up": round(prob_up, 4),
                    "pred_return_pct": round(pred_ret, 3),
                    "pred_low_pct": round(pred_ret - 1.28 * std_band, 3),
                    "pred_high_pct": round(pred_ret + 1.28 * std_band, 3),
                    "confidence": confidence,
                    "top_drivers": drivers,
                }
            )

    return forecasts
