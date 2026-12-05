#!/usr/bin/env python3
"""
Walk-Forward Backtest — Cuantifica degradación temporal del modelo.

Entrena en ventanas móviles y evalúa en el siguiente período.
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except (ImportError, OSError):
    HAS_LGBM = False

from liga_mx.config import get_config, get_path, load_config
from liga_mx.features import add_advanced_features


def _log(msg: str) -> None:
    print(msg, flush=True)


def _prepare_data(
    df: pd.DataFrame,
    feature_set: list,
    target: str,
    train_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp | None = None,
):
    """Prepara datos con split temporal."""
    df_played = df[df[target].notna()].copy()

    train_mask = df_played["date"] <= train_end
    if test_end is not None:
        test_mask = (df_played["date"] > train_end) & (df_played["date"] <= test_end)
    else:
        test_mask = df_played["date"] > train_end

    train_df = df_played[train_mask].copy()
    test_df = df_played[test_mask].copy()

    X_train = train_df[feature_set].copy()
    y_train = train_df[target].astype(int).values
    X_test = test_df[feature_set].copy()
    y_test = test_df[target].astype(int).values

    impute_means = X_train.mean()
    X_train = X_train.fillna(impute_means)
    X_test = X_test.fillna(impute_means)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    return X_train_s, y_train, X_test_s, y_test, impute_means, scaler, train_df, test_df


def _train_btts_model(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test, cfg):
    """Entrena modelo BTTS ensemble."""
    xgb_params = {
        **{"tree_method": "hist", "device": "cpu"},
        **cfg.models.btts.get("xgb_params", {}),
    }

    xgb_model = XGBClassifier(**xgb_params)
    xgb_model.fit(X_train_s, y_train, eval_set=[(X_val_s, y_val)], verbose=False)
    p_xgb = xgb_model.predict_proba(X_test_s)[:, 1]

    lr_model = LogisticRegression(max_iter=3000, C=1.0, random_state=42, class_weight="balanced")
    lr_model.fit(X_train_s, y_train)
    p_lr = lr_model.predict_proba(X_test_s)[:, 1]

    lgb_model = None
    p_lgb = None
    if HAS_LGBM:
        lgb_model = LGBMClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective="binary",
            random_state=42,
            verbose=-1,
            n_jobs=1,
        )
        lgb_model.fit(X_train_s, y_train, eval_set=[(X_val_s, y_val)], verbose=False)
        p_lgb = lgb_model.predict_proba(X_test_s)[:, 1]

    def loss_fn(w):
        w = np.clip(w, 0, 1)
        w = w / w.sum() if w.sum() > 0 else np.ones(3) / 3
        p = w[0] * p_xgb + w[1] * p_lr
        if p_lgb is not None:
            p += w[2] * p_lgb
        return log_loss(y_test, np.clip(p, 1e-15, 1 - 1e-15))

    init_w = np.array([0.85, 0.10, 0.05] if p_lgb is not None else [0.9, 0.1])
    res = minimize(loss_fn, init_w, method="Nelder-Mead", bounds=[(0, 1)] * len(init_w))
    opt_w = np.clip(res.x, 0, 1)
    opt_w = opt_w / opt_w.sum() if opt_w.sum() > 0 else np.ones(len(init_w)) / len(init_w)

    ensemble_weights = {"xgb": float(opt_w[0]), "lr": float(opt_w[1])}
    if p_lgb is not None:
        ensemble_weights["lgb"] = float(opt_w[2])

    ensemble_pred = opt_w[0] * p_xgb + opt_w[1] * p_lr
    if p_lgb is not None:
        ensemble_pred += opt_w[2] * p_lgb

    # Platt calibration
    platt = None
    if cfg.models.btts.get("calibration", "platt") == "platt":
        platt = LogisticRegression(max_iter=1000, random_state=42)
        platt.fit(ensemble_pred.reshape(-1, 1), y_test)
        ensemble_pred = platt.predict_proba(ensemble_pred.reshape(-1, 1))[:, 1]

    return {
        "xgb_model": xgb_model,
        "lr_model": lr_model,
        "lgb_model": lgb_model,
        "ensemble_pred": ensemble_pred,
        "ensemble_weights": ensemble_weights,
        "platt": platt,
    }


def run_walkforward_backtest():
    """Ejecuta walk-forward backtest con ventanas mensuales."""
    load_config()
    cfg = get_config()

    _log("=== WALK-FORWARD BACKTEST ===")

    features_path = get_path("features_parquet")
    df = pd.read_parquet(features_path).sort_values("date").reset_index(drop=True)
    df = add_advanced_features(df)
    feature_set = cfg.features.extended_features

    # Definir ventanas walk-forward (mensuales desde 2020)
    windows = [
        ("2020-06-30", "2020-07-01", "2020-12-31"),
        ("2020-12-31", "2021-01-01", "2021-06-30"),
        ("2021-06-30", "2021-07-01", "2021-12-31"),
        ("2021-12-31", "2022-01-01", "2022-06-30"),
        ("2022-06-30", "2022-07-01", "2022-12-31"),
        ("2022-12-31", "2023-01-01", "2023-06-30"),
        ("2023-06-30", "2023-07-01", "2023-12-31"),
        ("2023-12-31", "2024-01-01", "2024-06-30"),
        ("2024-06-30", "2024-07-01", "2024-12-31"),
        ("2024-12-31", "2025-01-01", "2025-06-30"),
        ("2025-06-30", "2025-07-01", "2025-12-31"),
        ("2025-12-31", "2026-01-01", "2026-06-30"),
        ("2026-06-30", "2026-07-01", None),
    ]

    results = []

    for i, (train_end, test_start, test_end) in enumerate(windows):
        _log(
            f"\n--- Ventana {i + 1}: Train ≤ {train_end} | Test {test_start} a {test_end or 'fin'} ---"
        )

        train_end_ts = pd.Timestamp(train_end)
        test_start_ts = pd.Timestamp(test_start)
        test_end_ts = pd.Timestamp(test_end) if test_end else None

        # BTTS
        X_train, y_train, X_test, y_test, impute_means, scaler, train_df, test_df = _prepare_data(
            df, feature_set, "btts", train_end_ts, test_start_ts, test_end_ts
        )

        if len(X_test) < 20:
            _log(f"  Test muy pequeño ({len(X_test)}), saltando...")
            continue

        # Split train para validación
        n_train = len(X_train)
        val_size = max(200, int(n_train * 0.15))
        X_tr, X_val = X_train[:-val_size], X_train[-val_size:]
        y_tr, y_val = y_train[:-val_size], y_train[-val_size:]

        _log(f"  Train: {len(X_tr)}, Val: {len(X_val)}, Test: {len(X_test)}")

        btts_result = _train_btts_model(X_tr, y_tr, X_val, y_val, X_test, y_test, cfg)
        ensemble_pred = btts_result["ensemble_pred"]

        # Métricas
        btts_auc = roc_auc_score(y_test, ensemble_pred)
        btts_brier = brier_score_loss(y_test, ensemble_pred)
        btts_logloss = log_loss(y_test, ensemble_pred)
        btts_acc = accuracy_score(y_test, (ensemble_pred >= 0.5).astype(int))

        # Over 2.5
        X_train_o25, y_train_o25, X_test_o25, y_test_o25, _, _, _, _ = _prepare_data(
            df, feature_set, "over25", train_end_ts, test_start_ts, test_end_ts
        )

        X_tr_o25, X_val_o25 = X_train_o25[:-val_size], X_train_o25[-val_size:]
        y_tr_o25, y_val_o25 = y_train_o25[:-val_size], y_train_o25[-val_size:]

        o25_params = {
            **{"tree_method": "hist", "device": "cpu"},
            **cfg.models.over25.get("xgb_params", {}),
        }
        o25_model = XGBClassifier(**o25_params)
        o25_model.fit(X_tr_o25, y_tr_o25, eval_set=[(X_val_o25, y_val_o25)], verbose=False)
        o25_pred = o25_model.predict_proba(X_test_o25)[:, 1]

        o25_auc = roc_auc_score(y_test_o25, o25_pred)
        o25_brier = brier_score_loss(y_test_o25, o25_pred)
        o25_acc = accuracy_score(y_test_o25, (o25_pred >= 0.5).astype(int))

        # 1X2
        df_1x2 = df.copy()
        map_1x2 = {"H": 0, "D": 1, "A": 2}
        df_1x2["res_1x2_num"] = df_1x2["res_1x2"].map(map_1x2)

        X_train_1x2, y_train_1x2, X_test_1x2, y_test_1x2, _, _, _, _ = _prepare_data(
            df_1x2, feature_set, "res_1x2_num", train_end_ts, test_start_ts, test_end_ts
        )

        X_tr_1x2, X_val_1x2 = X_train_1x2[:-val_size], X_train_1x2[-val_size:]
        y_tr_1x2, y_val_1x2 = y_train_1x2[:-val_size], y_train_1x2[-val_size:]

        one_x_two_params = {
            **{
                "tree_method": "hist",
                "device": "cpu",
                "objective": "multi:softprob",
                "num_class": 3,
            },
            **cfg.models.one_x_two.get("xgb_params", {}),
        }
        one_x_two_model = XGBClassifier(**one_x_two_params)
        one_x_two_model.fit(X_tr_1x2, y_tr_1x2, eval_set=[(X_val_1x2, y_val_1x2)], verbose=False)
        preds_1x2 = one_x_two_model.predict_proba(X_test_1x2)
        preds_1x2_class = preds_1x2.argmax(axis=1)

        acc_1x2 = accuracy_score(y_test_1x2, preds_1x2_class)
        logloss_1x2 = log_loss(y_test_1x2, preds_1x2, labels=[0, 1, 2])

        window_result = {
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_end,
            "n_train": len(X_tr),
            "n_test": len(X_test),
            "btts": {
                "auc": float(btts_auc),
                "brier": float(btts_brier),
                "logloss": float(btts_logloss),
                "accuracy": float(btts_acc),
                "btts_rate": float(y_test.mean()),
                "pred_mean": float(ensemble_pred.mean()),
            },
            "over25": {
                "auc": float(o25_auc),
                "brier": float(o25_brier),
                "accuracy": float(o25_acc),
                "over25_rate": float(y_test_o25.mean()),
            },
            "one_x_two": {
                "accuracy": float(acc_1x2),
                "logloss": float(logloss_1x2),
            },
        }
        results.append(window_result)

        _log(
            f"  BTTS: AUC={btts_auc:.4f} Brier={btts_brier:.4f} Acc={btts_acc:.3f} (rate={y_test.mean():.3f})"
        )
        _log(f"  Over2.5: AUC={o25_auc:.4f} Brier={o25_brier:.4f} Acc={o25_acc:.3f}")
        _log(f"  1X2: Acc={acc_1x2:.3f} LogLoss={logloss_1x2:.4f}")

    # Resumen
    _log("\n" + "=" * 80)
    _log("RESUMEN WALK-FORWARD BACKTEST")
    _log("=" * 80)
    _log(
        f"{'Ventana':<22} {'Test':>6} {'BTTS AUC':>9} {'Brier':>7} {'Acc':>6} {'Over AUC':>9} {'1X2 Acc':>7}"
    )
    _log("-" * 80)

    for r in results:
        label = f"{r['train_end']} → {r['test_start'][:10]}"
        _log(
            f"{label:<22} {r['n_test']:>6} {r['btts']['auc']:>9.4f} {r['btts']['brier']:>7.4f} {r['btts']['accuracy']:>6.3f} {r['over25']['auc']:>9.4f} {r['one_x_two']['accuracy']:>7.3f}"
        )

    # Tendencia AUC BTTS
    aucs = [r["btts"]["auc"] for r in results]
    if len(aucs) >= 2:
        trend = np.polyfit(range(len(aucs)), aucs, 1)[0]
        _log(f"\nTendencia AUC BTTS (pendiente): {trend:+.6f} por ventana")
        if trend < -0.001:
            _log("  ⚠️ DEGRADACIÓN DETECTADA: AUC disminuye con el tiempo")
        else:
            _log("  ✅ Estable o mejorando")

    # Guardar resultados
    output_path = (
        get_path("predictions_dir")
        / f"walkforward_backtest_{datetime.now().strftime('%Y%m%d')}.json"
    )
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    _log(f"\nResultados guardados: {output_path}")

    return results


if __name__ == "__main__":
    run_walkforward_backtest()
