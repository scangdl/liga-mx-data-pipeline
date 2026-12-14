"""1X2 Model (Match Result: Home/Draw/Away)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from liga_mx.config import get_config, get_path
from liga_mx.features import add_advanced_features
from liga_mx.models.base import ModelBase, ModelBundle, date_prefix_mask


class OneXTwoModel(ModelBase):
    """1X2 match result prediction model (multiclass)."""

    def __init__(self) -> None:
        cfg = get_config()
        model_config = dict(cfg.models.one_x_two)
        model_config["train_cut_date"] = cfg.models.train_cut_date
        super().__init__(
            name="1x2",
            target="res_1x2",
            feature_set=cfg.features.extended_features,
            config=model_config,
        )
        self.target_map = {"H": 0, "D": 1, "A": 2}
        self.inv_target_map = {v: k for k, v in self.target_map.items()}
        # Force CPU training to avoid CUDA driver issues
        self._xgb_params = {"tree_method": "hist", "device": "cpu"}

    def _prepare_data(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.Series]:
        """Override to handle multiclass target."""
        # Handle both old string format (H/D/A) and new int format (-1/0/1)
        _log(f"DEBUG: target={self.target}, df columns={list(df.columns)[:20]}...")
        _log(f"DEBUG: target in df={self.target in df.columns}")
        _log(
            f"DEBUG: target dtype={df[self.target].dtype if self.target in df.columns else 'MISSING'}"
        )
        _log(f"DEBUG: target notna count={df[self.target].notna().sum()}")
        _log(f"DEBUG: df.index={df.index[:5]}")
        _log(f"DEBUG: df[self.target].head()={df[self.target].head()}")

        mask = df[self.target].notna()
        _log(f"DEBUG: mask.sum()={mask.sum()}")
        _log(f"DEBUG: mask.dtype={mask.dtype}")
        _log(f"DEBUG: mask.head()={mask.head()}")

        pool = df[mask].copy()

        _log(f"DEBUG: pool shape={pool.shape}")

        # Check if target is already numeric
        if pool[self.target].dtype in ["int64", "int32", "float64", "Int64", "Int32"]:
            # Map -1/0/1 to 0/1/2 for XGBoost
            target_map_num = {-1: 2, 0: 1, 1: 0}  # A=2, D=1, H=0
            _log(f"DEBUG: mapping target with {target_map_num}")
            pool["y"] = pool[self.target].map(target_map_num)
            _log(f"DEBUG: after map y sample={pool['y'].head()}")
        else:
            # Old string format
            pool["y"] = pool[self.target].map(self.target_map)

        # Drop any rows where mapping failed
        _log(f"DEBUG: y notna count before drop={pool['y'].notna().sum()}")
        pool = pool[pool["y"].notna()].copy()
        pool["y"] = pool["y"].astype(int)

        # DEBUG
        _log(f"DEBUG: pool shape={pool.shape}, feature_set={self.feature_set}")
        _log(f"DEBUG: y value_counts={pool['y'].value_counts().to_dict()}")

        X = pool[self.feature_set].copy()
        y = pool["y"].values
        dates = pool["date"]

        cut = pd.Timestamp(self.bundle.train_cut)
        is_test = dates >= cut
        _log(f"DEBUG: is_test sum={is_test.sum()}, train={(~is_test).sum()}")

        X_train, y_train = X[~is_test], y[~is_test]
        X_test, y_test = X[is_test], y[is_test]
        _log(f"DEBUG: X_train shape={X_train.shape}, X_test shape={X_test.shape}")

        return (X_train, y_train, X_test, y_test, pool, is_test)

    def train(self, features_path: Path | None = None) -> dict[str, float]:
        """Train the 1X2 model."""
        if features_path is None:
            features_path = get_path("features_parquet")

        _log(f"Loading features from {features_path}")
        df = pd.read_parquet(features_path).sort_values("date").reset_index(drop=True)

        # Add advanced features
        _log("Adding advanced features...")
        df = add_advanced_features(df)

        # Split raw development rows before learning any preprocessing statistics.
        X_train, _, X_test, y_test, pool, is_test = self._prepare_data(df)
        validation_size = max(10, int(len(X_train) * 0.2))
        if len(X_train) - validation_size < 10:
            raise ValueError("Not enough training rows for a validation split")
        development_pool = pool.loc[~is_test]
        fit_mask = date_prefix_mask(
            development_pool, len(X_train) - validation_size, remaining_dates=1
        )
        fit_pool = development_pool.loc[fit_mask]
        validation_pool = development_pool.loc[~fit_mask]
        X_fit = fit_pool[self.feature_set]
        X_validation = validation_pool[self.feature_set]
        y_fit = fit_pool["y"].to_numpy()
        y_validation = validation_pool["y"].to_numpy()

        means = X_fit.mean()
        self._means = means
        self.bundle.impute_means = means.to_dict()
        X_fit = X_fit.fillna(means)
        X_validation = X_validation.fillna(means)
        X_test = X_test.fillna(means)
        X_fit_s = self._scaler.fit_transform(X_fit)
        X_validation_s = self._scaler.transform(X_validation)
        X_test_s = self._scaler.transform(X_test)
        self.bundle.scaler = self._scaler

        # Early stopping uses validation rows, never the final test.
        _log("Training XGBoost (multiclass)...")
        xgb_params = self.config.get("xgb_params", {}).copy()
        early_stopping = xgb_params.pop("early_stopping_rounds", 40)
        xgb_params = {**self._xgb_params, **xgb_params}
        xgb_model = XGBClassifier(
            early_stopping_rounds=early_stopping,
            **xgb_params,
        )
        xgb_model.fit(X_fit_s, y_fit, eval_set=[(X_validation_s, y_validation)], verbose=False)

        self.model = xgb_model

        # Evaluation
        from sklearn.metrics import accuracy_score, classification_report, log_loss

        p = xgb_model.predict_proba(X_test_s)
        pred = p.argmax(axis=1)

        results = {
            "accuracy": accuracy_score(y_test, pred),
            "logloss": log_loss(y_test, p, labels=[0, 1, 2]),
        }

        # Per-class metrics
        report = classification_report(
            y_test, pred, target_names=["H", "D", "A"], output_dict=True, zero_division=0
        )
        for cls in ["H", "D", "A"]:
            r = report[cls]
            results[f"{cls}_precision"] = r["precision"]
            results[f"{cls}_recall"] = r["recall"]
            results[f"{cls}_f1"] = r["f1-score"]

        # Baseline: implied odds (market)
        test_pool = pool[is_test].copy()
        # Would need implied odds - skip for now

        # Feature importance
        imp = pd.Series(xgb_model.feature_importances_, index=self.feature_set).sort_values(
            ascending=False
        )
        _log(f"Top 15 features:\n{imp.head(15).round(4).to_string()}")

        # Save metrics
        self.bundle.metrics = results
        self.bundle.version = self.config.get("version", "v1")

        # Save test predictions
        test_out = test_pool[["date", "home", "away", "res_1x2"]].copy()
        test_out["p_H"] = np.round(p[:, 0], 4)
        test_out["p_D"] = np.round(p[:, 1], 4)
        test_out["p_A"] = np.round(p[:, 2], 4)
        test_out["pred"] = pd.Series(pred).map(self.inv_target_map).values
        test_path = get_path("data_dir") / "test_predictions_1x2.parquet"
        test_out.to_parquet(test_path, index=False)
        _log(f"Test predictions saved: {test_path}")

        _log("Training complete!")
        _log(f"  Accuracy: {results['accuracy']:.3f}")
        _log(f"  LogLoss: {results['logloss']:.4f}")
        for cls in ["H", "D", "A"]:
            _log(
                f"  {cls}: P={results[f'{cls}_precision']:.3f} R={results[f'{cls}_recall']:.3f} F1={results[f'{cls}_f1']:.3f}"
            )

        return results

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict 1X2 probabilities [p_H, p_D, p_A]."""
        if self.model is None:
            raise RuntimeError("Model not trained or loaded")

        X = X[self.feature_set].fillna(pd.Series(self.bundle.impute_means))
        Xs = self.bundle.scaler.transform(X) if self.bundle.scaler is not None else X.values
        return self.model.predict_proba(Xs)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict 1X2 class (H/D/A)."""
        proba = self.predict_proba(X)
        return np.array([self.inv_target_map[i] for i in proba.argmax(axis=1)])

    def save(self, path: Path | None = None) -> Path:
        """Save model bundle."""
        if path is None:
            path = get_path("model_1x2")

        bundle_data = {
            "model": self.model,
            "scaler": self.bundle.scaler,
            "features": self.bundle.features,
            "impute_means": self.bundle.impute_means,
            "train_cut": self.bundle.train_cut,
            "version": self.bundle.version,
            "metrics": self.bundle.metrics,
            "target_map": self.target_map,
        }

        with open(path, "wb") as f:
            pickle.dump(bundle_data, f)

        _log(f"Saved 1X2 model to {path}")
        return path

    @classmethod
    def load(cls, path: Path) -> OneXTwoModel:
        """Load model from disk."""
        with open(path, "rb") as f:
            bundle = pickle.load(f)

        instance = cls.__new__(cls)
        instance.name = "1x2"
        instance.target = "res_1x2"
        instance.feature_set = bundle["features"]
        instance.config = get_config().models.one_x_two
        instance.target_map = bundle["target_map"]
        instance.inv_target_map = {v: k for k, v in instance.target_map.items()}

        instance.model = bundle["model"]
        instance.bundle = ModelBundle(
            features=bundle["features"],
            scaler=bundle["scaler"],
            impute_means=bundle["impute_means"],
            train_cut=bundle["train_cut"],
            version=bundle["version"],
            metrics=bundle["metrics"],
        )
        return instance


def _log(msg: str) -> None:
    print(msg, flush=True)


__all__ = ["OneXTwoModel"]
