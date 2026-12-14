"""BTTS ensemble with leakage-free temporal training and unified inference."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except (ImportError, OSError):
    HAS_LGBM = False

from liga_mx.config import get_config, get_path
from liga_mx.features import add_advanced_features
from liga_mx.models.base import ModelBase, ModelBundle, date_prefix_mask
from liga_mx.models.benter import BenterModel


class BTTSModel(ModelBase):
    """Ensemble of XGBoost, logistic regression, LightGBM, and Benter."""

    def __init__(self) -> None:
        cfg = get_config()
        super().__init__(
            name="btts",
            target="btts",
            feature_set=cfg.features.extended_features,
            config=cfg.models.btts,
        )
        self.ensemble_weights = cfg.models.btts.get(
            "ensemble_weights", {"xgb": 0.70, "lr": 0.10, "lgb": 0.05, "benter": 0.15}
        )
        self.calibration = cfg.models.btts.get("calibration", "platt")
        self.training_window_seasons = cfg.models.btts.get("training_window_seasons", 3)
        self._lr_model: LogisticRegression | None = None
        self._lgb_model: Any = None
        self._benter_model: BenterModel | None = None
        self._platt: LogisticRegression | None = None
        self._imputer: SimpleImputer | None = None
        self._xgb_params = {"tree_method": "hist", "device": "cpu"}

    def _prepare_data(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.Series]:
        """Apply the season window and create an untouched temporal holdout."""
        if self.training_window_seasons and self.training_window_seasons > 0:
            season_col = "Season" if "Season" in df.columns else "season"
            seasons = sorted(df[season_col].dropna().astype(str).unique())
            if len(seasons) > self.training_window_seasons:
                recent = seasons[-self.training_window_seasons :]
                _log(f"Training window: last {len(recent)} seasons ({recent[0]}-{recent[-1]})")
                df = df[df[season_col].astype(str).isin(recent)].copy()
                _log(f"Filtered to {len(df)} matches in training window")

        pool = df[df[self.target].notna()].copy()
        dates = pd.to_datetime(pool["date"]).dt.normalize()
        if self.training_window_seasons and self.training_window_seasons > 0:
            n_train = int(len(pool) * 0.8)
            is_test = ~date_prefix_mask(pool, n_train, remaining_dates=1)
            _log(f"Adaptive holdout: development={(~is_test).sum()}, test={is_test.sum()}")
        else:
            cut = pd.Timestamp(self.bundle.train_cut)
            is_test = dates >= cut.normalize()

        development = pool.loc[~is_test]
        test = pool.loc[is_test]
        if development.empty or test.empty:
            raise ValueError("Temporal split produced an empty development or test partition")
        if dates.loc[test.index].min() <= dates.loc[development.index].max():
            raise ValueError("Temporal partitions overlap")

        return (
            development[self.feature_set].copy(),
            development[self.target].astype(int).to_numpy(),
            test[self.feature_set].copy(),
            test[self.target].astype(int).to_numpy(),
            pool,
            is_test,
        )

    def train(self, features_path: Path | None = None) -> dict[str, float]:
        """Train on fit rows, tune on validation, calibrate separately, test once."""
        if features_path is None:
            features_path = get_path("features_parquet")
        features_path = Path(features_path)
        _log(f"Loading features from {features_path}")
        df = pd.read_parquet(features_path).sort_values("date").reset_index(drop=True)
        df = add_advanced_features(df)
        _, _, _, y_test, pool, is_test = self._prepare_data(df)

        development_pool = pool.loc[~is_test].copy()
        test_pool = pool.loc[is_test].copy()
        n_development = len(development_pool)
        validation_size = max(30, int(n_development * 0.15))
        calibration_size = max(30, int(n_development * 0.15))
        n_fit = n_development - validation_size - calibration_size
        if n_fit < 30:
            raise ValueError("Not enough rows for fit/validation/calibration/test partitions")

        fit_mask = date_prefix_mask(development_pool, n_fit, remaining_dates=2)
        fit_pool = development_pool.loc[fit_mask]
        remaining_pool = development_pool.loc[~fit_mask]
        validation_mask = date_prefix_mask(remaining_pool, validation_size, remaining_dates=1)
        validation_pool = remaining_pool.loc[validation_mask]
        calibration_pool = remaining_pool.loc[~validation_mask]
        y_fit = fit_pool[self.target].astype(int).to_numpy()
        y_validation = validation_pool[self.target].astype(int).to_numpy()
        y_calibration = calibration_pool[self.target].astype(int).to_numpy()
        validation_start = pd.Timestamp(validation_pool["date"].iloc[0])
        _log(
            f"Partitions: fit={len(fit_pool)}, validation={len(validation_pool)}, "
            f"calibration={len(calibration_pool)}, test={len(test_pool)}"
        )

        # Preprocessing is learned from fit rows only.
        self._means = fit_pool[self.feature_set].mean()
        self.bundle.impute_means = self._means.to_dict()
        X_fit = fit_pool[self.feature_set].fillna(self._means)
        X_validation = validation_pool[self.feature_set].fillna(self._means)
        self._scaler.fit(X_fit)
        self.bundle.scaler = self._scaler
        X_fit_s = self._scaler.transform(X_fit)
        X_validation_s = self._scaler.transform(X_validation)

        _log("Training XGBoost...")
        xgb_params = {**self._xgb_params, **self.config.get("xgb_params", {})}
        self.model = XGBClassifier(**xgb_params)
        self.model.fit(X_fit_s, y_fit, eval_set=[(X_validation_s, y_validation)], verbose=False)

        _log("Training LogisticRegression...")
        self._imputer = SimpleImputer(strategy="mean")
        X_fit_lr = self._imputer.fit_transform(X_fit_s)
        self._lr_model = LogisticRegression(
            max_iter=3000, C=1.0, random_state=42, class_weight="balanced"
        )
        self._lr_model.fit(X_fit_lr, y_fit)

        self._lgb_model = None
        if HAS_LGBM:
            _log("Training LightGBM...")
            self._lgb_model = LGBMClassifier(
                n_estimators=500,
                max_depth=4,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=20,
                reg_alpha=0.1,
                reg_lambda=1.0,
                objective="binary",
                metric="logloss",
                random_state=42,
                n_jobs=2,
                verbosity=-1,
            )
            self._lgb_model.fit(X_fit_s, y_fit)

        _log(f"Training Benter with train_end={validation_start.date()}...")
        self._benter_model = BenterModel()
        self._benter_model.fit(features_path, train_end=validation_start)
        self._benter_model.save(get_path("data_dir") / "models" / "benter_model.pkl")

        # Only validation predictions optimize ensemble weights.
        validation_components = self._component_predictions(validation_pool)
        model_names = list(validation_components)
        validation_predictions = np.column_stack(
            [validation_components[name] for name in model_names]
        )

        def weight_loss(weights: np.ndarray) -> float:
            normalized = np.maximum(weights, 0.1)
            normalized = normalized / normalized.sum()
            probability = (validation_predictions * normalized).sum(axis=1)
            brier = brier_score_loss(y_validation, probability)
            try:
                auc = roc_auc_score(y_validation, probability)
            except ValueError:
                auc = 0.5
            return float(brier + 0.1 * max(0.0, 0.52 - auc) * 10)

        initial = np.array([float(self.ensemble_weights.get(name, 1.0)) for name in model_names])
        initial = initial / initial.sum()
        minimum_weight = min(0.1, 1.0 / len(model_names))
        result = minimize(
            weight_loss,
            initial,
            method="SLSQP",
            bounds=[(minimum_weight, 1.0)] * len(model_names),
            constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
            options={"maxiter": 1000},
        )
        best = np.maximum(np.asarray(result.x, dtype=float), minimum_weight)
        best = best / best.sum()
        self.bundle.ensemble_weights = {
            name: float(weight) for name, weight in zip(model_names, best, strict=True)
        }
        _log(f"Validation-optimized weights: {self.bundle.ensemble_weights}")

        # Platt uses a different temporal partition from weight optimization.
        self._platt = None
        if self.calibration == "platt":
            calibration_components = self._component_predictions(calibration_pool)
            p_calibration = self._blend_components(calibration_components)
            if p_calibration.std() > 0.01 and len(np.unique(y_calibration)) == 2:
                self._platt = LogisticRegression(max_iter=1000)
                self._platt.fit(p_calibration.reshape(-1, 1), y_calibration)
                _log("Platt calibration fitted on calibration partition")
            else:
                _log("Skipping Platt: insufficient prediction variance or class diversity")

        # Evaluate the final holdout once through the production inference path.
        test_components = self._component_predictions(test_pool)
        p_ensemble = self.predict_proba(test_pool)
        results = {}
        for name, probability in {**test_components, "ensemble": p_ensemble}.items():
            results[name] = {
                "auc": float(roc_auc_score(y_test, probability)),
                "brier": float(brier_score_loss(y_test, probability)),
                "logloss": float(log_loss(y_test, probability, labels=[0, 1])),
                "acc": float(accuracy_score(y_test, (probability >= 0.5).astype(int))),
            }

        importance = pd.Series(self.model.feature_importances_, index=self.feature_set).sort_values(
            ascending=False
        )
        _log(f"Top 20 features:\n{importance.head(20).round(4).to_string()}")
        self.bundle.metrics = {
            "test_brier": results["ensemble"]["brier"],
            "test_auc": results["ensemble"]["auc"],
            "test_logloss": results["ensemble"]["logloss"],
            "test_acc": results["ensemble"]["acc"],
        }
        self.bundle.version = self.config.get("version", "v3_improved")
        self.bundle.train_cut = str(pd.Timestamp(test_pool["date"].min()).date())

        test_out = test_pool[["date", "home", "away", "btts"]].copy()
        for name, probability in {**test_components, "ensemble": p_ensemble}.items():
            test_out[f"p_{name}"] = np.round(probability, 4)
        if {"lam_h", "lam_a"}.issubset(test_pool.columns):
            mask = test_pool["lam_h"].notna() & test_pool["lam_a"].notna()
            p_poisson = np.full(len(test_pool), np.nan)
            p_poisson[mask.to_numpy()] = (1 - poisson.pmf(0, test_pool.loc[mask, "lam_h"])) * (
                1 - poisson.pmf(0, test_pool.loc[mask, "lam_a"])
            )
            test_out["p_poisson"] = np.round(p_poisson, 4)

        test_path = get_path("data_dir") / "btts_test_predictions_v3.parquet"
        test_out.to_parquet(test_path, index=False)
        _log(f"Test predictions saved: {test_path}")
        for name, metrics in results.items():
            _log(
                f"  {name:10s} AUC={metrics['auc']:.4f} Brier={metrics['brier']:.4f} "
                f"LogLoss={metrics['logloss']:.4f} Acc={metrics['acc']:.3f}"
            )
        return self.bundle.metrics

    def _component_predictions(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return unweighted predictions for every available ensemble component."""
        features = X[list(self.feature_set)].fillna(pd.Series(self.bundle.impute_means))
        Xs = (
            self.bundle.scaler.transform(features)
            if self.bundle.scaler is not None
            else features.to_numpy()
        )
        predictions: dict[str, np.ndarray] = {}
        for name, component in (
            ("xgb", self.model),
            ("lr", self._lr_model),
            ("lgb", self._lgb_model),
        ):
            if component is None:
                continue
            component_X = self._imputer.transform(Xs) if name == "lr" and self._imputer else Xs
            predictions[name] = component.predict_proba(component_X)[:, 1]

        if self._benter_model is not None:
            if not {"home", "away"}.issubset(X.columns):
                raise ValueError("BTTS inference with Benter requires 'home' and 'away' columns")
            predictions["benter"] = np.array(
                [
                    self._benter_model.predict_btts(str(row.home), str(row.away))
                    for row in X[["home", "away"]].itertuples(index=False)
                ],
                dtype=float,
            )
        return predictions

    def _blend_components(
        self, components: dict[str, np.ndarray], weights: dict[str, float] | None = None
    ) -> np.ndarray:
        """Blend all configured components with normalized weights."""
        weights = weights or self.bundle.ensemble_weights or {}
        weight_sum = float(sum(max(0.0, weight) for weight in weights.values()))
        if weight_sum <= 0:
            raise RuntimeError("Ensemble weights are missing or invalid")

        blended = None
        for name, weight in weights.items():
            if weight <= 0:
                continue
            if name not in components:
                raise RuntimeError(f"Ensemble component {name!r} is missing; retrain the model")
            contribution = weight / weight_sum * components[name]
            blended = contribution if blended is None else blended + contribution
        if blended is None:
            raise RuntimeError("No positive ensemble weights configured")
        return blended

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict with every ensemble component and the saved calibration."""
        if self.model is None:
            raise RuntimeError("Model not trained or loaded")
        probability = self._blend_components(self._component_predictions(X))
        if self._platt is not None:
            probability = self._platt.predict_proba(probability.reshape(-1, 1))[:, 1]
        return np.clip(probability, 0.0, 1.0)

    def save(self, path: Path | None = None) -> Path:
        """Save the complete ensemble, including Benter and calibration."""
        if path is None:
            path = get_path("btts_model_v3")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle_data = {
            "xgb_model": self.model,
            "lr_model": self._lr_model,
            "lgb_model": self._lgb_model,
            "benter_model": self._benter_model,
            "ensemble_weights": self.bundle.ensemble_weights,
            "scaler": self.bundle.scaler,
            "features": self.bundle.features,
            "impute_means": self.bundle.impute_means,
            "train_cut": self.bundle.train_cut,
            "version": self.bundle.version,
            "metrics": self.bundle.metrics,
            "platt_calibration": self._platt,
            "lr_imputer": self._imputer,
        }
        with path.open("wb") as file:
            pickle.dump(bundle_data, file)
        _log(f"Saved BTTS ensemble to {path}")
        return path

    @classmethod
    def load(cls, path: Path) -> BTTSModel:
        """Restore a legacy v2 estimator or every full-ensemble inference artifact."""
        with Path(path).open("rb") as file:
            bundle = pickle.load(file)

        is_v2 = "model" in bundle and "xgb_model" not in bundle
        ensemble_weights = {"xgb": 1.0} if is_v2 else bundle["ensemble_weights"]
        instance = cls.__new__(cls)
        instance.name = "btts"
        instance.target = "btts"
        instance.feature_set = bundle["features"]
        instance.config = get_config().models.btts
        instance.ensemble_weights = ensemble_weights
        instance.calibration = get_config().models.btts.get("calibration", "platt")
        instance.training_window_seasons = instance.config.get("training_window_seasons", 3)
        instance.model = bundle["model"] if is_v2 else bundle["xgb_model"]
        instance._lr_model = None if is_v2 else bundle["lr_model"]
        instance._lgb_model = None if is_v2 else bundle["lgb_model"]
        instance._benter_model = bundle.get("benter_model")
        instance._platt = bundle.get("platt_calibration")
        instance._imputer = bundle.get("lr_imputer")
        instance.bundle = ModelBundle(
            features=bundle["features"],
            scaler=bundle.get("scaler"),
            impute_means=bundle.get("impute_means", bundle.get("means", {})),
            train_cut=bundle.get("train_cut", ""),
            version=bundle.get("version", "v2" if is_v2 else "v3_improved"),
            metrics=bundle.get("metrics", {}),
            ensemble_weights=ensemble_weights,
        )
        return instance


def _log(msg: str) -> None:
    print(msg, flush=True)


__all__ = ["BTTSModel"]
