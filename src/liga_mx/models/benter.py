"""Benter-style Poisson-Dixon-Coles Model for Liga MX.

Implementation based on Bill Benter's horse racing approach adapted to soccer:
- Poisson goals with attack/defense parameters per team
- Dixon-Coles adjustment for low-scoring draws (0-0, 1-0, 0-1, 1-1)
- Exponential time decay (recent matches weighted more)
- Home advantage parameter
- Ridge regularization for stability
- Kelly criterion for bet sizing
"""

from __future__ import annotations

import math
import pickle
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from liga_mx.config import get_config, get_path
from liga_mx.models.base import ModelBase, ModelBundle


class BenterModel(ModelBase):
    """Bill Benter-inspired Poisson-Dixon-Coles model for soccer."""

    def __init__(
        self,
        half_life_days: float = 365.0,
        dc_rho: float = 0.13,
        ridge_lambda: float = 0.1,
        home_advantage_init: float = 0.3,
        max_goals: int = 6,
    ):
        cfg = get_config()
        model_config = dict(cfg.models.benter)
        model_config["train_cut_date"] = cfg.models.train_cut_date
        super().__init__(
            name="benter",
            target="btts",  # Primary target, but model predicts full score matrix
            feature_set=cfg.features.extended_features,
            config=model_config,
        )
        self.half_life = half_life_days
        self.rho = dc_rho
        self.ridge = ridge_lambda
        self.home_adv = home_advantage_init
        self.max_goals = max_goals
        self.max_iter = 3000

        self.teams: set[str] = set()
        self.team_to_idx: dict[str, int] = {}
        self.idx_to_team: dict[int, str] = {}
        self.n_teams = 0

        # Model parameters (log scale)
        self.attack: dict[str, float] = {}
        self.defense: dict[str, float] = {}
        self.fitted = False

        # Training metadata
        self._ref_date: datetime | None = None
        self._train_matches: list[dict] = []

    def _time_weight(self, match_date: datetime, ref_date: datetime) -> float:
        """Exponential time decay weight."""
        if match_date is None or ref_date is None:
            return 1.0
        days_diff = (ref_date - match_date).days
        if days_diff < 0:
            return 0.0
        return math.exp(-math.log(2) * days_diff / self.half_life)

    def _dixon_coles_tau(self, hg: int, ag: int, lambda_h: float, lambda_a: float) -> float:
        """Dixon-Coles adjustment for low scores (0-0, 1-0, 0-1, 1-1)."""
        if hg == 0 and ag == 0:
            return 1 - self.rho * lambda_h * lambda_a
        elif hg == 1 and ag == 0:
            return 1 + self.rho * lambda_a
        elif hg == 0 and ag == 1:
            return 1 + self.rho * lambda_h
        elif hg == 1 and ag == 1:
            return 1 - self.rho
        return 1.0

    def _poisson_log_likelihood(self, hg: int, ag: int, lambda_h: float, lambda_a: float) -> float:
        """Log-likelihood for a single match with Dixon-Coles adjustment."""
        tau = self._dixon_coles_tau(hg, ag, lambda_h, lambda_a)
        if tau <= 0:
            return -1e6
        return (
            hg * math.log(lambda_h) - lambda_h + ag * math.log(lambda_a) - lambda_a + math.log(tau)
        )

    def _expected_goals(self, home_team: str, away_team: str) -> tuple[float, float]:
        """Calculate expected goals for home and away teams."""
        att_h = self.attack.get(home_team, 0.0)
        def_h = self.defense.get(home_team, 0.0)
        att_a = self.attack.get(away_team, 0.0)
        def_a = self.defense.get(away_team, 0.0)

        lambda_h = math.exp(att_h - def_a + self.home_adv)
        lambda_a = math.exp(att_a - def_h)
        # Clip to reasonable range
        return min(max(lambda_h, 0.01), 10.0), min(max(lambda_a, 0.01), 10.0)

    def _prepare_matches(self, df: pd.DataFrame) -> list[dict]:
        """Convert features DataFrame to match list for training."""
        matches = []
        for _, row in df.iterrows():
            # Support both column naming conventions
            hs = row.get("hs") if "hs" in row else row.get("home_score")
            as_ = row.get("as_") if "as_" in row else row.get("away_score")
            home = row.get("home") if "home" in row else row.get("home_team")
            away = row.get("away") if "away" in row else row.get("away_team")

            if pd.isna(hs) or pd.isna(as_):
                continue
            matches.append(
                {
                    "date_parsed": pd.Timestamp(row["date"]),
                    "local": home,
                    "visitante": away,
                    "goles_local": int(hs),
                    "goles_visitante": int(as_),
                }
            )
        return matches

    def fit(
        self, features_path: Path | None = None, train_end: str | pd.Timestamp | None = None
    ) -> dict[str, float]:
        """Fit only on matches before the temporal cutoff and evaluate afterward."""
        if features_path is None:
            features_path = get_path("features_parquet")

        _log(f"Loading features from {features_path}")
        df = pd.read_parquet(features_path).sort_values("date").reset_index(drop=True)

        # Add advanced features to get home/away team names and scores
        from liga_mx.features import add_advanced_features

        df = add_advanced_features(df)

        all_matches = self._prepare_matches(df)
        if not all_matches:
            raise ValueError("No completed matches with scores found")

        cutoff = pd.Timestamp(train_end or self.config.get("train_cut_date", "2025-06-01"))
        self.config["train_cut_date"] = str(cutoff.date())
        self.bundle.train_cut = str(cutoff.date())
        matches = [m for m in all_matches if m["date_parsed"] < cutoff]
        test_matches = [m for m in all_matches if m["date_parsed"] >= cutoff]
        if not matches:
            raise ValueError(f"No completed matches before train_end={cutoff.date()}")

        # Reference date = last training match
        ref_date = max(m["date_parsed"] for m in matches)
        self._ref_date = ref_date
        self._train_matches = matches

        # Collect teams from the training period only
        for m in matches:
            self.teams.add(m["local"])
            self.teams.add(m["visitante"])

        self.team_to_idx = {t: i for i, t in enumerate(sorted(self.teams))}
        self.idx_to_team = {i: t for t, i in self.team_to_idx.items()}
        self.n_teams = len(self.teams)

        # Initialize parameters
        random.seed(42)
        for team in self.teams:
            self.attack[team] = random.uniform(-0.1, 0.1)
            self.defense[team] = random.uniform(-0.1, 0.1)

        _log(f"Fitting Benter model on {len(matches)} matches, {self.n_teams} teams...")
        _log(f"Reference date: {ref_date.date()}")

        # Gradient descent
        lr = 0.005
        tolerance = 1e-6

        -float("inf")

        for iteration in range(self.max_iter):
            grad_attack: defaultdict[str, float] = defaultdict(float)
            grad_defense: defaultdict[str, float] = defaultdict(float)
            grad_home = 0.0
            total_ll = 0.0
            total_weight = 0.0

            for m in matches:
                home = m["local"]
                away = m["visitante"]
                hg = m["goles_local"]
                ag = m["goles_visitante"]
                weight = self._time_weight(m["date_parsed"], ref_date)

                if weight == 0:
                    continue

                lambda_h, lambda_a = self._expected_goals(home, away)

                tau = self._dixon_coles_tau(hg, ag, lambda_h, lambda_a)
                if tau <= 0:
                    continue

                # Derivatives of log-likelihood w.r.t lambda_h, lambda_a
                d_ll_d_lambda_h = hg / lambda_h - 1
                d_ll_d_lambda_a = ag / lambda_a - 1

                # Dixon-Coles correction
                if hg == 0 and ag == 0:
                    d_ll_d_lambda_h += -self.rho * lambda_a / tau
                    d_ll_d_lambda_a += -self.rho * lambda_h / tau
                elif hg == 1 and ag == 0:
                    d_ll_d_lambda_a += self.rho / tau
                elif hg == 0 and ag == 1:
                    d_ll_d_lambda_h += self.rho / tau
                elif hg == 1 and ag == 1:
                    d_ll_d_lambda_h += self.rho / tau
                    d_ll_d_lambda_a += self.rho / tau

                # Chain rule: d_lambda/d_param = lambda
                d_ll_d_att_h = d_ll_d_lambda_h * lambda_h
                d_ll_d_def_a = d_ll_d_lambda_h * (-lambda_h)
                d_ll_d_att_a = d_ll_d_lambda_a * lambda_a
                d_ll_d_def_h = d_ll_d_lambda_a * (-lambda_a)
                d_ll_d_home = d_ll_d_lambda_h * lambda_h

                # Accumulate weighted gradients
                grad_attack[home] += weight * d_ll_d_att_h
                grad_defense[away] += weight * d_ll_d_def_a
                grad_attack[away] += weight * d_ll_d_att_a
                grad_defense[home] += weight * d_ll_d_def_h
                grad_home += weight * d_ll_d_home

                total_ll += weight * self._poisson_log_likelihood(hg, ag, lambda_h, lambda_a)
                total_weight += weight

            # Ridge regularization gradients
            for team in self.teams:
                grad_attack[team] -= self.ridge * self.attack[team]
                grad_defense[team] -= self.ridge * self.defense[team]

            # Gradient clipping
            max_grad = 1.0
            for team in self.teams:
                grad_attack[team] = max(min(grad_attack[team], max_grad), -max_grad)
                grad_defense[team] = max(min(grad_defense[team], max_grad), -max_grad)
            grad_home = max(min(grad_home, max_grad), -max_grad)

            # Update parameters
            max_change = 0.0
            for team in self.teams:
                self.attack[team] += lr * grad_attack[team]
                self.defense[team] += lr * grad_defense[team]
                max_change = max(
                    max_change, abs(lr * grad_attack[team]), abs(lr * grad_defense[team])
                )

            self.home_adv += lr * grad_home
            max_change = max(max_change, abs(lr * grad_home))

            # Clip parameters
            for team in self.teams:
                self.attack[team] = max(min(self.attack[team], 3.0), -3.0)
                self.defense[team] = max(min(self.defense[team], 3.0), -3.0)
            self.home_adv = max(min(self.home_adv, 2.0), -2.0)

            # Center parameters for identifiability
            avg_att = sum(self.attack.values()) / self.n_teams
            avg_def = sum(self.defense.values()) / self.n_teams
            for team in self.teams:
                self.attack[team] -= avg_att
                self.defense[team] -= avg_def

            # Learning rate decay
            if iteration > 500 and iteration % 500 == 0:
                lr *= 0.8

            # Check convergence
            if iteration % 200 == 0:
                _log(
                    f"  Iter {iteration}: LL={total_ll / total_weight:.4f}, "
                    f"home_adv={self.home_adv:.4f}, max_change={max_change:.6f}, lr={lr:.5f}"
                )

            if max_change < tolerance:
                _log(f"  Converged at iteration {iteration}")
                break

        self.fitted = True
        _log(
            f"\nModel fitted. Home advantage (log): {self.home_adv:.4f} -> multiplicative: {math.exp(self.home_adv):.4f}"
        )

        if test_matches:
            results = self._evaluate(test_matches)
            _log(f"Test set ({len(test_matches)} matches):")
            _log(f"  Accuracy: {results['accuracy']:.3f}")
            _log(f"  LogLoss: {results['avg_log_loss']:.4f}")
            _log(f"  Brier: {results['brier_score']:.4f}")
            _log(f"  AUC: {results.get('auc', 'N/A')}")
            return results

        return {}

    def _evaluate(self, matches: list[dict]) -> dict[str, float]:
        """Evaluate model on test matches."""
        correct = 0
        total = 0
        log_loss = 0.0
        brier_score = 0.0
        y_true = []
        y_prob = []

        for m in matches:
            pred = self.predict_match(m["local"], m["visitante"])

            hg = m["goles_local"]
            ag = m["goles_visitante"]
            if hg > ag:
                actual = "home"
            elif hg == ag:
                actual = "draw"
            else:
                actual = "away"

            predicted = max(["home", "draw", "away"], key=lambda x: pred[f"p_{x}"])

            if predicted == actual:
                correct += 1
            total += 1

            p_actual = pred[f"p_{actual}"]
            if p_actual > 0:
                log_loss -= math.log(p_actual)

            # Brier score (multiclass)
            for outcome in ["home", "draw", "away"]:
                pred_prob = pred[f"p_{outcome}"]
                actual_prob = 1.0 if outcome == actual else 0.0
                brier_score += (pred_prob - actual_prob) ** 2

            y_true.append({"home": 0, "draw": 1, "away": 2}[actual])
            y_prob.append([pred["p_home"], pred["p_draw"], pred["p_away"]])

        results = {
            "matches": total,
            "accuracy": correct / total if total > 0 else 0,
            "avg_log_loss": log_loss / total if total > 0 else 0,
            "brier_score": brier_score / (3 * total) if total > 0 else 0,
        }

        # AUC (one-vs-rest for each class)
        try:
            from sklearn.metrics import roc_auc_score

            y_true_arr = np.array(y_true)
            y_prob_arr = np.array(y_prob)
            auc_scores = []
            for i in range(3):
                y_binary = (y_true_arr == i).astype(int)
                if len(np.unique(y_binary)) > 1:
                    auc_scores.append(roc_auc_score(y_binary, y_prob_arr[:, i]))
            if auc_scores:
                results["auc"] = float(np.mean(auc_scores))
        except Exception:
            pass

        return results

    def predict_match(self, home_team: str, away_team: str, max_goals: int | None = None) -> dict:
        """Predict match outcome probabilities with full score matrix."""
        if not self.fitted:
            raise ValueError("Model not fitted yet")

        if max_goals is None:
            max_goals = self.max_goals

        lambda_h, lambda_a = self._expected_goals(home_team, away_team)

        # Probability matrix
        prob_matrix = [[0.0 for _ in range(max_goals + 1)] for _ in range(max_goals + 1)]

        for hg in range(max_goals + 1):
            for ag in range(max_goals + 1):
                # Poisson probabilities
                p_h = math.exp(-lambda_h) * (lambda_h**hg) / math.factorial(hg)
                p_a = math.exp(-lambda_a) * (lambda_a**ag) / math.factorial(ag)

                # Dixon-Coles adjustment
                tau = self._dixon_coles_tau(hg, ag, lambda_h, lambda_a)
                prob_matrix[hg][ag] = p_h * p_a * tau

        # Renormalize
        total = sum(sum(row) for row in prob_matrix)
        for hg in range(max_goals + 1):
            for ag in range(max_goals + 1):
                prob_matrix[hg][ag] /= total

        # Outcome probabilities
        p_home = sum(
            prob_matrix[hg][ag]
            for hg in range(max_goals + 1)
            for ag in range(max_goals + 1)
            if hg > ag
        )
        p_draw = sum(
            prob_matrix[hg][ag]
            for hg in range(max_goals + 1)
            for ag in range(max_goals + 1)
            if hg == ag
        )
        p_away = sum(
            prob_matrix[hg][ag]
            for hg in range(max_goals + 1)
            for ag in range(max_goals + 1)
            if hg < ag
        )

        # BTTS probability
        p_btts = sum(
            prob_matrix[hg][ag] for hg in range(1, max_goals + 1) for ag in range(1, max_goals + 1)
        )

        # Over 2.5
        p_over25 = sum(
            prob_matrix[hg][ag]
            for hg in range(max_goals + 1)
            for ag in range(max_goals + 1)
            if hg + ag > 2.5
        )

        # Most likely scores
        score_probs = []
        for hg in range(max_goals + 1):
            for ag in range(max_goals + 1):
                score_probs.append(((hg, ag), prob_matrix[hg][ag]))
        score_probs.sort(key=lambda x: x[1], reverse=True)

        return {
            "home_team": home_team,
            "away_team": away_team,
            "lambda_home": lambda_h,
            "lambda_away": lambda_a,
            "p_home": p_home,
            "p_draw": p_draw,
            "p_away": p_away,
            "p_btts": p_btts,
            "p_over25": p_over25,
            "fair_odds_home": 1 / p_home if p_home > 0 else 999,
            "fair_odds_draw": 1 / p_draw if p_draw > 0 else 999,
            "fair_odds_away": 1 / p_away if p_away > 0 else 999,
            "fair_odds_btts": 1 / p_btts if p_btts > 0 else 999,
            "fair_odds_over25": 1 / p_over25 if p_over25 > 0 else 999,
            "most_likely_scores": score_probs[:5],
            "score_matrix": prob_matrix,
        }

    def predict_btts(self, home_team: str, away_team: str) -> float:
        """Predict BTTS probability."""
        return float(self.predict_match(home_team, away_team)["p_btts"])

    def predict_over25(self, home_team: str, away_team: str) -> float:
        """Predict Over 2.5 probability."""
        return float(self.predict_match(home_team, away_team)["p_over25"])

    def predict_1x2(self, home_team: str, away_team: str) -> tuple[float, float, float]:
        """Predict 1X2 probabilities (home, draw, away)."""
        pred = self.predict_match(home_team, away_team)
        return float(pred["p_home"]), float(pred["p_draw"]), float(pred["p_away"])

    def kelly_stake(self, prob: float, odds: float, kelly_fraction: float = 0.25) -> float:
        """Kelly criterion stake (fraction of bankroll)."""
        if prob <= 0 or odds <= 1:
            return 0.0
        edge = prob * odds - 1
        if edge <= 0:
            return 0.0
        return kelly_fraction * edge / (odds - 1)

    def value_bets(
        self,
        home_team: str,
        away_team: str,
        book_odds: dict[str, float],
        kelly_fraction: float = 0.25,
    ) -> list[dict]:
        """Find value bets vs bookmaker odds."""
        pred = self.predict_match(home_team, away_team)
        value_bets = []

        for outcome, fair_key, book_key in [
            ("home", "fair_odds_home", "home"),
            ("draw", "fair_odds_draw", "draw"),
            ("away", "fair_odds_away", "away"),
            ("btts", "fair_odds_btts", "btts"),
            ("over25", "fair_odds_over25", "over25"),
        ]:
            fair = pred[fair_key]
            book = book_odds.get(book_key, 0)
            prob = pred[f"p_{outcome}"]

            if book > 0 and fair > 0:
                implied_prob = 1 / book
                value = prob - implied_prob
                kelly = self.kelly_stake(prob, book, kelly_fraction)

                if value > 0.01:  # At least 1% edge
                    value_bets.append(
                        {
                            "outcome": outcome,
                            "probability": prob,
                            "fair_odds": fair,
                            "book_odds": book,
                            "implied_prob": implied_prob,
                            "edge": value,
                            "kelly_stake": kelly,
                        }
                    )

        return value_bets

    def team_ratings(self) -> list[dict]:
        """Get team attack/defense ratings sorted by overall strength."""
        ratings: list[dict[str, Any]] = []
        for team in sorted(self.teams):
            att = self.attack[team]
            deff = self.defense[team]
            overall = att - deff
            ratings.append(
                {
                    "team": team,
                    "attack": att,
                    "defense": deff,
                    "overall": overall,
                    "exp_goals_for": math.exp(att),
                    "exp_goals_against": math.exp(deff),
                }
            )
        ratings.sort(key=lambda x: x["overall"], reverse=True)
        return ratings

    def save(self, path: Path | None = None) -> Path:
        """Save model bundle."""
        if path is None:
            path = get_path("data_dir") / "models" / "benter_model.pkl"

        path.parent.mkdir(parents=True, exist_ok=True)

        bundle_data = {
            "model_type": "BenterModel",
            "attack": self.attack,
            "defense": self.defense,
            "home_adv": self.home_adv,
            "half_life": self.half_life,
            "rho": self.rho,
            "ridge": self.ridge,
            "max_goals": self.max_goals,
            "teams": list(self.teams),
            "team_to_idx": self.team_to_idx,
            "ref_date": self._ref_date,
            "fitted": self.fitted,
            "feature_set": self.feature_set,
            "train_cut": self.config.get("train_cut_date", "2025-06-01"),
            "version": "v1_poisson_dc",
        }

        with open(path, "wb") as f:
            pickle.dump(bundle_data, f)

        _log(f"Saved Benter model to {path}")
        return path

    @classmethod
    def load(cls, path: Path) -> BenterModel:
        """Load model from disk."""
        with open(path, "rb") as f:
            bundle = pickle.load(f)

        instance = cls(
            half_life_days=bundle.get("half_life", 365.0),
            dc_rho=bundle.get("rho", 0.13),
            ridge_lambda=bundle.get("ridge", 0.1),
            home_advantage_init=bundle.get("home_adv", 0.3),
            max_goals=bundle.get("max_goals", 6),
        )

        instance.attack = bundle["attack"]
        instance.defense = bundle["defense"]
        instance.home_adv = bundle["home_adv"]
        instance.teams = set(bundle["teams"])
        instance.team_to_idx = bundle["team_to_idx"]
        instance.idx_to_team = {v: k for k, v in instance.team_to_idx.items()}
        instance.n_teams = len(instance.teams)
        instance._ref_date = bundle.get("ref_date")
        instance.fitted = bundle.get("fitted", True)
        instance.feature_set = bundle.get("feature_set", [])
        instance.config = {"train_cut_date": bundle.get("train_cut", "2025-06-01")}
        instance.bundle = ModelBundle(
            features=instance.feature_set,
            scaler=None,
            impute_means={},
            train_cut=bundle.get("train_cut", "2025-06-01"),
            version=bundle.get("version", "v1_poisson_dc"),
            metrics={},
        )
        return instance


def _log(msg: str) -> None:
    print(msg, flush=True)


__all__ = ["BenterModel"]
