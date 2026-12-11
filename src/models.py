"""Unsupervised anomaly ensemble (Isolation Forest + LOF + autoencoder) and risk aggregation."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler

from . import config


class AnomalyEnsemble:
    """Each detector is fitted on the baseline period; scores are turned into percentiles of the
    baseline score distribution and averaged (robust to different score scales)."""

    def __init__(self, contamination: float = 0.01):
        self.scaler = RobustScaler(quantile_range=(5, 95))
        self.iforest = IsolationForest(n_estimators=300, contamination=contamination, random_state=config.RANDOM_STATE)
        self.lof = LocalOutlierFactor(n_neighbors=35, novelty=True, contamination=contamination)
        self.ae = MLPRegressor(hidden_layer_sizes=(32, 8, 32), max_iter=300, early_stopping=True,
                               random_state=config.RANDOM_STATE)
        self.ref_: dict[str, np.ndarray] = {}

    def _t(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.scaler.transform(np.log1p(X.clip(lower=0).to_numpy(float))), -10, 10)

    def _raw(self, Z: np.ndarray) -> dict[str, np.ndarray]:
        return {"iforest": -self.iforest.score_samples(Z), "lof": -self.lof.score_samples(Z),
                "autoencoder": ((self.ae.predict(Z) - Z) ** 2).mean(axis=1)}

    def fit(self, X_baseline: pd.DataFrame) -> "AnomalyEnsemble":
        self.scaler.fit(np.log1p(X_baseline.clip(lower=0).to_numpy(float)))
        Z = self._t(X_baseline)
        self.iforest.fit(Z)
        self.lof.fit(Z)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.ae.fit(Z, Z)
        self.ref_ = {k: np.sort(v) for k, v in self._raw(Z).items()}
        return self

    def score(self, X: pd.DataFrame) -> pd.DataFrame:
        raw = self._raw(self._t(X))
        out = pd.DataFrame({k: np.searchsorted(self.ref_[k], v) / len(self.ref_[k]) for k, v in raw.items()})
        out["ensemble"] = out.mean(axis=1)
        return out


def risk_scores(df: pd.DataFrame, score_col: str = "ensemble", halflife: float = config.RISK_HALFLIFE_DAYS) -> pd.Series:
    """User risk = exponentially decayed sum of 'excess' daily anomaly (only the top 5% of days add risk)."""
    excess = ((df[score_col] - 0.95).clip(lower=0) * 20) ** 2        # 0 for normal days, up to 1 for extreme days
    alpha = 1 - 0.5 ** (1 / halflife)
    return excess.groupby(df["user"]).transform(lambda s: s.ewm(alpha=alpha, adjust=False).mean() / alpha)


def rule_boosts(df: pd.DataFrame) -> pd.Series:
    """High-confidence rules that add risk on top of the models."""
    first_usb = (df["n_usb"] > 0) & (df["n_usb_z"] >= 5)
    boost = 0.5 * (first_usb & (df["n_files_to_usb"] >= 10)) + 0.5 * (df["n_leak_hack"] > 0) \
        + 0.3 * (df["max_recipients"] >= 25) + 0.3 * ((df["n_other_pcs"] > 0) & (df["n_usb"] > 0))
    return boost.astype(float)
