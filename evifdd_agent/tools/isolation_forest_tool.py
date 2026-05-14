"""
Tool-2: Isolation Forest Anomaly Scorer
Returns anomaly score in [0,1] where higher = more anomalous.
"""

import numpy as np
from sklearn.ensemble import IsolationForest
import pickle
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import IF_CONTAMINATION, IF_N_ESTIMATORS, IF_RANDOM_STATE


class IsolationForestTool:
    """
    Isolation Forest anomaly detector.
    Trained on normal data only; scores anomalous samples with higher values.
    """

    def __init__(
        self,
        n_estimators: int = IF_N_ESTIMATORS,
        contamination: float = IF_CONTAMINATION,
        random_state: int = IF_RANDOM_STATE,
    ):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self._fitted = False
        self._score_min = None
        self._score_max = None

    def fit(self, X_normal: np.ndarray) -> "IsolationForestTool":
        self.model.fit(X_normal)
        self._fitted = True
        # Calibrate score range on normal data
        raw_scores = self.model.score_samples(X_normal)
        self._score_min = float(raw_scores.min())
        self._score_max = float(raw_scores.max())
        return self

    def _normalize(self, raw_score: float) -> float:
        """Map raw IF score (negative, lower=worse) to [0,1] where 1=most anomalous."""
        rng = self._score_max - self._score_min
        if rng < 1e-10:
            return 0.0
        normalized = (raw_score - self._score_min) / rng   # 0=worst, 1=best
        return float(np.clip(1.0 - normalized, 0.0, 1.0))  # invert

    def score(self, x: np.ndarray) -> dict:
        """
        Compute anomaly score for a single sample or window.
        x : (n_features,) or (window, n_features)
        """
        assert self._fitted, "IsolationForestTool must be fitted first"

        if x.ndim == 2:
            x = x.mean(axis=0)

        raw = float(self.model.score_samples(x.reshape(1, -1))[0])
        anomaly_score = self._normalize(raw)
        is_anomaly    = self.model.predict(x.reshape(1, -1))[0] == -1

        return {
            "tool": "isolation_forest",
            "raw_score":    round(raw, 6),
            "anomaly_score": round(anomaly_score, 4),   # key field for Evidence Schema
            "is_anomaly":   bool(is_anomaly),
            "threshold":    "contamination={}".format(IF_CONTAMINATION),
        }

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "IsolationForestTool":
        with open(path, "rb") as f:
            return pickle.load(f)

