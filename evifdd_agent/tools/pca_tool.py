"""
Tool-1: PCA Fault Detection
Computes Hotelling T2 and SPE (Q) statistics for fault detection.
Control limits derived from chi-squared / F-distribution on normal training data.
"""

import numpy as np
from sklearn.decomposition import PCA
from scipy import stats
import pickle
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import PCA_N_COMPONENTS, PCA_ALPHA


class PCATool:
    """
    PCA-based statistical process control tool.

    Outputs
    -------
    t2_stat      : Hotelling T2 statistic for each sample
    spe_stat     : SPE (Q) statistic for each sample
    t2_limit     : T2 control limit at significance level alpha
    spe_limit    : SPE control limit at significance level alpha
    t2_exceeded  : bool, whether T2 > limit
    spe_exceeded : bool, whether SPE > limit
    fault_detected : bool, either statistic exceeds limit
    detection_confidence : float in [0,1], normalized combined statistic
    """

    def __init__(self, n_components: int = PCA_N_COMPONENTS, alpha: float = PCA_ALPHA):
        self.n_components = n_components
        self.alpha = alpha
        self.pca = PCA(n_components=n_components)
        self._fitted = False
        self.t2_limit = None
        self.spe_limit = None

    def fit(self, X_normal: np.ndarray) -> "PCATool":
        """Fit PCA on normal operating data only."""
        self.pca.fit(X_normal)
        self._fitted = True

        n, p = X_normal.shape
        a = self.n_components

        # T2 control limit (F-distribution based)
        f_alpha = stats.f.ppf(1 - self.alpha, a, n - a)
        self.t2_limit = (a * (n + 1) * (n - 1)) / (n * (n - a)) * f_alpha

        # SPE control limit (Jackson-Mudholkar approximation)
        eigenvalues = self.pca.explained_variance_
        residual_eigenvalues = np.var(X_normal - self.pca.inverse_transform(
            self.pca.transform(X_normal)), axis=0)

        theta1 = np.sum(residual_eigenvalues)
        theta2 = np.sum(residual_eigenvalues ** 2)
        theta3 = np.sum(residual_eigenvalues ** 3)

        h0 = 1.0 - (2 * theta1 * theta3) / (3 * theta2 ** 2)
        z_alpha = stats.norm.ppf(1 - self.alpha)

        c_alpha = (z_alpha * np.sqrt(2 * theta2 * h0 ** 2) / theta1
                   + 1 + theta2 * h0 * (h0 - 1) / theta1 ** 2)
        self.spe_limit = theta1 * (c_alpha ** (1.0 / h0))

        # Fallback in case of numerical issues
        if not np.isfinite(self.spe_limit) or self.spe_limit <= 0:
            spe_normal = self._compute_spe(X_normal)
            self.spe_limit = float(np.percentile(spe_normal, (1 - self.alpha) * 100))

        return self

    def _compute_t2(self, X: np.ndarray) -> np.ndarray:
        T = self.pca.transform(X)
        inv_lambda = 1.0 / (self.pca.explained_variance_ + 1e-10)
        return np.sum(T ** 2 * inv_lambda, axis=1)

    def _compute_spe(self, X: np.ndarray) -> np.ndarray:
        X_hat = self.pca.inverse_transform(self.pca.transform(X))
        return np.sum((X - X_hat) ** 2, axis=1)

    def detect(self, x: np.ndarray) -> dict:
        """
        Run fault detection on a single sample or window mean.
        x : shape (n_features,) or (window, n_features)
        """
        assert self._fitted, "PCATool must be fitted before calling detect()"

        if x.ndim == 2:
            x = x.mean(axis=0)    # aggregate window -> single vector

        x2d = x.reshape(1, -1)
        t2  = float(self._compute_t2(x2d)[0])
        spe = float(self._compute_spe(x2d)[0])

        t2_exceeded  = t2 > self.t2_limit
        spe_exceeded = spe > self.spe_limit
        fault_detected = t2_exceeded or spe_exceeded

        # Normalized confidence in [0,1]: how far above/below the limit
        t2_norm  = t2  / (self.t2_limit  + 1e-10)
        spe_norm = spe / (self.spe_limit + 1e-10)
        detection_confidence = float(np.clip((t2_norm + spe_norm) / 2, 0, 10) / 10)

        return {
            "tool": "pca",
            "t2_stat":   round(t2,  4),
            "spe_stat":  round(spe, 4),
            "t2_limit":  round(float(self.t2_limit),  4),
            "spe_limit": round(float(self.spe_limit), 4),
            "t2_exceeded":  bool(t2_exceeded),
            "spe_exceeded": bool(spe_exceeded),
            "fault_detected": bool(fault_detected),
            "detection_confidence": round(detection_confidence, 4),
        }

    def get_contributions(self, x: np.ndarray, n_top: int = 5) -> list[dict]:
        """Variable contribution to T2 for explainability."""
        if x.ndim == 2:
            x = x.mean(axis=0)
        T = self.pca.transform(x.reshape(1, -1))
        # Contribution of each original variable to T2
        P = self.pca.components_       # (n_components, n_features)
        inv_lambda = 1.0 / (self.pca.explained_variance_ + 1e-10)
        contrib = np.abs(x) * np.sum(P ** 2 * inv_lambda[:, None], axis=0)
        top_idx = np.argsort(contrib)[::-1][:n_top]
        return [{"var_index": int(i), "contribution": round(float(contrib[i]), 4)}
                for i in top_idx]

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "PCATool":
        with open(path, "rb") as f:
            return pickle.load(f)

