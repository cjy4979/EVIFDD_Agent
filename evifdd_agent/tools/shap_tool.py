"""
Tool-4: SHAP Explainer
Computes SHAP values for XGBoost/LightGBM classifier outputs.
Returns top-k anomalous variables with their SHAP contributions.
This is the core evidence for Evidence Citation Schema.
"""

import numpy as np
import pickle
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import TEP_VARIABLE_NAMES, TEP_FAULT_DESCRIPTIONS


class SHAPTool:
    """
    SHAP-based variable attribution for fault classification.

    Requires a fitted ClassifierTool with a tree-based model backend.
    Uses TreeExplainer for efficiency on XGBoost/LightGBM.
    """

    def __init__(self):
        self.explainer = None
        self._fitted = False
        self._background = None

    def fit(self, classifier_tool, X_background: np.ndarray) -> "SHAPTool":
        """
        Build SHAP explainer from a trained classifier.

        Parameters
        ----------
        classifier_tool : ClassifierTool (must be fitted)
        X_background    : background dataset for explainer initialization
                          (use ~200 samples from normal training data)
        """
        import shap

        model = classifier_tool.model
        # Sample background (speed optimization)
        idx = np.random.choice(len(X_background), min(200, len(X_background)), replace=False)
        self._background = X_background[idx]

        try:
            # TreeExplainer: fastest, exact for tree models
            self.explainer = shap.TreeExplainer(model)
        except Exception:
            # Fallback to KernelExplainer
            self.explainer = shap.KernelExplainer(
                model.predict_proba,
                shap.sample(self._background, 50)
            )

        self._fitted = True
        print("  [SHAP] Explainer initialized")
        return self

    def explain(self, x: np.ndarray, fault_class: int, top_k: int = 5) -> dict:
        """
        Compute SHAP values for a sample, for the predicted fault class.

        Parameters
        ----------
        x          : (n_features,) or (window, n_features)
        fault_class: predicted fault class index (for class-specific SHAP)
        top_k      : number of top variables to return

        Returns
        -------
        dict with top_variables list - KEY field for Evidence Schema
        """
        assert self._fitted, "SHAPTool must be fitted first"
        import shap

        if x.ndim == 2:
            x = x.mean(axis=0)

        x2d = x.reshape(1, -1)

        # Compute SHAP values
        shap_values = self.explainer.shap_values(x2d)

        # Handle multi-output (list of arrays, one per class)
        if isinstance(shap_values, list):
            # shap_values[fault_class] : (1, n_features)
            sv = shap_values[fault_class][0] if fault_class < len(shap_values) else shap_values[0][0]
        elif shap_values.ndim == 3:
            # (1, n_features, n_classes)
            sv = shap_values[0, :, fault_class]
        else:
            sv = shap_values[0]

        abs_sv     = np.abs(sv)
        top_idx    = np.argsort(abs_sv)[::-1][:top_k]

        top_variables = [
            {
                "var_index": int(i),
                "var_name":  (TEP_VARIABLE_NAMES[i]
                              if i < len(TEP_VARIABLE_NAMES) else f"X{i}"),
                "shap_value":    round(float(sv[i]),     6),
                "abs_shap":      round(float(abs_sv[i]), 6),
                "direction":     "increase" if sv[i] > 0 else "decrease",
            }
            for i in top_idx
        ]

        return {
            "tool": "shap",
            "fault_class":   fault_class,
            "fault_label":   TEP_FAULT_DESCRIPTIONS.get(fault_class, f"IDV({fault_class})"),
            "top_variables": top_variables,   # KEY field for Evidence Schema
            "n_features":    int(len(sv)),
        }

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "SHAPTool":
        with open(path, "rb") as f:
            return pickle.load(f)

