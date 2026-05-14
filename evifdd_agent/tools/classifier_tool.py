"""
Tool-3: Fault Classifier (XGBoost / LightGBM)
Multi-class classification: IDV(0)=normal, IDV(1)~IDV(21)=faults.
Returns fault class probabilities and top-1 prediction.
"""

import numpy as np
import pickle
import os
import sys
from typing import Literal

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import (
    CLASSIFIER_TYPE, CLASSIFIER_RANDOM_STATE,
    TEP_N_FAULTS, TEP_FAULT_DESCRIPTIONS, TEP_VARIABLE_NAMES
)


class ClassifierTool:
    """
    Multi-class fault classifier wrapper.
    Supports XGBoost and LightGBM backends.
    """

    def __init__(self, classifier_type: str = CLASSIFIER_TYPE):
        self.classifier_type = classifier_type
        self.model = None
        self._fitted = False
        self._classes = list(range(TEP_N_FAULTS + 1))   # 0..21

    def _build_model(self):
        if self.classifier_type == "xgboost":
            from xgboost import XGBClassifier
            return XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                use_label_encoder=False,
                eval_metric="mlogloss",
                random_state=CLASSIFIER_RANDOM_STATE,
                n_jobs=-1,
                verbosity=0,
            )
        elif self.classifier_type == "lightgbm":
            from lightgbm import LGBMClassifier
            return LGBMClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=CLASSIFIER_RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
            )
        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "ClassifierTool":
        self.model = self._build_model()
        self.model.fit(X_train, y_train)
        self._fitted = True
        print(f"  [Classifier] {self.classifier_type} trained on {len(X_train)} samples")
        return self

    def predict(self, x: np.ndarray, top_k_classes: int = 3) -> dict:
        """
        Classify a single sample or window.
        x : (n_features,) or (window, n_features)

        Returns
        -------
        dict with:
          fault_class    : int,  top-1 predicted fault ID
          fault_label    : str,  fault description
          fault_confidence : float, probability of top-1
          top_k_predictions : list of {class, label, probability}
        """
        assert self._fitted, "ClassifierTool must be fitted first"

        if x.ndim == 2:
            x = x.mean(axis=0)

        proba = self.model.predict_proba(x.reshape(1, -1))[0]
        top_idx = np.argsort(proba)[::-1][:top_k_classes]

        fault_class = int(top_idx[0])
        fault_confidence = float(proba[top_idx[0]])

        top_k = [
            {
                "class":       int(i),
                "label":       TEP_FAULT_DESCRIPTIONS.get(int(i), f"IDV({i})"),
                "probability": round(float(proba[i]), 4),
            }
            for i in top_idx
        ]

        return {
            "tool": "classifier",
            "classifier_type": self.classifier_type,
            "fault_class":     fault_class,
            "fault_label":     TEP_FAULT_DESCRIPTIONS.get(fault_class, f"IDV({fault_class})"),
            "fault_confidence": round(fault_confidence, 4),
            "top_k_predictions": top_k,
        }

    def get_feature_importances(self, top_k: int = 10) -> list[dict]:
        """Return top-k important features by gain."""
        assert self._fitted
        if self.classifier_type == "xgboost":
            importances = self.model.feature_importances_
        else:
            importances = self.model.feature_importances_

        top_idx = np.argsort(importances)[::-1][:top_k]
        return [
            {
                "var_index": int(i),
                "var_name":  TEP_VARIABLE_NAMES[i] if i < len(TEP_VARIABLE_NAMES) else f"X{i}",
                "importance": round(float(importances[i]), 6),
            }
            for i in top_idx
        ]

    def score(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        from sklearn.metrics import accuracy_score, f1_score
        y_pred = self.model.predict(X_test)
        return {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        }

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "ClassifierTool":
        with open(path, "rb") as f:
            return pickle.load(f)

