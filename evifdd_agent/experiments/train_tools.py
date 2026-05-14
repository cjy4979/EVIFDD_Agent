"""
Train and save all ML tools (PCA, IF, Classifier, SHAP).
Run this ONCE before experiments. Takes ~5-10 minutes.

Usage:
  python -m evifdd_agent.experiments.train_tools
"""

import os
import sys
import pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from evifdd_agent.data.tep_loader import load_tep
from evifdd_agent.tools import PCATool, IsolationForestTool, ClassifierTool, SHAPTool
from evifdd_agent.tools.rag_tool import RAGTool
import pickle
from evifdd_agent.config import RESULTS_DIR, RANDOM_SEED

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


def train_and_save():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("EviFDD-Agent - Tool Training")
    print("=" * 60)

    print("\n[1/5] Loading TEP dataset...")
    X_train, y_train, X_test, y_test, scaler = load_tep()

    # Separate normal training data (for PCA and IF fitting)
    normal_mask = y_train == 0
    X_normal_train = X_train[normal_mask]
    print(f"  Normal training samples: {X_normal_train.shape[0]}")

    # Save data splits for experiment reference
    np.save(os.path.join(MODELS_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(MODELS_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(MODELS_DIR, "X_test.npy"),  X_test)
    np.save(os.path.join(MODELS_DIR, "y_test.npy"),  y_test)
    print("  Data saved.")

    print("\n[2/5] Training PCA tool...")
    pca_tool = PCATool()
    pca_tool.fit(X_normal_train)
    pca_tool.save(os.path.join(MODELS_DIR, "pca_tool.pkl"))
    # Verify
    det = pca_tool.detect(X_test[960])   # First test sample of IDV(1)
    print(f"  PCA test: T2={det['t2_stat']:.3f} (limit={det['t2_limit']:.3f}), "
          f"fault_detected={det['fault_detected']}")

    print("\n[3/5] Training Isolation Forest...")
    if_tool = IsolationForestTool()
    if_tool.fit(X_normal_train)
    if_tool.save(os.path.join(MODELS_DIR, "if_tool.pkl"))
    sc = if_tool.score(X_test[960])
    print(f"  IF test: anomaly_score={sc['anomaly_score']:.3f}, is_anomaly={sc['is_anomaly']}")

    print("\n[4/5] Training XGBoost classifier...")
    clf_tool = ClassifierTool()
    clf_tool.fit(X_train, y_train)
    clf_tool.save(os.path.join(MODELS_DIR, "clf_tool.pkl"))
    metrics = clf_tool.score(X_test, y_test)
    print(f"  Classifier test accuracy: {metrics['accuracy']:.4f}, F1-macro: {metrics['f1_macro']:.4f}")

    # Save metrics
    import json
    with open(os.path.join(RESULTS_DIR, "classifier_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n[5/5] Building SHAP explainer...")
    shap_tool = SHAPTool()
    shap_tool.fit(clf_tool, X_normal_train)
    shap_tool.save(os.path.join(MODELS_DIR, "shap_tool.pkl"))
    # Quick test
    shap_result = shap_tool.explain(X_test[960], fault_class=1)
    print(f"  SHAP test: top variable = {shap_result['top_variables'][0]['var_name']}")

    print("\n[6/5] Initializing RAG knowledge base...")
    rag_tool = RAGTool(use_chroma=True)
    rag_tool.load()
    rag_result = rag_tool.retrieve("cooling water fault", fault_id=4)
    print(f"  RAG test: top result = IDV({rag_result['rag_cases'][0]['fault_id']})")

    # Save rag tool
    rag_tool.save(os.path.join(MODELS_DIR, "rag_tool.pkl"))

    print("\n" + "=" * 60)
    print("All tools trained and saved to:", MODELS_DIR)
    print("=" * 60)

    return pca_tool, if_tool, clf_tool, shap_tool, rag_tool, X_train, y_train, X_test, y_test


def load_tools():
    """Load pre-trained tools from disk."""
    pca_tool = PCATool.load(os.path.join(MODELS_DIR, "pca_tool.pkl"))
    if_tool  = IsolationForestTool.load(os.path.join(MODELS_DIR, "if_tool.pkl"))
    clf_tool = ClassifierTool.load(os.path.join(MODELS_DIR, "clf_tool.pkl"))
    shap_tool = SHAPTool.load(os.path.join(MODELS_DIR, "shap_tool.pkl"))

    rag_tool = RAGTool.load_from_file(os.path.join(MODELS_DIR, "rag_tool.pkl"))

    X_train = np.load(os.path.join(MODELS_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(MODELS_DIR, "y_train.npy"))
    X_test  = np.load(os.path.join(MODELS_DIR, "X_test.npy"))
    y_test  = np.load(os.path.join(MODELS_DIR, "y_test.npy"))

    return pca_tool, if_tool, clf_tool, shap_tool, rag_tool, X_train, y_train, X_test, y_test


if __name__ == "__main__":
    train_and_save()

