"""
Full Experiment Runner for EviFDD-Agent paper.

Experiments:
  E1: Fault Detection (FDR, FAR) - PCA + IF baseline vs EviFDD-Agent
  E2: Fault Classification (Accuracy, F1) - XGBoost baseline vs EviFDD-Agent
  E3: EFT and URR - w/ vs w/o Evidence Schema
  E4: Multi-LLM comparison - Claude / GPT / DeepSeek x w/ and w/o constraint
  E5: Ablation study - remove each tool component

Usage:
  # Train tools first:
  python -m evifdd_agent.experiments.train_tools

  # Run ML baselines (fast, no LLM API cost):
  python -m evifdd_agent.experiments.run_experiments --mode ml_baselines

  # Run Agent experiments (requires LLM API key):
  python -m evifdd_agent.experiments.run_experiments --mode agent --provider anthropic --n_samples 50
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, roc_auc_score, average_precision_score
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from evifdd_agent.experiments.train_tools import load_tools, train_and_save, MODELS_DIR
from evifdd_agent.agent.evifdd_agent import EviFDDAgent
from evifdd_agent.agent.evidence_schema import compute_efs
from evifdd_agent.config import RESULTS_DIR, TEP_N_FAULTS, N_TEST_SAMPLES_PER_FAULT


def ensure_tools(retrain: bool = False):
    if retrain or not os.path.exists(os.path.join(MODELS_DIR, "clf_tool.pkl")):
        print("Training tools (first run)...")
        return train_and_save()
    return load_tools()


def experiment_fault_detection(pca_tool, if_tool, X_test, y_test) -> dict:
    """
    Evaluate PCA and Isolation Forest fault detection performance.
    Metrics: Fault Detection Rate (FDR), False Alarm Rate (FAR).
    """
    print("\n[E1] Fault Detection Evaluation (post-injection, skip first 160 steps per fault)")
    results = {}

    # Use post-injection mask for fault detection evaluation
    mask     = _get_post_injection_mask(y_test, skip_steps=160)
    X_eval   = X_test[mask]
    y_eval   = y_test[mask]

    # PCA detection
    print(f"  Running PCA detection on {len(X_eval)} samples...")
    pca_preds = np.array([1 if pca_tool.detect(x)["fault_detected"] else 0 for x in X_eval])

    # IF detection
    print(f"  Running IF detection on {len(X_eval)} samples...")
    if_preds  = np.array([1 if if_tool.score(x)["is_anomaly"] else 0 for x in X_eval])

    # Combined (OR logic)
    combined = np.logical_or(pca_preds, if_preds).astype(int)

    # Binary labels (0=normal, 1=fault)
    y_binary = (y_eval > 0).astype(int)

    for name, preds in [("PCA", pca_preds), ("IsolationForest", if_preds), ("PCA+IF (ours)", combined)]:
        tp = np.sum((preds == 1) & (y_binary == 1))
        fp = np.sum((preds == 1) & (y_binary == 0))
        tn = np.sum((preds == 0) & (y_binary == 0))
        fn = np.sum((preds == 0) & (y_binary == 1))

        fdr = tp / (tp + fn + 1e-10)  # Fault Detection Rate = Recall
        far = fp / (fp + tn + 1e-10)  # False Alarm Rate
        precision = tp / (tp + fp + 1e-10)
        f1 = 2 * precision * fdr / (precision + fdr + 1e-10)

        results[name] = {
            "FDR":       round(fdr, 4),
            "FAR":       round(far, 4),
            "Precision": round(precision, 4),
            "F1":        round(f1, 4),
        }
        print(f"  {name:20s}: FDR={fdr:.3f}, FAR={far:.3f}, F1={f1:.3f}")

    return results


def _get_post_injection_mask(y_test: np.ndarray, skip_steps: int = 160) -> np.ndarray:
    """
    Return boolean mask excluding the pre-fault period (first `skip_steps` samples)
    from each fault class in the test set.
    Normal class (IDV=0) is always fully included.
    Standard TEP evaluation: fault injected at step 160 in test sequences of 960 steps.
    """
    mask = np.ones(len(y_test), dtype=bool)
    for fault_id in range(1, TEP_N_FAULTS + 1):
        idx = np.where(y_test == fault_id)[0]
        if len(idx) >= skip_steps:
            mask[idx[:skip_steps]] = False
    return mask


def experiment_fault_classification(clf_tool, X_test, y_test) -> dict:
    """
    Multi-class fault classification metrics.
    Evaluates on post-injection samples only (skip first 160 steps per fault class).
    Includes per-fault performance for Table 2 in paper.
    """
    print("\n[E2] Fault Classification Evaluation (post-injection, skip first 160 steps)")

    mask   = _get_post_injection_mask(y_test, skip_steps=160)
    Xm     = X_test[mask]
    ym     = y_test[mask]

    y_pred  = clf_tool.model.predict(Xm)
    y_proba = clf_tool.model.predict_proba(Xm)

    results = {
        "accuracy":     round(float(accuracy_score(ym, y_pred)), 4),
        "f1_macro":     round(float(f1_score(ym, y_pred, average="macro")), 4),
        "f1_weighted":  round(float(f1_score(ym, y_pred, average="weighted")), 4),
        "n_samples":    int(mask.sum()),
        "per_class":    {},
    }

    # Per-fault class metrics
    report = classification_report(ym, y_pred, output_dict=True, zero_division=0)
    for fault_id in range(TEP_N_FAULTS + 1):
        key = str(fault_id)
        if key in report:
            results["per_class"][f"IDV{fault_id}"] = {
                "precision": round(report[key]["precision"], 4),
                "recall":    round(report[key]["recall"],    4),
                "f1":        round(report[key]["f1-score"],  4),
            }

    print(f"  Accuracy={results['accuracy']:.4f}, F1-macro={results['f1_macro']:.4f} (n={results['n_samples']})")
    return results


def experiment_efs(
    agent: EviFDDAgent,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_samples: int = N_TEST_SAMPLES_PER_FAULT,
    use_llm: bool = True,
) -> dict:
    """
    Measure Evidence Field Traceability and URR.
    Compares:
      - EviFDD-Agent (w/ evidence schema)
      - Deterministic pipeline (w/o LLM)
    """
    print(f"\n[E3] EFT Evaluation (n_samples={n_samples} per fault, use_llm={use_llm})")

    efs_scores     = []
    hallucinations = []
    diag_correct   = []

    # Sample N_TEST_SAMPLES_PER_FAULT samples per fault class
    rng = np.random.default_rng(42)
    test_indices = []
    for fault_id in range(1, TEP_N_FAULTS + 1):
        idx = np.where(y_test == fault_id)[0]
        # Skip first 160 samples (before fault injection in TEP)
        idx = idx[160:] if len(idx) > 160 else idx
        chosen = rng.choice(idx, size=min(n_samples, len(idx)), replace=False)
        test_indices.extend(chosen)

    total = len(test_indices)
    print(f"  Total samples to evaluate: {total}")

    for i, idx in enumerate(test_indices):
        x = X_test[idx]
        true_fault = int(y_test[idx])

        if use_llm:
            report = agent.diagnose(x, sample_id=f"IDV{true_fault}_idx{idx}")
        else:
            report = agent.run_without_llm(x)

        efs_scores.append(report.efs)
        hallucinations.append(len(report.hallucination_flags) > 0)
        diag_correct.append(report.fault_class == true_fault)

        if (i + 1) % 10 == 0:
            print(f"  Progress: {i+1}/{total} | EFT={np.mean(efs_scores):.3f} | "
                  f"URR={np.mean(hallucinations):.3f}")

    results = {
        "n_samples":         total,
        "efs_mean":          round(float(np.mean(efs_scores)), 4),
        "efs_std":           round(float(np.std(efs_scores)),  4),
        "efs_min":           round(float(np.min(efs_scores)),  4),
        "efs_max":           round(float(np.max(efs_scores)),  4),
        "hallucination_rate": round(float(np.mean(hallucinations)), 4),
        "diagnosis_accuracy": round(float(np.mean(diag_correct)),   4),
        "use_llm":           use_llm,
    }
    print(f"\n  EFT mean={results['efs_mean']:.4f} +/- {results['efs_std']:.4f}")
    print(f"  URR={results['hallucination_rate']:.4f}")
    print(f"  Diagnosis accuracy={results['diagnosis_accuracy']:.4f}")
    return results


def experiment_multi_llm(
    pca_tool, if_tool, clf_tool, shap_tool, rag_tool,
    X_test, y_test,
    providers: list[str] = None,
    n_samples: int = 20,
) -> dict:
    """
    Compare EFT across different LLM providers w/ and w/o evidence constraint.
    """
    if providers is None:
        providers = ["anthropic"]   # extend with "openai", "deepseek" if keys available

    print(f"\n[E4] Multi-LLM Comparison: {providers}")
    all_results = {}

    rng = np.random.default_rng(42)
    idx_pool = []
    for fault_id in range(1, min(6, TEP_N_FAULTS + 1)):   # IDV(1)~IDV(5) for speed
        idx = np.where(y_test == fault_id)[0]
        idx = idx[160:] if len(idx) > 160 else idx
        chosen = rng.choice(idx, size=min(n_samples // 5, len(idx)), replace=False)
        idx_pool.extend(chosen)

    for provider in providers:
        print(f"\n  Provider: {provider}")
        try:
            agent = EviFDDAgent(pca_tool, if_tool, clf_tool, shap_tool, rag_tool,
                                provider=provider, verbose=False)
            efs_list, hall_list = [], []
            for idx in idx_pool:
                x = X_test[idx]
                true_fault = int(y_test[idx])
                report = agent.diagnose(x, sample_id=f"IDV{true_fault}")
                efs_list.append(report.efs)
                hall_list.append(len(report.hallucination_flags) > 0)

            all_results[provider] = {
                "efs_mean":           round(float(np.mean(efs_list)), 4),
                "hallucination_rate": round(float(np.mean(hall_list)), 4),
                "n_samples":          len(idx_pool),
            }
            print(f"  {provider}: EFT={all_results[provider]['efs_mean']:.4f}, "
                  f"URR={all_results[provider]['hallucination_rate']:.4f}")
        except Exception as e:
            print(f"  {provider} FAILED: {e}")
            all_results[provider] = {"error": str(e)}

    return all_results


def experiment_ablation(
    pca_tool, if_tool, clf_tool, shap_tool, rag_tool,
    X_test, y_test,
    n_samples: int = 30,
) -> dict:
    """
    Ablation: sequentially remove each tool/component and measure accuracy + EFT drop.
    Uses deterministic pipeline (no LLM API cost).
    """
    print(f"\n[E5] Ablation Study (n={n_samples} per fault, deterministic)")

    rng = np.random.default_rng(42)
    idx_pool = []
    for fault_id in range(1, TEP_N_FAULTS + 1):
        idx = np.where(y_test == fault_id)[0][160:]
        chosen = rng.choice(idx, size=min(n_samples // TEP_N_FAULTS, len(idx)), replace=False)
        idx_pool.extend(chosen)

    def run_pipeline(tools_active: dict, x: np.ndarray, true_fault: int) -> dict:
        """Run deterministic pipeline with selective tool disabling."""
        from evifdd_agent.agent.evidence_schema import EvidenceRecord, DiagnosisReport, compute_efs

        evidence = EvidenceRecord()

        if tools_active.get("pca", True):
            r = pca_tool.detect(x)
            evidence.update_from_tool(r)

        if tools_active.get("if", True):
            r = if_tool.score(x)
            evidence.update_from_tool(r)

        if tools_active.get("clf", True):
            r = clf_tool.predict(x)
            evidence.update_from_tool(r)

        if tools_active.get("shap", True) and evidence.fault_class is not None:
            r = shap_tool.explain(x, fault_class=evidence.fault_class)
            evidence.update_from_tool(r)

        if tools_active.get("rag", True):
            query = f"fault IDV {evidence.fault_class}"
            r = rag_tool.retrieve(query=query, fault_id=evidence.fault_class)
            evidence.update_from_tool(r)

        report = DiagnosisReport(
            detection_t2      = evidence.detection_t2 or 0.0,
            detection_spe     = evidence.detection_spe or 0.0,
            anomaly_score     = evidence.anomaly_score or 0.0,
            fault_class       = evidence.fault_class if evidence.fault_class is not None else -1,
            fault_confidence  = evidence.fault_confidence or 0.0,
            top_variables     = evidence.top_variables,
            rag_case          = evidence.rag_case or "",
            diagnosis_text    = "ablation run",
        )
        efs = compute_efs(report, evidence)
        correct = (report.fault_class == true_fault)
        return {"efs": efs, "correct": correct}

    configs = {
        "Full (all tools)":        {"pca": True,  "if": True,  "clf": True,  "shap": True,  "rag": True},
        "w/o PCA":                 {"pca": False, "if": True,  "clf": True,  "shap": True,  "rag": True},
        "w/o IsolationForest":     {"pca": True,  "if": False, "clf": True,  "shap": True,  "rag": True},
        "w/o Classifier":          {"pca": True,  "if": True,  "clf": False, "shap": False, "rag": True},
        "w/o SHAP":                {"pca": True,  "if": True,  "clf": True,  "shap": False, "rag": True},
        "w/o RAG":                 {"pca": True,  "if": True,  "clf": True,  "shap": True,  "rag": False},
        "Classifier only":         {"pca": False, "if": False, "clf": True,  "shap": False, "rag": False},
    }

    results = {}
    for config_name, tools_active in configs.items():
        efs_list, acc_list = [], []
        for idx in idx_pool:
            x = X_test[idx]
            true_fault = int(y_test[idx])
            res = run_pipeline(tools_active, x, true_fault)
            efs_list.append(res["efs"])
            acc_list.append(res["correct"])

        results[config_name] = {
            "accuracy": round(float(np.mean(acc_list)), 4),
            "efs_mean": round(float(np.mean(efs_list)), 4),
        }
        print(f"  {config_name:35s}: Acc={results[config_name]['accuracy']:.4f}, "
              f"EFT={results[config_name]['efs_mean']:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ml_baselines", "agent", "ablation", "all"],
                        default="ml_baselines")
    parser.add_argument("--provider", default="anthropic",
                        help="LLM provider: anthropic, openai, deepseek")
    parser.add_argument("--n_samples", type=int, default=N_TEST_SAMPLES_PER_FAULT)
    parser.add_argument("--retrain",   action="store_true")
    args = parser.parse_args()

    # Load or train tools
    (pca_tool, if_tool, clf_tool, shap_tool, rag_tool,
     X_train, y_train, X_test, y_test) = ensure_tools(retrain=args.retrain)

    all_results = {}
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if args.mode in ("ml_baselines", "all"):
        all_results["E1_detection"]       = experiment_fault_detection(pca_tool, if_tool, X_test, y_test)
        all_results["E2_classification"]  = experiment_fault_classification(clf_tool, X_test, y_test)

        # Deterministic pipeline EFT (no LLM)
        agent_det = EviFDDAgent(pca_tool, if_tool, clf_tool, shap_tool, rag_tool,
                                provider=args.provider, verbose=False)
        all_results["E3_efs_no_llm"] = experiment_efs(
            agent_det, X_test, y_test,
            n_samples=min(args.n_samples, 10), use_llm=False
        )

    if args.mode in ("ablation", "all"):
        all_results["E5_ablation"] = experiment_ablation(
            pca_tool, if_tool, clf_tool, shap_tool, rag_tool,
            X_test, y_test, n_samples=args.n_samples
        )

    if args.mode in ("agent", "all"):
        agent = EviFDDAgent(pca_tool, if_tool, clf_tool, shap_tool, rag_tool,
                            provider=args.provider, verbose=True)
        all_results["E3_efs_with_llm"] = experiment_efs(
            agent, X_test, y_test,
            n_samples=args.n_samples, use_llm=True
        )

    output_path = os.path.join(RESULTS_DIR, "experiment_results.json")
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Results saved to: {output_path}")
    print('='*60)

    # Print summary table
    print("\n=== SUMMARY ===")
    for exp_name, res in all_results.items():
        print(f"\n{exp_name}:")
        if isinstance(res, dict):
            for k, v in res.items():
                if k != "per_class":
                    print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

