import json
import os
import pickle
import sys

import numpy as np
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def post_injection_mask(y, skip=160):
    mask = np.zeros(len(y), dtype=bool)
    for fault_id in range(1, 22):
        idx = np.where(y == fault_id)[0]
        mask[idx[skip:]] = True
    return mask


def per_class_recall(y_true, y_pred):
    out = {}
    for fault_id in range(1, 22):
        idx = np.where(y_true == fault_id)[0]
        if len(idx) == 0:
            continue
        n_correct = np.sum(y_pred[idx] == fault_id)
        out[f"IDV{fault_id}"] = {
            "n": int(len(idx)),
            "recall": round(float(n_correct / len(idx)), 4),
            "n_correct": int(n_correct),
        }
    return out


def build_subset(y_test, seed=42, n_per_fault=10, skip=160):
    rng = np.random.default_rng(seed)
    subset_indices = []
    subset_faults = []
    for fault_id in range(1, 22):
        idx_pool = np.where(y_test == fault_id)[0]
        idx_pool = idx_pool[skip:] if len(idx_pool) > skip else idx_pool
        chosen = rng.choice(idx_pool, size=min(n_per_fault, len(idx_pool)), replace=False)
        subset_indices.extend(chosen)
        subset_faults.extend([fault_id] * len(chosen))
    return np.array(subset_indices), np.array(subset_faults)


def main():
    print("Loading test data...")
    X_test = np.load(os.path.join(MODELS_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(MODELS_DIR, "y_test.npy"))

    with open(os.path.join(MODELS_DIR, "clf_tool.pkl"), "rb") as f:
        clf_tool = pickle.load(f)

    print(f"Test set shape: {X_test.shape}, labels: {np.unique(y_test)}")

    mask_fault_only = post_injection_mask(y_test, skip=160)
    X_fault = X_test[mask_fault_only]
    y_fault = y_test[mask_fault_only]
    pred_fault = clf_tool.model.predict(X_fault)
    acc_full_fault_only = accuracy_score(y_fault, pred_fault)

    mask_all = np.zeros(len(y_test), dtype=bool)
    mask_all[y_test == 0] = True
    mask_all[mask_fault_only] = True
    X_all = X_test[mask_all]
    y_all = y_test[mask_all]
    pred_all = clf_tool.model.predict(X_all)
    acc_full_with_idv0 = accuracy_score(y_all, pred_all)

    subset_indices, y_sub = build_subset(y_test)
    X_sub = X_test[subset_indices]
    pred_sub = clf_tool.model.predict(X_sub)
    acc_sub = accuracy_score(y_sub, pred_sub)

    per_class_full = per_class_recall(y_fault, pred_fault)
    per_class_sub = per_class_recall(y_sub, pred_sub)

    print(f"\nFull post-injection fault set (IDV1-IDV21): n={len(y_fault)}")
    print(f"Full-set accuracy (IDV1-IDV21 only): {acc_full_fault_only:.4f}")
    print(f"Full-set accuracy (IDV0-IDV21): {acc_full_with_idv0:.4f}")
    print(f"Subset accuracy (seed=42, 10/fault): {acc_sub:.4f}")

    print("\nFault    Full recall  Sub recall  n_sub     Delta")
    print("-" * 54)
    for fault_id in range(1, 22):
        key = f"IDV{fault_id}"
        full_r = per_class_full[key]["recall"]
        sub_r = per_class_sub[key]["recall"]
        n_sub = per_class_sub[key]["n"]
        delta = sub_r - full_r
        print(f"{key:<8} {full_r:>11.4f} {sub_r:>11.4f} {n_sub:>6} {delta:>+9.4f}")

    full_recalls = [per_class_full[f"IDV{i}"]["recall"] for i in range(1, 22)]
    expected_std = np.mean([np.sqrt(p * (1 - p) / 10) for p in full_recalls])
    expected_mean_std = expected_std / np.sqrt(21)
    observed_delta = acc_sub - acc_full_fault_only
    delta_in_sigma = observed_delta / expected_mean_std
    conclusion = (
        "Within two standard deviations; consistent with random sampling."
        if abs(observed_delta) < 2 * expected_mean_std
        else "Outside two standard deviations; inspect subset selection."
    )

    print("-" * 54)
    print(f"{'Mean':8} {acc_full_fault_only:>11.4f} {acc_sub:>11.4f} {'210':>6} {observed_delta:>+9.4f}")
    print(f"\nExpected mean-accuracy std: {expected_mean_std:.4f}")
    print(f"Observed delta in sigma units: {delta_in_sigma:+.2f}")
    print(f"Conclusion: {conclusion}")

    output = {
        "full_set": {
            "n_fault_only": int(len(y_fault)),
            "acc_fault_only": round(acc_full_fault_only, 4),
            "acc_with_idv0": round(acc_full_with_idv0, 4),
            "per_class_recall": {k: v["recall"] for k, v in per_class_full.items()},
        },
        "subset_seed42": {
            "n": int(len(X_sub)),
            "acc": round(float(acc_sub), 4),
            "per_class_recall": {k: v["recall"] for k, v in per_class_sub.items()},
        },
        "delta_subset_minus_full_fault_only": round(float(observed_delta), 4),
        "expected_mean_std": round(float(expected_mean_std), 4),
        "delta_in_sigma": round(float(delta_in_sigma), 2),
        "conclusion": conclusion,
    }

    out_path = os.path.join(RESULTS_DIR, "sampling_bias_analysis.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()

