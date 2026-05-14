import argparse
import json
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import evifdd_agent.config as cfg
from evifdd_agent.agent.evifdd_agent import EviFDDAgent
from evifdd_agent.agent.evidence_schema import compute_efs_verbose
from evifdd_agent.config import RESULTS_DIR, TEP_N_FAULTS
from evifdd_agent.experiments.train_tools import load_tools


SKIP_STEPS = 160
FAULT_RANGE = list(range(1, TEP_N_FAULTS + 1))
FIELD_NAMES = [
    "detection_t2",
    "detection_spe",
    "anomaly_score",
    "fault_class",
    "fault_confidence",
    "top_variables",
    "rag_case",
]

_thread_local = threading.local()


def sample_indices(y_test, n_per_fault: int, seed: int) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    pool = []
    for fid in FAULT_RANGE:
        idx = np.where(y_test == fid)[0]
        idx = idx[SKIP_STEPS:] if len(idx) > SKIP_STEPS else idx
        chosen = rng.choice(idx, size=min(n_per_fault, len(idx)), replace=False)
        pool.extend([(int(i), fid) for i in chosen])
    return pool


def wilson_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def empty_field_counts() -> dict:
    return {f: {"pass": 0, "fail": 0} for f in FIELD_NAMES}


def update_field_counts(counts: dict, fields: dict) -> None:
    for fname in FIELD_NAMES:
        if fields.get(fname, False):
            counts[fname]["pass"] += 1
        else:
            counts[fname]["fail"] += 1


def field_ucr(counts: dict) -> dict:
    out = {}
    for fname in FIELD_NAMES:
        total = counts[fname]["pass"] + counts[fname]["fail"]
        out[fname] = round(counts[fname]["fail"] / total, 4) if total else 0.0
    return out


def get_agent(pca, ifo, clf, shap, rag):
    if not hasattr(_thread_local, "agent"):
        cfg.LLM_MODELS["deepseek"] = "deepseek-v4-flash"
        _thread_local.agent = EviFDDAgent(
            pca, ifo, clf, shap, rag, provider="deepseek", verbose=False
        )
    return _thread_local.agent


def run_one(args):
    seq_i, total, idx, true_fault, X_test, baseline, max_regens, pca, ifo, clf, shap, rag = args
    agent = get_agent(pca, ifo, clf, shap, rag)
    x = X_test[idx]
    sample_id = f"{baseline}_IDV{true_fault}_{seq_i}"
    try:
        if baseline == "exact_table":
            report = agent.diagnose_exact_table(x, sample_id=sample_id)
        elif baseline == "validator_regen":
            report = agent.diagnose_validator_regen(
                x, sample_id=sample_id, max_regens=max_regens
            )
        else:
            raise ValueError(f"Unknown baseline: {baseline}")

        evidence = agent._collect_evidence(x)
        verbose = compute_efs_verbose(report, evidence)
        runtime = getattr(report, "runtime_metadata", {})
        out = {
            "seq": seq_i,
            "idx": int(idx),
            "true_fault": int(true_fault),
            "pred_fault": int(report.fault_class) if report.fault_class is not None else -1,
            "efs": float(verbose["efs"]),
            "ucr_positive": bool(verbose["flags"]),
            "correct": bool(report.fault_class == true_fault),
            "fields": verbose["fields"],
            "flags": verbose["flags"],
            "runtime": runtime,
        }
        print(
            f"  [{baseline}] {seq_i+1}/{total} IDV({true_fault}) -> "
            f"IDV({out['pred_fault']}) EFT={out['efs']:.3f} "
            f"flags={len(out['flags'])} attempts={runtime.get('attempts', 1)}",
            flush=True,
        )
        return out
    except Exception as exc:
        print(f"  [{baseline}] {seq_i+1}/{total} IDV({true_fault}) ERROR: {exc}", flush=True)
        return {
            "seq": seq_i,
            "idx": int(idx),
            "true_fault": int(true_fault),
            "pred_fault": -1,
            "efs": 0.0,
            "ucr_positive": True,
            "correct": False,
            "fields": {f: False for f in FIELD_NAMES},
            "flags": [str(exc)],
            "runtime": {"error": str(exc)},
        }


def summarize(label: str, rows: list[dict]) -> dict:
    rows = sorted(rows, key=lambda r: r["seq"])
    n = len(rows)
    efs = [r["efs"] for r in rows]
    ucr = [r["ucr_positive"] for r in rows]
    acc = [r["correct"] for r in rows]
    field_counts = empty_field_counts()
    for r in rows:
        update_field_counts(field_counts, r["fields"])
    ucr_rate = float(np.mean(ucr)) if rows else 0.0
    acc_rate = float(np.mean(acc)) if rows else 0.0
    attempts = [
        r.get("runtime", {}).get("attempts")
        for r in rows
        if r.get("runtime", {}).get("attempts") is not None
    ]
    tokens = [
        r.get("runtime", {}).get("total_tokens")
        for r in rows
        if r.get("runtime", {}).get("total_tokens") is not None
    ]
    wall = [
        r.get("runtime", {}).get("wall_time_sec")
        for r in rows
        if r.get("runtime", {}).get("wall_time_sec") is not None
    ]
    ci_ucr = wilson_ci(ucr_rate, n) if n else (0.0, 0.0)
    ci_acc = wilson_ci(acc_rate, n) if n else (0.0, 0.0)
    return {
        "label": label,
        "n_samples": n,
        "efs_mean": round(float(np.mean(efs)), 4) if rows else 0.0,
        "efs_std": round(float(np.std(efs)), 4) if rows else 0.0,
        "hallucination_rate": round(ucr_rate, 4),
        "ucr_ci_95": [round(ci_ucr[0], 4), round(ci_ucr[1], 4)],
        "diagnosis_accuracy": round(acc_rate, 4),
        "acc_ci_95": [round(ci_acc[0], 4), round(ci_acc[1], 4)],
        "per_field_ucr": field_ucr(field_counts),
        "attempts_mean": round(float(np.mean(attempts)), 3) if attempts else None,
        "total_tokens_mean": round(float(np.mean(tokens)), 1) if tokens else None,
        "wall_time_sec_mean": round(float(np.mean(wall)), 3) if wall else None,
        "rows": rows,
    }


def run_baseline(name: str, pool, X_test, tools, max_regens: int, workers: int) -> dict:
    pca, ifo, clf, shap, rag = tools
    total = len(pool)
    args_list = [
        (i, total, idx, fid, X_test, name, max_regens, pca, ifo, clf, shap, rag)
        for i, (idx, fid) in enumerate(pool)
    ]
    print(f"\n{'=' * 60}\n{name} n={total}\n{'=' * 60}", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(run_one, a) for a in args_list]
        for fut in as_completed(futures):
            rows.append(fut.result())
    label = {
        "exact_table": "LLM exact evidence table + strict schema prompt",
        "validator_regen": "LLM exact table + post-hoc validator/regeneration",
    }[name]
    summary = summarize(label, rows)
    print(
        f"\n{name}: EFT={summary['efs_mean']:.4f} "
        f"URR={summary['hallucination_rate']:.4f} "
        f"Acc={summary['diagnosis_accuracy']:.4f} "
        f"attempts={summary['attempts_mean']} "
        f"tokens={summary['total_tokens_mean']}",
        flush=True,
    )
    print(f"Per-field URR: {json.dumps(summary['per_field_ucr'])}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline",
        choices=["exact_table", "validator_regen", "all"],
        default="all",
    )
    parser.add_argument("--n-per-fault", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-regens", type=int, default=2)
    args = parser.parse_args()

    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY is not set in the environment.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("Loading tools...", flush=True)
    pca, ifo, clf, shap, rag, _, _, X_test, y_test = load_tools()
    pool = sample_indices(y_test, args.n_per_fault, args.seed)
    tools = (pca, ifo, clf, shap, rag)

    requested = ["exact_table", "validator_regen"] if args.baseline == "all" else [args.baseline]
    all_summaries = {}
    for name in requested:
        all_summaries[name] = run_baseline(
            name, pool, X_test, tools, args.max_regens, args.workers
        )

    out_path = os.path.join(RESULTS_DIR, "competitive_baselines.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()


