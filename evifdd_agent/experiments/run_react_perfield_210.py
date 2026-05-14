import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import evifdd_agent.config as cfg
from evifdd_agent.agent.evifdd_agent import EviFDDAgent
from evifdd_agent.config import RESULTS_DIR, TEP_N_FAULTS
from evifdd_agent.experiments.train_tools import MODELS_DIR, load_tools, train_and_save

N_PER_FAULT = 10
SKIP_STEPS = 160
SEED = 42


def sample_indices(y_test):
    rng = np.random.default_rng(SEED)
    pool = []
    for fault_id in range(1, TEP_N_FAULTS + 1):
        idx = np.where(y_test == fault_id)[0]
        idx = idx[SKIP_STEPS:] if len(idx) > SKIP_STEPS else idx
        chosen = rng.choice(idx, size=min(N_PER_FAULT, len(idx)), replace=False)
        pool.extend([(int(i), int(fault_id)) for i in chosen])
    return pool


def field_ucr(rows):
    fields = [
        "detection_t2",
        "detection_spe",
        "anomaly_score",
        "fault_class",
        "fault_confidence",
        "top_variables",
        "rag_case",
    ]
    return {
        field: round(
            float(np.mean([not row["per_field"].get(field, False) for row in rows])), 4
        )
        for field in fields
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--provider",
        choices=["deepseek", "deepseek-flash", "deepseek-pro"],
        default="deepseek",
    )
    parser.add_argument("--out", default="")
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()

    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY is not set.")

    if args.provider in ("deepseek", "deepseek-flash"):
        provider = "deepseek"
        cfg.LLM_MODELS["deepseek"] = "deepseek-v4-flash"
        cfg.DEEPSEEK_THINKING_ENABLED = False
        suffix = "flash"
    else:
        provider = "deepseek-pro"
        cfg.LLM_MODELS["deepseek-pro"] = "deepseek-v4-pro"
        cfg.DEEPSEEK_THINKING_ENABLED = True
        suffix = "pro"

    if not (Path(MODELS_DIR) / "pca_tool.pkl").exists():
        print("Saved tools not found; training deterministic tools first.", flush=True)
        train_and_save()

    pca, ifo, clf, shap, rag, _, _, X_test, y_test = load_tools()
    agent = EviFDDAgent(pca, ifo, clf, shap, rag, provider=provider, verbose=False)
    pool = sample_indices(y_test)

    out = args.out or str(Path(RESULTS_DIR) / f"react_perfield_{suffix}_210.json")
    ckpt_path = Path(RESULTS_DIR) / f"react_perfield_{suffix}_210_checkpoint.json"
    checkpoint = {}
    if ckpt_path.exists():
        checkpoint = {
            int(k): v
            for k, v in json.loads(ckpt_path.read_text(encoding="utf-8")).items()
        }
        print(f"Checkpoint loaded: {len(checkpoint)} completed samples.", flush=True)

    rows_by_seq = dict(checkpoint)
    t0 = time.time()
    for seq, (idx, true_fault) in enumerate(pool):
        if seq in rows_by_seq:
            continue
        x = X_test[idx]
        try:
            report = agent.diagnose(x, sample_id=f"{suffix}_perfield_IDV{true_fault}_{seq}")
            row = {
                "seq": seq,
                "idx": idx,
                "true_fault": true_fault,
                "pred_fault": report.fault_class,
                "correct": report.fault_class == true_fault,
                "efs": report.efs,
                "ucr_positive": bool(report.hallucination_flags),
                "per_field": report.per_field_verified,
                "flags": report.hallucination_flags,
                "runtime": getattr(report, "runtime_metadata", {}),
            }
            print(
                f"[react-{suffix}] {seq + 1}/{len(pool)} IDV({true_fault}) -> "
                f"IDV({report.fault_class}) EFT={report.efs:.3f} "
                f"flags={len(report.hallucination_flags)}",
                flush=True,
            )
        except Exception as exc:
            row = {
                "seq": seq,
                "idx": idx,
                "true_fault": true_fault,
                "pred_fault": None,
                "correct": False,
                "efs": 0.0,
                "ucr_positive": True,
                "per_field": {},
                "flags": [f"runtime error: {exc}"],
                "runtime": {"error": str(exc)},
            }
            print(
                f"[react-{suffix}] {seq + 1}/{len(pool)} IDV({true_fault}) ERROR: {exc}",
                flush=True,
            )
        rows_by_seq[seq] = row
        ckpt_path.write_text(
            json.dumps({str(k): v for k, v in rows_by_seq.items()}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    rows = [rows_by_seq[i] for i in sorted(rows_by_seq)]

    summary = {
        "label": f"EviFDD-Agent DeepSeek-V4-{suffix.title()} per-field rerun",
        "provider": provider,
        "n_samples": len(rows),
        "n_per_fault": N_PER_FAULT,
        "seed": SEED,
        "efs_mean": round(float(np.mean([r["efs"] for r in rows])), 4),
        "efs_std": round(float(np.std([r["efs"] for r in rows])), 4),
        "hallucination_rate": round(float(np.mean([r["ucr_positive"] for r in rows])), 4),
        "diagnosis_accuracy": round(float(np.mean([r["correct"] for r in rows])), 4),
        "per_field_ucr": field_ucr(rows),
        "elapsed_sec": round(time.time() - t0, 1),
        "rows": rows,
    }

    Path(out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2), flush=True)
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()


