import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import evifdd_agent.config as cfg
from evifdd_agent.agent.evidence_schema import (
    EvidenceRecord,
    compute_efs_verbose,
    parse_report_from_llm,
)
from evifdd_agent.config import RESULTS_DIR, TEP_N_FAULTS, TEP_VARIABLE_NAMES
from evifdd_agent.experiments.train_tools import MODELS_DIR, load_tools, train_and_save

N_PER_FAULT = 10
SKIP_STEPS = 160
SEED = 42


PROMPT = """You are an industrial fault diagnosis expert for the Tennessee Eastman Process.
Given the following normalized sensor readings (52 variables), diagnose the fault.
Reply with a JSON block:
```json
{
  "detection_t2": <estimated float>,
  "detection_spe": <estimated float>,
  "anomaly_score": <estimated 0-1>,
  "fault_class": <int 0-21>,
  "fault_confidence": <0-1>,
  "top_variables": [{"var_name": "...", "shap_value": <float>, "direction": "increase|decrease"}],
  "rag_case": "brief description",
  "diagnosis_text": "explanation",
  "recommended_action": "action",
  "severity": "low|medium|high|critical"
}
```"""


def sample_indices(y_test):
    rng = np.random.default_rng(SEED)
    pool = []
    for fault_id in range(1, TEP_N_FAULTS + 1):
        idx = np.where(y_test == fault_id)[0]
        idx = idx[SKIP_STEPS:] if len(idx) > SKIP_STEPS else idx
        chosen = rng.choice(idx, size=min(N_PER_FAULT, len(idx)), replace=False)
        pool.extend([(int(i), int(fault_id)) for i in chosen])
    return pool


def build_evidence(x, pca, ifo, clf, shap, rag):
    evidence = EvidenceRecord()
    evidence.update_from_tool(pca.detect(x))
    evidence.update_from_tool(ifo.score(x))
    evidence.update_from_tool(clf.predict(x))
    evidence.update_from_tool(shap.explain(x, fault_class=evidence.fault_class or 0))
    evidence.update_from_tool(
        rag.retrieve(query=f"fault {evidence.fault_class}", fault_id=evidence.fault_class)
    )
    return evidence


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
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY is not set.")

    if not (Path(MODELS_DIR) / "pca_tool.pkl").exists():
        print("Saved tools not found; training deterministic tools first.", flush=True)
        train_and_save()

    pca, ifo, clf, shap, rag, _, _, X_test, y_test = load_tools()
    pool = sample_indices(y_test)
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url=cfg.DEEPSEEK_BASE_URL)
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")

    rows = []
    t0 = time.time()
    for seq, (idx, true_fault) in enumerate(pool):
        x = X_test[idx]
        sensor_str = "\n".join(
            f"  {TEP_VARIABLE_NAMES[j] if j < len(TEP_VARIABLE_NAMES) else f'X{j}'}: {x[j]:.4f}"
            for j in range(len(x))
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": PROMPT},
                {"role": "user", "content": f"Sensor readings:\n{sensor_str}"},
            ],
            max_tokens=1024,
            temperature=0.0,
            timeout=60,
            extra_body={"thinking": {"type": "disabled"}},
        )
        llm_text = resp.choices[0].message.content
        evidence = build_evidence(x, pca, ifo, clf, shap, rag)
        report = parse_report_from_llm(llm_text, EvidenceRecord())
        verbose = compute_efs_verbose(report, evidence)
        row = {
            "seq": seq,
            "idx": idx,
            "true_fault": true_fault,
            "pred_fault": report.fault_class,
            "correct": report.fault_class == true_fault,
            "efs": round(float(verbose["efs"]), 4),
            "ucr_positive": bool(verbose["flags"]),
            "per_field": verbose["fields"],
            "flags": verbose["flags"],
        }
        rows.append(row)
        print(
            f"[toolfree] {seq + 1}/{len(pool)} IDV({true_fault}) -> "
            f"IDV({report.fault_class}) EFT={row['efs']:.3f} flags={len(row['flags'])}",
            flush=True,
        )

    summary = {
        "label": "Tool-Free LLM Sanity Check (10/fault)",
        "model": model,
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

    out_path = Path(RESULTS_DIR) / "toolfree_210.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2), flush=True)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()


