from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import RESULTS_DIR, TEP_FAULT_DESCRIPTIONS  # noqa: E402
from tools.rag_tool import RAGTool  # noqa: E402


OUT_DIR = Path(RESULTS_DIR)


def load_json(name: str) -> dict:
    with open(OUT_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) / n) + z * z / (4 * n * n)) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def interface_tradeoff_table() -> tuple[list[dict], str]:
    baseline = load_json("baseline_results.json")
    llm = load_json("llm_experiment_results.json")
    comp = load_json("competitive_baselines.json")

    rows = [
        {
            "method": "Template",
            "interface": "deterministic structured fields",
            "trace": "tool outputs only",
            "validator": "not needed",
            "efs": baseline["E_template"]["efs_mean"],
            "ucr": baseline["E_template"]["hallucination_rate"],
            "acc": baseline["E_template"]["diagnosis_accuracy"],
            "tokens": None,
            "latency": None,
            "takeaway": "upper-bound schema compliance, no narrative flexibility",
        },
        {
            "method": "Passive LLM",
            "interface": "free-form evidence block",
            "trace": "hidden precomputed tools",
            "validator": "none",
            "efs": baseline["E_passive"]["efs_mean"],
            "ucr": baseline["E_passive"]["hallucination_rate"],
            "acc": baseline["E_passive"]["diagnosis_accuracy"],
            "tokens": None,
            "latency": None,
            "takeaway": "identifier fidelity breaks under unstructured prompting",
        },
        {
            "method": "Exact-table LLM",
            "interface": "machine-readable JSON evidence table",
            "trace": "hidden precomputed tools",
            "validator": "none",
            "efs": comp["exact_table"]["efs_mean"],
            "ucr": comp["exact_table"]["hallucination_rate"],
            "acc": comp["exact_table"]["diagnosis_accuracy"],
            "tokens": comp["exact_table"]["total_tokens_mean"],
            "latency": comp["exact_table"]["wall_time_sec_mean"],
            "takeaway": "schema compliance can be solved by evidence serialization",
        },
        {
            "method": "Validator-regeneration",
            "interface": "JSON table plus post-hoc EFT checker",
            "trace": "hidden precomputed tools",
            "validator": "yes",
            "efs": comp["validator_regen"]["efs_mean"],
            "ucr": comp["validator_regen"]["hallucination_rate"],
            "acc": comp["validator_regen"]["diagnosis_accuracy"],
            "tokens": comp["validator_regen"]["total_tokens_mean"],
            "latency": comp["validator_regen"]["wall_time_sec_mean"],
            "takeaway": "checker adds a production safety layer; no regeneration needed here",
        },
        {
            "method": "ReAct Flash",
            "interface": "sequential tool observations",
            "trace": "visible LLM-tool trajectory",
            "validator": "gated final answer",
            "efs": llm["E3a_constrained_flash"]["efs_mean"],
            "ucr": llm["E3a_constrained_flash"]["hallucination_rate"],
            "acc": llm["E3a_constrained_flash"]["diagnosis_accuracy"],
            "tokens": None,
            "latency": None,
            "takeaway": "adds process-level audit trail at higher orchestration complexity",
        },
        {
            "method": "ReAct Pro",
            "interface": "sequential tool observations",
            "trace": "visible LLM-tool trajectory",
            "validator": "gated final answer",
            "efs": llm["E4_deepseek_pro"]["efs_mean"],
            "ucr": llm["E4_deepseek_pro"]["hallucination_rate"],
            "acc": llm["E4_deepseek_pro"]["diagnosis_accuracy"],
            "tokens": None,
            "latency": None,
            "takeaway": "more capable backend is less copy-stable under this protocol",
        },
    ]

    tex = r"""\begin{table}[htbp]
\centering
\caption{Evidence-interface trade-off across deterministic, passive, schema-controlled, and ReAct configurations. Token and latency values are available only for the newly logged exact-table baselines.}
\label{tab:interface_tradeoff}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llllrrrll}
\toprule
Method & Evidence interface & Tool trace & Validator & EFT & URR & Acc. & Tokens & Latency (s) \\
\midrule
"""
    for r in rows:
        tokens = "--" if r["tokens"] is None else f"{r['tokens']:.0f}"
        latency = "--" if r["latency"] is None else f"{r['latency']:.2f}"
        tex += (
            f"{r['method']} & {r['interface']} & {r['trace']} & {r['validator']} & "
            f"{r['efs']:.3f} & {r['ucr']:.3f} & {r['acc']:.3f} & {tokens} & {latency} \\\\\n"
        )
    tex += r"""\bottomrule
\end{tabular}%
}
\end{table}
"""
    return rows, tex


def difficulty_stratification() -> tuple[dict, str]:
    exp = load_json("experiment_results.json")
    comp = load_json("competitive_baselines.json")
    f1 = {int(k.replace("IDV", "")): v["f1"] for k, v in exp["E2_classification"]["per_class"].items()}

    strata = {
        "hard ($F_1<0.40$)": [],
        "medium ($0.40\\leq F_1<0.75$)": [],
        "easy ($F_1\\geq0.75$)": [],
    }
    for fid in range(1, 22):
        if f1[fid] < 0.40:
            strata["hard ($F_1<0.40$)"].append(fid)
        elif f1[fid] < 0.75:
            strata["medium ($0.40\\leq F_1<0.75$)"].append(fid)
        else:
            strata["easy ($F_1\\geq0.75$)"].append(fid)

    rows = comp["exact_table"]["rows"]
    out = {}
    for name, faults in strata.items():
        subset = [r for r in rows if int(r["true_fault"]) in faults]
        correct = sum(1 for r in subset if r["correct"])
        ci = wilson(correct, len(subset))
        out[name] = {
            "faults": faults,
            "n": len(subset),
            "correct": correct,
            "accuracy": round(correct / len(subset), 4) if subset else 0.0,
            "ci95": [round(ci[0], 4), round(ci[1], 4)],
        }

    tex = r"""\begin{table}[htbp]
\centering
\caption{Diagnosis accuracy of the 210-sample evidence-fidelity subset stratified by full-test classifier difficulty. The LLM baselines inherit these classifier decisions; evidence-interface changes alter report fidelity, not the underlying classifier.}
\label{tab:difficulty_strata}
\begin{tabular}{llrrr}
\toprule
Difficulty stratum & Fault classes & $n$ & Correct & Accuracy (95\% CI) \\
\midrule
"""
    for name, r in out.items():
        faults = ", ".join(f"IDV({x})" for x in r["faults"])
        tex += (
            f"{name} & {faults} & {r['n']} & {r['correct']} & "
            f"{r['accuracy']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] \\\\\n"
        )
    tex += r"""\bottomrule
\end{tabular}
\end{table}
"""
    return out, tex


def rag_retrieval_summary() -> tuple[dict, str]:
    kb = load_json("../knowledge_base/tep_fault_kb.json") if False else None
    with open(ROOT / "knowledge_base" / "tep_fault_kb.json", "r", encoding="utf-8") as f:
        kb = json.load(f)
    covered = {int(c["fault_id"]) for c in kb["cases"]}
    rag = RAGTool(use_chroma=False).load()

    rows = []
    top1_in_kb = 0
    top3_in_kb = 0
    for fid in range(1, 22):
        query = f"fault IDV {fid} {TEP_FAULT_DESCRIPTIONS[fid]}"
        retrieved = rag.retrieve(query=query, fault_id=None, top_k=3)["rag_cases"]
        ids = [int(r["fault_id"]) for r in retrieved]
        if fid in covered and ids and ids[0] == fid:
            top1_in_kb += 1
        if fid in covered and fid in ids:
            top3_in_kb += 1
        rows.append({
            "fault": fid,
            "covered": fid in covered,
            "top3": ids,
            "top1": ids[0] if ids else None,
            "similarities": [r.get("similarity") for r in retrieved],
        })

    in_kb_n = len(covered)
    unknown_faults = [16, 17, 18, 19, 20]
    unknown_patterns = {
        fid: rows[fid - 1]["top3"]
        for fid in unknown_faults
    }
    summary = {
        "kb_coverage": {"covered": len(covered), "total": 21, "rate": round(len(covered) / 21, 4)},
        "in_kb_top1_accuracy": round(top1_in_kb / in_kb_n, 4),
        "in_kb_top3_recall": round(top3_in_kb / in_kb_n, 4),
        "unknown_fault_top3": unknown_patterns,
        "rows": rows,
    }

    tex = r"""\begin{table}[htbp]
\centering
\caption{RAG retrieval coverage and controlled failure modes. The knowledge base covers 12 of 21 TEP fault classes; exact-match retrieval is reliable for covered classes but unknown-fault labels collapse to the same nearest-neighbor pattern.}
\label{tab:rag_retrieval_summary}
\begin{tabular}{lrr}
\toprule
Metric & Value & Interpretation \\
\midrule
"""
    tex += f"KB fault-class coverage & {len(covered)}/21 & controlled but incomplete operational KB \\\\\n"
    tex += f"In-KB top-1 retrieval accuracy & {top1_in_kb}/{in_kb_n} & exact fault case is usually first for covered classes \\\\\n"
    tex += f"In-KB top-3 retrieval recall & {top3_in_kb}/{in_kb_n} & exact fault case appears in the candidate set \\\\\n"
    pattern = ", ".join(f"IDV({x})" for x in unknown_patterns[16])
    tex += f"Unknown-fault top-3 pattern & {pattern} & IDV(16)--IDV(20) share the same weak semantic query \\\\\n"
    tex += r"""\bottomrule
\end{tabular}
\end{table}
"""
    return summary, tex


def main() -> None:
    interface_rows, interface_tex = interface_tradeoff_table()
    difficulty, difficulty_tex = difficulty_stratification()
    rag_summary, rag_tex = rag_retrieval_summary()

    out = {
        "interface_tradeoff": interface_rows,
        "difficulty_stratification": difficulty,
        "rag_retrieval_summary": rag_summary,
    }
    with open(OUT_DIR / "research_extensions.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    (OUT_DIR / "table10_interface_tradeoff.tex").write_text(interface_tex, encoding="utf-8")
    (OUT_DIR / "table11_difficulty_strata.tex").write_text(difficulty_tex, encoding="utf-8")
    (OUT_DIR / "table12_rag_retrieval_summary.tex").write_text(rag_tex, encoding="utf-8")

    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"Saved: {OUT_DIR / 'research_extensions.json'}")


if __name__ == "__main__":
    main()


