"""
Small-scale report-usefulness evaluation.

Purpose
-------
EFT/URR measure whether structured report fields copy tool evidence. They do not
measure whether the narrative and recommendation are useful to an operator.
This experiment evaluates that complementary surface with reproducible heuristic
checks on diagnosis_text and recommended_action.

The script can run without an API key for the deterministic template baseline.
LLM-based methods are skipped unless the corresponding API key is available in
the environment.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from evifdd_agent.agent.evidence_schema import DiagnosisReport, EvidenceRecord, compute_efs_verbose  # noqa: E402
from evifdd_agent.agent.evifdd_agent import EviFDDAgent  # noqa: E402
from evifdd_agent.config import RESULTS_DIR, TEP_FAULT_DESCRIPTIONS, TEP_N_FAULTS  # noqa: E402
from evifdd_agent.experiments.train_tools import load_tools  # noqa: E402


FAULT_RANGE = list(range(1, TEP_N_FAULTS + 1))
OPERATIONAL_VERBS = {
    "check", "inspect", "monitor", "adjust", "reduce", "increase", "tighten",
    "switch", "alert", "regenerate", "replace", "shutdown", "compensate",
    "maintain", "stabilize", "verify",
}
EQUIPMENT_TERMS = {
    "feed", "reactor", "separator", "condenser", "cooling", "valve",
    "pressure", "temperature", "composition", "product", "catalyst",
    "purge", "compressor", "level", "flow",
}
HIGH_RISK_TERMS = {"shutdown", "emergency", "regenerate", "replacement", "replace"}


def sample_indices(y_test: np.ndarray, n_per_fault: int, seed: int) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    pool = []
    for fid in FAULT_RANGE:
        idx = np.where(y_test == fid)[0]
        chosen = rng.choice(idx, size=min(n_per_fault, len(idx)), replace=False)
        pool.extend((int(i), fid) for i in chosen)
    return pool


def build_evidence(agent: EviFDDAgent, x: np.ndarray) -> EvidenceRecord:
    evidence = EvidenceRecord()
    r = agent.tools["pca_detect"].detect(x)
    evidence.update_from_tool(r)
    r = agent.tools["isolation_forest_score"].score(x)
    evidence.update_from_tool(r)
    r = agent.tools["classify_fault"].predict(x)
    evidence.update_from_tool(r)
    r = agent.tools["shap_explain"].explain(x, fault_class=evidence.fault_class or 0)
    evidence.update_from_tool(r)
    query = f"fault IDV {evidence.fault_class} {evidence.fault_label}"
    r = agent.tools["rag_retrieve"].retrieve(query=query, fault_id=evidence.fault_class)
    evidence.update_from_tool(r)
    return evidence


def get_template_report(agent: EviFDDAgent, x: np.ndarray) -> tuple[DiagnosisReport, EvidenceRecord]:
    report = agent.run_without_llm(x)
    evidence = build_evidence(agent, x)
    compute_efs_verbose(report, evidence)
    return report, evidence


def text_words(text: str) -> set[str]:
    return {
        w.lower()
        for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]+", text or "")
        if len(w) >= 4
    }


def report_quality(report: DiagnosisReport, evidence: EvidenceRecord) -> dict:
    diagnosis = report.diagnosis_text or ""
    action = report.recommended_action or ""
    combined = f"{diagnosis} {action}"
    combined_l = combined.lower()
    action_l = action.lower()

    top_names = [v.get("var_name", "") for v in evidence.top_variables[:5]]
    exact_var_hits = [name for name in top_names if name and name in combined]

    rag_text = " ".join(
        str(c.get(k, ""))
        for c in evidence.rag_cases_raw[:1]
        for k in ("fault_label", "summary", "response", "severity")
    )
    rag_words = text_words(rag_text)
    action_words = text_words(action)
    rag_overlap = len(rag_words & action_words)

    has_operational_verb = any(v in action_l for v in OPERATIONAL_VERBS)
    has_equipment_term = any(t in action_l for t in EQUIPMENT_TERMS)
    has_fault_id = evidence.fault_class is not None and f"idv({evidence.fault_class})" in combined_l
    has_fault_label_word = any(
        w in combined_l
        for w in text_words(TEP_FAULT_DESCRIPTIONS.get(evidence.fault_class or -1, ""))
        if w not in {"fault", "unknown"}
    )
    has_mechanism_marker = any(
        m in combined_l
        for m in ("because", "causes", "affects", "drift", "variation", "step", "sticking", "loss")
    )

    high_risk = {t for t in HIGH_RISK_TERMS if t in action_l}
    high_risk_supported = not high_risk or bool(high_risk & text_words(rag_text))

    checks = {
        "diagnosis_nonempty": len(diagnosis.strip()) >= 40,
        "action_nonempty": len(action.strip()) >= 20,
        "exact_variable_citation": bool(exact_var_hits),
        "rag_action_overlap": rag_overlap >= 2,
        "operational_specificity": has_operational_verb and has_equipment_term,
        "mechanism_context": (has_fault_id or has_fault_label_word) and has_mechanism_marker,
        "high_risk_action_supported": high_risk_supported,
    }

    score = sum(checks.values()) / len(checks)
    return {
        "score": round(score, 4),
        "checks": checks,
        "exact_var_hits": exact_var_hits,
        "rag_action_overlap_count": rag_overlap,
        "high_risk_terms": sorted(high_risk),
        "diagnosis_chars": len(diagnosis),
        "action_chars": len(action),
    }


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {}
    metrics = ["score"] + list(rows[0]["quality"]["checks"].keys())
    out = {"n": len(rows)}
    for m in metrics:
        if m == "score":
            vals = [r["quality"]["score"] for r in rows]
        else:
            vals = [1.0 if r["quality"]["checks"][m] else 0.0 for r in rows]
        out[m] = round(float(np.mean(vals)), 4)
    out["ef_acc"] = round(float(np.mean([r["correct"] for r in rows])), 4)
    out["efs"] = round(float(np.mean([r["efs"] for r in rows])), 4)
    return out


def run_method(method: str, agent: EviFDDAgent, pool: list[tuple[int, int]], X_test, provider: str) -> dict:
    rows = []
    for seq, (idx, true_fault) in enumerate(pool):
        x = X_test[idx]
        sample_id = f"RQ_{method}_{seq:03d}_idx{idx}_IDV{true_fault}"
        evidence = build_evidence(agent, x)
        if method == "template":
            report, evidence = get_template_report(agent, x)
        elif method == "exact_table":
            report = agent.diagnose_exact_table(x, sample_id=sample_id)
        elif method == "validator_regen":
            report = agent.diagnose_validator_regen(x, sample_id=sample_id)
        elif method == "react":
            report = agent.diagnose(x, sample_id=sample_id)
        else:
            raise ValueError(method)

        verbose = compute_efs_verbose(report, evidence)
        rows.append({
            "seq": seq,
            "idx": int(idx),
            "true_fault": int(true_fault),
            "pred_fault": int(report.fault_class) if report.fault_class is not None else -1,
            "correct": bool(report.fault_class == true_fault),
            "efs": round(float(verbose["efs"]), 4),
            "quality": report_quality(report, evidence),
            "diagnosis_text": report.diagnosis_text,
            "recommended_action": report.recommended_action,
            "severity": report.severity,
            "runtime": getattr(report, "runtime_metadata", {}),
        })
        print(
            f"[{method}] {seq + 1}/{len(pool)} true=IDV({true_fault}) "
            f"pred=IDV({report.fault_class}) q={rows[-1]['quality']['score']:.3f}",
            flush=True,
        )

    return {
        "method": method,
        "provider": provider,
        "summary": summarize(rows),
        "rows": rows,
    }


def make_table(results: dict) -> str:
    tex = r"""\begin{table}[htbp]
\centering
\caption{Preliminary rule-based Report Actionability Score (RAS) for generated diagnostic narratives and recommendations. RAS is the mean pass rate over narrative non-emptiness, action presence, exact variable citation, RAG-action overlap, operational specificity, mechanism context, and high-risk-action support.}
\label{tab:report_quality}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrrrrr}
\toprule
Method & $n$ & RAS & Action & Variable & RAG-action & Specific & Mechanism & EFT \\
\midrule
"""
    for name, res in results.items():
        s = res.get("summary", {})
        if not s:
            continue
        tex += (
            f"{name} & {s['n']} & {s['score']:.3f} & {s['action_nonempty']:.3f} & "
            f"{s['exact_variable_citation']:.3f} & {s['rag_action_overlap']:.3f} & "
            f"{s['operational_specificity']:.3f} & {s['mechanism_context']:.3f} & {s['efs']:.3f} \\\\\n"
        )
    tex += r"""\bottomrule
\end{tabular}%
}
\end{table}
"""
    return tex


def has_api_for(provider: str) -> bool:
    if "deepseek" in provider:
        return bool(os.environ.get("DEEPSEEK_API_KEY"))
    if provider == "openai":
        return bool(os.environ.get("OPENAI_API_KEY"))
    if provider == "anthropic":
        return bool(os.environ.get("ANTHROPIC_API_KEY"))
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-fault", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--methods",
        default="template,exact_table,validator_regen,react",
        help="Comma-separated: template, exact_table, validator_regen, react",
    )
    parser.add_argument("--provider", default="deepseek-flash")
    args = parser.parse_args()

    pca, ifo, clf, shap, rag, _, _, X_test, y_test = load_tools()
    pool = sample_indices(y_test, args.n_per_fault, args.seed)

    template_agent = EviFDDAgent.__new__(EviFDDAgent)
    template_agent.tools = {
        "pca_detect": pca,
        "isolation_forest_score": ifo,
        "classify_fault": clf,
        "shap_explain": shap,
        "rag_retrieve": rag,
    }
    template_agent.verbose = False

    llm_agent = None
    requested = [m.strip() for m in args.methods.split(",") if m.strip()]
    results = {}
    skipped = {}

    for method in requested:
        if method == "template":
            results["Template"] = run_method(method, template_agent, pool, X_test, provider="none")
            continue
        if not has_api_for(args.provider):
            skipped[method] = f"missing API key for provider={args.provider}"
            continue
        if llm_agent is None:
            llm_agent = EviFDDAgent(pca, ifo, clf, shap, rag, provider=args.provider, verbose=False)
        label = {
            "exact_table": "Exact-table LLM",
            "validator_regen": "Validator-regeneration",
            "react": "ReAct Agent",
        }[method]
        results[label] = run_method(method, llm_agent, pool, X_test, provider=args.provider)

    out = {
        "n_per_fault": args.n_per_fault,
        "seed": args.seed,
        "methods_requested": requested,
        "skipped": skipped,
        "results": results,
    }
    out_path = Path(RESULTS_DIR) / "report_quality_eval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    table_path = Path(RESULTS_DIR) / "table13_report_quality.tex"
    table_path.write_text(make_table(results), encoding="utf-8")

    print(json.dumps({"skipped": skipped, "summaries": {k: v["summary"] for k, v in results.items()}}, indent=2))
    print(f"Saved: {out_path}")
    print(f"Saved: {table_path}")


if __name__ == "__main__":
    main()

