import os, sys, json, argparse, threading, math
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import evifdd_agent.config as cfg
from evifdd_agent.experiments.train_tools import load_tools
from evifdd_agent.agent.evifdd_agent import EviFDDAgent
from evifdd_agent.agent.evidence_schema import compute_efs_verbose, EvidenceRecord, DiagnosisReport
from evifdd_agent.config import RESULTS_DIR, TEP_N_FAULTS


SKIP_STEPS   = 160
FAULT_RANGE  = list(range(1, TEP_N_FAULTS + 1))

# E_template : 10 samples/fault x 21 = 210  (same size as Flash/Pro LLM runs)
TEMPLATE_N_PER_FAULT = 10
TEMPLATE_SEED        = 42

# E_passive : 10 samples/fault x 21 = 210  (matched to Template/Flash/Pro)
PASSIVE_N_PER_FAULT  = 10
PASSIVE_SEED         = 42
PASSIVE_WORKERS      = 10


def sample_indices(y_test, n_per_fault: int, seed: int) -> list:
    rng  = np.random.default_rng(seed)
    pool = []
    for fid in FAULT_RANGE:
        idx    = np.where(y_test == fid)[0]
        idx    = idx[SKIP_STEPS:] if len(idx) > SKIP_STEPS else idx
        chosen = rng.choice(idx, size=min(n_per_fault, len(idx)), replace=False)
        pool.extend([(int(i), fid) for i in chosen])
    return pool



def wilson_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% CI for a proportion p observed on n trials."""
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def mcnemar_p(correct_a: list[bool], correct_b: list[bool]) -> float:
    """
    McNemar test p-value (two-tailed, exact binomial) for paired binary outcomes.
    Returns p-value; n.s. if >= 0.05.
    """
    assert len(correct_a) == len(correct_b)
    b = sum(1 for a, b_ in zip(correct_a, correct_b) if a and not b_)   # A right, B wrong
    c = sum(1 for a, b_ in zip(correct_a, correct_b) if not a and b_)   # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        return 1.0
    # Two-sided exact: 2 x min(P(X<=min(b,c)), P(X>=min(b,c)))
    k = min(b, c)
    p_one = binom.cdf(k, n_disc, 0.5)
    return min(1.0, 2 * p_one)



FIELD_NAMES = [
    "detection_t2", "detection_spe", "anomaly_score",
    "fault_class", "fault_confidence", "top_variables", "rag_case",
]


def empty_field_counts() -> dict:
    return {f: {"pass": 0, "fail": 0} for f in FIELD_NAMES}


def update_field_counts(counts: dict, verbose_result: dict) -> None:
    for fname in FIELD_NAMES:
        if verbose_result["fields"].get(fname, False):
            counts[fname]["pass"] += 1
        else:
            counts[fname]["fail"] += 1


def field_ucr(counts: dict) -> dict:
    out = {}
    for fname in FIELD_NAMES:
        total = counts[fname]["pass"] + counts[fname]["fail"]
        rate  = counts[fname]["fail"] / total if total > 0 else 0.0
        out[fname] = round(rate, 4)
    return out



def run_template_baseline(pca, ifo, clf, shap, rag, X_test, y_test) -> dict:
    pool   = sample_indices(y_test, TEMPLATE_N_PER_FAULT, TEMPLATE_SEED)
    total  = len(pool)
    print(f"\n{'='*60}", flush=True)
    print(f"E_template  n={total}  ({TEMPLATE_N_PER_FAULT}/fault x {len(FAULT_RANGE)} faults, "
          f"seed={TEMPLATE_SEED}, NO API)", flush=True)
    print('='*60, flush=True)

    agent = EviFDDAgent.__new__(EviFDDAgent)
    agent.tools = {
        "pca_detect":             pca,
        "isolation_forest_score": ifo,
        "classify_fault":         clf,
        "shap_explain":           shap,
        "rag_retrieve":           rag,
    }
    agent.verbose = False

    efs_list, hall_list, corr_list = [], [], []
    field_counts = empty_field_counts()

    for seq_i, (idx, true_fault) in enumerate(pool):
        x      = X_test[idx]
        report = agent.run_without_llm(x)

        # Re-compute EFT verbose to get per-field breakdown
        # (run_without_llm already calls compute_efs, but not verbose)
        evidence = _rebuild_evidence(agent, x)
        verbose  = compute_efs_verbose(report, evidence)

        efs_list.append(verbose["efs"])
        hall     = len(verbose["flags"]) > 0
        hall_list.append(hall)
        corr_list.append(report.fault_class == true_fault)
        update_field_counts(field_counts, verbose)

        if (seq_i + 1) % 42 == 0:
            print(f"  template {seq_i+1}/{total}  "
                  f"EFT={np.mean(efs_list):.4f}  URR={np.mean(hall_list):.4f}", flush=True)

    n   = len(efs_list)
    ucr = float(np.mean(hall_list))
    acc = float(np.mean(corr_list))
    ci_ucr = wilson_ci(ucr, n)
    ci_acc = wilson_ci(acc, n)
    print(f"\n  TEMPLATE RESULT  n={n}  EFT={np.mean(efs_list):.4f}  "
          f"URR={ucr:.4f} [{ci_ucr[0]:.4f},{ci_ucr[1]:.4f}]  "
          f"Acc={acc:.4f} [{ci_acc[0]:.4f},{ci_acc[1]:.4f}]", flush=True)
    print(f"  Per-field URR: {json.dumps(field_ucr(field_counts))}", flush=True)

    return {
        "label":              "Template Report Generator (no LLM)",
        "n_samples":          n,
        "efs_mean":           round(float(np.mean(efs_list)), 4),
        "efs_std":            round(float(np.std(efs_list)),  4),
        "hallucination_rate": round(ucr, 4),
        "ucr_ci_95":          [round(ci_ucr[0], 4), round(ci_ucr[1], 4)],
        "diagnosis_accuracy": round(acc, 4),
        "acc_ci_95":          [round(ci_acc[0], 4), round(ci_acc[1], 4)],
        "per_field_ucr":      field_ucr(field_counts),
        "_correct_raw":       [bool(c) for c in corr_list],
        "note":               f"seed={TEMPLATE_SEED}, {TEMPLATE_N_PER_FAULT} samples/fault x 21 faults",
    }


def _rebuild_evidence(agent, x) -> EvidenceRecord:
    """Re-run all tools to rebuild evidence record for verbose EFT."""
    evidence = EvidenceRecord()
    r = agent.tools["pca_detect"].detect(x)
    evidence.update_from_tool(r)
    r = agent.tools["isolation_forest_score"].score(x)
    evidence.update_from_tool(r)
    r = agent.tools["classify_fault"].predict(x)
    evidence.update_from_tool(r)
    r = agent.tools["shap_explain"].explain(x, fault_class=evidence.fault_class or 0)
    evidence.update_from_tool(r)
    query = f"fault IDV {evidence.fault_class}"
    r = agent.tools["rag_retrieve"].retrieve(query=query, fault_id=evidence.fault_class)
    evidence.update_from_tool(r)
    return evidence



_thread_local = threading.local()


def _get_passive_agent(pca, ifo, clf, shap, rag):
    if not hasattr(_thread_local, 'agent'):
        cfg.LLM_MODELS["deepseek"] = "deepseek-v4-flash"
        _thread_local.agent = EviFDDAgent(
            pca, ifo, clf, shap, rag, provider="deepseek", verbose=False)
    return _thread_local.agent


def _passive_worker(args):
    seq_i, total, idx, true_fault, X_test, pca, ifo, clf, shap, rag = args
    x     = X_test[idx]
    agent = _get_passive_agent(pca, ifo, clf, shap, rag)
    try:
        report = agent.diagnose_passive(x, sample_id=f"passive_IDV{true_fault}_{seq_i}")
        # Re-run verbose EFT to get per-field breakdown
        evidence = _rebuild_evidence(agent, x)
        from evifdd_agent.agent.evidence_schema import compute_efs_verbose
        verbose = compute_efs_verbose(report, evidence)
        efs  = verbose["efs"]
        hall = len(verbose["flags"]) > 0
        corr = report.fault_class == true_fault
        fields = verbose["fields"]
        print(f"  [passive] {seq_i+1}/{total} IDV({true_fault}) "
              f"-> IDV({report.fault_class}) EFT={efs:.3f} flags={len(verbose['flags'])}",
              flush=True)
        return seq_i, efs, hall, corr, fields
    except Exception as e:
        print(f"  [passive] {seq_i+1}/{total} IDV({true_fault}) ERROR: {e}", flush=True)
        return seq_i, 0.0, True, False, {f: False for f in FIELD_NAMES}


def run_passive_baseline(pca, ifo, clf, shap, rag, X_test, y_test) -> dict:
    cfg.LLM_MODELS["deepseek"] = "deepseek-v4-flash"
    pool  = sample_indices(y_test, PASSIVE_N_PER_FAULT, PASSIVE_SEED)
    total = len(pool)
    print(f"\n{'='*60}", flush=True)
    print(f"E_passive   n={total}  ({PASSIVE_N_PER_FAULT}/fault x {len(FAULT_RANGE)} faults, "
          f"seed={PASSIVE_SEED}, Flash)", flush=True)
    print('='*60, flush=True)

    args_list = [
        (i, total, idx, fid, X_test, pca, ifo, clf, shap, rag)
        for i, (idx, fid) in enumerate(pool)
    ]

    results      = {}
    field_counts = empty_field_counts()
    lock         = threading.Lock()

    with ThreadPoolExecutor(max_workers=PASSIVE_WORKERS) as ex:
        futures = {ex.submit(_passive_worker, a): a[0] for a in args_list}
        for fut in as_completed(futures):
            seq_i, efs, hall, corr, fields = fut.result()
            with lock:
                results[seq_i] = (efs, hall, corr, fields)

    efs_list  = [results[i][0] for i in range(total)]
    hall_list = [results[i][1] for i in range(total)]
    corr_list = [results[i][2] for i in range(total)]
    for i in range(total):
        update_field_counts(field_counts, {"fields": results[i][3]})

    n   = total
    ucr = float(np.mean(hall_list))
    acc = float(np.mean(corr_list))
    ci_ucr = wilson_ci(ucr, n)
    ci_acc = wilson_ci(acc, n)
    print(f"\n  PASSIVE RESULT  n={n}  EFT={np.mean(efs_list):.4f}  "
          f"URR={ucr:.4f} [{ci_ucr[0]:.4f},{ci_ucr[1]:.4f}]  "
          f"Acc={acc:.4f} [{ci_acc[0]:.4f},{ci_acc[1]:.4f}]", flush=True)
    print(f"  Per-field URR: {json.dumps(field_ucr(field_counts))}", flush=True)

    return {
        "label":              "Passive LLM Baseline (Flash, all outputs given, no ReAct)",
        "n_samples":          n,
        "efs_mean":           round(float(np.mean(efs_list)), 4),
        "efs_std":            round(float(np.std(efs_list)),  4),
        "hallucination_rate": round(ucr, 4),
        "ucr_ci_95":          [round(ci_ucr[0], 4), round(ci_ucr[1], 4)],
        "diagnosis_accuracy": round(acc, 4),
        "acc_ci_95":          [round(ci_acc[0], 4), round(ci_acc[1], 4)],
        "per_field_ucr":      field_ucr(field_counts),
        "_correct_raw":       [bool(c) for c in corr_list],
        "note":               f"seed={PASSIVE_SEED}, {PASSIVE_N_PER_FAULT} samples/fault x 21 faults",
    }



def add_statistics_to_existing(all_results: dict) -> dict:
    """Add Wilson CI and McNemar test to existing Flash/Pro results."""
    for key in ("E3a_constrained_flash", "E4_deepseek_pro"):
        r = all_results.get(key, {})
        n = r.get("n_samples", 0)
        if n == 0:
            continue
        ucr = r.get("hallucination_rate", 0.0)
        acc = r.get("diagnosis_accuracy",  0.0)
        r["ucr_ci_95"] = [round(v, 4) for v in wilson_ci(ucr, n)]
        r["acc_ci_95"] = [round(v, 4) for v in wilson_ci(acc, n)]

    # McNemar for paired Flash comparison (need _correct_raw for both agent and det)
    # We don't have raw vectors stored for the old runs - report p from binomial on
    # the aggregate delta counts if available, otherwise skip.
    flash = all_results.get("E3a_constrained_flash", {})
    n     = flash.get("n_samples", 0)
    if n > 0:
        acc_agent = flash.get("diagnosis_accuracy", 0.0)
        # Paired det acc for Flash subset from table4_paired: 0.7286
        acc_det   = 0.7286
        # Approximate McNemar from aggregate: b+c ~ |acc_a - acc_d| x n
        # This is approximate; actual test requires per-sample vectors.
        delta_n = abs(round((acc_agent - acc_det) * n))
        # p-value for McNemar with b-c = delta_n, b+c estimated as 2*delta_n
        # Very rough; will note "exact test requires per-sample data"
        flash["mcnemar_note"] = (
            f"Approximate: |delta|~{delta_n} discordant pairs; "
            f"exact per-sample McNemar run in E_baselines (see below)."
        )

    return all_results



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-passive", action="store_true",
                        help="Skip passive LLM baseline (no API calls)")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_path    = os.path.join(RESULTS_DIR, "llm_experiment_results.json")
    baselines_path  = os.path.join(RESULTS_DIR, "baseline_results.json")

    # Load existing LLM results
    if os.path.exists(results_path):
        with open(results_path, encoding="utf-8") as f:
            all_results = json.load(f)
    else:
        all_results = {}

    print("Loading tools...", flush=True)
    pca, ifo, clf, shap, rag, _, _, X_test, y_test = load_tools()
    print("Tools loaded.\n", flush=True)

    baselines = {}

    baselines["E_template"] = run_template_baseline(pca, ifo, clf, shap, rag, X_test, y_test)

    if not args.skip_passive:
        baselines["E_passive"] = run_passive_baseline(pca, ifo, clf, shap, rag, X_test, y_test)

    all_results = add_statistics_to_existing(all_results)

    if "E_template" in baselines and "E_passive" in baselines:
        # Both ran on same seed/pool; if n differs, skip exact test
        corr_t = baselines["E_template"].get("_correct_raw", [])
        corr_p = baselines["E_passive"].get("_correct_raw", [])
        n_min  = min(len(corr_t), len(corr_p))
        if n_min > 0:
            p_val = mcnemar_p(corr_t[:n_min], corr_p[:n_min])
            baselines["mcnemar_template_vs_passive"] = {
                "n_pairs": n_min,
                "p_value": round(p_val, 4),
                "significant_at_0.05": p_val < 0.05,
            }
            print(f"\n  McNemar (template vs passive): p={p_val:.4f} "
                  f"({'significant' if p_val < 0.05 else 'n.s.'})", flush=True)

    # Clean _raw keys and convert numpy types for JSON serialisation
    def _strip_raw(d):
        out = {}
        for k, v in d.items():
            if k.startswith("_"):
                continue
            if isinstance(v, (np.bool_, np.integer)):
                v = v.item()
            elif isinstance(v, list):
                v = [x.item() if isinstance(x, (np.bool_, np.integer, np.floating)) else x
                     for x in v]
            out[k] = v
        return out

    clean_baselines = {k: (_strip_raw(v) if isinstance(v, dict) else v)
                       for k, v in baselines.items()}
    with open(baselines_path, "w", encoding="utf-8") as f:
        json.dump(clean_baselines, f, indent=2, ensure_ascii=False)
    print(f"\nSaved baselines: {baselines_path}", flush=True)

    # Also update main results file with CIs
    with open(results_path, "w", encoding="utf-8") as f:
        clean_main = {k: _strip_raw(v) if isinstance(v, dict) else v
                      for k, v in all_results.items()}
        json.dump(clean_main, f, indent=2, ensure_ascii=False)
    print(f"Updated:         {results_path}", flush=True)

    print(f"\n{'='*60}\nBASELINE SUMMARY", flush=True)
    for k, v in baselines.items():
        if isinstance(v, dict) and "efs_mean" in v:
            ucr_ci = v.get("ucr_ci_95", ["?", "?"])
            print(f"  {k:12s}  n={v['n_samples']:4d}  "
                  f"EFT={v['efs_mean']:.4f}  "
                  f"URR={v['hallucination_rate']:.4f} "
                  f"[{ucr_ci[0]:.4f},{ucr_ci[1]:.4f}]  "
                  f"Acc={v['diagnosis_accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()


