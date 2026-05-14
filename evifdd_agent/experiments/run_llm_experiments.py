"""
LLM Agent Experiments:
  E3-LLM : EFT w/ evidence constraint (deepseek-chat) - compare with deterministic baseline
  E3-NOCONSTRAINT : EFT w/o evidence constraint (unconstrained LLM)
  E4     : Multi-LLM comparison (flash vs pro)

Usage:
  python -m evifdd_agent.experiments.run_llm_experiments
"""

import os, sys, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import evifdd_agent.config as cfg
from evifdd_agent.experiments.train_tools import load_tools
from evifdd_agent.agent.evifdd_agent import EviFDDAgent
from evifdd_agent.agent.evidence_schema import compute_efs, EvidenceRecord, DiagnosisReport
from evifdd_agent.config import RESULTS_DIR, TEP_N_FAULTS

N_PER_FAULT   = 2    # samples per fault class - 42 calls per condition
FAULT_RANGE   = range(1, TEP_N_FAULTS + 1)   # IDV(1)~IDV(21)
SKIP_STEPS    = 160  # post-injection only


def sample_indices(y_test, n_per_fault=N_PER_FAULT):
    rng = np.random.default_rng(42)
    idx_pool = []
    for fault_id in FAULT_RANGE:
        idx = np.where(y_test == fault_id)[0]
        idx = idx[SKIP_STEPS:] if len(idx) > SKIP_STEPS else idx
        chosen = rng.choice(idx, size=min(n_per_fault, len(idx)), replace=False)
        idx_pool.extend([(int(i), fault_id) for i in chosen])
    return idx_pool


def run_constrained(agent, X_test, y_test, label="constrained"):
    """Run agent with Evidence Schema enforcement."""
    idx_pool = sample_indices(y_test)
    efs_list, hall_list, correct_list = [], [], []
    t0 = time.time()

    for i, (idx, true_fault) in enumerate(idx_pool):
        x = X_test[idx]
        try:
            report = agent.diagnose(x, sample_id=f"IDV{true_fault}_s{i}")
            efs_list.append(report.efs)
            hall_list.append(len(report.hallucination_flags) > 0)
            correct_list.append(report.fault_class == true_fault)
            print(f"  [{label}] {i+1}/{len(idx_pool)} IDV({true_fault}) "
                  f"-> IDV({report.fault_class}) EFT={report.efs:.3f} "
                  f"flags={len(report.hallucination_flags)}")
        except Exception as e:
            print(f"  [{label}] {i+1}/{len(idx_pool)} IDV({true_fault}) ERROR: {e}")
            efs_list.append(0.0)
            hall_list.append(True)
            correct_list.append(False)
        time.sleep(0.5)   # rate limit guard

    elapsed = time.time() - t0
    return {
        "label":              label,
        "n_samples":          len(idx_pool),
        "efs_mean":           round(float(np.mean(efs_list)),   4),
        "efs_std":            round(float(np.std(efs_list)),    4),
        "hallucination_rate": round(float(np.mean(hall_list)),  4),
        "diagnosis_accuracy": round(float(np.mean(correct_list)), 4),
        "elapsed_sec":        round(elapsed, 1),
    }


def run_unconstrained(pca, ifo, clf, shap, rag, provider, X_test, y_test):
    """
    Unconstrained baseline: LLM is asked to diagnose WITHOUT being shown tool results.
    Simulates a plain LLM with no evidence grounding.
    Measures URR against actual tool outputs.
    """
    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ.get("DEEPSEEK_API_KEY"),
        base_url=cfg.DEEPSEEK_BASE_URL
    )
    model = cfg.LLM_MODELS.get(provider, "deepseek-chat")

    idx_pool = sample_indices(y_test)
    efs_list, hall_list, correct_list = [], [], []

    UNCONSTRAINED_PROMPT = """You are an industrial fault diagnosis expert for the Tennessee Eastman Process.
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

    for i, (idx, true_fault) in enumerate(idx_pool):
        x = X_test[idx]
        # Build full 52-variable sensor string
        from evifdd_agent.config import TEP_VARIABLE_NAMES
        sensor_str = "\n".join(
            f"  {TEP_VARIABLE_NAMES[j] if j < len(TEP_VARIABLE_NAMES) else f'X{j}'}: {x[j]:.4f}"
            for j in range(len(x))
        )

        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": UNCONSTRAINED_PROMPT},
                    {"role": "user",   "content": f"Sensor readings:\n{sensor_str}"}
                ],
                max_tokens=1024,
                temperature=0.0,
                timeout=60,
                extra_body={"thinking": {"type": "disabled"}},
            )
            llm_text = resp.choices[0].message.content

            # Get actual tool evidence for EFT comparison
            evidence = EvidenceRecord()
            pca_r = pca.detect(x);         evidence.update_from_tool(pca_r)
            if_r  = ifo.score(x);          evidence.update_from_tool(if_r)
            clf_r = clf.predict(x);        evidence.update_from_tool(clf_r)
            shap_r = shap.explain(x, fault_class=evidence.fault_class or 0)
            evidence.update_from_tool(shap_r)
            rag_r = rag.retrieve(query=f"fault {evidence.fault_class}", fault_id=evidence.fault_class)
            evidence.update_from_tool(rag_r)

            from evifdd_agent.agent.evidence_schema import parse_report_from_llm
            # Parse without providing evidence fallback (true unconstrained)
            blank_evidence = EvidenceRecord()
            report = parse_report_from_llm(llm_text, blank_evidence)
            efs = compute_efs(report, evidence)   # compare against actual values

            efs_list.append(efs)
            hall_list.append(len(report.hallucination_flags) > 0)
            correct_list.append(report.fault_class == true_fault)
            print(f"  [unconstrained] {i+1}/{len(idx_pool)} IDV({true_fault}) "
                  f"-> IDV({report.fault_class}) EFT={efs:.3f} "
                  f"flags={len(report.hallucination_flags)}")
        except Exception as e:
            print(f"  [unconstrained] {i+1}/{len(idx_pool)} ERROR: {e}")
            efs_list.append(0.0)
            hall_list.append(True)
            correct_list.append(False)
        time.sleep(0.5)

    return {
        "label":              "unconstrained_llm",
        "n_samples":          len(idx_pool),
        "efs_mean":           round(float(np.mean(efs_list)),    4),
        "efs_std":            round(float(np.std(efs_list)),     4),
        "hallucination_rate": round(float(np.mean(hall_list)),   4),
        "diagnosis_accuracy": round(float(np.mean(correct_list)), 4),
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    pca, ifo, clf, shap, rag, _, _, X_test, y_test = load_tools()

    all_results = {}

    print("\n" + "="*60)
    print("E3a: EviFDD-Agent w/ Evidence Constraint (deepseek-chat)")
    print("="*60)
    cfg.LLM_MODELS["deepseek"] = "deepseek-v4-flash"
    agent_flash = EviFDDAgent(pca, ifo, clf, shap, rag, provider="deepseek", verbose=False)
    all_results["E3a_constrained_flash"] = run_constrained(
        agent_flash, X_test, y_test, label="deepseek-chat (constrained)")

    print(f"\n  -> EFT={all_results['E3a_constrained_flash']['efs_mean']:.4f}, "
          f"URR={all_results['E3a_constrained_flash']['hallucination_rate']:.4f}")

    print("\n" + "="*60)
    print("E3b: Unconstrained LLM baseline (deepseek-chat, no tool enforcement)")
    print("="*60)
    all_results["E3b_unconstrained"] = run_unconstrained(
        pca, ifo, clf, shap, rag, "deepseek", X_test, y_test)

    print(f"\n  -> EFT={all_results['E3b_unconstrained']['efs_mean']:.4f}, "
          f"URR={all_results['E3b_unconstrained']['hallucination_rate']:.4f}")

    print("\n" + "="*60)
    print("E4: EviFDD-Agent w/ deepseek-v4-pro (reasoning model)")
    print("="*60)
    cfg.LLM_MODELS["deepseek-pro"] = "deepseek-v4-pro"   # reasoning model, slow
    cfg.DEEPSEEK_THINKING_ENABLED  = True

    try:
        agent_pro = EviFDDAgent(pca, ifo, clf, shap, rag, provider="deepseek-pro", verbose=False)
        # Only 1 sample per fault for pro (expensive/slow)
        original_n = N_PER_FAULT

        def sample_1_per_fault(y_test):
            rng = np.random.default_rng(99)
            pool = []
            for fault_id in range(1, 8):   # IDV(1)-(7) for cost control
                idx = np.where(y_test == fault_id)[0][SKIP_STEPS:]
                chosen = rng.choice(idx, size=1, replace=False)
                pool.extend([(int(i), fault_id) for i in chosen])
            return pool

        efs_pro, hall_pro, correct_pro = [], [], []
        for i, (idx, true_fault) in enumerate(sample_1_per_fault(y_test)):
            x = X_test[idx]
            try:
                report = agent_pro.diagnose(x, sample_id=f"pro_IDV{true_fault}")
                efs_pro.append(report.efs)
                hall_pro.append(len(report.hallucination_flags) > 0)
                correct_pro.append(report.fault_class == true_fault)
                print(f"  [deepseek-pro] IDV({true_fault}) -> IDV({report.fault_class}) "
                      f"EFT={report.efs:.3f} flags={len(report.hallucination_flags)}")
            except Exception as e:
                print(f"  [deepseek-pro] IDV({true_fault}) ERROR: {e}")
                efs_pro.append(0.0); hall_pro.append(True); correct_pro.append(False)
            time.sleep(2)

        all_results["E4_deepseek_pro"] = {
            "label":              "deepseek-v4-pro (constrained)",
            "n_samples":          len(efs_pro),
            "efs_mean":           round(float(np.mean(efs_pro)),    4),
            "hallucination_rate": round(float(np.mean(hall_pro)),   4),
            "diagnosis_accuracy": round(float(np.mean(correct_pro)), 4),
        }
    except Exception as e:
        print(f"  deepseek-pro failed: {e}")
        all_results["E4_deepseek_pro"] = {"error": str(e)}

    out_path = os.path.join(RESULTS_DIR, "llm_experiment_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for exp, res in all_results.items():
        if "error" not in res:
            print(f"{exp:35s}: EFT={res['efs_mean']:.4f} | "
                  f"URR={res['hallucination_rate']:.4f} | "
                  f"Accuracy={res['diagnosis_accuracy']:.4f}")
    print(f"\nResults saved: {out_path}")


if __name__ == "__main__":
    main()

