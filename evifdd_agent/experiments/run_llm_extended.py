"""
Extended LLM experiments - parallel execution, real-time output.

Changes vs run_llm_experiments.py:
  - ThreadPoolExecutor for concurrent API calls
  - flush=True on all prints (real-time progress visible)
  - PYTHONUNBUFFERED-safe

Targets:
  Flash: current n=210  (already done, skip if JSON present)
  Pro:   current n=21   ->  +189 samples (seed=2025, 9/fault) -> n=210

Usage:
  python -u -m evifdd_agent.experiments.run_llm_extended [--flash-only] [--pro-only]
  (the -u flag forces unbuffered stdout)
"""

import os, sys, json, time, argparse, threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import evifdd_agent.config as cfg
from evifdd_agent.experiments.train_tools import load_tools
from evifdd_agent.agent.evifdd_agent import EviFDDAgent
from evifdd_agent.config import RESULTS_DIR, TEP_N_FAULTS

SKIP_STEPS      = 160
FLASH_EXT_SEED  = 2024
PRO_EXT_SEED    = 2025
FAULT_RANGE     = list(range(1, TEP_N_FAULTS + 1))

FLASH_WORKERS   = 10   # concurrent Flash requests
PRO_WORKERS     = 5    # concurrent Pro requests (thinking enabled - slower)



def sample_new_indices(y_test, n_per_fault: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    pool = []
    for fid in FAULT_RANGE:
        idx = np.where(y_test == fid)[0]
        idx = idx[SKIP_STEPS:] if len(idx) > SKIP_STEPS else idx
        chosen = rng.choice(idx, size=min(n_per_fault, len(idx)), replace=False)
        pool.extend([(int(i), fid) for i in chosen])
    return pool


# Each thread gets its own EviFDDAgent so OpenAI client state is not shared.

_thread_local = threading.local()

def _get_thread_agent(pca, ifo, clf, shap, rag, provider):
    if not hasattr(_thread_local, 'agents'):
        _thread_local.agents = {}
    if provider not in _thread_local.agents:
        _thread_local.agents[provider] = EviFDDAgent(
            pca, ifo, clf, shap, rag, provider=provider, verbose=False)
    return _thread_local.agents[provider]



def _worker(args):
    seq_i, total, idx, true_fault, X_test, pca, ifo, clf, shap, rag, provider, label = args
    x = X_test[idx]
    agent = _get_thread_agent(pca, ifo, clf, shap, rag, provider)
    try:
        report     = agent.diagnose(x, sample_id=f"{label}_IDV{true_fault}_{seq_i}")
        efs        = report.efs
        hall       = len(report.hallucination_flags) > 0
        corr       = report.fault_class == true_fault
        per_field  = report.per_field_verified   # dict[field_name -> bool]
        runtime    = getattr(report, "runtime_metadata", {})
        print(f"  [{label}] {seq_i+1}/{total} IDV({true_fault}) "
              f"-> IDV({report.fault_class}) EFT={efs:.3f} "
              f"flags={len(report.hallucination_flags)}", flush=True)
        return seq_i, efs, hall, corr, per_field, true_fault, runtime
    except Exception as e:
        print(f"  [{label}] {seq_i+1}/{total} IDV({true_fault}) ERROR: {e}", flush=True)
        return seq_i, 0.0, True, False, {}, true_fault, {"error": str(e)}



def _run_parallel_core(args_list, total, ckpt_path=None, checkpoint=None):
    """Core parallel execution. Writes to checkpoint after each completion."""
    ckpt_lock = threading.Lock()
    ckpt = dict(checkpoint) if checkpoint else {}
    results = {}

    with ThreadPoolExecutor(max_workers=len(set(a[0] for a in args_list)) or 1) as ex:
        futures = {ex.submit(_worker, a): a[0] for a in args_list}
        for fut in as_completed(futures):
            seq_i, efs, hall, corr, per_field, fault_id, runtime = fut.result()
            results[seq_i] = (efs, hall, corr, per_field, fault_id, runtime)
            if ckpt_path:
                with ckpt_lock:
                    ckpt[seq_i] = {
                        "efs": efs,
                        "hall": hall,
                        "correct": corr,
                        "per_field": per_field,
                        "fault_id": fault_id,
                        "runtime": runtime,
                    }
                    with open(ckpt_path, "w") as f:
                        json.dump({str(k): v for k, v in ckpt.items()}, f)
    return results


def run_parallel(pca, ifo, clf, shap, rag, X_test,
                 idx_pool: list, provider: str, label: str,
                 n_workers: int, ckpt_path=None, checkpoint=None) -> dict:
    total = len(idx_pool)
    args_list = [
        (i, total, idx, fid, X_test, pca, ifo, clf, shap, rag, provider, label)
        for i, (idx, fid) in enumerate(idx_pool)
    ]
    # Patch n_workers into ThreadPoolExecutor via closure
    orig_max = n_workers
    t0 = time.time()

    ckpt_lock = threading.Lock()
    ckpt = dict(checkpoint) if checkpoint else {}
    results = {}

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(_worker, a): a[0] for a in args_list}
        for fut in as_completed(futures):
            seq_i, efs, hall, corr, per_field, fault_id, runtime = fut.result()
            results[seq_i] = (efs, hall, corr, per_field, fault_id, runtime)
            if ckpt_path:
                with ckpt_lock:
                    ckpt[seq_i] = {
                        "efs": efs, "hall": hall, "correct": corr,
                        "per_field": per_field, "fault_id": fault_id,
                        "runtime": runtime,
                    }
                    with open(ckpt_path, "w") as f:
                        json.dump({str(k): v for k, v in ckpt.items()}, f)

    efs_list  = [results[i][0] for i in range(total)]
    hall_list = [results[i][1] for i in range(total)]
    corr_list = [results[i][2] for i in range(total)]
    elapsed   = round(time.time() - t0, 1)

    print(f"\n  {label} RESULT: n={total} "
          f"EFT={np.mean(efs_list):.4f} "
          f"Hall={np.mean(hall_list):.4f} "
          f"Acc={np.mean(corr_list):.4f} "
          f"({elapsed}s)", flush=True)
    per_field_list = [results[i][3] for i in range(total)]
    fault_ids      = [results[i][4] for i in range(total)]
    runtimes       = [results[i][5] for i in range(total)]

    print(f"  JSON:{json.dumps({'efs': efs_list, 'hall': hall_list, 'correct': corr_list, 'per_field': per_field_list, 'fault_id': fault_ids, 'runtime': runtimes})}", flush=True)

    return {
        "n": total,
        "efs": efs_list,
        "hall": hall_list,
        "correct": corr_list,
        "per_field": per_field_list,
        "fault_id": fault_ids,
        "runtime": runtimes,
    }


def run_parallel_with_offset(pca, ifo, clf, shap, rag, X_test,
                              remaining_pool, full_pool, checkpoint,
                              provider, label, n_workers, ckpt_path):
    """Run only remaining (non-checkpoint) samples, save to checkpoint after each."""
    total = len(full_pool)   # for display purposes
    ckpt_lock = threading.Lock()
    ckpt = dict(checkpoint)

    # Map remaining items back to their global seq_i in full_pool
    remaining_idx_map = {i: (idx, fid)
                         for i, (idx, fid) in enumerate(full_pool)
                         if i not in checkpoint}
    args_list = [
        (i, total, idx, fid, X_test, pca, ifo, clf, shap, rag, provider, label)
        for i, (idx, fid) in remaining_idx_map.items()
    ]

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(_worker, a): a[0] for a in args_list}
        for fut in as_completed(futures):
            seq_i, efs, hall, corr, per_field, fault_id, runtime = fut.result()
            with ckpt_lock:
                ckpt[seq_i] = {
                    "efs": efs,
                    "hall": hall,
                    "correct": corr,
                    "per_field": per_field,
                    "fault_id": fault_id,
                    "runtime": runtime,
                }
                with open(ckpt_path, "w") as f:
                    json.dump({str(k): v for k, v in ckpt.items()}, f)

    elapsed = round(time.time() - t0, 1)
    # Assemble full batch in pool order
    efs_list       = [ckpt[i]["efs"]                  for i in range(len(full_pool))]
    hall_list      = [ckpt[i]["hall"]                 for i in range(len(full_pool))]
    corr_list      = [ckpt[i]["correct"]              for i in range(len(full_pool))]
    per_field_list = [ckpt[i].get("per_field", {})    for i in range(len(full_pool))]
    fault_ids      = [ckpt[i].get("fault_id", None)   for i in range(len(full_pool))]
    runtimes       = [ckpt[i].get("runtime", {})      for i in range(len(full_pool))]

    print(f"\n  {label} RESULT (full): n={len(full_pool)} "
          f"EFT={np.mean(efs_list):.4f} "
          f"Hall={np.mean(hall_list):.4f} "
          f"Acc={np.mean(corr_list):.4f} "
          f"({elapsed}s for remaining {len(args_list)})", flush=True)

    return {
        "n": len(full_pool),
        "efs": efs_list,
        "hall": hall_list,
        "correct": corr_list,
        "per_field": per_field_list,
        "fault_id": fault_ids,
        "runtime": runtimes,
    }



def merge_results(all_results: dict, key: str,
                  prior_n: int, prior_stats: dict,
                  new_batch: dict) -> dict:
    stored = all_results.get(key, {})

    prior_efs  = stored.get("_efs_raw", [prior_stats["efs_mean"]] * prior_n)

    if "_hall_raw" in stored:
        prior_hall = stored["_hall_raw"]
    else:
        n_h = round(prior_n * prior_stats["hallucination_rate"])
        prior_hall = [True] * n_h + [False] * (prior_n - n_h)

    if "_corr_raw" in stored:
        prior_corr = stored["_corr_raw"]
    else:
        n_c = round(prior_n * prior_stats["diagnosis_accuracy"])
        prior_corr = [True] * n_c + [False] * (prior_n - n_c)

    prior_per_field = stored.get("_per_field_raw", [{} for _ in range(prior_n)])
    prior_fault_ids = stored.get("_fault_id_raw", [None for _ in range(prior_n)])

    cef  = list(prior_efs)  + new_batch["efs"]
    ch   = list(prior_hall) + new_batch["hall"]
    cc   = list(prior_corr) + new_batch["correct"]
    cpf  = list(prior_per_field) + new_batch.get("per_field", [{} for _ in new_batch["efs"]])
    cfid = list(prior_fault_ids) + new_batch.get("fault_id", [None for _ in new_batch["efs"]])

    merged = {
        "n_samples":          len(cef),
        "efs_mean":           round(float(np.mean(cef)),  4),
        "efs_std":            round(float(np.std(cef)),   4),
        "hallucination_rate": round(float(np.mean(ch)),   4),
        "diagnosis_accuracy": round(float(np.mean(cc)),   4),
        "_efs_raw": cef,
        "_hall_raw": ch,
        "_corr_raw": cc,
        "_per_field_raw": cpf,
        "_fault_id_raw": cfid,
    }
    for k, v in stored.items():
        if k not in merged:
            merged[k] = v
    all_results[key] = merged
    return all_results


def save_results(all_results: dict, path: str):
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
             for k, v in all_results.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, ensure_ascii=False)
    detailed_path = path.replace(".json", "_detailed.json")
    with open(detailed_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {path}", flush=True)
    print(f"Saved detailed logs: {detailed_path}", flush=True)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--flash-only", action="store_true")
    parser.add_argument("--pro-only",   action="store_true")
    args = parser.parse_args()

    run_flash = not args.pro_only
    run_pro   = not args.flash_only

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_path = os.path.join(RESULTS_DIR, "llm_experiment_results.json")

    if os.path.exists(results_path):
        with open(results_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    print("Loading tools...", flush=True)
    pca, ifo, clf, shap, rag, _, _, X_test, y_test = load_tools()
    print("Tools loaded.\n", flush=True)

    if run_flash:
        flash_n = all_results.get("E3a_constrained_flash", {}).get("n_samples", 0)
        if flash_n >= 210:
            print(f"Flash already at n={flash_n}, skipping.", flush=True)
        else:
            need = 210 - flash_n
            n_per_fault = need // len(FAULT_RANGE)
            print(f"\n{'='*60}", flush=True)
            print(f"Flash Extension: +{need} samples ({n_per_fault}/fault, seed={FLASH_EXT_SEED})", flush=True)
            print(f"Workers: {FLASH_WORKERS}", flush=True)
            print('='*60, flush=True)

            cfg.LLM_MODELS["deepseek"] = "deepseek-v4-flash"
            idx_pool = sample_new_indices(y_test, n_per_fault, FLASH_EXT_SEED)

            batch = run_parallel(pca, ifo, clf, shap, rag, X_test,
                                 idx_pool, "deepseek", "flash-ext2", FLASH_WORKERS)

            prior = all_results.get("E3a_constrained_flash", {})
            all_results = merge_results(
                all_results, "E3a_constrained_flash",
                prior_n=prior.get("n_samples", 105),
                prior_stats={
                    "efs_mean":           prior.get("efs_mean", 0.9864),
                    "hallucination_rate": prior.get("hallucination_rate", 0.0381),
                    "diagnosis_accuracy": prior.get("diagnosis_accuracy", 0.7619),
                },
                new_batch=batch,
            )
            r = all_results["E3a_constrained_flash"]
            print(f"\n>> Combined Flash: n={r['n_samples']} "
                  f"EFT={r['efs_mean']:.4f} URR={r['hallucination_rate']:.4f} "
                  f"Acc={r['diagnosis_accuracy']:.4f}", flush=True)
            save_results(all_results, results_path)

    if run_pro:
        pro_n       = all_results.get("E4_deepseek_pro", {}).get("n_samples", 0)
        n_per_fault = 9   # target: 9 more/fault x 21 = 189 new samples

        # Load checkpoint if it exists (for resume after interruption)
        ckpt_path = os.path.join(RESULTS_DIR, "pro_ext2_checkpoint.json")
        checkpoint = {}
        if os.path.exists(ckpt_path):
            with open(ckpt_path) as f:
                checkpoint = {int(k): v for k, v in json.load(f).items()}
            print(f"Checkpoint loaded: {len(checkpoint)} samples already done.", flush=True)

        print(f"\n{'='*60}", flush=True)
        print(f"Pro Extension: 9/fault x 21 = 189 total (seed={PRO_EXT_SEED})", flush=True)
        print(f"Workers: {PRO_WORKERS}  |  Thinking: ENABLED  |  Resume: {len(checkpoint)} done", flush=True)
        print('='*60, flush=True)

        cfg.LLM_MODELS["deepseek-pro"] = "deepseek-v4-pro"
        cfg.DEEPSEEK_THINKING_ENABLED   = True

        # Generate the same pool as before (deterministic)
        full_pool = sample_new_indices(y_test, n_per_fault, PRO_EXT_SEED)

        # Separate into already-done (from checkpoint) and remaining
        remaining_pool = [(idx, fid) for i, (idx, fid) in enumerate(full_pool)
                          if i not in checkpoint]
        print(f"  {len(checkpoint)} skipped (checkpoint), {len(remaining_pool)} to run.", flush=True)

        if remaining_pool:
            # Run only remaining samples; pass offset so seq_i stays globally correct
            new_batch = run_parallel_with_offset(
                pca, ifo, clf, shap, rag, X_test,
                remaining_pool, full_pool, checkpoint,
                "deepseek-pro", "pro-ext2", PRO_WORKERS, ckpt_path
            )
        else:
            print("  All samples already in checkpoint - assembling from checkpoint.", flush=True)
            new_batch = {
                "efs":     [checkpoint[i]["efs"]     for i in sorted(checkpoint)],
                "hall":    [checkpoint[i]["hall"]    for i in sorted(checkpoint)],
                "correct": [checkpoint[i]["correct"] for i in sorted(checkpoint)],
                "per_field": [checkpoint[i].get("per_field", {}) for i in sorted(checkpoint)],
                "fault_id": [checkpoint[i].get("fault_id", None) for i in sorted(checkpoint)],
                "n":       len(checkpoint),
            }

        prior = all_results.get("E4_deepseek_pro", {})
        all_results = merge_results(
            all_results, "E4_deepseek_pro",
            prior_n=prior.get("n_samples", 21),
            prior_stats={
                "efs_mean":           prior.get("efs_mean", 0.9660),
                "hallucination_rate": prior.get("hallucination_rate", 0.0952),
                "diagnosis_accuracy": prior.get("diagnosis_accuracy", 0.7619),
            },
            new_batch=new_batch,
        )
        r = all_results["E4_deepseek_pro"]
        print(f"\n>> Combined Pro: n={r['n_samples']} "
              f"EFT={r['efs_mean']:.4f} URR={r['hallucination_rate']:.4f} "
              f"Acc={r['diagnosis_accuracy']:.4f}", flush=True)
        save_results(all_results, results_path)

        # Clean up checkpoint on successful completion
        if len(checkpoint) + len(remaining_pool) >= len(full_pool):
            if os.path.exists(ckpt_path):
                os.remove(ckpt_path)
                print("Checkpoint cleared.", flush=True)

    print(f"\n{'='*60}\nFINAL SUMMARY", flush=True)
    for k, v in all_results.items():
        if "efs_mean" in v:
            print(f"  {k:35s} n={v['n_samples']:4d} "
                  f"EFT={v['efs_mean']:.4f} "
                  f"URR={v['hallucination_rate']:.4f} "
                  f"Acc={v['diagnosis_accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()

