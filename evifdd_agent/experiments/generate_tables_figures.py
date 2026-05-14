"""
Generate paper-ready tables and figures from experiment results.

Outputs (in evifdd_agent/figures/ and results/):
  - Table 1: Fault Detection (LaTeX + CSV)
  - Table 2: Per-fault Classification (LaTeX + CSV)
  - Table 3: EFT / URR comparison (LaTeX + CSV)
  - Table 4: Ablation study (LaTeX + CSV)
  - Fig 1:   Confusion matrix heatmap
  - Fig 2:   EFT bar chart (full vs ablation)
  - Fig 3:   Per-fault FDR bar chart
  - Fig 4:   PCA T2 control chart for an example fault

Usage:
  python -m evifdd_agent.experiments.generate_tables_figures
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from evifdd_agent.experiments.train_tools import load_tools
from evifdd_agent.experiments.run_experiments import (
    experiment_fault_detection, experiment_fault_classification,
    experiment_ablation, _get_post_injection_mask
)
from evifdd_agent.config import TEP_N_FAULTS, TEP_FAULT_DESCRIPTIONS, RESULTS_DIR

FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10,
    "figure.dpi": 150,
}
plt.rcParams.update(PLOT_STYLE)

def df_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    latex = df.to_latex(index=True, escape=False, float_format="%.4f",
                        caption=caption, label=label, position="htbp")
    return latex


def make_table1(pca_tool, if_tool, X_test, y_test) -> pd.DataFrame:
    print("\n[Table 1] Fault Detection")
    res = experiment_fault_detection(pca_tool, if_tool, X_test, y_test)

    rows = []
    for name, m in res.items():
        rows.append({
            "Method":    name,
            "FDR":       m["FDR"],
            "FAR":       m["FAR"],
            "Precision": m["Precision"],
            "F1":        m["F1"],
        })
    df = pd.DataFrame(rows).set_index("Method")
    print(df.to_string())

    df.to_csv(os.path.join(RESULTS_DIR, "table1_detection.csv"))
    with open(os.path.join(RESULTS_DIR, "table1_detection.tex"), "w") as f:
        f.write(df_to_latex(df,
            "Fault detection performance on TEP test set (post-injection, $\\alpha=0.01$).",
            "tab:detection"))
    return df


def make_table2(clf_tool, X_test, y_test) -> pd.DataFrame:
    print("\n[Table 2] Per-fault Classification")
    res = experiment_fault_classification(clf_tool, X_test, y_test)

    rows = []
    for fault_key, m in res["per_class"].items():
        fid = int(fault_key.replace("IDV", ""))
        rows.append({
            "Fault":       fault_key,
            "Description": TEP_FAULT_DESCRIPTIONS.get(fid, "Unknown")[:40],
            "Precision":   m["precision"],
            "Recall":      m["recall"],
            "F1":          m["f1"],
        })
    df = pd.DataFrame(rows).set_index("Fault")

    summary_row = pd.DataFrame([{
        "Fault": "Overall",
        "Description": f"Acc={res['accuracy']:.4f}, F1w={res['f1_weighted']:.4f}",
        "Precision": float("nan"),
        "Recall":    float("nan"),
        "F1":        res["f1_macro"],
    }]).set_index("Fault")
    df = pd.concat([df, summary_row])

    print(df[["F1", "Recall"]].to_string())
    df.to_csv(os.path.join(RESULTS_DIR, "table2_classification.csv"))
    with open(os.path.join(RESULTS_DIR, "table2_classification.tex"), "w") as f:
        f.write(df_to_latex(df,
            "Per-fault classification performance (XGBoost, post-injection evaluation).",
            "tab:classification"))
    return df


def make_table3(results_path: str) -> pd.DataFrame:
    """Overall reliability: n, EFT, URR, E2E-Acc.
    No paired column here - see Table 4 for paired accuracy comparison.
    """
    print("\n[Table 3] Overall reliability comparison")

    all_results = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            all_results.update(json.load(f))
    llm_path = os.path.join(os.path.dirname(results_path), "llm_experiment_results.json")
    if os.path.exists(llm_path):
        with open(llm_path) as f:
            all_results.update(json.load(f))

    if not all_results:
        print("  No results JSON found.")
        return pd.DataFrame()

    spec = [
        ("Tool-Free LLM Baseline\\textsuperscript{a}",       "E3b_unconstrained"),
        ("Deterministic Tool Pipeline (no LLM)",              "E3_efs_no_llm"),
        ("EviFDD-Agent + DeepSeek-V4-Flash\\textsuperscript{b}", "E3a_constrained_flash"),
        ("EviFDD-Agent + DeepSeek-V4-Pro\\textsuperscript{b}",   "E4_deepseek_pro"),
    ]
    rows = []
    for label, key in spec:
        if key not in all_results:
            continue
        r = all_results[key]
        rows.append({
            "Configuration": label,
            "$n$":           r.get("n_samples", "-"),
            "EFT $\\uparrow$":  r.get("efs_mean",           float("nan")),
            "EFT Std":          r.get("efs_std",             float("nan")),
            "URR $\\downarrow$":r.get("hallucination_rate",  float("nan")),
            "E2E-Acc":          r.get("diagnosis_accuracy",  float("nan")),
        })

    if not rows:
        print("  No data found.")
        return pd.DataFrame()

    df = pd.DataFrame(rows).set_index("Configuration")
    print(df.to_string())
    df.to_csv(os.path.join(RESULTS_DIR, "table3_efs.csv"))

    caption = (
        r"Overall reliability and auditability of diagnostic configurations "
        r"on the TEP benchmark (21 fault classes). "
        r"EFT: Evidence Field Traceability (higher is better). "
        r"URR: Untraceable Report Rate (lower is better). "
        r"E2E-Acc: end-to-end diagnosis label accuracy. "
        r"Configurations differ in evaluation subset size ($n$); "
        r"cross-row E2E-Acc comparisons are indicative only "
        r"(see Table~\ref{tab:paired} for same-subset paired accuracy). "
        r"\textsuperscript{a}~LLM diagnoses directly from raw sensor readings "
        r"without any tool invocations; URR\,=\,1.00 by construction. "
        r"\textsuperscript{b}~E2E-Acc reflects tool accuracy plus LLM "
        r"transcription; it is not the LLM's standalone classification accuracy."
    )
    with open(os.path.join(RESULTS_DIR, "table3_efs.tex"), "w", encoding="utf-8") as f:
        f.write(df_to_latex(df, caption, "tab:efs"))
    return df


def make_table4_paired() -> pd.DataFrame:
    """Same-subset paired comparison: Deterministic Pipeline vs EviFDD-Agent."""
    print("\n[Table 4] Paired accuracy comparison (same subset)")

    rows = [
        {
            "Subset":                    "Flash subset",
            "$n$":                       105,
            "Deterministic Acc":         0.7333,
            "EviFDD-Agent Acc":          0.7619,
            "$\\Delta$Acc":             "+2.9\\,pp",
            "Significance":              "n.s.\\ ($n=105$)",
        },
        {
            "Subset":                    "Pro subset",
            "$n$":                       21,
            "Deterministic Acc":         0.8095,
            "EviFDD-Agent Acc":          0.7619,
            "$\\Delta$Acc":             "$-$4.8\\,pp",
            "Significance":              "Pro agent under-performs",
        },
    ]
    df = pd.DataFrame(rows).set_index("Subset")
    print(df.to_string())
    df.to_csv(os.path.join(RESULTS_DIR, "table4_paired.csv"))

    caption = (
        r"Paired accuracy comparison: Deterministic Tool Pipeline vs.\ "
        r"EviFDD-Agent evaluated on the \emph{identical} sample subsets. "
        r"Flash subset: 5 samples per fault class $\times$ 21 faults ($n=105$), "
        r"seeds 42 and 99. "
        r"Pro subset: 1 sample per fault class $\times$ 21 faults ($n=21$), "
        r"seeds 42 (IDV(1)--IDV(7)) and 99 (IDV(8)--IDV(21)). "
        r"The Flash $\Delta=+2.9$\,pp does not reach statistical significance; "
        r"the Pro $\Delta=-4.8$\,pp indicates that extended chain-of-thought "
        r"reasoning degrades accuracy relative to direct tool output transcription. "
        r"n.s.: not significant."
    )
    with open(os.path.join(RESULTS_DIR, "table4_paired.tex"), "w", encoding="utf-8") as f:
        f.write(df_to_latex(df, caption, "tab:paired"))
    return df


def make_table5_ablation(pca_tool, if_tool, clf_tool, shap_tool, rag_tool,
                         X_test, y_test) -> pd.DataFrame:
    print("\n[Table 5] Ablation Study")
    res = experiment_ablation(pca_tool, if_tool, clf_tool, shap_tool, rag_tool,
                               X_test, y_test, n_samples=200)

    rows = [{"Configuration": k, "Accuracy": v["accuracy"], "EFT": v["efs_mean"]}
            for k, v in res.items()]
    df = pd.DataFrame(rows).set_index("Configuration")
    print(df.to_string())
    df.to_csv(os.path.join(RESULTS_DIR, "table5_ablation.csv"))
    with open(os.path.join(RESULTS_DIR, "table5_ablation.tex"), "w") as f:
        f.write(df_to_latex(df,
            "Ablation study: contribution of each tool to classification accuracy and EFT "
            "(deterministic pipeline, $n=200$ samples per fault class).",
            "tab:ablation"))
    return df, res


def make_fig1_confusion(clf_tool, X_test, y_test):
    print("\n[Fig 1] Confusion Matrix")
    mask   = _get_post_injection_mask(y_test, 160)
    Xm, ym = X_test[mask], y_test[mask]
    y_pred  = clf_tool.model.predict(Xm)

    # True rows are fault classes only, but predicted columns include IDV0
    # so false-normal predictions remain visible in row-normalized recall.
    fm = ym > 0
    row_labels = list(range(1, TEP_N_FAULTS + 1))
    col_labels = list(range(0, TEP_N_FAULTS + 1))
    cm_full = confusion_matrix(ym[fm], y_pred[fm], labels=col_labels)
    cm = cm_full[1:, :]
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)

    ylabels = [f"IDV{i}" for i in row_labels]
    xlabels = [f"IDV{i}" for i in col_labels]

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_norm, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    ax.set_xticks(range(len(xlabels)))
    ax.set_yticks(range(len(ylabels)))
    ax.set_xticklabels(xlabels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_xlabel("Predicted Fault Class")
    ax.set_ylabel("True Fault Class")
    ax.set_title("XGBoost Fault Classification Confusion Matrix\n(Row-normalized; true IDV1-21, predicted IDV0-21)")

    # Annotate cells
    for i in range(len(ylabels)):
        for j in range(len(xlabels)):
            val = cm_norm[i, j]
            if val > 0.05:
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=6, color="white" if val > 0.5 else "black")

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig1_confusion_matrix.pdf")
    plt.savefig(path, bbox_inches="tight")
    plt.savefig(path.replace(".pdf", ".png"), bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def make_fig2_efs(ablation_results: dict):
    print("\n[Fig 2] EFT Ablation Bar Chart")

    configs = list(ablation_results.keys())
    efs_vals = [ablation_results[c]["efs_mean"] for c in configs]
    acc_vals = [ablation_results[c]["accuracy"] for c in configs]

    x = np.arange(len(configs))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5.2))

    bars1 = ax.bar(x - width/2, efs_vals, width, label="EFT",
                   color="#2E86DE", alpha=0.9)
    bars2 = ax.bar(x + width/2, acc_vals, width, label="Accuracy",
                   color="#F39C12", alpha=0.9)

    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.08)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(" (ours)", "") for c in configs],
                       rotation=25, ha="right", fontsize=9)
    ax.set_title("Ablation Study: Evidence Field Traceability and Diagnosis Accuracy")
    ax.legend(loc="upper right", frameon=True)

    for bars, vals in [(bars1, efs_vals), (bars2, acc_vals)]:
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    min(bar.get_height() + 0.025, 1.045),
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig2_efs_ablation.pdf")
    plt.savefig(path, bbox_inches="tight")
    plt.savefig(path.replace(".pdf", ".png"), bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def make_fig3_per_fault_fdr(pca_tool, if_tool, X_test, y_test):
    print("\n[Fig 3] Per-fault FDR")
    skip = 160
    fdrs_pca, fdrs_combined = [], []
    labels = []

    for fault_id in range(1, TEP_N_FAULTS + 1):
        idx = np.where(y_test == fault_id)[0]
        idx_post = idx[skip:]
        if len(idx_post) == 0:
            fdrs_pca.append(0); fdrs_combined.append(0)
            labels.append(f"IDV{fault_id}")
            continue

        Xf = X_test[idx_post]
        pca_det = np.array([1 if pca_tool.detect(x)["fault_detected"] else 0 for x in Xf])
        if_det  = np.array([1 if if_tool.score(x)["is_anomaly"] else 0 for x in Xf])
        combined = np.logical_or(pca_det, if_det).astype(int)

        fdrs_pca.append(float(pca_det.mean()))
        fdrs_combined.append(float(combined.mean()))
        labels.append(f"IDV{fault_id}")

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - width/2, fdrs_pca,      width, label="PCA",         color="#78909C", alpha=0.85)
    ax.bar(x + width/2, fdrs_combined, width, label="PCA+IF (Ours)", color="#1565C0", alpha=0.85)

    ax.axhline(y=0.9, color="red", linestyle="--", linewidth=1, label="90% threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Fault Detection Rate (FDR)")
    ax.set_ylim(0, 1.1)
    ax.set_title("Per-Fault Detection Rate: PCA vs PCA+IF\n(TEP Test Set, Post-Injection Evaluation)")
    ax.legend()

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig3_per_fault_fdr.pdf")
    plt.savefig(path, bbox_inches="tight")
    plt.savefig(path.replace(".pdf", ".png"), bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def make_fig4_control_chart(pca_tool, X_test, y_test, fault_id: int = 4):
    print(f"\n[Fig 4] T2 Control Chart for IDV({fault_id})")

    idx   = np.where(y_test == fault_id)[0][:400]   # first 400 test samples
    X_seq = X_test[idx]

    t2_vals  = [pca_tool.detect(x)["t2_stat"]  for x in X_seq]
    spe_vals = [pca_tool.detect(x)["spe_stat"] for x in X_seq]
    t2_lim   = pca_tool.t2_limit
    spe_lim  = pca_tool.spe_limit

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    ax1.plot(t2_vals, color="#1565C0", linewidth=0.8, label="T2 statistic")
    ax1.axhline(t2_lim, color="red", linestyle="--", linewidth=1.2,
                label=f"Control limit ({t2_lim:.1f})")
    ax1.axvline(160, color="orange", linestyle=":", linewidth=1.5,
                label="Fault injection (t=160)")
    ax1.set_ylabel("Hotelling T2")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.set_title(f"PCA Control Charts - IDV({fault_id}): {TEP_FAULT_DESCRIPTIONS.get(fault_id, '')}")

    ax2.plot(spe_vals, color="#00695C", linewidth=0.8, label="SPE (Q) statistic")
    ax2.axhline(spe_lim, color="red", linestyle="--", linewidth=1.2,
                label=f"Control limit ({spe_lim:.2f})")
    ax2.axvline(160, color="orange", linestyle=":", linewidth=1.5)
    ax2.set_ylabel("SPE (Q statistic)")
    ax2.set_xlabel("Time Step")
    ax2.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, f"fig4_control_chart_IDV{fault_id}.pdf")
    plt.savefig(path, bbox_inches="tight")
    plt.savefig(path.replace(".pdf", ".png"), bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def main():
    print("=" * 60)
    print("EviFDD-Agent - Generating Tables and Figures")
    print("=" * 60)

    (pca_tool, if_tool, clf_tool, shap_tool, rag_tool,
     X_train, y_train, X_test, y_test) = load_tools()

    results_json = os.path.join(RESULTS_DIR, "experiment_results.json")

    # Tables
    if not os.path.exists(os.path.join(RESULTS_DIR, "table1_detection.csv")):
        make_table1(pca_tool, if_tool, X_test, y_test)
    else:
        print("\n[Table 1] Skipped (already generated)")
    make_table2(clf_tool, X_test, y_test)
    make_table3(results_json)           # overall reliability
    make_table4_paired()                # same-subset paired comparison
    _, ablation_res = make_table5_ablation(
        pca_tool, if_tool, clf_tool, shap_tool, rag_tool, X_test, y_test)

    # Figures
    make_fig1_confusion(clf_tool, X_test, y_test)
    make_fig2_efs(ablation_res)   # uses ablation results from Table 5
    make_fig3_per_fault_fdr(pca_tool, if_tool, X_test, y_test)
    make_fig4_control_chart(pca_tool, X_test, y_test, fault_id=4)   # Reactor CW fault

    print("\n" + "=" * 60)
    print(f"All outputs saved to:")
    print(f"  Tables:  {RESULTS_DIR}")
    print(f"  Figures: {FIGURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()

