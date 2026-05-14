import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))


def main():
    parser = argparse.ArgumentParser(description="EviFDD-Agent")
    parser.add_argument(
        "--step",
        choices=["train", "baselines", "demo", "experiments"],
        default="baselines",
    )
    parser.add_argument(
        "--provider",
        default="deepseek",
        choices=["anthropic", "openai", "deepseek"],
    )
    parser.add_argument("--n_samples", type=int, default=20)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    if args.step == "train":
        from evifdd_agent.experiments.train_tools import train_and_save
        train_and_save()

    elif args.step == "baselines":
        from evifdd_agent.experiments.run_experiments import main as run_exp
        sys.argv = [
            "run_experiments",
            "--mode",
            "ml_baselines",
            "--provider",
            args.provider,
            "--n_samples",
            str(args.n_samples),
        ]
        if args.retrain:
            sys.argv.append("--retrain")
        run_exp()

    elif args.step == "demo":
        _run_demo(args.provider)

    elif args.step == "experiments":
        from evifdd_agent.experiments.run_experiments import main as run_exp
        sys.argv = [
            "run_experiments",
            "--mode",
            "all",
            "--provider",
            args.provider,
            "--n_samples",
            str(args.n_samples),
        ]
        run_exp()


def _run_demo(provider: str):
    import numpy as np

    from evifdd_agent.agent.evifdd_agent import EviFDDAgent
    from evifdd_agent.experiments.train_tools import MODELS_DIR, load_tools

    if not os.path.exists(os.path.join(MODELS_DIR, "clf_tool.pkl")):
        print("Tools not trained. Run: python main.py --step train")
        return

    print("Loading tools...")
    pca_tool, if_tool, clf_tool, shap_tool, rag_tool, _, _, X_test, y_test = load_tools()

    idx_pool = np.where(y_test == 4)[0]
    idx = idx_pool[200]
    x = X_test[idx]

    print("\nDiagnosing sample: IDV(4), reactor cooling water fault")
    print(f"Using LLM provider: {provider}")
    print("-" * 60)

    agent = EviFDDAgent(
        pca_tool,
        if_tool,
        clf_tool,
        shap_tool,
        rag_tool,
        provider=provider,
        verbose=True,
    )
    report = agent.diagnose(x, sample_id="demo_IDV4")

    print("\n" + "=" * 60)
    print("DIAGNOSIS REPORT")
    print("=" * 60)
    print(report.to_json())
    print(f"\nEvidence Fidelity Score (EFS): {report.efs:.4f}")
    if report.hallucination_flags:
        print(f"Hallucination flags: {report.hallucination_flags}")
    else:
        print("No hallucination flags detected.")


if __name__ == "__main__":
    main()

