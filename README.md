# EviFDD-Agent

Evidence-traceable LLM reporting for industrial process fault detection and diagnosis on the Tennessee Eastman Process benchmark.

This repository contains the code, experiment scripts, and result summaries for:

**Evidence-Traceable LLM Reporting for Industrial Process Fault Detection and Diagnosis**

The project separates deterministic diagnostic evidence from LLM-generated narrative text. PCA, Isolation Forest, XGBoost, SHAP, and retrieval tools populate a structured evidence record; LLM outputs are checked field by field with Evidence Field Traceability (EFT) and Untraceable Report Rate (URR).

## Contents

```text
evifdd_agent/
  agent/              ReAct agent and evidence schema
  data/               Tennessee Eastman Process data loader
  experiments/        Training, baselines, LLM runs, and table/figure scripts
  figures/            Generated figures
  knowledge_base/     Curated TEP fault knowledge base
  results/            Aggregate results and LaTeX table outputs
  tools/              PCA, Isolation Forest, classifier, SHAP, and RAG tools
main.py               Convenience CLI
requirements.txt      Python dependencies
```

Large trained model files, raw cached TEP files, local vector-store files, API keys, and LaTeX build artifacts are excluded from git.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For LLM experiments, set a provider key:

```bash
set DEEPSEEK_API_KEY=your_key_here
```

Deterministic training, baseline evaluation, and table/figure generation do not require an API key.

## Reproduce Deterministic Results

Train the diagnostic tools:

```bash
python main.py --step train
```

Run deterministic baselines:

```bash
python main.py --step baselines
```

Generate manuscript tables and figures:

```bash
python -m evifdd_agent.experiments.generate_tables_figures
python -m evifdd_agent.experiments.compute_mcnemar
python -m evifdd_agent.experiments.analyze_research_extensions
```

## Run LLM Experiments

Single sample demo:

```bash
python main.py --step demo --provider deepseek
```

Main LLM runs:

```bash
python -m evifdd_agent.experiments.run_baselines
python -m evifdd_agent.experiments.run_llm_experiments
python -m evifdd_agent.experiments.run_llm_extended
python -m evifdd_agent.experiments.run_competitive_baselines
python -m evifdd_agent.experiments.run_report_quality_eval --n-per-fault 10 --seed 42
```

Per-field 210-sample reruns used for the final URR tables:

```bash
python -m evifdd_agent.experiments.run_toolfree_210
python -m evifdd_agent.experiments.run_react_perfield_210 --provider deepseek
python -m evifdd_agent.experiments.run_react_perfield_210 --provider deepseek-pro
```

LLM runs incur API cost. The checked-in `evifdd_agent/results/` directory contains aggregate result files used by the manuscript, including the 210-sample tool-free, Flash, and Pro summaries.

## Citation

If you use this repository, please cite the accompanying manuscript. A formal publication entry can be added after acceptance.

## License

MIT License.
