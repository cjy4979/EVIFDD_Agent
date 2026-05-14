# Reproducibility Guide

This document describes how to reproduce the evidence-traceable LLM reporting experiments and what is intentionally excluded from the git repository.

## Environment

Install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Optional LLM experiments require one API key:

```bash
set DEEPSEEK_API_KEY=your_key_here
```

Deterministic experiments do not require any API key.

## Data

The Tennessee Eastman Process `.dat` files are downloaded and cached by `evifdd_agent/data/tep_loader.py`.

Raw cached files under `evifdd_agent/data/tep_raw/` are excluded from git because they are public benchmark data and can be re-downloaded. If network access is unavailable, place the TEP files manually in that directory using the expected names:

```text
d00.dat ... d21.dat
d00_te.dat ... d21_te.dat
```

## Model Artifacts

The following generated artifacts are excluded from git:

```text
evifdd_agent/models/
evifdd_agent/knowledge_base/chroma_db/
```

Rebuild them with:

```bash
python main.py --step train
```

For exact binary reproduction, these files can be attached to a GitHub Release, Zenodo record, or institutional repository.

## Deterministic Results

Run:

```bash
python main.py --step baselines
python -m evifdd_agent.experiments.generate_tables_figures
python -m evifdd_agent.experiments.compute_mcnemar
python -m evifdd_agent.experiments.analyze_research_extensions
```

Expected outputs are written under:

```text
evifdd_agent/results/
evifdd_agent/figures/
```

## LLM Results

Run:

```bash
python -m evifdd_agent.experiments.run_baselines
python -m evifdd_agent.experiments.run_llm_experiments
python -m evifdd_agent.experiments.run_llm_extended
python -m evifdd_agent.experiments.run_competitive_baselines
python -m evifdd_agent.experiments.run_report_quality_eval --n-per-fault 10 --seed 42
```

These scripts use fixed seeds and write aggregate result files under `evifdd_agent/results/`.

The extended runner writes a detailed log file:

```text
evifdd_agent/results/llm_experiment_results_detailed.json
```

This file includes per-sample EFT/URR-compatible verification fields, correctness, fault ID, and per-field verification outcomes for future re-analysis. Some JSON keys retain earlier internal metric names; these correspond to EFT and URR in the manuscript.

## Paper Build

From `submission_cce/`:

```bash
latexmk -pdf -interaction=nonstopmode manuscript_cce.tex
latexmk -pdf -interaction=nonstopmode supplementary_information.tex
```

LaTeX build byproducts are excluded from git; manuscript/SI sources and compiled preview PDFs may be kept.

## Before Public Release

1. Confirm no secrets:

```bash
rg "sk-|API_KEY\\s*=\\s*['\\\"]sk-" .
```

2. Confirm ignored files:

```bash
git status --ignored
```

3. Attach large trained artifacts externally if exact binary reuse is desired.
