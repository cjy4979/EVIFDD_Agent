"""
EviFDD-Agent: Evidence-Constrained Tool-Augmented LLM Agent
for Industrial Process Fault Detection and Diagnosis.

Architecture:
  Input (sensor window)
    -> ReAct Agent (Thought -> Action -> Observation loop)
      -> Tool-1: PCA (fault detection)
      -> Tool-2: Isolation Forest (anomaly scoring)
      -> Tool-3: XGBoost Classifier (fault classification)
      -> Tool-4: SHAP Explainer (variable attribution)
      -> Tool-5: RAG (knowledge retrieval)
    -> Evidence Citation Schema validation
    -> Structured Diagnosis Report

Supports: Anthropic Claude, OpenAI GPT, DeepSeek (via OpenAI-compat API)
"""

import json
import os
import sys
import time
from typing import Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import (
    LLM_PROVIDER, LLM_MODELS,
    ANTHROPIC_API_KEY, OPENAI_API_KEY, DEEPSEEK_API_KEY,
    AGENT_MAX_STEPS, AGENT_TEMPERATURE, EFS_THRESHOLD,
    DEEPSEEK_BASE_URL, DEEPSEEK_TIMEOUT_PRO, DEEPSEEK_TIMEOUT_FLASH,
    DEEPSEEK_THINKING_ENABLED, DEEPSEEK_REASONING_EFFORT,
)
from agent.evidence_schema import (
    EvidenceRecord, DiagnosisReport, compute_efs, compute_efs_verbose, parse_report_from_llm
)
from tools import PCATool, IsolationForestTool, ClassifierTool, SHAPTool, RAGTool


SYSTEM_PROMPT = """You are EviFDD-Agent, an expert industrial process fault diagnosis agent for the Tennessee Eastman Process (TEP).

STRICT PROTOCOL - you MUST follow these steps IN ORDER before writing any report:
STEP 1: Action: pca_detect         - run PCA fault detection first
STEP 2: Action: isolation_forest_score - get anomaly score
STEP 3: Action: classify_fault     - get fault class and confidence
STEP 4: Action: shap_explain       - get variable attribution (use fault_class from Step 3)
STEP 5: Action: rag_retrieve       - retrieve knowledge case
STEP 6: Final Answer               - only AFTER all 5 tools have returned results

FORMAT for each step:
Thought: <reason for this action>
Action: <tool_name>
Action Input: {"key": "value"}

CRITICAL RULE - NEVER generate the final JSON report before completing all 5 tool calls.
CRITICAL RULE - Every numeric value in the report MUST be copied EXACTLY from the Observation output. Do NOT invent or estimate any numbers.

After Step 5, write:
Final Answer:
```json
{
  "detection_t2": <EXACT value from pca_detect observation>,
  "detection_spe": <EXACT value from pca_detect observation>,
  "anomaly_score": <EXACT value from isolation_forest_score observation>,
  "fault_class": <EXACT int from classify_fault observation>,
  "fault_confidence": <EXACT float from classify_fault observation>,
  "top_variables": [<EXACT list from shap_explain observation>],
  "rag_case": "<summary from rag_retrieve observation>",
  "diagnosis_text": "<explain the fault using the evidence above>",
  "recommended_action": "<operational recommendation>",
  "severity": "low|medium|high|critical"
}
```

Available tools: pca_detect, isolation_forest_score, classify_fault, shap_explain, rag_retrieve"""

TOOL_CALL_TEMPLATE = """
Thought: {thought}
Action: {action}
Action Input: {action_input}
"""

FINAL_ANSWER_TRIGGER = "Final Answer:"


class EviFDDAgent:
    """
    ReAct-style LLM Agent with tool augmentation and evidence constraints.

    Usage
    -----
    agent = EviFDDAgent(pca, iso_forest, classifier, shap_tool, rag)
    report = agent.diagnose(sensor_window)
    """

    def __init__(
        self,
        pca_tool:    PCATool,
        if_tool:     IsolationForestTool,
        clf_tool:    ClassifierTool,
        shap_tool:   SHAPTool,
        rag_tool:    RAGTool,
        provider:    str = LLM_PROVIDER,
        verbose:     bool = False,
    ):
        self.tools = {
            "pca_detect":            pca_tool,
            "isolation_forest_score": if_tool,
            "classify_fault":        clf_tool,
            "shap_explain":          shap_tool,
            "rag_retrieve":          rag_tool,
        }
        self.provider = provider
        self.verbose  = verbose
        self._client  = self._init_llm_client(provider)

    def _init_llm_client(self, provider: str):
        if provider == "anthropic":
            import anthropic
            return anthropic.Anthropic(api_key=ANTHROPIC_API_KEY or os.environ.get("ANTHROPIC_API_KEY"))
        elif provider in ("openai", "deepseek", "deepseek-pro", "deepseek-flash"):
            from openai import OpenAI
            if "deepseek" in provider:
                key = DEEPSEEK_API_KEY or os.environ.get("DEEPSEEK_API_KEY", "")
                return OpenAI(api_key=key, base_url=DEEPSEEK_BASE_URL)
            return OpenAI(api_key=OPENAI_API_KEY or os.environ.get("OPENAI_API_KEY"))
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")

    def _call_llm(self, messages: list[dict], max_tokens: int = 4096) -> str:
        model    = LLM_MODELS.get(self.provider, "deepseek-v4-flash")
        # v4-pro = reasoning/thinking model; v4-flash = fast non-thinking
        is_pro   = model == "deepseek-v4-pro" or "reasoner" in model
        timeout  = DEEPSEEK_TIMEOUT_PRO if is_pro else DEEPSEEK_TIMEOUT_FLASH

        if self.provider == "anthropic":
            system_msg = next((m["content"] for m in messages if m["role"] == "system"), SYSTEM_PROMPT)
            user_msgs  = [m for m in messages if m["role"] != "system"]
            response = self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=AGENT_TEMPERATURE,
                system=system_msg,
                messages=user_msgs,
                timeout=timeout,
            )
            return response.content[0].text

        else:  # openai / deepseek
            kwargs: dict = dict(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            # DeepSeek v4-pro: enable thinking/reasoning; flash: disable to save tokens
            if is_pro and "deepseek" in self.provider and DEEPSEEK_THINKING_ENABLED:
                kwargs["reasoning_effort"] = DEEPSEEK_REASONING_EFFORT
                kwargs["extra_body"]       = {"thinking": {"type": "enabled"}}
            else:
                kwargs["temperature"] = AGENT_TEMPERATURE
                if "deepseek" in self.provider:
                    kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

            response = self._client.chat.completions.create(**kwargs)
            usage = getattr(response, "usage", None)
            self._last_usage = {
                "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
                "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
                "total_tokens": getattr(usage, "total_tokens", None) if usage else None,
            }
            return response.choices[0].message.content

    def _execute_tool(self, tool_name: str, tool_input: dict, x: np.ndarray, evidence: EvidenceRecord) -> dict:
        """Execute a named tool and update the evidence record."""
        tool = self.tools.get(tool_name)
        if tool is None:
            return {"error": f"Unknown tool: {tool_name}"}

        try:
            if tool_name == "pca_detect":
                result = tool.detect(x)
            elif tool_name == "isolation_forest_score":
                result = tool.score(x)
            elif tool_name == "classify_fault":
                result = tool.predict(x)
            elif tool_name == "shap_explain":
                fault_class = tool_input.get("fault_class", evidence.fault_class or 0)
                result = tool.explain(x, fault_class=fault_class)
            elif tool_name == "rag_retrieve":
                query      = tool_input.get("query", "")
                fault_id   = tool_input.get("fault_id", evidence.fault_class)
                result     = tool.retrieve(query=query, fault_id=fault_id)
            else:
                result = {"error": f"Tool {tool_name} not handled"}

            evidence.update_from_tool(result)
            return result
        except Exception as e:
            return {"error": str(e), "tool": tool_name}

    def diagnose(self, x: np.ndarray, sample_id: str = "unknown") -> DiagnosisReport:
        """
        Run the ReAct diagnosis loop on a sensor observation.

        Parameters
        ----------
        x         : np.ndarray, shape (n_features,) or (window, n_features)
        sample_id : identifier for logging

        Returns
        -------
        DiagnosisReport with EFS computed
        """
        evidence  = EvidenceRecord()
        messages  = [{"role": "system", "content": SYSTEM_PROMPT}]
        step      = 0
        rejection_count = 0
        tool_call_count = 0
        usage_records = []
        t_start = time.time()
        llm_output = ""

        # Initial user message
        x_summary = self._summarize_input(x)
        user_msg  = (
            f"Diagnose the following industrial process observation (sample_id={sample_id}):\n"
            f"{x_summary}\n\n"
            "Please run all diagnostic tools in sequence and produce an evidence-constrained report."
        )
        messages.append({"role": "user", "content": user_msg})

        while step < AGENT_MAX_STEPS:
            step += 1

            # Get LLM response
            llm_output = self._call_llm(messages)
            usage_records.append(getattr(self, "_last_usage", {}))
            if self.verbose:
                safe = llm_output[:500].encode('ascii', errors='replace').decode('ascii')
                print(f"\n[Agent Step {step}]\n{safe}...")

            messages.append({"role": "assistant", "content": llm_output})

            # Check for final answer - only accept AFTER all 5 tools have been called
            required_tools = {"pca_detect", "isolation_forest_score",
                              "classify_fault", "shap_explain", "rag_retrieve"}
            tools_done = (
                evidence.detection_t2  is not None and
                evidence.anomaly_score is not None and
                evidence.fault_class   is not None and
                len(evidence.top_variables) > 0    and
                len(evidence.rag_cases_raw) > 0
            )
            if (FINAL_ANSWER_TRIGGER in llm_output or "```json" in llm_output) and tools_done:
                break
            elif (FINAL_ANSWER_TRIGGER in llm_output or "```json" in llm_output) and not tools_done:
                # LLM tried to skip tools - reject and force tool calls
                missing = []
                if evidence.detection_t2  is None: missing.append("pca_detect")
                if evidence.anomaly_score is None: missing.append("isolation_forest_score")
                if evidence.fault_class   is None: missing.append("classify_fault")
                if not evidence.top_variables:     missing.append("shap_explain")
                if not evidence.rag_cases_raw:     missing.append("rag_retrieve")
                messages.append({
                    "role": "user",
                    "content": (
                        f"REJECTED: You attempted to generate a report before calling all required tools.\n"
                        f"Missing tool calls: {missing}\n"
                        f"You MUST call these tools first. Call the next missing tool now:\n"
                        f"Thought: I need to call {missing[0]} before generating the report.\n"
                        f"Action: {missing[0]}\n"
                        f"Action Input: {{}}"
                    )
                })
                rejection_count += 1
                continue

            # Parse tool call from LLM output
            tool_name, tool_input = self._parse_tool_call(llm_output)
            if tool_name is None:
                # No tool call found - inject tool execution guidance
                messages.append({
                    "role": "user",
                    "content": (
                        "Please call a diagnostic tool. "
                        "Available: pca_detect, isolation_forest_score, classify_fault, shap_explain, rag_retrieve\n"
                        + evidence.build_evidence_block()
                    )
                })
                continue

            # Execute tool
            tool_result = self._execute_tool(tool_name, tool_input, x, evidence)
            tool_call_count += 1
            observation = json.dumps(tool_result, indent=2, ensure_ascii=False)

            if self.verbose:
                safe_obs = observation[:200].encode('ascii', errors='replace').decode('ascii')
                print(f"[Tool] {tool_name} -> {safe_obs}...")

            # Feed observation back
            messages.append({
                "role": "user",
                "content": (
                    f"Observation from {tool_name}:\n{observation}\n\n"
                    f"{evidence.build_evidence_block()}\n"
                    "Continue diagnosis. When all tools are called, generate the Final Answer JSON report."
                )
            })

        report = parse_report_from_llm(llm_output, evidence)
        verbose_result = compute_efs_verbose(report, evidence)   # also populates report.per_field_verified
        efs    = verbose_result["efs"]
        total_tokens = sum(
            u.get("total_tokens") or 0 for u in usage_records if isinstance(u, dict)
        ) or None
        report.runtime_metadata = {
            "steps": step,
            "tool_calls": tool_call_count,
            "rejections": rejection_count,
            "completed_all_tools": (
                evidence.detection_t2 is not None and
                evidence.anomaly_score is not None and
                evidence.fault_class is not None and
                len(evidence.top_variables) > 0 and
                len(evidence.rag_cases_raw) > 0
            ),
            "wall_time_sec": round(time.time() - t_start, 3),
            "llm_usage": usage_records,
            "total_tokens": total_tokens,
        }

        if self.verbose:
            print(f"\n[EviFDD] EFS={efs:.3f} | Fault=IDV({report.fault_class}) | Confidence={report.fault_confidence}")
            if report.hallucination_flags:
                safe_flags = str(report.hallucination_flags).encode('ascii', errors='replace').decode('ascii')
                print(f"[EviFDD] Hallucination flags: {safe_flags}")

        return report

    def _summarize_input(self, x: np.ndarray) -> str:
        """Create a compact summary of the input for the LLM prompt."""
        from config import TEP_VARIABLE_NAMES
        if x.ndim == 2:
            vec = x.mean(axis=0)
        else:
            vec = x
        n = min(10, len(vec))   # show first 10 variables to save tokens
        lines = []
        for i in range(n):
            name = TEP_VARIABLE_NAMES[i] if i < len(TEP_VARIABLE_NAMES) else f"X{i}"
            lines.append(f"  {name}: {vec[i]:.4f}")
        lines.append(f"  ... ({len(vec)} total variables)")
        return "\n".join(lines)

    def _parse_tool_call(self, text: str) -> tuple[Optional[str], dict]:
        """
        Parse tool call from LLM output.
        Supports two formats:
        1. Action: tool_name / Action Input: {json}
        2. <tool_call>{"name": "...", "input": {...}}</tool_call>
        """
        import re

        # Format 1: ReAct style
        action_match = re.search(r"Action\s*:\s*(\w+)", text)
        input_match  = re.search(r"Action Input\s*:\s*(\{.*?\})", text, re.DOTALL)

        if action_match:
            tool_name = action_match.group(1).strip()
            tool_input = {}
            if input_match:
                try:
                    tool_input = json.loads(input_match.group(1))
                except Exception:
                    pass
            return tool_name, tool_input

        # Format 2: JSON block
        json_match = re.search(r'"name"\s*:\s*"(\w+)".*?"input"\s*:\s*(\{.*?\})', text, re.DOTALL)
        if json_match:
            tool_name = json_match.group(1)
            try:
                tool_input = json.loads(json_match.group(2))
            except Exception:
                tool_input = {}
            return tool_name, tool_input

        return None, {}

    def _collect_evidence(self, x: np.ndarray) -> EvidenceRecord:
        """Run all deterministic tools once and return the evidence record."""
        evidence = EvidenceRecord()
        result = self.tools["pca_detect"].detect(x)
        evidence.update_from_tool(result)
        result = self.tools["isolation_forest_score"].score(x)
        evidence.update_from_tool(result)
        result = self.tools["classify_fault"].predict(x)
        evidence.update_from_tool(result)
        result = self.tools["shap_explain"].explain(x, fault_class=evidence.fault_class or 0)
        evidence.update_from_tool(result)
        query = f"fault IDV {evidence.fault_class} {evidence.fault_label}"
        result = self.tools["rag_retrieve"].retrieve(query=query, fault_id=evidence.fault_class)
        evidence.update_from_tool(result)
        return evidence

    def _parse_report_strict(self, llm_output: str, evidence: EvidenceRecord) -> DiagnosisReport:
        """
        Strict parser for competitive baselines.
        Unlike parse_report_from_llm, this does not silently fill missing JSON from evidence.
        """
        import re

        data = None
        json_match = re.search(r"```json\s*(.*?)\s*```", llm_output, re.DOTALL)
        if json_match:
            raw = json_match.group(1)
        else:
            brace_match = re.search(r"\{.*\}", llm_output, re.DOTALL)
            raw = brace_match.group(0) if brace_match else ""
        if raw:
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                data = None

        if not isinstance(data, dict):
            return DiagnosisReport(
                detection_t2=None,
                detection_spe=None,
                anomaly_score=None,
                fault_class=-1,
                fault_confidence=None,
                top_variables=[],
                rag_case="",
                diagnosis_text=llm_output,
                recommended_action="",
                severity="unknown",
            )

        return DiagnosisReport(
            detection_t2=data.get("detection_t2"),
            detection_spe=data.get("detection_spe"),
            anomaly_score=data.get("anomaly_score"),
            fault_class=data.get("fault_class", -1),
            fault_confidence=data.get("fault_confidence"),
            top_variables=data.get("top_variables", []),
            rag_case=data.get("rag_case", ""),
            diagnosis_text=data.get("diagnosis_text", ""),
            recommended_action=data.get("recommended_action", ""),
            severity=data.get("severity", "unknown"),
        )

    def _exact_evidence_table(self, evidence: EvidenceRecord) -> str:
        """Machine-readable evidence table for strengthened passive baselines."""
        return json.dumps(
            {
                "detection_t2": evidence.detection_t2,
                "detection_spe": evidence.detection_spe,
                "anomaly_score": evidence.anomaly_score,
                "fault_class": evidence.fault_class,
                "fault_confidence": evidence.fault_confidence,
                "top_variables": evidence.top_variables,
                "rag_case": evidence.rag_case,
            },
            indent=2,
            ensure_ascii=False,
        )

    def _strict_schema_prompt(self, evidence: EvidenceRecord, sample_id: str, allow_regen: bool = False) -> list[dict]:
        system = (
            "You are an industrial fault-diagnosis report writer. "
            "You must output one JSON object only. Copy all structured evidence fields exactly. "
            "Do not rename XMEAS/XMV/XMANIP identifiers. Do not round numeric values."
        )
        if allow_regen:
            system += " If a validator reports mismatches, rewrite only the JSON object using the exact evidence table."
        user = (
            f"Sample ID: {sample_id}\n\n"
            "EXACT EVIDENCE TABLE:\n"
            f"```json\n{self._exact_evidence_table(evidence)}\n```\n\n"
            "Return exactly this JSON schema:\n"
            "```json\n"
            "{\n"
            '  "detection_t2": <copy detection_t2 exactly>,\n'
            '  "detection_spe": <copy detection_spe exactly>,\n'
            '  "anomaly_score": <copy anomaly_score exactly>,\n'
            '  "fault_class": <copy fault_class exactly>,\n'
            '  "fault_confidence": <copy fault_confidence exactly>,\n'
            '  "top_variables": <copy top_variables exactly>,\n'
            '  "rag_case": <copy rag_case exactly>,\n'
            '  "diagnosis_text": "<brief diagnosis grounded in the table>",\n'
            '  "recommended_action": "<brief operator recommendation grounded in rag_case and top_variables>",\n'
            '  "severity": "low|medium|high|critical"\n'
            "}\n"
            "```"
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def diagnose_exact_table(self, x: np.ndarray, sample_id: str = "unknown") -> DiagnosisReport:
        """
        Strengthened passive baseline: all evidence is provided as an exact JSON table
        with a strict schema prompt, but there is no ReAct loop and no regeneration.
        """
        evidence = self._collect_evidence(x)
        t_start = time.time()
        messages = self._strict_schema_prompt(evidence, sample_id)
        llm_output = self._call_llm(messages, max_tokens=2048)
        usage = getattr(self, "_last_usage", {})
        report = self._parse_report_strict(llm_output, evidence)
        verbose = compute_efs_verbose(report, evidence)
        report.runtime_metadata = {
            "baseline": "exact_table_strict_prompt",
            "attempts": 1,
            "wall_time_sec": round(time.time() - t_start, 3),
            "llm_usage": [usage],
            "total_tokens": usage.get("total_tokens") if isinstance(usage, dict) else None,
        }
        return report

    def diagnose_validator_regen(
        self,
        x: np.ndarray,
        sample_id: str = "unknown",
        max_regens: int = 2,
    ) -> DiagnosisReport:
        """
        Validator + regeneration baseline: draft once from an exact evidence table,
        then ask the LLM to rewrite if EFS verification fails. No ReAct tool loop.
        """
        evidence = self._collect_evidence(x)
        t_start = time.time()
        messages = self._strict_schema_prompt(evidence, sample_id, allow_regen=True)
        usage_records = []
        last_verbose = None
        report = None

        for attempt in range(max_regens + 1):
            llm_output = self._call_llm(messages, max_tokens=2048)
            usage_records.append(getattr(self, "_last_usage", {}))
            report = self._parse_report_strict(llm_output, evidence)
            last_verbose = compute_efs_verbose(report, evidence)
            if not last_verbose["flags"]:
                break
            messages.append({"role": "assistant", "content": llm_output})
            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION FAILED. Rewrite the JSON object only.\n"
                    f"Failed fields: {last_verbose['flags']}\n\n"
                    "Use the exact evidence table below and copy structured fields exactly:\n"
                    f"```json\n{self._exact_evidence_table(evidence)}\n```"
                ),
            })

        total_tokens = sum(
            u.get("total_tokens") or 0 for u in usage_records if isinstance(u, dict)
        ) or None
        report.runtime_metadata = {
            "baseline": "validator_regeneration",
            "attempts": len(usage_records),
            "max_regens": max_regens,
            "wall_time_sec": round(time.time() - t_start, 3),
            "llm_usage": usage_records,
            "total_tokens": total_tokens,
            "final_flags": last_verbose["flags"] if last_verbose else [],
        }
        return report

    def diagnose_passive(self, x: np.ndarray, sample_id: str = "unknown") -> DiagnosisReport:
        """
        Passive LLM baseline: run all tools deterministically, then give ALL tool
        outputs to the LLM in a SINGLE prompt (no ReAct loop, no enforcement).

        This baseline isolates the value of sequential tool invocation + enforcement:
        if EFS/UCR here ~ ReAct agent, enforcement adds little; if worse, enforcement
        is essential for evidence fidelity.
        """
        evidence = EvidenceRecord()

        # Run all tools deterministically (same order as ReAct protocol)
        r = self.tools["pca_detect"].detect(x)
        evidence.update_from_tool(r)

        r = self.tools["isolation_forest_score"].score(x)
        evidence.update_from_tool(r)

        r = self.tools["classify_fault"].predict(x)
        evidence.update_from_tool(r)

        r = self.tools["shap_explain"].explain(x, fault_class=evidence.fault_class or 0)
        evidence.update_from_tool(r)

        query = f"fault IDV {evidence.fault_class} {evidence.fault_label}"
        r = self.tools["rag_retrieve"].retrieve(query=query, fault_id=evidence.fault_class)
        evidence.update_from_tool(r)

        # Build single-turn prompt containing all tool outputs
        passive_system = (
            "You are an industrial process fault diagnosis assistant. "
            "All diagnostic tool outputs are provided. "
            "Transcribe EXACT numeric values into the JSON report - do NOT round, modify, or estimate any numbers."
        )
        passive_user = (
            f"Sample ID: {sample_id}\n"
            f"{evidence.build_evidence_block()}\n\n"
            "Using only the evidence above, generate the Final Answer JSON report.\n\n"
            "Final Answer:\n"
            "```json\n"
            "{\n"
            '  "detection_t2": <EXACT value from PCA>,\n'
            '  "detection_spe": <EXACT value from PCA>,\n'
            '  "anomaly_score": <EXACT value from IF>,\n'
            '  "fault_class": <EXACT int from classifier>,\n'
            '  "fault_confidence": <EXACT float from classifier>,\n'
            '  "top_variables": [<EXACT list from SHAP>],\n'
            '  "rag_case": "<summary from RAG>",\n'
            '  "diagnosis_text": "<explain the fault using the evidence above>",\n'
            '  "recommended_action": "<operational recommendation>",\n'
            '  "severity": "low|medium|high|critical"\n'
            "}\n"
            "```"
        )
        messages = [
            {"role": "system", "content": passive_system},
            {"role": "user",   "content": passive_user},
        ]

        llm_output = self._call_llm(messages, max_tokens=2048)
        report     = parse_report_from_llm(llm_output, evidence)
        verbose    = compute_efs_verbose(report, evidence)
        report.efs              = verbose["efs"]
        report.hallucination_flags = verbose["flags"]

        if self.verbose:
            print(f"[Passive] {sample_id} EFS={report.efs:.3f} "
                  f"flags={len(report.hallucination_flags)} "
                  f"fault=IDV({report.fault_class})")
        return report

    def run_without_llm(self, x: np.ndarray) -> DiagnosisReport:
        """
        Deterministic pipeline without LLM (for baseline comparison).
        Runs all tools in fixed order; generates template report.
        Used as 'LLM w/o tools' ablation baseline.
        """
        evidence = EvidenceRecord()

        result = self.tools["pca_detect"].detect(x)
        evidence.update_from_tool(result)

        result = self.tools["isolation_forest_score"].score(x)
        evidence.update_from_tool(result)

        result = self.tools["classify_fault"].predict(x)
        evidence.update_from_tool(result)

        result = self.tools["shap_explain"].explain(x, fault_class=evidence.fault_class or 0)
        evidence.update_from_tool(result)

        query = f"fault IDV {evidence.fault_class} {evidence.fault_label}"
        result = self.tools["rag_retrieve"].retrieve(query=query, fault_id=evidence.fault_class)
        evidence.update_from_tool(result)

        top_vars = evidence.top_variables[:3]
        var_str  = ", ".join(
            f"{v['var_name']}(SHAP={v['shap_value']:+.4f})" for v in top_vars
        ) if top_vars else "N/A"

        diag_text = (
            f"PCA detection: T2={evidence.detection_t2}, SPE={evidence.detection_spe}. "
            f"Anomaly score: {evidence.anomaly_score}. "
            f"Classifier: IDV({evidence.fault_class}) with confidence {evidence.fault_confidence}. "
            f"Top variables: {var_str}. "
            f"Knowledge case: {evidence.rag_case or 'N/A'}."
        )

        report = DiagnosisReport(
            detection_t2      = evidence.detection_t2 or 0.0,
            detection_spe     = evidence.detection_spe or 0.0,
            anomaly_score     = evidence.anomaly_score or 0.0,
            fault_class       = evidence.fault_class if evidence.fault_class is not None else -1,
            fault_confidence  = evidence.fault_confidence or 0.0,
            top_variables     = evidence.top_variables,
            rag_case          = evidence.rag_case or "",
            diagnosis_text    = diag_text,
            recommended_action= "",
            severity          = "unknown",
        )
        compute_efs(report, evidence)
        return report


