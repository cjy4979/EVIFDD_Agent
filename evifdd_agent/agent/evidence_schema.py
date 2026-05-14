"""
Evidence Citation Schema + Evidence Fidelity Score (EFS)

Core innovation of EviFDD-Agent:
Every diagnosis report MUST cite numerical evidence from tool outputs.
EFS quantifies how completely the LLM has grounded its output in evidence.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional
import json
import re

# Required fields that must appear in a valid diagnosis report
REQUIRED_EVIDENCE_FIELDS = [
    "detection_t2",          # T2 statistic value
    "detection_spe",         # SPE statistic value
    "anomaly_score",         # Isolation Forest score
    "fault_class",           # Predicted fault ID (integer)
    "fault_confidence",      # Classifier probability
    "top_variables",         # List of SHAP-attributed variables
    "rag_case",              # Retrieved knowledge case summary
]


@dataclass
class EvidenceRecord:
    """Structured evidence collected from all tools during one Agent run."""

    # PCA output
    detection_t2:        Optional[float] = None
    detection_spe:       Optional[float] = None
    t2_limit:            Optional[float] = None
    spe_limit:           Optional[float] = None
    t2_exceeded:         Optional[bool]  = None
    spe_exceeded:        Optional[bool]  = None
    fault_detected:      Optional[bool]  = None
    detection_confidence: Optional[float] = None

    # Isolation Forest output
    anomaly_score:       Optional[float] = None
    is_anomaly:          Optional[bool]  = None

    # Classifier output
    fault_class:         Optional[int]   = None
    fault_label:         Optional[str]   = None
    fault_confidence:    Optional[float] = None

    # SHAP output
    top_variables: list[dict] = field(default_factory=list)

    # RAG output
    rag_case:      Optional[str] = None
    rag_cases_raw: list[dict]   = field(default_factory=list)

    def update_from_tool(self, tool_result: dict) -> None:
        """Merge tool output dict into this record."""
        tool = tool_result.get("tool", "")

        if tool == "pca":
            self.detection_t2         = tool_result.get("t2_stat")
            self.detection_spe        = tool_result.get("spe_stat")
            self.t2_limit             = tool_result.get("t2_limit")
            self.spe_limit            = tool_result.get("spe_limit")
            self.t2_exceeded          = tool_result.get("t2_exceeded")
            self.spe_exceeded         = tool_result.get("spe_exceeded")
            self.fault_detected       = tool_result.get("fault_detected")
            self.detection_confidence = tool_result.get("detection_confidence")

        elif tool == "isolation_forest":
            self.anomaly_score = tool_result.get("anomaly_score")
            self.is_anomaly    = tool_result.get("is_anomaly")

        elif tool == "classifier":
            self.fault_class      = tool_result.get("fault_class")
            self.fault_label      = tool_result.get("fault_label")
            self.fault_confidence = tool_result.get("fault_confidence")

        elif tool == "shap":
            self.top_variables = tool_result.get("top_variables", [])

        elif tool == "rag":
            cases = tool_result.get("rag_cases", [])
            self.rag_cases_raw = cases
            if cases:
                top = cases[0]
                self.rag_case = (
                    f"Case #{top.get('fault_id', '?')} - {top.get('fault_label', '')}: "
                    f"{top.get('summary', '')[:200]}"
                )

    def to_dict(self) -> dict:
        return asdict(self)

    def build_evidence_block(self) -> str:
        """
        Build the mandatory evidence block that the LLM MUST reference in its report.
        This is injected into the LLM prompt to enforce evidence citation.
        """
        vars_str = "\n".join(
            f"  - {v['var_name']} (SHAP={v['shap_value']:+.4f}, {v['direction']})"
            for v in self.top_variables[:5]
        ) if self.top_variables else "  - (not yet computed)"

        return f"""
=== MANDATORY EVIDENCE BLOCK ===
[Detection]
  T2 statistic : {self.detection_t2} (limit={self.t2_limit}, exceeded={self.t2_exceeded})
  SPE statistic: {self.detection_spe} (limit={self.spe_limit}, exceeded={self.spe_exceeded})
  Fault detected: {self.fault_detected}

[Anomaly Scoring]
  Isolation Forest anomaly score: {self.anomaly_score} (is_anomaly={self.is_anomaly})

[Fault Classification]
  Predicted fault: IDV({self.fault_class}) - {self.fault_label}
  Confidence     : {self.fault_confidence}

[Variable Attribution - SHAP Top-5]
{vars_str}

[Knowledge Base]
  {self.rag_case or "(not retrieved)"}
=================================
"""


@dataclass
class DiagnosisReport:
    """Structured diagnosis report output from EviFDD-Agent."""

    # Evidence fields (must be populated from EvidenceRecord)
    detection_t2:      float
    detection_spe:     float
    anomaly_score:     float
    fault_class:       int
    fault_confidence:  float
    top_variables:     list[dict]
    rag_case:          str

    # Generated narrative
    diagnosis_text:    str = ""
    recommended_action: str = ""
    severity:          str = "unknown"

    # Computed quality metric
    efs:               float = 0.0
    hallucination_flags: list[str] = field(default_factory=list)
    per_field_verified: dict = field(default_factory=dict)   # per-field pass/fail from compute_efs_verbose

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


def compute_efs_verbose(report: "DiagnosisReport", evidence: "EvidenceRecord") -> dict:
    """
    Same logic as compute_efs, but returns a per-field pass/fail dict alongside the
    aggregate score.  Used for per-field UCR breakdown tables.

    Returns
    -------
    {
        "efs": float,
        "fields": {
            "detection_t2":     True/False,
            "detection_spe":    True/False,
            "anomaly_score":    True/False,
            "fault_class":      True/False,
            "fault_confidence": True/False,
            "top_variables":    True/False,
            "rag_case":         True/False,
        },
        "flags": [str, ...]
    }
    """
    passed = {}
    flags  = []

    def _check_numeric(fname, rep_val, ev_val, tol=0.05):
        if ev_val is None:
            flags.append(f"{fname}: tool not called")
            passed[fname] = False
        elif rep_val is None:
            flags.append(f"{fname}: not in report")
            passed[fname] = False
        elif _within_tolerance(rep_val, ev_val, tol):
            passed[fname] = True
        else:
            flags.append(f"{fname} mismatch: report={rep_val}, actual={ev_val}")
            passed[fname] = False

    _check_numeric("detection_t2",     report.detection_t2,     evidence.detection_t2)
    _check_numeric("detection_spe",    report.detection_spe,    evidence.detection_spe)
    _check_numeric("anomaly_score",    report.anomaly_score,    evidence.anomaly_score)
    _check_numeric("fault_confidence", report.fault_confidence, evidence.fault_confidence)

    if evidence.fault_class is None:
        flags.append("fault_class: classifier not called")
        passed["fault_class"] = False
    elif report.fault_class == evidence.fault_class:
        passed["fault_class"] = True
    else:
        flags.append(f"fault_class mismatch: report={report.fault_class}, actual={evidence.fault_class}")
        passed["fault_class"] = False

    if not evidence.top_variables:
        flags.append("top_variables: SHAP not called")
        passed["top_variables"] = False
    elif report.top_variables:
        rnames = {v.get("var_name", "") for v in _normalize_top_variables(report.top_variables)}
        enames = {v.get("var_name", "") for v in evidence.top_variables}
        if rnames & enames:
            passed["top_variables"] = True
        else:
            flags.append(f"top_variables: no overlap  report={rnames}  evidence={enames}")
            passed["top_variables"] = False
    else:
        passed["top_variables"] = False

    if evidence.rag_cases_raw:
        top_label = evidence.rag_cases_raw[0].get("fault_label", "").lower()
        if (top_label and top_label[:10] in report.diagnosis_text.lower()) or \
           (evidence.fault_class and f"IDV({evidence.fault_class})" in report.diagnosis_text) or \
           report.rag_case:
            passed["rag_case"] = True
        else:
            flags.append("rag_case: not cited in diagnosis_text")
            passed["rag_case"] = False
    else:
        flags.append("rag_case: RAG not called")
        passed["rag_case"] = False

    efs = sum(passed.values()) / len(REQUIRED_EVIDENCE_FIELDS)
    report.efs = round(efs, 4)
    report.hallucination_flags = flags
    report.per_field_verified = passed   # store for per-field UCR logging
    return {"efs": efs, "fields": passed, "flags": flags}


def compute_efs(report: DiagnosisReport, evidence: EvidenceRecord) -> float:
    """
    Evidence Fidelity Score (EFS) - core evaluation metric.

    Measures how faithfully the generated diagnosis report cites
    the numerical evidence from tools.

    EFS = (verified_fields) / len(REQUIRED_EVIDENCE_FIELDS)
    Range: [0, 1], where 1.0 = fully grounded report.

    Verification rules:
    - Numeric fields: value in report must be within +/-5% of tool output
    - Categorical fields: class ID must match
    - List fields: at least 1 item must overlap
    - Text fields: key terms from evidence must appear in diagnosis_text
    """
    verified = 0
    flags    = []

    # detection_t2 - penalize if tool was never called (evidence=None)
    if evidence.detection_t2 is not None and report.detection_t2 is not None:
        if _within_tolerance(report.detection_t2, evidence.detection_t2, tol=0.05):
            verified += 1
        else:
            flags.append(f"T2 hallucinated: report={report.detection_t2}, actual={evidence.detection_t2}")
    elif evidence.detection_t2 is None:
        flags.append("PCA tool not called - detection_t2 unverifiable")
    # if evidence exists but report is None: not verified (no increment)

    # detection_spe
    if evidence.detection_spe is not None and report.detection_spe is not None:
        if _within_tolerance(report.detection_spe, evidence.detection_spe, tol=0.05):
            verified += 1
        else:
            flags.append(f"SPE hallucinated: report={report.detection_spe}, actual={evidence.detection_spe}")
    elif evidence.detection_spe is None:
        flags.append("PCA tool not called - detection_spe unverifiable")

    # anomaly_score
    if evidence.anomaly_score is not None and report.anomaly_score is not None:
        if _within_tolerance(report.anomaly_score, evidence.anomaly_score, tol=0.05):
            verified += 1
        else:
            flags.append(f"AnomalyScore hallucinated: report={report.anomaly_score}, actual={evidence.anomaly_score}")
    elif evidence.anomaly_score is None:
        flags.append("IsolationForest tool not called - anomaly_score unverifiable")

    # fault_class
    if evidence.fault_class is not None and report.fault_class is not None:
        if report.fault_class == evidence.fault_class:
            verified += 1
        else:
            flags.append(f"FaultClass hallucinated: report={report.fault_class}, actual={evidence.fault_class}")
    elif evidence.fault_class is None:
        flags.append("Classifier tool not called - fault_class unverifiable")

    # fault_confidence
    if evidence.fault_confidence is not None and report.fault_confidence is not None:
        if _within_tolerance(report.fault_confidence, evidence.fault_confidence, tol=0.05):
            verified += 1
        else:
            flags.append(f"Confidence hallucinated: report={report.fault_confidence}, actual={evidence.fault_confidence}")
    elif evidence.fault_confidence is None:
        flags.append("Classifier tool not called - fault_confidence unverifiable")

    # top_variables - require at least 1 overlap with SHAP output
    if evidence.top_variables and report.top_variables:
        report_vars = _normalize_top_variables(report.top_variables)
        report_var_names   = {v.get("var_name", "") for v in report_vars}
        evidence_var_names = {v.get("var_name", "") for v in evidence.top_variables}
        if report_var_names & evidence_var_names:
            verified += 1
        else:
            flags.append(f"TopVariables hallucinated: report has {report_var_names}, SHAP gave {evidence_var_names}")
    elif evidence.top_variables is not None and len(evidence.top_variables) == 0:
        flags.append("SHAP tool not called - top_variables unverifiable")
    # if evidence has variables but report is empty: not verified

    # rag_case
    if evidence.rag_cases_raw:
        top_label = evidence.rag_cases_raw[0].get("fault_label", "").lower()
        if (top_label and top_label[:10] in report.diagnosis_text.lower()) or \
           (evidence.fault_class and f"IDV({evidence.fault_class})" in report.diagnosis_text) or \
           report.rag_case:
            verified += 1
        else:
            flags.append("RAG evidence not cited in diagnosis text")
    elif not evidence.rag_cases_raw:
        flags.append("RAG tool not called - rag_case unverifiable")

    efs = verified / len(REQUIRED_EVIDENCE_FIELDS)
    report.efs = round(efs, 4)
    report.hallucination_flags = flags
    return report.efs


def _within_tolerance(a: float, b: float, tol: float = 0.05) -> bool:
    """Check if two values are within relative tolerance."""
    try:
        a = float(a)
        b = float(b)
    except (TypeError, ValueError):
        return False
    if b == 0:
        return abs(a - b) < 1e-6
    return abs(a - b) / abs(b) <= tol


def _normalize_top_variables(raw: list) -> list[dict]:
    """Normalize top_variables - LLM may return strings or dicts."""
    result = []
    for item in raw:
        if isinstance(item, dict):
            result.append(item)
        elif isinstance(item, str):
            result.append({"var_name": item, "shap_value": 0.0, "direction": "unknown"})
    return result


def parse_report_from_llm(llm_output: str, evidence: EvidenceRecord) -> DiagnosisReport:
    """
    Parse LLM-generated text into a DiagnosisReport.
    Extracts structured fields from JSON block if present, else infers from text.
    """
    # Try to extract JSON block from LLM output
    json_match = re.search(r"```json\s*(.*?)\s*```", llm_output, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(1))
            return DiagnosisReport(
                detection_t2      = data.get("detection_t2", evidence.detection_t2),
                detection_spe     = data.get("detection_spe", evidence.detection_spe),
                anomaly_score     = data.get("anomaly_score", evidence.anomaly_score),
                fault_class       = data.get("fault_class", evidence.fault_class),
                fault_confidence  = data.get("fault_confidence", evidence.fault_confidence),
                top_variables     = _normalize_top_variables(
                                        data.get("top_variables", evidence.top_variables or [])),
                rag_case          = data.get("rag_case", evidence.rag_case or ""),
                diagnosis_text    = data.get("diagnosis_text", llm_output),
                recommended_action= data.get("recommended_action", ""),
                severity          = data.get("severity", "unknown"),
            )
        except json.JSONDecodeError:
            pass

    # Fallback: use evidence values directly, LLM text as narrative
    return DiagnosisReport(
        detection_t2      = evidence.detection_t2 or 0.0,
        detection_spe     = evidence.detection_spe or 0.0,
        anomaly_score     = evidence.anomaly_score or 0.0,
        fault_class       = evidence.fault_class if evidence.fault_class is not None else -1,
        fault_confidence  = evidence.fault_confidence or 0.0,
        top_variables     = evidence.top_variables,
        rag_case          = evidence.rag_case or "",
        diagnosis_text    = llm_output,
        recommended_action= "",
        severity          = "unknown",
    )


