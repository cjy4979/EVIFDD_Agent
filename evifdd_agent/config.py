"""
EviFDD-Agent Configuration
Evidence-Constrained Tool-Augmented LLM Agent for Industrial Process Fault Diagnosis
"""

import os

# Supports: "anthropic", "openai", "deepseek"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")
DEEPSEEK_API_KEY  = os.getenv("DEEPSEEK_API_KEY", "")

# Model IDs for each provider
# DeepSeek new names (2026-04): deepseek-v4-flash / deepseek-v4-pro
# (deepseek-chat -> v4-flash non-thinking; deepseek-reasoner -> v4-flash thinking; deprecated 2026-07-24)
LLM_MODELS = {
    "anthropic":       os.getenv("ANTHROPIC_MODEL", "claude-opus-4-6"),
    "openai":          os.getenv("OPENAI_MODEL",    "gpt-4o"),
    "deepseek":        os.getenv("DEEPSEEK_MODEL",  "deepseek-v4-flash"),  # default: flash
    "deepseek-flash":  "deepseek-v4-flash",   # fast, non-thinking mode
    "deepseek-pro":    "deepseek-v4-pro",     # slow, full reasoning
}

# DeepSeek-specific settings
DEEPSEEK_BASE_URL      = "https://api.deepseek.com"
DEEPSEEK_TIMEOUT_PRO   = 300   # seconds - v4-pro reasoning can take 2-3 min
DEEPSEEK_TIMEOUT_FLASH = 60    # seconds - v4-flash is fast

# Thinking/reasoning mode (only for deepseek-v4-pro)
DEEPSEEK_THINKING_ENABLED = True
DEEPSEEK_REASONING_EFFORT  = "high"   # "low"|"medium"|"high"

TEP_DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "tep_raw")
TEP_N_FAULTS = 21          # IDV(1)~IDV(21); 0 = normal
TEP_N_TRAIN_SAMPLES = 500  # per fault class, training set
TEP_N_TEST_SAMPLES  = 960  # per fault class, test set

# TEP variable names (52 process variables)
TEP_VARIABLE_NAMES = [
    "A feed",            # XMEAS(1)
    "D feed",            # XMEAS(2)
    "E feed",            # XMEAS(3)
    "Total feed",        # XMEAS(4)
    "Recycle flow",      # XMEAS(5)
    "Reactor feed rate", # XMEAS(6)
    "Reactor pressure",  # XMEAS(7)
    "Reactor level",     # XMEAS(8)
    "Reactor temperature",# XMEAS(9)
    "Purge rate",        # XMEAS(10)
    "Product sep temp",  # XMEAS(11)
    "Product sep level", # XMEAS(12)
    "Prod sep pressure", # XMEAS(13)
    "Prod sep uflow",    # XMEAS(14)
    "Stripper level",    # XMEAS(15)
    "Stripper pressure", # XMEAS(16)
    "Stripper uflow",    # XMEAS(17)
    "Stripper temperature",# XMEAS(18)
    "Stripper steam flow",# XMEAS(19)
    "Compressor work",   # XMEAS(20)
    "Reactor cool water temp",# XMEAS(21)
    "Cond cool water temp",   # XMEAS(22)
    "Comp A",            # XMEAS(23)
    "Comp B",            # XMEAS(24)
    "Comp C",            # XMEAS(25)
    "Comp D",            # XMEAS(26)
    "Comp E",            # XMEAS(27)
    "Comp F",            # XMEAS(28)
    "Comp G",            # XMEAS(29)
    "Comp H",            # XMEAS(30)
    "Comp D (feed)",     # XMEAS(31)
    "Comp E (feed)",     # XMEAS(32)
    "Comp F (feed)",     # XMEAS(33)
    "Comp A/C (feed)",   # XMEAS(34)
    "Comp G (purge)",    # XMEAS(35)
    "Comp H (purge)",    # XMEAS(36)
    "Comp D (purge)",    # XMEAS(37)
    "Comp E (purge)",    # XMEAS(38)
    "Comp F (purge)",    # XMEAS(39)
    "Comp A (purge)",    # XMEAS(40)
    "Comp B (purge)",    # XMEAS(41)
    "Comp C (purge)",    # XMEAS(42)
    "Comp G (product)",  # XMEAS(43)
    "Comp H (product)",  # XMEAS(44)
    "Comp F (product)",  # XMEAS(45)
    "Comp D/E ratio",    # XMEAS(46)
    "XMV(1) D feed valve",    # XMV(1)
    "XMV(2) E feed valve",    # XMV(2)
    "XMV(3) A feed valve",    # XMV(3)
    "XMV(4) Total feed valve",# XMV(4)
    "XMV(5) Compressor recycle valve", # XMV(5)
    "XMV(6) Purge valve",     # XMV(6)
    "XMV(7) Sep liquid valve", # XMV(7)
]

TEP_FAULT_DESCRIPTIONS = {
    0:  "Normal operation",
    1:  "A/C feed ratio step change",
    2:  "B composition step change",
    3:  "D feed temperature step change",
    4:  "Reactor cooling water inlet temperature step change",
    5:  "Condenser cooling water inlet temperature step change",
    6:  "A feed loss (step change)",
    7:  "C header pressure (step change)",
    8:  "A, B, C feed composition random variation",
    9:  "D feed temperature random variation",
    10: "C feed temperature random variation",
    11: "Reactor cooling water inlet temperature random variation",
    12: "Condenser cooling water inlet temperature random variation",
    13: "Reaction kinetics slow drift",
    14: "Reactor cooling water valve sticking",
    15: "Condenser cooling water valve sticking",
    16: "Unknown fault",
    17: "Unknown fault",
    18: "Unknown fault",
    19: "Unknown fault",
    20: "Unknown fault",
    21: "Valve position constant (stream 4)",
}

PCA_N_COMPONENTS = 10       # principal components to retain
PCA_ALPHA = 0.01            # significance level for control limits

IF_CONTAMINATION = 0.05
IF_N_ESTIMATORS  = 200
IF_RANDOM_STATE  = 42

CLASSIFIER_TYPE = "xgboost"    # "xgboost" | "lightgbm"
CLASSIFIER_RANDOM_STATE = 42

CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "knowledge_base", "chroma_db")
RAG_TOP_K = 3

EFS_REQUIRED_FIELDS = [
    "detection_t2", "detection_spe", "anomaly_score",
    "fault_class", "fault_confidence",
    "top_variables",          # list of {name, shap_value}
    "rag_case"                # retrieved knowledge
]
EFS_THRESHOLD = 0.85          # minimum acceptable EFS

AGENT_MAX_STEPS = 10
AGENT_TEMPERATURE = 0.0       # deterministic for reproducibility

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
RANDOM_SEED  = 42
N_TEST_SAMPLES_PER_FAULT = 50   # samples per fault to run through agent (cost control)

