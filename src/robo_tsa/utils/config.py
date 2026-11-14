"""Project configuration - re-exports the LLM surface and sets file paths."""
from pathlib import Path

# Re-exported LLM configuration
from robo_tsa.llm_config import (
    ENV_FILE,          
    LLM_PROVIDERS,    
    LLM_SPEC,         
    LLM_SPECS,         
    LLM_TEMPERATURE,  
    PROJECT_ROOT,      
    PROVIDER,         
    build_chat_model,  
)

from robo_tsa.llm_config.config import PROJECT_ROOT


# ---------------------------------------
# FILE PATHS
# ---------------------------------------
DATA_DIR      = PROJECT_ROOT / "input"          
CACHE_DIR     = PROJECT_ROOT / "artifacts" / "ollama"        

# Inputs
SENTENCES_FILE  = DATA_DIR / "sentences.json"    
TSA_ITEMS_FILE  = DATA_DIR / "tsa_all.json"      
ATTRIBUTES_FILE = DATA_DIR / "tsa_attributes.json"

# Stage 1: Decompose into atomic sentences
PARTS_RAW_FILE = CACHE_DIR / "parts_raw.json"     # unfiltered decomposition output
PARTS_FILE     = CACHE_DIR / "parts.json"         # filtered parts + advisories + implications

# Stage 2: Extract rules
RULES_DRAFT_FILE = CACHE_DIR / "rules_draft.json" # {rules, clusters}

# Stage 3: Validate
RULES_FINAL_FILE = CACHE_DIR / "rules.json"       # final rule set + audit report


# ---------------------------------------
# TUNING
# ---------------------------------------
CLASSIFY_BATCH_CHARS = 3000  # max characters per classification batch
HUB_SENTENCE_COUNT   = 10    # items appearing in <= this many parts are clustered together
MAX_CLUSTER_ITEMS    = 8     # max distinct items per extraction cluster
MAX_CLUSTER_CHARS    = 3000  # max source text characters per extraction cluster