"""Project configuration - re-exports the LLM surface and sets file paths."""
import os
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


# Project roots
DATA_DIR = PROJECT_ROOT / "input"
TEST_DIR = PROJECT_ROOT / "test" / "test_questions"
_ARTIFACTS_BASE = (PROJECT_ROOT / "artifacts").resolve()


# Cache directory with extension. 
# For TSA --> ASP pipeline
def _resolve_cache_dir(raw_ext: str | None) -> Path:
    """artifacts/ + a validated relative extension (empty → artifacts/)."""
    ext = (raw_ext or "").strip().replace("\\", "/")
    if not ext:
        return _ARTIFACTS_BASE

    if ext.startswith("~"):
        raise ValueError(f"CACHE_EXT must not start with '~': {raw_ext!r}")

    p = Path(ext)
    if p.is_absolute():
        raise ValueError(
            f"CACHE_EXT must be a relative subpath under "
            f"artifacts/, got absolute path: {raw_ext!r}"
        )
    if ".." in p.parts:
        raise ValueError(f"CACHE_EXT must not contain '..' components: {raw_ext!r}")

    candidate = (_ARTIFACTS_BASE / p).resolve()
    if not candidate.is_relative_to(_ARTIFACTS_BASE):
        raise ValueError(
            f"CACHE_EXT escapes artifacts/: {raw_ext!r} → {candidate}"
        )
    return candidate
CACHE_DIR = _resolve_cache_dir(os.getenv("CACHE_EXT"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)


'''
---------------------------
Human maintained inputs
---------------------------
'''
# For TSA --> ASP pipeline
TSA_ITEMS_FILE  = DATA_DIR / "tsa_all.json"                 # Scraped TSA data
ATTRIBUTES_FILE = DATA_DIR / "tsa_attributes.json"          # Schema of allowed attributes/rules
GROUPINGS_FILE  = DATA_DIR / "tsa_properties_grouped.json"  # Groups of items by properties, used for validation


# Golden rules
GOLD_DIR = DATA_DIR / "golden_rules"
GOLDEN_RULES_JSON      = GOLD_DIR / "rules.json"

'''
---------------------------
Golden ASP rules 
- Used by NeSy system
---------------------------
'''
GOLDEN_ASP_DIR =  GOLD_DIR / "asp" 
GOLDEN_ENCODING = GOLDEN_ASP_DIR / "encoding.lp"
GOLDEN_RULES = GOLDEN_ASP_DIR  / "rules.lp"      # for clingo


'''
---------------------------
Intermediate files for converting ASP --> TSA
---------------------------
'''
# 1. Deduplicate tsa_all.json notes
SENTENCES_FILE  = DATA_DIR / "sentences.json"

# 2. Decompose notes into atomic sentences
PARTS_RAW_FILE = CACHE_DIR / "parts_raw.json"     # unfiltered decomposition output
PARTS_FILE     = CACHE_DIR / "parts.json"         # filtered parts + advisories + implications

# 3. Extract rules
    # Rough
RULES_DRAFT_FILE     = CACHE_DIR / "rules_draft.json"               # {rules, clusters}
RULES_UNCONDITIONAL_FILE = CACHE_DIR / "rules_unconditional.json"   # {rules}
    # Validated
RULES_VALIDATED_FILE = CACHE_DIR / "rules_validated.json"           # {rules, review}

# 4. Compile to ASP 
ASP_DIR       = CACHE_DIR / "asp"
ENCODING_FILE = ASP_DIR / "encoding.lp"
RULES_LP_FILE = ASP_DIR / "rules.lp"

'''
---------------------------
Settings for ASP --> TSA conversion
---------------------------
'''
# Shared domain constraints
SCALE = 1000                            # integers only in ASP: scale by 1000
BAGS  = ("carry_on", "checked")         # the two transport contexts

# Tuning
CLASSIFY_BATCH_CHARS = 3000  # max characters per classification batch
HUB_SENTENCE_COUNT   = 10    # items appearing in <= this many parts are clustered together
MAX_CLUSTER_ITEMS    = 8     # max distinct items per extraction cluster
MAX_CLUSTER_CHARS    = 3000  # max source text characters per extraction cluster