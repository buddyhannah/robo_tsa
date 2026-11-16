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


# ---------------------------------------
# FILE PATHS
# ---------------------------------------
DATA_DIR = PROJECT_ROOT / "input"
TEST_DIR = PROJECT_ROOT / "test"

_ARTIFACTS_BASE = (PROJECT_ROOT / "artifacts").resolve()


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

# Inputs
SENTENCES_FILE  = DATA_DIR / "sentences.json"
TSA_ITEMS_FILE  = DATA_DIR / "tsa_all.json"
ATTRIBUTES_FILE = DATA_DIR / "tsa_attributes.json"
RULES_FILE      = DATA_DIR / "rules.json"

# Decompose into atomic sentences
PARTS_RAW_FILE = CACHE_DIR / "parts_raw.json"     # unfiltered decomposition output
PARTS_FILE     = CACHE_DIR / "parts.json"         # filtered parts + advisories + implications

# Extract rules
RULES_DRAFT_FILE = CACHE_DIR / "rules_draft.json" # {rules, clusters}


# Compile to ASP
ASP_DIR      = DATA_DIR / "asp"
ENCODING_FILE = ASP_DIR / "encoding.lp"
RULES_LP_FILE = ASP_DIR / "rules.lp"
SCENARIO_FILE = ASP_DIR / "scenario.lp"

# Test generation / querying
TEST_QUESTIONS_FILE = TEST_DIR / "test_questions.json"
TEST_ANSWERS_FILE   = TEST_DIR / "test_answers.json"


# ---------------------------------------
# SHARED DOMAIN CONSTANTS
# ---------------------------------------
SCALE = 1000                            # integers only in ASP: scale by 1000
BAGS  = ("carry_on", "checked")         # the two transport contexts
PASSENGER_LEVEL = {"quart_bag_count"}   # attrs that describe the passenger, not an item


# ---------------------------------------
# TUNING
# ---------------------------------------
CLASSIFY_BATCH_CHARS = 3000  # max characters per classification batch
HUB_SENTENCE_COUNT   = 10    # items appearing in <= this many parts are clustered together
MAX_CLUSTER_ITEMS    = 8     # max distinct items per extraction cluster
MAX_CLUSTER_CHARS    = 3000  # max source text characters per extraction cluster