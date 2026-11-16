"""Public surface of the llm_config package."""
from .backoff import (
    aretry_call,
    backoff_settings,
    compute_delay,
    env_float,
    env_int,
    retry_call,
)
from .config import (
    ENV_FILE,
    LLM_PROVIDERS,
    LLM_SPEC,
    LLM_SPECS,
    LLM_TEMPERATURE,
    OMNIROUTER_API_KEY,
    OMNIROUTER_BASE_URL,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    PROJECT_ROOT,
    PROVIDER,
    PROVIDER_KEY_VARS,
    SUPPORTED_PROVIDERS,
    build_chat_model,
)

__all__ = [
    # backoff
    "aretry_call", "backoff_settings", "compute_delay",
    "env_float", "env_int", "retry_call",
    # client
    "call_llm_json", "stable_hash",
    # config
    "ENV_FILE", "PROJECT_ROOT",
    "LLM_PROVIDERS", "LLM_SPEC", "LLM_SPECS", "LLM_TEMPERATURE",
    "OMNIROUTER_API_KEY", "OMNIROUTER_BASE_URL",
    "OPENROUTER_API_KEY", "OPENROUTER_BASE_URL",
    "PROVIDER", "PROVIDER_KEY_VARS", "SUPPORTED_PROVIDERS",
    "build_chat_model",
]