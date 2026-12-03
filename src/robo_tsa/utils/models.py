"""Model aliases and the --model flag (pattern from multi-agent-qbaf-llm).

Keep this module free of robo_tsa.utils.config / robo_tsa.llm_config imports:
those read LLM_MODELS when first imported, so apply_model_flag() must run
before them.
"""
import os
import sys

# Short aliases -> full HuggingFace model IDs (served by vLLM on kaiju)
MODEL_ALIASES = {
    "qwen-8b":    "Qwen/Qwen3-8B",
    "llama-8b":   "meta-llama/Llama-3.1-8B-Instruct",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
}

# Aliases that map to a full "<provider>/<model>" spec (not served by vLLM)
API_ALIASES = {
    "gpt-4o-mini": "openai/gpt-4o-mini",
    "gpt-4o":      "openai/gpt-4o",
}

PROVIDERS = ("ollama", "mistral", "openai", "openrouter", "omnirouter", "vllm")


def resolve_model(name: str) -> str:
    """Resolve an alias or pass through a full HF model ID."""
    return MODEL_ALIASES.get(name, name)


def model_spec(name: str) -> str:
    """Alias / HF ID -> "vllm/<id>"; a "<provider>/<model>" spec passes through."""
    if name in API_ALIASES:
        return API_ALIASES[name]
    if name.split("/", 1)[0] in PROVIDERS:
        return name
    return f"vllm/{resolve_model(name)}"


def model_help() -> str:
    return ("Model alias, full HF model ID, or '<provider>/<model>' spec. "
            "Overrides LLM_MODELS in .env. Aliases: "
            + ", ".join(f"{k} ({v})" for k, v in {**MODEL_ALIASES, **API_ALIASES}.items()))


def apply_model_flag(argv=None) -> str | None:
    """Pre-scan argv for --model and set LLM_MODELS before config is imported."""
    argv = sys.argv[1:] if argv is None else argv
    for i, arg in enumerate(argv):
        if arg == "--model" and i + 1 < len(argv):
            name = argv[i + 1]
        elif arg.startswith("--model="):
            name = arg.split("=", 1)[1]
        else:
            continue
        os.environ["LLM_MODELS"] = model_spec(name)
        return os.environ["LLM_MODELS"]
    return None
