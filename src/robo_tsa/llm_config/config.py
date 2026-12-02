"""LLM configuration — provider list, structured output, backoff.

Env keys:
    LLM_MODELS          comma-separated "<provider>/<model>" specs (required)
    LLM_TEMPERATURE     optional float
    OLLAMA_BASE_URL
    MISTRAL_API_KEY / MISTRAL_BASE_URL
    OPENROUTER_API_KEY / OPENROUTER_BASE_URL
    OMNIROUTER_API_KEY / OMNIROUTER_BASE_URL
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_core.runnables import Runnable

from .backoff import aretry_call, backoff_settings, retry_call


SUPPORTED_PROVIDERS = ("ollama", "mistral", "openai", "openrouter", "omnirouter", "vllm")
DEFAULT_OMNIROUTER_BASE_URL = "http://localhost:20128/v1"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_VLLM_BASE_URL = "http://localhost:8000/v1"

PROVIDER_KEY_VARS = {
    "mistral":    "MISTRAL_API_KEY",
    "openai":     "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "omnirouter": "OMNIROUTER_API_KEY",
}


# ---------------------------------------------------------------------------
# Project / env discovery
# ---------------------------------------------------------------------------
def _find_project_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / ".env").exists() or (candidate / "pyproject.toml").exists():
            return candidate
    return start


_here = Path(__file__).resolve().parent
PROJECT_ROOT = _find_project_root(_here)
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE)


# ---------------------------------------------------------------------------
# Env helpers + spec parsing
# ---------------------------------------------------------------------------
def _clean(value, default: str = "") -> str:
    if value is None:
        return default
    return value.strip().strip('"').strip("'")


def _specs_from_env() -> list[str]:
    raw = _clean(os.getenv("LLM_MODELS"))
    if not raw:
        raise RuntimeError(
            "LLM_MODELS is not set. Add a comma-separated list of "
            "'<provider>/<model>' specs to your .env, e.g.\n"
            "    LLM_MODELS=ollama/llama3.1:8b"
        )

    specs: list[str] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        provider, sep, model = part.partition("/")
        if not sep or not model:
            raise ValueError(f"Bad LLM spec {part!r}: expected '<provider>/<model>'")
        if provider not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported provider {provider!r} in {part!r}; "
                f"use one of: {', '.join(SUPPORTED_PROVIDERS)}"
            )
        specs.append(part)

    specs = list(dict.fromkeys(specs))
    if not specs:
        raise RuntimeError(f"LLM_MODELS is empty: {raw!r}")
    return specs


def _missing_credential(spec: str) -> Optional[str]:
    var = PROVIDER_KEY_VARS.get(spec.split("/", 1)[0])
    if var is None:
        return None
    return None if _clean(os.getenv(var)) else var


def _resolve_specs() -> list[str]:
    requested = _specs_from_env()
    usable = []
    for spec in requested:
        missing = _missing_credential(spec)
        if missing:
            print(f"[llm] skipping {spec}: {missing} is not set")
            continue
        usable.append(spec)
    if not usable:
        missing = sorted({m for m in (_missing_credential(s) for s in requested) if m})
        hint = f" Set {', '.join(missing)} or drop those specs." if missing else ""
        raise RuntimeError(
            "No usable LLM providers in LLM_MODELS." + hint +
            " Add e.g. LLM_MODELS=ollama/llama3.1:8b to your .env."
        )
    return usable


def _temperature() -> Optional[float]:
    raw = _clean(os.getenv("LLM_TEMPERATURE")).lower()
    if raw in ("", "none", "null"):
        return None
    return float(raw)


LLM_SPECS: list[str] = _resolve_specs()
LLM_SPEC: str = LLM_SPECS[0]
LLM_TEMPERATURE: Optional[float] = _temperature()
# Sampling seed for every model built here (LLM_SEED env; set per run by run_qa_eval --seeds)
LLM_SEED: Optional[int] = int(os.environ["LLM_SEED"]) if _clean(os.getenv("LLM_SEED")) else None
PROVIDER: str = LLM_SPEC.split("/", 1)[0]
LLM_PROVIDERS: list[str] = list(dict.fromkeys(s.split("/", 1)[0] for s in LLM_SPECS))
OMNIROUTER_MODELS: list[str] = [
    s.split("/", 1)[1] for s in LLM_SPECS if s.startswith("omnirouter/")
]
OMNIROUTER_BASE_URL: str = (
    _clean(os.getenv("OMNIROUTER_BASE_URL")) or DEFAULT_OMNIROUTER_BASE_URL
).rstrip("/")
OMNIROUTER_API_KEY: str = _clean(os.getenv("OMNIROUTER_API_KEY"))

OPENROUTER_BASE_URL: str = (
    _clean(os.getenv("OPENROUTER_BASE_URL")) or DEFAULT_OPENROUTER_BASE_URL
).rstrip("/")
OPENROUTER_API_KEY: str = _clean(os.getenv("OPENROUTER_API_KEY"))

OPENAI_API_KEY: str = _clean(os.getenv("OPENAI_API_KEY"))

VLLM_BASE_URL: str = (
    _clean(os.getenv("VLLM_BASE_URL")) or DEFAULT_VLLM_BASE_URL
).rstrip("/")
VLLM_API_KEY: str = _clean(os.getenv("VLLM_API_KEY")) or "EMPTY"  # vLLM accepts any key unless started with --api-key

# ---------------------------------------------------------------------------
# OmniRoute bootstrap
# ---------------------------------------------------------------------------
_OMNIROUTE_OK: Optional[bool] = None   # None = untried, True = up, False = down


def _ensure_omniroute() -> bool:
    global _OMNIROUTE_OK
    if _OMNIROUTE_OK is None:
        try:
            from .setup_omniroute import ensure_ready
            ensure_ready()
            _OMNIROUTE_OK = True
        except Exception as exc:
            print(f"[llm] OmniRoute unavailable: {type(exc).__name__}: {exc}")
            _OMNIROUTE_OK = False
    return _OMNIROUTE_OK


def _effective_specs() -> list[str]:
    if not any(s.startswith("omnirouter/") for s in LLM_SPECS):
        return LLM_SPECS
    if _ensure_omniroute():
        return LLM_SPECS

    keep = [s for s in LLM_SPECS if not s.startswith("omnirouter/")]
    if not keep:
        raise RuntimeError(
            "OmniRoute could not start and LLM_MODELS has no non-omnirouter "
            "specs. Start it with `omniroute`, or add e.g. "
            "ollama/llama3.1:8b to LLM_MODELS."
        )
    print(f"[llm] continuing without OmniRoute — "
          f"dropped {len(LLM_SPECS) - len(keep)} spec(s)")
    return keep


# ---------------------------------------------------------------------------
# Structured output
# ---------------------------------------------------------------------------
def _structured_runnable(model, schema):
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    from langchain_core.runnables import RunnableLambda

    schema_json = json.dumps(
        schema.model_json_schema() if hasattr(schema, "model_json_schema")
        else schema.schema() if hasattr(schema, "schema")
        else schema,
        indent=2, default=str,
    )
    instruction = (
        "\n\n## OUTPUT FORMAT\n\n"
        "Respond ONLY with a single JSON object matching this schema. "
        "No prose, no code fences.\n"
        f"Schema:\n{schema_json}"
    )

    def _text(resp):
        content = getattr(resp, "content", resp)
        if isinstance(content, list):
            content = "".join(
                t.get("text", "") if isinstance(t, dict) else str(t) for t in content
            )
        return str(content)

    def _parse(text):
        t = (text or "").strip()
        if t.startswith("```"):
            t = re.sub(r"^```(?:json)?\s*", "", t)
            t = re.sub(r"\s*```$", "", t)
        starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
        if not starts:
            raise ValueError(f"No JSON in reply: {t[:200]!r}")
        t = t[min(starts):]

        obj = json.loads(t)
        if isinstance(obj, list):
            fields = getattr(schema, "model_fields", {})
            if "tasks" in fields:
                defaults = {"tasks": obj}
                if "reasoning" in fields and fields["reasoning"].is_required():
                    defaults["reasoning"] = ""
                if "intent" in fields:
                    defaults["intent"] = "execute"
                obj = defaults

        return schema.model_validate(obj) if hasattr(schema, "model_validate") else obj

    def _prep(prompt_value):
        msgs = prompt_value.to_messages() if hasattr(prompt_value, "to_messages") else list(prompt_value)
        if msgs and isinstance(msgs[0], SystemMessage):
            return [SystemMessage(content=str(msgs[0].content) + instruction)] + msgs[1:]
        return [SystemMessage(content=instruction)] + msgs

    async def _ainvoke(prompt_value):
        msgs = _prep(prompt_value)
        for attempt in range(2):
            resp = await model.ainvoke(msgs)
            text = _text(resp)
            try:
                return _parse(text)
            except Exception as exc:
                if attempt == 1:
                    raise
                msgs = msgs + [
                    AIMessage(content=text),
                    HumanMessage(content=f"Could not parse as JSON ({exc}). Reply ONLY with JSON."),
                ]

    def _invoke(prompt_value):
        msgs = _prep(prompt_value)
        for attempt in range(2):
            resp = model.invoke(msgs)
            text = _text(resp)
            try:
                return _parse(text)
            except Exception as exc:
                if attempt == 1:
                    raise
                msgs = msgs + [
                    AIMessage(content=text),
                    HumanMessage(content=f"Could not parse as JSON ({exc}). Reply ONLY with JSON."),
                ]

    return RunnableLambda(_invoke, afunc=_ainvoke)


# ---------------------------------------------------------------------------
# Which langchain errors are worth retrying
# ---------------------------------------------------------------------------
_RETRY_MARKERS = (
    "rate limit", "rate_limit", "rate-limit", "429",
    "too many requests", "quota",
    "timeout", "timed out",
    "connection",
    "overloaded", "temporarily", "capacity",
    "502", "503", "504", "server error",
)


def _is_retryable_llm_error(exc: BaseException) -> bool:
    status = (
        getattr(exc, "status_code", None)
        or getattr(exc, "http_status", None)
        or getattr(getattr(exc, "response", None), "status_code", None)
    )
    if isinstance(status, int):
        return status in (408, 425, 429) or 500 <= status < 600
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in _RETRY_MARKERS)


# ---------------------------------------------------------------------------
# Fallback runnables
# ---------------------------------------------------------------------------
class _Fallback(Runnable):
    """Try each runnable in order, with exponential backoff between retries."""

    def __init__(self, runnables):
        self.runnables = list(runnables)

    def invoke(self, input, config=None, **kwargs):
        settings = backoff_settings()
        last: Optional[BaseException] = None
        for i, r in enumerate(self.runnables):
            try:
                return retry_call(
                    lambda r=r: r.invoke(input, config=config, **kwargs),
                    retry_if=_is_retryable_llm_error,
                    on_retry=lambda exc, attempt, delay, i=i: print(
                        f"[llm] model[{i}] retry {attempt + 1} in {delay:.1f}s: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                    **settings,
                )
            except Exception as exc:
                last = exc
                print(f"[llm] fallback: model[{i}] failed: "
                      f"{type(exc).__name__}: {exc}")
        raise last or RuntimeError("No runnables configured")

    async def ainvoke(self, input, config=None, **kwargs):
        settings = backoff_settings()
        last: Optional[BaseException] = None
        for i, r in enumerate(self.runnables):
            try:
                return await aretry_call(
                    lambda r=r: r.ainvoke(input, config=config, **kwargs),
                    retry_if=_is_retryable_llm_error,
                    on_retry=lambda exc, attempt, delay, i=i: print(
                        f"[llm] model[{i}] retry {attempt + 1} in {delay:.1f}s: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                    **settings,
                )
            except Exception as exc:
                last = exc
                print(f"[llm] fallback: model[{i}] failed: "
                      f"{type(exc).__name__}: {exc}")
        raise last or RuntimeError("No runnables configured")


class _ModelFallback(_Fallback):
    """Rotate chat models. Structured output uses a lenient parser per model,
    so a bad-JSON reply from model A falls through to model B."""

    def with_structured_output(self, schema, **kwargs):
        return _Fallback([_structured_runnable(m, schema) for m in self.runnables])


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------
def _build_one(spec: str, temperature, **kwargs):
    provider, _, model = spec.partition("/")
    if not model:
        raise ValueError(f"Bad LLM spec {spec!r}; expected '<provider>/<model>'")
    if LLM_SEED is not None and provider != "mistral":   # OpenAI-compatible APIs and Ollama take `seed`
        kwargs.setdefault("seed", LLM_SEED)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        if model == "qwen3:8b":
            kwargs.setdefault("reasoning", False)
            kwargs.setdefault("num_predict", 512)

        return ChatOllama(model=model, temperature=temperature, **kwargs)

    if provider == "mistral":
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(model=model, temperature=temperature, **kwargs)

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        if not OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is not set but LLM_MODELS contains "
                "an openai/* spec"
            )
        return ChatOpenAI(model=model, temperature=temperature, api_key=OPENAI_API_KEY, **kwargs)

    if provider == "openrouter":
        from langchain_openai import ChatOpenAI
        if not OPENROUTER_API_KEY:
            raise ValueError(
                "OPENROUTER_API_KEY is not set but LLM_MODELS contains "
                "an openrouter/* spec"
            )
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            base_url=OPENROUTER_BASE_URL,
            api_key=OPENROUTER_API_KEY,
            **kwargs,
        )
    
    if provider == "omnirouter":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            base_url=OMNIROUTER_BASE_URL,
            api_key=OMNIROUTER_API_KEY,
            **kwargs,
        )

    if provider == "vllm":
        from langchain_openai import ChatOpenAI
        if "qwen3" in model.lower():
            # Qwen3 thinks out loud by default, which breaks JSON output
            kwargs.setdefault("extra_body", {"chat_template_kwargs": {"enable_thinking": False}})
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            base_url=VLLM_BASE_URL,
            api_key=VLLM_API_KEY,
            **kwargs,
        )

    raise ValueError(f"Unsupported LLM provider {provider!r} in {spec!r}")


def build_chat_model(temperature=None, **kwargs):
    temp = LLM_TEMPERATURE if temperature is None else temperature
    specs = _effective_specs()
    models = [_build_one(spec, temp, **kwargs) for spec in specs]
    if len(models) == 1:
        return models[0]
    return _ModelFallback(models)
