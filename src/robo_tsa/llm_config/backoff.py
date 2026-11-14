"""Exponential backoff helpers"""
from __future__ import annotations

import asyncio
import os
import random
import time
from typing import Awaitable, Callable, Optional, TypeVar

T = TypeVar("T")

DEFAULT_MAX_ATTEMPTS = 5
DEFAULT_BASE_DELAY = 1.0
DEFAULT_MAX_DELAY = 60.0
DEFAULT_JITTER = 0.25


# ---------------------------------------------------------------------------
# Env helpers
# ---------------------------------------------------------------------------
def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def backoff_settings(prefix: str = "LLM_") -> dict:
    return dict(
        attempts=env_int(f"{prefix}MAX_RETRIES", DEFAULT_MAX_ATTEMPTS),
        base=env_float(f"{prefix}BACKOFF_BASE", DEFAULT_BASE_DELAY),
        max_delay=env_float(f"{prefix}BACKOFF_MAX", DEFAULT_MAX_DELAY),
        jitter=env_float(f"{prefix}BACKOFF_JITTER", DEFAULT_JITTER),
    )


# ---------------------------------------------------------------------------
# Delay calculation
# ---------------------------------------------------------------------------
def compute_delay(
    attempt: int,
    base: float = DEFAULT_BASE_DELAY,
    max_delay: float = DEFAULT_MAX_DELAY,
    jitter: float = DEFAULT_JITTER,
) -> float:
    """Seconds to wait before retry #``attempt`` (0-based)."""
    delay = min(max_delay, base * (2 ** attempt))
    if jitter:
        delay *= 1.0 + random.uniform(-jitter, jitter)
    return max(0.0, delay)


# ---------------------------------------------------------------------------
# Sync / async retry wrappers
# ---------------------------------------------------------------------------
def retry_call(
    fn: Callable[[], T],
    *,
    attempts: int = DEFAULT_MAX_ATTEMPTS,
    base: float = DEFAULT_BASE_DELAY,
    max_delay: float = DEFAULT_MAX_DELAY,
    jitter: float = DEFAULT_JITTER,
    retry_if: Optional[Callable[[BaseException], bool]] = None,
    on_retry: Optional[Callable[[BaseException, int, float], Optional[float]]] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    attempts = max(1, int(attempts))
    last: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last = exc
            if retry_if is not None and not retry_if(exc):
                raise
            if attempt >= attempts - 1:
                raise
            delay = compute_delay(attempt, base, max_delay, jitter)
            if on_retry is not None:
                override = on_retry(exc, attempt, delay)
                if override is not None:
                    delay = override
            sleep(delay)
    raise last  # pragma: no cover


async def aretry_call(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int = DEFAULT_MAX_ATTEMPTS,
    base: float = DEFAULT_BASE_DELAY,
    max_delay: float = DEFAULT_MAX_DELAY,
    jitter: float = DEFAULT_JITTER,
    retry_if: Optional[Callable[[BaseException], bool]] = None,
    on_retry: Optional[Callable[[BaseException, int, float], Optional[float]]] = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    attempts = max(1, int(attempts))
    last: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            return await fn()
        except Exception as exc:
            last = exc
            if retry_if is not None and not retry_if(exc):
                raise
            if attempt >= attempts - 1:
                raise
            delay = compute_delay(attempt, base, max_delay, jitter)
            if on_retry is not None:
                override = on_retry(exc, attempt, delay)
                if override is not None:
                    delay = override
            await sleep(delay)
    raise last  # pragma: no cover