#!/usr/bin/env python3
"""
TSA → ASP pipeline runner.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from robo_tsa.utils.models import model_help, model_spec

STAGES = [
    "robo_tsa.extract_asp.step1_dedupe_sentences",
    "robo_tsa.extract_asp.step2_decompose_sentences",
    "robo_tsa.extract_asp.step3_extract_rules",
    "robo_tsa.extract_asp.step4_validation",
    "robo_tsa.extract_asp.step4_compile_asp",
]

# Must match the name read by robo_tsa/config.py
ENV_ARTIFACTS_EXT = "CACHE_EXT"


def _validate_ext(raw: str) -> str:
    """Normalize & validate a relative artifacts subpath. Empty string is OK."""
    ext = (raw or "").strip().replace("\\", "/")
    if not ext:
        return ""

    if ext.startswith("~"):
        raise ValueError(f"artifacts extension must not start with '~': {raw!r}")

    p = Path(ext)
    if p.is_absolute():
        raise ValueError(
            f"artifacts extension must be a relative subpath under artifacts/, "
            f"got absolute path: {raw!r}"
        )
    if ".." in p.parts:
        raise ValueError(
            f"artifacts extension must not contain '..' components: {raw!r}"
        )
    return "/".join(p.parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the TSA → ASP extraction pipeline.",
    )
    parser.add_argument(
        "--ext",
        default="",
        metavar="SUBPATH",
        help=(
            "Relative subpath appended to <PROJECT_ROOT>/artifacts. "
            "Omit to use artifacts/ directly. Must not be absolute, start "
            "with '~', or contain '..'."
        ),
    )
    parser.add_argument("--model", default=None, help=model_help())
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        ext = _validate_ext(args.ext)
    except ValueError as exc:
        sys.exit(f"[run_pipeline] {exc}")

    if ext:
        os.environ[ENV_ARTIFACTS_EXT] = ext
        print(f"[run_pipeline] artifacts → artifacts/{ext}", flush=True)
    else:
        os.environ.pop(ENV_ARTIFACTS_EXT, None)
        print("[run_pipeline] artifacts → artifacts", flush=True)

    # Stages run as subprocesses and inherit this env, overriding .env
    if args.model:
        os.environ["LLM_MODELS"] = model_spec(args.model)
        print(f"[run_pipeline] model → {os.environ['LLM_MODELS']}", flush=True)

    for n, module in enumerate(STAGES, 1):
        print(f"\n=== Stage {n}/{len(STAGES)}: {module} ===", flush=True)
        result = subprocess.run([sys.executable, "-m", module])
        if result.returncode != 0:
            sys.exit(
                f"[run_pipeline] Stage {n} ({module}) failed "
                f"with exit code {result.returncode}. Stopping."
            )
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
