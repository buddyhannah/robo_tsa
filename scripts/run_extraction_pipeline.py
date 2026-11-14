#!/usr/bin/env python3
"""
TSA → ASP pipeline runner.
"""
import subprocess
import sys

STAGES = [
    "robo_tsa.extract_asp.step1_dedupe_sentences",
    "robo_tsa.extract_asp.step2_decompose_sentences",
    "robo_tsa.extract_asp.step3_extract_rules",
    "robo_tsa.extract_asp.step4_validation",
]


def main() -> None:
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