#!/usr/bin/env python3
"""Run step4 (compile rules -> ASP)."""
import argparse
import sys
from pathlib import Path

from robo_tsa.utils.config import (
    ATTRIBUTES_FILE, GOLDEN_ENCODING, GOLDEN_RULES_JSON, TSA_ITEMS_FILE,
)
from robo_tsa.extract_asp.step4_compile_asp import main as compile_main


def _summary() -> str:
    """First non-empty paragraph of __doc__, safe for one-line docstrings."""
    doc = (__doc__ or "").strip()
    return doc.split("\n\n", 1)[0].splitlines()[0] if doc else ""


def cli() -> None:
    p = argparse.ArgumentParser(description=_summary())
    p.add_argument("--rules",  default=str(GOLDEN_RULES_JSON),
                   help="golden rules JSON (default: config.GOLDEN_RULES_JSON)")
    p.add_argument("--schema", default=str(ATTRIBUTES_FILE),
                   help="attribute schema JSON (default: config.ATTRIBUTES_FILE)")
    p.add_argument("--out",    default=str(GOLDEN_ENCODING.parent),
                   help="output directory for encoding.lp + rules.lp "
                        "(default: dir of config.GOLDEN_ENCODING, i.e. input/asp)")
    a = p.parse_args()

    rules_path  = Path(a.rules)
    schema_path = Path(a.schema)
    out_dir     = Path(a.out)

    # TSA answer table is mandatory — always taken from config
    if not TSA_ITEMS_FILE.exists():
        sys.exit(f"tsa_all file is required but missing: {TSA_ITEMS_FILE}")
    if not rules_path.exists():
        sys.exit(f"rules file not found: {rules_path}")
    if not schema_path.exists():
        sys.exit(f"schema file not found: {schema_path}")

    compile_main(rules_path, schema_path, TSA_ITEMS_FILE, out_dir)


if __name__ == "__main__":
    cli()