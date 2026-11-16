#!/usr/bin/env python3
"""Run step4 (compile rules -> ASP)."""
import argparse
import sys
from pathlib import Path

from robo_tsa.utils.config import (
    ASP_DIR, ATTRIBUTES_FILE, RULES_FILE, TSA_ITEMS_FILE,
)
from robo_tsa.extract_asp.step4_compile_asp import main as compile_main


def cli() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("--rules",  default=str(RULES_FILE),
                   help="structured rules JSON (default: config.RULES_FILE)")
    p.add_argument("--schema", default=str(ATTRIBUTES_FILE),
                   help="attribute schema JSON (default: config.ATTRIBUTES_FILE)")
    p.add_argument("--out",    default=str(ASP_DIR),
                   help="output directory for encoding.lp + rules.lp "
                        "(default: config.ASP_DIR)")
    a = p.parse_args()

    rules_path  = Path(a.rules)
    schema_path = Path(a.schema)
    out_dir     = Path(a.out)

    if not TSA_ITEMS_FILE.exists():
        sys.exit(f"tsa_all file is required but missing: {TSA_ITEMS_FILE}")
    if not rules_path.exists():
        sys.exit(f"rules file not found: {rules_path}")
    if not schema_path.exists():
        sys.exit(f"schema file not found: {schema_path}")

    compile_main(rules_path, schema_path, TSA_ITEMS_FILE, out_dir)


if __name__ == "__main__":
    cli()