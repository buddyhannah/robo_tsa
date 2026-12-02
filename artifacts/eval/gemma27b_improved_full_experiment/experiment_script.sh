#!/usr/bin/env bash

set -euo pipefail

cd "$HOME/projects/robo_tsa"

BASE_DIR="artifacts/eval/gemma27b_improved_full_experiment"
CACHE_PREFIX="gemma27b/improved_full"

QUESTIONS=(
    test/test_questions/hannah_questions.json
    test/test_questions/nirali_questions.json
    test/test_questions/nirali_questions_31_50.json
    test/test_questions/shahriar_questions.json
)

ANSWERER="ollama/gemma3:27b"
JUDGE="ollama/qwen3:8b"
EXPECTED_COMMIT="5ca4416de61805caf2e9f27ce1a4f27556c42e80"

echo "=========================================="
echo "PRE-EXPERIMENT SAFETY CHECKS"
echo "=========================================="

# Verify the correct branch.
if [[ "$(git branch --show-current)" != "fix/nesy-parser-reliability" ]]; then
    echo "ERROR: Incorrect Git branch."
    exit 1
fi

# Verify the exact commit.
if [[ "$(git rev-parse HEAD)" != "$EXPECTED_COMMIT" ]]; then
    echo "ERROR: Unexpected Git commit."
    exit 1
fi

# Prevent overwriting existing results or caches.
if [[ -e "$BASE_DIR" || -e "artifacts/$CACHE_PREFIX" ]]; then
    echo "ERROR: Existing experiment results or cache found."
    echo "Stopping to prevent accidental reuse."
    exit 1
fi

# Verify that the original datasets are unchanged.
sha256sum -c \
    artifacts/eval/gemma27b_full_experiment/dataset_checksums.txt

# Verify that only the expected tracked local patch exists.
if [[ "$(git diff HEAD --name-only)" != "src/robo_tsa/llm_config/config.py" ]]; then
    echo "ERROR: Unexpected tracked local changes."
    exit 1
fi

git diff HEAD --check

# Verify model identities.
ollama list | awk '
$1 == "gemma3:27b" && $2 == "6be2e2ba6843" { gemma=1 }
$1 == "qwen3:8b" && $2 == "500a1f067a9f" { qwen=1 }
END { exit !(gemma && qwen) }
'

# Create the new experiment directory.
mkdir -p "$BASE_DIR"

# Save reproducibility information.
git rev-parse HEAD > "$BASE_DIR/git_commit.txt"

git branch --show-current > "$BASE_DIR/git_branch.txt"

git diff HEAD > "$BASE_DIR/local_changes.patch"

git status --short > "$BASE_DIR/git_status.txt"

sha256sum "${QUESTIONS[@]}" \
    > "$BASE_DIR/dataset_checksums.txt"

sha256sum uv.lock \
    > "$BASE_DIR/dependency_checksum.txt"

find input/golden_rules/asp -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    > "$BASE_DIR/asp_checksums.txt"

ollama list > "$BASE_DIR/models.txt"

ollama --version > "$BASE_DIR/ollama_version.txt" 2>&1

ollama show gemma3:27b \
    > "$BASE_DIR/gemma_config.txt"

ollama show qwen3:8b \
    > "$BASE_DIR/qwen_config.txt"

nvidia-smi > "$BASE_DIR/hardware.txt"

grep -E '^(LLM_MODELS|LLM_TEMPERATURE|OLLAMA_BASE_URL)=' .env \
    > "$BASE_DIR/experiment_env.txt"

uv run --locked python --version \
    > "$BASE_DIR/python_version.txt"

cp "$0" "$BASE_DIR/experiment_script.sh"

# Verify model configuration and dataset structure.
uv run --locked python - <<'PY'
import json
from pathlib import Path
from robo_tsa.llm_config.config import _build_one

gemma = _build_one("ollama/gemma3:27b", 0.2)
qwen = _build_one("ollama/qwen3:8b", 0.2)

assert gemma.temperature == 0.2
assert qwen.temperature == 0.2
assert qwen.reasoning is False
assert qwen.num_predict == 512

paths = [
    "test/test_questions/hannah_questions.json",
    "test/test_questions/nirali_questions.json",
    "test/test_questions/nirali_questions_31_50.json",
    "test/test_questions/shahriar_questions.json",
]

questions = []

for path in paths:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    questions.extend(data["questions"] if isinstance(data, dict) else data)

assert len(questions) == 60
assert len({q["id"] for q in questions}) == 60
assert sum(len(q["scenario"]["items"]) for q in questions) == 183

print("Model and dataset verification PASSED")
PY

# Run the permanent parser regression tests.
uv run --locked python -m unittest discover \
    -s test \
    -p "test_parser_reliability.py" \
    -v 2>&1 | tee "$BASE_DIR/regression_tests.log"

echo "ALL PRE-EXPERIMENT CHECKS PASSED"

# Function to verify each completed batch.
verify_batch() {
    local OUT_DIR="$1"
    shift

    uv run --locked python - "$OUT_DIR" "$@" <<'PY'
import json
import sys
from pathlib import Path
from collections import Counter

root = Path(sys.argv[1])
expected_baselines = sys.argv[2:]

summary = root / "summary.json"
results = root / "results.jsonl"

assert summary.is_file() and summary.stat().st_size > 0
assert results.is_file() and results.stat().st_size > 0

json.loads(summary.read_text(encoding="utf-8"))

rows = [
    json.loads(line)
    for line in results.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

counts = Counter(row["baseline"] for row in rows)

assert set(counts) == set(expected_baselines), counts

for baseline in expected_baselines:
    subset = [r for r in rows if r["baseline"] == baseline]

    assert len(subset) == 60, (baseline, len(subset))
    assert len({r["id"] for r in subset}) == 60

    total_items = sum(
        len(r["verdicts"]["gold"])
        for r in subset
    )

    assert total_items == 183, (baseline, total_items)

    errors = sum(bool(r.get("error")) for r in subset)

    print(
        f"{baseline}: "
        f"60 questions, {total_items} items, "
        f"{errors} execution errors"
    )

assert len(rows) == 60 * len(expected_baselines)

print("BATCH VERIFICATION PASSED")
PY
}

TOTAL_START=$(date +%s)

date --iso-8601=seconds > "$BASE_DIR/started_at.txt"

echo "=========================================="
echo "GEMMA 3 27B - IMPROVED FULL EXPERIMENT"
echo "Started: $(date)"
echo "=========================================="

for RUN in 1 2 3; do

    RUN_DIR="$BASE_DIR/run${RUN}"

    mkdir -p "$RUN_DIR"

    RUN_START=$(date +%s)

    echo "=========================================="
    echo "REPETITION $RUN OF 3"
    echo "=========================================="

    # Batch A: Original four configurations.
    echo "Starting standard batch: 240 evaluations"

    START_TIME=$(date +%s)

    CACHE_EXT="$CACHE_PREFIX/run${RUN}_standard" \
    uv run --locked scripts/run_qa_eval.py \
        --questions "${QUESTIONS[@]}" \
        --model "$ANSWERER" \
        --judge-model "$JUDGE" \
        --baselines llm llm_kb chunk_retrieval nesy \
        --context-token-limit 4000 \
        --explain deletion \
        --asp-dir input/golden_rules/asp \
        --out "$RUN_DIR/standard" \
        2>&1 | tee "$RUN_DIR/standard.log"

    echo "$(( $(date +%s) - START_TIME ))" \
        > "$RUN_DIR/standard_seconds.txt"

    verify_batch "$RUN_DIR/standard" \
        llm llm_kb chunk_retrieval nesy \
        | tee "$RUN_DIR/standard_verification.txt"

    cat "$RUN_DIR/standard/summary.json"

    # Batch B: RAG with 8000 context tokens.
    echo "Starting RAG 8000 batch: 60 evaluations"

    START_TIME=$(date +%s)

    CACHE_EXT="$CACHE_PREFIX/run${RUN}_rag8000" \
    uv run --locked scripts/run_qa_eval.py \
        --questions "${QUESTIONS[@]}" \
        --model "$ANSWERER" \
        --judge-model "$JUDGE" \
        --baselines chunk_retrieval \
        --context-token-limit 8000 \
        --explain deletion \
        --asp-dir input/golden_rules/asp \
        --out "$RUN_DIR/rag8000" \
        2>&1 | tee "$RUN_DIR/rag8000.log"

    echo "$(( $(date +%s) - START_TIME ))" \
        > "$RUN_DIR/rag8000_seconds.txt"

    verify_batch "$RUN_DIR/rag8000" \
        chunk_retrieval \
        | tee "$RUN_DIR/rag8000_verification.txt"

    cat "$RUN_DIR/rag8000/summary.json"

    echo "$(( $(date +%s) - RUN_START ))" \
        > "$RUN_DIR/total_seconds.txt"

    echo "REPETITION $RUN COMPLETED"
    echo "300 evaluations verified"

done

TOTAL_ELAPSED=$(( $(date +%s) - TOTAL_START ))

echo "$TOTAL_ELAPSED" > "$BASE_DIR/total_seconds.txt"

date --iso-8601=seconds > "$BASE_DIR/finished_at.txt"

echo "=========================================="
echo "ALL EXPERIMENTS COMPLETED"
echo "Total evaluations: 900"
echo "Total expected item verdicts: 2745"
echo "Total runtime: $TOTAL_ELAPSED seconds"
echo "Finished: $(date)"
echo "Results: $BASE_DIR"
echo "=========================================="

touch "$BASE_DIR/EXPERIMENT_COMPLETE"

