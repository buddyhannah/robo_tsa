#!/usr/bin/env bash

set -euo pipefail

cd "$HOME/projects/robo_tsa"

BASE_DIR="artifacts/eval/gemma27b_full_experiment"

mkdir -p "$BASE_DIR"

QUESTIONS=(
    test/test_questions/hannah_questions.json
    test/test_questions/nirali_questions.json
    test/test_questions/nirali_questions_31_50.json
    test/test_questions/shahriar_questions.json
)

echo "Checking experiment directories..."

for RUN in 1 2 3; do
    if [[ -e "$BASE_DIR/run${RUN}" ||
          -e "$BASE_DIR/run${RUN}.log" ||
          -e "artifacts/gemma27b/main_run${RUN}" ]]; then
        echo "Existing results or cache found for run $RUN."
        echo "Stopping to prevent accidental reuse."
        exit 1
    fi
done

echo "=========================================="
echo "ROBO TSA - GEMMA 3 27B EXPERIMENT"
echo "Started: $(date)"
echo "=========================================="

for RUN in 1 2 3; do

    echo ""
    echo "=========================================="
    echo "Starting experiment run $RUN of 3"
    echo "Time: $(date)"
    echo "=========================================="

    START_TIME=$(date +%s)

    CACHE_EXT="gemma27b/main_run${RUN}" \
    uv run --locked scripts/run_qa_eval.py \
        --questions "${QUESTIONS[@]}" \
        --model ollama/gemma3:27b \
        --judge-model ollama/qwen3:8b \
        --baselines llm llm_kb chunk_retrieval nesy \
        --context-token-limit 4000 \
        --explain deletion \
        --asp-dir input/golden_rules/asp \
        --out "$BASE_DIR/run${RUN}" \
        2>&1 | tee "$BASE_DIR/run${RUN}.log"

    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))

    echo "$ELAPSED" > "$BASE_DIR/run${RUN}_seconds.txt"

    test -s "$BASE_DIR/run${RUN}/summary.json"

    echo ""
    echo "Run $RUN completed."
    echo "Elapsed time: $ELAPSED seconds"
    echo "Summary:"
    cat "$BASE_DIR/run${RUN}/summary.json"
    echo ""

done

echo "=========================================="
echo "ALL THREE EXPERIMENTS COMPLETED"
echo "Finished: $(date)"
echo "=========================================="
