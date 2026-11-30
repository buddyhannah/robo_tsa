#!/bin/bash
# Run the officer-prompt eval ON one machine (brooks): llama.cpp server on the GPU and
# the client side by side, no tunnel. Each run writes a date_time-stamped results file,
# and the batch ends with a date_time-stamped mean ± std summary.
#
# usage: scripts/run_prompt_eval_local.sh [-m "qwen-8b llama-8b mistral-7b"] [-r "1 2 3"]
#                                          [-d test/prompt_eval/q016_q065.json] [-g 24]
#   -m models   -r run numbers   -d eval set   -g llama.cpp GPU layers (-ngl)
# start it with nohup so it survives logout, e.g.
#   setsid nohup scripts/run_prompt_eval_local.sh -m qwen-8b -r "1 2 3" > artifacts/prompt_eval/batch_$(date +%Y%m%d-%H%M%S).log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
UV=~/.local/bin/uv
MODELS="qwen-8b llama-8b mistral-7b"; RUNS="1 2 3"; DATA=test/prompt_eval/q016_q065.json; NGL=24
while getopts "m:r:d:g:" o; do
  case $o in m) MODELS=$OPTARG ;; r) RUNS=$OPTARG ;; d) DATA=$OPTARG ;; g) NGL=$OPTARG ;; *) exit 2 ;; esac
done
gguf() {
  case "$1" in
    qwen-8b)    echo ~/models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf ;;
    llama-8b)   echo ~/models/gguf/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf ;;
    mistral-7b) echo ~/models/gguf/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf ;;
  esac
}
BATCH=$(date +%Y%m%d-%H%M%S)
MARK=$(mktemp); touch "$MARK"          # results newer than this belong to this batch
echo "=== batch $BATCH: models [$MODELS] runs [$RUNS] data $DATA gpu_layers $NGL  $(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for MODEL in $MODELS; do
  pkill -x llama-server; sleep 3
  nohup ~/models/gguf/serve.sh "$(gguf $MODEL)" "$NGL" > ~/models/gguf/server_${MODEL}.log 2>&1 < /dev/null &
  ok=0
  for i in $(seq 1 120); do curl -s -m 2 127.0.0.1:8080/health | grep -q ok && { ok=1; break; }; sleep 5; done
  [ $ok = 1 ] || { echo "server did not start for $MODEL"; continue; }
  grep -m1 -iE "offloaded .* layers to GPU" ~/models/gguf/server_${MODEL}.log
  for RUN in $RUNS; do
    echo "=== $MODEL run $RUN $(date '+%F %T')"
    $UV run python scripts/run_prompt_eval.py --model "$MODEL" --run "$RUN" --data "$DATA" \
        --gguf "$(basename "$(gguf $MODEL)")" --gpu-layers "$NGL" 2>&1 | grep --line-buffered -v '^\[llm\]'
  done
done
pkill -x llama-server
echo "=== done $(date '+%F %T')"
STEM=$(basename "$DATA" .json)
FILES=$(find artifacts/prompt_eval -name "*_${STEM}_run*_*.json" -newer "$MARK" | sort)
$UV run python scripts/summarize_prompt_eval.py --label "${STEM}_batch${BATCH}" --files $FILES 2>&1 | grep -v '^\[llm\]'
rm -f "$MARK"
