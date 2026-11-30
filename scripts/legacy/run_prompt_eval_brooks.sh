#!/bin/bash
# Run the baseline prompt eval for the 3 models, one after another, served by
# llama.cpp on brooks (4-bit GGUF) through an SSH tunnel on localhost:8080.
# usage: scripts/run_prompt_eval_brooks.sh <run number> [limit]
set -u
RUN=${1:-1}; LIMIT=${2:-0}
gguf() {   # macOS bash 3.2 has no associative arrays
  case "$1" in
    qwen-8b)    echo "~/models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf" ;;
    llama-8b)   echo "~/models/gguf/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf" ;;
    mistral-7b) echo "~/models/gguf/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf" ;;
  esac
}
for MODEL in qwen-8b llama-8b mistral-7b; do
  echo "=== $MODEL run $RUN $(date +%H:%M:%S)"
  ssh brooks "pkill -x llama-server; sleep 3; nohup ~/models/gguf/serve.sh $(gguf $MODEL) 24 > ~/models/gguf/server_${MODEL}.log 2>&1 < /dev/null &
    for i in \$(seq 1 120); do curl -s -m 2 127.0.0.1:8080/health | grep -q ok && exit 0; sleep 5; done; echo 'server did not start'; exit 1" || continue
  uv run python scripts/run_prompt_eval.py --model "$MODEL" --run "$RUN" --limit "$LIMIT" 2>&1 | grep --line-buffered -v '^\[llm\]'
done
ssh brooks "pkill -x llama-server"
echo "=== done $(date +%H:%M:%S)"
