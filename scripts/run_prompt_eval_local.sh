#!/bin/bash
# Run the baseline prompt eval for the 3 models ON brooks: llama.cpp server and
# client on the same machine, no tunnel. Start it with nohup so it survives logout:
#   nohup scripts/run_prompt_eval_local.sh 2 3 > artifacts/prompt_eval/brooks_runs.log 2>&1 &
# usage: scripts/run_prompt_eval_local.sh <run> [<run> ...]
set -u
cd "$(dirname "$0")/.."
UV=~/.local/bin/uv
gguf() {
  case "$1" in
    qwen-8b)    echo ~/models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf ;;
    llama-8b)   echo ~/models/gguf/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf ;;
    mistral-7b) echo ~/models/gguf/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf ;;
  esac
}
for RUN in "$@"; do
  for MODEL in qwen-8b llama-8b mistral-7b; do
    echo "=== $MODEL run $RUN $(date +%H:%M:%S)"
    pkill -x llama-server; sleep 3
    nohup ~/models/gguf/serve.sh "$(gguf $MODEL)" 24 > ~/models/gguf/server_${MODEL}.log 2>&1 < /dev/null &
    ok=0
    for i in $(seq 1 120); do curl -s -m 2 127.0.0.1:8080/health | grep -q ok && { ok=1; break; }; sleep 5; done
    [ $ok = 1 ] || { echo "server did not start for $MODEL"; continue; }
    $UV run python scripts/run_prompt_eval.py --model "$MODEL" --run "$RUN" 2>&1 | grep --line-buffered -v '^\[llm\]'
  done
done
pkill -x llama-server
echo "=== done $(date +%H:%M:%S)"
$UV run python scripts/summarize_prompt_eval.py --runs 1,2,3 2>&1 | grep -v '^\[llm\]'
