#!/bin/bash
# Run the agent on the Spider 2.0-DBT benchmark.
#
# Usage:
#   GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q5_K_M.gguf bash reproduce.sh [extra args]
#
# Optional environment overrides:
#   GGUF             — path to the GGUF model file (required)
#   TOKENIZER_REPO   — HF repo for the chat template (default: Qwen/Qwen3.6-35B-A3B)
#   RUN_DIR          — where to put workspaces/traces/submission (default: ./run)
#   INSTANCE_IDS     — comma-separated subset of task ids (default: all 68)

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

: "${GGUF:?Set GGUF=/path/to/Qwen3.6-35B-A3B-UD-Q5_K_M.gguf}"
: "${TOKENIZER_REPO:=Qwen/Qwen3.6-35B-A3B}"
: "${RUN_DIR:=./run}"

mkdir -p "$RUN_DIR"

CMD=(python3 -u agent.py
     --gguf_path        "$GGUF"
     --tokenizer_repo   "$TOKENIZER_REPO"
     --run_dir          "$RUN_DIR"
     --seed             42
     --max_steps        40
     --n_ctx            40960
     --n_gpu_layers     -1)

if [ -n "$INSTANCE_IDS" ]; then
    CMD+=(--instance_ids "$INSTANCE_IDS")
fi

CMD+=("$@")

echo "Command: ${CMD[*]}"
"${CMD[@]}" 2>&1 | tee "$RUN_DIR/run.log"
