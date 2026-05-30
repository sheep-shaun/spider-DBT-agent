#!/bin/bash
# Score a run with the official Spider 2.0-DBT evaluator.
#
# Usage:
#   bash eval.sh <run_dir>
#
# <run_dir> is a directory that contains submission/ (with results_metadata.jsonl
# and one subdir per task). For example, after running reproduce.sh:
#   bash eval.sh ./run
#
# To re-score the shipped submission:
#   bash eval.sh results

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="${1:?usage: bash eval.sh <run_dir>}"
RUN_DIR_ABS="$(cd "$RUN_DIR" && pwd)"

cd "$SCRIPT_DIR/spider2_data/evaluation_suite"

python3 -u evaluate.py \
    --result_dir "$RUN_DIR_ABS/submission" \
    --gold_dir   ./gold \
    | tee "$RUN_DIR_ABS/eval.log"

echo ""
echo "Final score is on the last line of $RUN_DIR_ABS/eval.log"
echo "Format: <score> <n_correct> <n_total>"
