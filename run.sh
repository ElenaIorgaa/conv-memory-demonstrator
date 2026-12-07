#!/usr/bin/env bash
# Starts the demonstrator (builds what is missing first). Usage: ./run.sh [python]
set -e
cd "$(dirname "$0")"
PY=${1:-python3}
[ -f data/summaries_bart_large_cnn.jsonl ] || $PY scripts/build_summaries.py
$PY build_index.py
exec $PY -u server.py
