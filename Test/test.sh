#!/usr/bin/env bash
set -euo pipefail

CSV="test.csv"
CONFIG="test_config.toml"
CODE_PATH="../src/"

echo -e "\nRunning with matplotlib backend…"
python3 "${CODE_PATH}/graph.py" "$CSV" --backend matplotlib --config "$CONFIG"

echo -e "\nRunning with plotly backend…"
python3 "${CODE_PATH}/graph.py" "$CSV" --backend plotly --config "$CONFIG"

echo -e "\nDone. Outputs:"
ls -lh test.{png,html} 2>/dev/null || true
