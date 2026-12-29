#!/usr/bin/env bash
# Single reproducible entry point for the full analysis, as required by
# the capstone proposal (section 3, "Reproducibility").
#
# Usage:
#   bash run.sh            # install dependencies (if needed) + run everything
#   bash run.sh --no-install   # skip dependency install, just run
set -euo pipefail

cd "$(dirname "$0")"

if [[ "${1:-}" != "--no-install" ]]; then
    echo ">>> Installing Python dependencies from requirements.txt"
    python3 -m pip install --quiet -r requirements.txt
fi

echo ">>> Running unit tests"
python3 -m pytest tests/ -q

echo ">>> Running full analysis pipeline"
python3 -m src.pipeline

echo ">>> Done. Results written to results/tables/ and results/figures/"
